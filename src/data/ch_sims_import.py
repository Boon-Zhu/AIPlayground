"""CH-SIMS v2 导入器：Raw/<video_id>/<clip_id>.mp4 + meta.csv → data/raw/。

将 CH-SIMS v2.0 的 4403 条有标注片段整理为管线消费的 {clip_id}/ 目录
（video.mp4 + transcript.txt），clip_id 采用「数据集前缀 + 来源 ID」
溯源命名（ADR 0005，C-1）：{id_prefix}_{video_id}_{clip_id}。

行为要点（docs/plans/ch-sims-import-plan.md，决策 C-1…C-9）：
  - 仅导入 meta.csv 中 text 非空的行；`._*` 垃圾与无 meta 行的 mp4 仅计数。
  - 视频用硬链接落盘（C-3）；transcript.txt 为 text.strip()，UTF-8 无换行。
  - 预检 fail-fast（meta 列/ID 合法性/源文件存在且非空/text 非空）；
    待处理行并行 ffprobe（可解码、时长>0、含音轨，C-7），不合格行不导入。
  - legacy 冒烟产物 allowlist 清理（C-4/C-6）：仅当根目录内容 ⊆ allowlist
    时删除，否则跳过并 WARNING；脚本不含备份逻辑。
  - 幂等：完整产物（video.mp4 + transcript 一致）跳过；不一致未 --force
    记 error；单条失败清理该条部分产物（对齐 video_splitter Q4）。
  - 报告 JSON 写到 meta_csv 同目录 import_report.json（C-8）。

Usage:
    # CLI
    python -m src.data.ch_sims_import [--cfg configs/pipeline/default.yaml]

    # Python API
    from omegaconf import OmegaConf
    from src.data.ch_sims_import import ChSimsImporter
    cfg = OmegaConf.load("configs/pipeline/default.yaml")
    report = ChSimsImporter(cfg.ch_sims).run()
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import os
import re
import shutil
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, cast

from omegaconf import DictConfig, OmegaConf
from tqdm import tqdm

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# 异常类
# ---------------------------------------------------------------------------


class ChSimsImportError(Exception):
    """CH-SIMS 导入过程中不可恢复的错误（预检 fail-fast）。"""


# ---------------------------------------------------------------------------
# 常量
# ---------------------------------------------------------------------------

_ID_RE = re.compile(r"^[A-Za-z0-9_]+$")
_REPORT_FILENAME = "import_report.json"
_REQUIRED_META_COLUMNS = ("video_id", "clip_id", "text")

# C-4：旧冒烟产物 allowlist（C-6：仅当根目录内容 ⊆ allowlist 时才清理）
_LEGACY_RAW_NAMES = {f"{i:04d}" for i in range(1, 8)} | {"video_0001"}
_LEGACY_PROCESSED_DIR_NAMES = {f"{i:04d}" for i in range(1, 8)}
_LEGACY_PROCESSED_FILE_NAMES = {
    "preprocess_checkpoint.json",
    "preprocess_report.json",
}


# ---------------------------------------------------------------------------
# ffprobe 探针（C-7）
# ---------------------------------------------------------------------------


def _probe_ok(path: Path, timeout: float) -> bool:
    """ffprobe 校验源 mp4：可打开、时长>0、至少一条音轨。

    Args:
        path: 源 mp4 路径。
        timeout: 单条 ffprobe 超时（秒）。

    Returns:
        True 表示容器可读且含音轨；False 表示损坏/无声轨/时长无效。
    """
    try:
        proc = subprocess.run(
            [
                "ffprobe",
                "-v",
                "error",
                "-show_entries",
                "format=duration:stream=codec_type",
                "-of",
                "json",
                str(path),
            ],
            capture_output=True,
            text=True,
            timeout=timeout,
        )
    except (OSError, subprocess.SubprocessError):
        return False
    if proc.returncode != 0:
        return False
    try:
        info = json.loads(proc.stdout or "{}")
    except json.JSONDecodeError:
        return False
    duration = info.get("format", {}).get("duration")
    try:
        if duration is None or float(duration) <= 0.0:
            return False
    except (TypeError, ValueError):
        return False
    codec_types = [s.get("codec_type") for s in info.get("streams", [])]
    return "audio" in codec_types


# ---------------------------------------------------------------------------
# 导入器
# ---------------------------------------------------------------------------


class ChSimsImporter:
    """CH-SIMS v2 整理器：读取 meta.csv 并把片段落为 data/raw 契约目录。"""

    def __init__(self, cfg: DictConfig) -> None:
        """存储配置并校验关键值。

        Args:
            cfg: pipeline 配置的 ch_sims 节。
        """
        self._meta_csv = Path(str(cfg.get("meta_csv", "")))
        self._raw_root = Path(str(cfg.get("raw_root", "")))
        self._output_dir = Path(str(cfg.get("output_dir", "")))
        self._processed_dir = Path(str(cfg.get("processed_dir", "")))
        self._id_prefix = str(cfg.get("id_prefix", "cs2"))
        self._cleanup_legacy = bool(cfg.get("cleanup_legacy", False))
        self._force = bool(cfg.get("force", False))
        self._workers = int(cfg.get("ffprobe_workers", 8))
        self._timeout = float(cfg.get("ffprobe_timeout", 10.0))

        for name, value in (
            ("meta_csv", self._meta_csv),
            ("raw_root", self._raw_root),
            ("output_dir", self._output_dir),
            ("processed_dir", self._processed_dir),
        ):
            if not str(value):
                raise ChSimsImportError(f"配置缺少 ch_sims.{name}")
        if not _ID_RE.fullmatch(self._id_prefix):
            raise ChSimsImportError(
                f"id_prefix 必须匹配 [A-Za-z0-9_]+，当前: {self._id_prefix!r}"
            )
        if self._workers < 1:
            raise ChSimsImportError(f"ffprobe_workers 必须 >= 1，当前: {self._workers}")
        if self._timeout <= 0:
            raise ChSimsImportError(f"ffprobe_timeout 必须 > 0，当前: {self._timeout}")

    # ---- 主流程 -----------------------------------------------------------

    def run(self, dry_run: bool = False) -> dict[str, Any]:
        """执行导入（预检 → 清理 → 导入 → 报告）。

        Args:
            dry_run: True 时不写任何文件、不改任何目录（ffprobe 为只读）。

        Returns:
            报告 dict；dry_run 时报告不入盘，计数为“将执行”的计划值。
        """
        rows = self._read_meta()
        self._preflight(rows)

        junk_ignored, unannotated_ignored = self._count_ignored(rows)
        pending, skipped, mismatch = self._classify_rows(rows)
        corrupt = self._probe_pending(pending)

        cleaned: dict[str, list[str]] = {"raw": [], "processed": []}
        if self._cleanup_legacy:
            cleaned["raw"] = self._cleanup_root(
                self._output_dir, _LEGACY_RAW_NAMES, dry_run=dry_run
            )
            cleaned["processed"] = self._cleanup_root(
                self._processed_dir,
                _LEGACY_PROCESSED_DIR_NAMES | _LEGACY_PROCESSED_FILE_NAMES,
                dry_run=dry_run,
            )

        created = 0
        failed = 0
        corrupt_skipped = 0
        errors: list[dict[str, str]] = []
        for row in mismatch:
            failed += 1
            errors.append(
                {
                    "clip_id": row["clip_id_out"],
                    "source": str(row["source"]),
                    "reason": "目标产物不完整或 transcript 不一致（使用 --force 重建）",
                }
            )

        todo = [row for row in pending if row["clip_id_out"] not in corrupt]
        for row in tqdm(todo, desc="导入", disable=dry_run or not todo):
            if dry_run:
                created += 1
                continue
            try:
                self._import_row(row)
                created += 1
            except Exception as e:  # noqa: BLE001 - 单条错误隔离进报告
                failed += 1
                errors.append(
                    {
                        "clip_id": row["clip_id_out"],
                        "source": str(row["source"]),
                        "reason": f"{type(e).__name__}: {e}",
                    }
                )

        for row in pending:
            if row["clip_id_out"] in corrupt:
                corrupt_skipped += 1
                errors.append(
                    {
                        "clip_id": row["clip_id_out"],
                        "source": str(row["source"]),
                        "reason": "corrupt: ffprobe 校验失败（不可解码/时长无效/无音轨）",
                    }
                )

        report: dict[str, Any] = {
            "meta_csv": str(self._meta_csv),
            "raw_root": str(self._raw_root),
            "output_dir": str(self._output_dir),
            "total_rows": len(rows),
            "created": created,
            "skipped": skipped,
            "failed": failed,
            "corrupt_skipped": corrupt_skipped,
            "junk_ignored": junk_ignored,
            "unannotated_ignored": unannotated_ignored,
            "cleaned": cleaned,
            "errors": errors,
        }
        if not dry_run:
            report_path = self._meta_csv.parent / _REPORT_FILENAME
            report_path.write_text(
                json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
            )
        return report

    # ---- 内部步骤 ---------------------------------------------------------

    def _read_meta(self) -> list[dict[str, Any]]:
        """读取 meta.csv，校验必需列与 text 非空。"""
        if not self._meta_csv.is_file():
            raise ChSimsImportError(f"meta_csv 不存在: {self._meta_csv}")
        with self._meta_csv.open(encoding="utf-8-sig", newline="") as fh:
            reader = csv.DictReader(fh)
            if reader.fieldnames is None:
                raise ChSimsImportError(f"meta_csv 为空或无表头: {self._meta_csv}")
            missing_cols = [
                c for c in _REQUIRED_META_COLUMNS if c not in reader.fieldnames
            ]
            if missing_cols:
                raise ChSimsImportError(
                    f"meta_csv 缺少必需列: {missing_cols}（{self._meta_csv}）"
                )
            rows = list(reader)
        empty_text = [
            (r["video_id"], r["clip_id"]) for r in rows if not r["text"].strip()
        ]
        if empty_text:
            preview = ", ".join(f"{v}/{c}" for v, c in empty_text[:20])
            raise ChSimsImportError(
                f"meta_csv 含 {len(empty_text)} 行空 text（前 20: {preview}）"
            )

        result: list[dict[str, Any]] = []
        for r in rows:
            video_id = r["video_id"].strip()
            clip_id = r["clip_id"].strip()
            if not video_id or not clip_id:
                raise ChSimsImportError("meta_csv 存在空的 video_id 或 clip_id")
            result.append(
                {
                    "video_id": video_id,
                    "clip_id": clip_id,
                    "text": r["text"].strip(),
                    "clip_id_out": f"{self._id_prefix}_{video_id}_{clip_id}",
                    "source": self._raw_root / video_id / f"{clip_id}.mp4",
                }
            )
        result.sort(key=lambda r: (r["video_id"], r["clip_id"]))
        return result

    def _preflight(self, rows: list[dict[str, Any]]) -> None:
        """预检（fail-fast）：ID 合法/唯一、源文件存在且非空。"""
        ids = [r["clip_id_out"] for r in rows]
        bad_ids = [i for i in ids if not _ID_RE.fullmatch(i)]
        if bad_ids:
            raise ChSimsImportError(
                f"生成 clip_id 非法（{bad_ids[:20]}…共 {len(bad_ids)}）"
            )
        seen: set[str] = set()
        dupes: list[str] = []
        for i in ids:
            if i in seen:
                dupes.append(i)
            else:
                seen.add(i)
        if dupes:
            raise ChSimsImportError(
                f"生成 clip_id 重复（{dupes[:20]}…共 {len(dupes)}），meta.csv 疑似含重复行"
            )
        missing = []
        for r in rows:
            src = r["source"]
            try:
                ok = src.is_file() and src.stat().st_size > 0
            except OSError:
                ok = False
            if not ok:
                missing.append(r)
        if missing:
            preview = ", ".join(str(r["source"]) for r in missing[:20])
            raise ChSimsImportError(
                f"存在 {len(missing)} 个缺失/空源 mp4（前 20: {preview}）"
            )

    def _count_ignored(self, rows: list[dict[str, Any]]) -> tuple[int, int]:
        """统计 `._*` 垃圾与无 meta 行 mp4 数量（只读，C-2）。"""
        if not self._raw_root.is_dir():
            raise ChSimsImportError(f"raw_root 不存在: {self._raw_root}")
        meta_keys = {(r["video_id"], r["clip_id"]) for r in rows}
        junk = 0
        unannotated = 0
        for video_dir in sorted(self._raw_root.iterdir()):
            if not video_dir.is_dir():
                continue
            for f in sorted(video_dir.iterdir()):
                if not f.is_file():
                    continue
                name = f.name
                if name.startswith("._"):
                    junk += 1
                elif (
                    name.endswith(".mp4")
                    and (video_dir.name, name[: -len(".mp4")]) not in meta_keys
                ):
                    unannotated += 1
        return junk, unannotated

    def _classify_rows(
        self, rows: list[dict[str, Any]]
    ) -> tuple[list[dict[str, Any]], int, list[dict[str, Any]]]:
        """按目标产物状态分类：pending（创建/重建）、skipped、mismatch。"""
        pending: list[dict[str, str]] = []
        mismatch: list[dict[str, str]] = []
        skipped = 0
        for r in rows:
            video = self._output_dir / r["clip_id_out"] / "video.mp4"
            transcript = self._output_dir / r["clip_id_out"] / "transcript.txt"
            complete = (
                video.is_file()
                and transcript.is_file()
                and transcript.read_text(encoding="utf-8").strip() == r["text"]
            )
            partial = video.exists() or transcript.exists()
            if complete and not self._force:
                skipped += 1
            elif partial and not self._force:
                mismatch.append(r)
            else:
                pending.append(r)
        return pending, skipped, mismatch

    def _probe_pending(self, pending: list[dict[str, Any]]) -> set[str]:
        """对待创建/重建行并行 ffprobe，返回不合格 clip_id 集合（C-7）。"""
        if not pending:
            return set()
        corrupt: set[str] = set()
        with ThreadPoolExecutor(max_workers=self._workers) as executor:
            futures = {
                executor.submit(_probe_ok, r["source"], self._timeout): r
                for r in pending
            }
            for future in as_completed(futures):
                row = futures[future]
                try:
                    ok = future.result()
                except Exception:  # noqa: BLE001 - 探针异常按不合格处理
                    ok = False
                if not ok:
                    corrupt.add(row["clip_id_out"])
        return corrupt

    def _cleanup_root(
        self, root: Path, allowlist: set[str], dry_run: bool
    ) -> list[str]:
        """按 C-6 语义清理单个根目录，返回实际/计划删除的条目名。"""
        if not root.is_dir():
            return []
        entries = sorted(e.name for e in root.iterdir())
        unknown = [name for name in entries if name not in allowlist]
        if unknown:
            logger.warning(
                "跳过 %s 清理：发现 allowlist 之外的 %d 个条目（前 10: %s）",
                root,
                len(unknown),
                unknown[:10],
            )
            return []
        removed: list[str] = []
        for name in sorted(allowlist):
            path = root / name
            if path.is_dir() or path.is_file():
                if not dry_run:
                    if path.is_dir():
                        shutil.rmtree(path)
                    else:
                        path.unlink()
                removed.append(name)
        return removed

    def _import_row(self, row: dict[str, Any]) -> None:
        """导入单条：建目录、写 transcript.txt、硬链接 video.mp4。

        失败时清理该条新建的部分产物后向上抛出（Q4 失败清理）。
        """
        dst = self._output_dir / row["clip_id_out"]
        if self._force and dst.exists():
            shutil.rmtree(dst)
        try:
            dst.mkdir(parents=True, exist_ok=True)
            (dst / "transcript.txt").write_text(row["text"], encoding="utf-8")
            os.link(str(row["source"]), str(dst / "video.mp4"))
        except Exception:
            shutil.rmtree(dst, ignore_errors=True)
            raise


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def _build_cli_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="CH-SIMS v2 导入：Raw + meta.csv → data/raw/{clip_id}/",
    )
    parser.add_argument(
        "--cfg",
        default="configs/pipeline/default.yaml",
        help="管线配置文件路径",
    )
    parser.add_argument("--meta_csv", default=None, help="CH-SIMS meta.csv 路径")
    parser.add_argument("--raw_root", default=None, help="Raw 源根目录")
    parser.add_argument(
        "--output_dir", default=None, help="输出根目录（默认: data/raw）"
    )
    parser.add_argument(
        "--processed_dir", default=None, help="processed 根目录（legacy 清理目标）"
    )
    parser.add_argument("--id_prefix", default=None, help="clip_id 数据集前缀")
    parser.add_argument(
        "--no-cleanup-legacy", action="store_true", help="跳过 legacy 冒烟产物清理"
    )
    parser.add_argument("--force", action="store_true", help="重建已存在的完整产物")
    parser.add_argument("--dry-run", action="store_true", help="只读预演，不写文件")
    return parser


def main() -> None:
    """CLI 入口（G9: CLI 参数覆盖 YAML 默认值）。"""
    args = _build_cli_parser().parse_args()
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )

    if not os.path.isfile(args.cfg):
        print(f"错误: 配置文件不存在: {args.cfg}", file=sys.stderr)
        sys.exit(1)
    cfg = OmegaConf.load(args.cfg)
    if "ch_sims" not in cfg:
        print(f"错误: 配置文件缺少 ch_sims 节: {args.cfg}", file=sys.stderr)
        sys.exit(1)
    cfg_dict = cast(dict[str, Any], OmegaConf.to_container(cfg.ch_sims, resolve=True))
    cli_overrides = {
        "meta_csv": args.meta_csv,
        "raw_root": args.raw_root,
        "output_dir": args.output_dir,
        "processed_dir": args.processed_dir,
        "id_prefix": args.id_prefix,
    }
    cfg_dict.update({k: v for k, v in cli_overrides.items() if v is not None})
    if args.no_cleanup_legacy:
        cfg_dict["cleanup_legacy"] = False
    if args.force:
        cfg_dict["force"] = True
    final_cfg = cast(DictConfig, OmegaConf.create(cfg_dict))

    try:
        report = ChSimsImporter(final_cfg).run(dry_run=args.dry_run)
    except ChSimsImportError as e:
        print(f"错误: {e}", file=sys.stderr)
        sys.exit(1)

    cleaned_raw = report["cleaned"]["raw"]
    cleaned_processed = report["cleaned"]["processed"]
    if args.dry_run:
        print(
            "dry-run: 将创建 %d，跳过 %d，失败 %d，损坏 %d；"
            "清理 raw %d 项、processed %d 项"
            % (
                report["created"],
                report["skipped"],
                report["failed"],
                report["corrupt_skipped"],
                len(cleaned_raw),
                len(cleaned_processed),
            )
        )
        return

    print(
        f"完成: {report['created']} 创建, {report['skipped']} 跳过, "
        f"{report['failed']} 失败, {report['corrupt_skipped']} 损坏跳过, "
        f"垃圾 {report['junk_ignored']}, 无标注 {report['unannotated_ignored']}, "
        f"清理 raw {len(cleaned_raw)} 项 / processed {len(cleaned_processed)} 项"
    )
    for err in report["errors"][:10]:
        print(f"  [{err['clip_id']}] {err['reason']} ({err['source']})")
    if report["errors"]:
        print(f"错误明细: 共 {len(report['errors'])} 条，见 import_report.json")
    sys.exit(1 if report["failed"] > 0 or report["corrupt_skipped"] > 0 else 0)


if __name__ == "__main__":
    main()
