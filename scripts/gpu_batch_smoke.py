"""GPU/CPU 分片并发冒烟：N=1/2/3 worker 对比跑批吞吐与资源占用。

用途：全量生产 preprocess 排期前，在**普通 WSL2 终端**（非沙箱、可访问 GPU）
实测不同并发 worker 数的墙钟/显存/RAM 峰值，据此决定分片数与执行设备。
详见 docs/reports/real-data-training-eval.md §8.3。

用法（仓库根目录，普通终端）：
    python scripts/gpu_batch_smoke.py coordinator --sample-size 48 --max-n 3

coordinator 会自动：确定性抽样（etk 为主 + 少量 cs2）→ 对 N=1..max_n 各跑一轮
（每轮按 N 均分样本、并发 N 个 worker 子进程）→ 采样 nvidia-smi/free → 汇总报告。
worker 模式由 coordinator 内部调用；也可单独运行：
    python scripts/gpu_batch_smoke.py worker --ids-file /tmp/x.json --tag t1
"""

# ruff: noqa: E402 — 解释器切换保护必须先于第三方依赖导入执行

from __future__ import annotations

import argparse
import csv
import json
import logging
import os
import shutil
import subprocess
import sys
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

# 启动保护：项目依赖安装在 .venv；用系统 python 直接运行时自动切换到 .venv 解释器。
_REEXEC_VENV_PY = Path(__file__).resolve().parents[1] / ".venv" / "bin" / "python"
if _REEXEC_VENV_PY.is_file() and os.path.realpath(sys.executable) != os.path.realpath(
    str(_REEXEC_VENV_PY)
):
    os.execv(str(_REEXEC_VENV_PY), [str(_REEXEC_VENV_PY), *sys.argv])

from omegaconf import DictConfig, OmegaConf

os.environ.setdefault("HF_HUB_OFFLINE", "1")

logging.basicConfig(
    level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s"
)
logger = logging.getLogger("gpu_batch_smoke")

ROOT = Path(__file__).resolve().parents[1]
RAW_ROOT = ROOT / "data" / "raw"
CNCVS_MANIFEST = ROOT / "data" / "cn-cvs" / "cncvs_speech_v1_manifest.json"

# 每 clip 的乐观耗时假设（秒），仅用于启动时的预计时长提示。
ASSUMED_CLIP_SECONDS = 10.0


# ---------------------------------------------------------------------------
# 抽样（确定性，覆盖 etk 15 组 + cs2 主要来源家族）
# ---------------------------------------------------------------------------


def _spread_pick(sorted_ids: list[str], k: int, rng_seed: int) -> list[str]:
    """从排序列表中等距确定性抽取 k 条（k <= len）。"""
    n = len(sorted_ids)
    k = min(k, n)
    if k == 0:
        return []
    # 用索引取整等距采样，偏移随 seed 微调以覆盖不同切面
    offset = rng_seed % max(n // max(k, 1), 1)
    picks = [sorted_ids[(offset + i * n // k) % n] for i in range(k)]
    # 去重保序（n 与 k 互质时可全异；兜底用集合）
    seen: set[str] = set()
    out: list[str] = []
    for cid in picks:
        if cid not in seen:
            seen.add(cid)
            out.append(cid)
    return out


def _family(cid: str) -> str:
    """从 cs2 clip 目录名推断来源家族（用于分层）。"""
    rest = cid[len("cs2_") :]
    for token in ("aqgy3", "aqgy4", "aqgy5", "csbgs2", "video_"):
        if rest.startswith(token):
            return token.rstrip("_")
    return "test"


def _cs2_quotas(n: int) -> dict[str, int]:
    """按家族池规模权重把 n 个 cs2 名额分配到五个主要家族（最大余数法）。"""
    weights = {
        "video": 0.33,
        "aqgy5": 0.25,
        "aqgy4": 0.22,
        "aqgy3": 0.12,
        "csbgs2": 0.08,
    }
    order = tuple(weights)
    raw = {fam: n * w for fam, w in weights.items()}
    quotas = {fam: int(raw[fam]) for fam in order}
    remain = n - sum(quotas.values())
    for fam in sorted(order, key=lambda f: raw[f] - int(raw[f]), reverse=True):
        if remain <= 0:
            break
        quotas[fam] += 1
        remain -= 1
    return quotas


def select_sample(sample_size: int, seed: int) -> list[str]:
    """确定性抽样：etk 占大头（跨 15 组），cs2 按家族配额少量补充。"""
    if not RAW_ROOT.is_dir():
        raise FileNotFoundError(f"raw 数据目录不存在: {RAW_ROOT}")

    etk_dirs = sorted(
        d.name for d in RAW_ROOT.iterdir() if d.is_dir() and d.name.startswith("etk_")
    )
    cs2_dirs = sorted(
        d.name for d in RAW_ROOT.iterdir() if d.is_dir() and d.name.startswith("cs2_")
    )
    if not etk_dirs or not cs2_dirs:
        raise RuntimeError("data/raw 下未找到 etk_*/cs2_* 目录")

    n_cs2 = min(sample_size, max(6, round(sample_size * 0.16)))
    cs2_quota = _cs2_quotas(n_cs2)

    # cs2：按家族配额抽样（配额不足时该族全取，剩余让给 etk）
    picked_cs2: list[str] = []
    for offset, fam in enumerate(cs2_quota, start=1):
        pool = [c for c in cs2_dirs if _family(c) == fam]
        picked_cs2.extend(_spread_pick(pool, cs2_quota[fam], seed + offset * 101))

    n_etk = sample_size - len(picked_cs2)

    # etk：按组等距抽样，组内配额均分剩余
    groups: dict[str, list[str]] = {}
    for cid in etk_dirs:
        groups.setdefault(cid.split("_")[1], []).append(cid)
    group_ids = sorted(groups)
    picked_etk: list[str] = []
    base, extra = divmod(n_etk, len(group_ids))
    for i, g in enumerate(group_ids):
        k = base + (1 if i < extra else 0)
        picked_etk.extend(_spread_pick(groups[g], k, seed + i))

    picked = sorted(set(picked_etk + picked_cs2))
    if len(picked) < min(sample_size, 12):
        raise RuntimeError(f"抽样不足: 仅 {len(picked)} 条")
    logger.info(
        "抽样 %d 条（etk %d + cs2 %d）", len(picked), len(picked_etk), len(picked_cs2)
    )
    return picked


def select_cncvs_sample(
    sample_size: int, seed: int
) -> tuple[list[str], dict[str, dict[str, Any]]]:
    """CN-CVS 确定性抽样：按 split 配额 + 跨说话人均衡。

    Returns:
        (clip_ids, meta)：meta[clip_id] 含 spkid / split / 源时长 t。
    """
    if not CNCVS_MANIFEST.is_file():
        raise FileNotFoundError(f"CN-CVS 清单不存在: {CNCVS_MANIFEST}")
    manifest = json.loads(CNCVS_MANIFEST.read_text(encoding="utf-8"))

    by_split: dict[str, dict[str, list[dict[str, Any]]]] = {
        "train": {},
        "val": {},
        "test": {},
    }
    for spk in manifest["speakers"]:
        split = spk["split"]
        for clip in spk["clips"]:
            by_split[split].setdefault(spk["spkid"], []).append(clip)

    # split 配额按清单占比（train 80.9% / val 10.2% / test 8.9%），每档至少 2 条
    n_test = max(2, round(sample_size * 0.089))
    n_val = max(2, round(sample_size * 0.102))
    n_train = max(0, sample_size - n_test - n_val)
    quotas = {"train": n_train, "val": n_val, "test": n_test}

    picked: list[str] = []
    meta: dict[str, dict[str, Any]] = {}
    for split, quota in quotas.items():
        speakers = by_split[split]
        speaker_ids = sorted(speakers)
        if not speaker_ids or quota <= 0:
            continue
        # 每个说话人先按目录内 clip 排序，再跨说话人轮转取，保证说话人多样性
        for sid in speaker_ids:
            speakers[sid] = sorted(speakers[sid], key=lambda c: c["clip_id"])
        cursor = {sid: 0 for sid in speaker_ids}
        offset = seed % len(speaker_ids)
        taken = 0
        while taken < quota:
            progressed = False
            for i in range(len(speaker_ids)):
                if taken >= quota:
                    break
                sid = speaker_ids[(offset + i) % len(speaker_ids)]
                clips = speakers[sid]
                idx = cursor[sid]
                if idx >= len(clips):
                    continue
                clip = clips[idx]
                cursor[sid] += 1
                clip_id = clip["clip_id"]
                if not (RAW_ROOT / clip_id).is_dir():
                    continue
                picked.append(clip_id)
                meta[clip_id] = {
                    "spkid": sid,
                    "split": split,
                    "t": float(clip.get("t") or 0.0),
                }
                taken += 1
                progressed = True
            if not progressed:
                break

    picked = sorted(set(picked))
    logger.info(
        "CN-CVS 抽样 %d 条（split: train %d / val %d / test %d，说话人 %d）",
        len(picked),
        sum(1 for c in picked if meta[c]["split"] == "train"),
        sum(1 for c in picked if meta[c]["split"] == "val"),
        sum(1 for c in picked if meta[c]["split"] == "test"),
        len({meta[c]["spkid"] for c in picked}),
    )
    if len(picked) < min(sample_size, 12):
        raise RuntimeError(f"CN-CVS 抽样不足: 仅 {len(picked)} 条")
    return picked, meta


def select_cs2video_sample(
    sample_size: int, seed: int
) -> tuple[list[str], dict[str, dict[str, Any]]]:
    """cs2_video 家族确定性抽样：跨家族（视频源）轮转，保证来源多样性。"""
    dirs = sorted(
        d.name
        for d in RAW_ROOT.iterdir()
        if d.is_dir() and d.name.startswith("cs2_video_")
    )
    if not dirs:
        raise RuntimeError("data/raw 下未找到 cs2_video_* 目录")

    families: dict[str, list[str]] = {}
    for cid in dirs:
        families.setdefault("_".join(cid.split("_")[:3]), []).append(cid)
    family_ids = sorted(families)
    cursor = {fid: 0 for fid in family_ids}
    offset = seed % len(family_ids)

    picked: list[str] = []
    while len(picked) < sample_size:
        progressed = False
        for i in range(len(family_ids)):
            if len(picked) >= sample_size:
                break
            fid = family_ids[(offset + i) % len(family_ids)]
            idx = cursor[fid]
            if idx >= len(families[fid]):
                continue
            picked.append(families[fid][idx])
            cursor[fid] += 1
            progressed = True
        if not progressed:
            break
    logger.info(
        "cs2_video 抽样 %d 条（家族 %d 个）",
        len(picked),
        len({"_".join(c.split("_")[:3]) for c in picked}),
    )
    return sorted(picked), {}


# ---------------------------------------------------------------------------
# Worker：单进程跑 ClipPreprocessor + 计时探针（逻辑源自评估期 eval_driver）
# ---------------------------------------------------------------------------


def _clip_key(path_like: Any) -> str | None:
    try:
        parts = Path(str(path_like)).parts
    except Exception:
        return None
    # 优先匹配 data/raw 下真实存在的 clip 目录，避免临时根目录（如 /tmp/cncvs_smoke）
    # 因前缀相同而被误判为 clip。
    for part in parts:
        if part.startswith(("cs2_", "etk_", "cncvs_")) and (RAW_ROOT / part).is_dir():
            return part
    for part in parts:
        if part.startswith(("cs2_", "etk_", "cncvs_")):
            return part
    return None


def _write_mock_summaries(clip_ids: Sequence[str], out_root: Path) -> None:
    """预写 mock 摘要，跳过真实 DeepSeek 调用（冒烟不测 LLM）。"""
    mock = {
        "emotion": "冒烟 mock（未调用 API）",
        "traits": ["冒烟"],
        "context": "分片并发冒烟样本",
    }
    for cid in clip_ids:
        d = out_root / cid
        d.mkdir(parents=True, exist_ok=True)
        (d / f"{cid}_summary.json").write_text(
            json.dumps(mock, ensure_ascii=False), encoding="utf-8"
        )


def _setup(clip_ids: Sequence[str], raw_root: Path, out_root: Path) -> None:
    """拷贝（cp）样本到临时根目录并预写 mock 摘要。"""
    for root in (raw_root, out_root):
        if root.exists():
            shutil.rmtree(root)
        root.mkdir(parents=True)
    for cid in clip_ids:
        src = RAW_ROOT / cid
        dst = raw_root / cid
        dst.mkdir()
        for fn in ("video.mp4", "audio.wav", "transcript.txt", "context.json"):
            f = src / fn
            if f.is_file():
                shutil.copy2(f, dst / fn)
        if not (dst / "video.mp4").is_file():
            raise RuntimeError(f"{cid}: 缺少 video.mp4")
    _write_mock_summaries(clip_ids, out_root)


def run_worker(
    clip_ids: Sequence[str], tag: str, out_root: Path, device: str
) -> dict[str, Any]:
    """单 worker：CPU/GPU 配置 + 计时探针 + 产物断言，返回汇总 dict。"""
    from src.data.asr_align import ASRAligner
    from src.data.blendshape_extract import BlendshapeExtractor
    from src.data.preprocess import ClipPreprocessor

    raw_root = out_root / f"raw_{tag}"
    proc_root = out_root / f"proc_{tag}"
    _setup(clip_ids, raw_root, proc_root)

    timings: dict[str, dict[str, float]] = {}

    # 阶段计时：preprocessor 内部方法
    for name in (
        "_extract_audio",
        "_separate_vocals",
        "_resample_audio",
        "_resample_video",
    ):
        orig = getattr(ClipPreprocessor, name)

        def make(name: str = name, orig: Any = orig) -> Any:
            def wrapped(self: Any, *a: Any, **k: Any) -> Any:
                t0 = time.monotonic()
                try:
                    return orig(self, *a, **k)
                finally:
                    added = False
                    for x in list(a) + list(k.values()):
                        if isinstance(x, (str, os.PathLike)):
                            key = _clip_key(x)
                            if key and not added:
                                timings.setdefault(key, {})[name] = timings.get(
                                    key, {}
                                ).get(name, 0.0) + (time.monotonic() - t0)
                                added = True

            return wrapped

        setattr(ClipPreprocessor, name, make())

    # 人脸统计：blendshape 提取器已将 FrameStats 暴露为 last_frame_stats（2026-09 重构），
    # 不再 monkeypatch 内部逐帧方法，避免与实现细节耦合。
    face_stats: dict[str, dict[str, int]] = {}

    for name, cls, meth in (
        ("blendshape", BlendshapeExtractor, "extract_to_file"),
        ("asr", ASRAligner, "align_to_file"),
    ):
        orig = getattr(cls, meth)

        def make(name: str = name, orig: Any = orig) -> Any:
            def wrapped(self: Any, *a: Any, **k: Any) -> Any:
                t0 = time.monotonic()
                try:
                    return orig(self, *a, **k)
                finally:
                    added = False
                    for x in a:
                        if isinstance(x, (str, os.PathLike)):
                            key = _clip_key(x)
                            if key and not added:
                                timings.setdefault(key, {})[name] = timings.get(
                                    key, {}
                                ).get(name, 0.0) + (time.monotonic() - t0)
                                added = True
                                if name == "blendshape":
                                    stats = getattr(self, "last_frame_stats", None)
                                    if stats is not None:
                                        face_stats[key] = {
                                            "frames": int(stats.total_frames),
                                            "valid": int(stats.valid_frames),
                                            "no_face": int(stats.no_face_frames),
                                            "multi_face": int(stats.multi_face_frames),
                                            "trimmed": int(
                                                stats.letterbox_trimmed_frames
                                            ),
                                            "tile_rescued": int(
                                                stats.tile_rescued_frames
                                            ),
                                        }

            return wrapped

        setattr(cls, meth, make())

    # CPU/GPU 配置：gpu 保持 YAML 默认（cuda/bfloat16）；cpu 覆盖为 cpu/float32
    class SmokePreprocessor(ClipPreprocessor):
        _full_cfg: DictConfig | None = None

        def _get_pipeline_cfg(self) -> DictConfig:
            if self._full_cfg is None:
                cfg = OmegaConf.load(str(ROOT / "configs/pipeline/default.yaml"))
                if device == "cpu":
                    cfg.asr_align.device = "cpu"
                    cfg.asr_align.dtype = "float32"
                type(self)._full_cfg = cfg
            return self._full_cfg

    full_cfg = OmegaConf.load(str(ROOT / "configs/pipeline/default.yaml"))
    pp = SmokePreprocessor(full_cfg.preprocess)
    t_start = time.monotonic()
    reports = pp.process(str(raw_root), str(proc_root))
    wall = time.monotonic() - t_start

    result = {
        "tag": tag,
        "clips": list(clip_ids),
        "wall_seconds": round(wall, 2),
        "reports": reports,
        "timings": timings,
        "face_stats": face_stats,
        "proc_root": str(proc_root),
    }
    (out_root / f"report_{tag}.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8"
    )
    ok = sum(1 for r in reports if r.get("status") == "ok")
    print(f"[worker {tag}] {ok}/{len(reports)} ok, wall={wall:.1f}s")
    return result


def _verify_products(result: dict[str, Any]) -> dict[str, int]:
    """轻量产物断言：vocals/blendshape/alignment 存在且非空（用于 QA 冒烟）。"""
    import json as _json

    proc_root = Path(result["proc_root"])
    counts = {"clips": 0, "vocals": 0, "blendshape": 0, "align_nonempty": 0}
    for r in result["reports"]:
        if r.get("status") != "ok":
            continue
        cid = r["clip_id"]
        d = proc_root / cid
        counts["clips"] += 1
        if (d / f"{cid}_vocals.wav").is_file():
            counts["vocals"] += 1
        if (d / f"{cid}_blendshape.npy").is_file():
            counts["blendshape"] += 1
        ap = d / f"{cid}_alignment.json"
        if ap.is_file():
            try:
                words = _json.loads(ap.read_text(encoding="utf-8"))
                if len(words) > 0:
                    counts["align_nonempty"] += 1
            except Exception:
                pass
    return counts


# ---------------------------------------------------------------------------
# Coordinator：抽样 → N 档并发 → 资源采样 → 汇总
# ---------------------------------------------------------------------------


def _sample_resources_loop(
    csv_path: Path, stop_file: Path, interval: float = 1.0
) -> None:
    """后台线程/进程采样 nvidia-smi 与 free，写入 CSV。"""

    def _cpu_snapshot() -> dict[str, tuple[int, int]]:
        snap: dict[str, tuple[int, int]] = {}
        with open("/proc/stat") as f:
            for line in f:
                if line.startswith("cpu") and line[3].isdigit():
                    parts = [int(x) for x in line.split()[1:]]
                    snap[line.split()[0]] = (sum(parts), parts[3] + parts[4])
        return snap

    with csv_path.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "epoch",
                "gpu_mem_mib",
                "gpu_util_pct",
                "ram_total_mib",
                "ram_used_mib",
                "busy_cores",
                "ac_online",
                "bat_status",
                "bat_capacity_pct",
            ]
        )
        prev_cpu = _cpu_snapshot()
        while not stop_file.exists():
            ac_online = _read_sysfs_int("/sys/class/power_supply/AC1/online")
            bat_status = _read_sysfs_text("/sys/class/power_supply/BAT1/status")
            bat_capacity = _read_sysfs_int("/sys/class/power_supply/BAT1/capacity")
            cur_cpu = _cpu_snapshot()
            busy_cores = 0.0
            for key, (total, idle) in cur_cpu.items():
                prev = prev_cpu.get(key)
                if prev is None:
                    continue
                d_total = total - prev[0]
                d_idle = idle - prev[1]
                if d_total > 0:
                    busy_cores += max(0.0, 1.0 - d_idle / d_total)
            prev_cpu = cur_cpu
            gpu = (
                subprocess.run(
                    [
                        "nvidia-smi",
                        "--query-gpu=memory.used,utilization.gpu",
                        "--format=csv,noheader,nounits",
                    ],
                    capture_output=True,
                    text=True,
                )
                .stdout.strip()
                .split(",")
            )
            gpu_mem = (
                int(gpu[0])
                if len(gpu) > 0 and gpu[0].strip().lstrip("-").isdigit()
                else -1
            )
            gpu_util = (
                int(gpu[1])
                if len(gpu) > 1 and gpu[1].strip().lstrip("-").isdigit()
                else -1
            )
            mem = subprocess.run(
                ["free", "-m"], capture_output=True, text=True
            ).stdout.splitlines()
            parts = mem[1].split() if len(mem) > 1 else []
            total = int(parts[1]) if len(parts) > 1 else -1
            used = int(parts[2]) if len(parts) > 2 else -1
            w.writerow(
                [
                    time.time(),
                    gpu_mem,
                    gpu_util,
                    total,
                    used,
                    round(busy_cores, 2),
                    ac_online,
                    bat_status,
                    bat_capacity,
                ]
            )
            f.flush()
            time.sleep(interval)


def _read_sysfs_int(path: str) -> int:
    """读取 sysfs 整数值；不可用（如非 Linux/无电池）返回 -1。"""
    try:
        return int(Path(path).read_text().strip())
    except Exception:
        return -1


def _read_sysfs_text(path: str) -> str:
    """读取 sysfs 文本值；不可用返回空串。"""
    try:
        return Path(path).read_text().strip()
    except Exception:
        return ""


def run_coordinator(
    sample_size: int,
    max_n: int,
    out_root: Path,
    keep: bool,
    device: str,
    seed: int,
    dataset: str = "mix",
    mode: str = "serial",
    audio_workers: int = 1,
) -> None:
    if dataset == "cncvs":
        ids, sample_meta = select_cncvs_sample(sample_size, seed)
    elif dataset == "cs2video":
        ids, sample_meta = select_cs2video_sample(sample_size, seed)
    else:
        ids, sample_meta = select_sample(sample_size, seed), {}
    ids_file = out_root / "sample_ids.json"
    out_root.mkdir(parents=True, exist_ok=True)
    ids_file.write_text(json.dumps(ids, ensure_ascii=False), encoding="utf-8")
    if sample_meta:
        (out_root / "sample_meta.json").write_text(
            json.dumps(sample_meta, ensure_ascii=False, indent=1), encoding="utf-8"
        )

    logger.info("抽样 %d 条 -> %s", len(ids), ids_file)
    per_clip = ASSUMED_CLIP_SECONDS
    sum_clip_runs = sum((len(ids) + n - 1) // n for n in range(1, max_n + 1))
    logger.info(
        "预计总墙钟 ≈ %.0f–%.0f 分钟（按 %.1fs/clip + 每轮启动 ~1 分钟）",
        sum_clip_runs * per_clip / 60,
        sum_clip_runs * per_clip / 60 + max_n,
    )

    summary: dict[str, Any] = {
        "device": device,
        "dataset": dataset,
        "mode": mode,
        "sample_size": len(ids),
        "sample_source_seconds": round(
            sum(m.get("t", 0.0) for m in sample_meta.values()), 2
        )
        if sample_meta
        else None,
        "runs": [],
    }
    if mode == "split":
        _run_split_rounds(ids, out_root, keep, max_n, audio_workers, summary)
        return
    for n in range(1, max_n + 1):
        logger.info(
            "===== N=%d workers（每 worker ~%d 条）=====", n, (len(ids) + n - 1) // n
        )
        # 轮询均分，保证各 worker 来源家族/帧数相对均衡
        shards: list[list[str]] = [[] for _ in range(n)]
        for i, cid in enumerate(ids):
            shards[i % n].append(cid)

        stop_file = out_root / f"stop_n{n}"
        res_csv = out_root / f"resources_n{n}.csv"
        if stop_file.exists():
            stop_file.unlink()
        sampler = subprocess.Popen(
            [
                sys.executable,
                str(Path(__file__).resolve()),
                "sampler",
                str(res_csv),
                str(stop_file),
            ],
            cwd=str(ROOT),
        )
        t_run0 = time.monotonic()
        procs: list[subprocess.Popen[str]] = []
        for i, shard in enumerate(shards):
            if not shard:
                continue
            ids_f = out_root / f"ids_n{n}_{i}.json"
            ids_f.write_text(json.dumps(shard), encoding="utf-8")
            tag = f"n{n}_w{i}"
            procs.append(
                subprocess.Popen(
                    [
                        sys.executable,
                        str(Path(__file__).resolve()),
                        "worker",
                        "--ids-file",
                        str(ids_f),
                        "--tag",
                        tag,
                        "--out-root",
                        str(out_root),
                        "--device",
                        device,
                    ],
                    cwd=str(ROOT),
                )
            )
        for p in procs:
            p.wait()
        wall_n = time.monotonic() - t_run0
        stop_file.touch()
        sampler.wait(timeout=15)

        worker_results: list[dict[str, Any]] = []
        for i, shard in enumerate(shards):
            if not shard:
                continue
            rp = out_root / f"report_n{n}_w{i}.json"
            if rp.is_file():
                worker_results.append(json.loads(rp.read_text(encoding="utf-8")))
        ok_total = sum(
            1
            for r in worker_results
            for rep in r["reports"]
            if rep.get("status") == "ok"
        )
        resource_stats = _resource_stats(res_csv)
        run_summary = {
            "n": n,
            "wall_seconds": round(wall_n, 1),
            "clips": len(ids),
            "ok": ok_total,
            "worker_walls": [w["wall_seconds"] for w in worker_results],
            **resource_stats,
            "per_clip_seconds": round(wall_n / len(ids), 2),
            "products": [_verify_products(w) for w in worker_results],
        }
        summary["runs"].append(run_summary)
        logger.info(
            "N=%d wall=%.0fs ok=%d/%d per_clip≈%.2fs peak_gpu=%dMiB",
            n,
            wall_n,
            ok_total,
            len(ids),
            run_summary["per_clip_seconds"],
            resource_stats["peak_gpu_mem_mib"],
        )
        # 每轮结束清理大产物目录（除非 --keep）
        if not keep:
            for i, shard in enumerate(shards):
                if not shard:
                    continue
                for root_name in (f"raw_n{n}_w{i}", f"proc_n{n}_w{i}"):
                    d = out_root / root_name
                    if d.exists():
                        shutil.rmtree(d)

    out_file = out_root / "summary.json"
    out_file.write_text(
        json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8"
    )
    print(f"\n汇总报告: {out_file}")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def _prepare_raw_farm(clip_ids: Sequence[str], raw_root: Path) -> None:
    """split 标定用输入农场：复制样本 clip（不写 mock 摘要，走真实确定性摘要）。"""
    if raw_root.exists():
        shutil.rmtree(raw_root)
    raw_root.mkdir(parents=True)
    for cid in clip_ids:
        src = RAW_ROOT / cid
        dst = raw_root / cid
        dst.mkdir()
        for fn in ("video.mp4", "audio.wav", "transcript.txt", "context.json"):
            f = src / fn
            if f.is_file():
                shutil.copy2(f, dst / fn)
        if not (dst / "video.mp4").is_file():
            raise RuntimeError(f"{cid}: 缺少 video.mp4")


def _peak_gpu_and_ac(csv_path: Path) -> tuple[int, list[str]]:
    """从资源采样 CSV 读取显存峰值与 AC 状态取值。"""
    peak_gpu = -1
    ac_values: set[str] = set()
    if csv_path.is_file():
        with csv_path.open() as f:
            for row in csv.DictReader(f):
                value = int(row["gpu_mem_mib"])
                if value > peak_gpu:
                    peak_gpu = value
                if row.get("ac_online") is not None:
                    ac_values.add(row["ac_online"])
    return peak_gpu, sorted(ac_values)


def _resource_stats(csv_path: Path) -> dict[str, Any]:
    """从资源采样 CSV 读取显存/RAM 峰值与 CPU 忙碌核数统计。"""
    peak_gpu = -1
    peak_ram = -1
    busy: list[float] = []
    ac_values: set[str] = set()
    if csv_path.is_file():
        with csv_path.open() as f:
            for row in csv.DictReader(f):
                value = int(row["gpu_mem_mib"])
                if value > peak_gpu:
                    peak_gpu = value
                ram = int(row.get("ram_used_mib", -1))
                if ram > peak_ram:
                    peak_ram = ram
                if row.get("busy_cores") not in (None, ""):
                    busy.append(float(row["busy_cores"]))
                if row.get("ac_online") is not None:
                    ac_values.add(row["ac_online"])
    return {
        "peak_gpu_mem_mib": peak_gpu,
        "peak_ram_mib": peak_ram,
        "mean_busy_cores": round(sum(busy) / len(busy), 2) if busy else None,
        "max_busy_cores": max(busy) if busy else None,
        "ac_online_seen": sorted(ac_values),
    }


def _run_split_rounds(
    ids: list[str],
    out_root: Path,
    keep: bool,
    max_n: int,
    audio_workers: int,
    summary: dict[str, Any],
) -> None:
    """split 标定：对 V=1..max_n 各跑一轮阶段级并行（同一批样本、独立输出根）。"""
    raw_root = out_root / "split_raw"
    _prepare_raw_farm(ids, raw_root)

    for video_workers in range(1, max_n + 1):
        logger.info(
            "===== split：video_workers=%d / audio_workers=%d =====",
            video_workers,
            audio_workers,
        )
        proc_root = out_root / f"split_proc_v{video_workers}"
        if proc_root.exists():
            shutil.rmtree(proc_root)
        stop_file = out_root / f"stop_split_v{video_workers}"
        res_csv = out_root / f"resources_split_v{video_workers}.csv"
        if stop_file.exists():
            stop_file.unlink()
        sampler = subprocess.Popen(
            [
                sys.executable,
                str(Path(__file__).resolve()),
                "sampler",
                str(res_csv),
                str(stop_file),
            ],
            cwd=str(ROOT),
        )
        cmd = [
            sys.executable,
            "-m",
            "src.data.preprocess",
            str(raw_root),
            "-o",
            str(proc_root),
            "--cfg",
            str(ROOT / "configs/pipeline/default.yaml"),
            "--mode",
            "split",
            "--video-workers",
            str(video_workers),
            "--audio-workers",
            str(audio_workers),
        ]
        t_run0 = time.monotonic()
        result = subprocess.run(cmd, cwd=str(ROOT), capture_output=True, text=True)
        wall = time.monotonic() - t_run0
        stop_file.touch()
        sampler.wait(timeout=15)
        if result.returncode != 0:
            logger.error(
                "split 运行返回码 %s：%s", result.returncode, result.stderr[-500:]
            )

        run_report: dict[str, Any] = {}
        split_report_path = proc_root / "preprocess_split_run.json"
        if split_report_path.is_file():
            run_report = json.loads(split_report_path.read_text(encoding="utf-8"))
        resource_stats = _resource_stats(res_csv)
        run_summary = {
            "n": video_workers,
            "wall_seconds": round(wall, 1),
            "clips": len(ids),
            "ok": run_report.get("succeeded", 0),
            "per_clip_seconds": round(wall / len(ids), 2),
            **resource_stats,
            "restarts": run_report.get("restarts"),
            "unfinished": run_report.get("unfinished", []),
            "returncode": result.returncode,
        }
        summary["runs"].append(run_summary)
        logger.info(
            "split V=%d wall=%.0fs ok=%s/%d per_clip≈%.2fs peak_gpu=%dMiB restarts=%s unfinished=%d",
            video_workers,
            wall,
            run_summary["ok"],
            len(ids),
            run_summary["per_clip_seconds"],
            resource_stats["peak_gpu_mem_mib"],
            run_summary["restarts"],
            len(run_summary["unfinished"]),
        )
        if not keep:
            shutil.rmtree(proc_root, ignore_errors=True)

    (out_root / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8"
    )
    print(f"\n汇总报告: {out_root / 'summary.json'}")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(description="GPU/CPU 分片并发冒烟")
    sub = parser.add_subparsers(dest="command", required=True)

    p_coord = sub.add_parser("coordinator", help="抽样并按 N=1..max_n 跑并发对比")
    p_coord.add_argument(
        "--sample-size", type=int, default=48, help="抽样 clip 数（默认 48）"
    )
    p_coord.add_argument(
        "--dataset",
        default="mix",
        choices=("mix", "cncvs", "cs2video"),
        help="抽样口径：mix=etk+cs2（默认）；cncvs=CN-CVS 分层；cs2video=仅 cs2_video 家族",
    )
    p_coord.add_argument(
        "--mode",
        default="serial",
        choices=("serial", "split"),
        help="执行模式：serial=逐 clip 全管线（默认，现有口径）；split=阶段级并行池",
    )
    p_coord.add_argument(
        "--audio-workers",
        type=int,
        default=1,
        help="split 模式的音频（GPU）worker 数（默认 1）",
    )
    p_coord.add_argument(
        "--max-n", type=int, default=3, help="最大并发 worker 数（默认 3）"
    )
    p_coord.add_argument("--device", default="gpu", choices=("gpu", "cpu"))
    p_coord.add_argument("--seed", type=int, default=20260906)
    p_coord.add_argument(
        "--out-root", default="/tmp/gpu_batch_smoke", help="产物根目录"
    )
    p_coord.add_argument(
        "--keep", action="store_true", help="保留各 worker 的 raw/proc 产物"
    )

    p_worker = sub.add_parser("worker", help="单 worker（coordinator 内部调用）")
    p_worker.add_argument("--ids-file", required=True)
    p_worker.add_argument("--tag", required=True)
    p_worker.add_argument("--device", default="gpu", choices=("gpu", "cpu"))
    p_worker.add_argument("--out-root", default="/tmp/gpu_batch_smoke")

    p_sampler = sub.add_parser("sampler", help="资源采样进程（coordinator 内部调用）")
    p_sampler.add_argument("csv_path")
    p_sampler.add_argument("stop_file")

    args = parser.parse_args()
    if args.command == "coordinator":
        run_coordinator(
            sample_size=args.sample_size,
            max_n=args.max_n,
            out_root=Path(args.out_root),
            keep=args.keep,
            device=args.device,
            seed=args.seed,
            dataset=args.dataset,
            mode=args.mode,
            audio_workers=args.audio_workers,
        )
    elif args.command == "worker":
        os.chdir(str(ROOT))
        sys.path.insert(0, str(ROOT))
        ids = json.loads(Path(args.ids_file).read_text(encoding="utf-8"))
        result = run_worker(ids, args.tag, Path(args.out_root), args.device)
        counts = _verify_products(result)
        print(f"[worker {args.tag}] products={counts}")
    elif args.command == "sampler":
        _sample_resources_loop(Path(args.csv_path), Path(args.stop_file))


if __name__ == "__main__":
    main()
