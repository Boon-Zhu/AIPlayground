"""预处理片段生命周期：结果、证据、恢复、重试、迁移与审阅发布。

调度器仅执行 ``needs_stage`` 指定的工作并提交执行结果。查询方通过
``read_batch`` 读取结果，不能以媒体存在或没有失败记录推定成功。
"""

from __future__ import annotations

import copy
import json
import math
import os
import shutil
import tempfile
import uuid
import wave
from contextlib import contextmanager
from dataclasses import dataclass, replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator, Protocol, Sequence

from src.data.failure_review import atomic_json, exclusive_lock, publish_snapshot
from src.data.fingerprints import canonical_sha256, file_sha256
from src.data.text_provenance import summary_is_current, summary_source_fingerprint

AV_FAILURE_CATEGORIES = (
    "全帧无人脸",
    "连续缺失超限",
    "多人脸占比超限",
    "时间对齐信号为空",
    "有效帧占比不足",
    "其他",
)
SUMMARY_FAILURE_CATEGORY = "文本摘要失败"
STATE_DIRECTORY = ".preprocess_lifecycle"
_SELECTION_FILENAME = "selection.json"
_ROLES = ("video", "audio", "summary")
_STAGE_ARTIFACTS = {
    "video": {"blendshape"},
    "audio": {"audio", "alignment"},
    "summary": {"summary"},
}
_OUTCOMES = {"success", "av_failure", "summary_failure", "unconfirmed", "incomplete"}


class LifecycleError(RuntimeError):
    """状态、证据或持久化契约错误。"""


class MigrationRequired(LifecycleError):
    """旧批次需要显式导入，查询和普通续跑不自动迁移。"""


class SourceChanged(LifecycleError):
    """输入或生产配置改变，必须使用新输出目录整批运行。"""


class PreprocessQualityError(Exception):
    """预处理质量门拒绝结果。"""

    def __init__(self, step: str, category: str, message: str) -> None:
        super().__init__(message)
        self.step = step
        self.category = category


def categorize_failure(exc: BaseException) -> tuple[str, str]:
    """统一音视频异常分类。"""
    if isinstance(exc, PreprocessQualityError):
        return exc.step, exc.category
    for fragment, step, category in (
        ("未检出人脸", "blendshape", "全帧无人脸"),
        ("连续缺失帧", "blendshape", "连续缺失超限"),
        ("多人脸帧占比", "blendshape", "多人脸占比超限"),
        ("时间对齐信号为空", "asr_align", "时间对齐信号为空"),
        ("有效帧占比", "blendshape", "有效帧占比不足"),
    ):
        if fragment in str(exc):
            return step, category
    return "其他", "其他"


class ClipSource(Protocol):
    clip_id: str
    video_path: Path
    audio_path: Path | None
    transcript_path: Path | None
    context_path: Path | None
    transcript: str
    dialogue_context: str
    character_overview: str


@dataclass(frozen=True)
class ClipResult:
    clip_id: str
    outcome: str
    issues: tuple[dict[str, Any], ...]
    finished: bool
    report: dict[str, Any]
    stages: dict[str, dict[str, Any]]


@dataclass(frozen=True)
class BatchResult:
    batch_id: str
    revision: str
    clips: dict[str, ClipResult]

    @property
    def complete(self) -> bool:
        return all(clip.finished for clip in self.clips.values())

    @property
    def unfinished_ids(self) -> list[str]:
        return [key for key, clip in self.clips.items() if not clip.finished]

    @property
    def failed_ids(self) -> set[str]:
        """所有尚未确认成功的片段，包含未完成与证据不足。"""
        return {key for key, clip in self.clips.items() if clip.outcome != "success"}


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _identifier(value: str) -> str:
    if (
        not isinstance(value, str)
        or not value
        or value in (".", "..")
        or Path(value).name != value
        or "/" in value
        or "\\" in value
    ):
        raise LifecycleError(f"非法片段 ID: {value!r}")
    return value


def _read_json(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise LifecycleError(f"状态无法读取: {path}: {exc}") from exc
    if not isinstance(value, dict):
        raise LifecycleError(f"状态不是 JSON object: {path}")
    return value


def _metadata(root: Path) -> dict[str, Any]:
    value = _read_json(root / STATE_DIRECTORY / "batch.json")
    if (
        type(value.get("schema_version")) is not int
        or value["schema_version"] != 1
        or not isinstance(value.get("batch_id"), str)
    ):
        raise LifecycleError("批次状态版本或身份无效")
    try:
        uuid.UUID(value["batch_id"])
    except ValueError as exc:
        raise LifecycleError("批次身份无效") from exc
    clips = value.get("sources")
    if not isinstance(clips, dict) or not clips:
        raise LifecycleError("批次缺少来源清单")
    for cid, digest in clips.items():
        _identifier(cid)
        if not isinstance(digest, str) or len(digest) != 64:
            raise LifecycleError("批次来源指纹无效")
    if value.get("migration") not in ("none", "pending", "complete"):
        raise LifecycleError("批次迁移状态无效")
    if (
        not isinstance(value.get("config_digest"), str)
        or len(value["config_digest"]) != 64
    ):
        raise LifecycleError("批次生产配置指纹无效")
    return value


def _empty_state(cid: str) -> dict[str, Any]:
    return {
        "schema_version": 1,
        "clip_id": cid,
        "stages": {},
        "issues": [],
        "history": [],
        "outcome": "incomplete",
        "finished": False,
        "retry_pending": False,
    }


def _load_state(root: Path, cid: str) -> dict[str, Any]:
    path = root / STATE_DIRECTORY / "clips" / f"{_identifier(cid)}.json"
    if not path.exists():
        return _empty_state(cid)
    value = _read_json(path)
    if (
        type(value.get("schema_version")) is not int
        or value["schema_version"] != 1
        or value.get("clip_id") != cid
    ):
        raise LifecycleError(f"片段状态版本或 ID 无效: {path}")
    if (
        value.get("outcome") not in _OUTCOMES
        or not isinstance(value.get("finished"), bool)
        or not isinstance(value.get("retry_pending"), bool)
    ):
        raise LifecycleError(f"片段状态结果无效: {path}")
    if (
        not isinstance(value.get("stages"), dict)
        or not isinstance(value.get("issues"), list)
        or not isinstance(value.get("history"), list)
    ):
        raise LifecycleError(f"片段状态结构无效: {path}")
    for role, stage in value["stages"].items():
        if (
            role not in _ROLES
            or not isinstance(stage, dict)
            or stage.get("status") not in ("ok", "error", "unconfirmed")
        ):
            raise LifecycleError(f"阶段状态无效: {path}")
        if not isinstance(stage.get("steps", {}), dict) or not all(
            isinstance(key, str) and isinstance(name, str)
            for key, name in stage.get("steps", {}).items()
        ):
            raise LifecycleError(f"阶段产物路径结构无效: {path}")
        if stage["status"] == "ok":
            artifacts = stage.get("artifacts")
            if (
                not isinstance(artifacts, dict)
                or not artifacts
                or not all(
                    isinstance(item, dict)
                    and isinstance(item.get("path"), str)
                    and isinstance(item.get("sha256"), str)
                    and len(item["sha256"]) == 64
                    for item in artifacts.values()
                )
            ):
                raise LifecycleError(f"成功阶段缺少产物指纹: {path}")
            if not _STAGE_ARTIFACTS[role].issubset(artifacts) or not _STAGE_ARTIFACTS[
                role
            ].issubset(stage.get("steps", {})):
                raise LifecycleError(f"成功阶段缺少必要产物: {path}")
    for issue in value["issues"]:
        if not isinstance(issue, dict) or not all(
            isinstance(issue.get(k), str) and issue[k]
            for k in ("stage", "kind", "category", "message")
        ):
            raise LifecycleError(f"片段问题记录无效: {path}")
        if issue["kind"] not in ("processing_failure", "unconfirmed_state"):
            raise LifecycleError(f"片段问题类型无效: {path}")
    if value["outcome"] == "success" and (
        value["issues"]
        or not value["finished"]
        or any(value["stages"].get(role, {}).get("status") != "ok" for role in _ROLES)
    ):
        raise LifecycleError(f"成功结果与阶段证据矛盾: {path}")
    if value["outcome"] not in ("success", "incomplete") and not value["issues"]:
        raise LifecycleError(f"失败或未知结果缺少原因: {path}")
    if value["retry_pending"] and value["finished"]:
        raise LifecycleError(f"重试结果完成状态矛盾: {path}")
    if value["outcome"] == "incomplete" and value["finished"]:
        raise LifecycleError(f"未完成结果完成状态矛盾: {path}")
    return value


def _clip_result(state: dict[str, Any]) -> ClipResult:
    steps: dict[str, str] = {}
    for stage in state["stages"].values():
        steps.update(stage.get("steps", {}))
    report: dict[str, Any] = {
        "clip_id": state["clip_id"],
        "status": "ok"
        if state["outcome"] == "success"
        else "error"
        if state["finished"] or state["issues"]
        else "incomplete",
        "outcome": state["outcome"],
        "steps": steps,
    }
    if state["issues"]:
        issue = state["issues"][0]
        report.update(
            step=issue["stage"], category=issue["category"], error=issue["message"]
        )
    if "video" in state["stages"]:
        report["stats"] = copy.deepcopy(state["stages"]["video"].get("stats"))
    return ClipResult(
        state["clip_id"],
        state["outcome"],
        tuple(copy.deepcopy(state["issues"])),
        state["finished"],
        report,
        {
            role: {
                key: copy.deepcopy(value)
                for key, value in stage.items()
                if key != "artifacts"
            }
            for role, stage in state["stages"].items()
        },
    )


def _batch_result(
    meta: dict[str, Any], states: dict[str, dict[str, Any]]
) -> BatchResult:
    return BatchResult(
        meta["batch_id"],
        canonical_sha256(states),
        {cid: _clip_result(state) for cid, state in sorted(states.items())},
    )


def read_batch(output_dir: str | Path) -> BatchResult:
    """仅读取模块状态；不扫描媒体、不迁移、不将缺失状态放行为成功。"""
    root = Path(output_dir)
    if not (root / STATE_DIRECTORY / "batch.json").exists():
        if root.is_dir() and any(p.name != STATE_DIRECTORY for p in root.iterdir()):
            raise MigrationRequired(
                f"批次尚未迁移，请显式运行 --migrate-legacy: {root}"
            )
        raise LifecycleError(f"批次尚未建立: {root}")
    meta = _metadata(root)
    if meta["migration"] == "pending":
        raise MigrationRequired(f"旧批次迁移未完成，请继续 --migrate-legacy: {root}")
    return _batch_result(meta, {cid: _load_state(root, cid) for cid in meta["sources"]})


def _selection(root: Path) -> dict[str, Any]:
    value = _read_json(root / STATE_DIRECTORY / _SELECTION_FILENAME)
    if (
        type(value.get("schema_version")) is not int
        or value["schema_version"] != 1
        or value.get("kind") != "selection"
        or not isinstance(value.get("clips"), dict)
        or not value["clips"]
    ):
        raise LifecycleError("派生数据集来源引用结构或版本无效")
    for cid, ref in value["clips"].items():
        _identifier(cid)
        if (
            not isinstance(ref, dict)
            or not all(
                isinstance(ref.get(key), str) and ref[key]
                for key in ("source_root", "batch_id", "result_fingerprint")
            )
            or not Path(ref["source_root"]).is_absolute()
            or not isinstance(ref.get("steps"), dict)
        ):
            raise LifecycleError("派生数据集来源引用无效")
        for role, steps in ref["steps"].items():
            if role not in _ROLES or not isinstance(steps, dict):
                raise LifecycleError("派生数据集产物映射无效")
            if not _STAGE_ARTIFACTS[role].issubset(steps):
                raise LifecycleError("派生数据集缺少必要产物映射")
            for label, name in steps.items():
                if (
                    not isinstance(label, str)
                    or not isinstance(name, str)
                    or Path(name).is_absolute()
                    or ".." in Path(name).parts
                    or len(Path(name).parts) != 2
                    or Path(name).parts[0] != cid
                ):
                    raise LifecycleError("派生数据集产物路径越界")
        if set(ref["steps"]) != set(_ROLES):
            raise LifecycleError("派生数据集缺少成功阶段映射")
    return value


def _selection_source(root: Path, cid: str) -> tuple[str, str, dict[str, Any]]:
    meta = _metadata(root)
    if meta["migration"] == "pending":
        raise MigrationRequired(f"来源批次迁移未完成: {root}")
    if cid not in meta["sources"]:
        raise LifecycleError(f"来源批次不存在片段: {cid}")
    state = _load_state(root, cid)
    if state["outcome"] != "success":
        raise LifecycleError(f"来源片段不是已确认成功: {cid}")
    fingerprint = canonical_sha256(
        {key: state[key] for key in ("outcome", "finished", "stages", "issues")}
    )
    return meta["batch_id"], fingerprint, state


def read_results(root: str | Path) -> dict[str, ClipResult]:
    """查询真实批次或派生集；派生集只引用源结果，不拥有处理状态。"""
    root = Path(root).resolve()
    selection_path = root / STATE_DIRECTORY / _SELECTION_FILENAME
    if not selection_path.exists():
        return read_batch(root).clips
    if (root / STATE_DIRECTORY / "batch.json").exists():
        raise LifecycleError("目录同时声明批次和派生集，身份冲突")
    result: dict[str, ClipResult] = {}
    for cid, ref in _selection(root)["clips"].items():
        batch_id, fingerprint, state = _selection_source(Path(ref["source_root"]), cid)
        if batch_id != ref["batch_id"] or fingerprint != ref["result_fingerprint"]:
            raise LifecycleError(f"派生数据集来源身份或结果已改变: {cid}")
        clip = _clip_result(state)
        stages = copy.deepcopy(clip.stages)
        steps: dict[str, str] = {}
        for role in stages:
            selected = {
                label: str(root / name)
                for label, name in ref["steps"].get(role, {}).items()
            }
            stages[role]["steps"] = selected
            steps.update(selected)
        result[cid] = replace(
            clip, stages=stages, report={**clip.report, "steps": steps}
        )
    return result


def register_selection(output_root: str | Path, sources: dict[str, str | Path]) -> None:
    """核验实际选出的媒体并登记源结果引用；不复制权威状态或允许重试。"""
    root = Path(output_root).resolve()
    if not sources or not root.is_dir():
        raise LifecycleError("派生数据集目录不存在或选择为空")
    with exclusive_lock(root / STATE_DIRECTORY / ".writer.lock"):
        target = root / STATE_DIRECTORY / _SELECTION_FILENAME
        if target.exists() or (root / STATE_DIRECTORY / "batch.json").exists():
            raise LifecycleError("输出已有生命周期身份，请使用新目录建立派生数据集")
        references: dict[str, Any] = {}
        for cid, source in sorted(sources.items()):
            _identifier(cid)
            source_root = Path(source).resolve()
            if (source_root / STATE_DIRECTORY / _SELECTION_FILENAME).exists():
                read_results(source_root)
                prior = _selection(source_root)["clips"].get(cid)
                if prior is None:
                    raise LifecycleError(f"来源派生集不存在片段: {cid}")
                source_root = Path(prior["source_root"])
            batch_id, fingerprint, state = _selection_source(source_root, cid)
            selected: dict[str, dict[str, str]] = {}
            for role, stage in state["stages"].items():
                selected[role] = {}
                for label, artifact in stage["artifacts"].items():
                    destination = root / cid / Path(artifact["path"]).name
                    if label == "summary_provenance" and not destination.exists():
                        continue
                    if (
                        not destination.is_file()
                        or file_sha256(destination) != artifact["sha256"]
                    ):
                        raise LifecycleError(
                            f"派生产物与来源成功证据不一致: {destination}"
                        )
                    selected[role][label] = str(destination.relative_to(root))
            references[cid] = {
                "source_root": str(source_root),
                "batch_id": batch_id,
                "result_fingerprint": fingerprint,
                "steps": selected,
            }
        atomic_json(
            target, {"schema_version": 1, "kind": "selection", "clips": references}
        )


def _source_digest(clip: ClipSource) -> str:
    files: dict[str, str | None] = {}
    for label, path in (
        ("video", clip.video_path),
        ("audio", clip.audio_path),
        ("transcript", clip.transcript_path),
        ("context", clip.context_path),
    ):
        if path is not None and not Path(path).is_file():
            raise SourceChanged(f"来源文件缺失，保留旧批次并使用新目录: {path}")
        files[label] = file_sha256(Path(path)) if path is not None else None
    return canonical_sha256(
        {
            "files": files,
            "transcript": clip.transcript,
            "dialogue_context": clip.dialogue_context,
            "character_overview": clip.character_overview,
        }
    )


def _archive_record(source: Path, target: Path) -> None:
    """旧文本证据原字节原子归档；重启不会留下半份唯一快照。"""
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists():
        if file_sha256(source) != file_sha256(target):
            raise LifecycleError(f"迁移期间旧记录改变: {source}")
        return
    descriptor, temporary = tempfile.mkstemp(
        prefix=f".{target.name}.", dir=target.parent
    )
    try:
        with os.fdopen(descriptor, "wb") as destination, source.open("rb") as stream:
            shutil.copyfileobj(stream, destination)
            destination.flush()
            os.fsync(destination.fileno())
        os.replace(temporary, target)
        directory = os.open(target.parent, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(directory)
        finally:
            os.close(directory)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def _legacy_ids(root: Path, checkpoint_filename: str) -> set[str]:
    """仅盘点旧记录和产物名称，避免子集迁移遗漏已知历史片段。"""
    found: set[str] = set()
    for filename, keys in (
        (checkpoint_filename, None),
        ("preprocess_report.json", ("clips",)),
        ("preprocess_failures.json", ("av_failures", "llm_failures")),
    ):
        path = root / filename
        if not path.is_file():
            continue
        try:
            value = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue  # 损坏证据由迁移规则标记未知。
        if keys is None:
            if isinstance(value, list):
                found.update(_identifier(cid) for cid in value if isinstance(cid, str))
        elif isinstance(value, dict):
            for key in keys:
                if isinstance(value.get(key), list):
                    found.update(
                        _identifier(row["clip_id"])
                        for row in value[key]
                        if isinstance(row, dict) and isinstance(row.get("clip_id"), str)
                    )
    for directory in root.iterdir():
        if (
            directory.is_dir()
            and not directory.name.startswith(".")
            and any(directory.glob(f"{directory.name}_*"))
        ):
            found.add(_identifier(directory.name))
    return found


class PreprocessLifecycle:
    """共享生命周期；外层调度器不得自行判定质量门或修改状态文件。"""

    def __init__(
        self,
        output_dir: str | Path,
        *,
        review_root: str | Path,
        min_valid_frame_ratio: float,
        checkpoint_filename: str = "preprocess_checkpoint.json",
        summary_config: dict[str, Any] | None = None,
        processing_config: dict[str, Any] | None = None,
    ) -> None:
        if (
            not math.isfinite(min_valid_frame_ratio)
            or not 0 <= min_valid_frame_ratio <= 1
        ):
            raise ValueError("min_valid_frame_ratio 必须在 [0, 1]")
        self.output_dir = Path(output_dir).resolve()
        self.review_root = Path(review_root).resolve()
        self.min_valid_frame_ratio = min_valid_frame_ratio
        self.checkpoint_filename = _identifier(checkpoint_filename)
        self.summary_config = summary_config or {}
        self.processing_config = processing_config or {}
        self._meta: dict[str, Any] = {}
        self._states: dict[str, dict[str, Any]] = {}
        self._clips: dict[str, ClipSource] = {}
        self._active: set[str] = set()
        self._locked = False
        self.snapshot_path: Path | None = None

    @contextmanager
    def batch(
        self,
        clips: Sequence[ClipSource],
        *,
        retry_ids: Sequence[str] = (),
        migrate_legacy: bool = False,
    ) -> Iterator[PreprocessLifecycle]:
        """恢复已保存结果并先发布；正常退出再次全量发布。"""
        if self._locked:
            raise LifecycleError("不能嵌套打开批次")
        if (self.output_dir / STATE_DIRECTORY / _SELECTION_FILENAME).exists():
            raise LifecycleError(
                "派生数据集只引用来源结果，不能作为预处理批次执行或重试"
            )
        self.output_dir.mkdir(parents=True, exist_ok=True)
        with exclusive_lock(self.output_dir / STATE_DIRECTORY / ".writer.lock"):
            self._locked = True
            try:
                self._prepare(clips, retry_ids, migrate_legacy)
                self.publish()
                yield self
                self.publish()
            finally:
                self._locked = False

    def _prepare(
        self, clips: Sequence[ClipSource], retry_ids: Sequence[str], migrate: bool
    ) -> None:
        self._clips = {_identifier(c.clip_id): c for c in clips}
        if len(self._clips) != len(clips) or not clips:
            raise LifecycleError("片段 ID 重复或批次为空")
        retry = {_identifier(cid) for cid in retry_ids}
        if retry - self._clips.keys():
            raise LifecycleError(
                f"指定重试片段不在批次中: {sorted(retry - self._clips.keys())}"
            )
        sources = {cid: _source_digest(c) for cid, c in self._clips.items()}
        if migrate:
            missing = (
                _legacy_ids(self.output_dir, self.checkpoint_filename) - sources.keys()
            )
            if missing:
                raise LifecycleError(
                    f"旧批次包含当前输入清单之外的历史片段，必须提供完整批次后迁移: {sorted(missing)}"
                )
        config_digest = canonical_sha256(
            {
                "quality": self.min_valid_frame_ratio,
                "summary": self.summary_config,
                "processing": self.processing_config,
            }
        )
        meta_path = self.output_dir / STATE_DIRECTORY / "batch.json"
        if meta_path.exists():
            self._meta = _metadata(self.output_dir)
            if (
                self._meta["sources"] != sources
                or self._meta.get("config_digest") != config_digest
            ):
                raise SourceChanged(
                    "来源、片段集合或生产配置已改变；请使用新输出目录整批运行，保留旧批次"
                )
            if self._meta["migration"] == "pending" and not migrate:
                raise MigrationRequired("旧批次迁移尚未完成，请显式 --migrate-legacy")
        else:
            legacy = any(
                p.name != STATE_DIRECTORY and not p.name.startswith(".")
                for p in self.output_dir.iterdir()
            )
            if legacy and not migrate:
                raise MigrationRequired(
                    "输出目录已有旧结果；请显式 --migrate-legacy 或使用新目录"
                )
            self._meta = {
                "schema_version": 1,
                "batch_id": str(uuid.uuid4()),
                "sources": sources,
                "config_digest": config_digest,
                "created_at": _now(),
                "migration": "pending" if legacy else "none",
            }
            atomic_json(meta_path, self._meta)
        self._states = {cid: _load_state(self.output_dir, cid) for cid in sources}
        if self._meta["migration"] == "pending":
            self._migrate()
            self._meta["migration"] = "complete"
            atomic_json(meta_path, self._meta)
        for cid, state in self._states.items():
            self._validate_saved(cid, state)
        self._active = {
            cid
            for cid, state in self._states.items()
            if not state["finished"] and (not state["issues"] or state["retry_pending"])
        }
        for cid in retry:
            state = self._states[cid]
            if state["outcome"] == "success":
                raise LifecycleError(f"片段已成功，无需重试: {cid}")
            state["history"].append(
                {
                    "at": _now(),
                    "event": "retry_requested",
                    "outcome": state["outcome"],
                    "issues": copy.deepcopy(state["issues"]),
                }
            )
            state["stages"] = {
                role: stage
                for role, stage in state["stages"].items()
                if stage.get("status") == "ok"
            }
            state["retry_pending"] = True
            state["finished"] = False
            self._save(cid)
            self._active.add(cid)

    def pending_ids(self) -> list[str]:
        return sorted(self._active)

    def needs_stage(self, clip_id: str, role: str) -> bool:
        self._check_role(role)
        return (
            clip_id in self._active
            and self._states[clip_id]["stages"].get(role, {}).get("status") != "ok"
        )

    def ready_for_summary(self, clip_id: str) -> bool:
        return (
            clip_id in self._active
            and all(
                self._states[clip_id]["stages"].get(role, {}).get("status") == "ok"
                for role in ("video", "audio")
            )
            and self.needs_stage(clip_id, "summary")
        )

    def record_stage(self, clip_id: str, role: str, payload: dict[str, Any]) -> None:
        """保存执行结果、验证质量证据；失败仍可提交另一阶段的成功证据。"""
        self._require_lock()
        self._check_role(role)
        if clip_id not in self._active:
            raise LifecycleError(f"片段没有待执行工作: {clip_id}")
        state = self._states[clip_id]
        if role in state["stages"]:
            raise LifecycleError(
                f"阶段已有已保存结果，需通过指定重试重建: {clip_id}/{role}"
            )
        value = copy.deepcopy(payload)
        value.setdefault("status", "ok")
        if value["status"] not in ("ok", "error"):
            raise LifecycleError(f"执行结果 status 无效: {value['status']}")
        if value["status"] == "ok":
            try:
                self._validate_artifacts(clip_id, role, value)
                value["artifacts"] = self._fingerprints(value["steps"])
            except PreprocessQualityError as exc:
                value.update(
                    status="error", step=exc.step, category=exc.category, error=str(exc)
                )
            except (
                ValueError,
                OSError,
                KeyError,
                TypeError,
                wave.Error,
                EOFError,
            ) as exc:
                value.update(
                    status="unconfirmed", category="处理证据无法确认", error=str(exc)
                )
        else:
            value.setdefault(
                "category", SUMMARY_FAILURE_CATEGORY if role == "summary" else "其他"
            )
            value.setdefault("error", "执行失败，未提供错误详情")
        state["stages"][role] = value
        self._derive(clip_id)
        self._save(clip_id)

    def record_summary(self, clip_id: str, payload: dict[str, Any]) -> None:
        if not all(
            self._states[clip_id]["stages"].get(role, {}).get("status") == "ok"
            for role in ("video", "audio")
        ):
            raise LifecycleError("音视频尚未成功，不能提交文本摘要")
        self.record_stage(clip_id, "summary", payload)

    def reports(self) -> list[dict[str, Any]]:
        return [clip.report for clip in self.result().clips.values()]

    def result(self) -> BatchResult:
        return _batch_result(self._meta, self._states)

    def publish(self) -> Path:
        """只从持久化状态全量汇总，不重新读取媒体。"""
        self._require_lock()
        states = {
            cid: _load_state(self.output_dir, cid) for cid in self._meta["sources"]
        }
        result = _batch_result(self._meta, states)
        issues: list[dict[str, Any]] = []
        for cid, clip in result.clips.items():
            for issue in clip.issues:
                issues.append(
                    {
                        **issue,
                        "item_id": cid,
                        "evidence_paths": issue.get("evidence_paths", []),
                        "history_path": str(
                            self.output_dir / STATE_DIRECTORY / "clips" / f"{cid}.json"
                        ),
                    }
                )
        payload = {
            "schema_version": 1,
            "module": "preprocess",
            "batch_id": result.batch_id,
            "batch_label": self.output_dir.name,
            "source_root": str(self.output_dir),
            "state_root": str(self.output_dir / STATE_DIRECTORY),
            "published_at": _now(),
            "revision": result.revision,
            "complete": result.complete,
            "unfinished_count": len(result.unfinished_ids),
            "issues": issues,
        }
        atomic_json(
            self.output_dir / STATE_DIRECTORY / "report.json",
            {
                "revision": result.revision,
                "complete": result.complete,
                "clips": [clip.report for clip in result.clips.values()],
            },
        )
        self.snapshot_path = publish_snapshot(self.review_root, payload)
        return self.snapshot_path

    def _require_lock(self) -> None:
        if not self._locked:
            raise LifecycleError("状态修改必须在 batch context 中执行")

    @staticmethod
    def _check_role(role: str) -> None:
        if role not in _ROLES:
            raise ValueError(f"未知阶段: {role}")

    def _save(self, cid: str) -> None:
        atomic_json(
            self.output_dir / STATE_DIRECTORY / "clips" / f"{cid}.json",
            self._states[cid],
        )

    def _derive(self, cid: str) -> None:
        state = self._states[cid]
        current: list[dict[str, Any]] = []
        for role, stage in state["stages"].items():
            if stage["status"] == "ok":
                continue
            stage["category"] = str(
                stage.get("category")
                or (SUMMARY_FAILURE_CATEGORY if role == "summary" else "其他")
            )
            stage["error"] = str(stage.get("error") or "执行失败或证据缺失，未提供详情")
            if stage.get("steps") is None:
                stage["steps"] = {}
            current.append(
                {
                    "stage": role,
                    "kind": "processing_failure"
                    if stage["status"] == "error"
                    else "unconfirmed_state",
                    "category": stage.get("category", "处理证据无法确认"),
                    "message": stage.get("error", "证据缺失"),
                    "evidence_paths": list(stage.get("steps", {}).values()),
                }
            )
        success = all(
            state["stages"].get(role, {}).get("status") == "ok" for role in _ROLES
        )
        if success:
            state.update(
                outcome="success", finished=True, retry_pending=False, issues=[]
            )
            self._active.discard(cid)
        elif current:
            state["issues"] = current
            state["outcome"] = (
                "unconfirmed"
                if any(i["kind"] == "unconfirmed_state" for i in current)
                else "av_failure"
                if any(i["stage"] != "summary" for i in current)
                else "summary_failure"
            )
            state["finished"] = True
            state["retry_pending"] = False
        elif state["retry_pending"] and state["issues"]:
            state["finished"] = False  # 重试尚未全部通过，原问题保留。
        else:
            state.update(outcome="incomplete", finished=False, issues=[])
        event = {"outcome": state["outcome"], "issues": copy.deepcopy(state["issues"])}
        previous = state["history"][-1] if state["history"] else None
        if state["finished"] and (
            previous is None or any(previous.get(k) != event[k] for k in event)
        ):
            state["history"].append({"at": _now(), "event": "result", **event})

    def _fingerprints(self, steps: dict[str, str]) -> dict[str, dict[str, str]]:
        result: dict[str, dict[str, str]] = {}
        for label, name in steps.items():
            path = Path(name).resolve()
            try:
                relative = path.relative_to(self.output_dir)
            except ValueError as exc:
                raise ValueError(f"产物不在批次目录: {path}") from exc
            result[label] = {"path": str(relative), "sha256": file_sha256(path)}
        return result

    def _validate_artifacts(self, cid: str, role: str, stage: dict[str, Any]) -> None:
        steps = stage.get("steps")
        if not isinstance(steps, dict):
            raise ValueError("缺少阶段产物路径")
        if role == "video":
            stats = stage.get("stats")
            if not isinstance(stats, dict):
                raise ValueError("缺少有效帧质量统计，不能确认质量门通过")
            total, valid = stats.get("total_frames"), stats.get("valid_frames")
            ratio = stats.get("valid_frame_ratio")
            if (
                type(total) is not int
                or type(valid) is not int
                or total <= 0
                or not 0 <= valid <= total
                or not isinstance(ratio, (float, int))
                or not math.isfinite(ratio)
                or not math.isclose(ratio, valid / total)
            ):
                raise ValueError("有效帧质量统计不完整或矛盾")
            if ratio < self.min_valid_frame_ratio:
                raise PreprocessQualityError(
                    "blendshape",
                    "有效帧占比不足",
                    f"有效帧占比 {ratio:.1%} 低于阈值 {self.min_valid_frame_ratio:.1%}",
                )
            import numpy as np

            values = np.load(steps["blendshape"], allow_pickle=False)
            if (
                values.ndim != 2
                or values.shape[1] != 52
                or values.shape[0] != total
                or values.dtype != np.float32
                or not np.isfinite(values).all()
                or (values < 0).any()
                or (values > 1).any()
            ):
                raise ValueError("Blendshape 产物结构、帧数或值域无效")
        elif role == "audio":
            words = json.loads(Path(steps["alignment"]).read_text(encoding="utf-8"))
            if (
                not isinstance(words, list)
                or type(stage.get("word_count")) is not int
                or stage["word_count"] != len(words)
            ):
                raise ValueError("时间对齐信号与词数证据矛盾")
            if not words:
                raise PreprocessQualityError(
                    "asr_align", "时间对齐信号为空", "时间对齐信号为空"
                )
            with wave.open(str(steps["audio"]), "rb") as handle:
                if handle.getnchannels() != 1 or handle.getnframes() <= 0:
                    raise ValueError("语音产物必须是非空单声道 WAV")
                expected_sr = self.processing_config.get("target_sr")
                if expected_sr is not None and handle.getframerate() != expected_sr:
                    raise ValueError("语音采样率与生产配置不一致")
            for word in words:
                if (
                    not isinstance(word, dict)
                    or not isinstance(word.get("text"), str)
                    or not all(
                        isinstance(word.get(k), (int, float)) and math.isfinite(word[k])
                        for k in ("start", "end")
                    )
                    or word["start"] < 0
                    or word["end"] < word["start"]
                ):
                    raise ValueError("时间对齐信号条目无效")
        else:
            summary_path = Path(steps["summary"])
            value = json.loads(summary_path.read_text(encoding="utf-8"))
            if not isinstance(value, dict) or not all(
                key in value for key in ("emotion", "traits", "context")
            ):
                raise ValueError("文本摘要结构无效")
            if self.summary_config.get("provenance_enabled", False):
                clip = self._clips[cid]
                source_files = {
                    k: p
                    for k, p in (
                        ("transcript", clip.transcript_path),
                        ("context", clip.context_path),
                    )
                    if p is not None
                }
                expected = summary_source_fingerprint(
                    current_line=clip.transcript,
                    dialogue_context=clip.dialogue_context,
                    character_overview=clip.character_overview,
                    summarizer_config=self.summary_config,
                    source_files=source_files,
                )
                provenance = summary_path.with_name(f"{cid}_summary_provenance.json")
                if not summary_is_current(
                    summary_path=summary_path,
                    provenance_path=provenance,
                    expected_source_fingerprint=expected,
                ):
                    raise ValueError("文本摘要来源或派生版本无效，需要核查后重建")
                steps["summary_provenance"] = str(provenance)

    def _validate_saved(self, cid: str, state: dict[str, Any]) -> None:
        changed = False
        relocated = False
        for role, stage in state["stages"].items():
            if stage["status"] != "ok":
                continue
            try:
                fingerprints = stage.get("artifacts")
                if not isinstance(fingerprints, dict) or not fingerprints:
                    raise ValueError("缺少成功产物指纹")
                for label, item in fingerprints.items():
                    relative = Path(item["path"])
                    if relative.is_absolute() or ".." in relative.parts:
                        raise ValueError("产物指纹路径越出批次")
                    path = self.output_dir / relative
                    if not path.is_file() or file_sha256(path) != item["sha256"]:
                        raise ValueError(f"成功产物已缺失或改变: {path}")
                    relocated |= stage["steps"].get(label) != str(path)
                    stage["steps"][label] = str(path)
                self._validate_artifacts(cid, role, stage)
            except (
                OSError,
                ValueError,
                KeyError,
                TypeError,
                PreprocessQualityError,
                wave.Error,
                EOFError,
            ) as exc:
                stage.update(
                    status="unconfirmed",
                    category="成功证据失效，需核查后重建",
                    error=str(exc),
                )
                changed = True
        if changed:
            self._derive(cid)
        if changed or relocated:
            self._save(cid)

    def _migrate(self) -> None:
        """保留原证据并导入；不能用旧 checkpoint 或产物存在推定成功。"""
        archive = self.output_dir / STATE_DIRECTORY / "legacy"
        archive.mkdir(parents=True, exist_ok=True)
        paths = [
            self.output_dir / self.checkpoint_filename,
            self.output_dir / "preprocess_report.json",
            self.output_dir / "preprocess_failures.json",
        ]
        for cid in self._clips:
            paths.extend(
                self.output_dir / cid / f"{cid}_{role}_status.json"
                for role in ("video", "audio")
            )
        for path in paths:
            if path.is_file():
                target = archive / path.relative_to(self.output_dir)
                _archive_record(path, target)
        report: dict[str, Any] = {}
        failures: dict[str, Any] = {}
        invalid = False
        checkpoint = archive / self.checkpoint_filename
        if checkpoint.exists():
            try:
                ids = json.loads(checkpoint.read_text(encoding="utf-8"))
                invalid = not isinstance(ids, list) or not all(
                    isinstance(cid, str) for cid in ids
                )
            except (OSError, ValueError):
                invalid = True
        for name, destination in (
            ("preprocess_report.json", report),
            ("preprocess_failures.json", failures),
        ):
            path = archive / name
            if path.exists():
                try:
                    destination.update(_read_json(path))
                except LifecycleError:
                    invalid = True
        entries = report.get("clips", [])
        if not isinstance(entries, list):
            entries, invalid = [], True
        if any(
            not isinstance(row, dict)
            or not isinstance(row.get("clip_id"), str)
            or row.get("status") not in ("ok", "error", "pending_llm")
            for row in entries
        ):
            invalid = True
        if not all(
            isinstance(failures.get(key, []), list)
            for key in ("av_failures", "llm_failures")
        ):
            invalid = True
        if any(
            not isinstance(row, dict) or not isinstance(row.get("clip_id"), str)
            for key in ("av_failures", "llm_failures")
            for row in (
                failures.get(key, []) if isinstance(failures.get(key, []), list) else []
            )
        ):
            invalid = True
        for cid in self._clips:
            rows = [
                r for r in entries if isinstance(r, dict) and r.get("clip_id") == cid
            ]
            errors = (
                [
                    r
                    for key in ("av_failures", "llm_failures")
                    for r in failures.get(key, [])
                    if isinstance(r, dict) and r.get("clip_id") == cid
                ]
                if all(
                    isinstance(failures.get(key, []), list)
                    for key in ("av_failures", "llm_failures")
                )
                else []
            )
            state = _empty_state(cid)
            self._states[cid] = state
            contradiction = (
                invalid
                or len(rows) > 1
                or bool(errors and any(r.get("status") == "ok" for r in rows))
            )
            for role in ("video", "audio"):
                path = archive / cid / f"{cid}_{role}_status.json"
                if path.exists():
                    try:
                        stage = _read_json(path)
                        if (
                            stage.get("clip_id", cid) != cid
                            or stage.get("stage", role) != role
                            or stage.get("status") not in ("ok", "error")
                        ):
                            raise LifecycleError("旧阶段身份或状态无效")
                        state["stages"][role] = stage
                        if stage["status"] == "error" and any(
                            row.get("status") == "ok" for row in rows
                        ):
                            contradiction = True
                    except LifecycleError:
                        contradiction = True
            for row in errors + [r for r in rows if r.get("status") == "error"]:
                role = (
                    "summary"
                    if row.get("step") == "summary"
                    else "audio"
                    if row.get("step") in ("asr_align", "audio")
                    else "video"
                )
                previous = state["stages"].get(role)
                if previous and previous.get("status") == "ok":
                    contradiction = True
                state["stages"][role] = {
                    "status": "error",
                    "error": str(row.get("error") or "旧记录已确认处理失败"),
                    "category": str(row.get("category") or "其他"),
                    "steps": {},
                }
            if rows and rows[0].get("status") == "ok":
                row = rows[0]
                steps = row.get("steps", {})
                if isinstance(steps, dict):
                    state["stages"].setdefault(
                        "video",
                        {
                            "status": "ok",
                            "steps": {"blendshape": steps.get("blendshape", "")},
                            "stats": row.get("stats"),
                        },
                    )
                    alignment = self.output_dir / cid / f"{cid}_alignment.json"
                    try:
                        word_count = len(json.loads(alignment.read_text()))
                    except (OSError, ValueError, TypeError):
                        word_count = None
                    state["stages"].setdefault(
                        "audio",
                        {
                            "status": "ok",
                            "steps": {
                                "audio": steps.get("audio", ""),
                                "alignment": str(alignment),
                            },
                            "word_count": word_count,
                        },
                    )
            summary = self.output_dir / cid / f"{cid}_summary.json"
            if summary.is_file() and "summary" not in state["stages"]:
                state["stages"]["summary"] = {
                    "status": "ok",
                    "steps": {"summary": str(summary)},
                }
            for role, stage in state["stages"].items():
                if stage["status"] == "ok":
                    try:
                        self._validate_artifacts(cid, role, stage)
                        stage["artifacts"] = self._fingerprints(stage["steps"])
                    except (
                        OSError,
                        ValueError,
                        KeyError,
                        TypeError,
                        PreprocessQualityError,
                        wave.Error,
                        EOFError,
                    ) as exc:
                        stage.update(
                            status="unconfirmed",
                            category="旧状态无法确认",
                            error=str(exc),
                        )
            if (
                contradiction
                or not state["stages"]
                or not all(role in state["stages"] for role in _ROLES)
                and not any(
                    stage["status"] == "error" for stage in state["stages"].values()
                )
            ):
                state["stages"]["summary"] = {
                    "status": "unconfirmed",
                    "category": "旧状态无法确认",
                    "error": "旧记录缺失、相互矛盾或质量证据不足；需核查后指定重试",
                    "steps": {},
                }
                if contradiction:
                    for stage in state["stages"].values():
                        if stage["status"] == "ok":
                            stage.update(
                                status="unconfirmed",
                                category="旧状态无法确认",
                                error="旧证据相互矛盾",
                            )
            self._derive(cid)
            state["history"].append(
                {"at": _now(), "event": "legacy_import", "evidence_root": str(archive)}
            )
            self._save(cid)
