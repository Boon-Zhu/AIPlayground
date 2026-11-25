"""阶段 2 单次启动的数据、监督、冻结准入及依赖反馈。"""

from __future__ import annotations

import json
import logging
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

import torch
from omegaconf import DictConfig, OmegaConf
from torch.utils.data import Subset

from src.data.activity_references import ActivityReference
from src.data.blink_references import BlinkReferenceConsumerSettings
from src.data.dataset import (
    MultimodalDataset,
    MultimodalSample,
    SyntheticMultimodalDataset,
)
from src.data.missing_evidence import MissingEvidenceSettings, write_isolation_report
from src.data.stage2_dataset import Stage2SupervisionAssets, prepare_stage2_dataset
from src.training.context_admission import (
    SPLIT_NAMES,
    AdmissionDecision,
    ContextAdmissionError,
    bind_context_splits,
    require_allowed_context,
)
from src.training.loss_scale_calibration import LossScaleCalibration
from src.training.stage2_supervision import stage2_activity_reference
from src.training.stage2_admission import require_cache_binding, require_vq_admission

logger = logging.getLogger(__name__)
_REAL_ADMISSION_STEPS = ("splits", "context_manifest", "context", "vq", "cache_binding")
TransformerSource = MultimodalDataset | Subset[MultimodalSample]
DatasetSplits = tuple[TransformerSource, TransformerSource, TransformerSource]


def discover_clip_ids(data_dir: str) -> list[str]:
    """发现含五件套完整产物的片段（B3-27，缺失片段跳过并 WARNING）。"""
    root = Path(data_dir)
    if not root.is_dir():
        raise FileNotFoundError(f"数据目录不存在: {data_dir}")
    clip_ids: list[str] = []
    for clip_dir in sorted(p for p in root.iterdir() if p.is_dir()):
        clip_id = clip_dir.name
        missing = MultimodalDataset.missing_files(clip_dir)
        if missing:
            logger.warning(f"{clip_id}: 缺少文件 {', '.join(missing)}，跳过（B2-12）")
            continue
        clip_ids.append(clip_id)
    return clip_ids


def load_splits(
    path: str, known_ids: list[str], *, validate_test: bool = True
) -> dict[str, list[str]]:
    """读取并校验 splits 文件（T-10：未知 id 抛 ValueError，允许子集）。"""
    if not Path(path).is_file():
        raise FileNotFoundError(f"splits 文件不存在: {path}")
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"splits 文件 {path} 顶层必须是 JSON 对象")
    result: dict[str, list[str]] = {}
    known = set(known_ids)
    seen: set[str] = set()
    for key in ("train", "val", "test"):
        value = raw.get(key)
        if not isinstance(value, list) or not all(isinstance(v, str) for v in value):
            raise ValueError(f"splits 文件 {path} 的 {key} 必须是非空字符串列表")
        ids = [str(v) for v in value]
        if not ids:
            raise ValueError(f"splits 文件 {path} 的 {key} 不能为空")
        if len(set(ids)) != len(ids):
            raise ValueError(f"splits 文件 {path} 的 {key} 存在重复 id")
        if seen.intersection(ids):
            raise ValueError(f"splits 文件 {path} 存在跨划分重复 id")
        seen.update(ids)
        unknown = (
            [i for i in ids if i not in known] if key != "test" or validate_test else []
        )
        if unknown:
            raise ValueError(f"splits 文件 {path} 含未知 clip_id: {unknown}（T-10）")
        result[key] = ids
    return result


def split_clip_ids(
    clip_ids: list[str], seed: int
) -> tuple[list[str], list[str], list[str]]:
    """clip_id 粒度随机 80/10/10（T-1，精确切分规则见 §7.2）。"""
    train, val, test = _split_indices(len(clip_ids), seed)
    return (
        [clip_ids[i] for i in train],
        [clip_ids[i] for i in val],
        [clip_ids[i] for i in test],
    )


def _split_indices(n: int, seed: int) -> tuple[list[int], list[int], list[int]]:
    """合成数据样本索引 80/10/10（T-1，与 split_clip_ids 同规则）。"""
    generator = torch.Generator().manual_seed(seed)
    perm = torch.randperm(n, generator=generator).tolist()
    n_val = max(1, int(0.1 * n)) if n >= 2 else 0
    n_test = max(1, int(0.1 * n)) if n - n_val >= 2 else 0
    n_train = n - n_val - n_test
    return perm[:n_train], perm[n_train : n_train + n_val], perm[n_train + n_val :]


def action_supervision_enabled(cfg: DictConfig) -> bool:
    settings = cfg.training.transformer.get("action_supervision")
    if settings is None:
        return False
    if not isinstance(settings, DictConfig):
        raise ValueError("training.transformer.action_supervision 必须为配置组")
    enabled = settings.get("enabled", False)
    if not isinstance(enabled, bool):
        raise ValueError("training.transformer.action_supervision.enabled 必须为布尔值")
    return enabled


def _window_step(action: bool | None, split: str) -> str:
    prefix = "dataset" if action is False else "supervision"
    return f"{prefix}.{split}"


@dataclass
class PreparationStep:
    """单项实际检查范围；blocked_by 指向本次反馈中未通过的直接前置步骤。"""

    status: Literal["passed", "failed", "blocked", "skipped"]
    detail: str = ""
    assets: dict[str, str] = field(default_factory=dict)
    coverage: dict[str, Any] = field(default_factory=dict)
    blocked_by: tuple[str, ...] = ()


@dataclass
class PreparationReport:
    """本次调用的诊断信息；不包含可训练的数据对象。"""

    steps: dict[str, PreparationStep] = field(default_factory=dict)

    @property
    def status(self) -> Literal["ready", "blocked"]:
        return (
            "blocked"
            if any(s.status in ("failed", "blocked") for s in self.steps.values())
            else "ready"
        )


class Stage2PreparationError(ValueError):
    """正式准备失败。可从 report 追溯独立故障及未执行的分支。"""

    def __init__(self, report: PreparationReport) -> None:
        self.report: PreparationReport = report
        super().__init__(
            "\n".join(
                f"{name} ({step.status}): {step.detail} {step.assets}"
                for name, step in report.steps.items()
                if step.status in ("failed", "blocked")
            )
        )


@dataclass
class PreparedStage2:
    """当前配置和资产已完成准备的数据，用于同一次训练调用。"""

    datasets: DatasetSplits
    report: PreparationReport
    requires_resume_vq_binding: bool


class _Preparation:
    def __init__(self, cfg: DictConfig, *, full: bool) -> None:
        self.cfg: DictConfig = cfg
        self.full: bool = full
        self.report: PreparationReport = PreparationReport()

    def check[T](
        self,
        name: str,
        action: Callable[[PreparationStep], T],
        *,
        requires: tuple[str, ...] = (),
        skip: str = "",
    ) -> T | None:
        steps = self.report.steps
        if skip:
            steps[name] = PreparationStep("skipped", skip)
            return None
        blockers = tuple(p for p in requires if steps[p].status != "passed")
        if blockers:
            reason = "；".join(f"{p}: {steps[p].detail}" for p in blockers)
            steps[name] = PreparationStep("blocked", reason, blocked_by=blockers)
            return None
        step = steps[name] = PreparationStep("passed")
        try:
            return action(step)
        except Exception as exc:
            if not self.full:
                raise  # build_data 兼容数据子集调用者依赖的底层异常类型。
            step.status = "failed"
            step.detail = "\n".join(
                [f"{type(exc).__name__}: {exc}", *getattr(exc, "__notes__", [])]
            )
            logger.debug("阶段 2 准备步骤 %s 失败", name, exc_info=True)
            return None

    def splits(
        self, step: PreparationStep, names: tuple[str, ...] | None
    ) -> dict[str, list[str]]:
        cfg = self.cfg
        root = str(cfg.training.data_dir)
        path = cfg.training.transformer.splits_file
        step.assets["data_dir"] = root
        if path:
            step.assets["splits"] = str(path)
        ids = discover_clip_ids(root)
        step.coverage["complete_clip_count"] = len(ids)
        if not ids:
            raise FileNotFoundError(f"在 {root} 中未发现五件套完整的片段")
        if path:
            result = load_splits(
                str(path), ids, validate_test=names is not None and "test" in names
            )
        else:
            result = dict(
                zip(SPLIT_NAMES, split_clip_ids(ids, int(cfg.seed)), strict=True)
            )
        step.coverage["eligible_by_split"] = result
        return result

    def dataset_splits(self, step: PreparationStep) -> tuple[str, ...]:
        build_test = self.cfg.training.transformer.get("build_test_dataset", True)
        if not isinstance(build_test, bool):
            raise ValueError("training.transformer.build_test_dataset 必须为布尔值")
        names = SPLIT_NAMES if build_test else ("train", "val")
        step.coverage["splits"] = names
        return names

    def context_manifest(self, step: PreparationStep) -> AdmissionDecision:
        gate = self.cfg.training.transformer.get("context_gate")
        if gate is None or not gate.get("enabled", False):
            raise ContextAdmissionError("真实阶段 2 必须启用 Context 冻结准入门禁")
        manifest = gate.get("manifest")
        if not isinstance(manifest, str) or not manifest:
            raise ValueError(
                "training.transformer.context_gate.manifest 必须提供已冻结清单"
            )
        step.assets["manifest"] = manifest
        decision = require_allowed_context(Path(manifest), coverage=step.coverage)
        step.assets["report"] = str(decision.report_path)
        step.coverage["verified_input_count"] = len(
            decision.manifest["input_fingerprints"]
        )
        return decision

    def vq(self, step: PreparationStep) -> dict[str, Any]:
        tcfg = self.cfg.training.transformer
        gate = tcfg.get("vq_gate")
        if gate is not None and gate.get("manifest"):
            step.assets["manifest"] = str(gate.manifest)
        step.assets["checkpoint"] = str(tcfg.vqvae_checkpoint)
        return require_vq_admission(self.cfg, coverage=step.coverage)

    def real_datasets(
        self, action: bool | None, names: tuple[str, ...] | None
    ) -> DatasetSplits | None:
        cfg = self.cfg
        splits = self.check(
            "splits",
            lambda step: self.splits(step, names),
            requires=("dataset_splits",),
        )
        manifest = self.check("context_manifest", self.context_manifest)

        def bind_context(step: PreparationStep) -> dict[str, list[str]]:
            assert manifest is not None and splits is not None
            root = Path(str(cfg.training.data_dir))
            step.assets.update(manifest=str(manifest.manifest_path), data_dir=str(root))
            result = bind_context_splits(
                manifest, splits, data_dir=root, coverage=step.coverage
            )
            step.coverage["admitted_by_split"] = result
            return result

        admitted = self.check(
            "context", bind_context, requires=("splits", "context_manifest")
        )
        data_only = "" if self.full else "仅构造 Dataset"
        cache = self.check("vq", self.vq, skip=data_only)

        def bind_cache(step: PreparationStep) -> None:
            assert admitted is not None and cache is not None and names is not None
            root = Path(str(cfg.training.data_dir))
            step.assets.update(
                data_dir=str(root),
                cache_manifest=self.report.steps["vq"].coverage["cache_manifest"],
            )
            ids = [clip_id for name in names for clip_id in admitted[name]]
            require_cache_binding(cache, root, ids, coverage=step.coverage)

        self.check(
            "cache_binding", bind_cache, requires=("context", "vq"), skip=data_only
        )
        action_disabled = "未启用动作监督" if action is False else ""
        assets = self.supervision_assets(action_disabled)
        datasets: dict[str, MultimodalDataset] = {}
        for name in SPLIT_NAMES:
            disabled = (
                "build_test_dataset 已关闭"
                if names is not None and name not in names
                else ""
            )
            dataset = self.check(
                f"dataset.{name}",
                lambda step: self.dataset(admitted, name, step),
                requires=("context",),
                skip=disabled,
            )
            if dataset is not None:
                datasets[name] = dataset
            self.check(
                f"supervision.{name}",
                lambda step: self.supervision(dataset, assets, step),
                requires=(f"dataset.{name}", "supervision_assets"),
                skip=disabled or action_disabled,
            )
            if name == "train" and self.full:
                self.check(
                    "train_windows",
                    lambda step: self.train_windows(dataset, step),
                    requires=(_window_step(action, name),),
                )
        if names is None or len(datasets) != len(names):
            return None
        test: TransformerSource = (
            datasets["test"] if "test" in names else Subset(datasets["train"], [])
        )
        return datasets["train"], datasets["val"], test

    def dataset(
        self, admitted: dict[str, list[str]] | None, name: str, step: PreparationStep
    ) -> MultimodalDataset:
        assert admitted is not None
        cfg = self.cfg
        ids = admitted[name]
        step.assets["data_dir"] = str(cfg.training.data_dir)
        step.coverage["clip_ids"] = ids
        dataset = MultimodalDataset(
            str(cfg.training.data_dir),
            ids,
            seq_len=int(cfg.data.seq_len),
            stride=int(cfg.data.stride),
            fps=int(cfg.data.fps),
            max_words=int(cfg.data.max_words),
            audio_feature_dim=int(cfg.data.audio_feature_dim),
            audio_feature_fps=float(cfg.data.audio_feature_fps),
            max_cached_clips=int(cfg.data.max_cached_clips),
            missing_evidence=MissingEvidenceSettings.from_config(cfg.data),
            blink_references=BlinkReferenceConsumerSettings.from_config(cfg.data),
        )
        active = sorted({i for i, _ in dataset.windows})
        step.coverage.update(
            active_clip_ids=[ids[i] for i in active],
            isolated_clip_ids=[r.clip_id for r in dataset.isolated_clips],
            windows=len(dataset),
        )
        return dataset

    def supervision_assets(self, skip: str) -> Stage2SupervisionAssets | None:
        cfg = self.cfg

        def calibration(step: PreparationStep) -> tuple[LossScaleCalibration, str]:
            root = Path(str(cfg.training.data_dir))
            step.assets["data_dir"] = str(root)
            for key in ("asset_path", "splits_file"):
                value = OmegaConf.select(cfg.training, f"loss_calibration.{key}")
                if value:
                    step.assets[key] = str(value)
            result = Stage2SupervisionAssets.load_calibration(cfg, root)
            step.coverage["calibration_clip_ids"] = result[0].payload["scope"][
                "admitted_clip_ids"
            ]
            return result

        def blink(step: PreparationStep) -> dict[str, Any]:
            for key in ("candidate_config", "frozen", "acceptance"):
                value = OmegaConf.select(
                    cfg.training, f"transformer.action_supervision.blink.{key}"
                )
                if value:
                    step.assets[key] = str(value)
            return Stage2SupervisionAssets.load_candidate(cfg, int(cfg.data.seq_len))

        action_settings = self.check(
            "supervision_settings",
            lambda _: Stage2SupervisionAssets.action_settings(cfg),
            requires=("action_mode",),
            skip=skip,
        )
        scales = self.check(
            "supervision_calibration", calibration, requires=("action_mode",), skip=skip
        )
        candidate = self.check(
            "supervision_blink", blink, requires=("action_mode",), skip=skip
        )

        def activity(_: PreparationStep) -> ActivityReference:
            assert scales is not None
            return stage2_activity_reference(
                scales[0], cfg.training.transformer.action_supervision
            )

        reference = self.check(
            "supervision_activity",
            activity,
            requires=("supervision_calibration",),
            skip=skip,
        )

        def assemble(_: PreparationStep) -> Stage2SupervisionAssets:
            assert (
                scales is not None
                and action_settings is not None
                and reference is not None
                and candidate is not None
            )
            return Stage2SupervisionAssets.assemble(
                action_settings, scales, reference, candidate
            )

        return self.check(
            "supervision_assets",
            assemble,
            requires=(
                "supervision_activity",
                "supervision_settings",
                "supervision_blink",
            ),
            skip=skip,
        )

    @staticmethod
    def train_windows(dataset: TransformerSource | None, step: PreparationStep) -> None:
        assert dataset is not None
        step.coverage["windows"] = len(dataset)
        if not len(dataset):
            raise ValueError("阶段 2 训练集为空（可能全部被长缺失隔离）")

    def supervision(
        self,
        dataset: MultimodalDataset | None,
        assets: Stage2SupervisionAssets | None,
        step: PreparationStep,
    ) -> None:
        assert dataset is not None and assets is not None
        step.assets["data_dir"] = str(dataset.data_dir)
        sources = prepare_stage2_dataset(dataset, self.cfg, assets=assets)
        step.coverage.update(
            source_clip_ids=list(sources),
            active_clip_ids=[
                clip for clip, plan in sources.plans.items() if plan["windows"]
            ],
            clips_without_windows=[
                clip for clip, plan in sources.plans.items() if not plan["windows"]
            ],
            windows=len(dataset),
        )

    def synthetic(self, action: bool | None, step: PreparationStep) -> DatasetSplits:
        cfg = self.cfg
        MissingEvidenceSettings.from_config(cfg.data)
        BlinkReferenceConsumerSettings.from_config(cfg.data)
        if action:
            raise ValueError(
                "动作接入使用带完整源证据的 fixture 或真实数据，不能用无源合成 Dataset"
            )
        ds = SyntheticMultimodalDataset(
            num_samples=int(cfg.data.synthetic.num_samples),
            seq_len=int(cfg.data.seq_len),
            max_words=int(cfg.data.max_words),
            codebook_size=int(cfg.model.codebook_size),
            noise_std=float(cfg.data.synthetic.noise_std),
            seed=int(cfg.data.synthetic.seed),
        )
        train, val, test = _split_indices(len(ds), int(cfg.seed))
        step.coverage["window_counts"] = {
            "train": len(train),
            "val": len(val),
            "test": len(test),
        }
        return Subset(ds, train), Subset(ds, val), Subset(ds, test)

    def write_evidence(
        self, datasets: DatasetSplits | None, step: PreparationStep
    ) -> None:
        assert datasets is not None
        output_dir = Path(str(self.cfg.training.output_dir))
        output_dir.mkdir(parents=True, exist_ok=True)
        real = {
            name: ds
            for name, ds in zip(SPLIT_NAMES, datasets, strict=True)
            if isinstance(ds, MultimodalDataset)
        }
        plans = {
            name: ds.stage2_sources.plans
            for name, ds in real.items()
            if ds.stage2_sources is not None
        }
        if plans:
            path = output_dir / "stage2_source_plans.json"
            step.assets["source_plans"] = str(path)
            path.write_text(json.dumps(plans, indent=2), encoding="utf-8")
        records = sorted(
            (record for ds in real.values() for record in ds.isolated_clips),
            key=lambda record: record.clip_id,
        )
        path = output_dir / "missing_evidence_transformer.json"
        step.assets["isolation_report"] = str(path)
        step.coverage["isolated_clip_ids"] = [record.clip_id for record in records]
        write_isolation_report(
            path,
            stage="stage2",
            records=records,
            evidence_summary={"isolated_clips": len(records)},
        )
        if records:
            logger.warning(
                "缺失证据长缺失隔离: %d 个源片段，记录见 %s", len(records), path
            )

    def run(self) -> PreparedStage2:
        def data_mode(_: PreparationStep) -> bool:
            enabled = self.cfg.data.synthetic.enabled
            if not isinstance(enabled, bool):
                raise ValueError("data.synthetic.enabled 必须为布尔值")
            return enabled

        synthetic = self.check("data_mode", data_mode)
        action = self.check(
            "action_mode", lambda _: action_supervision_enabled(self.cfg)
        )
        if synthetic is None:
            # 无法选择数据路径，仍交代正式片段、合成样本及共用交付检查的去向。
            pending = (
                "dataset_splits",
                *_REAL_ADMISSION_STEPS,
                "dataset.synthetic",
                "supervision_settings",
                "supervision_calibration",
                "supervision_blink",
                "supervision_activity",
                "supervision_assets",
                *(
                    f"{kind}.{split}"
                    for split in SPLIT_NAMES
                    for kind in ("dataset", "supervision")
                ),
                "train_windows",
                "windows",
                "evidence",
            )
            for name in pending:
                self.report.steps[name] = PreparationStep(
                    "blocked",
                    f"data_mode: {self.report.steps['data_mode'].detail}",
                    blocked_by=("data_mode",),
                )
            raise Stage2PreparationError(self.report)
        if synthetic:
            for name in _REAL_ADMISSION_STEPS:
                self.report.steps[name] = PreparationStep(
                    "skipped", "合成样本无正式片段或冻结资产"
                )
            datasets = self.check(
                "dataset.synthetic",
                lambda step: self.synthetic(action, step),
                requires=("action_mode",),
            )
            if self.full:
                self.check(
                    "train_windows",
                    lambda step: self.train_windows(
                        datasets[0] if datasets else None, step
                    ),
                    requires=("dataset.synthetic",),
                )
            required = ("dataset.synthetic",)
        else:
            names = self.check("dataset_splits", self.dataset_splits)
            datasets = self.real_datasets(action, names)
            required = tuple(
                _window_step(action, name) for name in (names or SPLIT_NAMES)
            )

        if self.full:

            def summarize(step: PreparationStep) -> None:
                assert datasets is not None
                windows = dict(zip(SPLIT_NAMES, map(len, datasets), strict=True))
                step.coverage["window_counts"] = windows

            self.check("windows", summarize, requires=required)
            self.check(
                "evidence",
                lambda step: self.write_evidence(datasets, step),
                requires=required if synthetic else (*required, "cache_binding"),
            )
        if self.report.status == "blocked":
            raise Stage2PreparationError(self.report)
        assert datasets is not None
        return PreparedStage2(
            datasets,
            self.report,
            requires_resume_vq_binding=not synthetic and self.full,
        )


def build_data(cfg: DictConfig) -> DatasetSplits:
    """兼容既有数据检查调用者，仅构造 Dataset；正式启动调用 prepare_stage2。"""
    return _Preparation(cfg, full=False).run().datasets


def prepare_stage2(cfg: DictConfig) -> PreparedStage2:
    """完成当前模式的正式准备，返回可交付数据与反馈；失败仅提供反馈。"""
    return _Preparation(cfg, full=True).run()
