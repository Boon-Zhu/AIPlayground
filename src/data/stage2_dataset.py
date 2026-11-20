"""阶段 2 动作参照的有限缓存；复用多模态 Dataset 的实际切窗消费。"""

from __future__ import annotations

from collections import OrderedDict
from collections.abc import Iterator, Mapping
from pathlib import Path
from typing import Any

import numpy as np
from omegaconf import DictConfig, OmegaConf

from src.data.dataset import MultimodalDataset
from src.data.fingerprints import file_sha256
from src.data.key_state_anchors import AnchorSettings
from src.data.missing_evidence import frame_evidence_tensors
from src.training.loss_scale_calibration import load_configured_loss_scale_calibration
from src.training.stage2_supervision import (
    Stage2Objective,
    Stage2Source,
    build_stage2_source,
    load_blink_settings,
    stage2_activity_reference,
)


class Stage2Sources(Mapping[str, Stage2Source]):
    """源参照按片段缓存；计划和输入指纹保留，迟滞张量不全量常驻。"""

    def __init__(self, dataset: MultimodalDataset, cfg: DictConfig) -> None:
        self.dataset = dataset
        raw = OmegaConf.to_container(
            cfg.training.transformer.action_supervision, resolve=True
        )
        assert isinstance(raw, dict)
        self.settings: dict[str, Any] = {str(k): v for k, v in raw.items()}
        calibration_cfg = OmegaConf.to_container(
            cfg.training.loss_calibration, resolve=True
        )
        assert isinstance(calibration_cfg, dict)
        calibration = load_configured_loss_scale_calibration(
            {str(k): v for k, v in calibration_cfg.items()}, data_root=dataset.data_dir
        )
        if calibration is None:
            raise ValueError("阶段 2 动作主监督需要训练尺度标定资产")
        self.calibration = calibration
        self.activity = stage2_activity_reference(calibration, self.settings)
        self.anchors = AnchorSettings(**self.settings["anchor_settings"])
        self.candidate = load_blink_settings(self.settings["blink"])
        if int(self.candidate["max_event_support_frames"]) != dataset.seq_len:
            raise ValueError("阶段 2 窗口长度与冻结候选支持长度不同")
        self.cache: OrderedDict[str, Stage2Source] = OrderedDict()
        self.fingerprints: dict[str, str] = {}
        self.plans: dict[str, Any] = {}
        active = {dataset.clip_ids[index] for index, _ in dataset.windows}
        windows: list[tuple[int, int]] = []
        for index, clip_id in enumerate(dataset.clip_ids):
            if clip_id not in active:
                continue
            path = self._path(clip_id)
            self.fingerprints[clip_id] = file_sha256(path)
            source = self[clip_id]
            self.plans[clip_id] = source.plan.to_dict()
            windows.extend((index, w.start_frame) for w in source.plan.windows)
        dataset.windows = windows
        self.objective = Stage2Objective(
            self.settings, calibration, str(calibration_cfg["quantile"]), self
        )

    def _path(self, clip_id: str) -> Path:
        return self.dataset.data_dir / clip_id / f"{clip_id}_blendshape.npy"

    def __iter__(self) -> Iterator[str]:
        return iter(self.fingerprints)

    def __len__(self) -> int:
        return len(self.fingerprints)

    def __getitem__(self, clip_id: str) -> Stage2Source:
        if clip_id not in self.fingerprints:
            raise KeyError(clip_id)
        if clip_id in self.cache:
            self.cache.move_to_end(clip_id)
            return self.cache[clip_id]
        path = self._path(clip_id)
        if file_sha256(path) != self.fingerprints[clip_id]:
            raise ValueError(f"{clip_id}: 源 GT 在本轮中漂移")
        gt = np.load(path, allow_pickle=False)
        # 不足一码的尾帧不能虚构离散码；直接拒绝初始化，待另立尾部策略。
        if len(gt) % 3:
            raise ValueError(f"{clip_id}: 源尾不足三帧，阶段 2 眨眼计划不能完整覆盖")
        evidence = self.dataset._clip_evidence[clip_id]  # pyright: ignore[reportPrivateUsage]
        source = build_stage2_source(
            gt,
            [str(s) for s in evidence.statuses],
            self.candidate,
            self.activity,
            self.anchors,
            window_length=self.dataset.seq_len,
            stride=self.dataset.stride,
        )
        _, source.endpoints = frame_evidence_tensors(
            evidence, settings=self.dataset.missing_evidence
        )
        self.cache[clip_id] = source
        while len(self.cache) > self.dataset.max_cached_clips:
            self.cache.popitem(last=False)
        return source


def prepare_stage2_dataset(
    dataset: MultimodalDataset, cfg: DictConfig
) -> Stage2Sources:
    """在建 loader 前构建源计划并替换窗口清单；底层切窗与 collate 保持原契约。"""
    if not dataset.missing_evidence.enabled:
        raise ValueError("阶段 2 动作监督不可关闭缺失证据规则")
    sources = Stage2Sources(dataset, cfg)
    dataset.stage2_sources = sources
    return sources
