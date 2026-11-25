"""Blendshape 数据集 + 多模态数据集：真实数据加载 + 合成数据生成。

数据文件形状约定：.npy/.pt 存储 (T, 52)（决议 #21）。
变长序列使用滑动窗口处理（决议 #13）。
合成数据使用正弦波叠加 + 噪声（决议 #5），seed 可配置（决议 #12）。

多模态 Dataset（B3-25…B3-36，见 docs/plans/multimodal-dataset-plan.md）：
每窗口返回 音频特征 / LLM 摘要文本 / 词级时间戳 / 离散码 / Blendshape /
valid_frames / valid_codes / clip_id / start_frame；窗口起点强制为 3 的倍数。
"""

import glob
import json
import os
from collections import OrderedDict
from pathlib import Path
from typing import TYPE_CHECKING, Any, NotRequired, TypedDict

if TYPE_CHECKING:
    from src.data.stage2_dataset import Stage2Sources

import numpy as np
import torch
from torch.utils.data import Dataset

from src.data.activity_references import (
    ActivityReference,
    build_activity_states,
    crop_activity_states,
)
from src.blendshape import BLENDSHAPE_NAMES
from src.data.blink_references import (
    BlinkReferenceConsumerSettings,
    BlinkSourceReference,
    BlinkWindowReference,
    blink_reference_path,
    build_blink_window_reference,
    load_blink_source_reference,
    unknown_blink_window_reference,
)
from src.data.missing_evidence import (
    EVIDENCE_SCHEMA_VERSION,
    EvidenceRecord,
    EvidenceStatusCode,
    MissingEvidenceSettings,
    load_blendshape_evidence,
    long_gap_record,
    pad_window_evidence,
)
from src.data.key_state_anchors import (
    AnchorSettings,
    AnchorWindowReference,
    crop_key_state_anchors,
    select_key_state_anchors,
)
from src.models.text_encoder import summary_to_text


def _load_optional_blink_reference(
    blend_path: str | Path,
    *,
    clip_id: str,
    frame_count: int,
    settings: BlinkReferenceConsumerSettings,
) -> BlinkSourceReference | None:
    if not settings.enabled:
        return None
    path = blink_reference_path(blend_path)
    if not path.is_file():
        if settings.required:
            raise FileNotFoundError(f"{clip_id}: 缺少眨眼参照 sidecar {path.name}")
        return None
    return load_blink_source_reference(
        path,
        expected_clip_id=clip_id,
        frame_count=frame_count,
        blendshape_path=blend_path,
    )


def _map_blink_reference(
    source: BlinkSourceReference | None,
    *,
    clip_id: str,
    evidence: EvidenceRecord,
    start_frame: int,
    end_frame: int,
) -> BlinkWindowReference:
    if source is None:
        return unknown_blink_window_reference(
            clip_id=clip_id, start_frame=start_frame, end_frame=end_frame
        )
    return build_blink_window_reference(
        source,
        evidence_statuses=evidence.statuses,
        start_frame=start_frame,
        end_frame=end_frame,
    )


class MultimodalSample(TypedDict):
    """多模态样本（B3-33）：窗口切片后的全部字段。"""

    audio_features: torch.Tensor
    text: str
    timestamps: torch.Tensor
    codes: torch.Tensor
    blendshape: torch.Tensor
    valid_frames: int
    valid_codes: int
    clip_id: str
    start_frame: int
    evidence_status: NotRequired[torch.Tensor]
    direct_frame_mask: NotRequired[torch.Tensor]
    change_endpoint_weights: NotRequired[torch.Tensor]
    blink_reference: NotRequired[dict[str, Any]]


class BlendshapeSample(TypedDict):
    """阶段 1 单窗口样本：Blendshape 与逐帧缺失证据。"""

    blendshape: torch.Tensor
    valid_frames: int
    clip_id: str
    start_frame: int
    evidence_status: torch.Tensor
    direct_frame_mask: torch.Tensor
    change_endpoint_weights: torch.Tensor
    blink_reference: NotRequired[dict[str, Any]]
    activity_states: NotRequired[dict[int, torch.Tensor]]
    anchor_mask: NotRequired[torch.Tensor]
    anchor_reference: NotRequired[AnchorWindowReference]


class BlendshapeBatch(TypedDict):
    """阶段 1 collate 输出。"""

    blendshape: torch.Tensor
    valid_frames: torch.Tensor
    clip_id: list[str]
    start_frame: torch.Tensor
    evidence_schema_version: str
    evidence_status: torch.Tensor
    direct_frame_mask: torch.Tensor
    change_endpoint_weights: torch.Tensor
    blink_reference: list[dict[str, Any]]
    activity_states: NotRequired[dict[int, torch.Tensor]]
    anchor_mask: NotRequired[torch.Tensor]
    anchor_reference: NotRequired[list[AnchorWindowReference]]


class MultimodalBatch(TypedDict):
    """多模态 batch（multimodal_collate 输出，B3-32）。"""

    audio_features: torch.Tensor
    text: list[str]
    timestamps: torch.Tensor
    memory_mask: torch.Tensor
    codes: torch.Tensor
    blendshape: torch.Tensor
    valid_frames: torch.Tensor
    valid_codes: torch.Tensor
    clip_id: list[str]
    start_frame: torch.Tensor
    evidence_schema_version: str
    evidence_status: torch.Tensor
    direct_frame_mask: torch.Tensor
    change_endpoint_weights: torch.Tensor
    blink_reference: list[dict[str, Any]]


class BlendshapeDataset(Dataset[torch.Tensor | BlendshapeSample]):
    """从 .npy/.pt 文件加载真实 Blendshape 序列。

    变长序列使用滑动窗口处理（窗口 T=seq_len, stride=stride, 50% overlap），
    短序列 zero-pad 到 seq_len（决议 #13）。
    文件形状约定为 (T, 52)（决议 #21）。
    """

    def __init__(
        self,
        data_dir: str,
        seq_len: int = 90,
        stride: int = 45,
        files: list[str] | None = None,
        return_evidence: bool = False,
        missing_evidence: MissingEvidenceSettings | None = None,
        blink_references: BlinkReferenceConsumerSettings | None = None,
        activity_reference: ActivityReference | None = None,
        anchor_settings: AnchorSettings | None = None,
    ) -> None:
        """
        Args:
            data_dir: 包含 .npy 和 .pt 文件的数据目录。
            seq_len: 滑动窗口长度（帧数），默认 90（3 秒 @ 30 FPS）。
            stride: 滑动窗口步长（帧数），默认 45（50% overlap）。
            files: 显式数据文件列表（T-5，阶段 1 按文件划分 train/val）；
                为 None 时保持目录 glob 行为（向后兼容）。
            return_evidence: True 时返回带逐帧证据的 dict；False 保持历史
                ``torch.Tensor`` 返回契约为兼容旧实验入口。
            missing_evidence: 证据权重与长缺失隔离策略。
            blink_references: 源片段眨眼参照消费策略。
        """
        self.activity_reference = activity_reference
        if activity_reference is not None and not return_evidence:
            raise ValueError("活动参照要求 return_evidence=True")
        self._activity_sources: dict[int, dict[int, torch.Tensor]] = {}
        self.seq_len = seq_len
        self.stride = stride
        self.return_evidence = return_evidence
        self.anchor_settings = anchor_settings
        if anchor_settings is not None and not return_evidence:
            raise ValueError("锚点要求 return_evidence=True")
        self.missing_evidence = missing_evidence or MissingEvidenceSettings()
        self.blink_references = (
            blink_references
            if blink_references is not None
            else BlinkReferenceConsumerSettings(enabled=False)
        )

        # 收集所有数据文件（显式列表优先，否则目录 glob）
        if files is None:
            self.files = sorted(
                glob.glob(os.path.join(data_dir, "*.npy"))
                + glob.glob(os.path.join(data_dir, "*.pt"))
            )
        else:
            self.files = sorted(files)
        if not self.files and files is None:
            raise FileNotFoundError(f"在 {data_dir} 中未找到 .npy 或 .pt 文件")

        # 预计算所有窗口索引: (file_idx, start_frame)
        self.windows: list[tuple[int, int]] = []
        self._file_cache: dict[int, np.ndarray] = {}
        self._file_evidence: dict[int, EvidenceRecord] = {}
        self._file_blink_sources: dict[int, BlinkSourceReference] = {}
        self._file_anchors: dict[int, torch.Tensor] = {}
        self.isolated_clips: list[Any] = []

        for file_idx, filepath in enumerate(self.files):
            data = self._load(filepath)
            T = data.shape[0]
            if (
                self.return_evidence
                or self.missing_evidence.enabled
                or self.blink_references.enabled
            ):
                try:
                    evidence = load_blendshape_evidence(
                        filepath,
                        frame_count=T,
                        settings=self.missing_evidence,
                        clip_id=Path(filepath).stem.removesuffix("_blendshape"),
                    )
                except ValueError as exc:
                    raise ValueError(f"阶段 1 证据不可用: {filepath}: {exc}") from exc
                self._file_evidence[file_idx] = evidence
                self._load_blink_source(file_idx, filepath, clip_id=Path(filepath).stem)
                threshold = self.missing_evidence.long_gap_frames
                isolation = (
                    long_gap_record(
                        evidence,
                        clip_id=Path(filepath).stem.removesuffix("_blendshape"),
                        threshold_frames=threshold,
                    )
                    if threshold is not None
                    else None
                )
                if isolation is not None:
                    self.isolated_clips.append(isolation)
                    continue
            if self.activity_reference is not None:
                indices = [
                    BLENDSHAPE_NAMES.index(name)
                    for name in self.activity_reference.channel_names
                ]
                self._activity_sources[file_idx] = build_activity_states(
                    torch.from_numpy(data[:, indices].copy()).float(),
                    self.activity_reference,
                    reliable_frames=torch.from_numpy(
                        self._file_evidence[file_idx].codes.copy()
                    )
                    == int(EvidenceStatusCode.RELIABLE),
                )
            if self.anchor_settings is not None:
                reliable = torch.from_numpy(
                    self._file_evidence[file_idx].codes
                    == int(EvidenceStatusCode.RELIABLE)
                )
                self._file_anchors[file_idx] = select_key_state_anchors(
                    torch.from_numpy(data),
                    reliable,
                    BLENDSHAPE_NAMES,
                    self.anchor_settings,
                    stage=1,
                )
            if T >= seq_len:
                # 从头开始按 stride 滑动
                for start in range(0, T - seq_len + 1, stride):
                    self.windows.append((file_idx, start))
                # 如果最后一个窗口不能覆盖尾部，追加尾部窗口
                last_start = (T - seq_len) // stride * stride
                remainder = T - last_start - seq_len
                if remainder > 0:
                    self.windows.append((file_idx, T - seq_len))
            else:
                # 短序列：仅一个窗口（zero-pad）
                self.windows.append((file_idx, 0))

    def _load(self, filepath: str) -> np.ndarray:
        """加载单个数据文件，返回 (T, 52) 的 NumPy 数组。"""
        if filepath.endswith(".npy"):
            data = np.load(filepath)
        else:
            data = torch.load(filepath, weights_only=True)
            if isinstance(data, torch.Tensor):
                data = data.numpy()
            else:
                data = np.asarray(data)

        # 校验数据形状为 (T, 52)，防止转置错误（决议 #21）
        if data.ndim != 2 or data.shape[1] != 52:
            raise ValueError(
                f"数据文件 {filepath} 形状为 {data.shape}，期望 (T, 52)。"
                f" 请检查 blendshape_extract.py 输出格式。"
            )
        return data

    def _get_file(self, file_idx: int) -> np.ndarray:
        """带缓存的文件加载。"""
        if file_idx not in self._file_cache:
            self._file_cache[file_idx] = self._load(self.files[file_idx])
        return self._file_cache[file_idx]

    def __len__(self) -> int:
        return len(self.windows)

    def __getitem__(self, idx: int) -> torch.Tensor | BlendshapeSample:
        """
        Returns:
            Blendshape 窗口 (seq_len, 52) 的 FloatTensor。
        """
        file_idx, start = self.windows[idx]
        data = self._get_file(file_idx)
        window = data[start : start + self.seq_len]  # (window_len, 52)

        # 短序列 zero-pad
        actual_len = window.shape[0]
        if actual_len < self.seq_len:
            pad_width = ((0, self.seq_len - actual_len), (0, 0))
            window = np.pad(window, pad_width, mode="constant", constant_values=0.0)

        blend = torch.from_numpy(window.copy()).float()
        if not self.return_evidence and not self.blink_references.enabled:
            return blend
        file_idx, start = self.windows[idx]
        direct, endpoints, status = pad_window_evidence(
            self._file_evidence[file_idx],
            start=start,
            length=self.seq_len,
            settings=self.missing_evidence,
        )
        clip_id = Path(self.files[file_idx]).stem.removesuffix("_blendshape")
        result: BlendshapeSample = {
            "blendshape": blend,
            "valid_frames": min(self.seq_len, data.shape[0] - start),
            "clip_id": clip_id,
            "start_frame": start,
            "evidence_status": status,
            "direct_frame_mask": direct,
            "change_endpoint_weights": endpoints,
        }
        if self.activity_reference is not None:
            result["activity_states"] = crop_activity_states(
                self._activity_sources[file_idx], start=start, length=self.seq_len
            )
        if self.anchor_settings is not None:
            end = min(start + self.seq_len, data.shape[0])
            anchors = crop_key_state_anchors(self._file_anchors[file_idx], start, end)
            result["anchor_mask"] = torch.nn.functional.pad(
                anchors, (0, 0, 0, self.seq_len - (end - start))
            )
            result["anchor_reference"] = AnchorWindowReference(
                clip_id, start, end, self._file_anchors[file_idx]
            )
        if self.blink_references.enabled:
            valid_frames = min(self.seq_len, data.shape[0] - start)
            result["blink_reference"] = self._window_blink_reference(
                file_idx,
                clip_id=clip_id,
                start_frame=start,
                end_frame=start + valid_frames,
            ).to_dict()
        return result

    def _load_blink_source(
        self,
        file_idx: int,
        blendshape_path: str,
        *,
        clip_id: str,
    ) -> None:
        """加载一个源片段的可选眨眼参照。"""
        source = _load_optional_blink_reference(
            blendshape_path,
            clip_id=clip_id.removesuffix("_blendshape"),
            frame_count=int(self._get_file(file_idx).shape[0]),
            settings=self.blink_references,
        )
        if source is not None:
            self._file_blink_sources[file_idx] = source

    def _window_blink_reference(
        self,
        file_idx: int,
        *,
        clip_id: str,
        start_frame: int,
        end_frame: int,
    ) -> BlinkWindowReference:
        """映射源片段参照；缺 sidecar 时返回明确未知三态。"""
        return _map_blink_reference(
            self._file_blink_sources.get(file_idx),
            clip_id=clip_id,
            evidence=self._file_evidence[file_idx],
            start_frame=start_frame,
            end_frame=end_frame,
        )

    def window_valid_frames(self, idx: int) -> int:
        """返回第 idx 个窗口的有效帧数（T-11，评估掩码用）。

        Args:
            idx: 窗口索引（与 __getitem__ 相同）。
        Returns:
            min(seq_len, T - start)，短片段 zero-pad 区不计入。
        """
        file_idx, start = self.windows[idx]
        T = self._get_file(file_idx).shape[0]
        return min(self.seq_len, T - start)


class SyntheticBlendshapeDataset(Dataset[torch.Tensor | BlendshapeSample]):
    """合成 Blendshape 数据集：正弦波叠加 + 高斯噪声。

    每帧为 52 维独立正弦波（随机频率、相位、振幅）+ 独立高斯噪声。
    不做通道间相关性建模（决议 #5）。
    seed 由构造函数参数传入，确保测试可复现（决议 #12）。
    """

    def __init__(
        self,
        num_samples: int = 1000,
        seq_len: int = 90,
        noise_std: float = 0.02,
        seed: int = 42,
        return_evidence: bool = False,
        activity_reference: ActivityReference | None = None,
        anchor_settings: AnchorSettings | None = None,
    ) -> None:
        """
        Args:
            num_samples: 生成样本数。
            seq_len: 每样本帧数，必须能被 3 整除。
            noise_std: 高斯噪声标准差。
            seed: 随机种子，确保确定性。
            return_evidence: True 时返回合成可靠证据，供阶段 1 训练入口消费。
        """
        if seq_len % 3 != 0:
            raise ValueError(f"seq_len={seq_len} 必须能被 3 整除（3× 时间压缩要求）")

        self.num_samples = num_samples
        self.seq_len = seq_len
        self.noise_std = noise_std
        self.seed = seed
        self.return_evidence = return_evidence
        if activity_reference is not None and not return_evidence:
            raise ValueError("活动参照要求 return_evidence=True")
        self.activity_reference = activity_reference
        self._activity_sources: list[dict[int, torch.Tensor]] = []
        self.anchor_settings = anchor_settings
        if anchor_settings is not None and not return_evidence:
            raise ValueError("锚点要求 return_evidence=True")

        rng = np.random.RandomState(seed)

        # 预生成所有样本
        self.data: list[torch.Tensor] = []
        t = np.linspace(0, 4 * np.pi, seq_len)  # (T,)

        for _ in range(num_samples):
            # 每通道独立的正弦波参数
            freqs = rng.uniform(0.5, 3.0, size=(52,))  # (52,)
            phases = rng.uniform(0, 2 * np.pi, size=(52,))  # (52,)
            amps = rng.uniform(0.3, 0.7, size=(52,))  # (52,)

            # 生成信号: amps * sin(freqs * t + phases) → (52, T)
            signal = amps[:, None] * np.sin(
                freqs[:, None] * t[None, :] + phases[:, None]
            )

            # 添加噪声
            noise = rng.normal(0, noise_std, signal.shape)
            sample = signal + noise  # (52, T)

            # Clip 到 [0, 1]
            sample = np.clip(sample, 0.0, 1.0)

            # 转置为 (T, 52)
            sample = sample.T

            self.data.append(torch.from_numpy(sample.copy()).float())
            if activity_reference is not None:
                indices = [
                    BLENDSHAPE_NAMES.index(name)
                    for name in activity_reference.channel_names
                ]
                self._activity_sources.append(
                    build_activity_states(self.data[-1][:, indices], activity_reference)
                )
        self.anchors = (
            [
                select_key_state_anchors(
                    item,
                    torch.ones(seq_len, dtype=torch.bool),
                    BLENDSHAPE_NAMES,
                    anchor_settings,
                    stage=1,
                )
                for item in self.data
            ]
            if anchor_settings is not None
            else None
        )

    def __len__(self) -> int:
        return self.num_samples

    def __getitem__(self, idx: int) -> torch.Tensor | BlendshapeSample:
        """
        Returns:
            Blendshape 序列 (seq_len, 52) 的 FloatTensor，值域 [0, 1]。
        """
        blend = self.data[idx]
        if not self.return_evidence:
            return blend
        result: BlendshapeSample = {
            "blendshape": blend,
            "valid_frames": self.seq_len,
            "clip_id": f"synthetic_{idx}",
            "start_frame": 0,
            "evidence_status": torch.zeros(self.seq_len, dtype=torch.int8),
            "direct_frame_mask": torch.ones(self.seq_len, dtype=torch.bool),
            "change_endpoint_weights": torch.ones(self.seq_len, dtype=torch.float32),
        }
        if self.activity_reference is not None:
            result["activity_states"] = self._activity_sources[idx]
        if self.anchors is not None:
            result["anchor_mask"] = self.anchors[idx]
            result["anchor_reference"] = AnchorWindowReference(
                f"synthetic_{idx}", 0, self.seq_len, self.anchors[idx]
            )
        return result

    def window_valid_frames(self, idx: int) -> int:
        """合成样本窗口恒为完整帧数（与 BlendshapeDataset 接口对称，T-11）。"""
        return self.seq_len


class MultimodalDataset(Dataset[MultimodalSample]):
    """多模态数据集：滑动窗口 → 音频特征/文本/时间戳/离散码/Blendshape（B3-33）。

    每片段需包含（管线产物 + 离线特征提取器产物）：
      {clip_id}_blendshape.npy / _audio_features.pt / _codes.npy /
      _alignment.json / _summary.json。
    窗口起点强制为 3 的倍数（B3-30）：滑动窗 stride 默认 45 天然满足，
    尾部补窗起点向下取整到 3 的倍数并与已有窗口去重。
    片段文件按 clip_id 存入有界 LRU 缓存（B3-35）。
    """

    REQUIRED_FILES = (
        "_blendshape.npy",
        "_audio_features.pt",
        "_codes.npy",
        "_alignment.json",
        "_summary.json",
    )

    def __init__(
        self,
        data_dir: str,
        clip_ids: list[str],
        seq_len: int = 90,
        stride: int = 45,
        fps: int = 30,
        max_words: int = 200,
        audio_feature_dim: int = 1280,
        audio_feature_fps: float = 50.0,
        max_cached_clips: int = 32,
        missing_evidence: MissingEvidenceSettings | None = None,
        blink_references: BlinkReferenceConsumerSettings | None = None,
    ) -> None:
        """构建多模态数据集。

        Args:
            data_dir: 数据根目录（含 {clip_id}/ 子目录）。
            clip_ids: 显式片段列表（B3-27），划分由训练脚本/manifest 负责。
            seq_len: 窗口长度（帧数），必须能被 3 整除（B3-16 等长契约）。
            stride: 滑动窗口步长（帧数），默认 45（50% overlap）。
            fps: Blendshape/窗口帧率，默认 30。
            max_words: 时间戳批处理/padding 上界（B3-8）。
            audio_feature_dim: Whisper 特征维度，默认 1280（ADR 0001）。
            audio_feature_fps: Whisper 特征帧率，默认 50.0。
            max_cached_clips: 有界 LRU 缓存容量（B3-35）。
            missing_evidence: 逐帧缺失证据权重与长缺失隔离策略。
            blink_references: 源片段眨眼参照消费策略。
        """
        if seq_len % 3 != 0:
            raise ValueError(f"seq_len={seq_len} 必须能被 3 整除（B3-16 契约）")
        if max_cached_clips < 1:
            raise ValueError(f"max_cached_clips={max_cached_clips} 必须 >= 1")
        if not clip_ids:
            raise ValueError("clip_ids 不能为空")
        if len(set(clip_ids)) != len(clip_ids):
            raise ValueError("clip_ids 存在重复项")

        self.data_dir = Path(data_dir)
        self.clip_ids = list(clip_ids)
        self.seq_len = seq_len
        self.stride = stride
        self.fps = fps
        self.max_words = max_words
        self.audio_feature_dim = audio_feature_dim
        self.audio_feature_fps = audio_feature_fps
        self.max_cached_clips = max_cached_clips
        self.missing_evidence = missing_evidence or MissingEvidenceSettings()
        self.blink_references = (
            blink_references
            if blink_references is not None
            else BlinkReferenceConsumerSettings(enabled=False)
        )

        self.stage2_sources: "Stage2Sources | None" = None
        self._clip_T: dict[str, int] = {}
        self._cache: OrderedDict[str, dict[str, Any]] = OrderedDict()
        self._clip_evidence: dict[str, EvidenceRecord] = {}
        self._clip_blink_sources: dict[str, BlinkSourceReference] = {}
        self.isolated_clips: list[Any] = []
        self.windows: list[tuple[int, int]] = []

        for clip_idx, clip_id in enumerate(self.clip_ids):
            try:
                self._index_clip(clip_idx, clip_id)
            except Exception as exc:
                exc.add_note(
                    f"已索引 {clip_idx} 个片段；正在读取 {self.data_dir / clip_id}"
                )
                raise

    def _index_clip(self, clip_idx: int, clip_id: str) -> None:
        self._validate_clip_files(clip_id)
        T = self._clip_blendshape_T(clip_id)
        self._clip_T[clip_id] = T
        evidence = load_blendshape_evidence(
            self.data_dir / clip_id / f"{clip_id}_blendshape.npy",
            frame_count=T,
            settings=self.missing_evidence,
            clip_id=clip_id,
        )
        self._clip_evidence[clip_id] = evidence
        self._load_blink_source(clip_id, T)
        threshold = self.missing_evidence.long_gap_frames
        isolation = (
            long_gap_record(
                evidence,
                clip_id=clip_id,
                threshold_frames=threshold,
            )
            if threshold is not None
            else None
        )
        if isolation is not None:
            self.isolated_clips.append(isolation)
            return
        self._add_clip_windows(clip_idx, T)

    def clip_evidence(self, clip_id: str) -> EvidenceRecord:
        """返回构造样本时使用的整片段缺失证据。"""
        return self._clip_evidence[clip_id]

    def bind_stage2_sources(self, sources: "Stage2Sources") -> None:
        """源计划全部成功后，一起安装与监督对应的窗口索引及源参照。"""
        if sources.dataset is not self:
            raise ValueError("阶段 2 源参照与 Dataset 不一致")
        self.windows = sources.windows
        self.stage2_sources = sources

    # ---- 片段加载 -----------------------------------------------------------

    @classmethod
    def missing_files(cls, clip_dir: Path) -> list[str]:
        """列出缺失的多模态片段输入。"""
        names = (f"{clip_dir.name}{suffix}" for suffix in cls.REQUIRED_FILES)
        return [name for name in names if not (clip_dir / name).is_file()]

    def _validate_clip_files(self, clip_id: str) -> None:
        """校验片段五个必需文件存在（fail fast）。"""
        missing = self.missing_files(self.data_dir / clip_id)
        if missing:
            raise FileNotFoundError(
                f"{clip_id}: 缺少文件 {', '.join(missing)}"
                f"（需先跑 preprocess 与 feature_extract）"
            )

    def _clip_blendshape_T(self, clip_id: str) -> int:
        """读取片段 Blendshape 帧数并校验形状（决议 #21）。"""
        path = self.data_dir / clip_id / f"{clip_id}_blendshape.npy"
        data = np.load(path)
        if data.ndim != 2 or data.shape[1] != 52:
            raise ValueError(
                f"Blendshape 文件 {path} 形状为 {data.shape}，期望 (T, 52)"
            )
        return int(data.shape[0])

    def _load_blink_source(self, clip_id: str, frame_count: int) -> None:
        """加载片段级眨眼参照；缺省时保留不完整或不确定三态。"""
        blend_path = self.data_dir / clip_id / f"{clip_id}_blendshape.npy"
        source = _load_optional_blink_reference(
            blend_path,
            clip_id=clip_id,
            frame_count=frame_count,
            settings=self.blink_references,
        )
        if source is not None:
            self._clip_blink_sources[clip_id] = source

    def _load_clip(self, clip_id: str) -> dict[str, Any]:
        """加载片段五个文件，带 LRU 缓存（B3-35）。"""
        if clip_id in self._cache:
            self._cache.move_to_end(clip_id)
            return self._cache[clip_id]

        clip_dir = self.data_dir / clip_id
        blend = np.load(clip_dir / f"{clip_id}_blendshape.npy")
        features = torch.load(
            clip_dir / f"{clip_id}_audio_features.pt", weights_only=True
        )
        codes = np.load(clip_dir / f"{clip_id}_codes.npy")
        words = json.loads(
            (clip_dir / f"{clip_id}_alignment.json").read_text(encoding="utf-8")
        )
        summary = json.loads(
            (clip_dir / f"{clip_id}_summary.json").read_text(encoding="utf-8")
        )

        if blend.ndim != 2 or blend.shape[1] != 52:
            raise ValueError(f"{clip_id}: blendshape 形状 {blend.shape} 非 (T, 52)")
        if (
            not isinstance(features, torch.Tensor)
            or features.ndim != 2
            or features.shape[1] != self.audio_feature_dim
        ):
            raise ValueError(
                f"{clip_id}: 音频特征形状 {tuple(features.shape) if isinstance(features, torch.Tensor) else '非 tensor'} "
                f"非 (T, {self.audio_feature_dim})"
            )
        if codes.ndim != 1:
            raise ValueError(f"{clip_id}: 离散码形状 {codes.shape} 非 1 维")

        data = {
            "blendshape": blend,
            "audio_features": features,
            "codes": codes,
            "words": words,
            "summary": summary,
            "evidence": self._clip_evidence[clip_id],
        }
        self._cache[clip_id] = data
        if len(self._cache) > self.max_cached_clips:
            self._cache.popitem(last=False)  # 淘汰最久未用
        return data

    # ---- 窗口索引 -----------------------------------------------------------

    def _add_clip_windows(self, clip_idx: int, T: int) -> None:
        """为单个片段构建窗口列表；起点强制为 3 的倍数（B3-30）。"""
        seq_len = self.seq_len
        if T < seq_len:
            # 短片段：仅一个窗口（zero-pad，决议 #13）
            self.windows.append((clip_idx, 0))
            return

        starts = list(range(0, T - seq_len + 1, self.stride))
        tail = T - seq_len
        tail_aligned = tail - tail % 3  # 向下取整到 3 的倍数（B3-30）
        if tail_aligned not in starts:
            starts.append(tail_aligned)
        for start in starts:
            self.windows.append((clip_idx, start))

    def __len__(self) -> int:
        """窗口总数。"""
        return len(self.windows)

    # ---- 窗口切片 -----------------------------------------------------------

    def _window_timestamps(
        self, words: list[dict[str, Any]], start: float, end: float
    ) -> torch.Tensor:
        """仅保留与窗口 [start, end) 重叠的词，超 max_words 截尾（B3-26）。

        Returns:
            (N, 2) float32；无重叠词时返回 (0, 2)。
        """
        rows: list[list[float]] = []
        for word in words:
            ws = float(word["start"])
            we = float(word["end"])
            if ws < end and we > start:
                rows.append([ws, we])
                if len(rows) >= self.max_words:
                    break
        if not rows:
            return torch.empty(0, 2, dtype=torch.float32)
        return torch.tensor(rows, dtype=torch.float32)

    def _window_audio(self, features: torch.Tensor, start_frame: int) -> torch.Tensor:
        """按窗口时间切片音频特征，不足补零（B3-29）。"""
        start_sec = start_frame / self.fps
        expected = int(round(self.seq_len / self.fps * self.audio_feature_fps))
        idx0 = int(round(start_sec * self.audio_feature_fps))
        window = features[idx0 : idx0 + expected]
        if window.shape[0] < expected:
            pad = torch.zeros(
                expected - window.shape[0],
                self.audio_feature_dim,
                dtype=window.dtype,
            )
            window = torch.cat([window, pad], dim=0)
        return window

    def _window_codes(self, codes: np.ndarray, start_frame: int) -> torch.Tensor:
        """按码网格切片离散码，不足补零（B3-30，起点已对齐）。"""
        n_codes = self.seq_len // 3
        first = start_frame // 3
        window = codes[first : first + n_codes]
        out = np.zeros(n_codes, dtype=np.int64)
        out[: window.shape[0]] = window
        return torch.from_numpy(out)

    def __getitem__(self, idx: int) -> MultimodalSample:
        """返回一个窗口的多模态样本（B3-33）。"""
        clip_idx, start = self.windows[idx]
        clip_id = self.clip_ids[clip_idx]
        data = self._load_clip(clip_id)
        T = int(data["blendshape"].shape[0])

        start_sec = start / self.fps
        end_sec = (start + self.seq_len) / self.fps

        window_blend = data["blendshape"][start : start + self.seq_len]
        if window_blend.shape[0] < self.seq_len:
            pad = np.zeros(
                (self.seq_len - window_blend.shape[0], 52),
                dtype=window_blend.dtype,
            )
            window_blend = np.concatenate([window_blend, pad], axis=0)

        n_codes = self.seq_len // 3
        valid_codes = min(max(len(data["codes"]) - start // 3, 0), n_codes)
        direct_mask, endpoint_weights, evidence_status = pad_window_evidence(
            data["evidence"],
            start=start,
            length=self.seq_len,
            settings=self.missing_evidence,
        )

        result: MultimodalSample = {
            "audio_features": self._window_audio(data["audio_features"], start),
            "text": summary_to_text(data["summary"]),
            "timestamps": self._window_timestamps(data["words"], start_sec, end_sec),
            "codes": self._window_codes(data["codes"], start),
            "blendshape": torch.from_numpy(window_blend.copy()).float(),
            "valid_frames": min(self.seq_len, T - start),
            "valid_codes": valid_codes,
            "clip_id": clip_id,
            "start_frame": start,
            "evidence_status": evidence_status,
            "direct_frame_mask": direct_mask,
            "change_endpoint_weights": endpoint_weights,
        }
        if self.blink_references.enabled:
            valid_frames = min(self.seq_len, T - start)
            result["blink_reference"] = self._window_blink_reference(
                clip_id,
                start_frame=start,
                end_frame=start + valid_frames,
            ).to_dict()
        return result

    def _window_blink_reference(
        self,
        clip_id: str,
        *,
        start_frame: int,
        end_frame: int,
    ) -> BlinkWindowReference:
        """把完整源片段参照映射到当前训练窗口。"""
        return _map_blink_reference(
            self._clip_blink_sources.get(clip_id),
            clip_id=clip_id,
            evidence=self._clip_evidence[clip_id],
            start_frame=start_frame,
            end_frame=end_frame,
        )


class SyntheticMultimodalDataset(Dataset[MultimodalSample]):
    """合成多模态数据集（B3-34）：正弦波 Blendshape + 随机特征/码/时间戳。

    懒生成：每个样本由 (seed, idx) 确定性派生，避免预生成全量音频特征的内存
    占用；与 MultimodalDataset 返回相同结构，供测试与无真实数据时的训练冒烟。
    """

    def __init__(
        self,
        num_samples: int = 1000,
        seq_len: int = 90,
        max_words: int = 200,
        codebook_size: int = 512,
        noise_std: float = 0.02,
        seed: int = 42,
    ) -> None:
        """构建合成多模态数据集。

        Args:
            num_samples: 样本数。
            seq_len: 窗口长度（帧数），必须能被 3 整除。
            max_words: 时间戳上界（与真实 Dataset 对齐）。
            codebook_size: 离散码取值上界（默认与码本 K=512 一致）。
            noise_std: Blendshape 高斯噪声标准差。
            seed: 随机种子，保证确定性（决议 #12）。
        """
        if seq_len % 3 != 0:
            raise ValueError(f"seq_len={seq_len} 必须能被 3 整除")
        self.num_samples = num_samples
        self.seq_len = seq_len
        self.max_words = max_words
        self.codebook_size = codebook_size
        self.noise_std = noise_std
        self.seed = seed
        self._expected_features = int(round(seq_len / 30.0 * 50.0))

    def _rng(self, idx: int) -> np.random.RandomState:
        """按样本序号派生确定性随机源。"""
        return np.random.RandomState(self.seed + idx * 7919)

    def __len__(self) -> int:
        return self.num_samples

    def __getitem__(self, idx: int) -> MultimodalSample:
        """返回与 MultimodalDataset 同结构的合成样本（B3-34）。"""
        rng = self._rng(idx)

        # Blendshape：每通道独立正弦波 + 噪声，Clip 到 [0, 1]（决议 #5/#12）
        t = np.linspace(0, 4 * np.pi, self.seq_len)
        freqs = rng.uniform(0.5, 3.0, size=(52,))
        phases = rng.uniform(0, 2 * np.pi, size=(52,))
        amps = rng.uniform(0.3, 0.7, size=(52,))
        signal = amps[:, None] * np.sin(freqs[:, None] * t[None, :] + phases[:, None])
        blendshape = np.clip(
            signal + rng.normal(0, self.noise_std, signal.shape), 0.0, 1.0
        ).T  # (seq_len, 52)

        # 音频特征 (150, 1280) 随机
        audio_features = rng.normal(0.0, 1.0, (self._expected_features, 1280)).astype(
            np.float32
        )

        # 离散码（码本取值上界，B3-34）
        codes = rng.randint(0, self.codebook_size, size=(self.seq_len // 3,)).astype(
            np.int64
        )

        # 时间戳：窗口内 2–6 个词，单调递增且 end > start
        n_words = int(rng.randint(2, 7))
        max_start = self.seq_len / 30.0 - 0.4
        starts = np.sort(rng.uniform(0.0, max_start, size=n_words))
        durations = rng.uniform(0.05, 0.4, size=n_words)
        timestamps = np.stack([starts, starts + durations], axis=1).astype(np.float32)

        return {
            "audio_features": torch.from_numpy(audio_features),
            "text": "情感：中性。性格：平静。语境：合成样本。",
            "timestamps": torch.from_numpy(timestamps),
            "codes": torch.from_numpy(codes),
            "blendshape": torch.from_numpy(blendshape.copy()).float(),
            "valid_frames": self.seq_len,
            "valid_codes": self.seq_len // 3,
            "clip_id": f"synthetic_{idx}",
            "start_frame": 0,
            "evidence_status": torch.zeros(self.seq_len, dtype=torch.int8),
            "direct_frame_mask": torch.ones(self.seq_len, dtype=torch.bool),
            "change_endpoint_weights": torch.ones(self.seq_len, dtype=torch.float32),
        }


def multimodal_collate(batch: list[MultimodalSample]) -> MultimodalBatch:
    """聚合多模态样本：张量 stack、文本列表、时间戳批内补零 + memory_mask（B3-32）。

    Args:
        batch: MultimodalDataset / SyntheticMultimodalDataset 的样本列表。
    Returns:
        dict：audio_features (B,T_feat,1280)、text list[str]、timestamps
        (B,N_max,2)、memory_mask (B,1+N_max)（位置 0=文本不掩，补零词位 True）、
        codes (B,T)、blendshape (B,seq_len,52)、valid_frames/valid_codes、
        clip_id 列表、start_frame (B,)。
    """
    if not batch:
        raise ValueError("multimodal_collate 收到空 batch")

    audio_features = torch.stack([b["audio_features"] for b in batch])
    codes = torch.stack([b["codes"] for b in batch])
    blendshape = torch.stack([b["blendshape"] for b in batch])
    valid_frames = torch.tensor(
        [int(b["valid_frames"]) for b in batch], dtype=torch.long
    )
    valid_codes = torch.tensor([int(b["valid_codes"]) for b in batch], dtype=torch.long)
    start_frames = torch.tensor(
        [int(b["start_frame"]) for b in batch], dtype=torch.long
    )
    evidence_status = torch.stack(
        [
            b.get(
                "evidence_status",
                _legacy_evidence_status(
                    int(b["valid_frames"]), b["blendshape"].shape[0]
                ),
            )
            for b in batch
        ]
    )
    direct_frame_mask = torch.stack(
        [
            b.get(
                "direct_frame_mask",
                _legacy_direct_mask(int(b["valid_frames"]), b["blendshape"].shape[0]),
            )
            for b in batch
        ]
    )
    change_endpoint_weights = torch.stack(
        [
            b.get(
                "change_endpoint_weights",
                _legacy_endpoint_weights(
                    int(b["valid_frames"]), b["blendshape"].shape[0]
                ),
            )
            for b in batch
        ]
    )
    blink_references = [
        dict(
            b.get(
                "blink_reference",
                unknown_blink_window_reference(
                    clip_id=str(b["clip_id"]),
                    start_frame=int(b["start_frame"]),
                    end_frame=int(b["start_frame"]) + int(b["valid_frames"]),
                ).to_dict(),
            )
        )
        for b in batch
    ]
    texts = [str(b["text"]) for b in batch]
    clip_ids = [str(b["clip_id"]) for b in batch]

    n_max = max(int(b["timestamps"].shape[0]) for b in batch)
    timestamps = torch.zeros(len(batch), n_max, 2, dtype=torch.float32)
    for i, b in enumerate(batch):
        ts = b["timestamps"]
        if ts.shape[0]:
            timestamps[i, : ts.shape[0]] = ts

    memory_mask = torch.ones(len(batch), 1 + n_max, dtype=torch.bool)
    memory_mask[:, 0] = False  # 位置 0 是文本嵌入，恒不掩
    for i, b in enumerate(batch):
        n = int(b["timestamps"].shape[0])
        memory_mask[i, 1 : 1 + n] = False  # 有效词位不掩；补零词位保持 True

    return {
        "audio_features": audio_features,
        "text": texts,
        "timestamps": timestamps,
        "memory_mask": memory_mask,
        "codes": codes,
        "blendshape": blendshape,
        "valid_frames": valid_frames,
        "valid_codes": valid_codes,
        "clip_id": clip_ids,
        "start_frame": start_frames,
        "evidence_schema_version": EVIDENCE_SCHEMA_VERSION,
        "evidence_status": evidence_status,
        "direct_frame_mask": direct_frame_mask,
        "change_endpoint_weights": change_endpoint_weights,
        "blink_reference": blink_references,
    }


def _legacy_evidence_status(valid_frames: int, length: int) -> torch.Tensor:
    """旧手工 batch fixture 的兼容默认：真实帧按证据未知，padding 同样未知。"""
    del valid_frames
    return torch.full(
        (length,),
        int(EvidenceStatusCode.UNKNOWN),
        dtype=torch.int8,
    )


def _legacy_direct_mask(valid_frames: int, length: int) -> torch.Tensor:
    """旧手工 fixture 未提供证据时保持原有窗口掩码行为。"""
    return torch.arange(length) < valid_frames


def _legacy_endpoint_weights(valid_frames: int, length: int) -> torch.Tensor:
    """旧手工 fixture 未提供证据时保持原有窗口掩码行为。"""
    return (torch.arange(length) < valid_frames).to(torch.float32)


def blendshape_collate(
    batch: list[torch.Tensor | BlendshapeSample],
) -> BlendshapeBatch:
    """聚合阶段 1 样本；兼容旧实验直接返回 Tensor 的 Dataset。"""
    if not batch:
        raise ValueError("blendshape_collate 收到空 batch")
    blends: list[torch.Tensor] = []
    statuses: list[torch.Tensor] = []
    direct_masks: list[torch.Tensor] = []
    endpoint_weights: list[torch.Tensor] = []
    blink_references: list[dict[str, Any]] = []
    valid_frames: list[int] = []
    clip_ids: list[str] = []
    start_frames: list[int] = []
    for index, sample in enumerate(batch):
        if isinstance(sample, torch.Tensor):
            length = sample.shape[0]
            blends.append(sample)
            valid_frames.append(length)
            statuses.append(_legacy_evidence_status(length, length))
            direct_masks.append(_legacy_direct_mask(length, length))
            endpoint_weights.append(_legacy_endpoint_weights(length, length))
            clip_ids.append(f"legacy_{index}")
            start_frames.append(0)
            blink_references.append(
                unknown_blink_window_reference(
                    clip_id=f"legacy_{index}",
                    start_frame=0,
                    end_frame=length,
                ).to_dict()
            )
            continue
        blends.append(sample["blendshape"])
        valid_frames.append(int(sample["valid_frames"]))
        statuses.append(sample["evidence_status"])
        direct_masks.append(sample["direct_frame_mask"])
        endpoint_weights.append(sample["change_endpoint_weights"])
        clip_ids.append(str(sample["clip_id"]))
        start_frames.append(int(sample["start_frame"]))
        blink_references.append(
            dict(
                sample.get(
                    "blink_reference",
                    unknown_blink_window_reference(
                        clip_id=str(sample["clip_id"]),
                        start_frame=int(sample["start_frame"]),
                        end_frame=int(sample["start_frame"])
                        + int(sample["valid_frames"]),
                    ).to_dict(),
                )
            )
        )
    result: BlendshapeBatch = {
        "blendshape": torch.stack(blends),
        "valid_frames": torch.tensor(valid_frames, dtype=torch.long),
        "clip_id": clip_ids,
        "start_frame": torch.tensor(start_frames, dtype=torch.long),
        "evidence_schema_version": EVIDENCE_SCHEMA_VERSION,
        "evidence_status": torch.stack(statuses),
        "direct_frame_mask": torch.stack(direct_masks),
        "change_endpoint_weights": torch.stack(endpoint_weights),
        "blink_reference": blink_references,
    }
    activity = [
        sample.get("activity_states") if isinstance(sample, dict) else None
        for sample in batch
    ]
    if any(item is not None for item in activity):
        if any(item is None for item in activity):
            raise ValueError("batch 活动状态必须全部提供")
        present = [item for item in activity if item is not None]
        spans = set(present[0])
        if any(set(item) != spans for item in present):
            raise ValueError("batch 活动跨度不一致")
        result["activity_states"] = {
            span: torch.stack([item[span] for item in present]) for span in spans
        }
    masks = [
        sample.get("anchor_mask") if not isinstance(sample, torch.Tensor) else None
        for sample in batch
    ]
    if any(mask is not None for mask in masks):
        if any(mask is None for mask in masks):
            raise ValueError("batch 锚点掩码缺失")
        result["anchor_mask"] = torch.stack(
            [mask for mask in masks if mask is not None]
        )
        refs = [
            sample.get("anchor_reference")
            if not isinstance(sample, torch.Tensor)
            else None
            for sample in batch
        ]
        if any(ref is None for ref in refs):
            raise ValueError("batch 源锚点参照缺失")
        result["anchor_reference"] = [ref for ref in refs if ref is not None]
    return result
