"""多模态 Dataset 测试：窗口对齐 / 掩码 / LRU / collate / 合成数据。

测试策略：tmp_path 造真实文件结构（npy/pt/json），无外部依赖。
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import torch

from src.blendshape import BLENDSHAPE_NAMES
from src.data.blink_references import (
    BlinkDetectionSettings,
    BlinkReferenceConsumerSettings,
    build_blink_source_reference,
    write_blink_source_reference,
)
from src.data.dataset import (
    BlendshapeDataset,
    BlendshapeSample,
    MultimodalSample,
    MultimodalDataset,
    SyntheticBlendshapeDataset,
    SyntheticMultimodalDataset,
    blendshape_collate,
    multimodal_collate,
)
from src.data.missing_evidence import EvidenceStatus, write_blendshape_evidence


def _make_clip(
    data_dir: Path,
    clip_id: str,
    t_frames: int,
    *,
    words: list[dict[str, object]] | None = None,
    feature_len: int = 1500,
) -> Path:
    """创建完整片段目录（五个必需文件）。"""
    clip_dir = data_dir / clip_id
    clip_dir.mkdir(parents=True, exist_ok=True)

    rng = np.random.RandomState(hash(clip_id) % (2**32))
    np.save(
        clip_dir / f"{clip_id}_blendshape.npy",
        rng.uniform(0, 1, (t_frames, 52)).astype(np.float32),
    )
    torch.save(
        torch.zeros(feature_len, 1280), clip_dir / f"{clip_id}_audio_features.pt"
    )
    n_codes = (t_frames - t_frames % 3) // 3
    np.save(clip_dir / f"{clip_id}_codes.npy", np.arange(n_codes, dtype=np.int64))

    if words is None:
        words = [
            {"text": "你", "start": 0.2, "end": 0.5, "score": 0.9},
            {"text": "好", "start": 0.6, "end": 0.9, "score": 0.9},
        ]
    (clip_dir / f"{clip_id}_alignment.json").write_text(
        json.dumps(words, ensure_ascii=False), encoding="utf-8"
    )
    summary = {"emotion": "平静", "traits": ["沉稳"], "context": "日常对话"}
    (clip_dir / f"{clip_id}_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False), encoding="utf-8"
    )
    return clip_dir


class TestWindows:
    def test_window_count_and_stride(self, tmp_path: Path) -> None:
        """T=180、seq=90、stride=45 → 3 个窗口（0/45/90，B3-30）。"""
        _make_clip(tmp_path, "clip_001", 180)
        ds = MultimodalDataset(str(tmp_path), ["clip_001"], seq_len=90, stride=45)
        assert ds.windows == [(0, 0), (0, 45), (0, 90)]
        assert len(ds) == 3

    def test_tail_window_rounds_down_to_multiple_of_3(self, tmp_path: Path) -> None:
        """T=100：尾部窗 10 → 向下取整到 9（B3-30）。"""
        _make_clip(tmp_path, "clip_002", 100)
        ds = MultimodalDataset(str(tmp_path), ["clip_002"], seq_len=90, stride=45)
        assert ds.windows == [(0, 0), (0, 9)]

    def test_tail_window_dedup(self, tmp_path: Path) -> None:
        """T=91：尾部窗取整后与已有窗口重复 → 跳过（B3-30）。"""
        _make_clip(tmp_path, "clip_003", 91)
        ds = MultimodalDataset(str(tmp_path), ["clip_003"], seq_len=90, stride=45)
        assert ds.windows == [(0, 0)]


class TestBlendshapeDatasetFiles:
    def test_files_param_restricts_loading(self, tmp_path: Path) -> None:
        """files 显式列表只加载指定文件（T-5，向后兼容）。"""
        for name in ("a", "b"):
            np.save(
                tmp_path / f"{name}.npy",
                np.random.RandomState(0).uniform(0, 1, (90, 52)).astype(np.float32),
            )
        ds = BlendshapeDataset(
            str(tmp_path), seq_len=90, stride=45, files=[str(tmp_path / "a.npy")]
        )
        assert ds.files == [str(tmp_path / "a.npy")]
        assert len(ds) == 1

    def test_window_valid_frames_short_clip(self, tmp_path: Path) -> None:
        """短片段（38 帧）窗口 valid_frames=38（T-11）。"""
        np.save(
            tmp_path / "short.npy",
            np.random.RandomState(0).uniform(0, 1, (38, 52)).astype(np.float32),
        )
        ds = BlendshapeDataset(str(tmp_path), seq_len=90, stride=45)
        assert len(ds) == 1
        assert ds.window_valid_frames(0) == 38

    def test_window_valid_frames_full_window(self, tmp_path: Path) -> None:
        """长片段（180 帧）窗口 valid_frames=seq_len。"""
        np.save(
            tmp_path / "long.npy",
            np.random.RandomState(0).uniform(0, 1, (180, 52)).astype(np.float32),
        )
        ds = BlendshapeDataset(str(tmp_path), seq_len=90, stride=45)
        assert len(ds) == 3
        assert all(ds.window_valid_frames(i) == 90 for i in range(3))

    def test_synthetic_window_valid_frames(self) -> None:
        """合成数据集窗口恒为完整帧数（接口对称，T-11）。"""
        ds = SyntheticBlendshapeDataset(num_samples=2, seq_len=90)
        assert ds.window_valid_frames(0) == 90
        assert ds.window_valid_frames(1) == 90

    def test_short_clip_single_window_padded(self, tmp_path: Path) -> None:
        """短片段：单窗口 zero-pad + valid_frames/valid_codes（决议 #13/B3-31）。"""
        _make_clip(tmp_path, "clip_004", 60)
        ds = MultimodalDataset(str(tmp_path), ["clip_004"], seq_len=90, stride=45)
        assert len(ds) == 1
        sample = ds[0]
        assert sample["valid_frames"] == 60
        assert sample["valid_codes"] == 20
        assert sample["start_frame"] == 0
        blend = sample["blendshape"]
        assert blend.shape == (90, 52)
        assert torch.equal(blend[60:], torch.zeros(30, 52))  # 填充区为零
        codes = sample["codes"]
        assert codes.shape == (30,)
        assert torch.equal(codes[20:], torch.zeros(10, dtype=torch.long))

    def test_valid_codes_truncated_clip(self, tmp_path: Path) -> None:
        """T=95 → 31 码；尾部窗 start=3 → valid_codes=30 且码全为真实值。"""
        _make_clip(tmp_path, "clip_005", 95)
        ds = MultimodalDataset(str(tmp_path), ["clip_005"], seq_len=90, stride=45)
        assert ds.windows == [(0, 0), (0, 3)]
        s0 = ds[0]
        s1 = ds[1]
        assert s0["valid_codes"] == 30
        assert s1["valid_codes"] == 30
        assert s1["start_frame"] == 3
        assert (s1["codes"] == torch.arange(1, 31, dtype=torch.long)).all()


class TestWindowSlicing:
    def test_timestamps_overlap_filter(self, tmp_path: Path) -> None:
        """仅保留与窗口重叠的词（B3-26）；边界词（end==start 或 start==end）排除。"""
        words = [
            {"text": "a", "start": 0.1, "end": 0.3, "score": 1.0},
            {"text": "b", "start": 0.5, "end": 0.8, "score": 1.0},
            {"text": "c", "start": 2.5, "end": 2.9, "score": 1.0},
            {"text": "d", "start": 4.0, "end": 4.5, "score": 1.0},
            {"text": "e", "start": 3.0, "end": 3.4, "score": 1.0},  # start==窗口 end
            {"text": "f", "start": -0.5, "end": 0.0, "score": 1.0},  # end==窗口 start
        ]
        _make_clip(tmp_path, "clip_006", 150, words=words)
        ds = MultimodalDataset(str(tmp_path), ["clip_006"], seq_len=90, stride=45)
        ts = ds[0]["timestamps"]
        assert ts.shape == (3, 2)  # a/b/c 重叠；d/e/f 排除
        assert ts[0, 0].item() == pytest.approx(0.1)
        assert ts[0, 1].item() == pytest.approx(0.3)

    def test_timestamps_max_words_truncation(self, tmp_path: Path) -> None:
        """超过 max_words 的词从尾部截断（B3-26）。"""
        words = [
            {"text": str(i), "start": 0.1 * i, "end": 0.1 * i + 0.05, "score": 1.0}
            for i in range(5)
        ]
        _make_clip(tmp_path, "clip_007", 150, words=words)
        ds = MultimodalDataset(str(tmp_path), ["clip_007"], max_words=2)
        assert ds[0]["timestamps"].shape == (2, 2)

    def test_timestamps_empty_window(self, tmp_path: Path) -> None:
        """窗口内无词 → timestamps (0, 2)（B3-9）。"""
        words = [{"text": "x", "start": 10.0, "end": 10.5, "score": 1.0}]
        _make_clip(tmp_path, "clip_008", 150, words=words)
        ds = MultimodalDataset(str(tmp_path), ["clip_008"])
        assert ds[0]["timestamps"].shape == (0, 2)

    def test_audio_slice(self, tmp_path: Path) -> None:
        """音频特征按窗口时间切片：start=45（1.5s）→ [75, 225)（B3-29）。"""
        _make_clip(tmp_path, "clip_009", 180)
        ds = MultimodalDataset(str(tmp_path), ["clip_009"], seq_len=90, stride=45)
        features = torch.load(
            tmp_path / "clip_009" / "clip_009_audio_features.pt", weights_only=True
        )
        features[75:225] = 1.0  # 标记窗口切片区域
        torch.save(features, tmp_path / "clip_009" / "clip_009_audio_features.pt")

        win = ds[1]["audio_features"]
        assert win.shape == (150, 1280)
        assert win[0, 0].item() == 1.0
        assert ds[0]["audio_features"][0, 0].item() == 0.0

    def test_audio_slice_pads_short(self, tmp_path: Path) -> None:
        """特征短于窗口 → 补零（B3-29）。"""
        _make_clip(tmp_path, "clip_010", 60, feature_len=100)
        ds = MultimodalDataset(str(tmp_path), ["clip_010"], seq_len=90, stride=45)
        win = ds[0]["audio_features"]
        assert win.shape == (150, 1280)
        assert torch.equal(win[100:], torch.zeros(50, 1280))

    def test_real_dataset_consumes_source_blink_reference(self, tmp_path: Path) -> None:
        """完整源片段参照经 Dataset 映射到窗口并由 collate 保留。"""
        clip_id = "clip_blink"
        clip_dir = _make_clip(tmp_path, clip_id, 90)
        blend_path = clip_dir / f"{clip_id}_blendshape.npy"
        sequence = np.zeros((90, 52), dtype=np.float32)
        right = BLENDSHAPE_NAMES.index("eyeBlinkRight")
        sequence[50, right] = 0.9
        np.save(blend_path, sequence)
        statuses = [EvidenceStatus.RELIABLE] * 90
        write_blendshape_evidence(
            blend_path,
            statuses=statuses,
            reasons=["ok"] * 90,
            metadata={"fixture": "TEST ONLY dataset-blink-v1"},
        )
        source = build_blink_source_reference(
            clip_id=clip_id,
            sequence=sequence,
            evidence_statuses=statuses,
            fps=30,
            settings=BlinkDetectionSettings(
                close_threshold=0.8,
                pair_tolerance_frames=1,
                plateau_atol=1e-6,
                source_start_known=True,
                source_end_known=True,
            ),
            rule_version="TEST ONLY dataset-blink-v1",
        )
        write_blink_source_reference(blend_path, source)

        ds = MultimodalDataset(
            str(tmp_path),
            [clip_id],
            seq_len=90,
            stride=45,
            blink_references=BlinkReferenceConsumerSettings(required=True),
        )
        sample = ds[0]
        batch = multimodal_collate([sample])
        blink_reference = sample.get("blink_reference")
        assert blink_reference is not None

        assert blink_reference["right"]["event_ids"] == [source.events[0].event_id]
        assert blink_reference["right"]["state"] == "complete"
        assert blink_reference["events"][0]["event_id"] == source.events[0].event_id
        assert blink_reference["events"][0]["representative_frame"] == 50.0
        assert blink_reference["events"][0]["match_end_frame"] == 90.0
        assert batch["blink_reference"] == [blink_reference]


class TestValidation:
    def test_duplicate_clip_ids_raise(self, tmp_path: Path) -> None:
        _make_clip(tmp_path, "clip_011", 90)
        with pytest.raises(ValueError, match="重复"):
            MultimodalDataset(str(tmp_path), ["clip_011", "clip_011"])

    def test_empty_clip_ids_raise(self, tmp_path: Path) -> None:
        with pytest.raises(ValueError, match="不能为空"):
            MultimodalDataset(str(tmp_path), [])

    def test_missing_file_raises(self, tmp_path: Path) -> None:
        clip_dir = _make_clip(tmp_path, "clip_012", 90)
        (clip_dir / "clip_012_summary.json").unlink()
        with pytest.raises(FileNotFoundError, match="summary"):
            MultimodalDataset(str(tmp_path), ["clip_012"])

    def test_required_blink_reference_sidecar_missing_fails(
        self, tmp_path: Path
    ) -> None:
        """正式要求参照时，缺 sidecar 不得静默降级。"""
        _make_clip(tmp_path, "clip_blink_missing", 90)
        with pytest.raises(FileNotFoundError, match="眨眼参照"):
            MultimodalDataset(
                str(tmp_path),
                ["clip_blink_missing"],
                blink_references=BlinkReferenceConsumerSettings(required=True),
            )

    def test_unknown_clip_id_raises(self, tmp_path: Path) -> None:
        _make_clip(tmp_path, "clip_013", 90)
        with pytest.raises(FileNotFoundError):
            MultimodalDataset(str(tmp_path), ["clip_013", "nope_000"])

    def test_metadata_fields(self, tmp_path: Path) -> None:
        """样本附带 clip_id / start_frame 元数据（B3-33）。"""
        _make_clip(tmp_path, "clip_014", 180)
        ds = MultimodalDataset(str(tmp_path), ["clip_014"], seq_len=90, stride=45)
        sample = ds[1]
        assert sample["clip_id"] == "clip_014"
        assert sample["start_frame"] == 45


class TestLRU:
    def test_bounded_cache_evicts_oldest(self, tmp_path: Path) -> None:
        """有界 LRU：超容量淘汰最久未用（B3-35）。"""
        for i in range(3):
            _make_clip(tmp_path, f"clip_{i:03d}", 100)
        ds = MultimodalDataset(
            str(tmp_path),
            [f"clip_{i:03d}" for i in range(3)],
            seq_len=90,
            stride=45,
            max_cached_clips=2,
        )
        # clip_000 两个窗口、clip_001 两个窗口、clip_002 两个窗口
        ds[0]  # 载入 clip_000
        ds[2]  # 载入 clip_001
        ds[4]  # 载入 clip_002 → 淘汰 clip_000
        assert len(ds._cache) == 2
        assert "clip_000" not in ds._cache
        assert set(ds._cache) == {"clip_001", "clip_002"}

        ds[1]  # 再次访问 clip_000 → 重新载入，淘汰 clip_001
        assert "clip_001" not in ds._cache


class TestCollate:
    def test_zero_valid_frames_produce_unknown_empty_blink_references(self) -> None:
        """两阶段保留源坐标和零有效帧，不把空窗口当作明确无事件。"""
        multimodal = SyntheticMultimodalDataset(num_samples=1)[0]
        multimodal["valid_frames"] = 0
        multimodal["valid_codes"] = 0
        multimodal["start_frame"] = 12
        blendshape: BlendshapeSample = {
            "blendshape": torch.zeros(90, 52),
            "valid_frames": 0,
            "clip_id": "empty_stage1",
            "start_frame": 12,
            "evidence_status": torch.zeros(90, dtype=torch.int8),
            "direct_frame_mask": torch.zeros(90, dtype=torch.bool),
            "change_endpoint_weights": torch.zeros(90),
        }
        for batch in (
            multimodal_collate([multimodal]),
            blendshape_collate([blendshape]),
        ):
            assert batch["valid_frames"].tolist() == [0]
            reference = batch["blink_reference"][0]
            assert reference["clip_id"] == batch["clip_id"][0]
            assert (reference["start_frame"], reference["end_frame"]) == (12, 12)
            assert reference["events"] == []
            for eye in ("left", "right"):
                assert reference[eye]["state"] == "incomplete_or_uncertain"
                assert reference[eye]["reliable_ranges"] == []
                assert reference[eye]["unknown_attributes"] == ["event_presence"]

    def test_shapes_and_memory_mask(self) -> None:
        """collate：张量 stack、文本列表、时间戳补零 + memory_mask（B3-32）。"""
        batch: list[MultimodalSample] = [
            {
                "audio_features": torch.zeros(150, 1280),
                "text": "样本一",
                "timestamps": torch.zeros(0, 2),  # 空词窗口
                "codes": torch.zeros(30, dtype=torch.long),
                "blendshape": torch.zeros(90, 52),
                "valid_frames": 90,
                "valid_codes": 30,
                "clip_id": "clip_a",
                "start_frame": 0,
            },
            {
                "audio_features": torch.zeros(150, 1280),
                "text": "样本二",
                "timestamps": torch.tensor([[0.1, 0.4], [0.5, 0.9], [1.0, 1.5]]),
                "codes": torch.ones(30, dtype=torch.long),
                "blendshape": torch.ones(90, 52),
                "valid_frames": 90,
                "valid_codes": 30,
                "clip_id": "clip_b",
                "start_frame": 45,
            },
        ]
        out = multimodal_collate(batch)
        assert out["audio_features"].shape == (2, 150, 1280)
        assert out["codes"].shape == (2, 30)
        assert out["blendshape"].shape == (2, 90, 52)
        assert out["text"] == ["样本一", "样本二"]
        assert out["clip_id"] == ["clip_a", "clip_b"]
        assert torch.equal(out["start_frame"], torch.tensor([0, 45]))
        assert out["timestamps"].shape == (2, 3, 2)
        # memory_mask：位置 0 恒 False；样本一 1..3 全 True（补零），样本二全 False
        expected = torch.tensor(
            [[False, True, True, True], [False, False, False, False]]
        )
        assert torch.equal(out["memory_mask"], expected)

    def test_real_dataset_batch(self, tmp_path: Path) -> None:
        """真实 Dataset → collate 全链路形状正确（冒烟）。"""
        for i in range(2):
            _make_clip(tmp_path, f"clip_{i:03d}", 150)
        ds = MultimodalDataset(str(tmp_path), ["clip_000", "clip_001"])
        batch = [ds[0], ds[2]]  # 两个片段的第一个窗口
        out = multimodal_collate(batch)
        assert out["audio_features"].shape == (2, 150, 1280)
        assert out["codes"].shape == (2, 30)
        assert out["blendshape"].shape == (2, 90, 52)
        assert out["memory_mask"].shape[0] == 2
        assert out["memory_mask"][:, 0].tolist() == [False, False]

    def test_empty_batch_raises(self) -> None:
        with pytest.raises(ValueError, match="空 batch"):
            multimodal_collate([])


class TestSynthetic:
    def test_determinism_and_shapes(self) -> None:
        """同 seed 同样本；字段形状与真实 Dataset 一致（B3-34）。"""
        ds1 = SyntheticMultimodalDataset(num_samples=3, seed=42)
        ds2 = SyntheticMultimodalDataset(num_samples=3, seed=42)
        ds3 = SyntheticMultimodalDataset(num_samples=3, seed=7)
        for idx in range(3):
            s1, s2, s3 = ds1[idx], ds2[idx], ds3[idx]
            assert torch.equal(s1["audio_features"], s2["audio_features"])
            assert torch.equal(s1["codes"], s2["codes"])
            assert torch.equal(s1["blendshape"], s2["blendshape"])
            assert not torch.equal(s1["codes"], s3["codes"])
            assert s1["audio_features"].shape == (150, 1280)
            assert s1["codes"].shape == (30,)
            assert s1["blendshape"].shape == (90, 52)
            assert 2 <= s1["timestamps"].shape[0] <= 6
            assert s1["timestamps"].shape[1] == 2
            assert s1["clip_id"] == f"synthetic_{idx}"
            assert s1["start_frame"] == 0
            assert s1["valid_frames"] == 90
            assert s1["valid_codes"] == 30

    def test_codebook_size_upper_bound(self) -> None:
        ds = SyntheticMultimodalDataset(num_samples=5, codebook_size=8, seed=1)
        for idx in range(5):
            assert ds[idx]["codes"].max().item() < 8

    def test_collate_works(self) -> None:
        ds = SyntheticMultimodalDataset(num_samples=4, seed=42)
        out = multimodal_collate([ds[i] for i in range(4)])
        assert out["audio_features"].shape == (4, 150, 1280)
        assert out["codes"].shape == (4, 30)
