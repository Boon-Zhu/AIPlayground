"""Blendshape 提取器测试（Mock MediaPipe FaceLandmarker）。

测试策略（B2-9）：Mock 外部依赖 + OmegaConf.create()。
无 YAML 文件依赖，任意环境可运行。
"""

from __future__ import annotations

import os
from collections.abc import Sequence
from unittest import mock

import numpy as np
import pytest
from omegaconf import DictConfig, OmegaConf

from src.data.blendshape_extract import BlendshapeExtractor, BlendshapeFrameStats


# ---------------------------------------------------------------------------
# Mock 工厂
# ---------------------------------------------------------------------------


def _mock_video_capture(n_frames: int, fps: float = 30.0) -> mock.MagicMock:
    """创建 Mock cv2.VideoCapture。"""
    cap = mock.MagicMock()
    frame = np.random.randint(0, 255, (64, 64, 3), dtype=np.uint8)
    reads = [(True, frame.copy()) for _ in range(n_frames)] + [(False, None)]

    cap.read.side_effect = reads  # type: ignore[assignment]
    cap.get.side_effect = lambda prop: {5: fps, 7: n_frames}.get(prop, 0.0)
    return cap


def _mock_detect_results(
    blendshape_sequences: Sequence[list[float] | None],
) -> list[mock.MagicMock]:
    """按帧序创建 Mock FaceLandmarker.detect() 的返回值。

    MediaPipe API: result.face_blendshapes[i] → 第 i 张脸的 blendshape 列表。
    """
    results: list[mock.MagicMock] = []
    for bs_values in blendshape_sequences:
        r = mock.MagicMock()
        if bs_values is not None:
            r.face_blendshapes = [[mock.MagicMock(score=float(v)) for v in bs_values]]
        else:
            r.face_blendshapes = []
        results.append(r)
    return results


def _mock_detect_mixed(
    n_normal: int,
    n_multi: int,
    n_none: int,
) -> list[mock.MagicMock]:
    """创建混合场景 detect 结果：单人 / 多人脸(2张) / 无脸。"""
    results: list[mock.MagicMock] = []

    def _bs_list() -> list[mock.MagicMock]:
        return [mock.MagicMock(score=0.5) for _ in range(52)]

    for _ in range(n_normal):
        r = mock.MagicMock()
        r.face_blendshapes = [_bs_list()]
        results.append(r)
    for _ in range(n_multi):
        r = mock.MagicMock()
        r.face_blendshapes = [_bs_list(), _bs_list()]
        results.append(r)
    for _ in range(n_none):
        r = mock.MagicMock()
        r.face_blendshapes = []
        results.append(r)
    return results


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def default_cfg() -> DictConfig:
    return OmegaConf.create(
        {
            "model_path": "models/face_landmarker_v2_with_blendshapes.task",
            "min_detection_confidence": 0.5,
            "min_tracking_confidence": 0.5,
            "missing_frame_strategy": "interpolate",
            "max_interpolation_gap": 15,
            "fps_target": None,
        }
    )


@pytest.fixture
def extractor(default_cfg) -> BlendshapeExtractor:
    return BlendshapeExtractor(default_cfg)


# ---------------------------------------------------------------------------
# TestConfig
# ---------------------------------------------------------------------------


class TestConfig:
    def test_default_config(self, extractor) -> None:
        assert extractor._missing_frame_strategy == "interpolate"
        assert extractor._max_interpolation_gap == 15

    def test_invalid_missing_strategy_raises(self) -> None:
        cfg = OmegaConf.create(
            {
                "model_path": "model.task",
                "min_detection_confidence": 0.5,
                "min_tracking_confidence": 0.5,
                "missing_frame_strategy": "invalid",
                "max_interpolation_gap": 15,
            }
        )
        with pytest.raises(ValueError, match="missing_frame_strategy"):
            BlendshapeExtractor(cfg)


# ---------------------------------------------------------------------------
# TestMocked
# ---------------------------------------------------------------------------


class TestMocked:
    @staticmethod
    def _patch_extract(extractor, mock_cap, mock_results, n_frames):
        """公共：为 extract() 设置所有必要的 mock 并返回带 mock landmarker 的 patch 栈。"""
        return (
            mock.patch.object(
                extractor, "_open_video", return_value=(mock_cap, 30.0, n_frames)
            ),
            mock.patch.object(
                extractor, "_make_mp_image", return_value=mock.MagicMock()
            ),
            mock.patch.object(
                extractor,
                "_create_landmarker",
                return_value=mock.MagicMock(
                    detect_for_video=mock.MagicMock(side_effect=mock_results),
                    close=mock.MagicMock(),
                ),
            ),
        )

    # ---- 输出形状与值域 -------------------------------------------------

    def test_output_shape_T_52(self, extractor) -> None:
        n = 30
        bs_seq = [[0.5] * 52 for _ in range(n)]
        cap = _mock_video_capture(n)
        results = _mock_detect_results(bs_seq)

        p1, p2, p3 = self._patch_extract(extractor, cap, results, n)
        with p1, p2, p3:
            out = extractor.extract("dummy.mp4")
        assert out.shape == (n, 52)

    def test_output_value_range_0_1(self, extractor) -> None:
        n = 10
        bs_seq = [[i / n] * 52 for i in range(n)]
        cap = _mock_video_capture(n)
        results = _mock_detect_results(bs_seq)

        p1, p2, p3 = self._patch_extract(extractor, cap, results, n)
        with p1, p2, p3:
            out = extractor.extract("dummy.mp4")
        assert np.all(out >= 0.0) and np.all(out <= 1.0)

    def test_output_dtype_float32(self, extractor) -> None:
        n = 5
        bs_seq = [[0.5] * 52 for _ in range(n)]
        cap = _mock_video_capture(n)
        results = _mock_detect_results(bs_seq)

        p1, p2, p3 = self._patch_extract(extractor, cap, results, n)
        with p1, p2, p3:
            out = extractor.extract("dummy.mp4")
        assert out.dtype == np.float32

    # ---- 缺失帧 -------------------------------------------------------

    def test_missing_frames_interpolate(self, extractor) -> None:
        v0, v3, v5 = 0.0, 0.3, 0.5
        bs_seq: list[list[float] | None] = [
            [v0] * 52,
            None,
            None,
            [v3] * 52,
            None,
            [v5] * 52,
        ]
        n = len(bs_seq)
        cap = _mock_video_capture(n)
        results = _mock_detect_results(bs_seq)

        p1, p2, p3 = self._patch_extract(extractor, cap, results, n)
        with p1, p2, p3:
            out = extractor.extract("dummy.mp4")
        assert out.shape == (n, 52)
        assert v0 < out[1, 0] < v3
        assert v3 < out[4, 0] < v5

    def test_missing_frames_copy_last(self, extractor) -> None:
        extractor._missing_frame_strategy = "copy_last"
        v0, v2 = 0.1, 0.3
        bs_seq: list[list[float] | None] = [
            [v0] * 52,
            None,
            [v2] * 52,
            None,
            None,
        ]
        n = len(bs_seq)
        cap = _mock_video_capture(n)
        results = _mock_detect_results(bs_seq)

        p1, p2, p3 = self._patch_extract(extractor, cap, results, n)
        with p1, p2, p3:
            out = extractor.extract("dummy.mp4")
        np.testing.assert_array_almost_equal(out[1], out[0])
        np.testing.assert_array_almost_equal(out[3], out[2])
        np.testing.assert_array_almost_equal(out[4], out[2])

    def test_all_frames_no_face_raises(self, extractor) -> None:
        n = 5
        bs_seq = [None] * n
        cap = _mock_video_capture(n)
        results = _mock_detect_results(bs_seq)

        p1, p2, p3 = self._patch_extract(extractor, cap, results, n)
        with p1, p2, p3:
            with pytest.raises(ValueError, match="未检出人脸"):
                extractor.extract("dummy.mp4")

    # ---- 多人脸（G11 + N1）--------------------------------------------

    def test_multi_face_ratio_denominator(self, extractor) -> None:
        """N1: 分母 = 有脸帧数。6 无脸 + 4 多人脸 → 4/4=100% > 50%。"""
        n = 10
        cap = _mock_video_capture(n)
        results = _mock_detect_mixed(n_normal=0, n_multi=4, n_none=6)

        p1, p2, p3 = self._patch_extract(extractor, cap, results, n)
        with p1, p2, p3:
            with pytest.raises(ValueError, match="多人脸帧占比"):
                extractor.extract("dummy.mp4")

    def test_multi_face_ratio_below_threshold_ok(self, extractor) -> None:
        n = 10
        cap = _mock_video_capture(n)
        results = _mock_detect_mixed(n_normal=8, n_multi=2, n_none=0)

        p1, p2, p3 = self._patch_extract(extractor, cap, results, n)
        with p1, p2, p3:
            out = extractor.extract("dummy.mp4")
        assert out.shape == (n, 52)

    # ---- 连续缺失（N2）-----------------------------------------------

    def test_max_interpolation_gap_exceeded_raises(self, extractor) -> None:
        n = 20
        bs_seq = [None] * 16 + [[0.5] * 52 for _ in range(4)]  # gap=16 > 15
        cap = _mock_video_capture(n)
        results = _mock_detect_results(bs_seq)

        p1, p2, p3 = self._patch_extract(extractor, cap, results, n)
        with p1, p2, p3:
            with pytest.raises(ValueError, match="max_interpolation_gap"):
                extractor.extract("dummy.mp4")

    def test_max_interpolation_gap_within_limit_ok(self, extractor) -> None:
        n = 20
        bs_seq = [None] * 15 + [[0.5] * 52 for _ in range(5)]  # gap=15
        cap = _mock_video_capture(n)
        results = _mock_detect_results(bs_seq)

        p1, p2, p3 = self._patch_extract(extractor, cap, results, n)
        with p1, p2, p3:
            out = extractor.extract("dummy.mp4")
        assert out.shape == (n, 52)

    # ---- FaceLandmarker 创建失败（N5）---------------------------------

    def test_landmarker_creation_failure_wraps_error(self, extractor) -> None:
        with mock.patch.object(extractor, "_ensure_model_loaded"):
            with mock.patch(
                "mediapipe.tasks.python.vision.FaceLandmarker.create_from_options",
                side_effect=RuntimeError("MediaPipe internal error"),
            ):
                with pytest.raises(
                    RuntimeError, match="MediaPipe FaceLandmarker 初始化失败"
                ):
                    extractor._create_landmarker()

    # ---- extract_to_file ----------------------------------------------

    def test_extract_to_file_saves_npy(self, extractor, tmp_path) -> None:
        n = 5
        bs_seq = [[0.5] * 52 for _ in range(n)]
        cap = _mock_video_capture(n)
        results = _mock_detect_results(bs_seq)
        output = tmp_path / "test.npy"

        p1, p2, p3 = self._patch_extract(extractor, cap, results, n)
        with p1, p2, p3:
            out = extractor.extract_to_file("dummy.mp4", str(output))
        assert os.path.isfile(str(output))
        np.testing.assert_array_equal(out, np.load(str(output)))

    def test_extract_to_file_skip_existing(self, extractor, tmp_path) -> None:
        output = tmp_path / "existing.npy"
        old = np.random.rand(10, 52).astype(np.float32)
        np.save(str(output), old)

        with mock.patch.object(extractor, "extract") as mock_e:
            r = extractor.extract_to_file("dummy.mp4", str(output), force=False)
            mock_e.assert_not_called()
            np.testing.assert_array_equal(r, old)

        new = np.random.rand(5, 52).astype(np.float32)
        with mock.patch.object(extractor, "extract", return_value=new):
            r = extractor.extract_to_file("dummy.mp4", str(output), force=True)
            np.testing.assert_array_equal(r, new)

    # ---- 文件错误 -----------------------------------------------------

    def test_video_not_found_raises(self, extractor) -> None:
        with pytest.raises(FileNotFoundError, match="视频文件不存在"):
            extractor.extract("nonexistent_video.mp4")


# ---------------------------------------------------------------------------
# TestFrameStats（有效帧统计暴露，质量门数据来源）
# ---------------------------------------------------------------------------


class TestFrameStats:
    def test_last_frame_stats_none_before_extract(self, extractor) -> None:
        assert extractor.last_frame_stats is None

    def test_last_frame_stats_mixed_counts(self, extractor) -> None:
        """N1: valid 仅计单人脸帧；三类计数之和 = 总帧数。"""
        n = 10
        cap = _mock_video_capture(n)
        results = _mock_detect_mixed(n_normal=6, n_multi=2, n_none=2)

        p1, p2, p3 = TestMocked._patch_extract(extractor, cap, results, n)
        with p1, p2, p3:
            extractor.extract("dummy.mp4")

        stats = extractor.last_frame_stats
        assert stats is not None
        assert stats.total_frames == n
        assert stats.valid_frames == 6
        assert stats.multi_face_frames == 2
        assert stats.no_face_frames == 2
        assert stats.valid_frame_ratio == pytest.approx(0.6)

    def test_valid_frame_ratio_zero_when_no_frames(self) -> None:
        stats = BlendshapeFrameStats(
            total_frames=0,
            valid_frames=0,
            no_face_frames=0,
            multi_face_frames=0,
        )
        assert stats.valid_frame_ratio == 0.0

    def test_stats_available_on_multi_face_failure(self, extractor) -> None:
        """多人脸占比超限抛错时统计仍可读（供失败清单归类）。"""
        n = 10
        cap = _mock_video_capture(n)
        results = _mock_detect_mixed(n_normal=0, n_multi=4, n_none=6)

        p1, p2, p3 = TestMocked._patch_extract(extractor, cap, results, n)
        with p1, p2, p3:
            with pytest.raises(ValueError, match="多人脸帧占比"):
                extractor.extract("dummy.mp4")

        stats = extractor.last_frame_stats
        assert stats is not None
        assert stats.multi_face_frames == 4
        assert stats.valid_frames == 0

    def test_extract_to_file_skip_existing_leaves_stats_none(
        self, extractor, tmp_path
    ) -> None:
        """命中已存在产物时未执行提取，统计为 None（质量门按无法判定跳过）。"""
        output = tmp_path / "existing.npy"
        np.save(str(output), np.zeros((5, 52), dtype=np.float32))
        extractor.extract_to_file("dummy.mp4", str(output), force=False)
        assert extractor.last_frame_stats is None


# ---------------------------------------------------------------------------
# TestCLI
# ---------------------------------------------------------------------------


class TestCLI:
    def test_required_args(self) -> None:
        import subprocess
        import sys

        r = subprocess.run(
            [sys.executable, "-m", "src.data.blendshape_extract"],
            capture_output=True,
            text=True,
        )
        assert r.returncode != 0

    def test_help(self) -> None:
        import subprocess
        import sys

        r = subprocess.run(
            [sys.executable, "-m", "src.data.blendshape_extract", "--help"],
            capture_output=True,
            text=True,
        )
        assert r.returncode == 0
        assert "video_path" in r.stdout
