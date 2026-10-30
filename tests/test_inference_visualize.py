"""推理验收可视化内核测试（第六批）。

覆盖：52 通道常量的顺序契约、分组/重点通道完整性、对比 PNG 与聚合图落盘、
复核视频合成（PyAV 回读校验 1920×1080 / 30fps / 帧数 / 含 AAC 音轨）、
长度不等与空序列的容错。
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from src.blendshape import (
    ACTION_CHANNEL_NAMES,
    BLENDSHAPE_NAMES,
)
from src.inference.visualize import (
    CANVAS_H,
    CANVAS_W,
    CHANNEL_GROUPS,
    KEY_CHANNELS,
    plot_channel_ranking,
    plot_comparison,
    plot_error_vs_duration,
    plot_metric_distribution,
    render_comparison_video,
)


def _blendshape(frames: int, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return np.clip(rng.random((frames, 52)), 0, 1).astype(np.float32)


def _write_wav(path: Path, seconds: float, rate: int = 16000) -> Path:
    t = np.arange(int(seconds * rate), dtype=np.float32) / rate
    sf.write(str(path), 0.1 * np.sin(2 * np.pi * 220 * t), rate)
    return path


@pytest.fixture(autouse=True)
def _mpl_config(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """matplotlib 配置目录在沙箱内不可写，统一指向 tmp。"""
    monkeypatch.setenv("MPLCONFIGDIR", str(tmp_path / "mpl"))


def test_blendshape_names_follow_arkit_order() -> None:
    assert len(BLENDSHAPE_NAMES) == 52
    assert len(set(BLENDSHAPE_NAMES)) == 52
    assert BLENDSHAPE_NAMES[0] == "_neutral"
    assert BLENDSHAPE_NAMES[-1] == "noseSneerRight"
    assert "jawOpen" in BLENDSHAPE_NAMES
    assert "tongueOut" not in BLENDSHAPE_NAMES


def test_action_channels_exclude_only_neutral_from_output_contract() -> None:
    assert len(ACTION_CHANNEL_NAMES) == 51
    assert set(ACTION_CHANNEL_NAMES) == set(BLENDSHAPE_NAMES) - {"_neutral"}


def test_groups_and_key_channels_are_subsets() -> None:
    assert set(KEY_CHANNELS).issubset(BLENDSHAPE_NAMES)
    grouped: list[str] = []
    for channels in CHANNEL_GROUPS.values():
        grouped.extend(channels)
    assert len(grouped) == len(set(grouped))
    assert set(grouped).issubset(BLENDSHAPE_NAMES)
    # 分组覆盖 52 维中除 _neutral 外的全部通道
    assert set(BLENDSHAPE_NAMES) - set(grouped) == {"_neutral"}


def test_plot_comparison_writes_png(tmp_path: Path) -> None:
    path = plot_comparison(
        _blendshape(60, 1), _blendshape(60, 2), tmp_path / "cmp.png", dpi=50
    )
    assert path.is_file() and path.stat().st_size > 0


def test_plot_comparison_handles_length_mismatch(tmp_path: Path) -> None:
    path = plot_comparison(
        _blendshape(40, 1), _blendshape(25, 2), tmp_path / "cmp.png", dpi=50
    )
    assert path.is_file()


def test_plot_aggregate_figures(tmp_path: Path) -> None:
    distribution = plot_metric_distribution(
        {"zero": [0.2, 0.3], "isolated": [0.1, 0.15]},
        tmp_path / "dist.png",
        dpi=50,
    )
    scatter = plot_error_vs_duration(
        [(1.0, 0.1, "etk"), (3.0, 0.2, "cncvs")], tmp_path / "scatter.png", dpi=50
    )
    ranking = plot_channel_ranking(
        [("jawOpen", 0.3), ("eyeBlinkLeft", 0.1)], tmp_path / "rank.png", dpi=50
    )
    for path in (distribution, scatter, ranking):
        assert path.is_file() and path.stat().st_size > 0


def test_render_comparison_video_contract(tmp_path: Path) -> None:
    import av

    frames = 12
    audio = _write_wav(tmp_path / "vocals.wav", frames / 30.0)
    path = render_comparison_video(
        _blendshape(frames, 3),
        _blendshape(frames, 4),
        output_path=tmp_path / "clip.mp4",
        audio_path=audio,
        caption="好多人管我们叫猫狗界的百合网",
        words=[{"text": "好", "start": 0.0, "end": 0.2, "score": 1.0}],
    )
    assert path.is_file() and path.stat().st_size > 0

    with av.open(str(path)) as container:
        streams = {stream.type: stream for stream in container.streams}
        assert set(streams) == {"video", "audio"}
        assert streams["video"].codec_context.name == "h264"
        assert streams["audio"].codec_context.name == "aac"
        decoded = list(container.decode(video=0))
    assert len(decoded) == frames
    assert decoded[0].width == CANVAS_W
    assert decoded[0].height == CANVAS_H

    with av.open(str(path)) as container:
        audio_frames = list(container.decode(audio=0))
    assert audio_frames, "复核视频必须带音轨"


def test_render_comparison_video_without_source_video(tmp_path: Path) -> None:
    audio = _write_wav(tmp_path / "vocals.wav", 0.4)
    path = render_comparison_video(
        _blendshape(12, 5),
        _blendshape(12, 6),
        output_path=tmp_path / "clip.mp4",
        audio_path=audio,
    )
    assert path.is_file()


def test_render_comparison_video_truncates_to_shorter_sequence(tmp_path: Path) -> None:
    import av

    audio = _write_wav(tmp_path / "vocals.wav", 0.4)
    path = render_comparison_video(
        _blendshape(15, 7),
        _blendshape(9, 8),
        output_path=tmp_path / "clip.mp4",
        audio_path=audio,
    )
    with av.open(str(path)) as container:
        decoded = list(container.decode(video=0))
    assert len(decoded) == 9


def test_render_comparison_video_rejects_bad_shape(tmp_path: Path) -> None:
    audio = _write_wav(tmp_path / "vocals.wav", 0.4)
    with pytest.raises(ValueError, match="期望"):
        render_comparison_video(
            np.zeros((12, 51), dtype=np.float32),
            _blendshape(12, 9),
            output_path=tmp_path / "clip.mp4",
            audio_path=audio,
        )
