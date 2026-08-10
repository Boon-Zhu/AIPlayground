"""视频切分器测试（Mock PyAV 容器 + 真实文件系统）。

测试策略（B2-9）：Mock av.open + OmegaConf.create()，无真实视频依赖。
切分流语义用 mock 容器验证（Q11），文件产物用 tmp_path 验证。

Q11: mock.patch("av.open") 打真实 av 模块属性，函数内惰性 import av 生效；
     _verify_output 用 mock.patch.object 短路。
"""

from __future__ import annotations

import json
import logging
from fractions import Fraction
from pathlib import Path
from unittest import mock

import pytest
from omegaconf import DictConfig, OmegaConf

from src.data.video_splitter import SegmentInfo, VideoSplitError, VideoSplitter


# ---------------------------------------------------------------------------
# Mock 工厂
# ---------------------------------------------------------------------------


def _make_stream(stream_type: str, time_base: Fraction) -> mock.MagicMock:
    """创建 Mock PyAV 流（.type / .time_base）。"""
    s = mock.MagicMock()
    s.type = stream_type
    s.time_base = time_base
    return s


def _make_packet(dts_sec: float, stream: mock.MagicMock) -> mock.MagicMock:
    """创建 Mock packet：dts 换算为流时间基整数，保证 dts*time_base ≈ dts_sec。"""
    p = mock.MagicMock()
    p.dts = int(dts_sec / stream.time_base)
    p.stream = stream
    return p


def _make_input_container(
    video: mock.MagicMock,
    audios: list[mock.MagicMock],
    duration_sec: float,
    packets: list[mock.MagicMock],
) -> mock.MagicMock:
    """创建 Mock 输入容器（duration 走 int 微秒分支，兼容旧版单位）。"""
    c = mock.MagicMock()
    c.streams.video = [video]
    c.streams.audio = audios
    c.duration = int(duration_sec * 1_000_000)
    c.demux.return_value = iter(packets)
    return c


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _splitter_at(tmp_path: Path) -> VideoSplitter:
    """构造 output_dir 指向 tmp_path 的切分器。"""
    cfg = OmegaConf.create(
        {
            "output_dir": str(tmp_path),
            "clip_id_template": "clip_{:04d}",
        }
    )
    return VideoSplitter(cfg)


def _write_manifest(
    tmp_path: Path,
    segments: list[dict[str, object]],
    top_source: str | None = "src.mp4",
    write_src: bool = True,
) -> Path:
    """写一个 segments.json 到 tmp_path，默认附带存在的源文件 src.mp4。"""
    manifest = tmp_path / "segments.json"
    payload: dict[str, object] = {"segments": segments}
    if top_source is not None:
        payload["source_video"] = top_source
    manifest.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    if write_src:
        (tmp_path / "src.mp4").write_bytes(b"x")
    return manifest


def _segment(
    clip_id: str = "clip_0001",
    source_video: str = "dummy.mp4",
    start: float = 0.0,
    end: float = 5.0,
    transcript: str = "台词",
    dialogue_context: str = "",
    character_overview: dict[str, object] | None = None,
) -> SegmentInfo:
    """构造 SegmentInfo 便捷函数。"""
    return SegmentInfo(
        clip_id=clip_id,
        source_video=source_video,
        start=start,
        end=end,
        transcript=transcript,
        dialogue_context=dialogue_context,
        character_overview=character_overview,
    )


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def default_cfg() -> DictConfig:
    return OmegaConf.create(
        {
            "output_dir": "data/raw",
            "clip_id_template": "clip_{:04d}",
        }
    )


@pytest.fixture
def splitter(default_cfg) -> VideoSplitter:
    return VideoSplitter(default_cfg)


# ---------------------------------------------------------------------------
# TestConfig
# ---------------------------------------------------------------------------


class TestConfig:
    def test_default_config(self, splitter) -> None:
        """默认配置值正确（output_dir/clip_id_template，决策3）。"""
        assert splitter._output_dir == Path("data/raw")
        assert splitter._clip_id_template == "clip_{:04d}"

    def test_invalid_clip_id_template_raises(self) -> None:
        """clip_id_template 无占位符构造抛 ValueError，匹配 "clip_id_template"（决策3）。"""
        cfg = OmegaConf.create(
            {"output_dir": "data/raw", "clip_id_template": "clip_id"}
        )
        with pytest.raises(ValueError, match="clip_id_template"):
            VideoSplitter(cfg)


# ---------------------------------------------------------------------------
# TestManifest
# ---------------------------------------------------------------------------


class TestManifest:
    def test_manifest_missing_file_raises(self, splitter, tmp_path) -> None:
        """manifest 不存在抛 VideoSplitError，匹配 "manifest 文件不存在"。"""
        with pytest.raises(VideoSplitError, match="manifest 文件不存在"):
            splitter.load_manifest(tmp_path / "nope.json")

    def test_missing_segments_raises(self, splitter, tmp_path) -> None:
        """segments 缺失/空抛 VideoSplitError，匹配 "缺少非空的 segments"。"""
        manifest = _write_manifest(tmp_path, segments=[])
        with pytest.raises(VideoSplitError, match="缺少非空的 segments"):
            splitter.load_manifest(manifest)

    def test_empty_transcript_raises(self, splitter, tmp_path) -> None:
        """空台词抛 VideoSplitError，匹配 "台词文本不能为空"。"""
        manifest = _write_manifest(
            tmp_path, [{"start": 0.0, "end": 5.0, "transcript": ""}]
        )
        with pytest.raises(VideoSplitError, match="台词文本不能为空"):
            splitter.load_manifest(manifest)

    def test_invalid_timestamps_raise(self, splitter, tmp_path) -> None:
        """start>=end 抛 VideoSplitError，匹配 "时间区间非法"。"""
        manifest = _write_manifest(
            tmp_path, [{"start": 5.0, "end": 5.0, "transcript": "台词"}]
        )
        with pytest.raises(VideoSplitError, match="时间区间非法"):
            splitter.load_manifest(manifest)

    def test_auto_generate_clip_id(self, splitter, tmp_path) -> None:
        """缺 clip_id 按模板生成 clip_0001/clip_0002（决策3）。"""
        manifest = _write_manifest(
            tmp_path,
            [
                {"start": 0.0, "end": 2.0, "transcript": "a"},
                {"start": 2.0, "end": 4.0, "transcript": "b"},
            ],
        )
        segments = splitter.load_manifest(manifest)
        assert [s.clip_id for s in segments] == ["clip_0001", "clip_0002"]

    def test_overlap_warns_not_errors(self, splitter, tmp_path, caplog) -> None:
        """重叠片段仅 warning 不抛错（caplog 断言，Q5）。"""
        manifest = _write_manifest(
            tmp_path,
            [
                {"clip_id": "a", "start": 0.0, "end": 5.0, "transcript": "x"},
                {"clip_id": "b", "start": 4.0, "end": 6.0, "transcript": "y"},
            ],
        )
        with caplog.at_level(logging.WARNING):
            segments = splitter.load_manifest(manifest)
        assert len(segments) == 2
        assert "重叠" in caplog.text

    def test_duplicate_clip_id_raises(self, splitter, tmp_path) -> None:
        """重复 clip_id 抛 VideoSplitError，匹配 "重复的 clip_id"（Q12）。"""
        manifest = _write_manifest(
            tmp_path,
            [
                {"clip_id": "clip_0001", "start": 0.0, "end": 2.0, "transcript": "a"},
                {"clip_id": "clip_0001", "start": 2.0, "end": 4.0, "transcript": "b"},
            ],
        )
        with pytest.raises(VideoSplitError, match="重复的 clip_id"):
            splitter.load_manifest(manifest)

    def test_missing_source_raises(self, splitter, tmp_path) -> None:
        """源视频文件不存在抛 VideoSplitError，匹配 "源视频文件不存在"（Q3）。"""
        manifest = _write_manifest(
            tmp_path,
            [{"start": 0.0, "end": 2.0, "transcript": "a"}],
            top_source="missing.mp4",
            write_src=False,
        )
        with pytest.raises(VideoSplitError, match="源视频文件不存在"):
            splitter.load_manifest(manifest)

    def test_invalid_character_overview_raises(self, splitter, tmp_path) -> None:
        """character_overview 非 dict 抛 VideoSplitError，匹配 "必须为嵌套对象"（G-P5）。"""
        manifest = _write_manifest(
            tmp_path,
            [
                {
                    "start": 0.0,
                    "end": 2.0,
                    "transcript": "a",
                    "character_overview": "not-a-dict",
                }
            ],
        )
        with pytest.raises(VideoSplitError, match="character_overview 必须为嵌套对象"):
            splitter.load_manifest(manifest)


# ---------------------------------------------------------------------------
# TestMocked
# ---------------------------------------------------------------------------


class TestMocked:
    def test_cut_stream_copy_keeps_both_streams(self, tmp_path) -> None:
        """对 video/audio 各 add_stream(template=...) 并 seek（决策2/契约）。"""
        src = tmp_path / "src.mp4"
        src.write_bytes(b"x")
        video = _make_stream("video", Fraction(1, 30))
        audio = _make_stream("audio", Fraction(1, 48000))
        in_c = _make_input_container(video, [audio], 10.0, [])
        out_c = mock.MagicMock()
        splitter = _splitter_at(tmp_path)
        seg = _segment(source_video=str(src))

        with mock.patch("av.open", side_effect=[in_c, out_c]):
            with mock.patch.object(splitter, "_verify_output"):
                splitter._cut_stream_copy(seg, tmp_path / "video.mp4")

        out_c.add_stream.assert_any_call(template=video)
        out_c.add_stream.assert_any_call(template=audio)
        in_c.seek.assert_called_once()

    def test_cut_filters_packets_by_dts_timebase(self, tmp_path) -> None:
        """越界包（视频>end、音频<start）不入 mux，其余按序 mux。"""
        src = tmp_path / "src.mp4"
        src.write_bytes(b"x")
        video = _make_stream("video", Fraction(1, 30))
        audio = _make_stream("audio", Fraction(1, 48000))
        v0 = _make_packet(0.5, video)
        v2 = _make_packet(2.0, video)
        v4 = _make_packet(4.0, video)
        a05 = _make_packet(0.5, audio)
        a2 = _make_packet(2.0, audio)
        a4 = _make_packet(4.0, audio)
        in_c = _make_input_container(video, [audio], 10.0, [v0, v2, v4, a05, a2, a4])
        out_c = mock.MagicMock()
        splitter = _splitter_at(tmp_path)
        seg = _segment(source_video=str(src), start=1.0, end=3.0)

        with mock.patch("av.open", side_effect=[in_c, out_c]):
            with mock.patch.object(splitter, "_verify_output"):
                splitter._cut_stream_copy(seg, tmp_path / "video.mp4")

        muxed = [call.args[0] for call in out_c.mux.call_args_list]
        assert muxed == [v0, v2, a2]

    def test_cut_seeks_backward_keyframe(self, tmp_path) -> None:
        """seek 偏移=int(start/time_base) 且 backward=True（决策2）。"""
        src = tmp_path / "src.mp4"
        src.write_bytes(b"x")
        video = _make_stream("video", Fraction(1, 30))
        in_c = _make_input_container(video, [], 10.0, [])
        out_c = mock.MagicMock()
        splitter = _splitter_at(tmp_path)
        seg = _segment(source_video=str(src), start=2.0, end=3.0)

        with mock.patch("av.open", side_effect=[in_c, out_c]):
            with mock.patch.object(splitter, "_verify_output"):
                splitter._cut_stream_copy(seg, tmp_path / "video.mp4")

        in_c.seek.assert_called_once_with(
            int(2.0 / Fraction(1, 30)),
            stream=video,
            backward=True,
            any_frame=False,
        )

    def test_no_audio_stream_warns_still_writes(self, tmp_path, caplog) -> None:
        """无音轨仅警告，仍产出视频。"""
        src = tmp_path / "src.mp4"
        src.write_bytes(b"x")
        video = _make_stream("video", Fraction(1, 30))
        in_c = _make_input_container(video, [], 10.0, [])
        out_c = mock.MagicMock()
        splitter = _splitter_at(tmp_path)
        seg = _segment(source_video=str(src))

        with caplog.at_level(logging.WARNING):
            with mock.patch("av.open", side_effect=[in_c, out_c]):
                with mock.patch.object(splitter, "_verify_output"):
                    splitter._cut_stream_copy(seg, tmp_path / "video.mp4")

        out_c.add_stream.assert_called_once_with(template=video)
        assert "无音轨" in caplog.text

    def test_multi_audio_picks_first(self, tmp_path) -> None:
        """多音轨源固定用 streams.audio[0]，其余忽略（Q7）。"""
        src = tmp_path / "src.mp4"
        src.write_bytes(b"x")
        video = _make_stream("video", Fraction(1, 30))
        a0 = _make_stream("audio", Fraction(1, 48000))
        a1 = _make_stream("audio", Fraction(1, 44100))
        in_c = mock.MagicMock()
        in_c.streams.video = [video]
        in_c.streams.audio = [a0, a1]
        splitter = _splitter_at(tmp_path)

        with mock.patch("av.open", return_value=in_c):
            _, v, audio = splitter._open_source(str(src))

        assert v is video
        assert audio is a0

    def test_verify_output_zero_frames_raises(self, tmp_path) -> None:
        """输出视频帧数为 0 时 _verify_output 抛 VideoSplitError（Q9）。"""
        out_path = tmp_path / "video.mp4"
        out_c = mock.MagicMock()
        v = _make_stream("video", Fraction(1, 30))
        v.frames = 0
        out_c.streams.video = [v]
        splitter = _splitter_at(tmp_path)

        with mock.patch("av.open", return_value=out_c):
            with pytest.raises(VideoSplitError, match="无视频帧"):
                splitter._verify_output(str(out_path))

    def test_write_clip_creates_contract_files(self, tmp_path) -> None:
        """目录含 video.mp4+transcript.txt+context.json（嵌套 character_overview 原样写，G-P5）。"""
        src = tmp_path / "src.mp4"
        src.write_bytes(b"x")
        splitter = _splitter_at(tmp_path)
        seg = _segment(
            source_video=str(src),
            transcript="这台词",
            dialogue_context="上下文",
            character_overview={"name": "张三", "traits": ["冷静"]},
        )

        def fake_cut(segment, output_path) -> None:
            Path(output_path).write_bytes(b"fake-video")

        with mock.patch.object(splitter, "_cut_stream_copy", side_effect=fake_cut):
            report = splitter._process_one(seg, force=False)

        clip_dir = tmp_path / "clip_0001"
        assert report["status"] == "ok"
        assert (clip_dir / "video.mp4").is_file()
        assert (clip_dir / "transcript.txt").read_text(encoding="utf-8") == "这台词"
        ctx = json.loads((clip_dir / "context.json").read_text(encoding="utf-8"))
        assert ctx["dialogue_context"] == "上下文"
        assert ctx["character_overview"]["name"] == "张三"

    def test_context_json_omitted_when_empty(self, tmp_path) -> None:
        """dialogue_context 与 character_overview 全空则不写 context.json（G-P5）。"""
        src = tmp_path / "src.mp4"
        src.write_bytes(b"x")
        splitter = _splitter_at(tmp_path)
        seg = _segment(source_video=str(src))

        def fake_cut(segment, output_path) -> None:
            Path(output_path).write_bytes(b"fake-video")

        with mock.patch.object(splitter, "_cut_stream_copy", side_effect=fake_cut):
            report = splitter._process_one(seg, force=False)

        clip_dir = tmp_path / "clip_0001"
        assert report["status"] == "ok"
        assert (clip_dir / "video.mp4").is_file()
        assert (clip_dir / "transcript.txt").is_file()
        assert not (clip_dir / "context.json").exists()

    def test_skip_existing_without_force(self, tmp_path) -> None:
        """video.mp4+transcript.txt 已存在且非 force → skipped，不调用 cut（B2-13/Q4）。"""
        splitter = _splitter_at(tmp_path)
        clip_dir = tmp_path / "clip_0001"
        clip_dir.mkdir()
        (clip_dir / "video.mp4").write_bytes(b"v")
        (clip_dir / "transcript.txt").write_text("t", encoding="utf-8")
        seg = _segment()

        with mock.patch.object(splitter, "_cut_stream_copy") as m:
            report = splitter._process_one(seg, force=False)

        assert report["status"] == "skipped"
        m.assert_not_called()

    def test_overwrite_on_force(self, tmp_path) -> None:
        """force=True 时覆盖既有产物并重新切分（B2-13）。"""
        splitter = _splitter_at(tmp_path)
        clip_dir = tmp_path / "clip_0001"
        clip_dir.mkdir()
        (clip_dir / "video.mp4").write_bytes(b"old")
        (clip_dir / "transcript.txt").write_text("old", encoding="utf-8")
        seg = _segment(transcript="new")

        def fake_cut(segment, output_path) -> None:
            Path(output_path).write_bytes(b"new-video")

        with mock.patch.object(splitter, "_cut_stream_copy", side_effect=fake_cut):
            report = splitter._process_one(seg, force=True)

        assert report["status"] == "ok"
        assert (clip_dir / "video.mp4").read_bytes() == b"new-video"
        assert (clip_dir / "transcript.txt").read_text(encoding="utf-8") == "new"

    def test_failure_cleans_partial_outputs(self, tmp_path) -> None:
        """_process_one 失败时清理部分产物 video.mp4/transcript.txt/context.json（Q4）。"""
        splitter = _splitter_at(tmp_path)
        clip_dir = tmp_path / "clip_0001"
        clip_dir.mkdir()
        (clip_dir / "video.mp4").write_bytes(b"partial")
        (clip_dir / "transcript.txt").write_text("partial", encoding="utf-8")
        (clip_dir / "context.json").write_text("{}", encoding="utf-8")
        seg = _segment(source_video=str(tmp_path / "src.mp4"))

        with mock.patch.object(
            splitter, "_cut_stream_copy", side_effect=RuntimeError("boom")
        ):
            report = splitter._process_one(seg, force=True)

        assert report["status"] == "error"
        assert not (clip_dir / "video.mp4").exists()
        assert not (clip_dir / "transcript.txt").exists()
        assert not (clip_dir / "context.json").exists()

    def test_out_of_range_duration_raises(self, tmp_path) -> None:
        """end 超出源视频时长抛 VideoSplitError，匹配 "超出源视频时长"。"""
        splitter = _splitter_at(tmp_path)
        seg = _segment(end=15.0)
        with pytest.raises(VideoSplitError, match="超出源视频时长"):
            splitter._validate_range(seg, 10.0)


# ---------------------------------------------------------------------------
# TestCLI
# ---------------------------------------------------------------------------


class TestCLI:
    def test_required_args(self) -> None:
        """无参数运行 rc!=0。"""
        import subprocess
        import sys

        r = subprocess.run(
            [sys.executable, "-m", "src.data.video_splitter"],
            capture_output=True,
            text=True,
        )
        assert r.returncode != 0

    def test_help(self) -> None:
        """--help 显示 manifest 参数，rc==0。"""
        import subprocess
        import sys

        r = subprocess.run(
            [sys.executable, "-m", "src.data.video_splitter", "--help"],
            capture_output=True,
            text=True,
        )
        assert r.returncode == 0
        assert "manifest" in r.stdout

    def test_missing_config_file(self) -> None:
        """配置文件不存在时 stderr 含 "配置文件不存在"，rc!=0。"""
        import subprocess
        import sys

        r = subprocess.run(
            [
                sys.executable,
                "-m",
                "src.data.video_splitter",
                "segments.json",
                "--cfg",
                "nonexistent.yaml",
            ],
            capture_output=True,
            text=True,
        )
        assert r.returncode != 0
        assert "配置文件不存在" in r.stderr
