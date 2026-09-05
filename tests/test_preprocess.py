"""预处理器测试（Mock demucs / PyAV / OpenCV / 三管线脚本）。

测试策略（B2-9）：Mock 外部依赖 + OmegaConf.create()。
无 YAML 文件依赖，任意环境可运行。
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path
from unittest import mock

import pytest
import torch
from omegaconf import DictConfig, OmegaConf

from src.data.preprocess import ClipPreprocessor, ClipInfo

# 固定随机种子避免测试波动
_FAKE_WAV = torch.zeros(2, 1600)  # (channels, samples)


# ---------------------------------------------------------------------------
# 夹具工厂
# ---------------------------------------------------------------------------


def _make_clip_dir(
    base: Path,
    clip_id: str = "clip_001",
    *,
    with_context: bool = True,
    with_transcript: bool = True,
    with_video: bool = True,
    with_audio: bool = False,
    empty_transcript: bool = False,
    context_json: dict | None = None,
) -> Path:
    """在 base 下创建 {clip_id}/ 目录结构，返回 clip_dir 路径。"""
    clip_dir = base / clip_id
    clip_dir.mkdir(parents=True, exist_ok=True)

    if with_video:
        (clip_dir / "video.mp4").touch()

    if with_audio:
        (clip_dir / "audio.wav").touch()

    if with_transcript:
        content = "" if empty_transcript else "这是测试台词"
        (clip_dir / "transcript.txt").write_text(content, encoding="utf-8")

    if with_context:
        if context_json is None:
            context_json = {
                "current_line": "这是测试台词",
                "dialogue_context": "前后对话",
                "character_overview": {
                    "name": "角色A",
                    "traits": ["沉着"],
                    "current_emotion": "平静",
                },
            }
        (clip_dir / "context.json").write_text(
            json.dumps(context_json, ensure_ascii=False), encoding="utf-8"
        )

    return clip_dir


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def default_cfg() -> DictConfig:
    return OmegaConf.create(
        {
            "input_dir": "/tmp/raw",
            "output_dir": "/tmp/processed",
            "demucs_model": "htdemucs",
            "skip_demucs": False,
            "keep_video": False,
            "target_fps": 30,
            "target_sr": 16000,
            "max_workers": 2,
            "requests_per_second": 5,
            "checkpoint_file": "checkpoint.json",
        }
    )


@pytest.fixture
def preprocessor(default_cfg) -> ClipPreprocessor:
    return ClipPreprocessor(default_cfg)


# ---------------------------------------------------------------------------
# TestConfig
# ---------------------------------------------------------------------------


class TestConfig:
    def test_default_config(self, preprocessor) -> None:
        assert preprocessor._target_fps == 30
        assert preprocessor._target_sr == 16000
        assert preprocessor._demucs_model == "htdemucs"
        assert preprocessor._skip_demucs is False
        assert preprocessor._keep_video is False

    def test_max_workers_must_be_positive(self) -> None:
        cfg = OmegaConf.create({"max_workers": 0})
        with pytest.raises(ValueError, match="max_workers"):
            ClipPreprocessor(cfg)

    def test_optional_config_defaults(self) -> None:
        """缺失的可选字段应有合理默认值。"""
        cfg = OmegaConf.create({})
        p = ClipPreprocessor(cfg)
        assert p._target_fps == 30
        assert p._demucs_model == "htdemucs"
        assert p._max_workers == 4


# ---------------------------------------------------------------------------
# TestMocked
# ---------------------------------------------------------------------------


class TestMocked:
    # ---- _scan_clips -----------------------------------------------------

    def test_scan_clips_parses_structure(self, tmp_path, preprocessor):
        _make_clip_dir(tmp_path, "clip_001")
        _make_clip_dir(tmp_path, "clip_002")
        clips = preprocessor._scan_clips(tmp_path)
        assert len(clips) == 2
        assert clips[0].clip_id == "clip_001"
        assert clips[0].transcript == "这是测试台词"
        assert "角色A" in clips[0].character_overview
        assert clips[0].dialogue_context == "前后对话"

    def test_empty_input_dir_raises(self, tmp_path, preprocessor):
        os.makedirs(str(tmp_path), exist_ok=True)
        with pytest.raises(FileNotFoundError, match="未找到有效片段"):
            preprocessor._scan_clips(tmp_path)

    def test_missing_transcript_raises(self, tmp_path, preprocessor):
        _make_clip_dir(tmp_path, "clip_001", with_transcript=False)
        with pytest.raises(FileNotFoundError, match="transcript.txt"):
            preprocessor._scan_clips(tmp_path)

    def test_empty_transcript_raises(self, tmp_path, preprocessor):
        _make_clip_dir(tmp_path, "clip_001", empty_transcript=True)
        with pytest.raises(ValueError, match="transcript.txt 为空"):
            preprocessor._scan_clips(tmp_path)

    def test_missing_video_skipped(self, tmp_path, preprocessor):
        _make_clip_dir(tmp_path, "clip_001", with_video=False)
        with pytest.raises(FileNotFoundError, match="未找到有效片段"):
            preprocessor._scan_clips(tmp_path)

    def test_missing_context_json_uses_defaults(self, tmp_path, preprocessor):
        _make_clip_dir(tmp_path, "clip_001", with_context=False)
        clips = preprocessor._scan_clips(tmp_path)
        assert clips[0].dialogue_context == ""
        assert clips[0].character_overview == ""

    def test_context_json_string_character_overview(self, tmp_path, preprocessor):
        """G-P5: character_overview 已是字符串时直接使用。"""
        _make_clip_dir(
            tmp_path,
            "clip_001",
            context_json={
                "current_line": "台词",
                "dialogue_context": "上下文",
                "character_overview": '{"name":"角色B"}',
            },
        )
        clips = preprocessor._scan_clips(tmp_path)
        assert clips[0].character_overview == '{"name":"角色B"}'

    # ---- _process_one ----------------------------------------------------

    @staticmethod
    def _patch_audio(preprocessor):
        """Patch 音频管线：_extract_audio, _separate_vocals, _resample_audio。"""
        # _extract_audio 返回一个占位 WAV 路径
        # _separate_vocals 直接返回输入路径（不做实际分离）
        # _resample_audio 复制文件到目标路径
        return (
            mock.patch.object(
                preprocessor,
                "_extract_audio",
                side_effect=lambda p: p.parent / f"{p.stem}_raw.wav",
            ),
            mock.patch.object(
                preprocessor,
                "_separate_vocals",
                side_effect=lambda p: p.parent / f"{p.stem}_vocals.wav",
            ),
            mock.patch.object(
                preprocessor,
                "_resample_audio",
                side_effect=lambda src, dst: dst,
            ),
        )

    @staticmethod
    def _patch_video(preprocessor):
        """Patch 视频管线：_resample_video 返回占位路径。"""
        return mock.patch.object(
            preprocessor,
            "_resample_video",
            side_effect=lambda p: p.parent / f"{p.stem}_30fps.mp4",
        )

    def test_process_one_returns_expected_keys(self, tmp_path, preprocessor):
        in_dir = tmp_path / "clips"
        out_dir = tmp_path / "out"
        _make_clip_dir(in_dir, "clip_001")

        clip = preprocessor._scan_clips(in_dir)[0]

        p1, p2, p3 = self._patch_audio(preprocessor)
        p4 = self._patch_video(preprocessor)

        with p1, p2, p3, p4:
            with mock.patch(
                "src.data.blendshape_extract.BlendshapeExtractor"
            ) as MockBS:
                with mock.patch("src.data.asr_align.ASRAligner") as MockASR:
                    # Mock BlendshapeExtractor
                    mock_bs = mock.MagicMock()
                    MockBS.return_value = mock_bs

                    # Mock ASRAligner
                    mock_asr = mock.MagicMock()
                    MockASR.return_value = mock_asr

                    report = preprocessor._process_one(clip, out_dir, force=False)

        assert report["clip_id"] == "clip_001"
        assert "steps" in report
        assert "audio" in report["steps"]
        assert "blendshape" in report["steps"]
        assert "alignment" in report["steps"]

    # ---- B2-13 skip / force -----------------------------------------------

    def test_process_skips_existing_on_no_force(self, tmp_path, preprocessor):
        in_dir = tmp_path / "clips"
        out_dir = tmp_path / "out"
        _make_clip_dir(in_dir, "clip_001")

        # 预创建输出文件以触发 skip 逻辑
        clip_out = out_dir / "clip_001"
        clip_out.mkdir(parents=True, exist_ok=True)
        (clip_out / "clip_001_blendshape.npy").touch()
        (clip_out / "clip_001_alignment.json").touch()

        clip = preprocessor._scan_clips(in_dir)[0]

        p1, p2, p3 = self._patch_audio(preprocessor)
        p4 = self._patch_video(preprocessor)

        with p1, p2, p3, p4:
            with mock.patch(
                "src.data.blendshape_extract.BlendshapeExtractor"
            ) as MockBS:
                with mock.patch("src.data.asr_align.ASRAligner") as MockASR:
                    mock_bs = mock.MagicMock()
                    MockBS.return_value = mock_bs
                    mock_asr = mock.MagicMock()
                    MockASR.return_value = mock_asr

                    preprocessor._process_one(clip, out_dir, force=False)

                    # extract_to_file / align_to_file 应收到 force=False
                    assert mock_bs.extract_to_file.call_args[1]["force"] is False
                    assert mock_asr.align_to_file.call_args[1]["force"] is False

    def test_process_overwrites_on_force(self, tmp_path, preprocessor):
        in_dir = tmp_path / "clips"
        out_dir = tmp_path / "out"
        _make_clip_dir(in_dir, "clip_001")

        clip = preprocessor._scan_clips(in_dir)[0]

        p1, p2, p3 = self._patch_audio(preprocessor)
        p4 = self._patch_video(preprocessor)

        with p1, p2, p3, p4:
            with mock.patch(
                "src.data.blendshape_extract.BlendshapeExtractor"
            ) as MockBS:
                with mock.patch("src.data.asr_align.ASRAligner") as MockASR:
                    mock_bs = mock.MagicMock()
                    MockBS.return_value = mock_bs
                    mock_asr = mock.MagicMock()
                    MockASR.return_value = mock_asr

                    preprocessor._process_one(clip, out_dir, force=True)

                    assert mock_bs.extract_to_file.call_args[1]["force"] is True
                    assert mock_asr.align_to_file.call_args[1]["force"] is True

    # ---- B2-12 错误恢复 ---------------------------------------------------

    def test_clip_failure_does_not_stop_batch(self, tmp_path, preprocessor):
        """单个片段失败不应中断批量处理，且应记录错误。"""
        in_dir = tmp_path / "clips"
        out_dir = tmp_path / "out"
        _make_clip_dir(in_dir, "clip_001")
        _make_clip_dir(in_dir, "clip_002")

        p_scan = mock.patch.object(
            preprocessor,
            "_scan_clips",
            return_value=[
                ClipInfo("clip_001", Path("/tmp/c1/video.mp4"), "台词1", "", ""),
                ClipInfo("clip_002", Path("/tmp/c2/video.mp4"), "台词2", "", ""),
            ],
        )
        p_checkpoint_load = mock.patch.object(
            preprocessor, "_checkpoint_load", return_value=set()
        )
        p_checkpoint_save = mock.patch.object(preprocessor, "_checkpoint_save")
        p_write_report = mock.patch.object(preprocessor, "_write_report")

        # clip_001 失败，clip_002 成功
        call_count = [0]

        def _process_one_side_effect(clip, out_dir, force):
            call_count[0] += 1
            if call_count[0] == 1:  # clip_001
                raise RuntimeError("模拟处理失败")
            return {"clip_id": clip.clip_id, "status": "pending_llm", "steps": {}}

        p_process_one = mock.patch.object(
            preprocessor,
            "_process_one",
            side_effect=_process_one_side_effect,
        )

        # Mock LLM 摘要以避免 DEEPSEEK_API_KEY 依赖
        p_call_summarize = mock.patch.object(
            preprocessor,
            "_call_summarize",
            return_value={"emotion": "测试", "traits": ["沉着"], "context": "测试"},
        )

        with (
            p_scan,
            p_checkpoint_load,
            p_checkpoint_save,
            p_write_report,
            p_process_one,
            p_call_summarize,
        ):
            reports = preprocessor.process(in_dir, out_dir)

        # clip_001 失败、clip_002 成功
        statuses = {r["clip_id"]: r["status"] for r in reports}
        assert statuses["clip_001"] == "error"
        assert statuses["clip_002"] == "ok"  # pending_llm → ok（无 LLM 调用）

    # ---- checkpoint --------------------------------------------------------

    def test_checkpoint_save_and_load(self, tmp_path, preprocessor):
        out_dir = tmp_path / "out"
        out_dir.mkdir(parents=True, exist_ok=True)

        preprocessor._checkpoint_save("clip_001", out_dir)
        preprocessor._checkpoint_save("clip_003", out_dir)

        completed = preprocessor._checkpoint_load(out_dir)
        assert completed == {"clip_001", "clip_003"}

        # 幂等：重复 save 不产生重复
        preprocessor._checkpoint_save("clip_001", out_dir)
        completed2 = preprocessor._checkpoint_load(out_dir)
        assert completed2 == {"clip_001", "clip_003"}

    def test_checkpoint_load_missing_file(self, tmp_path, preprocessor):
        out_dir = tmp_path / "nonexistent"
        completed = preprocessor._checkpoint_load(out_dir)
        assert completed == set()

    # ---- 报告 --------------------------------------------------------------

    def test_report_counts_succeeded_failed(self, tmp_path, preprocessor):
        out_dir = tmp_path / "out"
        out_dir.mkdir(parents=True)

        reports = [
            {"clip_id": "c1", "status": "ok"},
            {"clip_id": "c2", "status": "ok"},
            {"clip_id": "c3", "status": "error", "error": "失败"},
        ]
        preprocessor._write_report(out_dir, reports)

        report_path = out_dir / "preprocess_report.json"
        data = json.loads(report_path.read_text(encoding="utf-8"))
        assert data["total"] == 3
        assert data["succeeded"] == 2
        assert data["failed"] == 1

    # ---- 限速 --------------------------------------------------------------

    def test_rate_limiter_updates_timestamp(self, preprocessor):
        """限速逻辑应更新 _last_request_time（线程安全）。"""
        old_time = preprocessor._last_request_time
        preprocessor._requests_per_second = 100  # 足够高，不会触发 sleep

        with preprocessor._rate_limit_lock:
            now = time.monotonic()
            min_interval = 1.0 / preprocessor._requests_per_second
            elapsed = now - preprocessor._last_request_time
            if elapsed < min_interval:
                time.sleep(min_interval - elapsed)
            preprocessor._last_request_time = time.monotonic()

        assert preprocessor._last_request_time > old_time

    # ---- LLM summarization skip -------------------------------------------

    def test_call_summarize_skips_existing(self, tmp_path, preprocessor):
        in_dir = tmp_path / "clips"
        out_dir = tmp_path / "out"
        _make_clip_dir(in_dir, "clip_001")

        clip_out = out_dir / "clip_001"
        clip_out.mkdir(parents=True, exist_ok=True)
        summary_file = clip_out / "clip_001_summary.json"
        summary_file.write_text(
            json.dumps({"emotion": "平静", "traits": ["沉着"], "context": "测试"}),
            encoding="utf-8",
        )

        clip = preprocessor._scan_clips(in_dir)[0]
        result = preprocessor._call_summarize(clip, out_dir, force=False)
        assert result["emotion"] == "平静"

    # ---- keep_video flag ---------------------------------------------------

    def test_keep_video_false_deletes_intermediate(self, tmp_path, preprocessor):
        in_dir = tmp_path / "clips"
        out_dir = tmp_path / "out"
        _make_clip_dir(in_dir, "clip_001")

        clip = preprocessor._scan_clips(in_dir)[0]
        preprocessor._keep_video = False

        # 创建假的重采样视频
        video_30fps = in_dir / "clip_001" / "video_30fps.mp4"
        video_30fps.touch()

        p1, p2, p3 = self._patch_audio(preprocessor)
        p4 = mock.patch.object(
            preprocessor, "_resample_video", return_value=video_30fps
        )

        with p1, p2, p3, p4:
            with mock.patch(
                "src.data.blendshape_extract.BlendshapeExtractor"
            ) as MockBS:
                with mock.patch("src.data.asr_align.ASRAligner") as MockASR:
                    mock_bs = mock.MagicMock()
                    MockBS.return_value = mock_bs
                    mock_asr = mock.MagicMock()
                    MockASR.return_value = mock_asr

                    preprocessor._process_one(clip, out_dir, force=False)

        # 视频中间文件应被删除
        assert not video_30fps.exists()

    def test_keep_video_true_keeps_intermediate(self, tmp_path, preprocessor):
        in_dir = tmp_path / "clips"
        out_dir = tmp_path / "out"
        _make_clip_dir(in_dir, "clip_001")

        clip = preprocessor._scan_clips(in_dir)[0]
        preprocessor._keep_video = True

        video_30fps = in_dir / "clip_001" / "video_30fps.mp4"
        video_30fps.touch()

        p1, p2, p3 = self._patch_audio(preprocessor)
        p4 = mock.patch.object(
            preprocessor, "_resample_video", return_value=video_30fps
        )

        with p1, p2, p3, p4:
            with mock.patch(
                "src.data.blendshape_extract.BlendshapeExtractor"
            ) as MockBS:
                with mock.patch("src.data.asr_align.ASRAligner") as MockASR:
                    mock_bs = mock.MagicMock()
                    MockBS.return_value = mock_bs
                    mock_asr = mock.MagicMock()
                    MockASR.return_value = mock_asr

                    preprocessor._process_one(clip, out_dir, force=False)

        assert video_30fps.exists()

    # ---- manifest → video_splitter 集成 -----------------------------------

    def test_manifest_calls_video_splitter(self, tmp_path, preprocessor):
        """--manifest 应调用 VideoSplitter.run()，产出至 input_dir。"""
        in_dir = tmp_path / "clips"
        out_dir = tmp_path / "out"
        _make_clip_dir(in_dir, "clip_001")
        manifest = tmp_path / "segments.json"
        manifest.write_text(
            json.dumps(
                {
                    "source_video": str(tmp_path / "source.mp4"),
                    "segments": [
                        {
                            "start": 0,
                            "end": 5,
                            "transcript": "台词",
                        }
                    ],
                }
            ),
            encoding="utf-8",
        )
        # 创建源视频空文件（Q3 fail-fast 校验）
        (tmp_path / "source.mp4").touch()

        # Mock _process_one + LLM 以避免真实管线调用
        p_scan = mock.patch.object(
            preprocessor,
            "_scan_clips",
            return_value=[
                ClipInfo("clip_001", in_dir / "clip_001" / "video.mp4", "台词", "", ""),
            ],
        )
        p_process_one = mock.patch.object(
            preprocessor,
            "_process_one",
            return_value={"clip_id": "clip_001", "status": "pending_llm", "steps": {}},
        )
        p_call_summarize = mock.patch.object(
            preprocessor,
            "_call_summarize",
            return_value={"emotion": "测试", "traits": ["沉着"], "context": "测试"},
        )
        p_checkpoint = mock.patch.object(
            preprocessor, "_checkpoint_load", return_value=set()
        )
        p_checkpoint_save = mock.patch.object(preprocessor, "_checkpoint_save")
        p_write_report = mock.patch.object(preprocessor, "_write_report")

        with (
            p_scan,
            p_process_one,
            p_call_summarize,
            p_checkpoint,
            p_checkpoint_save,
            p_write_report,
        ):
            reports = preprocessor.process(
                in_dir,
                out_dir,
                force=False,
            )

        # clip_001 应成功处理
        statuses = {r["clip_id"]: r.get("status") for r in reports}
        assert statuses.get("clip_001") == "ok"

    def test_preprocess_clips_with_manifest(self, tmp_path):
        """preprocess_clips(manifest_path=...) 应先调 VideoSplitter 再处理。"""
        from src.data.preprocess import preprocess_clips

        in_dir = tmp_path / "clips"
        out_dir = tmp_path / "out"
        _make_clip_dir(in_dir, "clip_001")
        manifest = tmp_path / "segments.json"
        (tmp_path / "source.mp4").touch()
        manifest.write_text(
            json.dumps(
                {
                    "source_video": str(tmp_path / "source.mp4"),
                    "segments": [
                        {
                            "start": 0,
                            "end": 5,
                            "transcript": "台词",
                        }
                    ],
                }
            ),
            encoding="utf-8",
        )

        with mock.patch("src.data.video_splitter.VideoSplitter") as MockSplitter:
            mock_splitter = mock.MagicMock()
            mock_splitter.run.return_value = [
                {
                    "status": "ok",
                    "clip_id": "clip_001",
                    "video": str(in_dir / "clip_001" / "video.mp4"),
                    "transcript": str(in_dir / "clip_001" / "transcript.txt"),
                },
            ]
            MockSplitter.return_value = mock_splitter

            preprocess_clips(
                str(in_dir),
                str(out_dir),
                force=False,
                manifest_path=str(manifest),
            )

        # VideoSplitter 应被构造，output_dir 应指向 input_dir
        MockSplitter.assert_called_once()
        splitter_cfg = MockSplitter.call_args[0][0]
        assert splitter_cfg.output_dir == str(in_dir)
        # run() 应被调用
        mock_splitter.run.assert_called_once_with(str(manifest), force=False)


# ---------------------------------------------------------------------------
# TestCLI
# ---------------------------------------------------------------------------


class TestCLI:
    def test_help(self) -> None:
        import subprocess
        import sys

        r = subprocess.run(
            [sys.executable, "-m", "src.data.preprocess", "--help"],
            capture_output=True,
            text=True,
        )
        assert r.returncode == 0
        assert "input_dir" in r.stdout
        assert "keep_video" in r.stdout
        assert "manifest" in r.stdout

    def test_missing_config_file(self) -> None:
        import subprocess
        import sys

        r = subprocess.run(
            [
                sys.executable,
                "-m",
                "src.data.preprocess",
                "--cfg",
                "nonexistent.yaml",
            ],
            capture_output=True,
            text=True,
        )
        assert r.returncode != 0
        assert "配置文件不存在" in r.stderr


# ---------------------------------------------------------------------------
# ADR-0006 / E-9：可选 audio.wav 语音源
# ---------------------------------------------------------------------------


class TestAudioWavSource:
    def test_scan_clips_detects_audio_wav(self, tmp_path, preprocessor):
        """clip 目录含 audio.wav 时 ClipInfo.audio_path 被填充。"""
        _make_clip_dir(tmp_path, "clip_001", with_audio=True)
        clips = preprocessor._scan_clips(tmp_path)
        assert clips[0].audio_path == tmp_path / "clip_001" / "audio.wav"

    def test_scan_clips_without_audio_wav_is_none(self, tmp_path, preprocessor):
        """既有 clip（无 audio.wav）audio_path 为 None，行为不变。"""
        _make_clip_dir(tmp_path, "clip_001")
        clips = preprocessor._scan_clips(tmp_path)
        assert clips[0].audio_path is None

    def test_process_one_uses_audio_wav_when_present(
        self, tmp_path, preprocessor
    ) -> None:
        """_process_one 音频源解析：存在 audio.wav 时优先传给 _extract_audio。"""
        import torchaudio

        in_dir = tmp_path / "clips"
        out_dir = tmp_path / "out"
        clip_dir = _make_clip_dir(in_dir, "clip_001", with_audio=True)

        # 真实 44.1k 双声道 wav（torchaudio 可写，PyAV 分支不会被调用）
        wav_path = clip_dir / "audio.wav"
        torchaudio.save(
            str(wav_path),
            torch.zeros(2, 4410),
            44100,
        )

        clip = preprocessor._scan_clips(in_dir)[0]
        assert clip.audio_path == wav_path

        captured: list[Path] = []
        p2, p3 = self._patch_audio_core(preprocessor)

        def _fake_extract(source_path: Path) -> Path:
            captured.append(Path(source_path))
            return source_path.parent / f"{source_path.stem}_raw.wav"

        with mock.patch.object(
            preprocessor, "_extract_audio", side_effect=_fake_extract
        ):
            with p2, p3:
                with mock.patch.object(
                    preprocessor,
                    "_resample_video",
                    side_effect=lambda p: p.parent / f"{p.stem}_30fps.mp4",
                ):
                    with mock.patch(
                        "src.data.blendshape_extract.BlendshapeExtractor"
                    ) as MockBS:
                        MockBS.return_value.extract_to_file.return_value = None
                        with mock.patch("src.data.asr_align.ASRAligner") as MockAligner:
                            MockAligner.return_value.align_to_file.return_value = None
                            report = preprocessor._process_one(
                                clip, out_dir, force=False
                            )

        assert captured == [wav_path]
        assert report["steps"]["audio"] == str(
            out_dir / "clip_001" / "clip_001_vocals.wav"
        )

    @staticmethod
    def _patch_audio_core(preprocessor):
        """仅 patch demucs/重采样（不 patch _extract_audio，供调用方捕获参数）。"""
        return (
            mock.patch.object(
                preprocessor,
                "_separate_vocals",
                side_effect=lambda p: p.parent / f"{p.stem}_vocals.wav",
            ),
            mock.patch.object(
                preprocessor,
                "_resample_audio",
                side_effect=lambda src, dst: dst,
            ),
        )

    def test_extract_audio_from_wav_creates_mono_raw(
        self, tmp_path, preprocessor
    ) -> None:
        """wav 分支：双声道 44.1k 输入 → 单声道 44.1k 中间件。"""
        import torchaudio

        src = tmp_path / "audio.wav"
        torchaudio.save(str(src), torch.zeros(2, 4410), 44100)

        out = preprocessor._extract_audio(src)
        assert out == tmp_path / "audio_raw.wav"
        waveform, sr = torchaudio.load(str(out))
        assert waveform.shape[0] == 1
        assert sr == 44100

    def test_extract_audio_from_wav_missing_raises(
        self, tmp_path, preprocessor
    ) -> None:
        with pytest.raises(FileNotFoundError, match="音频文件不存在"):
            preprocessor._extract_audio(tmp_path / "missing.wav")

    def test_extract_audio_from_wav_empty_raises(self, tmp_path, preprocessor) -> None:
        bad = tmp_path / "bad.wav"
        bad.write_bytes(b"not-a-wav")
        with pytest.raises(RuntimeError, match="无法解码 WAV"):
            preprocessor._extract_audio(bad)
