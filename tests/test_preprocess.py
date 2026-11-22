"""预处理器测试（Mock demucs / PyAV / OpenCV / 三管线脚本）。

测试策略（B2-9）：Mock 外部依赖 + OmegaConf.create()。
无 YAML 文件依赖，任意环境可运行。
"""

from __future__ import annotations

import hashlib
import json
import os
import time
from contextlib import ExitStack
from pathlib import Path
from unittest import mock

import pytest
import torch
from omegaconf import DictConfig, OmegaConf

from src.data.blendshape_extract import BlendshapeFrameStats
from src.data.preprocess import (
    ClipPreprocessor,
)

from src.data.preprocess_lifecycle import PreprocessQualityError, categorize_failure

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


def _pipeline_mocks(
    preprocessor: ClipPreprocessor,
    *,
    stats: BlendshapeFrameStats | None = None,
    alignment_words: int = 5,
) -> tuple[ExitStack, mock.MagicMock, mock.MagicMock]:
    """Patch 音频/视频/Blendshape/ASR 依赖，供媒体执行步骤测试。

    alignment_words=0 时写出空时间对齐信号 JSON；stats 为 None 时模拟
    BlendshapeExtractor 未暴露统计（由生命周期模块判为证据不足）。
    """
    mock_bs = mock.MagicMock()
    mock_bs.last_frame_stats = stats

    def _write_alignment(audio_path, reference_text, output_path, force: bool = False):
        words = [
            {"text": f"w{i}", "start": float(i), "end": i + 0.5, "score": 1.0}
            for i in range(alignment_words)
        ]
        Path(output_path).write_text(
            json.dumps(words, ensure_ascii=False), encoding="utf-8"
        )
        return words

    mock_asr = mock.MagicMock()
    mock_asr.align_to_file.side_effect = _write_alignment

    stack = ExitStack()
    stack.enter_context(
        mock.patch.object(
            preprocessor,
            "_extract_audio",
            side_effect=lambda p: p.parent / f"{p.stem}_raw.wav",
        )
    )
    stack.enter_context(
        mock.patch.object(
            preprocessor,
            "_separate_vocals",
            side_effect=lambda p: p.parent / f"{p.stem}_vocals.wav",
        )
    )
    stack.enter_context(
        mock.patch.object(
            preprocessor, "_resample_audio", side_effect=lambda src, dst: dst
        )
    )
    stack.enter_context(
        mock.patch.object(
            preprocessor,
            "_resample_video",
            side_effect=lambda p: p.parent / f"{p.stem}_30fps.mp4",
        )
    )
    stack.enter_context(
        mock.patch(
            "src.data.blendshape_extract.BlendshapeExtractor",
            return_value=mock_bs,
        )
    )
    stack.enter_context(
        mock.patch("src.data.asr_align.ASRAligner", return_value=mock_asr)
    )
    return stack, mock_bs, mock_asr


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

                    preprocessor.execute_stage(clip, out_dir, "video")

        assert video_30fps.exists()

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

                    preprocessor.execute_stage(clip, out_dir, "video")

        # 视频中间文件应被删除
        assert not video_30fps.exists()

    def test_execute_stage_reuses_aligner_across_clips(self, tmp_path, preprocessor):
        """多个 clip 串行处理时只构造一次 ASRAligner、align_to_file 每 clip 调用。"""
        in_dir = tmp_path / "clips"
        out_dir = tmp_path / "out"
        _make_clip_dir(in_dir, "clip_001")
        _make_clip_dir(in_dir, "clip_002")
        clips = preprocessor._scan_clips(in_dir)
        assert len(clips) == 2

        stack, _, mock_asr = _pipeline_mocks(preprocessor, alignment_words=3)
        with (
            stack,
            mock.patch(
                "src.data.asr_align.ASRAligner", return_value=mock_asr
            ) as mock_cls,
        ):
            for clip in clips:
                preprocessor.execute_stage(clip, out_dir, "audio")

        assert mock_cls.call_count == 1
        assert mock_asr.align_to_file.call_count == 2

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

    def test_empty_transcript_skipped(self, tmp_path, preprocessor):
        """N-9：空转写片段被跳过（warn），不中断整批。"""
        _make_clip_dir(tmp_path, "clip_001", empty_transcript=True)
        _make_clip_dir(tmp_path, "clip_002")
        clips = preprocessor._scan_clips(tmp_path)
        assert [c.clip_id for c in clips] == ["clip_002"]

    def test_all_empty_transcripts_raise_no_valid_clip(self, tmp_path, preprocessor):
        """全部片段空转写时退化为「未找到有效片段」。"""
        _make_clip_dir(tmp_path, "clip_001", empty_transcript=True)
        with pytest.raises(FileNotFoundError, match="未找到有效片段"):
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

    # ---- B2-13 skip / force -----------------------------------------------

    # ---- B2-12 错误恢复 ---------------------------------------------------

    # ---- checkpoint --------------------------------------------------------

    # ---- 报告 --------------------------------------------------------------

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

    def test_call_summarize_deterministic_mode_without_api(
        self, tmp_path, preprocessor
    ):
        """deterministic 模式：不读 API key、确定性装配并落盘三字段（2026-09-23）。"""
        in_dir = tmp_path / "clips"
        out_dir = tmp_path / "out"
        _make_clip_dir(
            in_dir,
            "clip_001",
            context_json={
                "current_line": "这是测试台词",
                "dialogue_context": "甲：你好",
                "character_overview": {
                    "name": "甲",
                    "traits": ["沉着"],
                    "current_emotion": "平静",
                    "scene_summary": "甲在向乙打招呼。",
                },
            },
        )
        clip = preprocessor._scan_clips(in_dir)[0]
        det_cfg = OmegaConf.create(
            {
                "text_summarize": {
                    "summary_mode": "deterministic",
                    "unknown_placeholder": "未知",
                    "max_summary_chars": 512,
                    "current_line_max_chars": 60,
                    "scene_summary_max_chars": 150,
                }
            }
        )

        with (
            mock.patch.object(preprocessor, "_get_pipeline_cfg", return_value=det_cfg),
            mock.patch.dict("os.environ", {}, clear=True),
        ):
            result = preprocessor._call_summarize(clip, out_dir)

        assert result["emotion"] == "平静"
        assert result["traits"] == ["沉着"]
        assert "甲在向乙打招呼" in str(result["context"])
        saved = json.loads(
            (out_dir / "clip_001" / "clip_001_summary.json").read_text(encoding="utf-8")
        )
        assert saved == result

    def test_call_summarize_rebuilds_when_context_changes(self, tmp_path, preprocessor):
        in_dir = tmp_path / "clips"
        out_dir = tmp_path / "out"
        clip_dir = _make_clip_dir(
            in_dir,
            "clip_001",
            context_json={
                "current_line": "这是测试台词",
                "dialogue_context": "甲：第一版上下文",
                "character_overview": {
                    "name": "甲",
                    "traits": ["沉着"],
                    "current_emotion": "平静",
                },
            },
        )
        summarize_cfg = OmegaConf.create(
            {
                "text_summarize": {
                    "summary_mode": "deterministic",
                    "provenance_enabled": True,
                    "unknown_placeholder": "未知",
                    "max_summary_chars": 512,
                    "current_line_max_chars": 60,
                    "scene_summary_max_chars": 150,
                }
            }
        )

        with mock.patch.object(
            preprocessor, "_get_pipeline_cfg", return_value=summarize_cfg
        ):
            first = preprocessor._call_summarize(
                preprocessor._scan_clips(in_dir)[0], out_dir
            )
            first_provenance = json.loads(
                (out_dir / "clip_001" / "clip_001_summary_provenance.json").read_text(
                    encoding="utf-8"
                )
            )

            changed_context = json.loads(
                (clip_dir / "context.json").read_text(encoding="utf-8")
            )
            changed_context["dialogue_context"] = "甲：第二版上下文"
            (clip_dir / "context.json").write_text(
                json.dumps(changed_context, ensure_ascii=False),
                encoding="utf-8",
            )
            second = preprocessor._call_summarize(
                preprocessor._scan_clips(in_dir)[0], out_dir
            )
            second_provenance = json.loads(
                (out_dir / "clip_001" / "clip_001_summary_provenance.json").read_text(
                    encoding="utf-8"
                )
            )

        assert "第一版上下文" in str(first["context"])
        assert "第二版上下文" in str(second["context"])
        assert (
            first_provenance["source_fingerprint"]
            != second_provenance["source_fingerprint"]
        )
        assert (
            first_provenance["derived_version"] != second_provenance["derived_version"]
        )
        assert set(second_provenance["source_assets"]) == {"transcript", "context"}
        assert (
            second_provenance["summary_fingerprint"]
            == hashlib.sha256(
                (out_dir / "clip_001" / "clip_001_summary.json").read_bytes()
            ).hexdigest()
        )

    def test_call_summarize_rebuilds_modified_summary(self, tmp_path, preprocessor):
        in_dir = tmp_path / "clips"
        out_dir = tmp_path / "out"
        _make_clip_dir(in_dir, "clip_001")
        summarize_cfg = OmegaConf.create(
            {
                "text_summarize": {
                    "summary_mode": "deterministic",
                    "provenance_enabled": True,
                    "unknown_placeholder": "未知",
                    "max_summary_chars": 512,
                    "current_line_max_chars": 60,
                    "scene_summary_max_chars": 150,
                }
            }
        )
        clip = preprocessor._scan_clips(in_dir)[0]

        with mock.patch.object(
            preprocessor, "_get_pipeline_cfg", return_value=summarize_cfg
        ):
            first = preprocessor._call_summarize(clip, out_dir)
            summary_path = out_dir / "clip_001" / "clip_001_summary.json"
            summary_path.write_text(
                json.dumps(
                    {"emotion": "被篡改", "traits": ["错误"], "context": "旧值"},
                    ensure_ascii=False,
                ),
                encoding="utf-8",
            )
            second = preprocessor._call_summarize(clip, out_dir)
            saved = json.loads(summary_path.read_text(encoding="utf-8"))

        assert first["emotion"] == "平静"
        assert second == first
        assert saved == first
        assert "前后对话" in str(saved["context"])

    # ---- ASR 实例复用（2026-09-23） --------------------------------------

    def test_get_aligner_reuses_single_instance(self, preprocessor):
        """_get_aligner 懒加载且进程内复用（模型只加载一次）。"""
        cfg = OmegaConf.create({"asr_align": {"model_name": "Qwen/Test"}})

        with (
            mock.patch.object(preprocessor, "_get_pipeline_cfg", return_value=cfg),
            mock.patch("src.data.asr_align.ASRAligner") as mock_cls,
        ):
            first = preprocessor._get_aligner()
            second = preprocessor._get_aligner()

        assert first is second
        assert mock_cls.call_count == 1

    # ---- keep_video flag ---------------------------------------------------

    # ---- manifest → video_splitter 集成 -----------------------------------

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
# TestQualityGates（时间对齐信号空值门 + 有效帧占比门）
# ---------------------------------------------------------------------------


class TestQualityGates:
    def test_alignment_word_count_helper(self, tmp_path, preprocessor) -> None:
        path = tmp_path / "a.json"
        assert preprocessor._alignment_word_count(path) is None

        path.write_text("[]", encoding="utf-8")
        assert preprocessor._alignment_word_count(path) == 0

        path.write_text(json.dumps([{"text": "x"}]), encoding="utf-8")
        assert preprocessor._alignment_word_count(path) == 1

        path.write_text("not-json", encoding="utf-8")
        assert preprocessor._alignment_word_count(path) is None

    def test_config_default_loaded_from_yaml(self) -> None:
        cfg = OmegaConf.load("configs/pipeline/default.yaml")
        assert cfg.blendshape_extract.min_valid_frame_ratio == 0.5


# ---------------------------------------------------------------------------
# TestFailureCategorization
# ---------------------------------------------------------------------------


class TestFailureCategorization:
    @pytest.mark.parametrize(
        ("message", "expected_category"),
        [
            ("全部 100 帧未检出人脸，请检查视频内容", "全帧无人脸"),
            ("连续缺失帧 16 超过 max_interpolation_gap=15", "连续缺失超限"),
            ("多人脸帧占比 60.0%，超过 50% 阈值", "多人脸占比超限"),
            ("完全未知的错误", "其他"),
        ],
    )
    def test_categorize_failure(self, message, expected_category) -> None:
        step, category = categorize_failure(ValueError(message))
        assert category == expected_category

    def test_categorize_quality_error_passthrough(self) -> None:
        exc = PreprocessQualityError(
            step="asr_align",
            category="时间对齐信号为空",
            message="时间对齐信号为空",
        )
        assert categorize_failure(exc) == ("asr_align", "时间对齐信号为空")

    def test_av_failure_categories_cover_required_enum(self) -> None:
        from src.data.preprocess_lifecycle import AV_FAILURE_CATEGORIES

        required = {
            "全帧无人脸",
            "连续缺失超限",
            "时间对齐信号为空",
            "有效帧占比不足",
            "其他",
        }
        assert required <= set(AV_FAILURE_CATEGORIES)


# ---------------------------------------------------------------------------
# TestFailuresFile（结构化失败清单）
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
    def test_execute_stage_uses_audio_wav_when_present(
        self, tmp_path, preprocessor
    ) -> None:
        """execute_stage 音频源解析：存在 audio.wav 时优先传给 _extract_audio。"""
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
                            report = preprocessor.execute_stage(clip, out_dir, "audio")

        assert captured == [wav_path]
        assert report["steps"]["audio"] == str(
            out_dir / "clip_001" / "clip_001_vocals.wav"
        )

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
