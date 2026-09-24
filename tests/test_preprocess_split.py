"""阶段级并行编排器测试（mock 阶段 / 假进程，无真实媒体与 GPU）。

覆盖：分片确定性、状态 sidecar、finalize 合并与门禁、断点续跑、worker 重启监督、
CLI 分发与退出码。
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from unittest import mock

import numpy as np
import pytest
from omegaconf import DictConfig, OmegaConf

from src.data import preprocess as preprocess_mod
from src.data.preprocess import ClipInfo, ClipPreprocessor
from src.data.preprocess_split import (
    SPLIT_RUN_REPORT,
    _atomic_write_json,
    _finalize,
    _supervise,
    partition,
    read_status,
    run_split,
    status_path,
)


# ---------------------------------------------------------------------------
# Fixtures / helpers
# ---------------------------------------------------------------------------


@pytest.fixture
def pipeline_cfg() -> DictConfig:
    """测试用 pipeline 配置节（阈值 + 确定性摘要）。"""
    return OmegaConf.create(
        {
            "blendshape_extract": {"min_valid_frame_ratio": 0.5},
            "text_summarize": {
                "summary_mode": "deterministic",
                "unknown_placeholder": "未知",
                "max_summary_chars": 512,
                "current_line_max_chars": 60,
                "scene_summary_max_chars": 150,
            },
        }
    )


@pytest.fixture
def split_preprocessor(tmp_path, pipeline_cfg):
    """ClipPreprocessor + 打补丁的 _get_pipeline_cfg（不读仓库 YAML）。"""
    cfg = OmegaConf.create(
        {
            "input_dir": str(tmp_path / "raw"),
            "output_dir": str(tmp_path / "out"),
            "max_workers": 2,
            "checkpoint_file": "preprocess_checkpoint.json",
            "demucs_model": "htdemucs",
            "skip_demucs": False,
            "keep_video": False,
            "target_fps": 30,
            "target_sr": 16000,
        }
    )
    preprocessor = ClipPreprocessor(cfg)
    with mock.patch.object(
        preprocessor, "_get_pipeline_cfg", return_value=pipeline_cfg
    ):
        yield preprocessor


def _clip(clip_id: str = "clip_001") -> ClipInfo:
    return ClipInfo(
        clip_id=clip_id,
        video_path=Path(f"/in/{clip_id}/video.mp4"),
        transcript="这是测试台词",
        dialogue_context="甲：你好",
        character_overview=json.dumps(
            {"name": "甲", "traits": ["爽朗"], "current_emotion": "平静"},
            ensure_ascii=False,
        ),
        audio_path=None,
    )


def _write_status(
    out_dir: Path,
    clip_id: str,
    role: str,
    *,
    status: str = "ok",
    steps: dict | None = None,
    stats: dict | None = None,
    word_count: int | None = None,
    step: str | None = None,
    category: str | None = None,
    error: str | None = None,
) -> None:
    payload: dict = {
        "clip_id": clip_id,
        "stage": role,
        "status": status,
        "error": error,
        "step": step,
        "category": category,
        "steps": steps or {},
    }
    if role == "video":
        payload["stats"] = stats
    else:
        payload["word_count"] = word_count
    _atomic_write_json(status_path(out_dir, clip_id, role), payload)


def _ok_stats(ratio: float = 1.0, total: int = 30) -> dict:
    valid = int(total * ratio)
    return {
        "total_frames": total,
        "valid_frames": valid,
        "no_face_frames": total - valid,
        "multi_face_frames": 0,
        "letterbox_trimmed_frames": 0,
        "tile_rescued_frames": 0,
        "valid_frame_ratio": ratio,
    }


# ---------------------------------------------------------------------------
# 分片与 sidecar
# ---------------------------------------------------------------------------


class TestPartition:
    def test_round_robin_is_deterministic(self) -> None:
        ids = ["a", "b", "c", "d", "e"]
        assert partition(ids, 2) == [["a", "c", "e"], ["b", "d"]]
        assert partition(ids, 3) == [["a", "d"], ["b", "e"], ["c"]]

    def test_invalid_worker_count_raises(self) -> None:
        with pytest.raises(ValueError, match="worker"):
            partition(["a"], 0)


class TestStatusSidecar:
    def test_atomic_write_and_read(self, tmp_path) -> None:
        path = status_path(tmp_path, "clip_001", "video")
        _atomic_write_json(path, {"clip_id": "clip_001", "status": "ok"})

        assert path.is_file()
        assert list(path.parent.glob("*.tmp")) == []
        assert read_status(tmp_path, "clip_001", "video") == {
            "clip_id": "clip_001",
            "status": "ok",
        }

    def test_missing_or_corrupt_returns_none(self, tmp_path) -> None:
        assert read_status(tmp_path, "clip_001", "audio") is None
        corrupt = status_path(tmp_path, "clip_002", "audio")
        corrupt.parent.mkdir(parents=True, exist_ok=True)
        corrupt.write_text("{not json", encoding="utf-8")
        assert read_status(tmp_path, "clip_002", "audio") is None

    def test_unknown_role_raises(self, tmp_path) -> None:
        with pytest.raises(ValueError, match="未知角色"):
            status_path(tmp_path, "clip_001", "speech")


# ---------------------------------------------------------------------------
# finalize 合并与门禁
# ---------------------------------------------------------------------------


class TestFinalize:
    def test_both_ok_produces_summary_and_checkpoint(
        self, split_preprocessor, tmp_path
    ) -> None:
        out = tmp_path / "out"
        clip = _clip()
        _write_status(
            out, clip.clip_id, "video", stats=_ok_stats(), steps={"blendshape": "b.npy"}
        )
        _write_status(
            out,
            clip.clip_id,
            "audio",
            word_count=3,
            steps={"audio": "v.wav", "alignment": "a.json"},
        )

        reports, av_failures, llm_failures = _finalize(
            split_preprocessor, [clip], out, force=False
        )

        assert [r["status"] for r in reports] == ["ok"]
        assert reports[0]["steps"]["summary"].endswith("clip_001_summary.json")
        assert reports[0]["stats"]["valid_frame_ratio"] == 1.0
        assert av_failures == [] and llm_failures == []
        assert split_preprocessor._checkpoint_load(out) == {"clip_001"}
        assert (out / "clip_001" / "clip_001_summary.json").is_file()

    def test_video_failure_wins_and_is_categorized(
        self, split_preprocessor, tmp_path
    ) -> None:
        out = tmp_path / "out"
        clip = _clip()
        _write_status(
            out,
            clip.clip_id,
            "video",
            status="error",
            step="blendshape",
            category="全帧无人脸",
            error="全部 30 帧未检出人脸",
        )
        _write_status(out, clip.clip_id, "audio", word_count=5)

        reports, av_failures, _ = _finalize(
            split_preprocessor, [clip], out, force=False
        )

        assert reports[0]["status"] == "error"
        assert reports[0]["step"] == "blendshape"
        assert reports[0]["category"] == "全帧无人脸"
        assert av_failures[0]["category"] == "全帧无人脸"

    def test_valid_frame_ratio_gate_applied_by_parent(
        self, split_preprocessor, tmp_path
    ) -> None:
        out = tmp_path / "out"
        clip = _clip()
        _write_status(out, clip.clip_id, "video", stats=_ok_stats(ratio=0.4))
        _write_status(out, clip.clip_id, "audio", word_count=5)

        reports, av_failures, _ = _finalize(
            split_preprocessor, [clip], out, force=False
        )

        assert reports[0]["category"] == "有效帧占比不足"
        assert av_failures[0]["step"] == "blendshape"

    def test_missing_stats_skips_gate(self, split_preprocessor, tmp_path) -> None:
        out = tmp_path / "out"
        clip = _clip()
        _write_status(out, clip.clip_id, "video", stats=None)
        _write_status(out, clip.clip_id, "audio", word_count=5)

        reports, _, _ = _finalize(split_preprocessor, [clip], out, force=False)

        assert reports[0]["status"] == "ok"
        assert "stats" not in reports[0]

    def test_empty_alignment_fails(self, split_preprocessor, tmp_path) -> None:
        out = tmp_path / "out"
        clip = _clip()
        _write_status(out, clip.clip_id, "video", stats=_ok_stats())
        _write_status(out, clip.clip_id, "audio", word_count=0)

        reports, av_failures, _ = _finalize(
            split_preprocessor, [clip], out, force=False
        )

        assert reports[0]["category"] == "时间对齐信号为空"
        assert av_failures[0]["step"] == "asr_align"

    def test_missing_sidecar_is_skipped(self, split_preprocessor, tmp_path) -> None:
        out = tmp_path / "out"
        clip = _clip()
        _write_status(out, clip.clip_id, "video", stats=_ok_stats())

        reports, _, _ = _finalize(split_preprocessor, [clip], out, force=False)

        assert reports == []

    def test_summary_failure_recorded_as_llm_failure(
        self, split_preprocessor, tmp_path
    ) -> None:
        out = tmp_path / "out"
        clip = _clip()
        _write_status(out, clip.clip_id, "video", stats=_ok_stats())
        _write_status(out, clip.clip_id, "audio", word_count=5)

        with mock.patch.object(
            split_preprocessor, "_call_summarize", side_effect=RuntimeError("boom")
        ):
            reports, av_failures, llm_failures = _finalize(
                split_preprocessor, [clip], out, force=False
            )

        assert reports[0]["status"] == "error"
        assert reports[0]["step"] == "summary"
        assert llm_failures[0]["category"] == "LLM 文本摘要失败"
        assert av_failures == []


# ---------------------------------------------------------------------------
# run_split（注入式测试路径）
# ---------------------------------------------------------------------------


def _make_fake_clips(raw: Path, ids: list[str]) -> None:
    for clip_id in ids:
        d = raw / clip_id
        d.mkdir(parents=True, exist_ok=True)
        (d / "video.mp4").touch()
        (d / "transcript.txt").write_text("这是测试台词", encoding="utf-8")


class TestRunSplitInProcess:
    def test_full_flow_and_resume_skip(self, tmp_path, pipeline_cfg) -> None:
        raw = tmp_path / "raw"
        out = tmp_path / "out"
        ids = ["clip_001", "clip_002", "clip_003"]
        _make_fake_clips(raw, ids)
        calls: list[tuple[str, str]] = []

        def stage_runner(role, clip_id, cfg, in_root, out_root, force):
            calls.append((role, clip_id))
            d = Path(out_root) / clip_id
            d.mkdir(parents=True, exist_ok=True)
            if role == "video":
                p = d / f"{clip_id}_blendshape.npy"
                np.save(p, np.full((30, 52), 0.5, dtype=np.float32))
                return {
                    "steps": {"blendshape": str(p)},
                    "stats": _ok_stats(),
                }
            vocals = d / f"{clip_id}_vocals.wav"
            vocals.write_bytes(b"RIFF")
            align = d / f"{clip_id}_alignment.json"
            align.write_text(
                json.dumps([{"text": "你", "start": 0.0, "end": 0.2, "score": 1.0}]),
                encoding="utf-8",
            )
            return {
                "steps": {"audio": str(vocals), "alignment": str(align)},
                "word_count": 1,
            }

        cfg = OmegaConf.create(
            {
                **OmegaConf.to_container(pipeline_cfg, resolve=True),
                "input_dir": str(raw),
                "output_dir": str(out),
                "max_workers": 2,
                "checkpoint_file": "preprocess_checkpoint.json",
                "demucs_model": "htdemucs",
                "skip_demucs": False,
                "keep_video": False,
                "target_fps": 30,
                "target_sr": 16000,
                "video_workers": 2,
                "audio_workers": 1,
                "worker_restart_limit": 1,
                "progress_poll_seconds": 0,
            }
        )
        unfinished: list[str] = []
        reports = run_split(
            raw,
            out,
            cfg,
            stage_runner=stage_runner,
            unfinished_sink=unfinished,
        )

        assert [r["status"] for r in reports] == ["ok"] * 3
        assert unfinished == []
        run_report = json.loads((out / SPLIT_RUN_REPORT).read_text(encoding="utf-8"))
        assert run_report["succeeded"] == 3
        assert run_report["restarts"] == 0
        assert len(calls) == 6  # 3 clip × 2 角色

        # 二次运行：checkpoint 命中，全部跳过且不再调用 stage_runner
        calls.clear()
        again = run_split(raw, out, cfg, stage_runner=stage_runner)
        assert again == []
        assert calls == []


# ---------------------------------------------------------------------------
# worker 监督与重启
# ---------------------------------------------------------------------------


class _FakeProcess:
    """假进程：首次 is_alive() 返回 True，之后返回 False（模拟一次轮询后退出）。"""

    def __init__(self, *, target=None, args=(), name=None) -> None:
        self.target = target
        self.args = args
        self.name = name
        self.exitcode = 1
        self.started = False
        self._polls = 0

    def start(self) -> None:
        self.started = True

    def is_alive(self) -> bool:
        self._polls += 1
        return self._polls == 1


class _FakeProgress:
    def __init__(self) -> None:
        self.n = 0

    def refresh(self) -> None:
        pass


class TestSupervise:
    def test_restarts_until_limit_then_marks_unfinished(self, tmp_path) -> None:
        out = tmp_path / "out"
        out.mkdir()
        payloads = {cid: {"clip_id": cid} for cid in ("clip_001", "clip_002")}
        created: list[_FakeProcess] = []

        def spawn_fn(**kwargs):
            proc = _FakeProcess(**kwargs)
            created.append(proc)
            return proc

        unfinished, restarts = _supervise(
            [("video", [["clip_001", "clip_002"]])],
            payloads,
            {},
            out,
            False,
            1,  # restart_limit
            0.0,
            _FakeProgress(),
            spawn_fn,
        )

        assert all(p.started for p in created)
        assert len(created) == 2  # 首次 + 1 次重启
        assert restarts == 1
        assert unfinished == ["clip_001", "clip_002"]

    def test_no_restart_when_sidecars_written(self, tmp_path) -> None:
        out = tmp_path / "out"
        payloads = {cid: {"clip_id": cid} for cid in ("clip_001", "clip_002")}
        created: list[_FakeProcess] = []

        def spawn_fn(**kwargs):
            proc = _FakeProcess(**kwargs)
            created.append(proc)
            # 模拟 worker 已完成全部 clip
            for payload in kwargs["args"][1]:
                clip_id = payload["clip_id"]
                _write_status(out, clip_id, "video", stats=_ok_stats())
            return proc

        unfinished, restarts = _supervise(
            [("video", [["clip_001"], ["clip_002"]])],
            payloads,
            {},
            out,
            False,
            2,
            0.0,
            _FakeProgress(),
            spawn_fn,
        )

        assert len(created) == 2
        assert restarts == 0
        assert unfinished == []


# ---------------------------------------------------------------------------
# CLI 分发
# ---------------------------------------------------------------------------


class TestSplitCliDispatch:
    def test_split_mode_uses_video_workers_and_exits_1_when_unfinished(
        self, tmp_path, monkeypatch
    ) -> None:
        raw = tmp_path / "raw"
        raw.mkdir()
        out = tmp_path / "out"
        cfg_path = tmp_path / "pipeline.yaml"
        cfg_path.write_text(
            OmegaConf.to_yaml(OmegaConf.load("configs/pipeline/default.yaml")),
            encoding="utf-8",
        )
        captured: dict = {}

        def fake_run_split(input_dir, output_dir, cfg, **kwargs):
            captured["input_dir"] = str(input_dir)
            captured["video_workers"] = kwargs.get("video_workers")
            captured["force"] = kwargs.get("force")
            kwargs["unfinished_sink"].append("clip_001")
            return []

        monkeypatch.setattr(
            "src.data.preprocess_split.run_split", fake_run_split, raising=True
        )
        monkeypatch.setattr(
            sys,
            "argv",
            [
                "preprocess",
                str(raw),
                "-o",
                str(out),
                "--cfg",
                str(cfg_path),
                "--mode",
                "split",
                "--video-workers",
                "3",
            ],
        )

        with pytest.raises(SystemExit) as excinfo:
            preprocess_mod.main()

        assert excinfo.value.code == 1
        assert captured["video_workers"] == 3
        assert captured["input_dir"] == str(raw)

    def test_help_lists_timing_flags(self) -> None:
        import subprocess

        result = subprocess.run(
            [sys.executable, "-m", "src.data.preprocess", "--help"],
            capture_output=True,
            text=True,
        )
        assert result.returncode == 0
        assert "--mode" in result.stdout
        assert "--video-workers" in result.stdout
        assert "--audio-workers" in result.stdout
