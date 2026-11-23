"""预处理产物体检脚本测试（tmp_path 合成片段）。

覆盖：合格片段判定、Blendshape 结构/数值域违约、帧数与音频时长不一致、
时间对齐信号越界与词数不符、失败清单与残留 .npy 的交叉比对、CLI 退出码。
"""

from __future__ import annotations

import importlib.util
import json
import sys
import wave
from pathlib import Path
from typing import Any

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPT = REPO_ROOT / "scripts" / "check_processed.py"


def _load_module() -> Any:
    spec = importlib.util.spec_from_file_location("check_processed", SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    # dataclass 解析需从 sys.modules 取模块命名空间
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def mod() -> Any:
    return _load_module()


def _write_wav(path: Path, frames: int, rate: int = 16000) -> None:
    """写 `frames/rate` 秒的静音单声道 WAV。"""
    with wave.open(str(path), "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(rate)
        handle.writeframes(b"\x00\x00" * frames)


def _make_clip(
    root: Path, clip_id: str, frames: int = 30, *, align_end_s: float | None = None
) -> Path:
    """构造一个契约合规的片段目录；align_end_s 用于制造尾部越界。"""
    clip_dir = root / clip_id
    clip_dir.mkdir(parents=True)
    blend = np.linspace(0.0, 1.0, frames * 52, dtype=np.float32).reshape(frames, 52)
    np.save(clip_dir / f"{clip_id}_blendshape.npy", blend)
    _write_wav(clip_dir / f"{clip_id}_vocals.wav", frames * 16000 // 30)

    end = frames / 30 if align_end_s is None else align_end_s
    words = [
        {"text": "你", "start": 0.0, "end": 0.4, "score": 1.0},
        {"text": "好", "start": 0.4, "end": end, "score": 1.0},
    ]
    (clip_dir / f"{clip_id}_alignment.json").write_text(
        json.dumps(words, ensure_ascii=False), encoding="utf-8"
    )
    (clip_dir / f"{clip_id}_summary.json").write_text(
        json.dumps(
            {"emotion": "未知", "traits": ["未知"], "context": "你好"},
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    (clip_dir / f"{clip_id}_video_status.json").write_text(
        json.dumps(
            {
                "clip_id": clip_id,
                "stage": "video",
                "status": "ok",
                "error": None,
                "steps": {},
                "stats": {
                    "total_frames": frames,
                    "valid_frames": frames,
                    "no_face_frames": 0,
                    "multi_face_frames": 0,
                    "letterbox_trimmed_frames": 0,
                    "tile_rescued_frames": 0,
                    "valid_frame_ratio": 1.0,
                },
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    (clip_dir / f"{clip_id}_audio_status.json").write_text(
        json.dumps(
            {
                "clip_id": clip_id,
                "stage": "audio",
                "status": "ok",
                "error": None,
                "steps": {},
                "word_count": len(words),
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    return clip_dir


def test_合规片段通过(mod: Any, tmp_path: Path) -> None:
    """六件套齐备且自洽的片段无 ERROR / WARN。"""
    clip_dir = _make_clip(tmp_path, "clip_ok", frames=30)
    report = mod.check_clip(clip_dir, 3)
    assert report.ok, report.errors
    assert report.frames == 30
    assert report.warnings == []


def test_形状与数值域违约被捕获(mod: Any, tmp_path: Path) -> None:
    """(T, 52) 之外的形状、非 float32、越界值均须报错。"""
    clip_dir = _make_clip(tmp_path, "clip_bad", frames=30)
    np.save(clip_dir / "clip_bad_blendshape.npy", np.zeros((30, 51), dtype=np.float32))
    report = mod.check_clip(clip_dir, 3)
    assert any("形状" in err for err in report.errors)

    blend = np.zeros((30, 52), dtype=np.float64)
    blend[0, 0] = 1.5
    np.save(clip_dir / "clip_bad_blendshape.npy", blend)
    report = mod.check_clip(clip_dir, 3)
    assert any("dtype" in err for err in report.errors)
    assert any("值域" in err for err in report.errors)


def test_帧数与音频时长不符被捕获(mod: Any, tmp_path: Path) -> None:
    """Blendshape 帧数与 vocals.wav 时长×30fps 偏差超容差即报错。"""
    clip_dir = _make_clip(tmp_path, "clip_drift", frames=90)
    _write_wav(clip_dir / "clip_drift_vocals.wav", 16000)  # 1s × 30fps = 30 ≠ 90 帧
    report = mod.check_clip(clip_dir, 3)
    assert any("帧数与音频时长不符" in err for err in report.errors)


def test_时间对齐信号越界与词数不符被捕获(mod: Any, tmp_path: Path) -> None:
    """alignment 尾部越界、start 非单调、word_count 不符均须报错。"""
    clip_dir = _make_clip(tmp_path, "clip_align", frames=30, align_end_s=2.0)
    report = mod.check_clip(clip_dir, 3)
    assert any("超出音频时长" in err for err in report.errors)

    words = [
        {"text": "你", "start": 0.5, "end": 0.6, "score": 1.0},
        {"text": "好", "start": 0.2, "end": 0.4, "score": 1.0},
    ]
    (clip_dir / "clip_align_alignment.json").write_text(
        json.dumps(words, ensure_ascii=False), encoding="utf-8"
    )
    status = json.loads((clip_dir / "clip_align_audio_status.json").read_text())
    status["word_count"] = 5
    (clip_dir / "clip_align_audio_status.json").write_text(
        json.dumps(status, ensure_ascii=False), encoding="utf-8"
    )
    report = mod.check_clip(clip_dir, 3, {"audio": status})
    assert any("非单调" in err for err in report.errors)
    assert any("词数不一致" in err for err in report.errors)


def test_旧清单必须显式迁移且QA不隐式写入(mod: Any, tmp_path: Path) -> None:
    """旧清单不能自动放行，也不能在只读 QA 查询时触发迁移。"""
    _make_clip(tmp_path, "clip_failed", frames=30)
    (tmp_path / "preprocess_failures.json").write_text(
        json.dumps(
            {
                "total": 1,
                "av_failures": [
                    {
                        "clip_id": "clip_failed",
                        "step": "blendshape",
                        "error": "有效帧占比不足",
                        "category": "有效帧占比不足",
                    }
                ],
                "llm_failures": [],
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    reports = mod.run([tmp_path], 2, 3)
    assert len(reports) == 1
    assert any("尚未迁移" in err for err in reports[0].errors)
    assert not (tmp_path / ".preprocess_lifecycle" / "batch.json").exists()


def test_离散码长度与值域被校验(mod: Any, tmp_path: Path) -> None:
    """跑过 feature_extract 的片段：码长应为 T//3、取值应落在 [0, K)。"""
    clip_dir = _make_clip(tmp_path, "clip_codes", frames=30)
    np.save(clip_dir / "clip_codes_codes.npy", np.arange(9, dtype=np.int64))  # ≠ T//3
    report = mod.check_clip(clip_dir, 3)
    assert any("离散码长度" in err for err in report.errors)

    codes = np.zeros(10, dtype=np.int64)
    codes[0] = 512
    np.save(clip_dir / "clip_codes_codes.npy", codes)
    report = mod.check_clip(clip_dir, 3)
    assert any("越出" in err for err in report.errors)

    np.save(clip_dir / "clip_codes_codes.npy", np.zeros(10, dtype=np.int64))
    report = mod.check_clip(clip_dir, 3)
    assert report.ok, report.errors
