"""cs2_video 背景上下文生成测试（纯函数 + Mock 后端）。

测试策略：外部依赖（ffmpeg / DeepSeek API）全部替换为 stub，只在 tmp_path 下落盘。
"""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
import time
import types
from pathlib import Path
from typing import Any

import httpx
import openai
import pytest
from omegaconf import DictConfig, OmegaConf

from src.data import context_generate as cg


# ---------------------------------------------------------------------------
# Fixtures / helpers
# ---------------------------------------------------------------------------


@pytest.fixture
def default_cfg() -> DictConfig:
    return OmegaConf.create(
        {
            "api_base_url": "https://api.deepseek.com",
            "api_key_env": "DEEPSEEK_API_KEY",
            "model": "deepseek-flash",
            "raw_root": "data/raw",
            "family_prefix": "cs2_video",
            "output_root": "data/context/cs2_video",
            "layer1": {
                "n_frames": 4,
                "detail": "original",
                "thinking": "enabled",
                "reasoning_effort": "high",
                "max_tokens": 4096,
            },
            "layer2": {
                "neighbor_span": 2,
                "thinking": "disabled",
                "max_tokens": 1024,
                "temperature": 0.0,
            },
            "selective_b": {
                "enabled": True,
                "detail": "original",
                "confidence_threshold": 0.7,
                "max_ratio": 0.15,
            },
            "requests_per_second": 5,
            "timeout": 120.0,
            "max_retries": 3,
            "retry_delay": 1.0,
        }
    )


def make_family(root: Path, family_id: str, lines: list[str]) -> None:
    """在 root 下建一个家族，片段 id 形如 {family_id}_0001。"""
    for index, line in enumerate(lines, start=1):
        clip_dir = root / f"{family_id}_{index:04d}"
        clip_dir.mkdir(parents=True)
        (clip_dir / cg.TRANSCRIPT_FILENAME).write_text(line, encoding="utf-8")
        (clip_dir / cg.VIDEO_FILENAME).write_bytes(b"")


class FakeBackend:
    """按顺序返回预设 JSON 字符串的假后端。"""

    def __init__(self, responses: list[dict[str, Any]]) -> None:
        self._responses = [json.dumps(item, ensure_ascii=False) for item in responses]
        self.calls: list[dict[str, Any]] = []

    def complete(
        self,
        messages: list[dict[str, Any]],
        *,
        max_tokens: int,
        temperature: float | None,
        thinking: bool,
        reasoning_effort: str | None,
    ) -> str:
        self.calls.append(
            {
                "messages": messages,
                "thinking": thinking,
                "reasoning_effort": reasoning_effort,
            }
        )
        return self._responses.pop(0)


@pytest.fixture
def no_ffmpeg(monkeypatch: pytest.MonkeyPatch) -> None:
    def fake_extract(video_path: Path, out_path: Path, **_: Any) -> Path:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_bytes(b"fake-jpeg")
        return out_path

    monkeypatch.setattr(cg, "extract_frame", fake_extract)


# ---------------------------------------------------------------------------
# 扫描 / 抽帧
# ---------------------------------------------------------------------------


def test_family_id_of() -> None:
    assert cg.family_id_of("cs2_video_0001_0002") == "cs2_video_0001"
    assert cg.family_id_of("cs2_video_xjzw_00001") == "cs2_video_xjzw"
    assert cg.family_id_of("nofamily") == "nofamily"


def test_scan_families_groups_and_sorts(tmp_path: Path) -> None:
    make_family(tmp_path, "cs2_video_0002", ["a", "b"])
    make_family(tmp_path, "cs2_video_0001", ["x", "y", "z"])
    (tmp_path / "unrelated").mkdir()

    families = cg.scan_families(tmp_path)

    assert [f.family_id for f in families] == ["cs2_video_0001", "cs2_video_0002"]
    assert families[0].n_clips == 3
    assert families[0].clips[0].clip_id == "cs2_video_0001_0001"
    assert families[0].clips[-1].clip_id == "cs2_video_0001_0003"


def test_select_frame_positions_includes_endpoints() -> None:
    assert cg.select_frame_positions(35, 4) == [0, 11, 22, 34]
    assert cg.select_frame_positions(3, 4) == [0, 1, 2]
    assert cg.select_frame_positions(0, 4) == []
    assert cg.select_frame_positions(10, 1) == [0]
    assert cg.select_frame_positions(4, 4) == [0, 1, 2, 3]


# ---------------------------------------------------------------------------
# 暂缓策略 / 规范化
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("category", "confidence", "multi_story", "deferred", "reason"),
    [
        ("film_or_tv", "high", False, False, None),
        ("film_or_tv", "medium", False, False, None),
        ("variety", "high", False, True, cg.DEFER_VARIETY),
        ("short_drama", "high", False, True, cg.DEFER_BRAND_MULTI_STORY),
        ("film_or_tv", "high", True, True, cg.DEFER_BRAND_MULTI_STORY),
        ("unknown", "high", False, True, cg.DEFER_SOURCE_UNIDENTIFIED),
        ("film_or_tv", "low", False, True, cg.DEFER_SOURCE_UNIDENTIFIED),
    ],
)
def test_resolve_deferral(
    category: str,
    confidence: str,
    multi_story: bool,
    deferred: bool,
    reason: str | None,
) -> None:
    assert cg.resolve_deferral(category, confidence, multi_story) == (deferred, reason)


def test_normalize_classification_coerces_invalid_values() -> None:
    record = cg.normalize_classification(
        "cs2_video_0001",
        {"category": "bogus", "confidence": "sure", "source": "", "cast": "x"},
        n_clips=7,
    )
    assert record["category"] == cg.CATEGORY_UNKNOWN
    assert record["confidence"] == "low"
    assert record["deferred"] is True
    assert record["defer_reason"] == cg.DEFER_SOURCE_UNIDENTIFIED
    assert record["cast"] == []
    assert record["n_clips"] == 7


def test_provenance_markdown_contains_key_facts() -> None:
    record = cg.normalize_classification(
        "cs2_video_0057",
        {
            "category": "short_drama",
            "confidence": "high",
            "multi_story": True,
            "source": "陈翔六点半",
            "cast": ["陈翔"],
            "evidence": {"visual": ["片头水印"], "text": ["开锁公司"]},
        },
        n_clips=25,
    )
    md = cg.render_provenance_markdown(record)
    assert "陈翔六点半" in md
    assert "止步第 1 层" in md
    assert "片头水印" in md


# ---------------------------------------------------------------------------
# 校验 / 装配
# ---------------------------------------------------------------------------


def _valid_payload() -> dict[str, Any]:
    return {
        "current_line": "你好",
        "dialogue_context": "甲：你好",
        "character_overview": {
            "name": "甲",
            "traits": ["爽朗"],
            "current_emotion": "平静",
        },
    }


def test_validate_context_accepts_valid() -> None:
    assert cg.validate_context(_valid_payload(), expected_line="你好") == []


def test_validate_context_rejects_missing_and_wrong_types() -> None:
    assert cg.validate_context("not-a-dict")

    missing = _valid_payload()
    del missing["dialogue_context"]
    assert any("dialogue_context" in e for e in cg.validate_context(missing))

    stringified = _valid_payload()
    stringified["character_overview"] = json.dumps(
        stringified["character_overview"], ensure_ascii=False
    )
    assert any("嵌套对象" in e for e in cg.validate_context(stringified))

    extra = _valid_payload()
    extra["character_overview"]["notes"] = "x"
    assert any("多余字段" in e for e in cg.validate_context(extra))

    assert any(
        "不一致" in e
        for e in cg.validate_context(_valid_payload(), expected_line="别的台词")
    )


def test_assemble_context_keeps_script_side_line() -> None:
    llm_out = {
        "dialogue_context": "甲：你好",
        "character_overview": {
            "name": "甲",
            "traits": ["x"],
            "current_emotion": "平静",
        },
        "confidence": 0.9,
    }
    payload = cg.assemble_context(llm_out, "原始台词")
    assert payload["current_line"] == "原始台词"
    assert set(payload) == set(cg.CONTEXT_FIELDS)


def test_parse_json_content_strips_fences() -> None:
    assert cg.parse_json_content('{"a": 1}') == {"a": 1}
    assert cg.parse_json_content('```json\n{"a": 1}\n```') == {"a": 1}
    with pytest.raises(ValueError):
        cg.parse_json_content("[1, 2]")


def test_encode_image_data_url(tmp_path: Path) -> None:
    image = tmp_path / "frame.png"
    image.write_bytes(b"\x89PNG")
    assert cg.encode_image_data_url(image).startswith("data:image/png;base64,")


# ---------------------------------------------------------------------------
# 第 1 层
# ---------------------------------------------------------------------------


def test_run_layer1_writes_classification_and_provenance(
    tmp_path: Path, default_cfg: DictConfig, no_ffmpeg: None
) -> None:
    raw_root = tmp_path / "raw"
    raw_root.mkdir()
    make_family(raw_root, "cs2_video_0001", ["一", "二", "三", "四", "五"])
    make_family(raw_root, "cs2_video_0045", ["一", "二", "三", "四", "五"])
    out_root = tmp_path / "out"

    backend = FakeBackend(
        [
            {
                "category": "film_or_tv",
                "source": "电影《测试》",
                "confidence": "high",
                "multi_story": False,
                "cast": ["甲", "乙"],
                "evidence": {"visual": ["台标"], "text": ["甲"]},
            },
            {
                "category": "variety",
                "source": "《某综艺》",
                "confidence": "high",
                "multi_story": False,
                "cast": [],
                "evidence": {"visual": [], "text": []},
            },
        ]
    )

    families = cg.scan_families(raw_root)
    records = cg.run_layer1(
        families,
        default_cfg,
        backend=backend,
        out_root=out_root,
        dry_run=False,
        force=False,
    )

    assert records["cs2_video_0001"]["deferred"] is False
    assert records["cs2_video_0045"]["deferred"] is True
    assert (out_root / cg.CLASSIFICATION_FILENAME).is_file()
    assert (out_root / "source_provenance" / "cs2_video_0001.md").is_file()
    # 第 1 层开启 reasoning
    assert backend.calls[0]["thinking"] is True
    assert backend.calls[0]["reasoning_effort"] == "high"
    # 每家族 4 帧
    frame_dir = out_root / "frames" / "cs2_video_0001"
    assert len(list(frame_dir.glob("*.jpg"))) == 4


def test_run_layer1_dry_run_makes_no_calls(
    tmp_path: Path, default_cfg: DictConfig
) -> None:
    raw_root = tmp_path / "raw"
    raw_root.mkdir()
    make_family(raw_root, "cs2_video_0001", ["一", "二"])
    out_root = tmp_path / "out"

    records = cg.run_layer1(
        cg.scan_families(raw_root),
        default_cfg,
        backend=None,
        out_root=out_root,
        dry_run=True,
        force=False,
    )
    assert records == {}
    assert not out_root.exists()


# ---------------------------------------------------------------------------
# 第 2 层
# ---------------------------------------------------------------------------


def _film_record(family_id: str, n_clips: int) -> dict[str, Any]:
    return cg.normalize_classification(
        family_id,
        {
            "category": "film_or_tv",
            "source": "电影《测试》",
            "confidence": "high",
            "multi_story": False,
            "cast": ["甲"],
            "evidence": {},
        },
        n_clips=n_clips,
    )


def test_run_layer2_writes_valid_context_and_skips_deferred(
    tmp_path: Path, default_cfg: DictConfig
) -> None:
    raw_root = tmp_path / "raw"
    raw_root.mkdir()
    make_family(raw_root, "cs2_video_0001", ["第一句", "第二句", "第三句"])
    make_family(raw_root, "cs2_video_0045", ["综艺一", "综艺二"])
    out_root = tmp_path / "out"

    records = {
        "cs2_video_0001": _film_record("cs2_video_0001", 3),
        "cs2_video_0045": cg.normalize_classification(
            "cs2_video_0045",
            {"category": "variety", "confidence": "high", "source": "综艺"},
            n_clips=2,
        ),
    }
    backend = FakeBackend(
        [
            {
                "dialogue_context": f"甲：{line}",
                "character_overview": {
                    "name": "甲",
                    "traits": ["沉稳"],
                    "current_emotion": "平静",
                },
                "confidence": 0.9,
                "needs_frame": False,
            }
            for line in ("第一句", "第二句", "第三句")
        ]
    )

    qa = cg.run_layer2(
        cg.scan_families(raw_root),
        records,
        default_cfg,
        backend=backend,
        out_root=out_root,
        dry_run=False,
        force=False,
    )

    for clip in ("0001", "0002", "0003"):
        path = raw_root / f"cs2_video_0001_{clip}" / cg.CONTEXT_FILENAME
        payload = json.loads(path.read_text(encoding="utf-8"))
        assert cg.validate_context(payload) == []
    # 综艺家族止步第 1 层
    assert not (raw_root / "cs2_video_0045_0001" / cg.CONTEXT_FILENAME).exists()
    assert qa["cs2_video_0001_0001"]["status"] == "ok"
    # 第 2 层关闭 thinking
    assert backend.calls[0]["thinking"] is False
    # qa_report.json 落盘且内容可读
    qa_path = out_root / cg.QA_REPORT_FILENAME
    assert qa_path.is_file()
    assert (
        json.loads(qa_path.read_text(encoding="utf-8"))["cs2_video_0001_0001"]["status"]
        == "ok"
    )


def test_run_layer2_is_idempotent(tmp_path: Path, default_cfg: DictConfig) -> None:
    raw_root = tmp_path / "raw"
    raw_root.mkdir()
    make_family(raw_root, "cs2_video_0001", ["唯一一句"])
    out_root = tmp_path / "out"
    records = {"cs2_video_0001": _film_record("cs2_video_0001", 1)}

    response = {
        "dialogue_context": "甲：唯一一句",
        "character_overview": {
            "name": "甲",
            "traits": ["x"],
            "current_emotion": "平静",
        },
        "confidence": 0.9,
    }
    backend = FakeBackend([response, response])
    families = cg.scan_families(raw_root)

    cg.run_layer2(
        families,
        records,
        default_cfg,
        backend=backend,
        out_root=out_root,
        dry_run=False,
        force=False,
    )
    cg.run_layer2(
        families,
        records,
        default_cfg,
        backend=backend,
        out_root=out_root,
        dry_run=False,
        force=False,
    )
    # 第二次运行命中幂等，只消费了 1 次 backend 调用
    assert len(backend.calls) == 1


# ---------------------------------------------------------------------------
# 校验 CLI 辅助
# ---------------------------------------------------------------------------


def test_run_validate_reports_errors(tmp_path: Path) -> None:
    raw_root = tmp_path / "raw"
    raw_root.mkdir()
    make_family(raw_root, "cs2_video_0001", ["台词一", "台词二"])

    good = raw_root / "cs2_video_0001_0001" / cg.CONTEXT_FILENAME
    good.write_text(json.dumps(_valid_payload(), ensure_ascii=False), encoding="utf-8")
    bad = raw_root / "cs2_video_0001_0002" / cg.CONTEXT_FILENAME
    bad.write_text('{"current_line": "x"}', encoding="utf-8")

    report = cg.run_validate(cg.scan_families(raw_root))
    assert report["cs2_video_0001_0001"]["ok"] is False  # 台词不匹配
    assert report["cs2_video_0001_0002"]["ok"] is False


# ---------------------------------------------------------------------------
# ffmpeg（真实调用，缺 ffmpeg 时跳过）
# ---------------------------------------------------------------------------

requires_ffmpeg = pytest.mark.skipif(
    shutil.which("ffmpeg") is None or shutil.which("ffprobe") is None,
    reason="ffmpeg/ffprobe 不可用",
)


def _make_tiny_video(path: Path, *, seconds: float = 1.0) -> None:
    subprocess.run(
        [
            "ffmpeg",
            "-nostdin",
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            f"testsrc=duration={seconds}:size=64x48:rate=10",
            "-pix_fmt",
            "yuv420p",
            "-y",
            str(path),
        ],
        check=True,
        capture_output=True,
        text=True,
        timeout=60,
    )


@requires_ffmpeg
def test_probe_duration_and_extract_frame(tmp_path: Path) -> None:
    video = tmp_path / "clip.mp4"
    _make_tiny_video(video, seconds=1.0)

    duration = cg.probe_duration_seconds(video)
    assert 0.5 <= duration <= 2.0

    frame = cg.extract_frame(video, tmp_path / "frames" / "mid.jpg")
    assert frame.is_file()
    assert frame.stat().st_size > 0
    # 编码回 data URL 可读（覆盖抽帧 → 内联的完整链路）
    assert cg.encode_image_data_url(frame).startswith("data:image/jpeg;base64,")


# ---------------------------------------------------------------------------
# 限流
# ---------------------------------------------------------------------------


def test_rate_limiter_enforces_interval() -> None:
    limiter = cg.RateLimiter(20.0)  # 最小间隔 0.05s
    start = time.monotonic()
    limiter.acquire()
    limiter.acquire()
    assert time.monotonic() - start >= 0.04


def test_rate_limiter_disabled_is_immediate() -> None:
    limiter = cg.RateLimiter(None)
    start = time.monotonic()
    for _ in range(3):
        limiter.acquire()
    assert time.monotonic() - start < 0.1


# ---------------------------------------------------------------------------
# 后端（Mock openai.OpenAI）
# ---------------------------------------------------------------------------


class _StubCompletions:
    def __init__(self, effects: list[Any]) -> None:
        self._effects = list(effects)
        self.calls: list[dict[str, Any]] = []

    def create(self, **kwargs: Any) -> Any:
        self.calls.append(kwargs)
        effect = self._effects.pop(0)
        if isinstance(effect, Exception):
            raise effect
        return effect


class _StubClient:
    def __init__(self, effects: list[Any]) -> None:
        self.completions = _StubCompletions(effects)
        self.chat = types.SimpleNamespace(completions=self.completions)


def _chat_response(content: str) -> Any:
    message = types.SimpleNamespace(content=content)
    return types.SimpleNamespace(choices=[types.SimpleNamespace(message=message)])


def _http_request() -> httpx.Request:
    return httpx.Request("POST", "https://api.deepseek.com/chat/completions")


@pytest.fixture
def backend(default_cfg: DictConfig) -> cg.DeepSeekBackend:
    return cg.DeepSeekBackend(default_cfg)


def test_complete_disables_thinking_and_keeps_temperature(
    monkeypatch: pytest.MonkeyPatch, backend: cg.DeepSeekBackend
) -> None:
    monkeypatch.setenv("DEEPSEEK_API_KEY", "sk-test")
    client = _StubClient([_chat_response('{"ok": 1}')])
    monkeypatch.setattr(openai, "OpenAI", lambda **_: client)

    result = backend.complete(
        [{"role": "user", "content": "x"}],
        max_tokens=128,
        temperature=0.0,
        thinking=False,
        reasoning_effort=None,
    )

    assert result == '{"ok": 1}'
    kwargs = client.completions.calls[0]
    assert kwargs["model"] == "deepseek-flash"
    assert kwargs["extra_body"] == {"thinking": {"type": "disabled"}}
    assert kwargs["temperature"] == 0.0
    assert "reasoning_effort" not in kwargs


def test_complete_enables_thinking_and_drops_temperature(
    monkeypatch: pytest.MonkeyPatch, backend: cg.DeepSeekBackend
) -> None:
    monkeypatch.setenv("DEEPSEEK_API_KEY", "sk-test")
    client = _StubClient([_chat_response('{"ok": 1}')])
    monkeypatch.setattr(openai, "OpenAI", lambda **_: client)

    backend.complete(
        [{"role": "user", "content": "x"}],
        max_tokens=2048,
        temperature=0.0,
        thinking=True,
        reasoning_effort="high",
    )

    kwargs = client.completions.calls[0]
    assert kwargs["extra_body"] == {"thinking": {"type": "enabled"}}
    assert kwargs["reasoning_effort"] == "high"
    # 思考模式不支持 temperature
    assert "temperature" not in kwargs


def test_complete_requires_api_key(
    monkeypatch: pytest.MonkeyPatch, backend: cg.DeepSeekBackend
) -> None:
    monkeypatch.delenv("DEEPSEEK_API_KEY", raising=False)
    with pytest.raises(ValueError, match="DEEPSEEK_API_KEY"):
        backend.complete(
            [{"role": "user", "content": "x"}],
            max_tokens=16,
            temperature=None,
            thinking=False,
            reasoning_effort=None,
        )


def test_call_with_retry_recovers_from_rate_limit(
    monkeypatch: pytest.MonkeyPatch, backend: cg.DeepSeekBackend
) -> None:
    monkeypatch.setattr(cg.time, "sleep", lambda *_: None)
    error = openai.RateLimitError(
        "429", response=httpx.Response(429, request=_http_request()), body=None
    )
    client = _StubClient([error, _chat_response("ok")])

    result = backend._call_with_retry(client, {"model": "deepseek-flash"})

    assert result.choices[0].message.content == "ok"
    assert len(client.completions.calls) == 2


def test_call_with_retry_strips_thinking_on_bad_request(
    monkeypatch: pytest.MonkeyPatch, backend: cg.DeepSeekBackend
) -> None:
    monkeypatch.setattr(cg.time, "sleep", lambda *_: None)
    error = openai.BadRequestError(
        "unknown field: thinking",
        response=httpx.Response(400, request=_http_request()),
        body=None,
    )
    client = _StubClient([error, _chat_response("ok")])
    kwargs: dict[str, Any] = {
        "model": "deepseek-flash",
        "extra_body": {"thinking": {"type": "enabled"}},
        "reasoning_effort": "high",
    }

    result = backend._call_with_retry(client, kwargs)

    assert result.choices[0].message.content == "ok"
    second = client.completions.calls[1]
    assert second["extra_body"] == {}
    assert "reasoning_effort" not in second


def test_call_with_retry_raises_after_exhaustion(
    monkeypatch: pytest.MonkeyPatch, backend: cg.DeepSeekBackend
) -> None:
    monkeypatch.setattr(cg.time, "sleep", lambda *_: None)
    errors: list[Any] = [
        openai.APIConnectionError(request=_http_request())
        for _ in range(backend._max_retries + 1)
    ]
    client = _StubClient(errors)

    with pytest.raises(RuntimeError, match="API 调用失败"):
        backend._call_with_retry(client, {"model": "deepseek-flash"})


def test_call_with_retry_reraises_non_thinking_bad_request(
    monkeypatch: pytest.MonkeyPatch, backend: cg.DeepSeekBackend
) -> None:
    monkeypatch.setattr(cg.time, "sleep", lambda *_: None)
    error = openai.BadRequestError(
        "invalid messages",
        response=httpx.Response(400, request=_http_request()),
        body=None,
    )
    client = _StubClient([error])

    with pytest.raises(openai.BadRequestError):
        backend._call_with_retry(client, {"model": "deepseek-flash"})
    assert len(client.completions.calls) == 1


# ---------------------------------------------------------------------------
# CLI（子进程，端到端）
# ---------------------------------------------------------------------------


def _run_cli(args: list[str], *, cwd: Path) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-m", "src.data.context_generate", *args],
        cwd=cwd,
        capture_output=True,
        text=True,
        timeout=120,
    )


def test_cli_scan_dry_run(tmp_path: Path) -> None:
    make_family(tmp_path, "cs2_video_0001", ["一", "二"])
    repo_root = Path(__file__).resolve().parents[1]

    proc = _run_cli(
        ["scan", "--raw-root", str(tmp_path), "--limit", "1"], cwd=repo_root
    )

    assert proc.returncode == 0, proc.stderr
    assert "cs2_video_0001" in proc.stdout


def test_cli_classify_dry_run_writes_nothing(tmp_path: Path) -> None:
    raw_root = tmp_path / "raw"
    raw_root.mkdir()
    make_family(raw_root, "cs2_video_0001", ["一", "二"])
    out_root = tmp_path / "out"
    repo_root = Path(__file__).resolve().parents[1]

    proc = _run_cli(
        [
            "classify",
            "--dry-run",
            "--raw-root",
            str(raw_root),
            "--out-root",
            str(out_root),
        ],
        cwd=repo_root,
    )

    assert proc.returncode == 0, proc.stderr
    assert not out_root.exists()


def test_cli_missing_config_exits_nonzero(tmp_path: Path) -> None:
    repo_root = Path(__file__).resolve().parents[1]
    proc = _run_cli(
        ["scan", "--cfg", str(tmp_path / "nope.yaml"), "--raw-root", str(tmp_path)],
        cwd=repo_root,
    )
    assert proc.returncode == 1
    assert "配置文件不存在" in proc.stderr
