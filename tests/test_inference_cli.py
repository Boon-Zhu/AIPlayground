"""推理 CLI 测试（第五批 I-10/I-11）：infer / batch / serve 三个子命令。

策略：monkeypatch ``cli._build_engine`` 用桩引擎替换真实模型，只测参数解析、
响应契约、退出码与常驻循环的容错。
"""

from __future__ import annotations

import io
import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from omegaconf import OmegaConf

from src.inference import api, cli
from src.inference.api import InferenceRequest, InferenceResult


class _StubEngine:
    """桩引擎：不加载模型，按请求返回固定形状结果。"""

    def __init__(self, output_dir: Path, fail_marker: str | None = None) -> None:
        self.output_dir = output_dir
        self.fail_marker = fail_marker
        self.requests: list[InferenceRequest] = []

    def default_output_path(self, request: InferenceRequest) -> Path:
        return self.output_dir / f"{Path(request.audio).stem}.npy"

    def infer(
        self,
        request: InferenceRequest,
        *,
        output: str | Path | None = None,
        output_format: str | None = None,
        plot: str | Path | None = None,
    ) -> InferenceResult:
        if self.fail_marker and self.fail_marker in request.current_line:
            raise ValueError("桩失败")
        self.requests.append(request)
        blendshape = np.full((30, 52), 0.5, dtype=np.float32)
        output_path = None
        if output is not None:
            output_path = str(
                api.write_blendshape(blendshape, output, output_format or "npy")
            )
        return InferenceResult(
            blendshape=blendshape,
            fps=30,
            duration_s=1.0,
            codes=np.zeros(10, dtype=np.int64),
            output_path=output_path,
            timings_ms={"total_ms": 1.0},
        )


@pytest.fixture(autouse=True)
def _reset_engine_holder() -> None:
    cli._HOLDER.reset()


def _install_stub_engine(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, fail_marker: str | None = None
) -> _StubEngine:
    stub = _StubEngine(tmp_path, fail_marker=fail_marker)
    monkeypatch.setattr(cli, "_build_engine", lambda args: stub)
    return stub


# ---------------------------------------------------------------------------
# infer
# ---------------------------------------------------------------------------


def test_infer_prints_response_and_writes_output(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    _install_stub_engine(monkeypatch, tmp_path)
    out = tmp_path / "result.npy"
    code = cli.main(["infer", "--audio", "a.wav", "--text", "你好", "--out", str(out)])
    assert code == 0
    response = json.loads(capsys.readouterr().out)
    assert response["status"] == "ok"
    assert response["shape"] == [30, 52]
    assert out.is_file()


def test_infer_requires_text(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _install_stub_engine(monkeypatch, tmp_path)
    with pytest.raises(SystemExit) as exc:
        cli.main(["infer", "--audio", "a.wav"])
    assert exc.value.code == 2


def test_infer_error_returns_exit_code_1(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    _install_stub_engine(monkeypatch, tmp_path, fail_marker="bad")
    code = cli.main(["infer", "--audio", "a.wav", "--text", "bad case"])
    assert code == 1
    response = json.loads(capsys.readouterr().out)
    assert response["status"] == "error"
    assert response["error_code"] == "invalid_request"


def test_infer_accepts_summary_file_and_inline_overview(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    stub = _install_stub_engine(monkeypatch, tmp_path)
    summary_path = tmp_path / "summary.json"
    summary_path.write_text(
        json.dumps({"emotion": "平静", "traits": ["稳重"], "context": "问候"}),
        encoding="utf-8",
    )
    code = cli.main(
        [
            "infer",
            "--audio",
            "a.wav",
            "--text",
            "你好",
            "--summary",
            str(summary_path),
            "--character-overview",
            '{"name": "甲"}',
        ]
    )
    assert code == 0
    assert stub.requests[0].summary == {
        "emotion": "平静",
        "traits": ["稳重"],
        "context": "问候",
    }
    assert stub.requests[0].character_overview == {"name": "甲"}


# ---------------------------------------------------------------------------
# batch
# ---------------------------------------------------------------------------


def test_batch_writes_responses_jsonl(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _install_stub_engine(monkeypatch, tmp_path)
    requests_path = tmp_path / "requests.jsonl"
    lines = [
        json.dumps({"audio": "a.wav", "current_line": "你好"}),
        "not json",
        json.dumps({"audio": "b.wav", "current_line": "再见"}),
    ]
    requests_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    responses_path = tmp_path / "responses.jsonl"

    code = cli.main(
        [
            "batch",
            "--requests",
            str(requests_path),
            "--responses",
            str(responses_path),
        ]
    )
    assert code == 1  # 有一行失败
    responses = [
        json.loads(line)
        for line in responses_path.read_text(encoding="utf-8").splitlines()
    ]
    assert [r["status"] for r in responses] == ["ok", "error", "ok"]


def test_batch_missing_requests_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    _install_stub_engine(monkeypatch, tmp_path)
    code = cli.main(["batch", "--requests", str(tmp_path / "nope.jsonl")])
    assert code == 1
    response = json.loads(capsys.readouterr().out)
    assert response["error_code"] == "audio_not_found"


# ---------------------------------------------------------------------------
# serve
# ---------------------------------------------------------------------------


def test_serve_handles_ok_error_and_non_json(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    _install_stub_engine(monkeypatch, tmp_path, fail_marker="bad")
    stream = io.StringIO(
        json.dumps({"audio": "a.wav", "current_line": "你好"})
        + "\n"
        + "not json\n"
        + json.dumps({"audio": "b.wav", "current_line": "bad"})
        + "\n"
    )
    monkeypatch.setattr("sys.stdin", stream)

    code = cli.main(["serve"])
    assert code == 0
    responses = [
        json.loads(line)
        for line in capsys.readouterr().out.splitlines()
        if line.strip()
    ]
    assert [r["status"] for r in responses] == ["ok", "error", "error"]


def test_serve_survives_engine_build_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    def _boom(args: Any) -> Any:
        raise RuntimeError("CUDA 不可用")

    monkeypatch.setattr(cli, "_build_engine", _boom)
    stream = io.StringIO(json.dumps({"audio": "a.wav", "current_line": "你好"}) + "\n")
    monkeypatch.setattr("sys.stdin", stream)

    code = cli.main(["serve", "--quiet"])
    assert code == 0
    response = json.loads(capsys.readouterr().out.splitlines()[0])
    assert response["status"] == "error"
    assert response["error_code"] == "runtime_error"


def test_serve_skips_blank_lines(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    _install_stub_engine(monkeypatch, tmp_path)
    monkeypatch.setattr("sys.stdin", io.StringIO("\n   \n"))
    assert cli.main(["serve"]) == 0
    assert capsys.readouterr().out == ""


# ---------------------------------------------------------------------------
# CLI 覆盖 → 配置
# ---------------------------------------------------------------------------


def test_build_engine_applies_cli_overrides(monkeypatch: pytest.MonkeyPatch) -> None:
    cfg = OmegaConf.create(
        {
            "pipeline": {
                "inference": {
                    "output_dir": "default_out",
                    "output_format": "npy",
                    "smoothing": {"enabled": True, "window_length": 9, "polyorder": 2},
                    "separate_vocals": {"enabled": False, "model": "htdemucs"},
                }
            }
        }
    )
    captured: dict[str, Any] = {}

    monkeypatch.setattr(cli, "load_config", lambda path: cfg)

    class _FakeEngine:
        def __init__(self, cfg: Any, **kwargs: Any) -> None:
            captured["cfg"] = cfg
            captured["kwargs"] = kwargs

    monkeypatch.setattr(cli, "BlendshapeInference", _FakeEngine)

    args = cli.build_parser().parse_args(
        [
            "infer",
            "--audio",
            "a.wav",
            "--text",
            "你好",
            "--no-smooth",
            "--window-length",
            "5",
            "--polyorder",
            "3",
            "--separate-vocals",
            "--output-dir",
            "out",
            "--format",
            "bin",
            "--device",
            "cpu",
            "--dtype",
            "float32",
            "--weights-dir",
            "w",
        ]
    )
    cli._build_engine(args)

    inf = captured["cfg"].pipeline.inference
    assert inf.smoothing.enabled is False
    assert inf.smoothing.window_length == 5
    assert inf.smoothing.polyorder == 3
    assert inf.separate_vocals.enabled is True
    assert inf.output_dir == "out"
    assert inf.output_format == "bin"
    assert captured["kwargs"] == {
        "device": "cpu",
        "dtype": "float32",
        "weights_dir": "w",
    }
