"""ACK-CONTRACT-201：自回归前向、生成与冻结 VQ-VAE 的接口契约审计。

证据边界：本文件使用 CPU、小型随机权重和离线文本编码器桩。它验证实现契约，
不证明任意真实 checkpoint 或全尺寸模型不存在其他错误。
"""

from __future__ import annotations

from contextlib import ExitStack
import hashlib
import json
import os
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Iterator
from unittest import mock

import pytest
import torch
from omegaconf import DictConfig, OmegaConf
from torch import nn

from src.models.model import BlendshapeGenerator
from src.models.vq_vae import VQVAE


ROOT = Path(__file__).resolve().parents[1]
REPORT_ENV_VAR = "AUTOREGRESSIVE_CONTRACT_REPORT"
SOURCE_PATHS = (
    "src/models/model.py",
    "src/models/fusion.py",
    "src/models/vq_vae.py",
    "src/models/audio_encoder.py",
    "src/models/text_encoder.py",
    "src/models/alignment.py",
    "tests/test_autoregressive_contract_audit.py",
)

BATCH = 2
D_MODEL = 16
N_HEADS = 2
N_LAYERS = 2
DIM_FF = 32
DROPOUT = 0.2
LATENT_DIM = 8
CODEBOOK_SIZE = 32
N_WORDS = 4
TEST_COMMAND = (
    f"{REPORT_ENV_VAR}=outputs/autoregressive_contract_round1 "
    ".venv/bin/python -m pytest "
    "tests/test_autoregressive_contract_audit.py -q -p no:cacheprovider"
)
DEFAULT_TEST_COMMAND = (
    ".venv/bin/python -m pytest "
    "tests/test_autoregressive_contract_audit.py -q -p no:cacheprovider"
)
EXPECTED_CHECKS = frozenset(
    {
        "prefix_consistency_len_3",
        "prefix_consistency_len_7",
        "prefix_consistency_len_10",
        "future_and_memory_padding_invariance",
        "generate_manual_and_full_decode",
        "train_eval_frozen_vqvae",
    }
)
EXPECTED_FAULTS = frozenset(
    {
        "missing_code_causal_mask",
        "missing_right_shift",
        "training_vqvae_ema_drift",
    }
)
RECORDS: dict[str, dict[str, dict[str, Any]]] = {
    "checks": {},
    "fault_injections": {},
}


class _FakeBert(nn.Module):
    """离线 BERT 桩：输出确定性的 (B, seq, 768) 隐状态。"""

    def __init__(self) -> None:
        super().__init__()
        self.bias = nn.Parameter(torch.zeros(768))

    def forward(self, **kwargs: object) -> SimpleNamespace:
        input_ids = kwargs["input_ids"]
        assert isinstance(input_ids, torch.Tensor)
        channel = torch.arange(768, dtype=torch.float32)
        hidden = torch.sin(
            input_ids[..., None].to(torch.float32) * (channel + 1.0) * 0.001
        )
        hidden[:, 0] += self.bias
        return SimpleNamespace(last_hidden_state=hidden)


class _FakeTokenizer:
    """离线 tokenizer 桩：固定 5 个 token，内容由文本字符决定。"""

    def __call__(
        self, text: str | list[str], **kwargs: object
    ) -> dict[str, torch.Tensor]:
        texts = [text] if isinstance(text, str) else list(text)
        rows = []
        for item in texts:
            char_sum = sum((index + 1) * ord(char) for index, char in enumerate(item))
            rows.append([1, len(item), char_sum % 997, 2, 0])
        return {
            "input_ids": torch.tensor(rows, dtype=torch.long),
            "attention_mask": torch.ones(len(rows), 5, dtype=torch.long),
        }


def _patch_offline_bert() -> ExitStack:
    """拦截预训练模型加载，避免任何下载。"""
    stack = ExitStack()
    stack.enter_context(
        mock.patch(
            "transformers.AutoModel.from_pretrained",
            return_value=_FakeBert().eval(),
        )
    )
    stack.enter_context(
        mock.patch(
            "transformers.AutoTokenizer.from_pretrained",
            return_value=_FakeTokenizer(),
        )
    )
    return stack


def _model_cfg() -> DictConfig:
    return OmegaConf.create(
        {
            "d_model": D_MODEL,
            "audio_encoder": {
                "model_name": "offline/whisper-stub",
                "sample_rate": 16000,
                "d_model": D_MODEL,
                "freeze": True,
                "device": "cpu",
                "dtype": "float32",
                "max_audio_duration": 30.0,
            },
            "text_encoder": {
                "model_name": "offline/bert-stub",
                "d_model": D_MODEL,
                "max_length": 16,
                "freeze": True,
                "device": "cpu",
                "dtype": "float32",
            },
            "alignment": {"d_model": D_MODEL},
            "fusion": {
                "d_model": D_MODEL,
                "n_layers": N_LAYERS,
                "n_heads": N_HEADS,
                "dim_ff": DIM_FF,
                "dropout": DROPOUT,
                "activation": "relu",
                "max_input_len": 64,
            },
        }
    )


def _vqvae_cfg() -> DictConfig:
    return OmegaConf.create(
        {
            "n_blendshape": 52,
            "latent_dim": LATENT_DIM,
            "codebook_size": CODEBOOK_SIZE,
            "commitment_cost": 0.25,
            "ema_decay": 0.99,
            "ema_epsilon": 1e-5,
            "activation": "gelu",
        }
    )


@pytest.fixture
def generator() -> Iterator[BlendshapeGenerator]:
    """构造真实 FusionTransformer/VQVAE，仅文本编码器加载离线桩。"""
    torch.manual_seed(201)
    with _patch_offline_bert():
        model = BlendshapeGenerator(_model_cfg(), VQVAE(_vqvae_cfg()))
        model.eval()
        yield model


def _inputs(
    code_len: int,
) -> tuple[torch.Tensor, list[str], torch.Tensor, torch.Tensor]:
    """构造不同码长、batch=2、含 memory padding 的确定性输入。"""
    t_feat = 5 * code_len  # round(0.6 * 5T) = 3T，避免三帧余数。
    audio = torch.randn(BATCH, t_feat, 1280)
    text = ["情感：平静。性格：沉稳。语境：审计。"] * BATCH
    offsets = torch.arange(N_WORDS, dtype=torch.float32)
    timestamps = torch.stack(
        [
            torch.stack([offsets * 0.3, offsets * 0.3 + 0.25], dim=-1),
            torch.stack([offsets * 0.35, offsets * 0.35 + 0.2], dim=-1),
        ]
    )
    codes = torch.randint(0, CODEBOOK_SIZE, (BATCH, code_len))
    memory_mask = torch.ones(BATCH, 1 + N_WORDS, dtype=torch.bool)
    memory_mask[:, 0] = False  # 文本嵌入始终有效。
    valid_words = (2, N_WORDS)
    for batch_index, count in enumerate(valid_words):
        memory_mask[batch_index, 1 : 1 + count] = False
    return audio, text, timestamps, codes


def _run_encoders(
    model: BlendshapeGenerator,
    audio: torch.Tensor,
    text: list[str],
    timestamps: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    audio_30fps = model.audio_encoder.forward(audio)
    text_emb = model.text_encoder.forward(text).to(dtype=audio_30fps.dtype)
    align_emb = model.alignment.forward(timestamps).to(dtype=audio_30fps.dtype)
    return audio_30fps, torch.cat([text_emb, align_emb], dim=1)


def _true_history_logit(
    model: BlendshapeGenerator,
    audio_30fps: torch.Tensor,
    memory: torch.Tensor,
    memory_mask: torch.Tensor,
    codes: torch.Tensor,
    prefix_len: int,
) -> torch.Tensor:
    """用前 prefix_len 个真值码独立调用真实 FusionTransformer。"""
    code_emb = model.code_proj(
        model.vqvae.quantizer.decode_from_codes(codes[:, :prefix_len])
    )
    start = model.start[None, None].expand(BATCH, 1, D_MODEL)
    code_input = torch.cat([start, code_emb[:, : prefix_len - 1]], dim=1)
    hidden = model.fusion(
        audio_30fps,
        code_input,
        memory,
        memory_key_padding_mask=memory_mask,
    )
    return model.code_head(hidden[:, -1])


def _prefix_consistency_max_diff(
    model: BlendshapeGenerator,
    audio: torch.Tensor,
    text: list[str],
    timestamps: torch.Tensor,
    codes: torch.Tensor,
    memory_mask: torch.Tensor,
) -> float:
    audio_30fps, memory = _run_encoders(model, audio, text, timestamps)
    full_logits = model(audio, text, timestamps, codes, memory_mask=memory_mask)[
        "logits"
    ]
    maximum = 0.0
    for prefix_len in range(1, codes.shape[1] + 1):
        prefix_logits = _true_history_logit(
            model,
            audio_30fps,
            memory,
            memory_mask,
            codes,
            prefix_len,
        )
        difference = (full_logits[:, prefix_len - 1] - prefix_logits).abs().max().item()
        maximum = max(maximum, difference)
    return maximum


def _future_perturbation_max_diff(
    model: BlendshapeGenerator,
    audio: torch.Tensor,
    text: list[str],
    timestamps: torch.Tensor,
    codes: torch.Tensor,
    memory_mask: torch.Tensor,
) -> float:
    perturbed = codes.clone()
    first_future = max(1, codes.shape[1] // 2)
    perturbed[:, first_future:] = (perturbed[:, first_future:] + 1) % CODEBOOK_SIZE
    clean = model(audio, text, timestamps, codes, memory_mask=memory_mask)["logits"]
    changed = model(audio, text, timestamps, perturbed, memory_mask=memory_mask)[
        "logits"
    ]
    return (clean[:, :first_future] - changed[:, :first_future]).abs().max().item()


def _padded_memory_max_diff(
    model: BlendshapeGenerator,
    audio: torch.Tensor,
    text: list[str],
    timestamps: torch.Tensor,
    codes: torch.Tensor,
    memory_mask: torch.Tensor,
) -> float:
    audio_30fps, memory = _run_encoders(model, audio, text, timestamps)
    changed_memory = memory.clone()
    changed_memory[memory_mask] = changed_memory[memory_mask] + 7.0
    code_emb = model.code_proj(model.vqvae.quantizer.decode_from_codes(codes))
    start = model.start[None, None].expand(codes.shape[0], 1, model.d_model)
    code_input = torch.cat([start, code_emb[:, :-1]], dim=1)

    def predict(memory_input: torch.Tensor, mask: torch.Tensor | None) -> torch.Tensor:
        hidden = model.fusion(
            audio_30fps, code_input, memory_input, memory_key_padding_mask=mask
        )
        return model.code_head(hidden[:, codes.shape[1] :])

    clean = predict(memory, memory_mask)
    changed = predict(changed_memory, memory_mask)
    # 敏感性对照：取消掩码后，同一扰动必须可见，避免探针恒真。
    assert (predict(memory, None) - predict(changed_memory, None)).abs().max() > 1e-4
    return (clean - changed).abs().max().item()


def _manual_generate_codes(
    model: BlendshapeGenerator,
    audio: torch.Tensor,
    text: list[str],
    timestamps: torch.Tensor,
    max_codes: int,
    memory_mask: torch.Tensor,
) -> torch.Tensor:
    """独立重写逐码 argmax 循环，不复用 generate_codes。"""
    audio_30fps, memory = _run_encoders(model, audio, text, timestamps)
    code_embs = torch.empty(BATCH, 0, D_MODEL)
    generated: list[torch.Tensor] = []
    for _ in range(max_codes):
        start = model.start[None, None].expand(BATCH, 1, D_MODEL)
        code_input = torch.cat([start, code_embs], dim=1)
        hidden = model.fusion(
            audio_30fps,
            code_input,
            memory,
            memory_key_padding_mask=memory_mask,
        )
        next_code = model.code_head(hidden[:, -1]).argmax(dim=-1)
        generated.append(next_code)
        next_emb = model.code_proj(
            model.vqvae.quantizer.decode_from_codes(next_code[:, None])
        )
        code_embs = torch.cat([code_embs, next_emb], dim=1)
    return torch.stack(generated, dim=1)


def _vqvae_snapshot(model: BlendshapeGenerator) -> dict[str, torch.Tensor]:
    return {
        name: tensor.detach().clone()
        for name, tensor in model.vqvae.state_dict().items()
    }


def _vqvae_state_equal(
    model: BlendshapeGenerator, snapshot: dict[str, torch.Tensor]
) -> bool:
    current = model.vqvae.state_dict()
    return tuple(current) == tuple(snapshot) and all(
        torch.equal(current[name], tensor) for name, tensor in snapshot.items()
    )


def _source_hashes() -> dict[str, str]:
    return {
        path: hashlib.sha256((ROOT / path).read_bytes()).hexdigest()
        for path in SOURCE_PATHS
    }


def _report_path() -> Path | None:
    """仅在显式 opt-in 时解析报告路径；默认测试不写 outputs。"""
    raw_path = os.environ.get(REPORT_ENV_VAR)
    if not raw_path:
        return None
    path = Path(raw_path)
    if not path.is_absolute():
        path = ROOT / path
    if path.suffix.lower() != ".json":
        path = path / "worker.json"
    return path


def _record(case: str, payload: dict[str, Any]) -> None:
    """在断言通过后收集结果；session 结束时统一写盘。"""
    section = "checks" if not case.startswith("fault:") else "fault_injections"
    key = case.removeprefix("fault:")
    RECORDS[section][key] = payload


def _write_report(path: Path, complete: bool) -> list[str]:
    """写统一报告；只有全部预期 case 齐备才允许 completed。"""
    missing = sorted(
        f"check:{key}" for key in EXPECTED_CHECKS - RECORDS["checks"].keys()
    ) + sorted(
        f"fault:{key}" for key in EXPECTED_FAULTS - RECORDS["fault_injections"].keys()
    )
    report = {
        "ack": "ACK-CONTRACT-201",
        "status": "completed" if complete else "incomplete",
        "scope": (
            "CPU eval contract audit with real BlendshapeGenerator, "
            "FusionTransformer and VQVAE; text/Whisper encoders are offline stubs"
        ),
        "hypotheses": [
            "full teacher-forcing logits match per-prefix true-history logits",
            "future codes and padded memory slots do not affect current logits",
            "generate matches an independent argmax loop and complete VQ-VAE decode",
            "train/eval switches leave the frozen VQ-VAE state unchanged",
        ],
        "model": {
            "d_model": D_MODEL,
            "fusion_layers": N_LAYERS,
            "fusion_heads": N_HEADS,
            "dim_ff": DIM_FF,
            "dropout": DROPOUT,
            "latent_dim": LATENT_DIM,
            "codebook_size": CODEBOOK_SIZE,
            "batch": BATCH,
            "memory_words": N_WORDS,
            "device": "cpu",
            "dtype": "float32",
        },
        "checks": RECORDS["checks"],
        "fault_injections": RECORDS["fault_injections"],
        "missing_cases": missing,
        "source_sha256": _source_hashes(),
        "commands": {
            "pytest_opt_in": TEST_COMMAND,
            "pytest_default_no_report": DEFAULT_TEST_COMMAND,
            "ruff_check": (
                ".venv/bin/ruff check tests/test_autoregressive_contract_audit.py"
            ),
            "ruff_format_check": (
                ".venv/bin/ruff format --check "
                "tests/test_autoregressive_contract_audit.py"
            ),
            "pyright": (
                ".venv/bin/pyright tests/test_autoregressive_contract_audit.py"
            ),
        },
        "quality_checks": {},
        "limitations": [
            "small random weights are not a real checkpoint",
            "offline text/Whisper encoder stubs replace pretrained encoders",
            "CPU float32 evidence does not prove the full model has no other bug",
        ],
        "result": {
            "all_expected_cases_present": complete,
            "all_observed_contract_checks_passed": True,
            "claims_full_model_correct": False,
        },
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return missing


@pytest.fixture(scope="session", autouse=True)
def _contract_report() -> Iterator[None]:
    """完整运行结束后统一写报告；子集 opt-in 运行不得标记 complete。"""
    RECORDS["checks"].clear()
    RECORDS["fault_injections"].clear()
    yield
    path = _report_path()
    if path is None:
        return
    missing = _write_report(path, complete=False)
    if missing:
        pytest.fail(f"契约审计报告缺少 case: {', '.join(missing)}")
    _write_report(path, complete=True)


def test_fault_missing_code_causal_mask_is_detected(
    generator: BlendshapeGenerator, monkeypatch: pytest.MonkeyPatch
) -> None:
    """红能力：去掉码块因果 mask 后，未来扰动检测器必须报错。"""
    audio, text, timestamps, codes = _inputs(7)
    memory_mask = torch.ones(BATCH, 1 + N_WORDS, dtype=torch.bool)
    memory_mask[:, 0] = False

    def allow_all(t_audio: int, t_code: int) -> torch.Tensor:
        return torch.zeros(t_audio + t_code, t_audio + t_code, dtype=torch.bool)

    monkeypatch.setattr(generator.fusion, "_build_block_mask", allow_all)
    with torch.inference_mode():
        detected_diff = _future_perturbation_max_diff(
            generator,
            audio,
            text,
            timestamps,
            codes,
            memory_mask,
        )
    assert detected_diff > 1e-4
    _record(
        "fault:missing_code_causal_mask",
        {"detected": True, "future_effect_max_abs": detected_diff},
    )


def test_fault_missing_right_shift_is_detected(
    generator: BlendshapeGenerator, monkeypatch: pytest.MonkeyPatch
) -> None:
    """红能力：训练前向不做右移时，逐前缀一致性检测器必须报错。"""
    audio, text, timestamps, codes = _inputs(7)
    memory_mask = torch.ones(BATCH, 1 + N_WORDS, dtype=torch.bool)
    memory_mask[:, 0] = False

    def no_shift_forward(
        audio_features_1280: torch.Tensor,
        texts: str | list[str],
        word_timestamps: torch.Tensor,
        target_codes: torch.Tensor,
        memory_mask: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        text_batch = [texts] if isinstance(texts, str) else list(texts)
        audio_30fps, memory = _run_encoders(
            generator, audio_features_1280, text_batch, word_timestamps
        )
        code_emb = generator.code_proj(
            generator.vqvae.quantizer.decode_from_codes(target_codes)
        )
        hidden = generator.fusion(
            audio_30fps,
            code_emb,
            memory,
            memory_key_padding_mask=memory_mask,
        )
        return {"logits": generator.code_head(hidden[:, target_codes.shape[1] :])}

    monkeypatch.setattr(generator, "forward", no_shift_forward)
    with torch.inference_mode():
        detected_diff = _prefix_consistency_max_diff(
            generator,
            audio,
            text,
            timestamps,
            codes,
            memory_mask,
        )
    assert detected_diff > 1e-4
    _record(
        "fault:missing_right_shift",
        {"detected": True, "prefix_consistency_max_abs": detected_diff},
    )


def test_fault_training_vqvae_drift_is_detected(
    generator: BlendshapeGenerator,
) -> None:
    """红能力：若 VQ-VAE 实际进入训练并执行 EMA，其状态比较器必须报错。"""
    baseline = _vqvae_snapshot(generator)
    generator.vqvae.train()
    blendshape = torch.rand(BATCH, 30, 52)
    with torch.inference_mode():
        generator.vqvae(blendshape)
    detected = not _vqvae_state_equal(generator, baseline)
    assert generator.vqvae.training is True
    assert detected
    _record(
        "fault:training_vqvae_ema_drift",
        {"detected": True, "state_changed": detected},
    )


@pytest.mark.parametrize("code_len", [3, 7, 10])
def test_full_logits_match_each_true_history_prefix(
    generator: BlendshapeGenerator, code_len: int
) -> None:
    """完整 TF logits 的每个位置等于真历史前缀独立前向的末位置。"""
    audio, text, timestamps, codes = _inputs(code_len)
    memory_mask = torch.ones(BATCH, 1 + N_WORDS, dtype=torch.bool)
    memory_mask[:, 0] = False
    memory_mask[0, 3:] = True
    with torch.inference_mode():
        maximum = _prefix_consistency_max_diff(
            generator,
            audio,
            text,
            timestamps,
            codes,
            memory_mask,
        )
    assert maximum <= 2e-6
    _record(
        f"prefix_consistency_len_{code_len}",
        {
            "passed": True,
            "code_len": code_len,
            "batch": BATCH,
            "max_abs_diff": maximum,
            "tolerance": 2e-6,
        },
    )


def test_future_and_padded_memory_do_not_affect_current_logits(
    generator: BlendshapeGenerator,
) -> None:
    """未来码和已 mask 的 memory padding 槽位不得改变当前预测。"""
    audio, text, timestamps, codes = _inputs(8)
    memory_mask = torch.ones(BATCH, 1 + N_WORDS, dtype=torch.bool)
    memory_mask[:, 0] = False
    memory_mask[0, 3:] = True
    with torch.inference_mode():
        future_diff = _future_perturbation_max_diff(
            generator,
            audio,
            text,
            timestamps,
            codes,
            memory_mask,
        )
        padding_diff = _padded_memory_max_diff(
            generator,
            audio,
            text,
            timestamps,
            codes,
            memory_mask,
        )
    assert future_diff == 0.0
    assert padding_diff == 0.0
    _record(
        "future_and_memory_padding_invariance",
        {
            "passed": True,
            "code_len": codes.shape[1],
            "batch": BATCH,
            "future_effect_max_abs": future_diff,
            "padded_memory_effect_max_abs": padding_diff,
        },
    )


def test_generate_matches_manual_argmax_and_complete_vqvae_decode(
    generator: BlendshapeGenerator,
) -> None:
    """generate 必须等于独立手工循环，并经过完整 VQ-VAE 解码。"""
    audio, text, timestamps, _ = _inputs(6)
    memory_mask = torch.ones(BATCH, 1 + N_WORDS, dtype=torch.bool)
    memory_mask[:, 0] = False
    memory_mask[0, 3:] = True
    max_codes = 4
    with torch.inference_mode():
        generated_codes = generator.generate_codes(
            audio,
            text,
            timestamps,
            max_codes,
            memory_mask,
        )
        manual_codes = _manual_generate_codes(
            generator,
            audio,
            text,
            timestamps,
            max_codes,
            memory_mask,
        )
        generated_blendshape = generator.generate(
            audio,
            text,
            timestamps,
            max_codes,
            memory_mask,
        )
        repeated_blendshape = generator.generate(
            audio,
            text,
            timestamps,
            max_codes,
            memory_mask,
        )
        manual_blendshape = generator.vqvae.decode_from_codes(manual_codes)
    assert torch.equal(generated_codes, manual_codes)
    assert torch.equal(generated_blendshape, manual_blendshape)
    assert torch.equal(generated_blendshape, repeated_blendshape)
    assert generated_blendshape.shape == (BATCH, 3 * max_codes, 52)
    _record(
        "generate_manual_and_full_decode",
        {
            "passed": True,
            "max_codes": max_codes,
            "codes_equal": True,
            "full_decode_equal": True,
            "repeated_generate_equal": True,
            "blendshape_shape": list(generated_blendshape.shape),
        },
    )


def test_train_eval_switches_leave_frozen_vqvae_unchanged(
    generator: BlendshapeGenerator,
) -> None:
    """VQ-VAE 始终 eval、无参数梯度且 train 模式 dropout 随机差不算漂移。"""
    audio, text, timestamps, codes = _inputs(5)
    memory_mask = torch.ones(BATCH, 1 + N_WORDS, dtype=torch.bool)
    memory_mask[:, 0] = False
    memory_mask[0, 3:] = True
    baseline = _vqvae_snapshot(generator)
    assert not generator.vqvae.training
    assert all(
        not parameter.requires_grad for parameter in generator.vqvae.parameters()
    )

    with torch.inference_mode():
        eval_first = generator(audio, text, timestamps, codes, memory_mask=memory_mask)[
            "logits"
        ]
        eval_second = generator(
            audio, text, timestamps, codes, memory_mask=memory_mask
        )["logits"]
    assert torch.equal(eval_first, eval_second)

    generator.train()
    assert generator.training
    assert not generator.vqvae.training
    with torch.inference_mode():
        train_first = generator(
            audio, text, timestamps, codes, memory_mask=memory_mask
        )["logits"]
        train_second = generator(
            audio, text, timestamps, codes, memory_mask=memory_mask
        )["logits"]
    dropout_random_difference = not torch.equal(train_first, train_second)
    assert dropout_random_difference
    assert _vqvae_state_equal(generator, baseline)

    generator.eval()
    assert not generator.vqvae.training
    with torch.inference_mode():
        eval_repeated = generator(
            audio, text, timestamps, codes, memory_mask=memory_mask
        )["logits"]
    assert torch.equal(eval_first, eval_repeated)
    assert _vqvae_state_equal(generator, baseline)
    _record(
        "train_eval_frozen_vqvae",
        {
            "passed": True,
            "vqvae_eval_in_train": True,
            "parameters_requires_grad": False,
            "state_unchanged": True,
            "dropout_random_difference_in_train": dropout_random_difference,
            "dropout_difference_classification": (
                "expected stochasticity; not a VQ-VAE drift bug"
            ),
        },
    )
