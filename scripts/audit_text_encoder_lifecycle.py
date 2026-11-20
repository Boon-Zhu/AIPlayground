"""ACK-BERT-FIX-401：冻结 BERT 的懒加载模式与 resume 生命周期回归审计。

本脚本只使用 CPU：
  - 生命周期与恢复差分使用 transformers 的真实 ``BertModel`` 实现、小型随机权重、
    离线确定性 tokenizer 和真实 ``BlendshapeGenerator`` 父模型；
  - 生产证据只读解析既有日志与 checkpoint，并与本地 bert-base-chinese 缓存逐张量核对。

不启动训练入口，不写旧产物、生产权重或 HF 缓存。正式运行必须使用全新 root。
"""

from __future__ import annotations

import gc
import hashlib
import json
import os
import platform
import random
import sys
import tempfile
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator
from unittest import mock

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

import hydra
import numpy as np
import torch
import torch.nn.functional as F
import transformers
from omegaconf import DictConfig, OmegaConf
from transformers import AutoModel, BertConfig, BertModel

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.models.model import BlendshapeGenerator
from src.models.vq_vae import VQVAE


ACK = "ACK-BERT-FIX-401"
D_MODEL = 16
CODEBOOK_SIZE = 8
LATENT_DIM = 8
INPUT_TEXT = "情感：平静。性格：沉稳。语境：审计"


class DeterministicTokenizer:
    """离线 tokenizer 桩，保证真实 BertModel 收到稳定且合法的 token。"""

    def __call__(
        self,
        text: str | list[str],
        **_: object,
    ) -> dict[str, torch.Tensor]:
        texts = [text] if isinstance(text, str) else list(text)
        input_ids = torch.tensor(
            [[1, 2, 3, 4, 2, 0][:6] for _ in texts], dtype=torch.long
        )
        attention_mask = torch.tensor(
            [[1, 1, 1, 1, 1, 0] for _ in texts], dtype=torch.long
        )
        return {"input_ids": input_ids, "attention_mask": attention_mask}


def _snapshot_rng_state() -> tuple[torch.Tensor, tuple[Any, ...], Any]:
    """保存 Python、NumPy 与 Torch CPU RNG 状态。"""
    return (
        torch.random.get_rng_state().clone(),
        random.getstate(),
        np.random.get_state(),
    )


def _restore_rng_state(
    state: tuple[torch.Tensor, tuple[Any, ...], Any],
) -> None:
    """恢复 Python、NumPy 与 Torch CPU RNG 状态。"""
    torch_state, python_state, numpy_state = state
    torch.random.set_rng_state(torch_state)
    random.setstate(python_state)
    np.random.set_state(numpy_state)


@contextmanager
def preserved_rng_state() -> Iterator[None]:
    """隔离一段可能消费随机源的调用，例如 HF 模型构造。"""
    state = _snapshot_rng_state()
    try:
        yield
    finally:
        _restore_rng_state(state)


@contextmanager
def seeded_rng(seed: int) -> Iterator[None]:
    """用同一 seed 运行一次前向，结束后恢复调用方 RNG。"""
    state = _snapshot_rng_state()
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    try:
        yield
    finally:
        _restore_rng_state(state)


def _small_bert_config() -> BertConfig:
    """真实 BertModel 的小型配置；hidden_size=768 以满足文本投影契约。"""
    return BertConfig(
        vocab_size=32,
        hidden_size=768,
        num_hidden_layers=2,
        num_attention_heads=8,
        intermediate_size=256,
        hidden_dropout_prob=0.5,
        attention_probs_dropout_prob=0.5,
        max_position_embeddings=32,
        type_vocab_size=2,
    )


def new_small_bert(seed: int = 302) -> BertModel:
    """构造权重可重复的真实小型 BertModel。"""
    torch.manual_seed(seed)
    return BertModel(_small_bert_config())


@contextmanager
def patch_offline_bert(
    load_counter: list[int] | None = None,
) -> Iterator[None]:
    """通过临时本地 save/load 真实加载；隔离 loader 随机初始化副作用。"""
    calls = load_counter if load_counter is not None else []
    local_from_pretrained = AutoModel.from_pretrained
    with tempfile.TemporaryDirectory(prefix="offline_bert_") as temp_dir:
        with torch.random.fork_rng(devices=[]):
            template_bert = new_small_bert()
            template_bert.save_pretrained(temp_dir)

        def _load(*_: object, **__: object) -> BertModel:
            calls.append(1)
            with preserved_rng_state():
                loaded = local_from_pretrained(temp_dir, local_files_only=True)
            if not isinstance(loaded, BertModel):
                raise TypeError(f"预期 BertModel，实际 {type(loaded).__name__}")
            return loaded

        with mock.patch("transformers.AutoModel.from_pretrained", side_effect=_load):
            with mock.patch(
                "transformers.AutoTokenizer.from_pretrained",
                return_value=DeterministicTokenizer(),
            ):
                yield


def probe_loader_default_mode(work_dir: Path) -> dict[str, bool]:
    """验证真实本地 from_pretrained 返回的初始 train/eval 模式。"""
    with preserved_rng_state():
        source = new_small_bert().train()
        work_dir.mkdir(parents=True, exist_ok=True)
        source.save_pretrained(work_dir)
        loaded = AutoModel.from_pretrained(work_dir, local_files_only=True)
    return {
        "saved_model_training": bool(source.training),
        "loaded_model_training": bool(loaded.training),
        "loaded_model_eval": not loaded.training,
    }


def build_model_cfg(*, fusion_dropout: float = 0.25) -> DictConfig:
    """构造真实父模型所需的 CPU 小型配置。"""
    return OmegaConf.create(
        {
            "d_model": D_MODEL,
            "n_blendshape": 52,
            "latent_dim": LATENT_DIM,
            "codebook_size": CODEBOOK_SIZE,
            "commitment_cost": 0.25,
            "ema_decay": 0.99,
            "ema_epsilon": 1e-5,
            "activation": "gelu",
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
                "model_name": "offline/bert-small",
                "d_model": D_MODEL,
                "max_length": 32,
                "freeze": True,
                "device": "cpu",
                "dtype": "float32",
            },
            "alignment": {"d_model": D_MODEL},
            "fusion": {
                "d_model": D_MODEL,
                "n_layers": 1,
                "n_heads": 4,
                "dim_ff": 32,
                "dropout": fusion_dropout,
                "activation": "relu",
                "max_input_len": 32,
            },
        }
    )


def new_parent_model(
    seed: int = 302,
    *,
    fusion_dropout: float = 0.25,
) -> BlendshapeGenerator:
    """构造真实 BlendshapeGenerator；BERT 构造时保持未物化。"""
    torch.manual_seed(seed)
    cfg = build_model_cfg(fusion_dropout=fusion_dropout)
    return BlendshapeGenerator(cfg, VQVAE(cfg))


def make_batch(seed: int = 701) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """构造满足真实父模型长度契约的合成输入。"""
    generator = torch.Generator().manual_seed(seed)
    audio_features = torch.randn(1, 5, 1280, generator=generator)
    timestamps = torch.tensor([[[0.1, 0.2], [0.3, 0.5]]])
    codes = torch.tensor([[1]])
    return audio_features, timestamps, codes


def forward_logits(
    model: BlendshapeGenerator,
    *,
    seed: int,
    grad: bool = False,
) -> torch.Tensor:
    """固定 Python/NumPy/Torch RNG 后调用真实父模型 forward。"""
    audio, timestamps, codes = make_batch()
    context = torch.enable_grad() if grad else torch.no_grad()
    with seeded_rng(seed):
        with context:
            logits = model(audio, INPUT_TEXT, timestamps, codes)["logits"]
    return logits


def max_abs_diff(left: torch.Tensor, right: torch.Tensor) -> float:
    """两个同形张量的最大绝对差。"""
    return float((left.detach() - right.detach()).abs().max())


def tensor_sha256(tensor: torch.Tensor) -> str:
    """对连续 CPU 张量内容计算稳定 SHA256。"""
    payload = tensor.detach().cpu().contiguous().numpy().tobytes()
    return hashlib.sha256(payload).hexdigest()


def _bert_mode(model: BlendshapeGenerator) -> bool | None:
    bert = model.text_encoder._bert  # pyright: ignore[reportPrivateUsage]
    return None if bert is None else bool(bert.training)


def mode_snapshot(model: BlendshapeGenerator) -> dict[str, Any]:
    """记录父模型及关键子模块当前 mode。"""
    bert = model.text_encoder._bert  # pyright: ignore[reportPrivateUsage]
    bert_params = [] if bert is None else list(bert.parameters())
    return {
        "loaded": bert is not None,
        "parent_training": bool(model.training),
        "text_encoder_training": bool(model.text_encoder.training),
        "bert_training": _bert_mode(model),
        "fusion_training": bool(model.fusion.training),
        "vqvae_training": bool(model.vqvae.training),
        "bert_parameter_count": len(bert_params),
        "bert_requires_grad_false": sum(
            not parameter.requires_grad for parameter in bert_params
        ),
        "projection_requires_grad": bool(model.text_encoder.proj.weight.requires_grad),
    }


def lifecycle_observations() -> dict[str, Any]:
    """覆盖构造、首次 train 前向、evaluate、后续 train 与加载时序。"""
    load_counter: list[int] = []
    with patch_offline_bert(load_counter):
        model = new_parent_model()
        before = mode_snapshot(model)
        model.train()
        first_train = forward_logits(model, seed=1001)
        load_count_after_first_forward = len(load_counter)
        after_first_train = mode_snapshot(model)
        model.eval()
        first_eval = forward_logits(model, seed=1001)
        second_eval = forward_logits(model, seed=1001)
        after_eval = mode_snapshot(model)
        model.train()
        next_train_a = forward_logits(model, seed=1001)
        next_train_b = forward_logits(model, seed=1001)
        after_next_train = mode_snapshot(model)

        late = new_parent_model(seed=901)
        preloaded = new_parent_model(seed=901)
        preloaded._materialize_frozen_encoders()  # pyright: ignore[reportPrivateUsage]
        preloaded.load_state_dict(late.state_dict(), strict=False)
        late.train()
        preloaded.train()
        late_out = forward_logits(late, seed=1401)
        preloaded_out = forward_logits(preloaded, seed=1401)

        preloaded_bert = preloaded.text_encoder._bert  # pyright: ignore
        assert preloaded_bert is not None
        preloaded_bert.eval()
        forced_eval_out = forward_logits(preloaded, seed=1401)

    return {
        "load_count_after_first_forward": load_count_after_first_forward,
        "before_load": before,
        "after_first_train_forward": after_first_train,
        "after_evaluate": after_eval,
        "after_subsequent_train": after_next_train,
        "eval_same_input_max_diff": max_abs_diff(first_eval, second_eval),
        "train_same_seed_repeat_max_diff": max_abs_diff(next_train_a, next_train_b),
        "first_train_vs_eval_max_diff": max_abs_diff(first_train, first_eval),
        "first_train_vs_subsequent_train_max_diff": max_abs_diff(
            first_train, next_train_a
        ),
        "preloaded_train_vs_first_lazy_train_max_diff": max_abs_diff(
            preloaded_out, late_out
        ),
        "forced_bert_eval_vs_preloaded_train_max_diff": max_abs_diff(
            forced_eval_out, preloaded_out
        ),
    }


def normal_eval_equivalence() -> dict[str, Any]:
    """比较正常 eval 推理在懒加载与预物化路径上的同权重输出。"""
    with patch_offline_bert():
        lazy = new_parent_model(seed=4401)
        preloaded = new_parent_model(seed=4401)
        preloaded._materialize_frozen_encoders()  # pyright: ignore[reportPrivateUsage]
        preloaded.load_state_dict(lazy.state_dict(), strict=False)

        lazy.eval()
        preloaded.eval()
        lazy_logits = forward_logits(lazy, seed=4402)
        preloaded_logits = forward_logits(preloaded, seed=4402)
        lazy_snapshot = mode_snapshot(lazy)
        preloaded_snapshot = mode_snapshot(preloaded)

    lazy_sha256 = tensor_sha256(lazy_logits)
    preloaded_sha256 = tensor_sha256(preloaded_logits)
    max_diff = max_abs_diff(lazy_logits, preloaded_logits)
    return {
        "lazy_bert_training": lazy_snapshot["bert_training"],
        "preloaded_bert_training": preloaded_snapshot["bert_training"],
        "lazy_output_sha256": lazy_sha256,
        "preloaded_output_sha256": preloaded_sha256,
        "max_abs_diff": max_diff,
        "outputs_equal": lazy_sha256 == preloaded_sha256 and max_diff == 0.0,
    }


def dropout_source_isolation() -> dict[str, Any]:
    """分别隔离真实 BERT dropout 与 Fusion dropout。"""
    with patch_offline_bert():
        model = new_parent_model(fusion_dropout=0.5)
        model._materialize_frozen_encoders()  # pyright: ignore[reportPrivateUsage]
        model.eval()
        bert_eval_a = model.text_encoder(INPUT_TEXT)
        bert_eval_b = model.text_encoder(INPUT_TEXT)

        model.train()
        model.fusion.eval()
        bert_train_a = forward_logits(model, seed=2201)
        bert_train_b = forward_logits(model, seed=2202)

        model.train()
        fusion_isolated_bert = model.text_encoder._bert  # pyright: ignore
        assert fusion_isolated_bert is not None
        fusion_isolated_bert.eval()
        fusion_train_a = forward_logits(model, seed=2201)
        fusion_train_b = forward_logits(model, seed=2202)

    return {
        "bert_eval_repeat_max_diff": max_abs_diff(bert_eval_a, bert_eval_b),
        "bert_only_train_different_seed_max_diff": max_abs_diff(
            bert_train_a, bert_train_b
        ),
        "fusion_only_train_different_seed_max_diff": max_abs_diff(
            fusion_train_a, fusion_train_b
        ),
    }


def _state_clone(state: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    return {key: tensor.detach().cpu().clone() for key, tensor in state.items()}


def _first_bert_key(state: dict[str, torch.Tensor]) -> str:
    preferred = "text_encoder._bert.encoder.layer.0.output.dense.weight"
    if preferred in state:
        return preferred
    for key in state:
        if key.startswith("text_encoder._bert.encoder."):
            return key
    raise KeyError("checkpoint 不含 text_encoder._bert.*")


def resume_equivalence(work_dir: Path) -> dict[str, Any]:
    """验证 resume 首轮 loader 模式与连续 epoch、并注入恢复故障。"""
    load_counter: list[int] = []
    with patch_offline_bert(load_counter):
        source = new_parent_model()
        source.train()
        source._materialize_frozen_encoders()  # pyright: ignore[reportPrivateUsage]
        optimizer = torch.optim.AdamW(
            [parameter for parameter in source.parameters() if parameter.requires_grad],
            lr=1e-3,
        )
        audio, timestamps, codes = make_batch()
        torch.manual_seed(3101)
        logits = source(audio, INPUT_TEXT, timestamps, codes)["logits"]
        loss = F.cross_entropy(logits.reshape(-1, CODEBOOK_SIZE), codes.reshape(-1))
        optimizer.zero_grad()
        loss.backward()
        bert_grads_present = sum(
            parameter.grad is not None
            for parameter in source.text_encoder._bert.parameters()  # pyright: ignore
        )
        optimizer.step()

        source.eval()
        _ = forward_logits(source, seed=3202)
        source.train()
        continuous_epoch2 = forward_logits(source, seed=3303)
        checkpoint_state = _state_clone(source.state_dict())

        work_dir.mkdir(parents=True, exist_ok=True)
        checkpoint_path = work_dir / "resume_observation.pt"
        torch.save({"model_state_dict": checkpoint_state}, checkpoint_path)
        loaded_state = torch.load(
            checkpoint_path, map_location="cpu", weights_only=True
        )["model_state_dict"]

        resumed = new_parent_model()
        loaded_before_materialize = resumed.load_state_dict(loaded_state, strict=False)
        assert resumed.text_encoder._bert is None  # pyright: ignore[reportPrivateUsage]
        resumed.train()
        resumed_first_train_epoch = forward_logits(resumed, seed=3303)
        resumed_after_first_train = mode_snapshot(resumed)
        resumed.train()
        resumed_after_second_train = forward_logits(resumed, seed=3303)
        resumed_mode_after_second_train = mode_snapshot(resumed)

        modified_state = dict(loaded_state)
        key = _first_bert_key(modified_state)
        modified_state[key] = modified_state[key] + 1.0

        ignored_fault = new_parent_model()
        ignored_result = ignored_fault.load_state_dict(modified_state, strict=False)
        ignored_fault.train()
        ignored_fault._materialize_frozen_encoders()  # pyright: ignore
        ignored_fault.train()
        ignored_fault_out = forward_logits(ignored_fault, seed=3303)

        honored_fault = new_parent_model()
        honored_fault._materialize_frozen_encoders()  # pyright: ignore
        honored_fault.load_state_dict(modified_state, strict=True)
        honored_fault.train()
        honored_fault_out = forward_logits(honored_fault, seed=3303)

    return {
        "continuous_epoch2_vs_resumed_first_train_max_diff": max_abs_diff(
            continuous_epoch2, resumed_first_train_epoch
        ),
        "continuous_epoch2_vs_resumed_after_mode_repair_max_diff": max_abs_diff(
            continuous_epoch2, resumed_after_second_train
        ),
        "strict_false_unexpected_keys_before_materialize": len(
            loaded_before_materialize.unexpected_keys
        ),
        "strict_false_unexpected_are_bert": all(
            key.startswith("text_encoder._bert.")
            for key in loaded_before_materialize.unexpected_keys
        ),
        "fault_injection_strict_false_unexpected_keys": len(
            ignored_result.unexpected_keys
        ),
        "bert_grad_tensors_present_after_backward": bert_grads_present,
        "resumed_mode_after_first_train_forward": resumed_after_first_train,
        "resumed_mode_after_second_train_forward": resumed_mode_after_second_train,
        "ignored_fault_vs_mode_repaired_resume_max_diff": max_abs_diff(
            ignored_fault_out, resumed_after_second_train
        ),
        "ignored_fault_vs_strictly_honored_fault_max_diff": max_abs_diff(
            ignored_fault_out, honored_fault_out
        ),
        "checkpoint_bert_state_sha256": tensor_state_sha256(
            {
                key.removeprefix("text_encoder._bert."): value
                for key, value in checkpoint_state.items()
                if key.startswith("text_encoder._bert.")
            }
        ),
    }


def tensor_state_sha256(state: dict[str, torch.Tensor]) -> str:
    """对按 key 排序的张量状态计算稳定 SHA256。"""
    digest = hashlib.sha256()
    for key in sorted(state):
        tensor = state[key].detach().cpu().contiguous()
        digest.update(key.encode("utf-8"))
        digest.update(str(tensor.dtype).encode("ascii"))
        digest.update(json.dumps(list(tensor.shape)).encode("ascii"))
        digest.update(tensor.view(torch.uint8).numpy().tobytes())
    return digest.hexdigest()


def _model_state(checkpoint: Any) -> dict[str, torch.Tensor]:
    if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
        state = checkpoint["model_state_dict"]
    else:
        state = checkpoint
    if not isinstance(state, dict) or not all(
        isinstance(key, str) and isinstance(value, torch.Tensor)
        for key, value in state.items()
    ):
        raise TypeError("checkpoint 不是 model state_dict 映射")
    return state


def _bert_state(state: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    prefix = "text_encoder._bert."
    return {
        key.removeprefix(prefix): value
        for key, value in state.items()
        if key.startswith(prefix)
    }


def _trainable_state(state: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """取阶段 2 可训练模块的状态，排除 BERT 与冻结 VQ-VAE。"""
    prefixes = (
        "audio_encoder.proj.",
        "text_encoder.proj.",
        "alignment.proj.",
        "fusion.",
        "code_proj.",
        "code_head.",
        "start",
    )
    return {key: value for key, value in state.items() if key.startswith(prefixes)}


def load_cached_bert(name: str) -> BertModel:
    """只读本地 HF 缓存加载完整 bert-base-chinese。"""
    return BertModel.from_pretrained(name, local_files_only=True)


def compare_bert_to_cache(
    state: dict[str, torch.Tensor],
    cached_state: dict[str, torch.Tensor],
) -> tuple[bool, float]:
    """逐 key 比较 checkpoint BERT 与本地缓存，按 checkpoint dtype 转换。"""
    checkpoint_state = _bert_state(state)
    if set(checkpoint_state) != set(cached_state):
        return False, float("inf")
    max_diff = 0.0
    equal = True
    for key, actual in checkpoint_state.items():
        expected = cached_state[key].to(dtype=actual.dtype)
        equal = equal and torch.equal(actual, expected)
        max_diff = max(max_diff, float((actual.float() - expected.float()).abs().max()))
    return equal, max_diff


def checkpoint_evidence(
    checkpoints: DictConfig,
    cached_bert_name: str,
) -> dict[str, Any]:
    """只读核对真实 checkpoint 的 BERT 键、摘要及缓存一致性。"""
    cached_bert = load_cached_bert(cached_bert_name)
    cached_state = cached_bert.state_dict()
    rows: dict[str, Any] = {}
    for name, raw_path in checkpoints.items():
        path = Path(str(raw_path))
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        state = _model_state(checkpoint)
        bert_state = _bert_state(state)
        equals_cache, max_diff = compare_bert_to_cache(state, cached_state)
        rows[str(name)] = {
            "path": str(path),
            "size_bytes": path.stat().st_size,
            "state_key_count": len(state),
            "bert_key_count": len(bert_state),
            "bert_state_sha256": tensor_state_sha256(bert_state),
            "trainable_state_sha256": tensor_state_sha256(_trainable_state(state)),
            "bert_equals_cached_model": equals_cache,
            "bert_max_abs_diff_to_cached_model": max_diff,
        }
        del checkpoint, state, bert_state
        gc.collect()
    return {
        "cached_model_revision": _cached_model_revision(cached_bert_name),
        "checkpoints": rows,
        "smoke_epoch_bert_state_equal": (
            rows["smoke_epoch_1"]["bert_state_sha256"]
            == rows["smoke_epoch_2"]["bert_state_sha256"]
        ),
        "smoke_epoch_trainable_state_changed": (
            rows["smoke_epoch_1"]["trainable_state_sha256"]
            != rows["smoke_epoch_2"]["trainable_state_sha256"]
        ),
        "all_checkpoint_bert_equal_cached_model": all(
            row["bert_equals_cached_model"] for row in rows.values()
        ),
    }


def _cached_model_revision(name: str) -> str | None:
    ref = (
        Path.home()
        / ".cache"
        / "huggingface"
        / "hub"
        / f"models--{name.replace('/', '--')}"
        / "refs"
        / "main"
    )
    return ref.read_text(encoding="utf-8").strip() if ref.is_file() else None


def _line_matching(lines: list[str], needle: str) -> int | None:
    for index, line in enumerate(lines, start=1):
        if needle in line:
            return index
    return None


def parse_training_log(path: Path, *, resumed: bool) -> dict[str, Any]:
    """提取真实日志中的恢复、BERT 首次加载和 epoch 边界顺序。"""
    lines = path.read_text(encoding="utf-8").splitlines()
    result = {
        "path": str(path),
        "resume_line": _line_matching(lines, "恢复，epoch="),
        "start_line": _line_matching(lines, "阶段 2 训练开始"),
        "bert_load_lines": [
            index for index, line in enumerate(lines, start=1) if "加载 BERT-zh" in line
        ],
        "epoch_1_line": _line_matching(lines, "epoch 1:"),
        "epoch_2_line": _line_matching(lines, "epoch 2:"),
        "completion_line": _line_matching(lines, "阶段 2 训练完成"),
    }
    training_load_lines = [
        line
        for line in result["bert_load_lines"]
        if result["completion_line"] is None or line < result["completion_line"]
    ]
    result["training_bert_load_lines"] = training_load_lines
    first_load = training_load_lines[0] if training_load_lines else None
    first_epoch = result["epoch_2_line"] if resumed else result["epoch_1_line"]
    result["load_before_first_epoch"] = (
        first_load is not None and first_epoch is not None and first_load < first_epoch
    )
    result["training_load_count"] = len(training_load_lines)
    if result["epoch_1_line"] is not None:
        result["epoch_1_text"] = lines[result["epoch_1_line"] - 1]
    if result["epoch_2_line"] is not None:
        result["epoch_2_text"] = lines[result["epoch_2_line"] - 1]
    if resumed:
        resume_line = result["resume_line"]
        epoch_2_line = result["epoch_2_line"]
        result["resume_before_load_before_epoch_2"] = (
            isinstance(resume_line, int)
            and first_load is not None
            and isinstance(epoch_2_line, int)
            and resume_line < first_load < epoch_2_line
        )
    else:
        start_line = result["start_line"]
        epoch_1_line = result["epoch_1_line"]
        result["start_before_load_before_epoch_1"] = (
            isinstance(start_line, int)
            and first_load is not None
            and isinstance(epoch_1_line, int)
            and start_line < first_load < epoch_1_line
        )
    return result


def production_log_evidence(logs: DictConfig) -> dict[str, Any]:
    return {
        "production_b0": parse_training_log(
            Path(str(logs.production_b0)), resumed=False
        ),
        "resumed_smoke": parse_training_log(
            Path(str(logs.resumed_smoke)), resumed=True
        ),
    }


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for block in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def source_fingerprints(paths: list[str]) -> dict[str, str]:
    return {path: sha256_file(Path(path)) for path in paths}


def historical_evidence(path: Path) -> dict[str, Any]:
    """只读引用旧调查产物，明确其已被本轮修复取代但不覆盖。"""
    if not path.is_file():
        return {
            "path": str(path),
            "available": False,
            "superseded_by": ACK,
        }
    result = json.loads(path.read_text(encoding="utf-8"))
    return {
        "path": str(path),
        "available": True,
        "sha256": sha256_file(path),
        "ack": result.get("ack"),
        "complete": result.get("complete"),
        "historical_after_first_train_bert_training": result.get("lifecycle", {})
        .get("after_first_train_forward", {})
        .get("bert_training"),
        "historical_resume_first_bert_training": result.get("resume", {})
        .get("resumed_mode_after_first_train_forward", {})
        .get("bert_training"),
        "superseded_by": ACK,
        "overwritten": False,
    }


def runtime_versions() -> dict[str, str]:
    """记录影响加载与应用行为的运行时版本和当前审计脚本版本。"""
    return {
        "python": platform.python_version(),
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "audit_script_sha256": sha256_file(Path(__file__).resolve()),
    }


def run_audit(cfg: DictConfig) -> dict[str, Any]:
    """执行审计并原子写 formal JSON；正式入口只调用一次。"""
    exp = cfg.training.text_encoder_lifecycle
    root = Path(str(exp.root))
    result_path = root / "result.json"
    if result_path.exists() and not bool(exp.get("overwrite", False)):
        raise FileExistsError(f"拒绝覆盖既有审计产物: {result_path}")
    root.mkdir(parents=True, exist_ok=True)
    source_paths = [str(path) for path in exp.source_paths]
    fix_test_path = "tests/test_text_encoder_lifecycle_fix.py"
    if Path(fix_test_path).is_file() and fix_test_path not in source_paths:
        source_paths.append(fix_test_path)
    fingerprints_before = source_fingerprints(source_paths)

    with tempfile.TemporaryDirectory(prefix="text_encoder_lifecycle_") as temp:
        temp_root = Path(temp)
        loader_default_mode = probe_loader_default_mode(temp_root / "loader_probe")
        resumed = resume_equivalence(temp_root / "resume")

    lifecycle = lifecycle_observations()
    normal_eval = normal_eval_equivalence()
    dropout_sources = dropout_source_isolation()
    verification = {
        "train_first_load_uses_train": (
            lifecycle["after_first_train_forward"]["bert_training"] is True
        ),
        "eval_first_load_uses_eval": normal_eval["lazy_bert_training"] is False,
        "subsequent_mode_switch_preserved": (
            lifecycle["after_evaluate"]["bert_training"] is False
            and lifecycle["after_subsequent_train"]["bert_training"] is True
        ),
        "first_and_subsequent_train_equivalent": (
            lifecycle["first_train_vs_subsequent_train_max_diff"] == 0.0
        ),
        "lazy_and_preloaded_train_equivalent": (
            lifecycle["preloaded_train_vs_first_lazy_train_max_diff"] == 0.0
        ),
        "resume_first_epoch_equivalent": (
            resumed["continuous_epoch2_vs_resumed_first_train_max_diff"] == 0.0
        ),
        "normal_eval_unchanged_across_load_order": normal_eval["outputs_equal"],
        "bert_parameters_frozen": (
            lifecycle["after_subsequent_train"]["bert_requires_grad_false"]
            == lifecycle["after_subsequent_train"]["bert_parameter_count"]
        ),
        "projection_remains_trainable": lifecycle["after_subsequent_train"][
            "projection_requires_grad"
        ],
    }
    evidence = {
        "ack": ACK,
        "complete": all(verification.values()),
        "scope": {
            "device": "cpu",
            "network": "disabled",
            "training_entry_started": False,
            "production_weights_modified": False,
            "cached_weights_modified": False,
            "old_artifacts_modified": False,
        },
        "implementation": {
            "strategy": (
                "BERT 懒加载成功后执行 bert.train(self.training)，同步父模型当前模式"
            ),
            "bert_constant_eval": False,
            "requires_grad_rules_changed": False,
            "normal_eval_semantics_changed": False,
            "checkpoint_tensor_migration_required": False,
            "overfitting_improvement_claimed": False,
        },
        "impact_scope": {
            "changed_paths": [
                "阶段 2 冷启动首个训练 epoch",
                "每次阶段 2 resume 的首个训练 epoch",
            ],
            "unchanged_paths": [
                "正常 eval 推理",
                "已物化后的后续 train epoch",
                "BERT requires_grad=False 参数冻结",
                "投影层可训练性",
                "VQ-VAE 恒 eval",
            ],
            "historical_causal_share": None,
        },
        "contract": {
            "B3-3": "freeze=true 仅明确 requires_grad=False 与冻结投影前编码器",
            "B3-21": "VQ-VAE 明确恒 eval；BERT 未明确恒 eval",
            "judgment": (
                "BERT 跟随父模型 train/eval 模式，参数冻结规则保持不变；"
                "修复加载时序造成的首轮 eval 与后续 train 分段"
            ),
        },
        "rng_control": {
            "sources": ["python", "numpy", "torch_cpu"],
            "loader_policy": "每次真实 from_pretrained 前后保存并恢复 RNG 状态",
            "forward_policy": "同 seed 重设后前向，结束恢复调用方 RNG",
            "purpose": "排除模型随机初始化对模式一致性差分的污染",
        },
        "loader_default_mode": loader_default_mode,
        "lifecycle": lifecycle,
        "normal_eval": normal_eval,
        "dropout_sources": dropout_sources,
        "resume": resumed,
        "verification": verification,
        "production_logs": production_log_evidence(exp.logs),
        "checkpoint_evidence": checkpoint_evidence(
            exp.checkpoints, str(exp.cached_bert_name)
        ),
        "independent_issue": {
            "resume_strict_false_ignores_bert_weights": True,
            "fixed_in_this_round": False,
            "notes": (
                "本轮只修复生命周期模式；生产 checkpoint 权重相同时未观察到"
                "第二个权重差异，但不能据此修复 strict=False 路径"
            ),
        },
        "historical_evidence": historical_evidence(
            Path("outputs/text_encoder_lifecycle_round1/result.json")
        ),
        "runtime": runtime_versions(),
        "source_fingerprints_before": fingerprints_before,
        "source_fingerprints_after": source_fingerprints(source_paths),
        "unknown_root_cause_fraction": {
            "historical_train_val_gap_unexplained": None,
            "status": "not_estimable",
            "bert_lifecycle_contribution_estimate": None,
            "reason": "本轮未做历史差异的因果分解，不能构造有意义的归因份额",
        },
    }
    evidence["source_fingerprints_unchanged"] = (
        evidence["source_fingerprints_before"] == evidence["source_fingerprints_after"]
    )
    temp_path = result_path.with_suffix(".json.tmp")
    temp_path.write_text(
        json.dumps(evidence, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    temp_path.replace(result_path)
    (root / "config.json").write_text(
        json.dumps(
            OmegaConf.to_container(cfg, resolve=True),
            ensure_ascii=False,
            indent=2,
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )
    return evidence


@hydra.main(
    config_path="../configs",
    config_name="config",
    version_base="1.3",
)
def main(cfg: DictConfig) -> None:
    run_audit(cfg)


if __name__ == "__main__":
    main()
