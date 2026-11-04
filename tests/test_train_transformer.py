"""阶段 2 训练脚本测试（第四批）：合成数据跑通 / checkpoint / resume /
数据划分 / splits fail-fast / 自回归冒烟 / vqvae_checkpoint 校验。

策略：mock BERT（沿用 test_model.py 模式，不触发下载）、CPU、num_workers=0、
warmup_steps=0、epochs=1（T-12）。
"""

from __future__ import annotations

import json
from contextlib import ExitStack
from pathlib import Path
from types import SimpleNamespace
from typing import Iterator
from unittest import mock

import numpy as np
import pytest
import torch
from omegaconf import DictConfig, OmegaConf
from torch import nn

from src.data.dataset import MultimodalDataset
from src.data.text_provenance import (
    summary_provenance_payload,
    summary_source_fingerprint,
)
from src.models.model import BlendshapeGenerator
from src.models.vq_vae import VQVAE
from src.training.context_admission import (
    ContextAdmissionError,
    freeze_context_admission,
)
from src.training.train_transformer import (
    build_data,
    build_model,
    discover_clip_ids,
    generate_smoke,
    load_splits,
    run,
    split_clip_ids,
)


D = 512
K = 512

MODEL_CFG: DictConfig = OmegaConf.create(
    {
        "d_model": D,
        "n_blendshape": 52,
        "latent_dim": 256,
        "codebook_size": K,
        "commitment_cost": 0.25,
        "ema_decay": 0.99,
        "ema_epsilon": 1e-5,
        "activation": "gelu",
        "audio_encoder": {
            "model_name": "openai/whisper-large-v3",
            "sample_rate": 16000,
            "d_model": D,
            "freeze": True,
            "device": "cpu",
            "dtype": "float32",
            "max_audio_duration": 30.0,
        },
        "text_encoder": {
            "model_name": "bert-base-chinese",
            "d_model": D,
            "max_length": 512,
            "freeze": True,
            "device": "cpu",
            "dtype": "float32",
        },
        "alignment": {"d_model": D},
        "fusion": {
            "d_model": D,
            "n_layers": 2,
            "n_heads": 8,
            "dim_ff": 256,
            "dropout": 0.0,
            "activation": "relu",
            "max_input_len": 128,
        },
    }
)


class _FakeBert(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.param = nn.Parameter(torch.randn(768))

    def forward(self, **kwargs: object) -> SimpleNamespace:
        input_ids = kwargs["input_ids"]
        assert isinstance(input_ids, torch.Tensor)
        batch, seq = input_ids.shape
        last_hidden_state = torch.zeros(batch, seq, 768)
        last_hidden_state[:, 0] = 1.0
        return SimpleNamespace(last_hidden_state=last_hidden_state)


class _FakeTokenizer:
    def __call__(
        self, text: str | list[str], **kwargs: object
    ) -> dict[str, torch.Tensor]:
        texts = [text] if isinstance(text, str) else list(text)
        seq = 5
        return {
            "input_ids": torch.zeros(len(texts), seq, dtype=torch.long),
            "attention_mask": torch.ones(len(texts), seq, dtype=torch.long),
        }


@pytest.fixture
def patch_bert() -> Iterator[None]:
    with ExitStack() as stack:
        stack.enter_context(
            mock.patch(
                "transformers.AutoModel.from_pretrained", return_value=_FakeBert()
            )
        )
        stack.enter_context(
            mock.patch(
                "transformers.AutoTokenizer.from_pretrained",
                return_value=_FakeTokenizer(),
            )
        )
        yield


def _make_vqvae_checkpoint(path: Path) -> None:
    torch.manual_seed(0)
    model = VQVAE(MODEL_CFG)
    torch.save(model.state_dict(), path)


def _make_cfg(
    tmp_path: Path,
    *,
    num_samples: int = 8,
    epochs: int = 1,
    batch_size: int = 2,
    splits_file: str | None = None,
    resume: str | None = None,
) -> DictConfig:
    vqvae_ckpt = tmp_path / "vqvae.pt"
    _make_vqvae_checkpoint(vqvae_ckpt)
    return OmegaConf.create(
        {
            "seed": 42,
            "model": MODEL_CFG,
            "data": {
                "blendshape_dim": 52,
                "fps": 30,
                "seq_len": 90,
                "stride": 45,
                "max_words": 200,
                "audio_feature_dim": 1280,
                "audio_feature_fps": 50.0,
                "max_cached_clips": 8,
                "synthetic": {
                    "enabled": True,
                    "num_samples": num_samples,
                    "noise_std": 0.02,
                    "seed": 42,
                },
            },
            "training": {
                "device": "cpu",
                "cudnn_benchmark": True,
                "data_dir": str(tmp_path / "data"),
                "checkpoint_dir": str(tmp_path / "checkpoints"),
                "output_dir": str(tmp_path / "outputs"),
                "num_workers": 0,
                "log_interval": 1,
                "eval_interval": 1,
                "resume": resume,
                "keep_last_epochs": 5,
                "milestone_interval": 10,
                "transformer": {
                    "epochs": epochs,
                    "lr": 1e-3,
                    "batch_size": batch_size,
                    "optimizer": {
                        "name": "adamw",
                        "betas": [0.9, 0.999],
                        "weight_decay": 1e-4,
                    },
                    "grad_clip_norm": 1.0,
                    "lr_scheduler": {
                        "name": "cosine",
                        "warmup_steps": 0,
                        "min_lr": 1e-6,
                    },
                    "loss_weights": {"ce": 1.0, "velocity_consistency": 1.0},
                    "softmax_temperature": 1.0,
                    "vqvae_checkpoint": str(vqvae_ckpt),
                    "splits_file": splits_file,
                    "generate_smoke_interval": 1,
                    "generate_smoke_samples": 2,
                },
            },
        }
    )


def _make_clip(data_dir: Path, clip_id: str, t_frames: int = 90) -> None:
    clip_dir = data_dir / clip_id
    clip_dir.mkdir(parents=True, exist_ok=True)
    np.save(
        clip_dir / f"{clip_id}_blendshape.npy",
        np.random.RandomState(0).uniform(0, 1, (t_frames, 52)).astype(np.float32),
    )
    torch.save(torch.zeros(150, 1280), clip_dir / f"{clip_id}_audio_features.pt")
    np.save(clip_dir / f"{clip_id}_codes.npy", np.zeros(t_frames // 3, dtype=np.int64))
    (clip_dir / f"{clip_id}_alignment.json").write_text(
        json.dumps([{"text": "你", "start": 0.2, "end": 0.5, "score": 0.9}]),
        encoding="utf-8",
    )
    source_path = clip_dir / f"{clip_id}_context_source.json"
    source_path.write_text(
        json.dumps(
            {
                "current_line": "你",
                "dialogue_context": "日常",
                "character_overview": {"name": "甲"},
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    summary = {"emotion": "平静", "traits": ["沉稳"], "context": "日常"}
    summary_bytes = json.dumps(summary, ensure_ascii=False).encode("utf-8")
    (clip_dir / f"{clip_id}_summary.json").write_bytes(summary_bytes)
    source_fingerprint = summary_source_fingerprint(
        current_line="你",
        dialogue_context="日常",
        character_overview={"name": "甲"},
        summarizer_config={"summary_mode": "deterministic"},
        source_files={"context": source_path},
    )
    (clip_dir / f"{clip_id}_summary_provenance.json").write_text(
        json.dumps(
            summary_provenance_payload(
                summary=summary,
                source_fingerprint=source_fingerprint,
                summary_bytes=summary_bytes,
                source_files={"context": source_path},
            ),
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )


class TestRun:
    def test_synthetic_run_produces_checkpoints(
        self, tmp_path: Path, patch_bert: Iterator[None]
    ) -> None:
        cfg = _make_cfg(tmp_path)
        run(cfg)
        ckpt_dir = Path(cfg.training.checkpoint_dir) / "transformer"
        assert (ckpt_dir / "checkpoint_epoch_1.pt").is_file()
        assert (ckpt_dir / "best.pt").is_file()
        final = ckpt_dir / "generator_final.pt"
        assert final.is_file()

        # 裸导出可被同构 generator 加载（构造 VQVAE 不触发 BERT 下载）
        vqvae = VQVAE(MODEL_CFG)
        generator = BlendshapeGenerator(MODEL_CFG, vqvae)
        # BERT 子模块键仅在懒加载后存在 → 非严格加载（第五批加载契约）
        generator.load_state_dict(torch.load(final, weights_only=True), strict=False)

    def test_resume_continues_epoch(
        self, tmp_path: Path, patch_bert: Iterator[None]
    ) -> None:
        cfg = _make_cfg(tmp_path, epochs=1)
        run(cfg)
        ckpt_dir = Path(cfg.training.checkpoint_dir) / "transformer"
        cfg2 = _make_cfg(
            tmp_path,
            epochs=2,
            resume=str(ckpt_dir / "checkpoint_epoch_1.pt"),
        )
        run(cfg2)
        assert (ckpt_dir / "checkpoint_epoch_2.pt").is_file()

    def test_missing_vqvae_checkpoint_raises(self, tmp_path: Path) -> None:
        cfg = _make_cfg(tmp_path)
        cfg.training.transformer.vqvae_checkpoint = str(tmp_path / "不存在.pt")
        with pytest.raises(ValueError, match="vqvae_checkpoint 不存在"):
            build_model(cfg)

    def test_generate_smoke_returns_metrics(
        self, tmp_path: Path, patch_bert: Iterator[None]
    ) -> None:
        from torch.utils.data import Subset

        from src.training.train_transformer import build_data

        cfg = _make_cfg(tmp_path)
        model = build_model(cfg).eval()
        _, val_ds, _ = build_data(cfg)
        assert isinstance(val_ds, Subset)
        smoke = generate_smoke(model, val_ds, torch.device("cpu"), cfg)
        assert set(smoke.keys()) == {"mse", "mae", "velocity_mae"}
        assert all(torch.isfinite(torch.tensor(v)) for v in smoke.values())


class TestSplits:
    def test_real_build_data_passes_blink_reference_policy_to_dataset(
        self, tmp_path: Path
    ) -> None:
        """阶段 2 数据入口从 Hydra 配置接入眨眼参照消费。"""
        data_dir = tmp_path / "data"
        split_ids = {
            "train": ["train_blink"],
            "val": ["val_blink"],
            "test": ["test_blink"],
        }
        for ids in split_ids.values():
            for clip_id in ids:
                _make_clip(data_dir, clip_id)
        splits_path = tmp_path / "splits.json"
        splits_path.write_text(json.dumps(split_ids), encoding="utf-8")
        cfg = _make_cfg(tmp_path, splits_file=str(splits_path))
        cfg.data.synthetic.enabled = False
        cfg.training.data_dir = str(data_dir)
        cfg.data.blink_reference = {"enabled": True, "required": False}

        with pytest.raises(ContextAdmissionError, match="Context"):
            build_data(cfg)

    def test_real_build_data_consumes_frozen_context_admission(
        self, tmp_path: Path
    ) -> None:
        data_dir = tmp_path / "data"
        split_ids = {
            "train": ["train_conflict", "train_clean_a", "train_clean_b"],
            "val": ["val_suspicion", "val_clean_a", "val_clean_b"],
            "test": ["test_clean_a", "test_clean_b", "test_clean_c"],
        }
        for clip_id in [clip_id for ids in split_ids.values() for clip_id in ids]:
            _make_clip(data_dir, clip_id)

        splits_path = tmp_path / "splits.json"
        splits_path.write_text(json.dumps(split_ids), encoding="utf-8")
        observations_path = tmp_path / "context_observations.json"
        observations: list[dict[str, object]] = []
        for split, ids in split_ids.items():
            for clip_id in ids:
                classification = "none"
                evidence: list[dict[str, str]] = []
                if clip_id == "train_conflict":
                    classification = "confirmed_conflict"
                    evidence = [{"code": "speaker_mismatch", "detail": "角色错配"}]
                elif clip_id == "val_suspicion":
                    classification = "evidence_backed_suspicion"
                    evidence = [{"code": "context_conflict", "detail": "语境冲突"}]
                observations.append(
                    {
                        "clip_id": clip_id,
                        "classification": classification,
                        "review_status": (
                            "reviewed"
                            if classification == "confirmed_conflict"
                            else "unreviewed"
                        ),
                        "evidence": evidence,
                        "impact_scope": {
                            "fields": ["character_overview"] if evidence else [],
                            "description": "fixture",
                        },
                        "source_files": [f"data/{clip_id}/{clip_id}_summary.json"],
                        "split": split,
                    }
                )
        observations_path.write_text(
            json.dumps(
                {
                    "schema_version": "context-observations/v1",
                    "observations": observations,
                },
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )
        criteria_path = tmp_path / "criteria.json"
        criteria_path.write_text(
            json.dumps(
                {
                    "criteria_version": "fixture-training-gate-v1",
                    "failure_rate": {
                        "metric": "unresolved_fraction",
                        "threshold": 0.5,
                        "comparison": "gt",
                    },
                    "systemic_evidence_codes": [],
                }
            ),
            encoding="utf-8",
        )
        decision = freeze_context_admission(
            round_id="fixture-training-round",
            splits_path=splits_path,
            observations_path=observations_path,
            criteria_path=criteria_path,
            output_dir=tmp_path / "admission",
        )
        assert decision.status == "allow"

        cfg = _make_cfg(tmp_path, splits_file=str(splits_path))
        cfg.data.synthetic.enabled = False
        cfg.training.data_dir = str(data_dir)
        cfg.training.transformer.context_gate = {
            "enabled": True,
            "manifest": str(decision.manifest_path),
        }

        cfg.data.blink_reference = {"enabled": True, "required": False}
        train_ds, val_ds, test_ds = build_data(cfg)
        blink_reference = train_ds[0].get("blink_reference")
        assert blink_reference is not None
        assert blink_reference["left"]["state"] == "incomplete_or_uncertain"

        assert isinstance(train_ds, MultimodalDataset)
        assert isinstance(val_ds, MultimodalDataset)
        assert isinstance(test_ds, MultimodalDataset)
        assert train_ds.clip_ids == ["train_clean_a", "train_clean_b"]
        assert val_ds.clip_ids == ["val_clean_a", "val_clean_b"]
        assert test_ds.clip_ids == ["test_clean_a", "test_clean_b", "test_clean_c"]

        import shutil

        other_data = tmp_path / "other-data"
        shutil.copytree(data_dir, other_data)
        cfg.training.data_dir = str(other_data)
        with pytest.raises(ContextAdmissionError, match="摘要"):
            build_data(cfg)
        cfg.training.data_dir = str(data_dir)
        cfg.training.transformer.context_gate = {
            "enabled": False,
            "manifest": str(decision.manifest_path),
        }
        with pytest.raises(ContextAdmissionError, match="Context"):
            build_data(cfg)

    def test_real_build_data_rejects_blocked_context_admission(
        self, tmp_path: Path
    ) -> None:
        data_dir = tmp_path / "data"
        split_ids = {
            "train": ["train_conflict"],
            "val": ["val_clean"],
            "test": ["test_clean"],
        }
        for ids in split_ids.values():
            for clip_id in ids:
                _make_clip(data_dir, clip_id)
        splits_path = tmp_path / "splits.json"
        splits_path.write_text(json.dumps(split_ids), encoding="utf-8")
        observations_path = tmp_path / "observations.json"
        observations_path.write_text(
            json.dumps(
                {
                    "schema_version": "context-observations/v1",
                    "observations": [
                        {
                            "clip_id": "train_conflict",
                            "classification": "confirmed_conflict",
                            "review_status": "reviewed",
                            "evidence": [
                                {"code": "speaker_mismatch", "detail": "角色错配"}
                            ],
                            "impact_scope": {
                                "fields": ["character_overview"],
                                "description": "角色概述冲突",
                            },
                            "source_files": [
                                "data/train_conflict/train_conflict_summary.json"
                            ],
                        },
                        *[
                            {
                                "clip_id": clip_id,
                                "classification": "none",
                                "review_status": "unreviewed",
                                "evidence": [],
                                "impact_scope": {
                                    "fields": [],
                                    "description": "无已知影响",
                                },
                                "source_files": [
                                    f"data/{clip_id}/{clip_id}_summary.json"
                                ],
                            }
                            for clip_id in ("val_clean", "test_clean")
                        ],
                    ],
                }
            ),
            encoding="utf-8",
        )
        criteria_path = tmp_path / "criteria.json"
        criteria_path.write_text(
            json.dumps(
                {
                    "criteria_version": "fixture-block-v1",
                    "failure_rate": {
                        "metric": "unresolved_fraction",
                        "threshold": 0.0,
                        "comparison": "gt",
                    },
                    "systemic_evidence_codes": [],
                }
            ),
            encoding="utf-8",
        )
        decision = freeze_context_admission(
            round_id="fixture-block-round",
            splits_path=splits_path,
            observations_path=observations_path,
            criteria_path=criteria_path,
            output_dir=tmp_path / "admission",
        )
        cfg = _make_cfg(tmp_path, splits_file=str(splits_path))
        cfg.data.synthetic.enabled = False
        cfg.training.data_dir = str(data_dir)
        cfg.training.transformer.context_gate = {
            "enabled": True,
            "manifest": str(decision.manifest_path),
        }

        with pytest.raises(ContextAdmissionError, match="禁止阶段 2 启动"):
            build_data(cfg)

    def test_discover_clip_ids_filters_incomplete(self, tmp_path: Path) -> None:
        _make_clip(tmp_path / "data", "clip_001")
        _make_clip(tmp_path / "data", "clip_002", t_frames=90)
        # 第三个片段缺 summary → 被跳过
        clip_dir = tmp_path / "data" / "clip_003"
        clip_dir.mkdir(parents=True)
        (clip_dir / "clip_003_blendshape.npy").write_bytes(b"x")
        ids = discover_clip_ids(str(tmp_path / "data"))
        assert ids == ["clip_001", "clip_002"]

    def test_load_splits_unknown_id_fails(self, tmp_path: Path) -> None:
        _make_clip(tmp_path / "data", "clip_001")
        _make_clip(tmp_path / "data", "clip_002")
        known = discover_clip_ids(str(tmp_path / "data"))
        splits_path = tmp_path / "splits.json"
        splits_path.write_text(
            json.dumps(
                {
                    "train": ["clip_001"],
                    "val": ["clip_002"],
                    "test": ["clip_999"],  # 未知 id
                }
            ),
            encoding="utf-8",
        )
        with pytest.raises(ValueError, match="未知 clip_id"):
            load_splits(str(splits_path), known)

    def test_load_splits_subset_allowed(self, tmp_path: Path) -> None:
        _make_clip(tmp_path / "data", "clip_001")
        _make_clip(tmp_path / "data", "clip_002")
        _make_clip(tmp_path / "data", "clip_003")
        known = discover_clip_ids(str(tmp_path / "data"))
        splits_path = tmp_path / "splits.json"
        splits_path.write_text(
            json.dumps(
                {"train": ["clip_001"], "val": ["clip_002"], "test": ["clip_003"]}
            ),
            encoding="utf-8",
        )
        splits = load_splits(str(splits_path), known)
        assert splits["train"] == ["clip_001"]

    def test_split_clip_ids_exact_rule(self) -> None:
        assert [len(s) for s in split_clip_ids(["a", "b", "c"], 0)] == [1, 1, 1]
        assert [len(s) for s in split_clip_ids(["a", "b"], 0)] == [1, 1, 0]
        assert [len(s) for s in split_clip_ids(["a"], 0)] == [1, 0, 0]
        ids = [f"c{i:03d}" for i in range(10)]
        assert [len(s) for s in split_clip_ids(ids, 42)] == [8, 1, 1]
        assert split_clip_ids(ids, 42) == split_clip_ids(ids, 42)


def test_compact_transformer_run_saves_full_state(
    tmp_path: Path, patch_bert: Iterator[None]
) -> None:
    cfg = _make_cfg(tmp_path, num_samples=4, epochs=1, batch_size=2)
    cfg.training.compact_checkpoint = True
    cfg.training.keep_last_epochs = 2
    cfg.training.milestone_interval = 0
    run(cfg)
    directory = tmp_path / "checkpoints" / "transformer"
    state = torch.load(directory / "checkpoint_epoch_1.pt", weights_only=True)
    assert state["best_val_loss"] == state["val_metrics"]["loss"]
    assert state["train_metrics"]
    assert (directory / "best.pt").is_file()
    assert (directory / "generator_final.pt").is_file()


def test_compact_resume_materializes_bert_before_restoring_state_and_rng(
    tmp_path: Path, patch_bert: Iterator[None], monkeypatch: pytest.MonkeyPatch
) -> None:
    import src.training.train_transformer as training

    monkeypatch.setattr(
        "transformers.AutoModel.from_pretrained", lambda *args, **kwargs: _FakeBert()
    )
    cfg = _make_cfg(tmp_path, num_samples=4, epochs=1, batch_size=2)
    cfg.training.compact_checkpoint = True
    cfg.training.keep_last_epochs = 2
    cfg.training.milestone_interval = 0
    run(cfg)
    directory = tmp_path / "checkpoints" / "transformer"
    checkpoint = directory / "checkpoint_epoch_1.pt"
    state = torch.load(checkpoint, weights_only=True)
    expected_bert = state["model_state_dict"]["text_encoder._bert.param"].clone()
    expected_rng = state["rng_state"]["torch"].clone()

    def inspect(model, *args, **kwargs):
        assert torch.equal(
            model.state_dict()["text_encoder._bert.param"], expected_bert
        )
        assert torch.equal(torch.get_rng_state(), expected_rng)
        raise RuntimeError("inspected")

    monkeypatch.setattr(training, "train_epoch", inspect)
    cfg.training.resume = str(checkpoint)
    cfg.training.transformer.epochs = 2
    with pytest.raises(RuntimeError, match="inspected"):
        run(cfg)
