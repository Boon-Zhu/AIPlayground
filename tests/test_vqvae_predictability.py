"""验证配对实验的时间网格、输入错配、片段边界及共享预测器容量。"""

import pytest
import torch

from scripts.compare_vqvae_predictability import decode_blocks, head_for
from scripts.compare_vqvae_code_regularization import categorical_basis, fit_ce
from scripts.compare_vqvae_latent_prediction import decode_vectors
from scripts.summarize_vqvae_latent_prediction import select_reviews
from omegaconf import OmegaConf
from scripts.summarize_vqvae_predictability import paired_interval
from src.training.vqvae_predictability import (
    blendshape_blocks,
    mismatched_rows,
    physical_metrics,
    training_normalization,
    temporal_context,
    ridge_weights,
    nearest_codes,
)
from tests.test_vqvae_controls import make_model


def test_targets_keep_three_frames_and_exclude_partial_tail() -> None:
    frames = torch.arange(7 * 52).reshape(7, 52).float()
    blocks = blendshape_blocks(frames, 2)
    assert blocks.shape == (2, 156)
    torch.testing.assert_close(blocks.reshape(-1, 52), frames[:6])
    with pytest.raises(ValueError):
        blendshape_blocks(frames, 3)


def test_donor_mapping_preserves_source_and_excludes_self() -> None:
    ids = ["cncvs_a", "cncvs_b", "etk_a", "etk_b"]
    rows = mismatched_rows(ids, [2, 3, 1, 2])
    assert rows.tolist() == [2, 3, 0, 0, 1, 6, 5, 5]
    with pytest.raises(ValueError):
        mismatched_rows(["cncvs_a", "etk_a"], [2, 2])


def test_constant_offset_does_not_appear_as_dynamic_improvement() -> None:
    truth = torch.arange(6).float()[:, None].expand(-1, 52).reshape(2, -1)
    prediction = truth + 1
    prediction[:, 0] = 999
    result = physical_metrics(prediction, truth, ["cncvs_a"], [2])["aggregate"]
    assert result["mae"] == 1
    assert result["mouth_mae"] == 1
    assert result["mouth_centered_mse"] == pytest.approx(0)
    assert result["mouth_velocity_mae"] == pytest.approx(0)


def test_velocity_does_not_cross_clip_boundary() -> None:
    truth = torch.zeros(2, 156)
    predicted = truth.clone()
    predicted[1] = 1
    result = physical_metrics(predicted, truth, ["cncvs_a", "cncvs_b"], [1, 1])
    assert result["aggregate"]["mouth_velocity_mae"] == 0


def test_10hz_metric_separates_triplet_jitter_from_block_motion() -> None:
    truth = torch.zeros(2, 156)
    jitter = torch.tensor([1.0, -2.0, 1.0])[None, :, None].expand(2, 3, 52)
    result = physical_metrics(jitter.reshape(2, -1), truth, ["cncvs_a"], [2])
    assert result["aggregate"]["mouth_centered_mse"] > 0
    assert result["aggregate"]["mouth_centered_mse_10hz"] == 0


def test_bootstrap_uses_paired_difference_direction() -> None:
    import numpy as np

    clips = [
        {"source": "cncvs"},
        {"source": "cncvs"},
        {"source": "etk"},
        {"source": "etk"},
    ]
    result = paired_interval(np.full(4, -0.2), clips, 32, 0.95, 42)
    assert result["mean_difference"] == pytest.approx(-0.2)
    assert result["interval"] == pytest.approx([-0.2, -0.2])


def test_training_statistics_do_not_use_validation_values() -> None:
    train = torch.tensor([[0.0, 1.0], [2.0, 1.0]])
    mean, std = training_normalization(train, 0.01)
    torch.testing.assert_close(mean, torch.tensor([1.0, 1.0]))
    torch.testing.assert_close(std, torch.tensor([1.0, 0.01]))
    validation = torch.tensor([[100.0, 2.0]])
    torch.testing.assert_close((validation - mean) / std, torch.tensor([[99.0, 100.0]]))


def test_context_keeps_order_and_does_not_cross_clip_boundaries() -> None:
    values = torch.tensor([[1.0], [2.0], [10.0], [20.0]])
    actual = temporal_context(values, [2, 2], 1)
    torch.testing.assert_close(
        actual,
        torch.tensor(
            [[1.0, 1.0, 2.0], [1.0, 2.0, 2.0], [10.0, 10.0, 20.0], [10.0, 20.0, 20.0]]
        ),
    )
    assert temporal_context(values, [2, 2], 0) is values
    with pytest.raises(ValueError):
        temporal_context(values, [2, 2], -1)


def test_context_replication_supports_short_clips() -> None:
    result = temporal_context(torch.tensor([[3.0, 4.0]]), [1], 7)
    torch.testing.assert_close(result, torch.tensor([[3.0, 4.0]]).repeat(1, 15))


def test_ridge_regularization_is_independent_of_sample_replication() -> None:
    x = torch.tensor([[-1.0], [1.0]])
    y = 2 * x
    original = ridge_weights(x, y, 1.0)
    torch.testing.assert_close(original, torch.ones(1, 1))
    torch.testing.assert_close(
        original, ridge_weights(x.repeat(3, 1), y.repeat(3, 1), 1.0)
    )
    with pytest.raises(ValueError):
        ridge_weights(x, y, 0)


def test_mlp_input_layer_initialization_is_paired_across_targets() -> None:
    torch.manual_seed(42)
    continuous = head_for(16, 156, "mlp", 8)
    torch.manual_seed(42)
    codes = head_for(16, 512, "mlp", 8)
    torch.testing.assert_close(
        continuous.state_dict()["0.weight"], codes.state_dict()["0.weight"]
    )
    assert continuous(torch.zeros(2, 16)).shape == (2, 156)
    assert codes(torch.zeros(2, 16)).shape == (2, 512)


def test_batched_decoding_does_not_mix_clip_context() -> None:
    model = make_model()
    lengths = [3, 2, 3]
    codes = torch.randint(0, model.vqvae.quantizer.K, (sum(lengths),))
    with torch.no_grad():
        actual = decode_blocks(model, codes, lengths)
        offset = 0
        expected = []
        for n in lengths:
            expected.append(
                model.decode_codes(codes[offset : offset + n][None]).reshape(n, -1)
            )
            offset += n
    torch.testing.assert_close(actual, torch.cat(expected))


def test_categorical_basis_is_training_centered_and_matches_capacity() -> None:
    codes = torch.tensor([0, 0, 1, 1, 2, 2])
    prior, basis, fraction = categorical_basis(codes, 4, 2)
    targets = torch.nn.functional.one_hot(codes, 4).float() - prior
    torch.testing.assert_close(basis.T @ basis, torch.eye(2), atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(targets @ basis @ basis.T, targets, atol=1e-6, rtol=1e-6)
    assert fraction == pytest.approx(1)
    assert prior[3] == 0
    assert ridge_weights(torch.randn(6, 3), targets @ basis, 1).numel() == 3 * 2


@pytest.mark.parametrize("dtype", ["float32", "float64"])
def test_softmax_control_uses_prior_and_can_learn_input_condition(dtype: str) -> None:
    settings = OmegaConf.create(
        {
            "prior_floor": 1e-6,
            "ce_max_iter": 50,
            "ce_history_size": 10,
            "ce_tolerance_grad": 1e-6,
            "ce_tolerance_change": 1e-9,
            "ce_dtype": dtype,
        }
    )
    x = torch.tensor([[-1.0], [-1.0], [1.0], [1.0]])
    codes = torch.tensor([0, 0, 1, 1])
    prior = torch.tensor([0.5, 0.5])
    weights, info = fit_ce(x, codes, prior, 0.1, settings)
    assert weights.dtype == getattr(torch, dtype)
    assert torch.equal((x.to(weights.dtype) @ weights + prior.log()).argmax(-1), codes)
    assert info["gradient_max"] < 1e-4
    zero, _ = fit_ce(torch.zeros_like(x), codes, prior, 0.1, settings)
    torch.testing.assert_close(zero, torch.zeros_like(zero))


def test_nearest_codes_preserves_physical_vector_geometry() -> None:
    codebook = torch.tensor([[0.0, 0.0], [10.0, 0.0], [0.0, 10.0]])
    vectors = torch.tensor([[9.0, 1.0], [1.0, 8.0], [0.1, 0.2]])
    assert nearest_codes(vectors, codebook).tolist() == [1, 2, 0]
    with pytest.raises(ValueError):
        nearest_codes(vectors[:, :1], codebook)


def test_continuous_decoding_matches_code_decoding_without_cross_clip_context() -> None:
    model = make_model()
    lengths = [3, 2, 3]
    codes = torch.randint(0, model.vqvae.quantizer.K, (sum(lengths),))
    vectors = model.vqvae.quantizer.decode_from_codes(codes)
    with torch.no_grad():
        direct = decode_vectors(model.vqvae, vectors, lengths)
        discrete = decode_blocks(model, codes, lengths)
    torch.testing.assert_close(direct, discrete)


def test_manual_review_keeps_source_coverage_and_distinct_diagnostic_cases() -> None:
    ids = [f"{source}_{i}" for source in ("cncvs", "etk") for i in range(4)]
    continuous = {c: {"mouth_centered_mse_10hz": float(i)} for i, c in enumerate(ids)}
    categorical = {c: {"mouth_centered_mse_10hz": 10.0} for c in ids}
    baseline = {c: {"mouth_centered_mse_10hz": 0.0} for c in ids}
    audit = [
        {"clip_id": c, "padding_velocity_gradient_fraction": 1.0}
        for c in (ids[0], ids[4])
    ]
    rows = select_reviews(
        ids,
        continuous,
        categorical,
        baseline,
        audit,
        ["padding", "category_gap", "continuous_failure", "reference_good"],
    )
    assert len(rows) == len({r["clip_id"] for r in rows}) == 8
    assert sum(r["source"] == "cncvs" for r in rows) == 4
    assert [r["clip_id"] for r in rows if r["case"] == "padding"] == [ids[0], ids[4]]
