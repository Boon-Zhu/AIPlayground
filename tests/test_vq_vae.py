"""VQ-VAE 模块测试：Encoder / Quantizer / Decoder / VQVAE / Dataset。

覆盖：形状、量化正确性、EMA、码本使用率、梯度流、合成数据。
测试配置使用 OmegaConf.create() 手写（决议 #19）。
"""

from omegaconf import DictConfig, OmegaConf

import torch
from src.data.dataset import SyntheticBlendshapeDataset
from src.models.vq_vae import VQVAE


# ---------------------------------------------------------------------------
# 共享 fixtures
# ---------------------------------------------------------------------------

BATCH = 4
SEQ_LEN = 90
LATENT_LEN = SEQ_LEN // 3  # 30

CFG = OmegaConf.create(
    {
        "n_blendshape": 52,
        "latent_dim": 256,
        "codebook_size": 512,
        "commitment_cost": 0.25,
        "ema_decay": 0.99,
        "ema_epsilon": 1e-5,
        "activation": "gelu",
    }
)


def _make_input(batch: int = BATCH, seq_len: int = SEQ_LEN) -> torch.Tensor:
    """生成随机 Blendshape 输入 (B, T, 52)，值域 [0, 1]。"""
    return torch.rand(batch, seq_len, 52)


def _make_model(cfg: DictConfig | None = None) -> VQVAE:
    """构造 VQVAE 模型（使用 OmegaConf.create）。"""
    return VQVAE(cfg if cfg is not None else CFG)


# ---------------------------------------------------------------------------
# Encoder 测试
# ---------------------------------------------------------------------------


class TestEncoder:
    def test_output_shape(self):
        """Encoder 输出形状应为 (B, T//3, latent_dim)。"""
        model = _make_model()
        x = _make_input()
        z = model.encoder(x)
        assert z.shape == (BATCH, LATENT_LEN, CFG.latent_dim), (
            f"期望 (4,30,256)，实际 {z.shape}"
        )

    def test_rejects_non_divisible_t(self):
        """T 不能被 3 整除时应抛出 ValueError。"""
        model = _make_model()
        x_bad = torch.rand(2, 91, 52)
        try:
            model.encoder(x_bad)
            raise AssertionError("应抛出 ValueError")
        except ValueError:
            pass  # 预期行为


# ---------------------------------------------------------------------------
# Quantizer 测试
# ---------------------------------------------------------------------------


class TestQuantizer:
    def test_output_shapes(self):
        """Quantizer 输出形状正确。"""
        model = _make_model()
        z = torch.rand(BATCH, LATENT_LEN, CFG.latent_dim)
        result = model.quantizer(z)
        assert result["latent_q"].shape == (BATCH, LATENT_LEN, CFG.latent_dim)
        assert result["code_indices"].shape == (BATCH, LATENT_LEN)
        assert result["commitment_loss"].ndim == 0  # scalar

    def test_index_range(self):
        """离散码索引应在 [0, K-1] 范围内。"""
        model = _make_model()
        z = torch.rand(BATCH, LATENT_LEN, CFG.latent_dim)
        indices = model.quantizer(z)["code_indices"]
        assert indices.min() >= 0
        assert indices.max() < CFG.codebook_size

    def test_commitment_loss_non_negative(self):
        """Commitment loss 应为非负标量。"""
        model = _make_model()
        z = torch.rand(BATCH, LATENT_LEN, CFG.latent_dim)
        loss = model.quantizer(z)["commitment_loss"]
        assert loss.item() >= 0.0

    def test_ema_weight_change(self):
        """EMA 更新后码本权重应发生变化。"""
        model = _make_model()
        old_codebook = model.quantizer.codebook.clone()

        # 必须处于训练模式才会触发 EMA 更新
        model.train()
        z = torch.rand(BATCH, LATENT_LEN, CFG.latent_dim)
        model.quantizer(z)

        diff = (model.quantizer.codebook - old_codebook).abs().max()
        assert diff > 0, "EMA 更新后码本应有变化"

    def test_codebook_usage(self):
        """B=4 时至少 >5%（>25/512）不同码被使用（决议 #14）。"""
        torch.manual_seed(42)
        model = _make_model()
        model.train()
        # 生成与码本同量级的独立高斯潜变量，确保最近邻分配接近均匀
        init_bound = 1.0 / CFG.codebook_size
        z = torch.randn(BATCH, LATENT_LEN, CFG.latent_dim) * init_bound
        indices = model.quantizer(z)["code_indices"]
        unique_codes = indices.unique().numel()
        threshold = int(CFG.codebook_size * 0.05)  # 25
        assert unique_codes > threshold, (
            f"码本使用率过低: {unique_codes}/{CFG.codebook_size} ≤ {threshold}（5% 阈值）"
        )

    def test_decode_from_codes_shape(self):
        """decode_from_codes 输出形状正确。"""
        model = _make_model()
        indices = torch.randint(0, CFG.codebook_size, (BATCH, LATENT_LEN))
        z_q = model.quantizer.decode_from_codes(indices)
        assert z_q.shape == (BATCH, LATENT_LEN, CFG.latent_dim)

    def test_ema_update_does_not_build_autograd_graph(self):
        """回归：EMA 更新不得给持久 buffer 挂 grad_fn。

        buffer 被挂上 grad_fn 会让 autograd 图随训练步数累积，每步泄漏一张
        (B*T, K) 的 one-hot（batch 32 / T_latent 30 / K 512 ≈ 2 MiB/step），
        约 1 万步即撑爆 24GB 显存（见 docs/reports/training-smoke-validation.md 之后的
        全量训练复现）。
        """
        model = _make_model()
        model.train()
        x = _make_input()

        out = model(x)
        (out["reconstructed"].sum() + out["commitment_loss"]).backward()

        quantizer = model.quantizer
        assert quantizer.codebook.grad_fn is None
        assert quantizer._ema_cluster_size.grad_fn is None
        assert quantizer._ema_embed_avg.grad_fn is None

    def test_ema_update_keeps_live_tensors_stable(self):
        """回归：多步前向后存活张量数不增长（无逐步骤累积）。"""
        import gc

        model = _make_model()
        model.train()
        x = _make_input()

        def _cuda_or_cpu_tensors() -> int:
            gc.collect()
            return sum(1 for obj in gc.get_objects() if isinstance(obj, torch.Tensor))

        for _ in range(3):  # 预热，排除首次分配
            out = model(x)
            (out["reconstructed"].sum() + out["commitment_loss"]).backward()
            model.zero_grad()
        baseline = _cuda_or_cpu_tensors()

        for _ in range(5):
            out = model(x)
            (out["reconstructed"].sum() + out["commitment_loss"]).backward()
            model.zero_grad()

        assert _cuda_or_cpu_tensors() <= baseline, "EMA 更新存在逐步骤张量累积"


# ---------------------------------------------------------------------------
# Decoder 测试
# ---------------------------------------------------------------------------


class TestDecoder:
    def test_output_shape(self):
        """Decoder 输出形状应为 (B, T, 52)。"""
        model = _make_model()
        z_q = torch.rand(BATCH, LATENT_LEN, CFG.latent_dim)
        out = model.decoder(z_q)
        assert out.shape == (BATCH, SEQ_LEN, 52), f"期望 (4,90,52)，实际 {out.shape}"

    def test_output_range(self):
        """Decoder 输出值域应为 [0, 1]（Sigmoid 约束）。"""
        model = _make_model()
        z_q = torch.rand(BATCH, LATENT_LEN, CFG.latent_dim)
        out = model.decoder(z_q)
        assert out.min() >= 0.0, f"输出最小值 {out.min():.6f} < 0"
        assert out.max() <= 1.0, f"输出最大值 {out.max():.6f} > 1"


# ---------------------------------------------------------------------------
# VQVAE 端到端测试
# ---------------------------------------------------------------------------


class TestVQVAE:
    def test_forward_shapes(self):
        """端到端前向传播输出形状正确。"""
        model = _make_model()
        x = _make_input()
        out = model(x)
        assert out["reconstructed"].shape == (BATCH, SEQ_LEN, 52)
        assert out["code_indices"].shape == (BATCH, LATENT_LEN)
        assert out["commitment_loss"].ndim == 0
        assert out["latent"].shape == (BATCH, LATENT_LEN, CFG.latent_dim)
        assert out["latent_q"].shape == (BATCH, LATENT_LEN, CFG.latent_dim)

    def test_decode_from_codes(self):
        """decode_from_codes 推理路径：码索引 → Blendshape 序列。"""
        model = _make_model()
        indices = torch.randint(0, CFG.codebook_size, (2, LATENT_LEN))
        recon = model.decode_from_codes(indices)
        assert recon.shape == (2, SEQ_LEN, 52)
        assert recon.min() >= 0.0
        assert recon.max() <= 1.0

    def test_encode(self):
        """encode() 返回离散码索引，形状正确。"""
        model = _make_model()
        x = _make_input(batch=2)
        indices = model.encode(x)
        assert indices.shape == (2, LATENT_LEN)
        assert indices.min() >= 0
        assert indices.max() < CFG.codebook_size

    def test_gradient_flow(self):
        """验证梯度能流过 VQ-VAE（直通估计器生效）。"""
        model = _make_model()
        model.train()
        x = _make_input(batch=2)
        x.requires_grad_(True)

        # 需要手动构造一个受 reconstructed 影响的标量 loss
        out = model(x)
        loss = out["reconstructed"].sum() + out["commitment_loss"]
        loss.backward()

        # 检查 Encoder 参数有梯度
        for name, param in model.encoder.named_parameters():
            assert param.grad is not None, f"Encoder.{name} 无梯度"
            assert param.grad.abs().sum() > 0, f"Encoder.{name} 梯度全零"

        # 码本通过 EMA 更新，不应有 grad
        assert model.quantizer.codebook.grad is None, "码本不应有梯度（EMA 更新）"

    def test_reconstructed_in_range(self):
        """端到端重建值应在 [0, 1] 范围内。"""
        model = _make_model()
        x = _make_input()
        out = model(x)
        recon = out["reconstructed"]
        assert recon.min() >= 0.0
        assert recon.max() <= 1.0


# ---------------------------------------------------------------------------
# 合成数据集测试
# ---------------------------------------------------------------------------


class TestSyntheticDataset:
    def test_shape(self):
        """合成数据集输出形状应为 (seq_len, 52)。"""
        ds = SyntheticBlendshapeDataset(num_samples=8, seq_len=90, seed=42)
        sample = ds[0]
        assert isinstance(sample, torch.Tensor)
        assert sample.shape == (90, 52)

    def test_value_range(self):
        """合成数据值域应在 [0, 1]。"""
        ds = SyntheticBlendshapeDataset(num_samples=8, seq_len=90, seed=42)
        for i in range(len(ds)):
            sample = ds[i]
            assert isinstance(sample, torch.Tensor)
            assert sample.min() >= 0.0, f"样本 {i} 最小值 {sample.min()} < 0"
            assert sample.max() <= 1.0, f"样本 {i} 最大值 {sample.max()} > 1"

    def test_length_divisible_by_3(self):
        """seq_len 必须能被 3 整除。"""
        try:
            SyntheticBlendshapeDataset(num_samples=1, seq_len=91)
            raise AssertionError("应抛出 ValueError")
        except ValueError:
            pass

    def test_deterministic(self):
        """相同 seed 应产生相同数据。"""
        ds1 = SyntheticBlendshapeDataset(num_samples=4, seq_len=90, seed=42)
        ds2 = SyntheticBlendshapeDataset(num_samples=4, seq_len=90, seed=42)
        first, last = ds1[0], ds2[0]
        assert isinstance(first, torch.Tensor)
        assert isinstance(last, torch.Tensor)
        assert torch.allclose(first, last)
        first, last = ds1[-1], ds2[-1]
        assert isinstance(first, torch.Tensor)
        assert isinstance(last, torch.Tensor)
        assert torch.allclose(first, last)
