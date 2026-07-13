# VQ-VAE 实现计划（§10.5 第一批）

> 状态：待 Grilling | 日期：2026-07-13

## Context

按照 §10.5 实现优先级，第一批实现 VQ-VAE 模型 + Dataset。这是整个项目的第一行代码，建立项目基础设施（包结构、Hydra 配置、依赖声明）。VQ-VAE 是表情生成管线中的解码骨干：将离散码索引 → 连续 52 维 Blendshape 序列。

**目标**：VQ-VAE 模型可前向传播，合成数据可加载，测试可验证形状和梯度流。

## 设计决策

| 决策 | 选择 | 理由 |
|------|------|------|
| D_latent | **256** | 对 52 维 Blendshape + K=512 码本的合理平衡 |
| Encoder 压缩 | Conv1d(k=3, s=3, p=0) 精确 3× 降采样 | T 必须能被 3 整除 |
| Decoder 上采样 | ConvTranspose1d(k=3, s=3) 精确 3× 恢复 | 与 Encoder 镜像对称 |
| 激活函数 | **GELU** | 现代标准，比 ReLU 平滑 |
| 码本更新 | **EMA**（衰减 γ=0.99） | VQ-VAE v2 标准，比梯度更新更稳定 |
| 码本初始化 | 在 [-1/K, 1/K] 范围内均匀随机采样 | 标准做法 |
| 直通估计器 | `z + (z_q - z).detach()` | VQ-VAE 标准反向传播 |
| Encoder 最后一层 | 无激活函数（线性输出） | 潜空间需保持无界以进行最近邻量化 |
| Decoder 最后一层 | 无激活函数（线性输出） | L1 loss 驱动输出接近训练数据范围，后处理裁剪 [0,1] |

## 范围

**本次实现**（对应于 §10.5 第一批）：
- `src/models/vq_vae.py` — VQ-VAE 模型（Encoder, Quantizer, Decoder, VQVAE）
- `src/data/dataset.py` — BlendshapeDataset + SyntheticBlendshapeDataset
- `configs/` — Hydra 配置（model/data/training 三组 + 入口）
- `tests/test_vq_vae.py` — 模型测试
- `requirements.txt` / `requirements-dev.txt` — 依赖声明
- 包初始化文件（`__init__.py`）

**不在本次范围**（留到后续批次）：
- `src/training/losses.py` — 损失函数（第四批）
- `src/training/metrics.py` — 评估指标（第四批）
- `src/training/train_vqvae.py` — 训练脚本（第四批）
- 其他模型模块 — 第三批
- 数据管线脚本 — 第二批
- 推理 API — 第五批

## VQ-VAE 架构

### Encoder
```
Input:  (B, T, 52)
Conv1d(52→128, k=7, p=3) → GELU    → (B, T, 128)
Conv1d(128→256, k=3, s=3, p=0) → GELU  → (B, T//3, 256)  [3× temporal compress]
Conv1d(256→256, k=3, p=1)           → (B, T_latent, 256)  [no activation]
```

### Quantizer (Codebook)
```
Input: (B, T_latent, 256)
Codebook: K=512, dim=256, EMA update (γ=0.99), Laplace smoothing (ε=1e-5)
Output: z_q (B, T_latent, 256) + indices (B, T_latent) + commitment_loss scalar

EMA 更新流程：
1. 计算 L2 距离矩阵 → argmin → 分配索引
2. one-hot encode 分配 → cluster_size (K,)
3. ema_cluster_size = γ * ema_cluster_size + (1-γ) * cluster_size
4. embed_sum = one_hot.T @ z_flat → (K, D)
5. ema_embed_avg = γ * ema_embed_avg + (1-γ) * embed_sum
6. Laplace 平滑: smoothed_size = ema_cluster_size + ε * K
7. codebook.weight = ema_embed_avg / smoothed_size
```

### Decoder
```
Input:  (B, T_latent, 256)
Conv1d(256→256, k=3, p=1) → GELU       → (B, T_latent, 256)
ConvTranspose1d(256→128, k=3, s=3) → GELU  → (B, T, 128)  [3× temporal expand]
Conv1d(128→52, k=7, p=3)                → (B, T, 52)     [no activation]
```

### VQVAE（顶层组装）
```python
class VQVAE(nn.Module):
    encoder: VQVAEEncoder
    quantizer: VQVAEQuantizer
    decoder: VQVAEDecoder

    def forward(x: Tensor) -> dict:
        """返回 {"reconstructed", "code_indices", "commitment_loss", "latent", "latent_q"}"""

    def decode_from_codes(indices: Tensor) -> Tensor:
        """推理路径：码索引 → Blendshape 序列"""

    def encode(x: Tensor) -> Tensor:
        """仅返回 code_indices，用于生成 Phase 2 Transformer 训练目标"""
```

## 文件清单

### 1. 依赖声明
- `requirements.txt` — torch>=2.6, hydra-core>=1.3, omegaconf, numpy, tensorboard
- `requirements-dev.txt` — ruff, pytest, pytest-cov

### 2. 包初始化（空文件）
- `src/__init__.py`, `src/models/__init__.py`, `src/data/__init__.py`, `src/training/__init__.py`
- `tests/__init__.py`

### 3. Hydra 配置
- `configs/config.yaml` — 入口，引用 model/data/training 三组
- `configs/model/default.yaml` — VQ-VAE 超参数
- `configs/data/default.yaml` — 数据参数（含合成数据配置）
- `configs/training/default.yaml` — 训练参数骨架

### 4. 核心模型 — `src/models/vq_vae.py`
四个类：VQVAEEncoder, VQVAEQuantizer（含 EMA 缓冲区）, VQVAEDecoder, VQVAE

### 5. 数据集 — `src/data/dataset.py`
- `BlendshapeDataset` — 从 .npy/.pt 文件加载真实数据
- `SyntheticBlendshapeDataset` — 正弦波组合 + 噪声生成伪造序列

### 6. 测试 — `tests/test_vq_vae.py`
- Encoder/Quantizer/Decoder 输出形状
- Quantizer 索引范围 + commitment loss 非负
- EMA 更新后码本权重变化
- VQVAE 端到端形状 + decode_from_codes 推理路径
- 梯度流验证
- 合成数据集形状 + 值域

## 验证方式

```bash
pip install -r requirements.txt -r requirements-dev.txt
ruff check src/ tests/ && ruff format src/ tests/
pytest tests/test_vq_vae.py -v

# 冒烟测试
python -c "
from src.data.dataset import SyntheticBlendshapeDataset
from src.models.vq_vae import VQVAE
ds = SyntheticBlendshapeDataset(num_samples=4, seq_len=90)
x = ds[0].unsqueeze(0)  # (1, 90, 52)
model = VQVAE()
out = model(x)
print(f'In: {x.shape} → Recon: {out[\"reconstructed\"].shape}, Codes: {out[\"code_indices\"].shape}')
# 预期: In: (1,90,52) → Recon: (1,90,52), Codes: (1,30)
"
```

## 潜在风险

| 风险 | 缓解措施 |
|------|---------|
| 码本坍缩（少数码被频繁使用） | EMA + Laplace 平滑；监控 perplexity |
| T 不能被 3 整除 | Dataset 中 pad 到 3 的倍数；Encoder 中 assert 检查 |
| ConvTranspose1d 上采样尺寸不匹配 | 数学保证 k=3,s=3,p=0 时 out=3×in；Decoder 中 assert |
| EMA 缓冲区未保存到 checkpoint | `register_buffer` 确保在 `state_dict()` 中 |
| Decoder 输出超出 [0,1] | 故意不加 sigmoid；L1 loss 驱动输出接近训练数据；推理时 clip |
