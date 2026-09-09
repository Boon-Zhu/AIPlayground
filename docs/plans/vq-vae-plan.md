# VQ-VAE 实现计划（§10.5 第一批）

> 状态：Grilling 全部完成 | 日期：2026-07-13

## Context

按照 §10.5 实现优先级，第一批实现 VQ-VAE 模型 + Dataset。这是整个项目的第一行代码，建立项目基础设施（包结构、Hydra 配置、依赖声明）。VQ-VAE 是表情生成管线中的解码骨干：将离散码索引 → 连续 52 维 Blendshape 序列。

**目标**：VQ-VAE 模型可前向传播，合成数据可加载，测试可验证形状和梯度流。

## Grilling 决议（2026-07-13）

| # | 问题 | 决议 |
|---|------|------|
| 1 | Encoder 深度 | 5 层残差结构（替换原 3 层简单 Conv1d） |
| 2 | Decoder 输出 | 加 Sigmoid，严格约束到 [0,1] |
| 3 | ResBlock Normalization | 不加任何 Norm（仅 5 层，风险可控） |
| 4 | EMA + Commitment Loss | 两者保留，互补关系（EMA 更新码本，Commitment 拉编码器） |
| 5 | 合成数据集策略 | 正弦波叠加 + 噪声，不做通道间相关性建模 |
| 6 | 配置粒度 | 平铺键（Option A），不嵌套 encoder/decoder 子组 |
| 7 | 文件组织 | 单文件 `vq_vae.py`，4 个类（Encoder/Quantizer/Decoder 加 `_` 前缀） |
| 8 | 码本初始化 | 随机 Uniform(-1/K, 1/K) |
| 9 | encode() API | 保留，为 Phase 2 预留 |
| 10 | VQVAE 构造函数 | 接受 `DictConfig`（OmegaConf），测试中用 `OmegaConf.create()` 构造 |
| 11 | tensorboard 依赖 | 本批次移除，第四批加回 |
| 12 | 合成数据集确定性 | seed=42，由 `configs/data/default.yaml` 管理（`synthetic.seed`） |
| 13 | 变长序列处理 | 滑动窗口（T=90, stride=45），短序列 zero-pad。不记录 ADR |
| 14 | 测试中码本使用率阈值 | B=4 时 >5%（>25/512 个码），单步冒烟验证 |
| 15 | ResBlock 内部参数 | k=3，无 dropout，内部通道与输出通道一致 |
| 16 | 配置键结构 | Encoder/Decoder 内部结构硬编码，代码中加注释提醒 |
| 17 | 训练配置 | 创建完整 `configs/training/default.yaml`，作为已确认参数的文档 |
| 18 | Commitment Loss 位置 | Quantizer 内部计算。不记录 ADR |
| 19 | 冒烟测试配置 | 手写 `OmegaConf.create()`，不依赖 Hydra 文件加载 |
| 20 | 训练超参数默认值 | epochs=100, lr=1e-4, batch_size=32, AdamW(β=[0.9,0.999], wd=1e-4), grad_clip=1.0, cosine(warmup=1000, min=1e-6) |
| 21 | 数据文件形状约定 | `.npy/.pt` 存储 `(T, 52)`，`__getitem__` 直接返回 |
| 22 | `activation` 配置键 | 保留在 YAML（视为顶层架构选择而非内部细节），不违反决议 #16 |

## 设计决策

| 决策 | 选择 | 理由 |
|------|------|------|
| D_latent | **256** | 对 52 维 Blendshape + K=512 码本的合理平衡 |
| Encoder 压缩 | ResBlock(stride=3) 精确 3× 降采样（5 层残差结构） | T 必须能被 3 整除 |
| Decoder 上采样 | ResBlock(transpose=True, stride=3) 精确 3× 恢复 | 与 Encoder 镜像对称 |
| 激活函数 | **GELU** | 现代标准，比 ReLU 平滑 |
| 码本更新 | **EMA**（衰减 γ=0.99） | VQ-VAE v2 标准，比梯度更新更稳定 |
| 码本初始化 | 在 [-1/K, 1/K] 范围内均匀随机采样 | 标准做法 |
| 直通估计器 | `z + (z_q - z).detach()` | VQ-VAE 标准反向传播 |
| Encoder 最后一层 | 无激活函数（线性输出） | 潜空间需保持无界以进行最近邻量化 |
| Decoder 最后一层 | **Sigmoid** | 严格约束输出到 [0,1]（ARKit 硬性值域）；实际 Blendshape 值远离 0/1 极端，梯度饱和风险低 |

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

> **决议 #16**：Encoder/Decoder 的内部通道数、层数、kernel_size 硬编码在代码中，不在 YAML 中暴露。代码文件顶部和硬编码处须加注释：`# 架构参数硬编码，如需调整在此修改`。

### Encoder（5 层残差结构）
```
Input:  (B, T, 52)
Conv1d(52→128, k=7, p=3) → GELU         → (B, T, 128)
ResBlock(128→256, stride=3)              → (B, T//3, 256)  [3× downsample + skip]
ResBlock(256→256, stride=1)              → (B, T//3, 256)
ResBlock(256→256, stride=1)              → (B, T//3, 256)
Conv1d(256→256, k=3, p=1)                → (B, T_latent, 256)  [no activation]

ResBlock = Conv1d(k=3, p=1) → GELU → Conv1d(k=3, p=1) + skip（无 Norm, 无 Dropout）
  内部 Conv1d 通道与 block 输出通道一致（决议 #15）
  下采样时 skip 使用 1×1 Conv1d(stride=3) 匹配维度
```

### Quantizer (Codebook)
```
Input: (B, T_latent, 256)
Codebook: K=512, dim=256, EMA update (γ=0.99), Laplace smoothing (ε=1e-5)
Commitment loss: `MSE(z, z_q.detach())` 在 Quantizer 内部计算（决议 #18）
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

### Decoder（5 层残差结构，Encoder 镜像）
```
Input:  (B, T_latent, 256)
Conv1d(256→256, k=3, p=1) → GELU            → (B, T_latent, 256)
ResBlock(256→256, stride=1)                  → (B, T_latent, 256)
ResBlock(256→256, stride=1)                  → (B, T_latent, 256)
ResBlock(256→128, stride=3, transpose=True)  → (B, T, 128)  [3× upsample + skip]
Conv1d(128→52, k=7, p=3) → Sigmoid           → (B, T, 52)   [constrained to [0,1]]

ResBlock 上采样时使用 ConvTranspose1d(k=3, s=3) + 1×1 ConvTranspose1d(k=1, s=3) skip（无 Norm, 无 Dropout，决议 #15）
```

### VQVAE（顶层组装）
```python
class VQVAE(nn.Module):
    encoder: _VQVAEEncoder
    quantizer: _VQVAEQuantizer
    decoder: _VQVAEDecoder

    def __init__(self, cfg: DictConfig) -> None:
        """从 Hydra DictConfig 读取所有参数，无默认值（配置集中管理）。"""

    def forward(x: Tensor) -> dict:
        """返回 {"reconstructed", "code_indices", "commitment_loss", "latent", "latent_q"}"""

    def decode_from_codes(indices: Tensor) -> Tensor:
        """推理路径：码索引 → Blendshape 序列"""

    def encode(x: Tensor) -> Tensor:
        """仅返回 code_indices，用于生成 Phase 2 Transformer 训练目标"""
```

## 文件清单

### 1. 依赖声明
- `requirements.txt` — torch>=2.6, hydra-core>=1.3, omegaconf, numpy
- `requirements-dev.txt` — ruff, pytest, pytest-cov

### 2. 包初始化（空文件）
- `src/__init__.py`, `src/models/__init__.py`, `src/data/__init__.py`, `src/training/__init__.py`
- `tests/__init__.py`

### 3. Hydra 配置
- `configs/config.yaml` — 入口，引用 model/data/training 三组
- `configs/model/default.yaml` — VQ-VAE 关键超参数（n_blendshape=52, latent_dim=256, codebook_size=512, commitment_cost=0.25, ema_decay=0.99, ema_epsilon=1e-5, activation="gelu"）。Encoder/Decoder 内部通道数和层数硬编码在代码中（决议 #16）
- `configs/data/default.yaml` — 数据参数：fps=30, seq_len=90, stride=45（滑动窗口）, 合成数据配置（enabled, num_samples, noise_std, seed=42）
- `configs/training/default.yaml` — 完整训练参数：epochs=100, lr=1e-4, batch_size=32, optimizer=adamw (β=[0.9,0.999], weight_decay=1e-4), grad_clip_norm=1.0, lr_scheduler=cosine (warmup=1000, min=1e-6)。Loss weights: l1=1.0, velocity=10.0, commitment=0.25。作为已确认参数的文档记录（决议 #17, #20）

### 4. 核心模型 — `src/models/vq_vae.py`
四个类：`_VQVAEEncoder`, `_VQVAEQuantizer`（含 EMA 缓冲区，内部计算 commitment loss）, `_VQVAEDecoder`, `VQVAE`（加 `_` 前缀标记为内部类）

### 5. 数据集 — `src/data/dataset.py`
- `BlendshapeDataset` — 从 .npy/.pt 文件加载真实数据。文件形状约定为 `(T, 52)`（决议 #21）。变长序列用滑动窗口处理（窗口 T=90, stride=45, 50% overlap），短序列 zero-pad 到 T（决议 #13）
- `SyntheticBlendshapeDataset` — 正弦波组合 + 噪声生成伪造序列。seed=42 由 `data.synthetic.seed` 管理，保证测试可复现（决议 #12）

### 6. 测试 — `tests/test_vq_vae.py`
- Encoder/Quantizer/Decoder 输出形状
- Quantizer 索引范围（[0, K-1]）+ commitment loss 非负
- EMA 更新后码本权重变化
- **码本使用率**：B=4 时至少 >5%（>25/512）不同码被使用（决议 #14）
- VQVAE 端到端形状 + decode_from_codes 推理路径
- 梯度流验证（参数 grad 非 None 且非全零）
- 合成数据集形状 + 值域 [0,1] + 长度可被 3 整除

## 验证方式

```bash
pip install -r requirements.txt -r requirements-dev.txt
ruff check src/ tests/ && ruff format src/ tests/
pytest tests/test_vq_vae.py -v

# 冒烟测试
python -c "
from omegaconf import OmegaConf
from src.data.dataset import SyntheticBlendshapeDataset
from src.models.vq_vae import VQVAE

cfg = OmegaConf.create({
    'n_blendshape': 52, 'latent_dim': 256, 'codebook_size': 512,
    'commitment_cost': 0.25, 'ema_decay': 0.99, 'ema_epsilon': 1e-5,
    'activation': 'gelu',
})
ds = SyntheticBlendshapeDataset(num_samples=4, seq_len=90, seed=42)
x = ds[0].unsqueeze(0)  # (1, 90, 52)
model = VQVAE(cfg)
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
| Decoder 输出超出 [0,1] | Sigmoid 天然约束；极端值梯度饱和风险低（Blendshape 通常在 0.1~0.8） |

