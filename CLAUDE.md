# CLAUDE.md

本文件为 Claude Code 在本仓库中工作时提供指导。

## 项目概述

基于 Transformer 的表情生成 AI —— 输入**语音音频 + 台词文本（含角色上下文）**，输出 **Apple ARKit 52 维 Blendshape** 面部表情参数。v0.1 范围：仅中文、单人、写实风格、离线推理。

## 开发命令

```bash
# 代码质量
ruff check src/ tests/                   # Lint 检查
ruff format src/ tests/                  # 自动格式化
pyright src/ tests/                      # 类型检查

# 运行测试
pytest tests/ -v                         # 全量测试
pytest tests/test_vq_vae.py -v           # VQ-VAE 测试（19 项）

# 冒烟测试（无需真实数据，验证 VQ-VAE 端到端）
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
model = VQVAE(cfg)
out = model(ds[0].unsqueeze(0))
print(f'In: (1,90,52) → Recon: {out[\"reconstructed\"].shape}, Codes: {out[\"code_indices\"].shape}')
"

# 训练（Hydra 驱动，配置文件见 configs/）— 第四批实现
python -m src.training.train_vqvae       # 阶段1：VQ-VAE 预训练
python -m src.training.train_transformer # 阶段2：Transformer 训练

# 命令行覆盖配置
python -m src.training.train_vqvae model.d_model=512 data.batch_size=16
```

## 架构

```
音频(.wav 16kHz) → Whisper large-v3 encoder → 音频特征 (T×D)
长文本 → DeepSeek API 摘要 → BERT-zh [CLS] → 文本嵌入 (1×D)
ASR 对齐 JSON → 对齐嵌入层 ───────────────→ 时间对齐信号
                         ↓
           Cross-Attention Transformer Decoder（6层, d=512）
                         ↓
           VQ-VAE Decoder（码本 K=512, 每码覆盖 3 帧）
                         ↓
           Savitzky-Golay 平滑 → ARKit 52 blendshape（30 FPS）
```

## 规范文档索引

> 以下内容在 CLAUDE.md 中仅保留硬性约束，完整规范见源文件。编写代码前务必确认相关规范。

| 源文件 | 内容 | 何时查阅 |
|--------|------|---------|
| [CONTEXT.md](CONTEXT.md) | **领域术语表**（中英文标准映射） | **任何新文件/变量/类命名前必须查阅** |
| [docs/CodeStandards.md](docs/CodeStandards.md) | 代码规范（目录结构、配置、类型注解、命名、Git、测试） | 编写任何代码前 |
| [docs/ADR.md](docs/ADR.md) | 架构决策记录（3 条 ADR） | 涉及架构选型或变更时 |
| [docs/ModelConstruction.md](docs/ModelConstruction.md) | 完整架构设计、模块规格、训练策略 | 理解模块边界或训练流程时 |
| [docs/vq-vae-plan.md](docs/vq-vae-plan.md) | VQ-VAE 实现计划 + 22 项 Grilling 决议 | 修改 VQ-VAE 或查阅设计决策时 |

### ⚠️ CONTEXT.md —— 命名唯一权威来源

CONTEXT.md 定义了本项目的**标准术语映射**。所有代码中的变量名、类名、注释、文档字符串、commit message 必须使用 CONTEXT.md 中的标准术语，禁止自创别名。违反此规则是代码审查的 blocking 问题。关键术语：Blendshape / 离散码 / 码本 / 时间对齐信号 / LLM 文本摘要 / 当前台词 / 对话上下文 / 角色概述。

### 硬性约束（违反即不合规）

- **配置**：Hydra 管理，3 组（`model/`、`data/`、`training/`），禁止硬编码参数
- **格式化**：提交前必须通过 `ruff check` + `ruff format`
- **类型注解**：所有 `nn.Module.forward()` 方法必须标注参数和返回值类型
- **Git**：`main` → `develop` → `feature/xxx`，提交格式 `<类型>: <简述>`

## 实现状态

**第一批（VQ-VAE + Dataset）已完成 ✅** | 日期：2026-07-17

实现计划及 22 项设计决议详见 [docs/vq-vae-plan.md](docs/vq-vae-plan.md)。

### 已完成文件

| 文件 | 内容 |
|------|------|
| `src/models/vq_vae.py` | `_VQVAEEncoder` / `_VQVAEQuantizer` / `_VQVAEDecoder` / `VQVAE`，5层残差，K=512，EMA 码本 |
| `src/data/dataset.py` | `BlendshapeDataset`（滑动窗口） + `SyntheticBlendshapeDataset`（正弦波+噪声，seed 可配置） |
| `configs/config.yaml` | Hydra 入口，引用 model/data/training |
| `configs/model/default.yaml` | VQ-VAE 超参数（52 / 256 / 512 / EMA 0.99 / GELU） |
| `configs/data/default.yaml` | 数据参数（30 FPS, seq_len=90, stride=45, 合成数据配置） |
| `configs/training/default.yaml` | 训练参数（epochs=100, lr=1e-4, AdamW, cosine scheduler）— 文档用途，桥接代码留待第四批 |
| `tests/test_vq_vae.py` | 19 项测试（形状 / 量化 / EMA / 码本使用率 / 梯度流 / 合成数据） |
| `requirements.txt` / `requirements-dev.txt` | torch>=2.6, hydra-core>=1.3, omegaconf, numpy / ruff, pytest, pytest-cov |

### 待实现（按 §10.5 顺序）

1. ~~VQ-VAE + Dataset（最小闭环：blendshape 重建）~~ ✅
2. **数据管线**（MediaPipe 提取、ASR 对齐、LLM 摘要）— 下一批
3. **其余模型**（Whisper、BERT-zh、Fusion、主模型组装）
4. **训练脚本**（损失函数、评估指标、训练循环）
5. **推理 API + 后处理**
