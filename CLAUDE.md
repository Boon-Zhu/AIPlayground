# CLAUDE.md

本文件为 Claude Code (claude.ai/code) 在本仓库中工作时提供指导。

## 项目概述

基于 Transformer 的表情生成 AI —— 输入**语音音频 + 台词文本（含角色上下文）**，输出 **Apple ARKit 52 维 Blendshape** 面部表情参数。v0.1 范围：仅中文、单人、写实风格、离线推理。

## 开发命令

```bash
# 代码质量（Ruff）
ruff check src/ tests/
ruff format src/ tests/

# 运行测试
pytest tests/ -v
pytest tests/test_vq_vae.py -v          # 单个测试文件

# 训练（Hydra 驱动，配置文件见 configs/）
python -m src.training.train_vqvae       # 阶段1：VQ-VAE 预训练
python -m src.training.train_transformer # 阶段2：Transformer 训练

# 命令行覆盖配置
python -m src.training.train_vqvae model.d_model=512 data.batch_size=16
```

## 项目目录结构

```
transformer_demo/
├── src/
│   ├── data/                    # 数据处理管线
│   │   ├── preprocess.py        # 视频切分、音频分离 (demucs)
│   │   ├── asr_align.py         # Qwen3-ASR-1.7B 词级对齐
│   │   ├── blendshape_extract.py # MediaPipe Face Mesh 提取
│   │   ├── text_summarize.py    # 远程 LLM API 文本摘要
│   │   └── dataset.py           # PyTorch Dataset + collate
│   ├── models/
│   │   ├── audio_encoder.py     # Whisper large-v3 encoder + 投影
│   │   ├── text_encoder.py      # bert-base-chinese encoder
│   │   ├── alignment.py         # 时间对齐嵌入层
│   │   ├── fusion.py            # Cross-Attention Transformer Decoder
│   │   ├── vq_vae.py            # VQ-VAE (encoder + codebook + decoder)
│   │   └── model.py             # 主模型 BlendshapeGenerator 组装
│   ├── training/
│   │   ├── train_vqvae.py       # 阶段1：VQ-VAE 预训练
│   │   ├── train_transformer.py # 阶段2：Transformer 训练
│   │   ├── losses.py            # 损失函数集合
│   │   └── metrics.py           # 评估指标 (MSE, MAE, Velocity)
│   └── inference/
│       └── api.py               # Python 推理 API
├── configs/                     # Hydra 配置 (model / data / training 三组)
│   ├── config.yaml              # Hydra 入口
│   ├── model/
│   │   └── default.yaml         # 模型架构超参数
│   ├── data/
│   │   └── default.yaml         # 数据管线参数
│   └── training/
│       └── default.yaml         # 训练超参数 (epochs, lr, batch_size, optimizer)
├── tests/                       # pytest 测试 (镜像 src/ 结构)
│   ├── test_audio_encoder.py
│   ├── test_text_encoder.py
│   ├── test_fusion.py
│   ├── test_vq_vae.py
│   └── test_dataset.py
├── scripts/                     # 工具脚本
├── docs/                        # 项目文档
│   ├── ModelConstruction.md     # 需求 + 架构设计
│   ├── CodeStandards.md         # 代码规范
│   ├── ADR.md                   # 架构决策记录
│   └── 基于长上下文的和语音的表情生成AI.md
├── requirements.txt
├── requirements-dev.txt
└── README.md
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

### 关键决策（详见 `docs/ADR.md`）
- **音频特征**：离线预提取 Whisper large-v3，训练时不计算梯度（v0.2+ 切换为在线可微调）
- **文本嵌入**：bert-base-chinese 单 `[CLS]` 向量池化（非 token 序列）
- **融合方式**：标准 6 层 Transformer Decoder，每层均有 Cross-Attention（音频 attend 文本嵌入+对齐信号）
- **对齐信号**：Qwen3-ASR-1.7B 词级时间戳，编码后与文本嵌入拼接作为 Cross-Attention K/V

### 训练三阶段
1. **VQ-VAE 预训练**：仅 blendshape 序列重建（L1 + Velocity + Commitment）
2. **Transformer 训练**：从音频+文本预测离散码索引（CE + Velocity），VQ-VAE 冻结
3. **端到端微调**（可选）：解冻全部组件，低学习率联合训练

## 规范文档索引

> 以下内容在 CLAUDE.md 中仅保留硬性约束，完整规范见源文件。编写代码前务必确认相关规范。

| 源文件 | 内容 | 何时查阅 |
|--------|------|---------|
| [CONTEXT.md](CONTEXT.md) | **领域术语表**（中英文标准映射） | **任何新文件/变量/类命名前必须查阅** |
| [docs/CodeStandards.md](docs/CodeStandards.md) | 代码规范（目录结构、配置、类型注解、命名、Git、测试） | 编写任何代码前 |
| [docs/ADR.md](docs/ADR.md) | 架构决策记录（3 条 ADR） | 涉及架构选型或变更时 |
| [docs/ModelConstruction.md](docs/ModelConstruction.md) | 完整架构设计、模块规格、训练策略 | 理解模块边界或训练流程时 |

### ⚠️ CONTEXT.md —— 命名唯一权威来源

CONTEXT.md 定义了本项目的**标准术语映射**。所有代码中的变量名、类名、注释、文档字符串、commit message 必须使用 CONTEXT.md 中的标准术语，禁止自创别名。违反此规则是代码审查的 blocking 问题。关键术语：Blendshape / 离散码 / 码本 / 时间对齐信号 / LLM 文本摘要 / 当前台词 / 对话上下文 / 角色概述。

### 硬性约束（违反即不合规）

- **配置**：Hydra 管理，3 组（`model/`、`data/`、`training/`），禁止硬编码参数
- **格式化**：提交前必须通过 `ruff check` + `ruff format`
- **类型注解**：所有 `nn.Module.forward()` 方法必须标注参数和返回值类型
- **Git**：`main` → `develop` → `feature/xxx`，提交格式 `<类型>: <简述>`

## 实现状态

**规划阶段已完成，尚未开始编写代码。** 实现顺序（详见 `docs/ModelConstruction.md` §10.5）：

1. VQ-VAE + Dataset（最小闭环：blendshape 重建）
2. 数据管线（MediaPipe 提取、ASR 对齐、LLM 摘要）
3. 其余模型（Whisper、BERT-zh、Fusion、主模型组装）
4. 训练脚本（损失函数、评估指标、训练循环）
5. 推理 API + 后处理
