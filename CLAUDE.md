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

## 关键文件

| 文件 | 用途 |
|------|------|
| `docs/ModelConstruction.md` | 完整架构、模块规格、训练策略、目录结构 |
| `docs/CodeStandards.md` | Python 版本、Hydra 配置、Ruff、类型注解、命名规范、Git 工作流、测试要求 |
| `docs/ADR.md` | 架构决策记录（3 条 ADR） |
| `CONTEXT.md` | 领域术语表 —— 中英文标准术语映射 |

## 代码规范（摘自 docs/CodeStandards.md）

- **Python 3.13.2+**，PyTorch 2.6+，CUDA 12.8
- **配置管理**：Hydra，3 组（`model/`、`data/`、`training/`），禁止硬编码参数
- **格式化**：Ruff（零配置）。提交前必须通过 `ruff check` + `ruff format`
- **类型注解**：所有公开函数和 `nn.Module.forward()` 方法必须标注
- **命名**：文件/变量 `snake_case`，类 `PascalCase`，常量 `UPPER_SNAKE`
- **Git**：`main`（稳定）→ `develop`（开发主线）→ `feature/xxx`。提交格式：`<类型>: <简述>`
- **日志**：TensorBoard 记录实验指标，Python `logging` 模块输出运行日志
- **测试**：pytest，`tests/` 目录镜像 `src/` 结构

## 领域术语（摘自 CONTEXT.md）

| 术语 | 含义 |
|------|------|
| **Blendshape / 面部控形参数** | 模型唯一输出：52 维 ARKit 参数，值域 0~1 |
| **面部动画** | 外部渲染引擎驱动后的可见结果，不在本模型职责范围内 |
| **离散码 / 码本** | VQ-VAE 的离散索引序列和 K=512 个可学习嵌入向量 |
| **时间对齐信号** | ASR 生成的词级时间戳 `[{start, end, text}]`，编码后注入 Cross-Attention |
| **LLM 文本摘要** | DeepSeek API → 结构化 JSON（emotion + traits + context，≤512 tokens） |
| **当前台词** | 角色正在说的那句对白文本 |
| **对话上下文** | 当前台词前后各 2~3 句相邻对白 |
| **角色概述** | 结构化 JSON：name, traits, current_emotion, background, notes |

## 实现状态

**规划阶段已完成，尚未开始编写代码。** 实现顺序（见 `docs/ModelConstruction.md` §10.5）：

1. VQ-VAE + Dataset（最小闭环：blendshape 重建）
2. 数据管线（MediaPipe 提取、ASR 对齐、LLM 摘要）
3. 其余模型（Whisper、BERT-zh、Fusion、主模型组装）
4. 训练脚本（损失函数、评估指标、训练循环）
5. 推理 API + 后处理
