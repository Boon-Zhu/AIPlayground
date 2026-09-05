# CLAUDE.md

> ⚠️ **维护状态（2026-09-05）**：本文件与 `.claude/` 已暂停维护，内容可能滞后。规范以 [AGENTS.md](AGENTS.md) 与 `.codex/rules/` 为唯一权威；恢复使用 Claude Code 时再一次性同步更新。

本文件为 Claude Code 在本仓库中工作时提供指导。

## 项目概述

基于 Transformer 的表情生成 AI —— 输入**语音音频 + 台词文本（含角色上下文）**，输出 **Apple ARKit 52 维 Blendshape** 面部表情参数。v0.1 范围：仅中文、单人、写实风格、离线推理。

## 开发命令

```bash
# 代码质量
ruff check src/ tests/                   # Lint 检查
ruff format src/ tests/                  # 自动格式化
pyright src/ tests/                      # 类型检查

# 测试
pytest tests/ -v                         # 全量测试（201 项）
# 冒烟测试（VQ-VAE 端到端，无需真实数据）见 .claude/rules/smoke-test.md

# 数据管线 CLI
python -m src.data.blendshape_extract video.mp4 -o blendshape.npy
python -m src.data.asr_align audio.wav -t "台词文本" -o alignment.json
python -m src.data.text_summarize -l "台词" -c "上下文" -r "角色概述"
python -m src.data.preprocess data/raw/ -o data/processed/  # 批量预处理编排器
python -m src.data.feature_extract data/processed/ --vqvae-checkpoint models/vqvae.pt  # 离线特征提取（音频特征 + 离散码）
python -m src.data.video_splitter segments.json -o data/raw/  # 视频切分（源在 manifest 内指定，Q13）

# 训练（Hydra 驱动）
python -m src.training.train_vqvae       # 阶段1：VQ-VAE 预训练
python -m src.training.train_transformer # 阶段2：Transformer 训练
```

## 架构

完整架构图见 [docs/ModelConstruction.md §10.1](docs/ModelConstruction.md#101-整体架构图)。
核心流程：音频 → Whisper encoder，文本 → BERT-zh，ASR 对齐 → 对齐嵌入 → Cross-Attention Transformer Decoder → VQ-VAE Decoder → Savitzky-Golay 平滑 → 52 blendshape。

## 规范文档索引

> 编写代码前务必确认相关规范。

| 源文件 | 内容 | 何时查阅 |
|--------|------|---------|
| [CONTEXT.md](CONTEXT.md) | **领域术语表**（中英文标准映射） | **任何新文件/变量/类命名前必须查阅** |
| [docs/CodeStandards.md](docs/CodeStandards.md) | 代码规范（目录结构、配置、类型注解、命名、Git、测试） | 编写任何代码前 |
| [docs/ADR.md](docs/ADR.md) | 架构决策记录（6 条 ADR） | 涉及架构选型或变更时 |
| [docs/ModelConstruction.md](docs/ModelConstruction.md) | 完整架构设计、模块规格、训练策略 | 理解模块边界或训练流程时 |
| [docs/vq-vae-plan.md](docs/vq-vae-plan.md) | VQ-VAE 实现计划 + 22 项 Grilling 决议 | 修改 VQ-VAE 或查阅设计决策时 |
| [docs/MediaPipe-plan.md](docs/MediaPipe-plan.md) | 数据管线实现计划 + 33 项 Grilling 决议 | 修改数据管线或查阅设计决策时 |
| [docs/video-splitter-plan.md](docs/video-splitter-plan.md) | 视频切分实现计划 + 13 项 Grilling 决议 | 修改 video_splitter 或查阅设计决策时 |
| [docs/multimodal-dataset-plan.md](docs/multimodal-dataset-plan.md) | 多模态 Dataset 实现计划 + 12 项决议（B3-25…B3-36） | 修改多模态 Dataset 或数据产物时 |
| [docs/emotiontalk-import-plan.md](docs/emotiontalk-import-plan.md) | EmotionTalk 导入实现计划 + Grilling 决议（E-1…） | 修改 EmotionTalk 导入或 data/raw 契约时 |

### ⚠️ CONTEXT.md —— 命名唯一权威来源

CONTEXT.md 定义了本项目的**标准术语映射**。所有代码中的变量名、类名、注释、文档字符串、commit message 必须使用 CONTEXT.md 中的标准术语，禁止自创别名。违反此规则是代码审查的 blocking 问题。关键术语：Blendshape / 离散码 / 码本 / 时间对齐信号 / LLM 文本摘要 / 当前台词 / 对话上下文 / 角色概述。

### 硬性约束

- **配置**：Hydra 管理，4 组（`model/`、`data/`、`pipeline/`、`training/`），禁止硬编码参数
- **格式化**：提交前必须通过 `ruff check` + `ruff format`
- **类型注解**：所有 `nn.Module.forward()` 方法必须标注参数和返回值类型
- **Git**：`main` → `develop` → `feature/xxx`，提交格式 `<类型>: <简述>`

## 实现状态

**第一批（VQ-VAE + Dataset）✅** | 2026-07-17 | 详见 [docs/vq-vae-plan.md](docs/vq-vae-plan.md)
**第二批（数据管线）✅** | 2026-07-28 | 详见 [docs/MediaPipe-plan.md](docs/MediaPipe-plan.md)
**第三批前半（Whisper 音频编码器 + BERT-zh 文本编码器 + 时间对齐嵌入层）✅** | 2026-08-15 | 详见 [docs/model-encoders-plan.md](docs/model-encoders-plan.md)
**第三批后半（Fusion Transformer + 主模型组装）✅** | 2026-08-22 | 详见 [docs/fusion-model-plan.md](docs/fusion-model-plan.md)
**第三批收尾（多模态 Dataset）✅** | 2026-08-26 | 详见 [docs/multimodal-dataset-plan.md](docs/multimodal-dataset-plan.md)
**第四批（训练脚本）✅** | 2026-08-31 | 详见 [docs/training-scripts-plan.md](docs/training-scripts-plan.md)

已完成文件清单见 [.claude/rules/implementation-status.md](.claude/rules/implementation-status.md)。

### 待实现

1. ~~VQ-VAE + Dataset~~ ✅
2. ~~数据管线（MediaPipe 提取、ASR 对齐、LLM 摘要）~~ ✅
3. ~~多模态 Dataset~~（§10.5.1 次序 3）✅
4. ~~训练脚本~~（损失函数、评估指标、训练循环）✅
5. **推理 API + 后处理**

### 测试总计：237 项（`pytest tests/ -v` 实测；第四批新增：9 losses + 5 metrics + 8 train_vqvae + 8 train_transformer + 4 dataset）
