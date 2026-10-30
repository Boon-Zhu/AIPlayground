# AGENTS.md

本文件为在本仓库中工作的智能体（Codex, DeepseekHarness, Zcode, Claude等）提供指导。通用规则按模块拆分存放于 `.codex/rules/`，本文件只保留核心约定与索引；开始工作前按需阅读对应模块。回答时尽量使用中文。

## 项目概述

基于 Transformer 的表情生成 AI —— 输入**语音音频 + 台词文本（含角色上下文）**，输出 **Apple ARKit 52 维 Blendshape** 面部表情参数。v0.1 范围：仅中文、单人、写实风格、离线推理。

## 开发环境

- **平台**：WSL2 下 Ubuntu（2026-09-05 确认）。项目与 `.venv` 放在 Linux 文件系统内，不要以 `/mnt/c` 路径运行训练或大批量 I/O
- **网络**：默认中国大陆直连，未配置代理/镜像。**默认不启用代理**；下载优先用已验证镜像，官方源失败且需要代理时**先停下通知用户**
- **GPU**：RTX 5070 Ti Mobile 12GB，CUDA 13.2（2026-09-06 确认）。沙箱内看不到 GPU 属预期；需要 GPU 的步骤在沙箱外以升级权限运行，详见 [.codex/rules/development-environment.md](.codex/rules/development-environment.md)
- **规范**：WSL2 / 网络细节与已验证下载源清单见 [.codex/rules/development-environment.md](.codex/rules/development-environment.md)

## 架构

完整架构图见 [docs/architecture/ModelConstruction.md §10.1](docs/architecture/ModelConstruction.md#101-整体架构图)。
核心流程：音频 → Whisper encoder，文本 → BERT-zh，ASR 对齐 → 对齐嵌入 → Cross-Attention Transformer Decoder → VQ-VAE Decoder → Savitzky-Golay 平滑 → 52 blendshape。

## 规范索引

> 编写代码前务必确认相关规范。

| 源文件 | 内容 | 何时查阅 |
|--------|------|---------|
| [docs/README.md](docs/README.md) | **文档索引**（按任务查找） | **找任何文档时** |
| [GLOSSARY.md](GLOSSARY.md) | **领域术语表**（中英文标准映射） | **任何命名前必须查阅** |
| [docs/standards/CodeStandards.md](docs/standards/CodeStandards.md) | 代码规范 | 编写任何代码前 |
| [docs/architecture/ADR.md](docs/architecture/ADR.md) | 架构决策记录（6 条 ADR） | 架构选型或变更时 |
| [docs/architecture/ModelConstruction.md](docs/architecture/ModelConstruction.md) | 架构设计、模块规格、训练策略 | 理解模块边界或训练流程时 |
| [docs/plans/vq-vae-plan.md](docs/plans/vq-vae-plan.md) | VQ-VAE 计划 + 22 项 Grilling 决议 | 修改 VQ-VAE 时 |
| [docs/plans/mediapipe-plan.md](docs/plans/mediapipe-plan.md) | 数据管线计划 + 33 项 Grilling 决议 | 修改数据管线时 |
| [docs/plans/video-splitter-plan.md](docs/plans/video-splitter-plan.md) | 视频切分计划 + 13 项 Grilling 决议 | 修改 video_splitter 时 |
| [docs/plans/multimodal-dataset-plan.md](docs/plans/multimodal-dataset-plan.md) | 多模态 Dataset 计划 + 12 项决议（B3-25…B3-36） | 修改多模态 Dataset / 数据产物时 |
| [docs/plans/inference-api-plan.md](docs/plans/inference-api-plan.md) | 第五批：推理 API + 后处理（I-1…I-13） | 修改或调用推理 API 时 |
| [docs/plans/emotiontalk-import-plan.md](docs/plans/emotiontalk-import-plan.md) | EmotionTalk 导入计划 + Grilling 决议（E-1…） | 修改 EmotionTalk 导入或 data/raw 契约时 |
| [.codex/rules/project-structure.md](.codex/rules/project-structure.md) | 目录结构 | 定位文件/模块时 |
| [.codex/rules/development-commands.md](.codex/rules/development-commands.md) | 开发命令（lint / test / CLI / 训练） | 执行任何命令前 |
| [.codex/rules/development-environment.md](.codex/rules/development-environment.md) | 开发环境：WSL2、网络/代理策略、已验证下载源 | 涉及下载/联网或环境相关操作前 |
| [.codex/rules/implementation-status.md](.codex/rules/implementation-status.md) | 实现状态与已完成文件清单 | 了解进度或修改已有文件前 |
| [.codex/rules/smoke-test.md](.codex/rules/smoke-test.md) | VQ-VAE 冒烟测试 | 验证模型端到端时 |

常用命令：`ruff check src/ tests/`、`ruff format src/ tests/`、`pyright src/ tests/`、`pytest tests/ -v`。

### ⚠️ GLOSSARY.md —— 命名唯一权威来源

GLOSSARY.md 定义本项目**标准术语映射**。所有变量名、类名、注释、文档字符串、commit message 必须使用其标准术语，禁止自创别名（违反即 blocking）。关键术语：Blendshape / 离散码 / 码本 / 时间对齐信号 / LLM 文本摘要 / 当前台词 / 对话上下文 / 角色概述。

## 硬性约束

- **配置**：Hydra 管理，4 组（`model/`、`data/`、`pipeline/`、`training/`），禁止硬编码参数
- **格式化**：提交前必须通过 `ruff check` + `ruff format`
- **类型注解**：所有 `nn.Module.forward()` 方法必须标注参数和返回值类型
- **Git**：`main` → `develop` → `feature/xxx`，提交格式 `<类型>: <简述>`

## Codex 工作约定

- **命名**：涉及领域术语前先读 GLOSSARY.md；术语有歧义时按 domain-modeling 技能处理
- **设计压力测试**：方案/计划需要推敲时使用 `grilling` 或 `grill-with-docs` 技能（逐个提问、给出推荐答案）
- **领域建模**：维护 GLOSSARY.md 与 docs/adr/ 时使用 `domain-modeling` 技能
- **云端跑批**：在 AutoDL 实例上验环境、传数据、跑训练或推理、收尾（取回产物/保存镜像/关机释放）时使用 `autodl-cloud-run` 技能；版本、速度、费用等实测事实见 [.codex/rules/development-environment.md](.codex/rules/development-environment.md)
- **权限**：执行策略见 [.codex/execpolicy.rules](.codex/execpolicy.rules)，审批与沙箱设置见 [.codex/config.toml](.codex/config.toml)
- **Claude 侧维护（暂缓）**：2026-09-05 起暂停维护 `CLAUDE.md` 与 `.claude/`，CLAUDE.md指向当前文件，规范以本文件与 `.codex/rules/` 为唯一权威；恢复使用 Claude Code 时再一次性全量同步，并恢复双向维护约定

## 实现状态

**第一批（VQ-VAE + Dataset）✅** 2026-07-17 ｜ **第二批（数据管线）✅** 2026-07-28 ｜ **第三批前半（Whisper 音频编码器 + BERT-zh 文本编码器 + 时间对齐嵌入层）✅** 2026-08-15 ｜ **第三批后半（Fusion Transformer + 主模型组装）✅** 2026-08-22 ｜ **第三批收尾（多模态 Dataset）✅** 2026-08-26｜ **真实数据冒烟测试✅** 2026-08-28 ｜ **第四批（训练脚本）✅** 2026-08-31 ｜ **EmotionTalk 导入（data/raw）✅** 2026-09-05 ｜ **CN-CVS/Speech 导入（data/raw，10.02h）✅** 2026-09-14 ｜ **第五批（推理 API + 后处理）✅** 2026-10-05

v0.1 五批全部完成，**第六批（推理验收可视化）✅ 2026-10-08**。测试总计 747 项（746 默认通过 + 1 项需真实权重的 opt-in 集成测试）。详细清单见 [.codex/rules/implementation-status.md](.codex/rules/implementation-status.md)。
