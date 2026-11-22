# AGENTS.md

本文件为在本仓库中工作的智能体提供核心约束与目录导航。回答时尽量使用中文。

## 项目概述

基于 Transformer 的表情生成 AI：输入语音音频、当前台词、对话上下文与角色概述，输出 Apple ARKit 52 维 Blendshape。v0.1 范围：仅中文、单人、写实风格、离线推理。

## 开发环境

- **平台**：WSL2 下的 Ubuntu；项目、`.venv` 与大批量 I/O 放在 Linux 文件系统内。
- **网络**：默认中国大陆直连，不启用代理；下载优先使用已验证镜像，官方源失败且需要代理时先停下通知用户。
- **GPU**：沙箱内不可见不代表设备故障；需要 GPU 的步骤按当前权限机制申请在沙箱外运行。
- **查阅入口**：涉及环境、下载或联网前，阅读 [开发环境](.codex/rules/development-environment.md)；设备与版本记录按其确认日期判断是否需要复核。
- **Github**：涉及到GitHub的操作可使用环境中配置好的 Github CLI 完成。
- **暂存位置**： `tmp/`为内存盘，写入较大的文件会导致内存拥挤，只能写入体积较小的文本/代码文件。

## 目录导航

开始相关工作前，通过 [docs/README.md](docs/README.md) 查阅对应规范、设计与已确认决议；编写代码前查代码规范，架构选型或变更前查架构决策记录。当前任务进度与验证结论记录在对应计划或报告中。

| 根目录文件夹 | 存放内容与入口 |
|---|---|
| `src/` | 数据处理、模型、训练与推理的实现代码。 |
| `configs/` | Hydra 入口与 `model/`、`data/`、`pipeline/`、`training/` 配置组。 |
| `tests/` | 自动化测试与测试辅助代码。 |
| `scripts/` | 数据检查、训练辅助、推理验收等工具，以及实验脚本；分类与用法见 [脚本说明](scripts/README.md)。 |
| `docs/` | 架构、规范、计划、报告、交接与历史文档；统一从 [文档索引](docs/README.md) 查找。 |
| `data/` | 来源数据集、原始片段、预处理产物、文本上下文、质量记录与训练数据。 |
| `models/` | 预训练模型与推理所需的权重资产，见 [模型说明](models/README.md)；模型实现代码在 `src/models/`。 |
| `checkpoints/` | 各训练批次保存的检查点与导出权重。 |
| `assets/` | 供代码或配置消费的固定输入资产，如眨眼启动检查输入。 |
| `artifacts/` | 可复算的实验证据与输入素材，如影片字幕采样、截图和眨眼实验输入。 |
| `outputs/` | 运行日志、实验结果、复核素材与测试临时产物；本地产物位置见 [产物索引](outputs/README.md)。 |
| `FaceIssue/` | 路演大纲、演示文稿与项目展示图片。 |
| `.scratch/` | 任务草案、调查材料与工作记录；其中可能包含待决议内容或恢复所需记录。 |
| `.codex/` | 智能体规则与技能；执行策略见 [execpolicy.rules](.codex/execpolicy.rules)，审批与沙箱配置见 [config.toml](.codex/config.toml)。 |
| `.claude/` | Claude 历史配置、规则与技能，暂停维护；`CLAUDE.md` 指向本文件，现行规则以本文件与 `.codex/rules/` 为准。恢复 Claude Code 时再统一同步。 |
| `.agents/`、`.aws/` | 本地工具目录，当前为空。 |
| `.vscode/` | VS Code 工作区设置。 |
| `.git/` | Git 版本库元数据。 |
| `.venv/`、`__pycache__/`、`.pytest_cache/`、`.ruff_cache/` | Python 虚拟环境与运行、测试、静态检查缓存。 |

执行命令前查阅 [开发命令](.codex/rules/development-commands.md)；

## 硬性约束

- **命名**：[GLOSSARY.md](GLOSSARY.md) 是领域术语的唯一权威来源。涉及领域术语前先查阅；变量名、类名、注释、文档字符串与 commit message 均使用标准术语，禁止自创别名。
- **配置**：可调参数由 Hydra 管理，使用 `model/`、`data/`、`pipeline/`、`training/` 四组，禁止硬编码参数。
- **格式化**：提交前必须通过 `ruff check` 与 `ruff format`。
- **类型注解**：所有 `nn.Module.forward()` 方法必须标注参数与返回值类型。
- **Git**：`main` → `develop` → `feature/xxx`，提交格式为 `<类型>: <简述>`。
