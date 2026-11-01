# 表情生成 Loss 设计实施票

状态：2026-11-01 恢复，授权继续完成 01–11 后暂停；恢复时 integration HEAD
为 `203752a`。01–11 已完成并集成，最终代码 checkpoint 为 `3f6e67a`；
双轴独立审查及修复复核已完成，现安全暂停。12–19 不启动，
不评估磁盘，不运行真实标定或训练。

历史交接：2026-10-30 首批仅完成并集成 01–03，随后暂停；04–11 当时未启动，下一 frontier 为 04、08。独立最终 code-review 当时尚未执行；磁盘评估尚未进行，12–19 当时未启动。旧交接记录保留在 [HANDOFF-PAUSED-2026-10-30.md](HANDOFF-PAUSED-2026-10-30.md)。

2026-10-31 首次恢复完成 04、08 后暂停，暂停快照为
`feature/loss-design-integration@2f7b833631f5c5237d8675d3cb845e36e56876b9`。
暂停详情保留在 [HANDOFF-PAUSED-2026-10-31.md](HANDOFF-PAUSED-2026-10-31.md)；
当前恢复不覆盖该文件或 2026-10-30 的历史记录。

本轮完成 05 后再次安全暂停，代码 checkpoint 为
`feature/loss-design-integration@85012f0fb844c1172d49589ff5b92c772dc69182`。
暂停详情见 [HANDOFF-PAUSED-2026-10-31-05.md](HANDOFF-PAUSED-2026-10-31-05.md)；
该文件同时保留此前两次暂停的历史记录。

本批语义来源为 [表情生成 Loss 语义规格](../../docs/plans/loss-design-spec.md)。现有代码、配置、权重和实验结果只作基线，不能被解释为规格已经实现或参数已经冻结。

## 集成分支与基线

- 集成分支：`feature/loss-design-integration`。
- 基线分支与提交：`fix/overfitting@42c71530c548c4bdb5d06da99988ab582c07a692`。
- 规格来源提交：`8a849cf`（已包含在集成基线中）。
- 本 README 与 `issues/01` 至 `issues/19` 保留在 `.scratch/loss-design/`，不迁移。
- 各票 implementer 从集成分支最新 tip 在 `/tmp/loss-design-worktrees/ticket-NN` 建立独立 worktree，不复制数据、模型权重或 `.venv`。

## 当前恢复边界

- 2026-11-01 恢复，本轮完成并集成 01–11，双轴独立审查及修复复核完成，现安全暂停；详见 [暂停交接](HANDOFF-PAUSED-2026-11-01-11.md)。
- 05 从 WIP `136462f` 恢复，最终修复提交为 `82e2ab6`，修复分支为 `feature/loss-design-05@e9934de`，并由 `85012f0` 合入 integration。最终 targeted `94 passed`，针对两项定向缺口的复核 `12 passed`；Ruff/format 通过，Pyright 0 errors。此前 WIP 已被最终结果取代。
- 11 候选 `c0a15c9`，同步 `aba0e35`，适配统一修复 `0b95781`，由 `61f6918` 合入；最终修复 `9817071` 由 `3f6e67a` 合入。最终测试与限制见 [集成测试证据](evidence/integration-01-11.md)。
- 01–08 基线的两个 Transformer 零有效帧验证失败已由 `2772374` 修复、`d1a928e` 集成，修复后两节点通过；历史结果见 [集成测试证据](evidence/integration-01-09.md)。
- 12–19 在本轮均不启动；磁盘评估、真实全量标定、正式训练、超参数搜索、批量重提取和人工视觉实验也不启动。`ready-for-agent` 与条件票状态不覆盖本轮的明确范围。
- 提交与合并由主代理执行；merger 只读复核候选 diff、报告阻塞问题并提供冲突处理建议，仅收到明确通知后修改冲突文件，负责必要的跨票测试与台账。必要测试使用主仓库 `.venv/bin` 工具及 CPU fixture。
- Standards 和 Spec 独立审查覆盖 01–11；01–10 审查记录 `58f8d5b`、统一修复 `1c51441` 由 `173ab58` 合入；11 补审的两项缺口和 Standards 建议经独立复核通过，最终修复 `9817071` 由 `3f6e67a` 合入。审查记录保留原发现和复核证据。
- 本轮所有子代理均显式使用 GPT6.1Terra，由主代理指挥；本轮临时 worktree 和旧 prunable 登记均已清理，主仓库、用户 feature-training 及所有分支和提交保留；implementer 与 reviewer 子代理均已关闭。
- 不向 GitHub、Linear 或其他外部 tracker 发布 issue，不创建远端 blocker。
- 01–11 是实现阶段，允许必要的单元、契约和小样本集成测试。工具级 fixture 或极小样本只证明行为契约，不构成真实数据跑批、模型训练或质量验收。
- 01–11 的测试可以使用明确标注的合成参数与合成判据，不得因为正式实验参数尚未冻结而形成实现循环。只有真实跑批或生产配置消费时，参数证据、冻结协议和适用阈值才成为执行前提。
- 12–16 是验证阶段，仍包含验证所需的候选原型、监督接入和准入检查代码。它们不应被误解为只做运行或只交报告。

## 完成与证据登记

不预先勾选任一票的 Acceptance criteria。只有该票实现、审查、适用测试和可复现证据全部完成后，才可勾选并在下表登记。

| 票 | 实现提交 | 集成分支合并提交 | 测试与证据 | 完成日期 |
|---|---|---|---|---|
| 01 | `f89a808` | `0671c1c` | 票内报告 157 passed；合并后 69 项直接相关测试通过；Ruff/format 通过；变更文件 Pyright 0 errors；证据见票据 `Implementation evidence` | 2026-10-30 |
| 02 | `3b5a3d0`（最终票据 `5feb181`） | `ee7929e` | 票内报告 127 项相关测试通过；默认全量 848 passed、1 skipped；Ruff/Pyright 0；02/03 合并后指定交集 35 passed；证据见票据 `Implementation evidence` | 2026-10-30 |
| 03 | `d0517bf`（最终票据 `600bd92`） | `e4bb8ed` | 票内报告 154 项相关测试通过；Ruff/Pyright 0；02/03 合并后指定交集 35 passed；证据见 `evidence/03-context-conflict-gate-and-admission-version-loop.md` | 2026-10-30 |
| 04 | `6ea4de6`（修复 `a453bc9`；最终票据 `753b133`） | `f4759ad` | 修复后票内 71 passed；04/08 最终交集 `tests/test_train_vqvae.py` 12 passed；Ruff/format 通过；Pyright 0 errors；证据见 `evidence/04-traceable-training-scale-calibration-assets.md` | 2026-10-31 |
| 05 | `b4c1127`；修复 `82e2ab6`；分支 `e9934de` | `85012f0` | 最终 targeted 94 passed；定向增量复核 12 passed；Ruff/format 通过；Pyright 0 errors；证据见 `evidence/05-stage1-multi-span-directional-change-supervision.md` | 2026-10-31 |
| 06 | `aa39673`；同步及冲突处理 `2a2a0f7` | `58bcb7d` | 票内 111 passed；06/07 合并交集及组合模式见 [集成测试证据](evidence/integration-01-09.md)；原两项阻塞已修复 | 2026-11-01 |
| 07 | `975da9a`；同步 `32038a3` | `201cd3a` | 票内 77 passed；合法空窗与全局归约复核通过；06/07 交集见 [集成测试证据](evidence/integration-01-09.md) | 2026-11-01 |
| 08 | `2b6b556` | `fac23dc` | 票内 80 passed；Ruff/format 通过；Pyright 0 errors；证据见 `evidence/08-blink-source-segment-references-and-window-tri-state.md` | 2026-10-31 |
| 09 | `708e8a9`；同步 `1a4f8c8` | `46ea598` | 票内 46 passed；代表时刻归窗定向复核通过；见 `evidence/09-blink-hard-event-evaluation.md` | 2026-11-01 |
| 10 | `c5d4b67`；同步 `ac34380` | `2e90b42` | 冻结清单消费修复后票内 43 passed；集成交集见 [集成测试证据](evidence/integration-01-10.md) | 2026-11-01 |
| 11 | `c0a15c9`；同步 `aba0e35`；适配 `0b95781`；最终修复 `9817071` | `61f6918`；最终修复集成 `3f6e67a` | 同步后票内 124 passed；双轴补审及最终复核完成；最终检查见 [集成测试证据](evidence/integration-01-11.md) | 2026-11-01 |
| 12 | 本轮不启动 | 本轮不启动 | 本轮不启动 | 不适用 |
| 13 | 本轮不启动 | 本轮不启动 | 本轮不启动 | 不适用 |
| 14 | 本轮不启动 | 本轮不启动 | 本轮不启动 | 不适用 |
| 15 | 本轮不启动 | 本轮不启动 | 本轮不启动 | 不适用 |
| 16 | 本轮不启动 | 本轮不启动 | 本轮不启动 | 不适用 |
| 17 | 条件未触发，本轮不启动 | 不适用 | 不适用 | 不适用 |
| 18 | 条件未触发，本轮不启动 | 不适用 | 不适用 | 不适用 |
| 19 | 条件未触发，本轮不启动 | 不适用 | 不适用 | 不适用 |

## 阶段与公共启动准备

以下为完整执行顺序。2026-10-30 首批在第 1 步的 03 完成后暂停；
2026-10-31 首次恢复并完成 04、08 后暂停；随后恢复、完成 05 并再次安全暂停。
2026-11-01 已恢复并集成 01–11、完成双轴审查及修复复核，现安全暂停；12–19 不启动：

1. 完成 01–11 的实现票。
2. 在任何 12–16 执行前，完成一次验证阶段磁盘预算与可用量评估。
3. 完成验证阶段的公共资产与协议准备。
4. 在公共准备完成、各自直接依赖完成且该票磁盘门通过后，按依赖执行 12–16。满足条件的任务可以并行，包括 12 与 15。

验证阶段公共启动清单不是新编号票，也不构成 12 的产物：

- 冻结评价协议、候选配置、统计集、排除规则、指标、对照、失败处理和证据格式。
- 生成并登记验证所需资产版本、来源、指纹、覆盖数量、pending 数量和适用边界。
- 使用 04 产出的标定工具执行完整真实训练集尺度标定。历史 `21,354 / 22,146` admitted train 子集和 `792` pending 只能作为已有线索，不能冒充全量完成。
- 准备眨眼源片段参照、准入清单、评价样本和必要的视频资源，并记录哪些任务实际消费这些资产。
- 记录初始磁盘预算。每张 12–16 票执行时仍须通过自己的磁盘门；并行执行时按同一时间窗内所有任务、进程和临时产物的合计峰值计算。

公共准备不改变代码依赖。12 与 15 在 01–11 完成、公共准备满足各自前置且各自磁盘门通过后可按 `09 → 12` 与 `11 → 15` 的直接依赖并行。某票未声明需要某项公共资产时，不得人为增加串行依赖。

## 磁盘执行门

磁盘门与代码 `Blocked by` 分开，是所有 12–16 票的执行前提；条件后续 17–19 被触发时同样适用。阶段开始时的评估不能被一次复用为后续任务的无限放行。本轮不执行磁盘评估；12–19 启动前仍须由用户另行安排并满足以下门禁。

每票执行前至少检查：

- 当前可用空间，以及按冻结数据量估算的输出规模。
- 检查点及其优化器状态、resume 需求和保留策略。
- 输入缓存、派生缓存、复制品、已有实验目录及版本差异。
- 推理产物、复核视频、日志、指标文件和临时文件。
- 峰值占用、并行任务合计占用、解压或转换瞬时膨胀及编译或预取缓存。
- 根据实际任务数据留出的安全余量；阈值和余量由协议与实测规模决定，不预编通用数字。

若已有预算仍覆盖当前任务并覆盖合计峰值，可显式复用；任务参数、数据范围、并行度、检查点策略或资源类型发生显著变化时必须重评估。空间不足时停止当前任务并报告差额与已确认占用，不得自动删除任何数据、缓存、权重或历史产物。云 GPU 不是默认替代方案。

## 依赖表

| 编号 | 标题 | Stage | 直接代码依赖 | 执行磁盘门 |
|---|---|---|---|---|
| 01 | [排除 `_neutral` 的直接动作监督与评分](issues/01-neutral-action-supervision-and-scoring.md) | 实现 | 无 | 不适用 |
| 02 | [缺失证据、训练掩码与长缺失隔离](issues/02-missing-evidence-training-masks-and-long-gap-isolation.md) | 实现 | 无 | 不适用 |
| 03 | [Context 冲突检查与准入版本闭环](issues/03-context-conflict-gate-and-admission-version-loop.md) | 实现 | 无 | 不适用 |
| 04 | [可追溯训练尺度标定资产](issues/04-traceable-training-scale-calibration-assets.md) | 实现 | 02 | 不适用 |
| 05 | [阶段 1 多跨度变化监督](issues/05-stage1-multi-span-directional-change-supervision.md) | 实现 | 01、04 | 不适用 |
| 06 | [活动迟滞与功能组归约](issues/06-activity-hysteresis-and-functional-group-reduction.md) | 实现 | 05 | 不适用 |
| 07 | [有限关键状态锚点](issues/07-finite-key-state-anchors.md) | 实现 | 05 | 不适用 |
| 08 | [眨眼源片段参照与窗口三态](issues/08-blink-source-segment-references-and-window-tri-state.md) | 实现 | 02 | 不适用 |
| 09 | [眨眼硬事件评价](issues/09-blink-hard-event-evaluation.md) | 实现 | 01、08 | 不适用 |
| 10 | [连续自由生成与独立质量验收](issues/10-continuous-free-generation-and-independent-quality-acceptance.md) | 实现 | 09 | 不适用 |
| 11 | [VQ-VAE 重建诊断与阶段 2 准入检查](issues/11-vqvae-reconstruction-diagnostics-and-stage2-admission-checker.md) | 实现 | 06、07、10 | 不适用 |
| 12 | [眨眼可微监督候选验证](issues/12-blink-differentiable-supervision-candidate-validation.md) | 验证 | 09 | D12 |
| 13 | [阶段 2 眨眼事件监督接入](issues/13-stage2-blink-event-supervision-integration.md) | 验证 | 07、12，且 12 必须产出可采用候选 | D13 |
| 14 | [阶段 2 动作主监督、CE 与准入检查贯通](issues/14-stage2-action-supervision-ce-and-admission-end-to-end.md) | 验证 | 03、06、11、13 | D14 |
| 15 | [阶段 1 受控训练与准入证据](issues/15-stage1-controlled-training-and-admission-evidence.md) | 验证 | 11 | D15 |
| 16 | [阶段 2 对照训练与关键消融](issues/16-stage2-control-training-and-key-ablations.md) | 验证 | 14、15，且 VQ-VAE 候选已通过基本动作准入 | D16 |

`D12` 至 `D16` 分别表示对应票自己的磁盘检查。并行任务不满足于各票单独“看起来够用”，必须按合计峰值重算。

## 条件后续

| 编号 | 标题 | Status | 直接代码依赖 | 触发或执行条件 |
|---|---|---|---|---|
| 17 | [有限自身历史监督对照](issues/17-finite-self-history-supervision-comparison.md) | deferred/conditional | 14、15 | VQ 准入合格且已选出有限候选；若触发，执行 D17 |
| 18 | [小幅高频抖动视觉验证](issues/18-small-high-frequency-jitter-visual-validation.md) | deferred/conditional | 无代码硬依赖 | 有明确视觉验证问题、协议与资源；不默认进入主线；若触发，执行 D18 |
| 19 | [证据触发 VQ-VAE 受控修订](issues/19-evidence-triggered-vqvae-controlled-revision.md) | deferred/conditional | 11、14 | 有区分 Encoder、量化选择、码本或 Decoder 的具体瓶颈证据；不预设修订次数或解冻范围；若触发，执行 D19 |

17–19 不是 `ready-for-agent` 主线票。条件未满足时，不得用“先跑一下看看”作为触发理由。

## Spec 覆盖映射

用户故事映射：

| 用户故事 | 对应票 |
|---|---|
| 1–5：两阶段职责、输入冻结、升级证据与过拟合边界 | 01、11、14、15、16 |
| 6–11：输入输出契约、`_neutral`、内部训练项与 `tongueOut` 边界 | 01、14、19 |
| 12–19：基本能力、覆盖证据、稀少动作与诊断边界 | 06、10、13、15、16、18 |
| 20–29：眨眼事件、匹配、时长、双眼完整性与两阶段语义 | 08、09、12、13、14、15 |
| 30–44：多跨度变化、参照尺度、活动/静止、功能组与稳定性 | 04、05、06、07、16、18 |
| 45–49：插值、缺失端点、边缘补帧与长缺失隔离 | 02、04、05 |
| 50–56：阶段 2 主目标、CE、VQ 诊断、准入与受控修订 | 11、14、15、19 |
| 57–60：源片段连续生成、事件去重、free 验收与底线优先 | 09、10、15、16 |
| 61–62：Context 门禁、表演意图与输入版本闭环 | 03、14、16 |
| 63–64：协议冻结、原型隔离与实现状态边界 | 12–16 的执行前置、README 与各票 Status |
| 65：次数正确不能抵消事件错位 | 09、12、13、16 |

实现决议映射：

| Spec 章节 | 对应票 |
|---|---|
| §1 阶段与模型边界 | 01、11、14、15、16、17 |
| §2 真值与输出边界 | 01、14、19 |
| §3 通用动作监督 | 04、05、06、07、14 |
| §4 静止稳定性 | 06、10、16、18 |
| §5 眨眼事件 | 08、09、12、13、16 |
| §6 源片段参照与三态 | 02、08、09、10 |
| §7 位置锚点 | 07、13 |
| §8 缺失区间与长缺失 | 02、04、05 |
| §9 关键质量底线与稀少动作 | 10、11、15、16、18 |
| §10 VQ-VAE 诊断、准入门禁与修订 | 11、15、19 |
| §11 输入、Context 与版本门控 | 03、14、16 |
| §12 参数与实验协议冻结 | 04–19 的 Execution prerequisites |
| §13 暂定与待验证清单 | P01→17；P02/P13→19；P03–P08/P14/P23–P25→04–09、12–16；P09/P10→18；P11/P12 不采纳；P15/P24→12、13；P16/P17/P18/P20/P27→10、14–16；P19→08、09；P21→03、14、16；P22 不采纳；P26→01、06、10、16；P28→01；P29→03、14、16 |

Testing Decisions 映射：

- 训练 loss 数值、掩码、边界与梯度由 01–09、11、13–16 在各自高层验收边界覆盖。
- 片段级推理验收与独立 free 生成由 09–13、15、16、18 覆盖。
- 既有测试复用与“不为每个 subloss 新建公开入口”的约束适用于全部实现和验证票。
- Out of Scope 与冲突解释优先级适用于全部票；任何票都不得据此擅自引入未批准输入、latent auxiliary loss、`tongueOut` 迁移或外部发布。

## 写作约束

每票只列真正阻止启动的直接依赖，不把阶段公共资产、磁盘检查或条件触发混入 `Blocked by`。代码实现或验收工具票必须在适用测试通过后才能关闭，预期返回“失败/不可采用/证据不足”不能掩盖测试失败。12、15、16 等模型候选、训练或实验票可以以否定模型结果完成，但前提是运行协议、证据和失败边界完整，且相关代码与工具测试通过。条件后续被触发时同样区分代码正确性与模型结果。
