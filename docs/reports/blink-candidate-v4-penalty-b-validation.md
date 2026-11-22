# Ticket 12：v4 全量重新优化与方案 B 验收

2026-11-18。**25 例均已从原始 initial 重新优化 120 步；独立验收结果为 `adoptable_candidate`，仅限本协议合成样例上的候选资格。** 17 个受损例的 B 连续质量均严格改善，最终独立结构均通过；6 个不回退例和 2 个专用语义例也满足预冻结规则。没有模型训练、生产准入或后续票据自动启动。

**本次 25 条最终曲线与旧 v4 final 逐元素相同，最大差值为 0。新的候选结论来自评价职责改变，不是监督算法或优化效果改善。** 旧 v4 协议下的 `no_adoptable_candidate` 结论及全部旧产物保留。相同输入的端点此前已经观察过，本轮是全量重新优化与可复核验收，不属于未见样本验证。

依据：[新冻结协议](../../.scratch/loss-design/PROTOCOL-12-penalty-b-2026-11-18.md)、[B 设计规格](../plans/blink-penalty-b-design.md)、[独立审查](blink-candidate-v4-penalty-b-review.md)、[独立验收记录](../../assets/blink/blink_candidate_v4_penalty_b_frozen_20261118/acceptance.json)。此前实现已由主代理提交为 `6d26cae`；本报告、新运行器、配置、测试和本轮协议是在该提交之后新增，本次重跑未另行提交。

## 执行与判据

直接调用原 `BlinkDenseOriginalTimeCandidate`：保留 v3 GT 事件项，一般位置采用全部可靠帧，并保留相邻变化项；事件／一般权重 1／1，位置／变化权重 1／0.25。Adam 120 步、学习率 0.01、seed 42、float64、CPU 单线程，更新后 clamp 到 `[0,1]`。参数和优化目标未改，旧 final 只在优化结束后用于复现比较。

B 评价复用已冻结的 κ=0.1、背景固定 15 帧块、计数审计每眼整曲线 ±0.05、单阈值 0.35、整个事件逐眼时长容差 `max(2 帧, 25% × GT 时长)`。用户选择暂时保留当前时长规则，本次没有增加阈值附近的时长豁免。

| 登记组 | 预冻结要求 | 实测 |
|---|---|---|
| 17 个受损例 | `Q_initial-Q_final > 1e-12`；最终结构 pass，且失败／待复核／未知原因列表为空；有初始纠正梯度和实际更新 | 17/17 满足 |
| 6 个不回退例 | Q 不回退；适用的精确 float64／float32 固定点和小扰动检查通过；`unknown_boundary` 保留证据不足 | 6/6 满足 |
| `subthreshold_extra` | 原时间一般 MSE 改善超过原阈值 `1e-5`，B 质量改善超过 `1e-12`，最终结构 pass | 满足，MSE `0.00447531 → 1.28834e-8` |
| `all_unknown` | loss／梯度严格零、预测全程不更新、Q 为 null、结构证据不足 | 满足 |

25 例均保存 **121 个实际预测状态，共 3,025 个状态、3,000 次更新**，包含全部 52 维数组；所有步骤梯度有限，未知／非眼通道梯度为零，未监督预测保持原值。源窗口覆盖与独立消费逐窗完整对应；自然额外／漏事件的条件性严重度顺序仍满足 `extra_one < missing < extra_two`。这些检查与质量／结构共同参与验收，不能仅凭结构通过关票。

## 结构通过率与剩余幅度误差

| 独立结构状态，分母 25 | 初始 | 最终 |
|---|---:|---:|
| pass | 10 | 23 |
| fail | 13 | 0 |
| pending_review | 0 | 0 |
| insufficient_evidence | 2 | 2 |

两例证据不足为 `unknown_boundary` 与 `all_unknown`，按预声明证据契约验收，未计为动作通过。可评价计数子集为 **16/23 → 23/23**。初始 7/25 例实际执行平移检查且均认证失败；最终 23/25 例全部因原始计数相等而跳过平移，另 2/25 因证据不足未进入复核。因此本轮通过率不能证明 ±0.05 复核机制在真实数据中的收益。表面原始计数相等 `18/25 → 25/25` 含未知域 `0==0`，仅作描述。

| 案例 | B 质量 initial → fresh final | 旧 hard penalty initial → fresh final | 最终结构 |
|---|---|---|---|
| shifted | `0.03410256 → 5.18307e-8` | `0.562500 → 0.695233` | pass |
| missing_eye | `0.03162820 → 0.000795829` | `0.450000 → 0.649451` | pass |
| bilateral_offset_missing | `0.04566667 → 0.000739009` | `0.600000 → 0.695677` | pass |
| no_recovery | `0.27533333 → 0.01284700` | `0.749824 → 0.648225` | pass |
| all_closed | `0.35233333 → 0.01591266` | `0.749889 → 0.648356` | pass |

旧门槛失败的三例在完全相同的最终曲线上仍有旧 penalty 上升；新协议把它保留为诊断，不再用它替代固定 GT 连续质量和独立结构。`missing_eye` 的峰值残差仍被质量评价；`all_closed` 和 `no_recovery` 修复后仍有约 0.09 的背景幅度偏差。这些残差未被免罚，也没有被“结构通过”解释成绝对质量已达标。

已目视核对 [三个旧失败例及 all_closed 焦点曲线](../../outputs/evidence/blink/blink_candidate_v4_penalty_b_frozen_20261118/focus_01.png) 和 [额外事件／缺眼／长闭合／未恢复／合并事件曲线](../../outputs/evidence/blink/blink_candidate_v4_penalty_b_frozen_20261118/all_cases_02.png)：原始 GT、initial、fresh final 均直接按原帧展示，不做平滑。全部 25 例见同目录 `all_cases_01.png` 至 `all_cases_05.png`。

## Q5.3 逐步诊断与时长边界

全部 3,000 次更新按数值容差 `1e-12` 比较 B 质量与相邻变化 MSE：

| 方向 | 更新数 |
|---|---:|
| 两者同时下降 | 1,982 |
| 两者同时上升 | 83 |
| 方向相反 | 95 |
| 两者不变 | 720 |
| 不可评价 | 120 |

方向相反为全部更新的 **95/3,000（3.17%）**；排除 `all_unknown` 的 120 次不可评价更新后，为 **95/2,880（3.30%）**。不能将暂时同升或相反的更新当作事后新增的退化门槛；预冻结验收考察每例最终改善和结构。

| 有相反方向的案例 | 次数 |
|---|---:|
| subthreshold_extra | 26 |
| swapped_events | 20 |
| holding_short | 15 |
| shifted | 13 |
| closing_short | 8 |
| long_closure | 7 |
| recovery_short | 6 |

例如 `shifted` 第 67 步质量减少 `3.90215e-6`，变化 MSE 增加 `2.60387e-8`；`long_closure` 第 81 步质量增加 `1.27957e-7`，变化 MSE 减少 `3.66929e-7`。每例 JSON 的 `quality_change_conflicts` 记录全部步号与差值，`history` 保存对应监督 loss／梯度／评价，NPZ 的 `predictions[step]` 保存真实曲线。结果支持分别观察二者，不证明应删除训练中的变化项，也不证明共享模型已经学会正确改进。

时长规则的已知限制沿用 [B 首次验证的阈值尾段反例](blink-penalty-b-validation.md)：仅将 12 帧尾段从 0.349 改到 0.351，Q 可低至 `1.6e-6`，检测时长却从 3 帧变为 15 帧并失败。本轮没有重新挑选容差或扩展计数复核到时长。Q5.3 与 R2 仍是实验决议，若语义修改，应另建协议重验。

## 独立审查、资源与复现

窗口最终补丁前，新增运行器与相关 B／v4 测试合计 **134 passed**；补丁后 **29 项新增运行器测试、12 项原窗口测试**通过，Ruff check／format 与 Pyright 通过。独立审查的 **19 项负注入**均被拒绝，包括空集合、缺样例、NaN、结构假 pass、缺快照、无实际更新以及空／错位窗口证据；未用旧测试数字冒充补丁后的完整重跑。

独立审计重新检查全部 3,025 个快照及 3,000 次更新，重算 **50 个端点 B 评价**完全一致；另用独立公式核对 **48 个可评价端点的 Huber 求和**。25 例分组与预冻结门槛均通过，最终 [acceptance.json](../../assets/blink/blink_candidate_v4_penalty_b_frozen_20261118/acceptance.json) 给出 `adoptable_candidate`，`production_admission=false`。

- D12：2026-11-18 20:45:41 +08:00 只读实测 Windows E: 可用 **160,738,263,040 字节**；执行时可用内存 **10,821,103,616 字节**。原始命令和观测已绑定到 [资源证据](../../.scratch/loss-design/evidence/ticket12-penalty-b-d12-2026-11-18.json)。
- 正式运行 **11.62 秒**，峰值 RSS **838,460 KiB（约 818.8 MiB）**；summary 写入前输出 **44,265,673 字节（约 42.22 MiB）**，低于 100 MiB／1.5 GiB 预算。独立验收 JSON 只增加少量文本；无 GPU、模型 checkpoint 或数据下载。
- 新绑定 **6 个文件**，历史依赖及旧产物 **281 个文件**，执行结束与独立复验均零漂移。旧 v4 的 147 文件绑定和先前 B 实验的保护范围都包含在此链中。
- [frozen.json](../../assets/blink/blink_candidate_v4_penalty_b_frozen_20261118/frozen.json) SHA256：`2961a118b8d90ae76782514e978ed462dfe1989b4fed3188191c5819c19a49f3`。
- [summary.json](../../outputs/blink_candidate_v4_penalty_b_frozen_20261118/summary.json) 保留完整分母、方向统计、资源与 fixture 检查结果；同目录逐例 JSON／NPZ 保存证据。development 输出仅作开发追溯，正式结论绑定 frozen 目录。

```bash
env OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 MPLCONFIGDIR=/tmp/blink-penalty-b-mpl \
  .venv/bin/python -m scripts.experiments.blink_candidate_v4_penalty_b.runner \
  training=blink_candidate_v4_penalty_b \
  training.blink_candidate_v4_penalty_b.mode=frozen \
  training.blink_candidate_v4_penalty_b.output_dir=outputs/blink_candidate_v4_penalty_b_reproduction \
  hydra.run.dir=outputs/blink_candidate_v4_penalty_b_reproduction_hydra
```

复现须用不存在的新目录，独立验收另行执行。实现入口见 [runner.py](../../scripts/experiments/blink_candidate_v4_penalty_b/runner.py)、[Hydra 配置](../../configs/training/blink_candidate_v4_penalty_b.yaml) 和 [测试](../../tests/test_blink_candidate_v4_penalty_b.py)。本轮未修改旧检测／监督／生产训练入口，也未改动工作区已有的 `blink-special-supervision-comparison.md`。
