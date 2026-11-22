# 眨眼候选 v2：实现与统一验收

2026-11-08。**验收结论：`no_adoptable_candidate`，不可接入正式阶段 2。** 新候选、窗口计划及独立窗口消费已实现，代码契约回归与独立检查修复了多项问题；但冻结的 25 个反例中，17 个受损例有 11 个独立硬指标回退。代码检查通过不能代替训练引导有效。

## 实现与职责

主代理依据 [已确认语义](../plans/loss-design-discussion.md) 设计 [公式、尺度与验证契约](../plans/blink-candidate-v2-design.md)，两个实现子代理分别承担 loss／几何和窗口／运行器，另一个子代理独立核对，主代理复核并作本报告结论。独立发现、修复与实测详见 [审查报告](blink-candidate-v2-review.md)。

- [候选](../../scripts/experiments/blink_candidate_v2/candidate.py)：唯一同窗最近匹配；低幅度、缺失、不完整与组合缺陷修正；逐阶段过渡；双眼缺失补全；动作侧交互；时刻／时长运输代理；普通有限锚点及变化监督。
- [几何](../../scripts/experiments/blink_candidate_v2/geometry.py)：前后局部状态分别解释，分离等高峰不伪造平台，低幅度内部波动不重复提供资格。
- [窗口](../../scripts/experiments/blink_candidate_v2/windows.py)：补充完整覆盖；超长真实事件隔离相关窗口、保留独立窗口；源事件身份与 frame／pair／event 重叠归权。候选 `evaluate_window` 实际消费计划，不拼接独立预测，不用窗外 GT 伪造恢复。
- [运行器](../../scripts/experiments/blink_candidate_v2/runner.py)：25 例预登记、冻结源码与输入、拒绝覆盖输出；正式模式仅允许改变运行模式和输出目录；异常及失败结果保留。
- [配置](../../configs/training/blink_candidate_v2.yaml)：阈值 0.35 为用户暂定值，其余工程候选值有版本与明确用途，不宣称真实数据已标定。

旧 v1 及其失败证据保留。阶段 1 权重与现有正式训练入口未由本轮改动；本轮仅直接优化合成预测曲线，没有训练 VQ-VAE／Transformer。

## 冻结执行

[协议](../../.scratch/loss-design/PROTOCOL-12-v2-2026-11-08.md) 在正式执行前登记。每例 CPU 单线程、Adam 120 步、lr 0.01、seed 42，完整保留 GT、initial、final、证据状态、逐步分项、对应关系和独立硬评价。

- [冻结记录](../../outputs/blink_candidate_v2_frozen_20261108/frozen.json)：SHA256 `323a87447ae371783453bcff1a5e79ed8a66d003c96c93a1ea5bf9d59909afc8`。
- candidate SHA256：`4e5e8b3159c02142d968cc08af2de1a573dbdfaa24dc2389f5b31b6567b25fc9`。
- 22 个实际依赖指纹（含旧 fixture、硬评价、有限锚点与新测试）、配置、协议、25 组输入及最终数组由独立代理复核一致；运行中源码变更为空。
- [机器判定](../../outputs/blink_candidate_v2_frozen_20261108/decision.json)：25 例均执行完成，17 个受损例中 6 个硬 penalty 改善、11 个回退；全部失败均保留，没有改组或放宽门槛。
- 各例计时合计约 17.07 秒，进程峰值 RSS 750,472 KiB（约 732.9 MiB），冻结产物约 1.67 MiB。此计时不是模型训练时长，也不冒充整体墙钟时长。

复现须使用新输出目录：

```bash
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
taskset -c 8 .venv/bin/python -m scripts.experiments.blink_candidate_v2.runner \
  training=blink_candidate_v2 \
  training.blink_candidate_v2.mode=frozen \
  training.blink_candidate_v2.output_dir=outputs/blink_candidate_v2_reproduction \
  hydra.run.dir=outputs/blink_candidate_v2_reproduction_hydra
```

## 结果与判读

准确曲线、真实局部波动、明确无事件、低幅度真值以及前后基线不同的准确曲线均保持 loss／自梯度为零；未知和非眨眼通道梯度严格为零。初始次数排序分数为多一次 `1.041108` ＜漏一次 `2.617118` ＜多两次 `3.051414`。这是独立离散评分与有界质量分量的排序，不是声称优化 total 自身完成了计数排序。

主要失败例：

| 反例 | soft total 初始→最终 | 独立 hard penalty 初始→最终 | 最终预测事件数 |
|---|---:|---:|---:|
| shifted | 0.020000 → 0.043835 | 0.562500 → 0.568770 | 1 |
| missing | 0.314089 → 0.400273 | 2.500000 → 7.747393 | 4 |
| missing_eye | 0.157045 → 0.088859 | 0.450000 → 3.624505 | 3 |
| all_closed | 34.903100 → 0.102636 | 0.749889 → 7.684573 | 4 |
| merged_events | 3.803349 → 0.630874 | 3.249698 → 3.249754 | 1，仍漏 1 次 |
| closing_short | 0.020833 → 0.107747 | 0.602993 → 3.224898 | 2 |

其余回退例为 long_closure、holding_short、recovery_short、swapped_events、bilateral_offset_missing。low_amplitude、extra_one、extra_two、no_recovery、outside_window、combined_low_incomplete 的 hard penalty 改善，但不能抵消其他例的回退；其中个别改善例仍存在额外事件，不据此宣称动作正确。

[原始曲线对照图](../../outputs/evidence/blink/blink_candidate_v2_frozen_20261108_figures/curves.png) 展示 exact、missing_eye、all_closed、merged_events 四例的双眼 GT／初始预测／最终预测及 0.35 阈值；直接绘制逐帧值，未平滑。[绘图清单](../../outputs/blink_candidate_v2_frozen_20261108_figures/manifest.json) 记录输入与图片指纹，绘图没有修改冻结输入。

旧硬评价仍按阈值连续段解释起止，不能单独证明新完整过程定义。其结果与独立语义反例分别报告；上表中出现多次额外闭合，以及 merged_events 仍漏事件，也不能仅用“评价定义不同”解释为通过。

开发消融提示：逐步重提取的硬峰／平台／阶段边界与代理梯度组合仍不稳定；参数化时移或阶段长度的单步梯度方向正确，不保证自由曲线连续优化会保持动作形状。缺眼和全闭眼例尤其说明 soft 明显下降仍可能伴随事件碎片化。这是当前近似未通过合成训练引导验收的证据，不是对用户已确认动作语义的否定，也不把失败归咎于缺少真实人工标注。

## 检查与状态

- 独立窗口覆盖存在性 oracle 穷举 15,176 例通过；独立语义回归 18 项通过；实际窗口消费与归约 9 项通过。
- 新代码及测试共 11 个 Python 文件的 Ruff check／format 检查通过，scoped Pyright 为 0 errors，`git diff --check` 通过。
- 首次全量测试 1,147 passed、1 skipped、1 failed；唯一失败是新消费者测试的旧数值预期未包含刚加入的 `residual_epsilon`，已按新公式修正精确预期、保留原容差，消费者 9 项复验通过。最终版本的候选、独立语义、窗口消费定向回归共 53 项通过。最终全量复验在输出 81% 后仍有进度，但随后遭遇严重内存压力，主代理使用该运行会话的 Ctrl-C 终止，退出码 130；这轮全量复验未完成，不计作通过。
- 12 本轮结论是新候选不可采用，13／14 对应路径继续阻塞；没有把候选安装到正式训练入口，没有启动新模型训练，没有提交或推送。

下一算法修订需要解决连续曲线更新与阶段几何／时长控制的稳定衔接，不能只增加优化步数、降低门槛或依据 soft 降低宣布通过。本轮失败的冻结产物应作为后续不可绕过的反例。
