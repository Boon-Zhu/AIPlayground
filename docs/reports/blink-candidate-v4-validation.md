# 眨眼候选 v4：全帧一般监督与冻结验收

2026-11-15。**ticket 12 已执行新一轮验证：25/25 例完成，仍为 `no_adoptable_candidate`。** 保留 v3 事件项、将一般位置监督改为全部可靠帧后，17 个受损例的硬指标改善由 11 例增至 14 例，回退由 6 例降至 3 例；16 例的原时间 MSE 优于 v3。13/14 对应路径仍阻塞。

## 启动依据和实际范围

用户要求检查更新后能否开始 ticket 12，并在核对中明确选择「保留 v3 事件项，将一般项改为全可靠帧位置＋相邻变化」。[阶段 1 全帧监督](dense-original-time-integration.md) 原本没有改变眨眼 v3 候选；旧运行器仍消费有限锚点，所以本次单独建立 v4，没有把重跑旧候选当作验证新监督。

[冻结协议](../../.scratch/loss-design/PROTOCOL-12-v4-2026-11-15.md)、[参数](../../configs/training/blink_candidate_v4.yaml)、[候选实现](../../scripts/experiments/blink_candidate_v4/candidate.py) 与 [运行器](../../scripts/experiments/blink_candidate_v4/runner.py) 在正式运行前固定。

`total = event + ordinary_dense`，一般项为全部可靠原时间位置平方误差＋0.25×可靠相邻变化平方误差，数值零区1e-7、幅度尺度1；事件项及其源级归约保持 v3。一般项不再消费有限锚点参数。未知、插值等非可靠证据不监督，超长事件隔离及窗口归权保持。本轮只优化双眼合成输出数组，无模型、CE 或 commitment；不等同阶段 1 完整训练目标，也未接入阶段 2。

对照是原冻结 v3，同25例 GT／initial／statuses、同检测和硬评分、同 Adam 120步／lr=.01／seed42／float64／CPU单线程。未更改旧门槛、补步数或按结果调参。

## 结果

| 17 个受损例 | v3 | v4 |
|---|---:|---:|
| 相对初始曲线的硬 penalty 改善 | 11 | 14 |
| 相对初始曲线的硬 penalty 回退 | 6 | 3 |

| 案例 | 初始 hard | v3 最终 hard | v4 最终 hard | v3 最终 MSE | v4 最终 MSE |
|---|---:|---:|---:|---:|---:|
| extra_one | 1.000000 | 1.618803 | 0.647226 | 0.0338363 | 0.0005754 |
| extra_two | 3.000000 | 50.618803 | 0.647226 | 0.0606815 | 0.0006623 |
| shifted | 0.562500 | 0.695237 | 0.695233 | 2.05e-7 | 1.94e-8 |
| missing_eye | 0.450000 | 0.649406 | 0.649451 | 0.0002962 | 0.0002874 |
| bilateral_offset_missing | 0.600000 | 1.677520 | 0.695677 | 0.0002963 | 0.0002874 |
| swapped_events | 1.154036 | 1.185503 | 1.045948 | 6.01e-8 | 2.85e-7 |

MSE 使用可靠帧双眼直接误差，按最终数组重新计算；不横比定义不同的 soft total。swapped_events 的硬指标改善，但其 MSE 比 v3 更大，因此不能声称逐例、逐指标全部更好。

六个 nonregression 例与两个 semantic_only 例通过既定检查；精确 float64／float32 固定点、全未知零 loss／梯度、非眼／非可靠区零梯度与初始次数排序均通过。次数排序的 detached rank score 为 `extra_one 1.041108 < missing 2.641411 < extra_two 3.051414`，不是优化目标。

### 额外眨眼已有明确改善，但背景还不完全准确

extra_one／extra_two 的硬评价均不再检测到额外事件，额外持续时间罚为0；原 v3 的宽缓闭眼凸包已明显收缩。两例40–67帧背景最大闭合约0.1414，低于0.35事件阈值，但仍高于0.05真值背景，最大幅度误差约0.0914。只能说消除了本轮阈值口径下的额外事件，不能说背景误差归零。

### 三个硬门槛失败仍须分别解释

- **shifted**：最终 MSE 1.94e-8，最大逐帧误差约0.000491，事件次数正确、无漏或额外；旧评分仍给出闭合／恢复阶段时长误差3／1帧。近乎重合的曲线仍被显著扣分，与旧报告记录的峰、平台、阈值边界敏感性一致。此证据支持独立核对评价稳定性，不授权放宽本轮门槛。
- **missing_eye**：缺失眼恢复出完整过程，峰值约0.8664，对照真值0.95，仍存在真实幅度不足。硬评价次数正确、无漏或额外，但阶段时长与过程评分使 penalty 从0.45升至0.64945。补全有效与未准确恢复同时成立，不能将失败全归因于指标。
- **bilateral_offset_missing**：v3 的双眼拆分已不再发生；v4 判为一次事件，无额外。新补眼峰值仍约0.8664，且旧阶段评分仍敏感，最终0.69568高于初始0.6，因此本例仍失败。

当前最值得单独处理的是「近准确曲线的硬评分稳定性」与「固定120步预算下缺眼／背景残差」两个问题。本轮未据此推断是学习率、步数或算法单独造成，也没有追加优化实验。后续任何评分或预算变化须另建协议，不能改写本次失败。

## 检查与证据

- 启动前检查当前阶段 1 与 v3 的定向回归 **117 passed**；新增 v4 数学 oracle、事件项数值／梯度等价、完整性与窗口反例 **55 passed**；连同 v3 相关回归的最终执行 **147 passed**。这些数字存在重叠，不相加为全库测试总数。
- 数学 oracle 最初误用了输入 fixture 的 float32，却要求1e-12误差；已将测试明确改为与正式运行一致的 float64 后通过，未放宽误差门槛或修改候选公式。
- 7 个新增 Python 文件 Ruff check／format、scoped Pyright通过。没有运行全库大检查点测试。新语义检查由主代理执行数学独立核对并复用历史独立反例；本轮没有另开独立审查代理，不声称完成新的双代理审查。
- [frozen.json](../../outputs/blink_candidate_v4_frozen_20261115/frozen.json) SHA256：`2ab5d65ad1599c4cbf03f10cab9bdcd5f6cd66eb7153ee2b9911401f53cfef3c`。
- [decision.json](../../outputs/blink_candidate_v4_frozen_20261115/decision.json) 保留三个案例的 regression／not_improved 原始失败项；[comparison.json](../../outputs/blink_candidate_v4_frozen_20261115/comparison.json) 保留同口径比较。
- [audit.json](../../outputs/blink_candidate_v4_frozen_20261115/audit.json) 复算全部25例 MSE，误差不超过1e-14；确认每例120步、数组有限且在[0,1]内、非眼和未知数组未被更新。147个本轮及历史绑定文件无变化，原 v3 的86个绑定也保持不变。
- 正式进程墙钟 **6.63秒**，逐例计时合计4.63秒；运行器采样峰值RSS 747,064KiB，[外部 time 记录](../../outputs/runs/blink/blink_candidate_v4_frozen_20261115_resources.txt) 的整个进程最大RSS **876,620KiB（约856MiB）**。按更大的外部数记录资源上界。主冻结产物约1.86MB（不含后加 audit）；图另存独立目录。D12 的100MiB磁盘／1.5GiB内存预算充足。

## 原始曲线与复现

[第1页](../../outputs/evidence/blink/blink_candidate_v4_frozen_20261115_figures/all_cases_01.png)、[第2页](../../outputs/evidence/blink/blink_candidate_v4_frozen_20261115_figures/all_cases_02.png)、[第3页](../../outputs/evidence/blink/blink_candidate_v4_frozen_20261115_figures/all_cases_03.png)、[第4页](../../outputs/evidence/blink/blink_candidate_v4_frozen_20261115_figures/all_cases_04.png)、[第5页](../../outputs/evidence/blink/blink_candidate_v4_frozen_20261115_figures/all_cases_05.png) 覆盖全部25例；[焦点图](../../outputs/evidence/blink/blink_candidate_v4_frozen_20261115_figures/focus.png) 保留历史相同四例。黑色GT、蓝色初始、橙色v3、紫色v4，全部原帧，无平滑。[图清单](../../outputs/evidence/blink/blink_candidate_v4_frozen_20261115_figures/manifest.json) 绑定输入与图片。

正式命令（复现必须使用新目录）：

```bash
env OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
taskset -c 8 .venv/bin/python -m scripts.experiments.blink_candidate_v4.runner \
  training=blink_candidate_v4 training.blink_candidate_v4.mode=frozen \
  training.blink_candidate_v4.output_dir=outputs/blink_candidate_v4_reproduction \
  hydra.run.dir=outputs/blink_candidate_v4_reproduction_hydra
```

本轮为 ticket 12 的否定候选结果，不解除13/14对应路径，不更改阶段1已接入公式或旧冻结结论；未启动真实训练、提交或推送。
