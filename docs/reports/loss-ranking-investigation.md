# CE + STE velocity 对固定轨迹的排序与口部动态一致性

日期：2026-10-21。ACK：ACK-LOSS-402。review：
`01a15e7e-d40b-7ae2-88ad-574da1ba7f4f`。状态：CPU 离线诊断完成，未训练。

## 结论

**生产配置的前向总损失绝对数值由 CE 主导；对固定四候选的增量排序直接检查，
total 与单独 CE 在 B0/R1、TF/free 四组均为 168/168 个 clip 内 pair 同向且
28/28 个 winner 相同，而不是由绝对 share 反推。名义上与 CE 等权的 STE velocity
项没有把固定候选的排序稳定拉向口部动态质量。均值 logits 广播产生固定离散码，
在 TF 父分支中使训练 velocity 在 B0/R1 的 28/28 个完整窗口上同时更低，但口部
振幅、10 Hz 中心化误差和 Pearson 多项变差，形成可逐 clip 复核的弱动态反例。
因此“训练 velocity 更低”不能单独证明动画质量更好。**

本结论是固定 logits 候选上的排序证据，不是新训练对照，也没有定位出生产损失
实现的数值 bug。它支持“当前监督组合与动态质量之间存在目标错位”的目标局限判断，
不能证明 velocity 项导致自由生成弱动态，也不能据候选结果选择生产权重或策略。

## 固定协议与实际样本

验证 cohort 取旧
[train_val_history_round1](../../outputs/train_val_history_round1/) 中当前准入的
41 条片段，B0/R1 的顺序与 ID 完全一致：

- 主分析为 28 条完整 30 码片段：CN-CVS 10、EmotionTalk 10、cs2_video 8。
- 全集另报 41 条，只评分各自 `3*valid_codes`；与旧 `valid_frames` 的其他口径
  不混合。短尾为 10、12、15、16、18、20×2、21、23、24×2、25、27 码。
- 每组 41 clip × TF/free × 4 候选 = 328 条候选轨迹；B0+R1 共 656 条。
  主集每组 28×2×4 = 224 条，共 448 条。
- smoke 固定取每组准入顺序中的首条完整 30 码片段
  `cncvs_s00138_001_00082`，每组 8 条候选。

每个 TF/free logits 父分支独立生成四个预设候选：

1. `original`：保留全部原 logits。
2. `cyclic_shift_1`：只对有效段执行 `torch.roll(..., shifts=1, dims=time)`，
   无效尾保持原状。
3. `cyclic_shift_3`：同样循环移位 3 码。
4. `mean_broadcast`：把有效段 logits 的时间均值广播回每个有效位置。

循环移位同时包含时间错位和首尾接缝，不能解释为纯相位或纯时序因果。均值广播
使有效段硬码固定，但 Decoder 卷积边界仍可能产生非静态帧，因此必须实际报告
解码振幅。这些候选不要求音频可达，不是生产策略，也不按验证真值筛选。

## 监督与物理口径

实际调用生产
[losses.py](../../src/training/losses.py) 的 `cross_entropy_loss` 和
`velocity_consistency_loss`。生产配置已由源码与配置复核为 CE 权重 1.0、
velocity 权重 1.0、temperature 1.0：

- CE 按 `valid_codes` 掩码平均。
- 生产 velocity 是完整 52 个 Blendshape 通道、30 FPS 相邻帧差的 L1；
  STE 前向使用 argmax 硬码，反向路径本轮不涉及。
- 物理评价独立解码完整 30 码，再裁到共同有效帧。主报告口部 10 Hz 中心化
  MSE、30 FPS 逐通道 Pearson 和 30 FPS 口部振幅。
- 同时保留全 52 维中心化 MSE、Pearson、振幅、MAE 和 30 FPS velocity MAE。
  52 维训练项与口部评价子集是不同指标，不把两者的通道加权差当作 bug。

旧轮已经证明的 STE 连通、梯度较弱和短尾补零污染不在本轮重复。状态统计只按
`group × cohort × parent_branch` 内的 clip 配对差汇总，并重采样 clip 给出描述性
95% 区间。TF/free、B0/R1 和候选之间的相关比较不汇成独立样本，也没有做把相关
比较当独立检验的全局显著性陈述。

## 数值与故障对照

每组 328 条候选都从保存的 logits 重新计算生产损失，并独立手算：

| 检查 | B0 | R1 |
|---|---:|---:|
| 手算 CE 最大绝对差 | `9.54e-7` | `9.54e-7` |
| 手算 velocity 最大绝对差 | `3.73e-9` | `5.59e-9` |
| 生产 velocity 对独立 `physical_velocity_mae_52` 最大差 | `3.11e-9` | `3.59e-9` |
| 原始 argmax 解码对旧 CUDA 产物最大差 | `2.95e-4` | `2.78e-4` |

旧原始 argmax 物理轨迹由 CUDA 生成；本轮固定 CPU，因此 provenance 对账使用
`5e-4` 容差。离散码完全来自保存 logits 的 argmax，VQ-VAE checkpoint 同时经过
源 manifest 路径和 SHA256 校验，错误 checkpoint 不会通过该检查。

变换故障对照均通过：656 个候选的有效段 logits 都与预设重算逐位一致，41×2×3
个变换行的无效尾均未改变，均值广播的 82×2 个有效段都形成相同 logits 行。
“变换已传入”不等于“硬码后仍变化”：例如 R1 free 的三个变换在 41 个窗口中
只有 16 个改变硬码和 prediction，但 CE 在 41/41 个窗口中均改变。所有传播计数
保存在各组 `results.json` 的 `checks.transform_flow`。

## 主分析：完整 30 码

先给出共享参照。下表为 28 个完整窗口的片段等权均值；truth-code 是同一窗口真值码
经冻结 Decoder 的重建，不是 oracle 上界。

| 组 / 路径 | 口部 10 Hz MSE | 口部 Pearson | 口部振幅 / 真值振幅 | 52 维 velocity MAE |
|---|---:|---:|---:|---:|
| B0 truth-code | 0.001607 | 0.337 | 0.01738 / 0.03227 | 0.009344 |
| B0 TF original | 0.003079 | 0.180 | 0.01770 / 0.03227 | 0.012368 |
| B0 free original | 0.004268 | 0.058 | 0.00563 / 0.03227 | 0.011398 |
| R1 truth-code | 0.001601 | 0.329 | 0.01599 / 0.03227 | 0.009354 |
| R1 TF original | 0.003486 | 0.177 | 0.01800 / 0.03227 | 0.012634 |
| R1 free original | 0.003893 | 0.026 | 0.00265 / 0.03227 | 0.011140 |

下表均为“候选减 original”。负的 velocity/MSE 更好；正的 Pearson/振幅差表示
候选数值更高，不代表振幅一定更接近真值。区间是 clip 配对均值 bootstrap。

| 组 | 父分支 | 候选 | velocity Δ [95% CI] | 口部 10 Hz MSE Δ [95% CI] | 口部 Pearson Δ | 口部振幅 Δ | strict 反例 |
|---|---|---|---:|---:|---:|---:|---:|
| B0 | free | cyclic_shift_1 | +0.000104894 [+7.39e-06, +0.000243] | +0.000279175 [+1.82e-05, +0.000654] | -0.0240 | -3.07952e-05 | 0/28 |
| B0 | free | cyclic_shift_3 | +9.59473e-05 [+2.98e-06, +0.000242] | +0.000639124 [+0.000163, +0.00127] | -0.0621 | -3.49326e-05 | 1/28 |
| B0 | free | mean_broadcast | -0.000260719 [-0.00061, -4.36e-05] | -0.00033923 [-0.00115, +0.000212] | -0.0632 | -0.00464223 | 4/28 |
| B0 | tf | cyclic_shift_1 | +0.000785211 [+0.000438, +0.00118] | +0.00125328 [+0.000708, +0.00191] | -0.0724 | -5.50317e-05 | 2/28 |
| B0 | tf | cyclic_shift_3 | +0.000950997 [+0.000587, +0.00138] | +0.00319513 [+0.00188, +0.00475] | -0.1821 | -3.1089e-05 | 2/28 |
| B0 | tf | mean_broadcast | -0.00125438 [-0.00159, -0.000948] | +0.000824644 [+0.000178, +0.00154] | -0.1513 | -0.0165007 | 15/28 |
| R1 | free | cyclic_shift_1 | +7.46717e-05 [+6.95e-06, +0.000186] | +0.00014439 [-2.63e-06, +0.000407] | -0.0070 | -5.14816e-05 | 0/28 |
| R1 | free | cyclic_shift_3 | +8.12648e-05 [+1.03e-05, +0.000193] | +0.000335548 [+1.35e-05, +0.000896] | -0.0290 | -2.97064e-05 | 1/28 |
| R1 | free | mean_broadcast | -1.08464e-05 [-3.95e-05, +1.42e-05] | +3.8344e-05 [-7.05e-05, +0.000202] | -0.0328 | -0.00156259 | 1/28 |
| R1 | tf | cyclic_shift_1 | +0.000768959 [+0.00045, +0.00113] | +0.00118847 [+0.000584, +0.00195] | -0.0765 | -0.000398096 | 0/28 |
| R1 | tf | cyclic_shift_3 | +0.000873103 [+0.000532, +0.00125] | +0.00313878 [+0.00178, +0.0048] | -0.1963 | -0.000422778 | 2/28 |
| R1 | tf | mean_broadcast | -0.00153947 [-0.00192, -0.0012] | +0.000434723 [-0.000301, +0.00122] | -0.1712 | -0.0170274 | 16/28 |

用户追问的是实际损失函数整体，因此下表单独列出 `mean_broadcast - original`
的 CE 与 total。`total` 已使用生产权重 1/1 相加；它不是 logits 变换后的
另行选择结果。

| 组 / 父分支 | 完整 28 条 | CE 平均 Δ | total 平均 Δ | total 下降 clip | strict 反例 | strict 中 total 也下降 |
|---|---:|---:|---:|---:|---:|---:|
| B0 TF | 28 | +0.13539508 | +0.13414071 | 12/28 | 15/28 | 6/15 |
| B0 free | 28 | -0.04205467 | -0.04231539 | 18/28 | 4/28 | 1/4 |
| R1 TF | 28 | +0.09396310 | +0.09242363 | 17/28 | 16/28 | 7/16 |
| R1 free | 28 | -0.04453960 | -0.04455045 | 20/28 | 1/28 | 0/1 |

TF 的均值广播使 CE 和 total 平均都上升，但 total 在 B0/R1 仍有
12/28、17/28 个窗口下降；strict 弱动态反例中则只有 6/15、7/16 的 total
同时下降。free 分支平均 total 下降，但严格弱动态反例也没有跟着普遍下降。
“总损失更好”和“口部动态更好”因此仍是两个不能互相替代的判据。

strict 反例的事前定义是：候选生产 velocity 更低、口部振幅不高于 original、
口部中心化 MSE 更差、口部 Pearson 更低。B0/R1 的 TF 均值候选分别命中
15/28 和 16/28；全 41 条分别为 22/41 和 24/41。这是本轮最直接的
“velocity 项偏好弱动态”证据。

具体反例包括：

- B0 TF mean，`etk_G00012_08_15_042`：velocity `-0.00288053`，口部
  10 Hz MSE `+0.00464843`，Pearson `-0.2963`，口部振幅 `-0.04893`。
- R1 TF mean，`etk_G00001_07_01_009`：velocity `-0.00232733`，口部
  10 Hz MSE `+0.00568255`，Pearson `-0.5476`，口部振幅 `-0.02846`。
- B0 free mean，`etk_G00012_30_15_018`：velocity `-0.000881515`，口部
  10 Hz MSE `+0.00110768`，Pearson `-0.3571`，口部振幅 `-0.02613`。
- 循环移位也有反例，但强弱明显低于 TF 静态候选。例如 B0 TF shift 1 在
  `cs2_video_0036_0025` 上 velocity `-6.04e-05`、口部 MSE
  `+1.04e-04`、Pearson `-0.00581`。其解释仍混合了接缝和时间错位。

## 固定码不等于静态 Decoder

`mean_broadcast` 在 28/28 个主集窗口中每个样本都只有 1 个有效硬码。实际解码
并非数学常量：B0 TF/free 的平均口部振幅为 `0.001199/0.000983`，R1 为
`0.000969/0.001087`；全 52 维振幅约 `0.00217–0.00251`。这些值约为真值口部
振幅 `0.03227` 的 3%–4%，远低于 original TF 的约 `0.0177–0.0180`。

因此 Decoder 边界确实保留了少量非静态响应，但不足以把固定码候选视为正常口型。
也不能仅凭“码相同”断言每一帧完全相同。

## 排序一致性

每个 clip 的四个候选形成 6 个相关 pair。下表列出“训练损失越低”与“口部质量更好”
同向 pair 的 clip 内平均比例；winner 是两边首名相同的 clip 数。free 分支有大量
候选在 argmax 后完全塌缩，可使用 pair 数明显少于 28，不能把其比例与 TF 的 28
个 clip 当作等精度。

| 组 / 父分支 | total 对口部 MSE：pair 同向 / winner 同首 | total 对口部 Pearson：pair 同向 / winner 同首 | 有信息的 clip |
|---|---:|---:|---:|
| B0 TF | 0.792 / 17/28 | 0.637 / 17/28 | 28 |
| B0 free | 0.731 / 13/28 | 0.538 / 13/28 | 13 |
| R1 TF | 0.815 / 18/28 | 0.667 / 18/28 | 28 |
| R1 free | 0.783 / 11/28 | 0.550 / 11/28 | 10 |

TF 上存在中等偏高的局部排序一致性，但并非稳定一致：MSE winner 仍有约
10–11/28 不匹配，Pearson winner 约 10–11/28 不匹配。候选集合只有四个，
这些比例不能作为生产监督权重的调参分数。

还需要直接比较“总损失”与“单独 CE”的候选增量排序。对每条完整 30 码窗口，
四个候选形成 6 个 pair；下表完全不使用绝对 CE share，而是比较
`total = CE + velocity` 与单独 CE 的候选偏好方向。

| 组 / 父分支 | clip 内 pair 同向 | CE winner = total winner |
|---|---:|---:|
| B0 TF | 168/168，1.000 | 28/28 |
| B0 free | 168/168，1.000 | 28/28 |
| R1 TF | 168/168，1.000 | 28/28 |
| R1 free | 168/168，1.000 | 28/28 |

在这四组固定候选上，总损失与单独 CE 的候选排序和 winner 完全一致；这是对
候选差值的直接排序检查，不是从 CE 的绝对数值占比反推的。该事实只适用于当前
四候选和这些 clip，不能推广成任意候选集合中 total 排序必然等于 CE。完整数值
保存在
[ce_total_ranking_supplement.json](../../outputs/loss_ranking_round1/full/ce_total_ranking_supplement.json)。

生产总损失中，加权 CE 的数值占比为：

| 组 / 父分支 | 主集平均 CE share | 主集 CE share > 0.5 | 全 41 条平均 CE share |
|---|---:|---:|---:|
| B0 TF | 0.997557 | 112/112 | 0.997401 |
| B0 free | 0.998601 | 112/112 | 0.998500 |
| R1 TF | 0.997528 | 112/112 | 0.997369 |
| R1 free | 0.998568 | 112/112 | 0.998427 |

这里的 112 是 28 clip 的四候选行数。该表只说明前向损失的绝对数值构成；
增量排序结论来自上面的候选 pair/winner 直接比较，不能由 CE share 单独推出。
该比例也不是梯度份额或 AdamW 更新贡献。

## 52 维训练项与口部评价

B0 TF mean 的训练 velocity 在 28/28 个窗口中下降，但独立口部 velocity MAE
只在 2/28 个窗口中反向变差；R1 TF mean 为 0/28。因此本轮没有证据把主要差异
归因成“52 维平均掩盖了口部速度”的实现 bug。真正稳定的错位体现在振幅和位置/
相关性质量：TF mean 在 B0/R1 分别有 18/16 个窗口口部 MSE 更差、23/25 个窗口
Pearson 更低、28/28 个窗口口部及 52 维振幅均下降。

velocity 项只约束一阶变化，不直接约束绝对位置、振幅是否接近真值或码序列是否
具有条件运动；固定码加 Decoder 边界的残余波动还可以降低差分误差。这些是目标
口径上的限制。它们可以解释“velocity 更低但动画更差”的现象，但仅凭本轮固定
候选不能证明它们在真实训练中造成了自由生成退化。

## 全 41 条单列

下表仍只做每个父分支内的 clip 配对，不与上述 28 条混合。负 velocity/MSE 更好。

| 组 | 父分支 | 候选 | velocity Δ | 口部 10 Hz MSE Δ | 口部 Pearson Δ | 口部振幅 Δ | strict 反例 |
|---|---|---|---:|---:|---:|---:|---:|
| B0 | free | cyclic_shift_1 | +7.07532e-05 | +0.000184561 | -0.0195 | -3.05023e-05 | 0/41 |
| B0 | free | cyclic_shift_3 | +6.67862e-05 | +0.000485568 | -0.0531 | -5.56223e-05 | 1/41 |
| B0 | free | mean_broadcast | -0.000204701 | -0.000260796 | -0.0568 | -0.00425696 | 5/41 |
| B0 | tf | cyclic_shift_1 | +0.000860782 | +0.0010763 | -0.0751 | -0.000465863 | 4/41 |
| B0 | tf | cyclic_shift_3 | +0.00118042 | +0.00305607 | -0.1824 | -0.000442376 | 3/41 |
| B0 | tf | mean_broadcast | -0.00129033 | +0.000682894 | -0.1364 | -0.0165176 | 22/41 |
| R1 | free | cyclic_shift_1 | +6.98144e-05 | +0.00016321 | -0.0113 | -9.25325e-05 | 0/41 |
| R1 | free | cyclic_shift_3 | +7.49896e-05 | +0.000311501 | -0.0382 | -0.000117763 | 2/41 |
| R1 | free | mean_broadcast | -5.81242e-05 | +1.67105e-05 | -0.0331 | -0.0017745 | 2/41 |
| R1 | tf | cyclic_shift_1 | +0.000799482 | +0.00101065 | -0.0612 | -0.000463664 | 1/41 |
| R1 | tf | cyclic_shift_3 | +0.000969086 | +0.0028282 | -0.1806 | -0.000602662 | 2/41 |
| R1 | tf | mean_broadcast | -0.00146539 | +0.000439984 | -0.1511 | -0.0155134 | 24/41 |

全集方向与主集一致：TF 的均值候选在 B0/R1 都使 velocity 更低，同时使口部振幅
明显下降并产生大量严格反例；短尾并入后没有改变主集结论，也没有用于替换主分析。

## 证据边界

**生产代码 bug：未发现。** 实际损失函数的 CE 掩码、STE 前向硬码、52 维 velocity
掩码和权重均按生产实现运行；独立手算与物理 velocity 对账通过。输入哈希前后一致。

**目标局限：有本轮直接证据。** CE 在数值总损失中占绝对主导，velocity 与实际
口部动态排序只部分一致；更低 velocity 可与更低振幅、更差中心化误差和更低 Pearson
同时出现。固定码 Decoder 还有小幅残余边界动态。

**因果关系：未证明。** 候选只替换固定 TF/free logits，不验证音频路径，不改变训练
权重，也不是生产策略。循环移位混合了接缝与错位；free 分支常因 argmax 塌缩。
“velocity 项导致弱动态”仍需保留/修改监督的受控训练实验，不能用本轮候选或验证
表现做因果排序或生产选型。

## 产物、哈希与复核

正式产物：

- [脚本](../../scripts/audit_loss_ranking.py)
- [Hydra 配置](../../configs/training/loss_ranking.yaml)
- [定向测试](../../tests/test_loss_ranking.py)
- [全量协议与 manifest](../../outputs/loss_ranking_round1/full/manifest.json)
- [B0 结果](../../outputs/loss_ranking_round1/full/B0/results.json)
- [R1 结果](../../outputs/loss_ranking_round1/full/R1/results.json)
- [独立复核 JSON](../../outputs/loss_ranking_round1/full/independent_verification.json)
- [root 完成状态](../../outputs/loss_ranking_round1/status.json)
- [root 完成标志](../../outputs/loss_ranking_round1/complete.json)

`full/tensors/` 保存 656 个候选的 logits、硬码和 full-30 prediction；
`full/references/` 保存 82 个 truth-code 重建。独立复核脚本不导入主审计脚本的
损失或物理评分函数，从保存 tensor 重算全部候选，结果：

- 656 个候选变换逐一重算一致，82 个 truth reference 可重算。
- CE 最大差 `9.54e-7`，velocity 最大差 `5.59e-9`。
- 候选 prediction 最大差 `5.37e-7`，truth reference 最大差 `5.67e-7`。
- 口部 10 Hz MSE 最大差 `1.64e-9`，Pearson 最大差 `1.09e-6`。
- 93 个直接消费输入的 SHA256 前后一致；未把未消费的 BERT/text encoder 文件
  纳入指纹。

root `complete.json` 不是根据 B0/R1 `results.json` 是否存在推断。独立复核同时要求
smoke/full 两个 manifest 完成、93 个直接输入指纹仍匹配、B0/R1 组级 source/loss/
parity/transform 检查齐全、每组 328 个候选、656 个候选 tensor、82 个 truth
reference 和独立复算全部通过。任一条件失败时只写 `status.json` 与
`partial.json`，并移除旧 `complete.json`。本次所有条件均通过，因此 root 文件
为 `complete:true`；主 cohort 固定为每组 28 条完整 30 码片段，共 56 clip、448
条候选轨迹，全部 41 条有效码 cohort 另为 656 条轨迹。

VQ-VAE checkpoint 来源与哈希：

| 组 | 源 manifest | checkpoint SHA256 |
|---|---|---|
| B0 | `outputs/vqvae_round1/B0/diagnostics.json` | `e84ae5adf7263efcb6f396015f8b000aabfd1f6f0513abebbd8c3b64a21d0df6` |
| R1 | `outputs/vqvae_round1/R1/diagnostics.json` | `4ac36be15a555b29806eb5999eee0f5e57e207a47c1e6fc0d43eaeb4a56361b0` |

运行命令：

```bash
.venv/bin/python scripts/audit_loss_ranking.py training=loss_ranking \
  training.loss_ranking.mode=smoke \
  hydra.run.dir=/tmp/loss_ranking_round1_hydra_smoke_final

.venv/bin/python scripts/audit_loss_ranking.py training=loss_ranking \
  training.loss_ranking.mode=full \
  hydra.run.dir=/tmp/loss_ranking_round1_hydra_full

.venv/bin/python outputs/loss_ranking_round1/verify_results.py \
  outputs/loss_ranking_round1/full
```

定向 `pytest tests/test_loss_ranking.py -q` 为 6 passed；主脚本、测试和独立复核脚本
的 Ruff、format check 与 Pyright 均通过。本轮没有训练、修改生产代码、生产配置、
旧诊断脚本、旧输出、权重或数据，也没有声称仓库全量检查通过。

ACK-LOSS-402
