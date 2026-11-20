# 固定验收片段真值 Blendshape 变动幅度调查

状态：统计与独立数值复核完成（2026-10-25）；仅用于后续算法讨论，未据此设定 loss 数值。

## 摘要

本调查覆盖 `outputs/verification/20261008-full/videos` 对应的 45 个固定验收片段，`cncvs`、`cs2_video`、`etk` 各 15 个。它不是全库统计，也不是干净训练集统计：其中 39 个片段命中现有审计准入清单（train 29、val 3、test 7），另外 6 个命中 `variety` excluded 清单。

存储真值共 6,231 帧，复核视频可对应的各片段前缀合计 6,194 帧。28 个片段在展示范围末端共少 37 帧；4 个片段共有 22 个原始无脸帧由预处理补帧，`video_status.json` 只有计数，无法恢复逐帧位置或从现有产物中剔除这些插值值。以下主结果使用各片段的展示前缀和片段等权口径。

- 52 维片内 `p95-p05` 的通道平均值是 **0.1330**，通道中位数是 **0.0920**，范围从 `cheekSquintRight` 的 **5.71e-7** 到 `mouthPucker` 的 **0.4551**。
- 相邻帧平均绝对变化（lag=1）跨通道平均为 **0.01141**。眼部 14 维的组平均幅度为 **0.2375**，其余 38 维为 **0.0946**；但单通道最大幅度是口部的 `mouthPucker`，不能概括为“眼部所有通道都最大”。
- 三个来源的 52 维平均幅度分别是：`cncvs` **0.1315**、`cs2_video` **0.1409**、`etk` **0.1267**；相邻帧变化则是 `cncvs` **0.01236**、`cs2_video` **0.01081**、`etk` **0.01107**。来源差异只描述这 15×3 个抽样片段。
- 大幅度和高斜率只说明 Blendshape 数值变化，不足以单独判定眨眼事件。事件判断仍需闭合形态、持续时间、左右眼配对和片段上下文。

![52 维真值幅度](assets/truth-motion-statistics-investigation/amplitude-by-channel.png)

图中按展示范围、45 片段等权的片内 `p95-p05` 降序排列；红色为眼部通道，蓝色为其他通道。完整数值见 [summary_values.csv](../../outputs/truth_motion_statistics_20261025/summary_values.csv)。

## 数据与口径

证据链为：

1. 抽样清单 [sampling.json](../../outputs/verification/20261008-full/sampling.json) 与旧验证指标 [metrics.json](../../outputs/verification/20261008-full/metrics.json)。
2. 来源、视频帧数、切分和排除映射：[source_chain.json](../../outputs/truth_motion_statistics_review_20261025/source_chain.json)；来源复核说明：[source_review.md](../../outputs/truth_motion_statistics_review_20261025/source_review.md)。
3. 视频状态与无脸计数：[video_status.json](../../outputs/truth_motion_statistics_review_20261025/video_status.json)。
4. 统计脚本与配置：[compute.py](../../outputs/truth_motion_statistics_20261025/compute.py)、[config.json](../../outputs/truth_motion_statistics_20261025/config.json)、[complete.json](../../outputs/truth_motion_statistics_20261025/complete.json)。

45 个真值文件的实际路径为 `data/processed/{batch}/{clip_id}/{clip_id}_blendshape.npy`，例如 [cncvs_s01689_001_00031_blendshape.npy](../../data/processed/B5/cncvs_s01689_001_00031/cncvs_s01689_001_00031_blendshape.npy)。全部数组均为 `float32`、形状 `(T, 52)`、全部有限且没有越出 `[0,1]` 的值。通道顺序沿用 [visualize.py](../../src/inference/visualize.py) 的 `BLENDSHAPE_NAMES`：第 0 维是 `_neutral`，末两维是 `noseSneerLeft/Right`，**没有 `tongueOut`**。`.npy` 本身不保存通道名，因此只能核实当前代码契约，不能仅凭数组反推历史提取器实际使用过的标签顺序。

统计口径如下：

- **展示范围**：每个片段取完整真值的前 `min(真值帧数, 旧验证预测帧数)` 帧，并与实际复核视频帧数核对；只有这部分与 `videos/*.mp4` 对应。
- **完整范围**：读取完整存储真值。它与展示范围共有的前缀相同，完整范围额外包含被视频裁掉的尾帧。
- **`p95-p05` 幅度**：先在每个片段内计算 `Q95-Q05`，再对 45 个片段做算术平均。
- **片段等权**：摘要对每片的统计量等权平均，长片段不会因帧数多而占更大权重。
- **按帧合并**：作为对照，把所有片段原始帧拼接后计算分位数。展示范围跨 52 维的平均幅度为 **0.2741**，约为片段等权结果的两倍；这种口径混合片段间静态偏移，并偏向长片段，因此不作为主口径。
- **lag 差分**：只在每个片段内部计算 `|x[t]-x[t-lag]|`，再对片段等权。绝不跨片段连接；lag 为 1、2、4、8、16、32 帧，对应 30 FPS 下的 33、67、133、267、533、1,067 ms。它们只是描述尺度，**不是已定训练参数**。

完整范围和展示范围的总体数值几乎一致：

| 范围 | 帧数 | 52 维平均幅度 | 52 维平均 lag=1 绝对差 |
|---|---:|---:|---:|
| full | 6,231 | 0.133225 | 0.011364 |
| display | 6,194 | 0.133048 | 0.011412 |

两者逐通道幅度差的绝对值最大为 0.002081；相对尾部 37 帧的占比，尾部裁剪没有改变主要幅度结论。

## 关键通道

下表均为展示范围、45 片段等权。`Δ1 mean`、`Δ1 p95` 和 `Δ8 mean` 分别是每片内部 lag=1 的平均绝对变化、lag=1 的第 95 百分位，以及 lag=8 的平均绝对变化，再跨片平均。

| 通道 | `p95-p05` | Δ1 mean | Δ1 p95 | Δ8 mean |
|---|---:|---:|---:|---:|
| `mouthPucker` | 0.4551 | 0.0345 | 0.1513 | 0.1433 |
| `eyeBlinkLeft` | 0.3526 | 0.0283 | 0.1013 | 0.0984 |
| `eyeBlinkRight` | 0.3634 | 0.0272 | 0.1018 | 0.0996 |
| `eyeLookDownLeft` | 0.3729 | 0.0301 | 0.0971 | 0.1072 |
| `eyeSquintLeft` | 0.3062 | 0.0280 | 0.0892 | 0.0843 |
| `browInnerUp` | 0.2988 | 0.0247 | 0.0808 | 0.0825 |
| `jawOpen` | 0.1743 | 0.0170 | 0.0663 | 0.0579 |
| `mouthLowerDownLeft` | 0.1542 | 0.0158 | 0.0609 | 0.0509 |
| `mouthSmileLeft` | 0.2180 | 0.0136 | 0.0568 | 0.0639 |
| `cheekSquintRight` | 5.71e-7 | 5.97e-8 | 1.95e-7 | 1.77e-7 |

代表通道随 lag 的变化如下：

| 通道 | lag 1 | lag 2 | lag 4 | lag 8 | lag 16 | lag 32 |
|---|---:|---:|---:|---:|---:|---:|
| `mouthPucker` | 0.0345 | 0.0597 | 0.1000 | 0.1433 | 0.1645 | 0.1565 |
| `eyeBlinkLeft` | 0.0283 | 0.0473 | 0.0726 | 0.0984 | 0.1167 | 0.1193 |
| `browInnerUp` | 0.0247 | 0.0385 | 0.0586 | 0.0825 | 0.1002 | 0.1267 |
| `jawOpen` | 0.0170 | 0.0294 | 0.0448 | 0.0579 | 0.0640 | 0.0620 |
| `cheekSquintRight` | 5.97e-8 | 9.47e-8 | 1.35e-7 | 1.77e-7 | 2.00e-7 | 2.13e-7 |

这些数值是固定 lag 下的绝对变化，不是逐秒速度。`mouthPucker` 在 lag 8 已明显高于 lag 1，而 `jawOpen` 在约 0.5 秒后趋平；不同通道的时间尺度不能只用一个 lag 概括。lag=32 只对长度大于 32 帧的 43 个片段有定义。

数值极端例子如下。`mouthPucker` 的通道平均幅度最大，全 45 片的单帧最大绝对变化为 **0.8847**：`cncvs_s01689_001_00031` 第 **219 → 220** 帧（7.30 秒），0.9269306 → 0.0422316。`cheekSquintRight` 是全 52 维中通道级单帧最大值最小的通道，但其全 45 片全局最大仍有 **1.6874e-6**：`cs2_video_0043_0056` 第 **64 → 65** 帧（2.133 秒），1.5335e-6 → 3.2209e-6；该片文件见 [cs2_video_0043_0056_blendshape.npy](../../data/processed/B4/cs2_video_0043_0056/cs2_video_0043_0056_blendshape.npy)。这些极值可用于定位值得人工查看的片段，但单个大幅跳变不能直接命名为眨眼或某种表情事件。

## 眼部与来源差异

展示范围的组间描述如下。眼部组指 14 个名称以 `eye` 开头的通道；其余 38 维归入其他组。

| 来源 | 片段/帧 | 全 52 维平均幅度 | 全 52 维 Δ1 | 眼部组幅度 | 其他组幅度 |
|---|---:|---:|---:|---:|---:|
| ALL | 45 / 6,194 | 0.1330 | 0.01141 | 0.2375 | 0.0946 |
| cncvs | 15 / 2,846 | 0.1315 | 0.01236 | 0.2371 | 0.0926 |
| cs2_video | 15 / 1,679 | 0.1409 | 0.01081 | 0.2537 | 0.0994 |
| etk | 15 / 1,669 | 0.1267 | 0.01107 | 0.2216 | 0.0918 |

眼部组平均幅度约为其他组的 2.5 倍，眼球方向、眨眼和眼周动作在该验证样本中整体变化较大；`eyeWideLeft/Right` 却是低幅度通道，说明组内也不均匀。其他组的幅度主要受 `mouthPucker`、`browInnerUp`、`mouthSmile*`、`mouthLowerDown*` 和 `jawOpen` 拉动。低幅度端集中在 `_neutral`、`cheekSquint*`、`noseSneer*`、`cheekPuff`、`jawForward/Right`，很多通道在当前数据中几乎不活跃。

来源比较只覆盖各 15 片，不能外推为来源总体。相对来源间的总体描述，`cs2_video` 的 52 维平均幅度约高 6%，`cncvs` 的相邻帧变化约高 8%；这两个差异仍可能由内容和人物差异造成。当前结果不用于确定各来源的 loss 权重。

## 全部 52 维

下表的幅度和变化均来自展示范围、45 片段等权；排序服从数组通道索引。

| 索引 | 通道 | `p95-p05` | Δ1 mean | Δ1 p95 | 组 |
|---:|---|---:|---:|---:|---|
| 00 | `_neutral` | 2.19e-06 | 2.38e-07 | 7.53e-07 | 其他 |
| 01 | `browDownLeft` | 0.1095 | 0.00991 | 0.0340 | 其他 |
| 02 | `browDownRight` | 0.1057 | 0.00922 | 0.0329 | 其他 |
| 03 | `browInnerUp` | 0.2988 | 0.0247 | 0.0808 | 其他 |
| 04 | `browOuterUpLeft` | 0.2506 | 0.0221 | 0.0697 | 其他 |
| 05 | `browOuterUpRight` | 0.1687 | 0.0146 | 0.0489 | 其他 |
| 06 | `cheekPuff` | 0.00032 | 2.69e-05 | 1.00e-04 | 其他 |
| 07 | `cheekSquintLeft` | 1.13e-06 | 1.58e-07 | 4.19e-07 | 其他 |
| 08 | `cheekSquintRight` | 5.71e-07 | 5.97e-08 | 1.95e-07 | 其他 |
| 09 | `eyeBlinkLeft` | 0.3526 | 0.0283 | 0.1013 | 眼 |
| 10 | `eyeBlinkRight` | 0.3634 | 0.0272 | 0.1018 | 眼 |
| 11 | `eyeLookDownLeft` | 0.3729 | 0.0301 | 0.0971 | 眼 |
| 12 | `eyeLookDownRight` | 0.3805 | 0.0298 | 0.0982 | 眼 |
| 13 | `eyeLookInLeft` | 0.2026 | 0.0169 | 0.0586 | 眼 |
| 14 | `eyeLookInRight` | 0.3176 | 0.0276 | 0.0935 | 眼 |
| 15 | `eyeLookOutLeft` | 0.3111 | 0.0272 | 0.0898 | 眼 |
| 16 | `eyeLookOutRight` | 0.1925 | 0.0152 | 0.0526 | 眼 |
| 17 | `eyeLookUpLeft` | 0.1165 | 0.00860 | 0.0307 | 眼 |
| 18 | `eyeLookUpRight` | 0.1044 | 0.00730 | 0.0266 | 眼 |
| 19 | `eyeSquintLeft` | 0.3062 | 0.0280 | 0.0892 | 眼 |
| 20 | `eyeSquintRight` | 0.2684 | 0.0271 | 0.0846 | 眼 |
| 21 | `eyeWideLeft` | 0.0178 | 0.00165 | 0.00536 | 眼 |
| 22 | `eyeWideRight` | 0.0180 | 0.00163 | 0.00510 | 眼 |
| 23 | `jawForward` | 0.00169 | 0.00015 | 0.00052 | 其他 |
| 24 | `jawLeft` | 0.0247 | 0.00264 | 0.0110 | 其他 |
| 25 | `jawOpen` | 0.1743 | 0.0170 | 0.0663 | 其他 |
| 26 | `jawRight` | 0.00446 | 0.00065 | 0.00162 | 其他 |
| 27 | `mouthClose` | 0.0142 | 0.00126 | 0.00459 | 其他 |
| 28 | `mouthDimpleLeft` | 0.0689 | 0.00761 | 0.0293 | 其他 |
| 29 | `mouthDimpleRight` | 0.0579 | 0.00590 | 0.0230 | 其他 |
| 30 | `mouthFrownLeft` | 0.0154 | 0.00187 | 0.00775 | 其他 |
| 31 | `mouthFrownRight` | 0.0170 | 0.00191 | 0.00801 | 其他 |
| 32 | `mouthFunnel` | 0.0727 | 0.00684 | 0.0267 | 其他 |
| 33 | `mouthLeft` | 0.0303 | 0.00348 | 0.0142 | 其他 |
| 34 | `mouthLowerDownLeft` | 0.1542 | 0.0158 | 0.0609 | 其他 |
| 35 | `mouthLowerDownRight` | 0.1783 | 0.0170 | 0.0669 | 其他 |
| 36 | `mouthPressLeft` | 0.0714 | 0.00730 | 0.0263 | 其他 |
| 37 | `mouthPressRight` | 0.0984 | 0.0106 | 0.0372 | 其他 |
| 38 | `mouthPucker` | 0.4551 | 0.0345 | 0.1513 | 其他 |
| 39 | `mouthRight` | 0.0237 | 0.00261 | 0.0108 | 其他 |
| 40 | `mouthRollLower` | 0.0325 | 0.00427 | 0.0154 | 其他 |
| 41 | `mouthRollUpper` | 0.0857 | 0.00789 | 0.0294 | 其他 |
| 42 | `mouthShrugLower` | 0.0789 | 0.00916 | 0.0386 | 其他 |
| 43 | `mouthShrugUpper` | 0.0574 | 0.00704 | 0.0236 | 其他 |
| 44 | `mouthSmileLeft` | 0.2180 | 0.0136 | 0.0568 | 其他 |
| 45 | `mouthSmileRight` | 0.2292 | 0.0146 | 0.0624 | 其他 |
| 46 | `mouthStretchLeft` | 0.0312 | 0.00310 | 0.0121 | 其他 |
| 47 | `mouthStretchRight` | 0.0842 | 0.00778 | 0.0316 | 其他 |
| 48 | `mouthUpperUpLeft` | 0.1757 | 0.0143 | 0.0588 | 其他 |
| 49 | `mouthUpperUpRight` | 0.2050 | 0.0176 | 0.0715 | 其他 |
| 50 | `noseSneerLeft` | 6.09e-06 | 6.65e-07 | 2.26e-06 | 其他 |
| 51 | `noseSneerRight` | 2.47e-06 | 2.30e-07 | 7.84e-07 | 其他 |

## 复核与边界

独立复核在不导入主 `compute.py` 的条件下重算了 3 个代表片段和全部 52 维摘要，结果状态为 **pass**：

- 832 条值摘要和 4,992 条差分摘要均比较通过，最大绝对误差为 0。
- 3 个代表片段的 full/display 值统计和全部 lag 差分均比较通过。
- 滞后差分没有跨片段配对；片段等权与按帧合并两种口径都被独立区分和复现。
- 135 条 baseline crosscheck 与旧指标在 float32 下完全一致。这里只证明旧 baseline 算术可复现，不代表模型质量或验收门禁通过。

复核结果见 [numeric_review_result.json](../../outputs/truth_motion_statistics_review_20261025/numeric_review_result.json)；完整差分表见 [summary_absdiff.csv](../../outputs/truth_motion_statistics_20261025/summary_absdiff.csv)，逐片段值见 [clip_values.csv](../../outputs/truth_motion_statistics_20261025/clip_values.csv)。

本报告不提供或推荐 loss 数值。主要限制是：45 个片段是固定但非全库的验证样本；22 个补帧值仍混在存储真值中；通道名依赖当前代码合同；lag 表不是速度或事件标签。后续若讨论动态监督，应以本口径为描述基线，并另行定义事件、持续时间和目标函数。
