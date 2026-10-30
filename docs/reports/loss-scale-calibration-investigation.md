# 已核实训练子集 Blendshape 多跨度变化尺度调查

> ACK-CALIB-STATS-1026 / ACK-CALIB-RUN-1026｜2026-10-26｜状态：已核实子集标定对照

## 结论与边界

本次只在 scope manifest 明确判定为 `eligible` 的 21,354 个训练片段上计算真值 Blendshape 的通道级、多跨度绝对变化分位。结果为 **52 通道 × 6 个 lag × 3 个分位 = 312 行、936 个标量**，完整原始尺度见
[`loss_scale_quantiles.csv`](../../outputs/loss_scale_calibration_20261026/statistics/loss_scale_quantiles.csv)
和
[`loss_scale_quantiles.json`](../../outputs/loss_scale_calibration_20261026/statistics/loss_scale_quantiles.json)。

这不是完整训练集最终标定：

- manifest 请求当前 admitted train universe 22,146 个片段，其中 eligible 21,354、pending 792、rejected 0。
- eligible 覆盖 2,818,397 个有效原片帧，占请求集合 2,938,409 帧的 **95.9157%**；792 个 pending 片段共有 120,004 个源帧，其首尾填补位置没有逐帧 mask，未进入计算。
- pending 虽未过半，却是不可忽略的完整覆盖缺口。它们可能因检测缺失的时间分布、人物外观或动作幅度而与 eligible 子集系统性不同；当前数值不能外推为完整 admitted train 的最终尺度。
- 105 个片段带 frozen-adjacent warning，但 warning 不改变 eligibility，也不构成本轮剔除决策。其中 1 个 eligible 片段仍进入计算；另外 104 个本来因缺少逐帧 mask 而属于 pending，没有被计为因 warning 排除。
- 本轮没有选择最终百分位、没有设置 `s_floor`、没有设定来源权重或训练 loss 权重，也没有训练、修改生产数组或 commit。

## 输入与资格

manifest 为
[`scope/manifest.json`](../../outputs/loss_scale_calibration_20261026/scope/manifest.json)，
SHA-256 实测为：

```text
87e36ca659c36c3c963a3ecdf829066148175f04e91c23a8baee1151d084bd30
```

该值与此轮交接一致。计算前逐文件校验了 eligible 行的 `truth_path` 文件 SHA-256；独立复核阶段再次校验全部 21,354 个文件。

| 项目 | 数值 |
|---|---:|
| requested train clips | 22,146 |
| eligible clips | 21,354 |
| pending clips | 792 |
| rejected clips | 0 |
| clip 覆盖率 | 96.4237% |
| requested source frames | 2,938,409 |
| eligible source frames | 2,818,397 |
| source-frame 覆盖率 | 95.9157% |
| warning clips | 105，仅警告 |
| zero-frame warning clips | 0 |
| frozen-adjacent warning clips | 105 |

这里需要区分两个帧数：eligible `.npy` 数组合计 **2,818,405 帧**；统计实际使用的有效区间合计 **2,818,397 帧**，只少 `etk_G00002_31_08_004` 片头被裁掉的 8 帧。manifest 的 `counts.eligible_source_frames` 字段值 `2,818,397` 表示有效区间帧，不是 eligible 数组总帧；该字段名容易误读。

按来源的 eligible 覆盖如下。这里只描述当前 admitted train manifest，不外推其他 split。

| 来源 | eligible clips | requested clips | eligible 有效帧 | eligible 帧占比 |
|---|---:|---:|---:|---:|
| `cncvs` | 5,411 | 5,862 | 749,065 | 26.5777% |
| `cs2_video` | 824 | 927 | 88,929 | 3.1553% |
| `etk` | 15,119 | 15,357 | 1,980,403 | 70.2670% |

### 原片边缘与内部插值

统计只使用每个原片段保存数组的 `[valid_start, valid_stop_exclusive)`，没有使用 Dataset 窗口，也没有对短片段补零。eligible 数组合计 2,818,405 帧，有效区间合计 2,818,397 帧，差值为 8 帧：

- `etk_G00002_31_08_004` 的片头复制填补帧 `0–7` 被剔除，使用 `[8, 19)`。
- `cncvs_s00779_001_00025` 有 1 个内部检测插值帧，按已确认口径保留，并可作为差分端点。
- 其余 eligible 片段的 `video_status` 证明 `missing=0`，区间为完整 `[0, T)`。

792 个 pending 行的 `valid_start`、`valid_stop_exclusive` 均为空。缺失位置没有按 aggregate count、曲线形状或邻近片段猜测，因此所有 pending 片段均被排除。

## 精确统计口径

对通道 `c`、lag `k`，先在每个原片段内构造：

```text
D_{k,c} = concat over clips {
    abs(x[t + k, c] - x[t, c])
    for valid_start <= t and t + k < valid_stop_exclusive
}
```

再直接在 pooled `D_{k,c}` 上分别计算 P90/P95/P99：

- lag 固定为 `1, 2, 4, 8, 16, 32` 帧，对应 30 FPS 下的 `33.3, 66.7, 133.3, 266.7, 533.3, 1066.7 ms`。
- 每个有效 pair 权重相同，不先逐片求分位，不先跨通道平均。
- 源数组为 float32；读取值转 float64 后做减法和 pooled linear quantile。
- 使用 NumPy `quantile(method="linear")`。
- 没有抽样、没有 floor、没有活动阈值预筛；静止和内部插值均保留。
- 不跨片段连接，不枚举 Dataset 滑动窗口，不重复计算重叠窗口，不含窗口 padding。

最大单 lag 工作集是 lag=1 的 2,797,043 pairs。差分使用约 1.084 GiB 的磁盘 float64 memmap，逐通道计算后逐 lag 清理；单通道约 22.4 MiB。全量计算用时约 36.1 秒，没有近似量化或抽样替代。

## Pair 覆盖

| lag（帧 / ms） | pooled pairs | 相对 lag=1 |
|---|---:|---:|
| 1 / 33.3 | 2,797,043 | 100.0000% |
| 2 / 66.7 | 2,775,689 | 99.2364% |
| 4 / 133.3 | 2,732,981 | 97.7096% |
| 8 / 266.7 | 2,647,565 | 94.6560% |
| 16 / 533.3 | 2,476,988 | 88.5574% |
| 32 / 1066.7 | 2,148,399 | 76.8097% |

pair 数随 lag 减少，是因为短片段不能提供足够长的 lag，并非缺失补零或片段拼接。每个 lag 的 pair 集包含的片段组成会变化，因此跨 lag 的分位增长只描述当前 pooled 集合，不能解释成同一组片段随时间的严格因果轨迹。

逐片段、逐 lag 的 pair 数、有效区间、SHA 和边缘证据见
[`pair_counts.csv`](../../outputs/loss_scale_calibration_20261026/statistics/pair_counts.csv)。

## 分位结果概览

下表跨 52 通道取中位数和 P99 范围，只用于快速阅读。标定本身没有跨通道平均；每个通道的原始 P90/P95/P99 均在 CSV/JSON 中逐项保留。

| lag | 通道中位 P90 | 通道中位 P95 | 通道中位 P99 | 52 通道 P99 范围 |
|---:|---:|---:|---:|---:|
| 1 | 0.0179914 | 0.0323221 | 0.0863286 | 4.7410e-7–0.464963 |
| 2 | 0.0288755 | 0.0522185 | 0.134740 | 7.0736e-7–0.728665 |
| 4 | 0.0434779 | 0.0785035 | 0.192463 | 9.8522e-7–0.909609 |
| 8 | 0.0607350 | 0.105824 | 0.237391 | 1.2473e-6–0.958521 |
| 16 | 0.0780610 | 0.124041 | 0.273518 | 1.4416e-6–0.967420 |
| 32 | 0.0886738 | 0.135010 | 0.290168 | 1.5561e-6–0.968782 |

当前 subcohort 中，52 个通道的 P90、P95、P99 都随六个候选 lag 增大而增大。由于各 lag 的 pair 集不完全相同，这一现象只记录为描述性事实。

代表通道的 P99 如下；完整 P90/P95/P99 不做删减：

| 通道 | lag=1 | lag=8 | lag=32 |
|---|---:|---:|---:|
| `_neutral` | 1.4870e-6 | 4.2641e-6 | 5.3049e-6 |
| `cheekSquintRight` | 4.7410e-7 | 1.2473e-6 | 1.5561e-6 |
| `eyeBlinkLeft` | 0.282373 | 0.645606 | 0.692542 |
| `eyeBlinkRight` | 0.298060 | 0.682441 | 0.726060 |
| `browInnerUp` | 0.159019 | 0.498123 | 0.711650 |
| `jawOpen` | 0.162103 | 0.373596 | 0.388007 |
| `mouthPucker` | 0.464963 | 0.958521 | 0.968782 |
| `mouthSmileLeft` | 0.156235 | 0.537585 | 0.648971 |

`mouthPucker` 在六个 lag 上都是最大的通道级 P99；眼部方向与眨眼通道也位于高尺度端。`cheekSquintRight`、`cheekSquintLeft`、`_neutral` 和 `noseSneer*` 位于极小尺度端。这些排序只描述当前子集，不能据此删通道、设置 floor 或推断动作是否正确。

## 零值与极小尺度

逐通道的 zero count/rate、最小正值、最大值及 P99/P90、P99/P95 比率见
[`channel_diagnostics.csv`](../../outputs/loss_scale_calibration_20261026/statistics/channel_diagnostics.csv)。

- 所有 312 个通道×lag 组合的 P90 均不为零。
- 单通道 pair 零值率最高约为 `4.29e-6`；没有因为低活动通道而删除样本或通道。
- lag=1 最小正值约为 `2.04e-14`，最小 P99 是 `cheekSquintRight` 的 `4.7410e-7`。
- 尾部相对主体可能明显拉高：例如 lag=1 的 `jawRight` P99/P90 约为 `15.94`，`mouthRight` 约为 `14.74`。这不等同于异常，也不足以自动选择 P99。

当前结果保持原始尺度，没有施加尚未定值的统一 `s_floor`；近零通道如何避免归一化放大，仍须由后续决策处理。

## 尾部贡献回溯

对每个通道与 lag，[`top_contributions.csv`](../../outputs/loss_scale_calibration_20261026/statistics/top_contributions.csv) 保留了最大的 10 个绝对变化 pair，并记录 `clip_id`、来源、起止帧、起止秒数及原片段有效区间。top10 只用于定位极端可复核样本，不能证明 P99 由这 10 个 pair 驱动；P99 仍由该通道×lag 的全部 pooled pairs 共同确定。命中大幅变化不等同于数据错误。

代表性可追溯项：

- `jawRight`、lag=1：pooled P99 为 `0.00541618`，最大变化为 `0.705060`，出现在 `cs2_video_0030_0006` 的帧 `52 → 53`。单项最大值约为 P99 的 130 倍；该比较只说明单个极值与 P99 的量级差，不说明 P99 本身由该极值决定。
- `_neutral`、lag=1：P99 为 `1.4870e-6`，最大变化为 `0.00487054`，出现在 `cs2_video_0013_0015` 的帧 `89 → 90`。该通道主体接近静止，但仍有少量显著变化。
- `mouthPucker`、lag=1：P99 为 `0.464963`，最大值 `0.986185`，出现在 `etk_G00008_45_07_025` 的帧 `4 → 5`。

每个通道×lag 的 10 个 top pair 只占 lag=1 该格 2,797,043 pairs 的 `3.575e-6`，以及 lag=32 该格 2,148,399 pairs 的 `4.655e-6`。这些贡献仍参与 pooled 分位，但 top10 不能替代 P99 的整体贡献审计。当前报告没有把它们称为离群点、检测错误或应排除样本。

## 来源与身份辅助诊断

来源 pair 份额随 lag 基本稳定。lag=1 为 `cncvs` 26.5871%、`cs2_video` 3.1499%、`etk` 70.2629%；lag=32 为 26.9612%、2.9145%、70.1243%。

来源级 52 通道 P99 中位数如下，仅为有限描述，不形成来源独立尺度或权重重加权：

| 来源 | lag=1 中位 P99 | lag=8 中位 P99 | lag=32 中位 P99 |
|---|---:|---:|---:|
| `cncvs` | 0.0972452 | 0.242150 | 0.281384 |
| `cs2_video` | 0.0878915 | 0.232527 | 0.305484 |
| `etk` | 0.0866643 | 0.247040 | 0.294128 |

metadata 中有证据的 `speaker_id` 覆盖 20,530/21,354 个 eligible clips，共 111 个 speaker 组；[`limited_group_quantiles.csv`](../../outputs/loss_scale_calibration_20261026/statistics/limited_group_quantiles.csv) 对三个来源和每个 lag 按 pair 数最大的五个 speaker 组给出通道级 P90/P95/P99。speaker ID 只作为来源元数据中的有限组标签，不提升为真实演员身份。

当前分组键只使用 `speaker_id`，没有包含 `source`。本轮 111 个可信组中没有跨来源同名碰撞，因此现有 speaker 表没有发生混组；每个 lag 的 top 五个 speaker 组均来自 `etk`。这会让 source 份额解释偏向 ETK，不能据此比较三个来源的说话人分布。若后续复用该分组逻辑，应改成 `(source, speaker_id)` 复合键，以消除不同来源复用同名 ID 的风险；本轮统计产物不因此重算。

`cs2_video` 的 manifest actor 字段保持 unknown，可信 actor 覆盖为 0。因此本轮不能做影片演员级尺度比较，也没有从影片、角色、clip_id 或其他关联信息补猜演员。

## 105 条 Frozen Warning

[`warning_clips.csv`](../../outputs/loss_scale_calibration_20261026/statistics/warning_clips.csv) 列出全部 105 条 warning 行，并明确记录 `excluded_by_calibration=false`。

- 105 条均为 frozen-adjacent warning，来源分布为 `cncvs` 49、`cs2_video` 16、`etk` 40。
- 104 条属于 pending，未进入计算的原因是缺少可证明的首尾 mask，不是 frozen warning。
- 1 条 eligible 仍保留在计算中：`etk_G00002_31_08_004`。其片头填补已剔除，其余有效帧按统一规则参与。
- 静止区间按既定口径保留。frozen warning 提示序列可能包含较多低变化相邻帧，不宜被误写成“已排除的质量问题”。

## 复核

复核分为两层：

1. 原执行 worker 使用独立于 `compute.py` 的
   [`verify.py`](../../outputs/loss_scale_calibration_20261026/statistics/verify.py)
   重新校验全部 truth SHA，并以独立排序与线性位置插值复算全部 936 个分位；结果见
   [`verification.json`](../../outputs/loss_scale_calibration_20261026/statistics/verification.json)。
2. 另一独立 reviewer 抽查 4 个代表通道 × lag 1/32 × P90/P95/P99，共 24 个分位，最大绝对误差为 `0.0`，并独立核对覆盖数字、pair-count 全表公式和主要限制；审查记录见
   [`review.md`](../../outputs/loss_scale_calibration_20261026/review/review.md)。

两个层次共同给出审查状态 `pass`；独立 reviewer 标注的非阻断文字问题已在本报告收尾：

- manifest SHA 与交接值完全一致，实际计数为 22,146 requested、21,354 eligible、792 pending、0 rejected。
- 重新校验全部 21,354 个 eligible truth 文件 SHA。
- 原执行 worker 的独立脚本用排序与线性位置插值复算全部 312×3=936 个分位；与 CSV/JSON 的最大绝对误差为 `0`。
- 外部独立 reviewer 对 24 个代表分位抽核的最大绝对误差为 `0.0`。
- 逐通道 pair count、零值数、最小值、最大值和最小正值的最大绝对误差为 `0`。
- 每个通道×lag 的 top contribution 数值与独立排序结果一致，最大误差为 `0`；全部 312 个 rank-1 的 clip 与帧坐标核对通过。
- 312 个网格键完整且无重复；792 个 pending 全部未提供可猜区间。
- warning 明细 105 行，错误标为会排除的行数为 0。
- 临时差分 memmap 已在每个 lag 完成后清理。

## 可复核产物

| 产物 | 内容 |
|---|---|
| [`loss_scale_quantiles.csv`](../../outputs/loss_scale_calibration_20261026/statistics/loss_scale_quantiles.csv) | 312 行，逐通道×lag 的 P90/P95/P99 与 pair count |
| [`loss_scale_quantiles.json`](../../outputs/loss_scale_calibration_20261026/statistics/loss_scale_quantiles.json) | 相同 312 行、936 标量及覆盖、方法、资源和指纹元数据 |
| [`pair_counts.csv`](../../outputs/loss_scale_calibration_20261026/statistics/pair_counts.csv) | 21,354 eligible clips × 6 lag 的逐片 pair 数 |
| [`channel_diagnostics.csv`](../../outputs/loss_scale_calibration_20261026/statistics/channel_diagnostics.csv) | 零值率、最小正值、最大值及尺度比率 |
| [`top_contributions.csv`](../../outputs/loss_scale_calibration_20261026/statistics/top_contributions.csv) | 每个通道×lag 最大的 10 个可追溯变化贡献 |
| [`coverage_gaps.csv`](../../outputs/loss_scale_calibration_20261026/statistics/coverage_gaps.csv) | 792 个 pending 及其缺失 mask 原因 |
| [`warning_clips.csv`](../../outputs/loss_scale_calibration_20261026/statistics/warning_clips.csv) | 105 条 frozen warning，明确非剔除 |
| [`limited_group_quantiles.csv`](../../outputs/loss_scale_calibration_20261026/statistics/limited_group_quantiles.csv) | 来源与每个 lag 的有限 speaker 组比较 |
| [`verification.json`](../../outputs/loss_scale_calibration_20261026/statistics/verification.json) | 独立复算、计数和误差 |
| [`compute.py`](../../outputs/loss_scale_calibration_20261026/statistics/compute.py) | 完整计算入口 |

本轮结果可用于讨论不同 P90/P95/P99 候选在已证实训练子集上的量级，以及检验后续 floor 候选对近零通道的影响。它不证明任一百分位或 floor 已经定案，也不替代为 792 个 pending clips 补齐逐帧边缘证据后的完整训练集标定。
