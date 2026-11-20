# 眨眼事件监督相对全帧一般监督的增量

2026-11-18。**在 25 个冻结的双眼合成案例中，加上眨眼事件项后，方案 B 的结构通过数增加 0 例。** 两组均通过全部 23 个可评价案例，另 2 例证据不足。在预先列为受损的 17 例中，连续质量误差的组均值相对下降 **0.0201%**。专用项能明显改变局部梯度，例如漏眨时初始总梯度范数为一般项的 **4.43 倍**。这些数字来自直接优化输出曲线。真实 VQ-VAE 验证集重建以及语音、文本驱动的自主生成，仍缺少单独开关事件项的训练对照。[配对结果](../../outputs/blink_special_supervision_comparison_20261118/results.json) · [当前阶段 1 训练目标](dense-original-time-integration.md)

## 同一组曲线，加上事件项之后发生了什么

复用 v4 的 25 组真值、初始预测、可靠状态与检测配置。两次都用 float64、Adam、学习率 0.01、120 步、seed 42，逐步将预测限制在 [0,1]。两组分别反传一般项 `ordinary`，或一般项加事件项 `total`。两次都直接更新曲线。加事件项一组的 25 条最终数组均与原冻结结果逐值一致，方案 B 的评价分项也与原记录一致。[复现脚本](../../outputs/blink_special_supervision_comparison_20261118/reproduce.py) · [冻结配置](../../configs/training/blink_candidate_v4.yaml)

| 120 步后的指标 | 仅一般项 | 一般项＋事件项 | 增量 |
|---|---:|---:|---|
| 方案 B 结构通过，可评价 23 例 | 23/23 | 23/23 | 0 个百分点 |
| 方案 B 计数通过，可评价 23 例 | 23/23 | 23/23 | 0 个百分点 |
| 17 个受损例的方案 B 连续质量误差均值，越低越好 | 0.0023946282 | 0.0023941473 | 相对下降 0.0201%，10 例降低、7 例升高 |
| 同 17 例可靠帧双眼 MSE 均值，越低越好 | 0.0009832298 | 0.0009830427 | 相对下降 0.0190%，11 例降低、6 例升高 |
| 同 17 例中，旧版硬 penalty 较本例初始值降低 | 12/17 | 14/17 | 多 2 例 |

17 例沿用冻结清单的 `hard_improvement` 分组，每例等权。表内相对降幅按两组均值计算，逐例升降按未舍入数值统计。方案 B 的连续质量是原时间可靠区的 Huber 误差，事件内求均值、事件间累加，并另计固定块背景。MSE 直接对可靠双眼坐标算平方误差。两组的 `unknown_boundary` 和 `all_unknown` 均缺乏结构判定所需证据。通过率已经到顶，连续误差仍能区分两组。[逐例结果](../../outputs/blink_special_supervision_comparison_20261118/results.json) · [方案 B 口径](blink-penalty-b-validation.md)

漏眨例 `missing` 的质量误差从 0.00159341 降至 0.00159166；`swapped_events` 从 1.80×10⁻⁷ 升至 7.19×10⁻⁷。旧版硬 penalty 多改善的两例是 `closing_short` 和 `recovery_short`。两例在方案 B 下两组都已通过结构检查，连续误差均约为 10⁻⁸。旧口径对闭合和恢复阶段边界敏感，这两例的旧分数改善是否对应可见动作改善，还需要观看动画。本次未做盲评。[逐例结果](../../outputs/blink_special_supervision_comparison_20261118/results.json) · [旧硬评价与阶段边界](blink-candidate-v4-validation.md)

## 专用项的梯度加在哪里

设每只眼的残差为 $r_t=\hat y_t-y_t$。一般项对全部可靠帧计算位置误差，对两端可靠的相邻帧计算变化误差，权重为 1 和 0.25。两者使用同一误差核 $q(r)=\max(|r|-10^{-7},0)^2$，变化误差作用于 $r_t-r_{t-1}$。事件项复用同一误差核，在完整真值事件中逐眼取事件及两侧各 2 帧的可靠区间，分别按该眼有效位置数和相邻对数归约，再按眼和事件平均。两项在 v4 中权重均为 1。因而一次短眨眼在事件项中能获得更大的逐帧权重，背景上的额外闭眼仍由一般项直接纠正。预测事件检测和硬计数只作诊断，方案 B 则独立评价已生成曲线。[候选实现](../../scripts/experiments/blink_candidate_v4/candidate.py) · [候选配置](../../configs/training/blink_candidate_v4.yaml) · [方案 B 实现](../../scripts/experiments/blink_penalty_b/evaluator.py)

在以下冻结案例的初始预测上，分别用 `torch.autograd.grad` 求 `ordinary`、`event`、`total` 对预测数组的梯度，再取整个数组的 L2 范数。非眼维度梯度为零。总梯度按向量相加，范数一般不能直接相加。[冻结输入数组](../../outputs/blink_candidate_v4_frozen_20261115/) · [三项张量的定义](../../scripts/experiments/blink_candidate_v4/candidate.py)

| 初始错误 | 一般项梯度范数 | 事件项梯度范数 | 总梯度范数 | 总量／一般项 |
|---|---:|---:|---:|---:|
| 漏眨 `missing` | 0.050719 | 0.173962 | 0.224681 | 4.43 倍 |
| 背景多一次眨眼 `extra_one` | 0.050719 | 0 | 0.050719 | 1.00 倍 |
| 全程闭眼 `all_closed` | 0.137195 | 0.184218 | 0.269347 | 1.96 倍 |

这些梯度解释了初始修正集中在哪些位置。Adam 会按坐标的历史一阶、二阶矩调整步长，单个坐标上近似成比例的梯度放大，可能只带来很小的实际步长变化。本次只量到了梯度差和端点差，没有分离优化器造成的影响。正式模型还要把输出梯度通过解码器传给共享参数；不同通道、帧和样本可在同一参数上加强或抵消。现行阶段 1 在 51 个动作通道上等权归约，含双眼，另有 commitment；此处的 `ordinary` 只在双眼归约。阶段 2 还需根据输入生成离散码，正确重建参照中的眨眼和自主生成合理时刻的眨眼分别需要验收。[优化循环](../../outputs/blink_special_supervision_comparison_20261118/reproduce.py) · [阶段 1 训练实现](../../src/training/train_vqvae.py) · [阶段 1 监督与阶段 2 边界](dense-original-time-integration.md)

过去 v3→v4 的 11/17→14/17 保留了事件项，两组改变的是一般位置项的可靠帧覆盖。方案 B 首次重评的结构通过数 10→23 则比较同一目标优化前后的曲线。只有本报告第一张表固定一般项、单独开关事件项。原 v4 在冻结协议下仍为 `no_adoptable_candidate`；方案 B 的连续质量通过阈值也仍待标定。[v4 原对照](blink-candidate-v4-validation.md) · [方案 B 原对照](blink-penalty-b-validation.md)

## 公开研究里，专用项能带来多大变化

| 研究与对照 | 作者实际测得的变化 | 能说明什么 |
|---|---|---|
| OneShotAu2AV，2021 预印本，补充材料 §2.4.2 表 4。人像视频转卡通视频，保留 recycle 和 lip-sync loss 后加入 blink loss | 生成频率 **0.153→0.546 次/秒**，增加 0.393 次/秒，约为原来的 3.57 倍 | 单独加入该项可以明显改变有视觉动作输入的生成视频。表内未给同一测试集真值频率、逐事件命中率或频率的不确定性；无法据此算出自然度或时刻准确度提升多少。[作者原文与补充表 4](https://www.academia.edu/112152478/One_Shot_Audio_to_Animated_Video_Generation) · [arXiv 论文](https://arxiv.org/abs/2102.09737) |
| OneShotA2V，CVPR Workshops 2020，表 4、5。课程训练后期增加真实帧与生成帧的眼睛纵横比（EAR）L1 | GRID 的全图 SSIM **0.873→0.881**，Lombard GRID **0.913→0.922** | 量到的是图像相似度。论文的分阶段训练没有给同预算继续训练且关闭该项的误差区间，也没有给这两组的事件召回。[论文 §4.1.6、§6.6](https://openaccess.thecvf.com/content_CVPRW_2020/papers/w45/Kumar_Robust_One_Shot_Audio_to_Video_Generation_CVPRW_2020_paper.pdf) |
| MeshTalk，ICCV 2021。三维人脸序列表示学习，式 7 在所有帧上额外累计眼睑顶点平方误差 | 论文给出眼睑项及其与跨模态损失的权重；正文表 1 比较编码器输入和跨模态学习目标 | 与本项目最接近的是通过加权提高稀少眼部运动的影响。论文训练时有表情序列，语音推理时另行采样离散表示；正文表 1 没有给眼睑项单独开关的眨眼事件收益。[论文式 6–8、表 1](https://openaccess.thecvf.com/content/ICCV2021/papers/Richard_MeshTalk_3D_Face_Animation_From_Speech_Using_Cross-Modality_Disentanglement_ICCV_2021_paper.pdf) |

若要把本项目的结果推进到训练决策，最有区分力的对照是在相同 VQ-VAE 初始化、样本顺序、掩码、一般项、更新预算下，只改变附加事件项。在同一批留出片段上配对报告漏眨、额外眨眼、闭合峰值、背景误差及其他通道重建变化，并同时给每个指标的分母与按片段估计的不确定性。语音自主生成另看频率、时长分布及盲评自然度。这样才能判断事件项是否改善了共享模型对稀少事件的学习，以及重建收益能否传递到最终动画。[当前训练与评价边界](dense-original-time-integration.md) · [真实数据检测阈值调查](blink-threshold-investigation.md)

从仓库根目录运行以下命令即可复现逐例结果。目标 JSON 路径须尚不存在。

```bash
PYTHONPATH=. .venv/bin/python outputs/blink_special_supervision_comparison_20261118/reproduce.py /tmp/blink-special-comparison-recheck.json
```
