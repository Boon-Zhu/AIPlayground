# 眨眼候选 v3：原时间监督对照与统一验收

2026-11-08。**结论：原时间监督值得继续作为简化方向，但本次冻结候选仍为 `no_adoptable_candidate`，不能接入正式训练。** 相同 17 个受损例中，硬指标回退由 v2 的 11 例降至 v3 的 6 例；15 例的原时间均方误差优于 v2。剩余问题包括真实的额外闭合残留，以及旧硬评价对近准确曲线的峰、平台和阈值边界过于敏感，不能混成一种失败解释。

本轮按用户指定分工完成：主代理设计公式、尺度、监督交接与协议；两个子代理分别实现核心和运行器／窗口；第三个代理独立核对；主代理执行相关回归、正式冻结实验、查看曲线并统一验收。[独立核对报告](blink-candidate-v3-review.md) 保留独立发现与复核结果。

## 参数与实际改动

[实施契约](../plans/blink-candidate-v3-design.md)、[冻结协议](../../.scratch/loss-design/PROTOCOL-12-v3-2026-11-08.md) 与 [Hydra 参数](../../configs/training/blink_candidate_v3.yaml) 在正式运行前登记。

| 项目 | 本轮固定值／行为 |
|---|---|
| 事件资格 | 0.35，仍为暂定值，未按结果调阈值 |
| 位置／相邻变化误差 | 权重 1／0.25；平方残差，数值零区 1e-7 |
| 完整事件／一般监督 | 权重 1／1；分别归约，事件不被长背景稀释 |
| 一般位置监督 | 原 GT 有限锚点，grid=1、cap=32、prominence=.02、separation=3 |
| 时间处理 | GT 原时间固定；无时间免罚、目标平移、阶段重采样、时刻／时长代理或动作×时间交互 |
| 窗口 | 长度90、stride45、alignment3；完整支持前后2帧证据；事件／frame／pair独立归权 |
| 优化 | CPU单线程、float64、Adam 120步、lr=.01、seed42、更新后限制到[0,1] |

核心为 `total = event + ordinary`：事件范围内逐帧幅度与变化监督，一般项为有限位置锚点及可靠相邻变化。一般监督覆盖事件内外；这是回到原时间后的明确设计调整，不再需要 v2 的平移豁免。预测拓扑只参与 detached 匹配、次数与诊断，不改变训练目标或权重。额外事件没有另设可微惩罚，由固定的一般监督修正；此处的实际效果是本轮必须接受检验的一部分。

因此，这是一组按新语义设计的简化候选，不是只改变 `timing_tolerance_frames` 的单参数消融；v2 该参数原本已经为0。结果不能单独证明是哪一个被移除的机制造成了差异。

独立核对还补上了 S7 的边界：GT 最终恢复未知，但已观察支持长度超过90帧，也须隔离。v3 核心和独立计划器同时实现，保持未知属性；短不完整 GT 的可靠事实仍保留一般监督。v2 冻结文件没有修改。

## 冻结执行与可复现证据

- [冻结记录](../../outputs/blink_candidate_v3_frozen_20261108/frozen.json)：SHA256 `b8e29d0959c2dacdb1e1769624ead2b7c55f760c0b86b6e4bd5099e6f17ce9f6`。
- [机器判定](../../outputs/blink_candidate_v3_frozen_20261108/decision.json)：25/25 完成，6个受损例回退，运行中绑定文件变化为空。
- [逐例 v2/v3 对照](../../outputs/blink_candidate_v3_frozen_20261108/comparison.json)：GT、initial、statuses 与 v2 逐例指纹完全一致，硬评价配置一致；不横比两种定义不同的 soft total。
- 独立复核23个 v3依赖及74个 v2参照文件；去除交集共86个绑定文件。检查配置／协议、25例输入、最终数组合法性、120步历史和梯度隔离，见 [复核清单](../../outputs/blink_candidate_v3_review_20261108/audit.json)。
- 峰值 RSS 747,344 KiB（约729.8 MiB），各例耗时合计约5.24秒，冻结产物1,839,222字节。计时不是整体墙钟或模型训练时长。绘图产物约3.17MiB。
- Windows E: 实测空闲227,299,438,592字节；本轮相关测试串行使用磁盘临时目录。没有重跑产生大型检查点的全项目训练测试，没有操作其他训练进程。

正式命令（复现须另取新输出目录）：

```bash
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
taskset -c 8 .venv/bin/python -m scripts.experiments.blink_candidate_v3.runner \
  training=blink_candidate_v3 \
  training.blink_candidate_v3.mode=frozen \
  training.blink_candidate_v3.output_dir=outputs/blink_candidate_v3_reproduction \
  hydra.run.dir=outputs/blink_candidate_v3_reproduction_hydra
```

开发链路只运行 exact、missing_eye 两例，保留在 `artifacts/evidence/blink/blink_candidate_v3_development_chain_20261108`；已发现的硬回退没有引发临时调参或门槛调整。正式25例独立保留。

## 曲线与同口径结果

[四例焦点图](../../outputs/evidence/blink/blink_candidate_v3_frozen_20261108_figures/focus.png) 使用黑色 GT、蓝色初始预测、橙色 v2、紫色 v3；保留所有帧，没有平滑或隐藏片段。

全部25例分为 [第1页](../../outputs/evidence/blink/blink_candidate_v3_frozen_20261108_figures/all_cases_01.png)、[第2页](../../outputs/evidence/blink/blink_candidate_v3_frozen_20261108_figures/all_cases_02.png)、[第3页](../../outputs/evidence/blink/blink_candidate_v3_frozen_20261108_figures/all_cases_03.png)、[第4页](../../outputs/evidence/blink/blink_candidate_v3_frozen_20261108_figures/all_cases_04.png)、[第5页](../../outputs/evidence/blink/blink_candidate_v3_frozen_20261108_figures/all_cases_05.png)。[绘图清单](../../outputs/evidence/blink/blink_candidate_v3_frozen_20261108_figures/manifest.json) 绑定输入、脚本与图片；焦点图 SHA256 `2ebb308d80797879c2bff8d75837212fb6310764a1a6aa4aa7b0caacbd1d6f07`。

| 同一17个受损例 | v2 | v3 |
|---|---:|---:|
| 相对初始曲线的硬 penalty 改善 | 6 | 11 |
| 相对初始曲线的硬 penalty 回退 | 11 | 6 |

v3 的17例原时间 MSE 均低于各自初始值；其中15例低于 v2最终值，extra_one／extra_two 两例高于 v2。MSE 是可靠帧上两个眨眼通道的直接均方误差，独立于事件匹配；它能补充观察，不能替代次数和完整过程门槛。

| 代表案例 | 初始 hard | v2最终 hard | v3最终 hard | v2最终 MSE | v3最终 MSE |
|---|---:|---:|---:|---:|---:|
| shifted | .562500 | .568770 | .695237 | .0427512 | 2.05e-7 |
| missing | 2.500000 | 7.747393 | .696087 | .0619940 | .0005924 |
| missing_eye | .450000 | 3.624505 | .649406 | .0231595 | .0002962 |
| merged_events | 3.249698 | 3.249754 | 1.232347 | .1199786 | .0018883 |
| all_closed | .749889 | 7.684573 | .648389 | .0345132 | .0185534 |
| extra_one | 1.000000 | .000000 | 1.618803 | .0042969 | .0338363 |
| extra_two | 3.000000 | .000000 | 50.618803 | .0053094 | .0606815 |

准确曲线、真实局部波动、明确无事件、低幅度真值、前后基线不同的准确曲线保持 loss／自梯度为零。全未知返回零且硬评价为证据不足；未知及非眨眼通道梯度严格为零。初始次数排序仍为多一次 `1.0004654` ＜漏一次 `2.6808595` ＜多两次 `3.0013936`，离散评分不冒充优化目标。

## 六例失败须分别解释

### 真实额外动作未消除：extra_one、extra_two

extra_one 最后仍有一次额外闭合。extra_two 的两个额外峰被扩散／合并成一个宽缓凸包，42–65帧共24帧仍在0.35阈值以上；峰值约.483。额外时长罚为49，总 hard penalty 达50.6188。此例虽然整体 MSE 比初始低，但持续闭眼变长，不能解释成单纯指标误判。

这两例的原时间 MSE 也明显劣于 v2。它们指出当前“有限 GT 锚点＋相邻变化”的一般监督在固定120步内未能充分消除事件外的宽缓偏移；变化变平缓不等于恢复正确背景值。有限位置约束分布与优化收敛速度都需进一步核实，当前证据不足以归因于学习率一个因素，也不证明该凸目标的最终极限必然错误。

### 近准确曲线仍被旧评分判差：shifted、swapped_events

shifted 最终 MSE 约2.05e-7，最大逐帧误差约.000955；swapped_events 最终 MSE 约6.01e-8，最大误差约.000732，事件数均符合真值。然而两例 hard 仍比初始更差。

旧评价通过阈值连段及绝对最大值附近的容差平台提取时刻和阶段边界。微小幅度差就可能移动代表时刻或阈值边界，再影响重采样过程误差和阶段时长罚。shifted 最终的旧阶段时长误差为闭合3帧／恢复1帧，尽管原始曲线已近乎重合。这是需要独立复核的指标敏感性，不能作为恢复复杂时间对齐算法的证据。

### 补眼效果与旧质量排序冲突：missing_eye、bilateral_offset_missing

missing_eye 从缺失一眼改善为两眼均有完整过程，仍是一次事件、无漏无额外；新增眼峰值约.868，对照真值.95，尚有幅度不足。旧评价对完全缺眼只加原始质量误差1.5，而补眼后叠加阶段时长、恢复等误差，质量误差达6.4557，最终 penalty 从.45升到.6494。应同时承认实际补全和未达到准确幅度，不能用单个分数将其等同于 v2 的事件碎片化。

bilateral_offset_missing 每眼仍各有一个阈值闭合段，但最大值帧分别为16／21，超过2帧双眼配对范围，旧评价把它拆成两次事件、额外一次；MSE 从初始.0596875降至.0002963。这里混合了未完全恢复的峰形误差和离散配对敏感性，不能直接宣称“无真实问题”或“同眼多眨了一次”。

## 验证、结论与下一步

- 核心38项、独立语义14项、运行器／窗口消费40项分别通过；主代理再运行涵盖 v1/v2/v3、眨眼参照与有限锚点的相关回归，**229 passed，5.19秒**。这不是全项目回归声明。
- 新增9个 Python 文件 Ruff check／format通过，scoped Pyright **0 errors / 0 warnings**，`git diff --check`通过。
- 主代理对窗口计划另核对15,176个完整事件与 v2计划等价案例，以及15,176个不完整事件的隔离或等价案例；[记录](../../outputs/blink_v3_window_audit_20261108.json) 保留源码指纹。完整事件／partial窗口的实际loss与散射梯度归约由独立测试验证。
- 本次按原门槛保留失败判定，不放宽阈值、不补优化步数、不修改冻结结果；12本轮无可采用候选，13／14对应路径继续阻塞。没有修改正式训练入口、没有启动模型训练、没有提交或推送。

主代理建议继续保留原时间简化方向，优先处理两个具体问题：一是事件外长期偏移与额外闭合如何得到足够的位置约束，二是独立硬评价对近准确曲线及缺眼补全的排序是否符合已定动作语义。它们需要各自验证；不应通过改旧门槛把本轮结果追认为通过，也没有证据要求现在恢复时间平移和交互项。后续方案须另存新版本及新协议。
