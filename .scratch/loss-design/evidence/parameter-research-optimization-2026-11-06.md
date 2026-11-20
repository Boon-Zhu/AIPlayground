# 阶段 1 新 loss：权重、优化器与低成本标定调研

日期：2026-11-06。状态：供整体审核的研究建议，尚未冻结为训练协议。本次只读取代码、配置、准备说明与原始来源，未扫描真实数据，未运行梯度 probe、模型前向或训练，未修改运行代码。

## 结论与建议数字

首轮采用固定权重，不引入动态 GradNorm；保留现有 VQ-VAE 结构，从头训练一组新 loss。建议起点为 **多跨度变化 1.0、有限锚点 0.1、commitment 0.25**。变化项的每个跨度权重为 `1 / 跨度数`、五个功能组各 `0.2`，使外层 1.0 的含义不随项数膨胀。以上是工程起点，不能声称论文已经证明它们适合本数据；最终须连同主报告的跨度、尺度下限与活动参数一起审核。

| 参数 | 首轮建议 | 理由与边界 |
|---|---|---|
| `loss_weights.multi_span_change` | `1.0` | 主项已经按通道×跨度训练尺度归一化；不搬用旧 velocity 的 10.0 |
| `loss_weights.anchors` | `0.1` | 有限锚点保持辅助地位；只保证系数较小，不保证实际梯度恰为主项的十分之一 |
| `loss_weights.commitment` | `0.25` | 保留已有实际 β；对新归一化目标仍需观察相对梯度 |
| `loss_weights.l1` / `velocity` | 新配置可显式 `0.0` / `0.0` | 选择 `finite_anchors` 与 `multi_span_directional_change` 后旧分支本就返回零，显式零便于审核，不能只改这两个数而忘记切 objective |
| `span_weights` | 每项 `1/K` | 如五个跨度，每项 `0.2`；具体跨度由整体方案确定 |
| `group_weights` | 五组各 `0.2` | 组内先平均；组间等权不等于每个通道等权 |
| `state_weights` | 静止 `1.0`，活动 `1.0` | 按状态分别取均值后等权，避免静止数量自然压过活动；不根据稀有度自动增权。unknown 状态在当前实现中固定为 `1.0` |
| `position_supervision.channel_weights` | 所有动作通道 `1.0` | 锚点按实际有锚点通道的权重和归一化；不含 `_neutral` |
| penalty | `l1`，`huber_delta: null` | 保留主候选；不增加 Huber 消融 |
| AdamW | `lr=1e-4`，`betas=[0.9,0.999]`，`weight_decay=1e-4` | 沿用已有优化器；源码没有传 eps，使用库默认值，不把 EMA epsilon 混作 AdamW epsilon |
| schedule | `epochs=100`，`warmup_steps=1000`，cosine 到 `min_lr=1e-6` | 固定全程日程；100 是预算，不是收敛保证 |
| batch / seed | `batch_size=32`，`seed=42`，`num_workers=4` | 保留可解释的既有起点，不加入 batch/LR 搜索 |
| gradient clip | 全模型 L2 norm `1.0` | 保留现有实现，报告裁剪前 norm 才能判断是否长期被裁剪 |
| EMA | `decay=0.99`，`epsilon=1e-5` | 维持现有语义；EMA 本身不由 AdamW 更新 |
| precision | 现有 FP32 路径 | 不同时加入 AMP 或编译优化变量 |
| 验证与保存 | 每 epoch 验证；按同一固定新 loss 的 val total 保存 best；紧凑保存最近两轮 | 不新增动作质量最佳候选；后续离散码应绑定明确选用的 best 权重，而非误用最终裸权重 |

旧云端报告记录阶段 1 曾用 batch 32 跑 100 epoch，best 出现在 epoch 26；这是历史运行事实，并不证明新 loss 也应在第 26 轮停止。阶段 2 的早期过拟合结论不能直接挪给阶段 1。此次不以历史耗时预测新 loss 的耗时。[本地历史记录](../../../docs/reports/cloud-full-training-run.md)

## 代码核查：实际在优化什么

### Commitment 没有重复乘，配置却有误导点

`_VQVAEQuantizer.forward` 先在潜变量维度上取平方误差均值，再按有效离散码取均值，返回未加权 `commitment_loss`。`VQVAE` 保存 `self.commitment_cost`，但没有在 forward 消费它；真正生效的是 `vqvae_loss` 中 `weights.commitment * commitment`。因此当前默认实际系数是 **0.25，不是 0.25×0.25=0.0625**。仅修改 `model.commitment_cost` 不会改变训练力度；首轮建议两处都保留 0.25 并在协议明确训练组字段为实际生效项，而不在本轮顺带改变模型 API。[量化器与模型](../../../src/models/vq_vae.py)，[损失聚合](../../../src/training/losses.py)

VQ-VAE 原论文采用 β=0.25，同时明确 β 的选择取决于重建项尺度；其附录给出 EMA 更新并报告 decay=0.99。它支持保留这个起点，但没有证明对本项目的多跨度归一化损失仍然最优。commitment 只对 Encoder 施加梯度，Decoder 不受它直接监督。[VQ-VAE 原论文 §3.2、附录 A.1](https://arxiv.org/html/1711.00937v2)

### 权重存在三种不同归约，不应靠字段名猜测

| 层级 | 当前实际运算 | 使用建议 |
|---|---|---|
| 跨度 | 每跨度单独归约，再按权重直接相加；没有除总权重 | 显式令跨度权重和为 1 |
| 功能组 | 组内有效通道平均，再按组权直接相加；没有除组权和 | 五组各 0.2 |
| 活动/静止/unknown | 每个非空状态先做 pair 加权均值，再按非空状态的权重和归一化 | `0:1, 1:1` 不受两类样本数量直接支配；unknown 是第三类且固定权重1 |
| 锚点通道 | 每通道锚点误差均值，再除实际非空通道的权重和 | 每动作通道1即可 |
| 主项/锚点/commitment | 直接求和，不归一化外层权重 | 不再把1、0.1、0.25除以1.35 |

`validate_change_span_weights()` 中的 `normalized` 只规范键值格式，不会让权重和变成1。五跨度与五组都填1时，在各项均存在且均值接近的条件下，变化项会比两级权重和均为1的配置放大约25倍。空跨度/空组跳过，但代码不重新分配它们的权重，须保留这一实际语义。[跨度校验](../../../src/training/loss_scale_calibration.py)，[状态与功能组归约](../../../src/training/activity_supervision.py)，[多跨度聚合](../../../src/training/losses.py)

有限锚点当前直接使用原始 Blendshape 幅值 L1，没有除以通道×跨度变化尺度；变化项则会除尺度。因此只比较 loss 数值，或只用 `anchor_weight < change_weight` 的现有配置校验，不能证明变化梯度更强。日志各分项已经乘权；`multi_span_change` 又等于各 `change_span_*` 之和，统计时不得重复相加。[阶段 1 参数校验与日志](../../../src/training/train_vqvae.py)，[损失返回值](../../../src/training/losses.py)

### Scheduler 按 step，EMA 的更新时机也按 forward

`build_scheduler` 设置 `total=epochs * len(train_loader)`，训练循环每次 `optimizer.step()` 后立即 `scheduler.step()`。warmup=1000 指1000个优化器步，不是1000 epoch。DataLoader 为 `drop_last=False`，故一个 epoch 的 step 数取决于最终合格训练窗口数，不是片段总数；在冻结范围前不能计算精确总步数。`lr_scheduler.name` 当前没有进入分支校验，代码实际固定为 LambdaLR warmup+cosine，改这个字符串不能换调度算法。[实现](../../../src/training/train_vqvae.py)

λ(0)=0，标准 LambdaLR 初始化语义下第一步参数更新的 LR 为0，但 train-mode 前向仍更新 EMA；随后线性升至峰值。把 epochs 由100改为20会同时改变 cosine 曲线，不是简单“截取100轮训练前20轮”。总步数应大于warmup；若另行批准极小训练试跑，其调度必须按试跑预算另定，不能用1000 warmup覆盖全部试跑。

AdamW 接收全部 `model.parameters()`，没有 bias 免衰减分组；码本是 buffer，未进入优化器。库定义的 weight decay 与动量、二阶矩分离，不应把它当作额外 loss 权重；保留1e-4旨在减少同时变化的条件，不代表已经解决过拟合。[PyTorch AdamW 官方文档](https://docs.pytorch.org/docs/2.9/generated/torch.optim.AdamW.html)，[本地构造函数](../../../src/training/train_vqvae.py)

seed=42 会设置 Python、NumPy、Torch；当前 `cudnn_benchmark=true` 允许算法选择。建议保留现有设置并记录环境，不承诺跨硬件位级复现；若另行要求严格确定性，需单独确认完整 deterministic 策略，不能声称单改 seed 或关闭 benchmark 就已经充分。

### EMA 平滑存在与官方实现不同的历史行为

当前源码使用 `smoothed_size = ema_cluster_size + epsilon * n_current_batch`；DeepMind Sonnet 使用 EMA 计数总量 `n_ema`，按 `(ema_cluster_size+epsilon)/(n_ema+K*epsilon)*n_ema` 平滑。二者不等价，且本项目的平滑项会随末尾小 batch 的有效离散码数改变。这是静态确认的实现差异，尚不是本轮质量故障证据；建议记录并保留现有实现，不在单组新 loss 首轮隐含加入 EMA 算法变更。[本地 `_ema_update`](../../../src/models/vq_vae.py)，[DeepMind 官方 `VectorQuantizerEMA`](https://github.com/google-deepmind/sonnet/blob/v2/sonnet/src/nets/vqvae.py)

## GradNorm 可借鉴什么，不能据此宣称什么

GradNorm 在共享层测量各任务加权梯度，通过相对训练速度动态更新权重，并在更新后约束权重和。论文的 “GradNorm Static” 是先完成动态 GradNorm 训练，再对历程权重取时间平均、重新训练固定权重模型；它不是“随机初始化上测一次梯度就获得最优权重”。本轮只采纳检查梯度贡献的思想，不添加动态权重状态、α 超参数或额外训练组，也不称下述探针为 GradNorm 算法。[原论文 §3、Algorithm 1、§5.2](https://proceedings.mlr.press/v80/chen18a/chen18a.pdf)

## 一次低成本、无参数更新的探针建议

这是后续可批准的校准设计，**此次没有运行**。它读取少量真实训练样本，仍属于真实数据访问；“不训练”不等于“没有数据访问”。

1. 先冻结数据资格、尺度资产和锚点/状态参数。只从最终合格 train 中取128个不同源片段，覆盖来源和已知活动/静止/眨眼证据，每片段至多一个固定窗口，组成4个batch，每batch32。覆盖不足直接报告，不从val/test借样本。固定seed=42与样本清单。
2. 构建一份全新随机初始化 VQ-VAE 副本，保存参数及所有buffer指纹；执行 `model.eval()`，但保持autograd开启，不创建优化器，不调用 `.step()`。**不能只用 `torch.no_grad()` 来防EMA更新：train-mode forward在no_grad下仍会改码本。** 当前结构无Dropout/Norm，eval主要可隔离EMA副作用。结束后复核参数和buffer完全未变。
3. 对未加权 `L_change`、`L_anchor`、`L_commitment` 分别调用梯度计算。动作两项在 Decoder 与 Encoder 分开记录；commitment必须在Encoder侧比较，不能在Decoder上把其零梯度误判为失效。报告各层/全Encoder、全Decoder的L2梯度范数与两动作项的梯度夹角、每项loss、有效样本量、初始化码本使用数。
4. 同时报告建议权重1/0.1/0.25乘后的范数，取4批中位数及范围；额外计算总梯度norm是否会超过clip=1。少量样本上严重的单项异常或近零梯度先定位尺度下限、空掩码和图连通性，不自动用超大权重补偿。4个batch不足以证明全数据稳定性。
5. 如需一次性修正锚点权重，可把 `0.25 × median(G_change)/median(G_anchor)` 作为参考，再限制到 `[0.05,0.5]`；这里0.25是本项目“锚点保持辅助”的工程目标比例，不是论文结论。首选在全Decoder比较并同时检查Encoder，分母近零则不应用公式。修正数值应在正式训练前记录并冻结，不在训练中持续更新；主项1与commitment0.25先保留。此规则为可选校准提案，未获数据支持，不自动替代上表的0.1。
6. 随机初始化的码本尚未适配数据，因此本探针只能排查数量级、空梯度和实现连接，无法验证收敛或可靠确定commitment最优值。若确需观察EMA和参数共同适配后的梯度，必须另行批准有限optimizer步的真实训练试跑，明确步数/目录/是否丢弃状态；不能把这种试跑称为无更新探针，也不能把probe后的EMA状态带入“从头训练”。

不需要完整HPO即可把本轮收敛为“一组明确数字 + 一次无更新梯度核查 + 全程固定”。无更新探针不能代替真实训练，也不能补足已延期的动作质量验收。

## 范围与待整体审核事项

沿用已确认的28,631片段云端母集、原split、排除pending后再冻结最终集合；阶段1不消费音频缓存。新权重用于生成独立的新离散码，后续阶段2才复用核验一致的音频特征。本文不决定最终数据数量、不启动训练、不新增质量验收门槛。[当前准备说明](../PREPARATION-2026-11-03.md)

权重与优化建议可独立准备，但正式运行仍需有可消费的尺度、缺失证据、活动与锚点资产。本报告没有把当前null配置当作已经完成标定，也没有把历史weighted loss与新weighted loss直接比较。
