# 自身历史训练调研：Teacher Forcing、历史反馈与离散码模型

- ACK：`ACK-HISTORY-RESEARCH-01`
- 调研日期：2026-10-22
- 仓库基线：`5446358c8311`
- 状态：仅调研，不训练、不测试、不修改代码/数据/README，不提交
- 对应问题：[`loss-design-discussion.md` Q2](../plans/loss-design-discussion.md#未决事项)，即训练时是否纳入模型自身预测历史；本文不替用户定案

## 结论先行

当前证据不足以判定本项目应否改为自身历史训练。更准确的判断是：

1. **Teacher Forcing（TF）仍可成立，且不能因“存在 exposure bias”就直接放弃。** CodeTalker 使用离散运动先验，却在第二阶段保留 TF，并以连续特征正则和运动重建训练；StreamingTalker 到 2026 年仍以固定长度真值历史和 TF 训练条件预测器。二者是本领域和近域的直接反例，但它们都通过连续潜变量/运动重建提供监督，并不是离散码交叉熵。
2. **经典自身历史方法并没有给出通用的长期稳定保证。** Scheduled Sampling 有实用案例，但 Huszár 指出其目标在序列分布意义上不一致；Transformer 两遍版本中，纯 argmax 历史全面退化，只有不跨第一遍反传的连续嵌入混合接近 TF，跨两遍反传反而更差。
3. **“模型看到自身历史”与“跨界对采样决策反传”是两件事。** Self Forcing 在训练时真的自回归生成历史，但明确把前序帧写入 KV cache 的过程放在 `no_grad` 下，并只对选定去噪步反传。因此它验证的是前向暴露和当前步监督，不支持“必须通过全历史反传”。
4. **本项目引入自身历史后最有把握获得的是在偏离轨迹上的覆盖和训练—推理一致性，而不是误差持续有界。** 项目以 `argmax` 离散码反馈；若直接作为下一时刻输入，采样决策本身不可微。短 rollout、停梯度和真值目标 CE 是可实施的项目推断，尚无本项目实验，也不等价于 DAgger 的访问状态 oracle。
5. 现有本地诊断支持“自主历史与输出退化相关”，但不支持“单码错误必然滚雪球”。[训练/验证历史对照](train-val-history-investigation.md) 第 75–78 行明确指出，单次错误必然持续放大仍缺少证据；[音频与历史诊断](audio-history-investigation.md) 也只在 5/10 码前缀后观察到 10 步、10 Hz 的有限窗口，并未证明修复方法或长期机制。

本文使用以下证据标签：

- **【论文事实】**：原文或论文算法明确写出。
- **【源码事实】**：作者官方仓库代码明确实现。
- **【项目推断】**：从原文和本项目约束推导，尚未在本项目验证。
- **【未证实】**：没有找到足以支持一般性结论的一手证据。

## Q2 需要拆开的五个问题

“是否使用自身预测历史”不能只用一个 Boolean 表示。至少要分别判断：

| 维度 | 本项目的关键问题 |
|---|---|
| 历史来源 | 始终真值、真值加噪声、真值与模型预测混合，还是完全由模型逐步生成 |
| 监督来源 | 同一绝对时间的真值离散码、连续码本向量/重建运动，还是能对偏离状态给出动作的 oracle |
| 梯度路径 | 只训练当前预测，还是让未来损失跨过先前的 `argmax`/采样决策反传 |
| 误差保证 | 只是希望学到纠错，还是有可复核的长期误差或性能界 |
| 任务边界 | 语言、语音、3D 面部、人体动作、视频扩散或机器人控制 |

因此，以下方案不能互相替代：

- **噪声化真值历史**不等于模型自身历史。
- **真值与模型码混合的一次前向**不等于逐步自回归 rollout。
- **固定真值目标对偏离前缀做 CE**不等于 DAgger。
- **生成完整历史但停梯度**不等于通过全历史反传。
- **连续扩散或连续运动潜变量上的结果**不能直接证明 VQ 离散码 `argmax` 反馈同样适用。

## 经典方法

### Scheduled Sampling

【论文事实】Bengio 等在每个时间步以 coin flip 决定使用前一真值 token 或模型自己的样本/argmax，同时仍用真值目标 token 计算损失；训练概率逐步从 TF 退火到自身预测历史。[Scheduled Sampling 原文 §2](https://arxiv.org/pdf/1506.03099)

【论文事实】原实验**没有跨被采样的历史决策反传**。论文明确说，虽然理论上可以把后续损失反传到先前的采样选择，但实验没有这样做，而将其留给未来工作。[同上 §2](https://arxiv.org/pdf/1506.03099)

【论文事实】Huszár 把 Scheduled Sampling 的训练目标改写为 KL 目标，指出它是 improper objective。对二步序列，当使用模型预测的概率趋于 1 时，全局最优会趋向边缘分布相乘的分解分布，而不是真实联合分布；中间混合概率对应的最优也位于两者之间。[Huszár §4–§5](https://arxiv.org/html/1511.05101)

【边界】该批评针对序列生成与分布估计目标，并不证明所有以自身历史做辅助正则的训练任务都无收益；但它足以否定“Scheduled Sampling 有长期稳定性保证”的说法。对以复现真值为目标、仍用真值标签监督的本项目，风险主要是目标含义改变：偏离状态下的同一绝对时间真值仍可监督，却不一定是最容易恢复到参考轨迹的动作。

### DAgger 与 oracle 条件

【论文事实】DAgger 让当前策略或当前策略与 expert 的混合策略访问状态，在**这些访问到的状态 `s`** 上查询 expert 动作 `π*(s)`，再把各轮 `(s, π*(s))` 数据聚合训练。[DAgger 原文 Algorithm 3.1](https://arxiv.org/pdf/1011.0686)

【论文事实】其理论保证要求 no-regret 在线学习、有界且通常强凸的代理损失，以及误差归约/恢复代价假设。即使如此，原论文也说明一般状态不匹配代价 `u` 最坏可达到 `O(T)`；在该情形下，还原为模仿学习并不能自动消除长期误差。[同上 §2.2、§4](https://arxiv.org/pdf/1011.0686)

【项目推断】本项目已有同一片段各绝对时间的真值码。若给定模型生成前缀 `ĉ_<t`，继续以真值 `c_t` 做 CE，**可以训练模型在偏离历史下预测参考序列的下一码**。这是有明确监督的固定标签训练。

【项目推断】但它不是 DAgger 的一般 oracle：DAgger 的标签定义为“专家在策略实际访问的状态下会选择什么动作”。本项目没有证明，对任意错误前缀，绝对时间真值 `c_t` 同时是保持口型同步、自然恢复并回到参考表演的最佳纠偏动作。故最多可称其为 **fixed-label off-policy history training**，不应借用 DAgger 的长期性能保证。

### Professor Forcing

【论文事实】Professor Forcing 同时运行 teacher-forced 与 free-running 模式，用判别器区分两种 hidden dynamics；生成器同时接受真值 NLL 和对抗目标，以缩小采样模式与 TF 模式的状态分布差异。[Professor Forcing 原文 §2](https://arxiv.org/pdf/1610.09038)

【论文事实】作者明确把“无需近似离散空间反传”列为相对 GAN 的一个优势；梯度主要通过 hidden states/判别器提供，而不是假设离散 argmax 可微。[同上 §3](https://arxiv.org/pdf/1610.09038)

【证据边界】论文报告字符语言模型、原始波形语音、手写和图像生成上的似然、样本质量或 hidden-state 分布改善，没有给出任意长序列误差有界的定理。作者官方仓库仍标注为 under construction，因此复现风险高于论文结论本身。[作者代码](https://github.com/anirudh9119/LM_GANS)

## Transformer 两遍 Scheduled Sampling

【论文事实】Mihaylova 与 Martins 的第一遍 decoder 使用 gold target 并行得到每个位置预测；第二遍 decoder 再按 schedule 混合 gold token 与这些预测，并只在第二遍输出上计算 CE。它不是一次真实的逐步自身递归 rollout。[论文 §3.1](https://aclanthology.org/P19-2049.pdf)

【论文事实】作者比较了按位置替换的多种历史表示：直接 argmax、top-k 混合、softmax 混合、Gumbel-Softmax 混合和 sparsemax 混合；部分设置还尝试跨两遍 decoder 反传。[论文 §3.2–§3.3](https://aclanthology.org/P19-2049.pdf)

【论文事实】Table 2 的 test BLEU 很关键：

| 方法 | DE–EN test | JA–EN test |
|---|---:|---:|
| TF baseline | **29.62** | 19.46 |
| 不跨两遍反传，argmax 历史 | 20.57 | 15.13 |
| 不跨两遍反传，top-k 混合 | 29.42 | **20.24** |
| 不跨两遍反传，Gumbel-Softmax α=10 混合 | 29.58 | **20.87** |
| 跨两遍反传，softmax α=1 混合 | 27.60 | 17.93 |

来源：[ACL 2019 Table 2](https://aclanthology.org/P19-2049.pdf)。作者自己的结论也只是“接近 baseline，部分模型最多约 1 BLEU 的小幅改善”，并观察到跨两遍反传时性能更早退化；不能表述为显著突破。

【源码入口】作者官方实现：[deep-spin/scheduled-sampling-transformers](https://github.com/deep-spin/scheduled-sampling-transformers)。

【项目推断】这组结果对本项目最直接的警示是：离散 Transformer 中简单用 argmax 替换真值历史风险很高。连续嵌入混合可以保留梯度，但 Transformer 语言任务中跨两遍反传没有带来稳定优势，不能据此推定对本项目有益。

## 同领域反例：TF 并未被淘汰

### CodeTalker，CVPR 2023

【论文事实】CodeTalker 第一阶段学习 VQ 离散运动先验；第二阶段冻结 codebook 和 motion decoder，自回归 Transformer 仍采用 **teaching-forcing**。它没有以离散码 CE 为主损失，而是同时优化：

1. 预测连续运动特征 `Ẑ` 与量化特征 `Z_q` 的特征正则；
2. 解码后运动 `M̂` 与真值运动 `M` 的重建损失。

[CodeTalker §3.2](https://arxiv.org/pdf/2301.02379)

【论文事实】论文补充实验还报告，纯离散码 CE 的替代路径不能很好地收敛；加入特征正则和运动损失后明显改善。[CodeTalker Appendix B.2](https://arxiv.org/html/2301.02379)

【源码事实】作者官方仓库公开了对应实现：[Doubiiu/CodeTalker](https://github.com/Doubiiu/CodeTalker)。

【项目推断】CodeTalker 说明“使用离散运动先验”不必然等于“只能做离散 CE”或“必须放弃 TF”。其成功证据来自连续特征与解码运动的 regularity/reconstruction，而不是证明 TF 本身解决了 exposure bias。它不能直接支持本项目保持现状，但构成必须保留 TF 对照组的重要反例。

### StreamingTalker，AAAI 2026

【论文事实】StreamingTalker 同属语音驱动 3D 面部动画，也使用 VQ-VAE 运动潜空间和一个自回归扩散条件预测器；但训练与推理都使用固定长度历史，条件 Transformer **采用 teacher forcing**，用真值 `z_past` 生成当前帧条件，再以连续 latent、顶点和 velocity 损失监督。[StreamingTalker §3](https://arxiv.org/html/2511.14223v1)

【出版信息】AAAI 官方记录发表于 2026-03-14。[AAAI 页面](https://ojs.aaai.org/index.php/AAAI/article/view/38162)

【边界】它虽然推理时把最近生成帧作为后续历史，训练阶段仍使用固定真值历史；而且第二阶段预测连续 latent，不是 `argmax` 离散码分类。因此不能据它宣称“本项目也应继续 TF”，但可以反驳“2026 年所有近域工作都已改为 self-rollout 训练”这一概括。

## 2024–2026 近期方案

### Diffusion Forcing，2024

【论文事实】Diffusion Forcing 对每个 token 采样独立噪声级别，并训练因果模型在带噪真值 token 上预测噪声。按论文的统一视角，TF 是每个目标被完全遮蔽、过去保持干净的极端；Diffusion Forcing 则覆盖带不同噪声的过去，目标是最大化这些噪声序列上的 ELBO。[论文 §3](https://arxiv.org/html/2407.01392)

【论文事实】训练历史仍来自真实数据加噪，不是模型推理时逐步生成的自身样本；推理时才通过模型 latent 和部分带噪历史滚动。[同上 §3.2](https://arxiv.org/html/2407.01392)

【证据边界】论文的定理是关于噪声序列分布的 ELBO/下界，不是“任意长自回归误差有界”。视频上报告了远超训练长度仍稳定的经验结果，并主动对过去 token 加小噪声；任务为连续视频/时间序列，未见离散 VQ 分类结果。[同上 §4、Appendix A](https://arxiv.org/html/2407.01392)

【源码入口】作者官方代码：[buoyancy99/diffusion-forcing](https://github.com/buoyancy99/diffusion-forcing)。

### Self Forcing，2025

【论文事实】Self Forcing 在训练中真正执行自回归 rollout：当前帧由模型先前生成的帧条件化，并使用 KV cache；训练目标是对完整生成视频做分布匹配，而不是仅在真值前序帧上逐帧 MSE。[论文 §3.2](https://arxiv.org/html/2506.08009v2)

【源码事实】前序帧写入 KV cache 的 forward 位于 `torch.no_grad()`；只随机选择一个去噪步计算梯度，再以停梯度的生成结果更新 cache。也就是说，模型看到完整自身历史，但损失**没有跨全部历史反传**。[官方训练代码](https://github.com/guandeh17/Self-Forcing/blob/main/pipeline/self_forcing_training.py)

【证据边界】该方法依赖连续扩散 latent、few-step denoiser 和 video-level distribution-matching loss。论文没有给出离散码 CE 或长期误差界的证明；其视频质量和长序列表现是经验结果。[Self Forcing 官方代码](https://github.com/guandeh17/Self-Forcing)

【项目推断】Self Forcing 支持“短程自身历史暴露 + stop-gradient 可以是有意义的设计组合”，但不支持在 VQ 离散码项目中照搬 holistic diffusion objective。短 rollout 和停梯度必须作为待验证设计，而不能写成论文已替本项目证明的结论。

### MotionStreamer，2025：最接近动作界的 two-forward 方案

【论文事实】MotionStreamer 使用连续 causal latent，而非 VQ。训练先以真值历史做第一遍预测，再按 cosine 比例把部分真值 latent 换成第一遍预测，进行第二遍计算并反传。[论文 §3.3、Appendix A](https://arxiv.org/html/2503.15451)

【源码事实】第一遍 diffusion loss 和 `pred_xstart` 在 `torch.no_grad()` 中产生并 detach；混合后的 latent 进入第二遍，只有第二遍损失参与 backward。[作者训练源码](https://github.com/zju3dv/MotionStreamer/blob/main/train_motionstreamer.py)

【论文事实】HumanML3D 单组消融中，去掉 Two-Forward 后 FID 从 `11.790` 变为 `12.944`，R@3 从 `0.859` 降到 `0.842`；该结果支持继续研究混合历史，证据范围仍限于其连续 diffusion 模型和数据集。[论文 §4.4 Table 4](https://arxiv.org/html/2503.15451)

【项目推断】它比 Transformer 两遍 SS 更接近“动作序列中暴露模型预测”，但仍不等于纯离散自身 rollout：历史混合发生在连续 latent，监督是 diffusion/运动相关目标，第一遍预测也没有跨历史反传。本项目若采用类似两遍结构，不能据此预期离散 argmax CE 会得到相同收益。

### Causal Motion Diffusion Models，2026

【论文事实】CMDM 在连续 causal VAE 潜空间中对每个真实运动帧采样独立噪声，用 causal transformer 预测噪声；推理时从部分去噪的过去帧生成下一步。[论文 §3.2](https://arxiv.org/html/2602.22594)

【项目推断】CMDM 覆盖的是“带噪真值历史”，不是训练时逐步自生成历史，也不是本项目的离散 `argmax` 反馈。它可作为“模型需学会在不完美历史下工作”的近域证据，却不应归入 DAgger/self-rollout。论文也报告分钟级长序列仍可能积累小的时序伪影。[论文 §5](https://arxiv.org/html/2602.22594)

【源码入口】作者官方代码：[lycorp-jp/CMDM](https://github.com/lycorp-jp/CMDM)。

### Autoregressive Policy，2024：动作生成中的 TF 反例

【论文事实】机器人动作生成方案 ARP/CCT 使用 chunking autoregression，并通过 attention interleaving 在一次前向中高效执行 teacher forcing；动作可为离散、连续或像素坐标，连续动作由 Gaussian-mixture 头建模。[论文 §3、Appendix A.2](https://arxiv.org/html/2410.03132)

【证据边界】它说明较新的自回归动作系统也仍可只用 TF，并依靠动作 chunk 减少自回归步数；任务和控制语义与面部 Blendshape 复现不同，且没有测量本项目关心的离散码误差传播。[作者代码](https://github.com/mlzxy/arp)

## 方法对照

| 方法 | 看到的训练历史 | 监督来源 | 是否跨采样决策反传 | 持续误差保证 | 主要证据任务 |
|---|---|---|---|---|---|
| TF 基线 | 干净真值前缀 | 同一绝对时间真值 | 前缀固定，无“采样决策” | 无 exposure-bias 保证 | 通用序列、本领域直接/近域均有 |
| Scheduled Sampling | 真值与自身 token 混合 | 真值下一 token CE | 原实验否 | 无；Huszár 指出目标不一致 | RNN 语言/解析/语音 |
| DAgger | 当前策略访问的状态 | expert 在访问状态上的动作 | 离散动作不做跨界求导 | 有条件下的 no-regret 界，非无条件 | 模仿学习、结构化预测 |
| Professor Forcing | TF 与 free-running 两路 | 真值 NLL + 判别器 | 通过 hidden dynamics 提供梯度 | 无一般长期误差界 | 字符 LM、语音、手写、图像 |
| Transformer 两遍 SS | gold + 第一遍并行预测 | 第二遍真值 token CE | 可选；实测反传更差 | 无 | 机器翻译 |
| CodeTalker | 干净真值运动历史 | 连续特征正则 + 解码运动重建 | 不涉及 argmax 选择求导 | 无 | 语音驱动 3D 面部 |
| StreamingTalker | 固定窗口干净真值运动历史 | 连续 latent + vertex + velocity | 不涉及离散选择求导 | 无 | 语音驱动 3D 面部 |
| Diffusion Forcing | 独立噪声化的真值历史 | 加噪真值上的去噪 ELBO | 训练时不经过自身采样历史 | ELBO 条件成立；无 AR 误差界 | 连续视频/时间序列/规划 |
| Self Forcing | 训练时生成完整自身历史 | 整段生成分布匹配 | 否；前序 KV 停梯度，仅选步反传 | 无 | 连续视频扩散 |
| MotionStreamer | 真值与第一遍连续预测混合 | diffusion latent 目标 | 否跨第一遍；第二遍反传 | 无 | 连续人体动作 |
| CMDM | 独立噪声化真值运动历史 | 加噪真值去噪 | 否；不是 self-rollout 训练 | 无 | 连续人体动作 |
| ARP/CCT | 干净真值动作 chunk | 条件动作似然 | 无离散采样跨界反传 | 无 | 机器人控制 |

## 对本项目的可审查推断

### 自身历史的定义

本项目推理数据流可表示为：

```text
音频 + 文本/对齐条件 + 已生成离散码历史
                ↓
         Fusion Transformer
                ↓
         K=512 的码 logits
                ↓ argmax
          下一个离散码
```

【项目推断】训练中若把前序真值码替换成模型 `argmax` 码，就与 Scheduled Sampling 的离散历史暴露最接近；若只做一次并行 TF 前向再混合第一遍预测，则更接近 Transformer 两遍 SS 或 MotionStreamer，而不是真实的逐码 rollout。

### 离散梯度

【项目推断】`argmax` 的离散选择没有连续导数。即使当前输出仍由 CE 和 STE velocity 训练，只要先前历史用 detached `argmax`，后续损失就不会把 credit 分配给先前选错的码。这与 Bengio 等原始 SS 实验的设置相近；Self Forcing 同样停梯度处理前序帧 KV cache，因此两边都没有通过完整自身历史反传来做跨历史信用分配，不能据此判断哪一方“更端到端”。

【项目推断】若要跨选择求导，至少需要 REINFORCE、Gumbel/soft relaxation、软码本向量混合或连续潜变量目标之一。Transformer 2019 的两遍实验提示，简单增加跨两遍连续反传并不能保证改善；Professor Forcing 和 Self Forcing 则改用了判别器或分布匹配目标，已经不再是本项目当前的离散 CE 配置。

### 误差是否持续

【项目推断】自身历史训练可能覆盖“已经偏离真值轨迹”的输入组合，并让当前预测在这些输入上接受监督；这不能推出偏差幅度、误差恢复时间或任意长序列上的单调稳定性。

【项目推断】由于固定绝对时间真值可提供目标，至少可以定义训练损失；真正未确定的是：该目标对任意偏离前缀是否构成合理纠偏、stop-gradient 后哪些历史选择仍得到信用、以及训练覆盖是否足以改变长序列行为。

【未证实】目前没有一手证据证明，引入自身历史后 VQ 离散码的长期误差必然降低。也没有证据证明“短 rollout + stop-gradient 一定优于继续 TF”；它只是一个与近期训练策略一致、且与当前离散目标冲突较小的候选。

## 候选路线，仅作优先级建议

### 1. 保留 TF 控制，先测试短程、停梯度的自身历史 CE

【建议】在现有 TF + 离散 CE + STE velocity 旁保留严格 TF 控制组，只在训练时以 schedule 将部分真值码历史替换为 detached 预测码；继续用同一绝对时间的真值码监督。先限制 rollout 长度并显式记录“历史来源、替换比例、释放长度”。

【理由】这是对 Q2 最直接、结构改动最小的路线，最接近经典 Scheduled Sampling；对 `argmax` 采用 stop-gradient 也符合离散历史不能自然跨界求导的事实。

【风险】Huszár 的目标偏差仍存在；固定真值标签不是 DAgger oracle；Transformer 2019 的纯 argmax SS 结果很差。短 rollout 和停梯度属于**项目推断**，不能预设成功。

### 2. 两遍混合码历史作为次级离散 CE 变体

【建议】可将“第一遍 TF 预测、第二遍混合真值/预测码输入、只在第二遍做 CE”的两遍结构作为计算成本折中候选，与严格 TF 和短程自身历史路线单独比较。它不能扩大为更强的长程 rollout；不要把一次两遍前向表述成真正自身递归 rollout。

【理由】它保留较好的并行效率、减少逐步 rollout 的成本，也与 Transformer SS、MotionStreamer 的结构相近；能单独检验离散码历史中的预测覆盖。

【风险】Transformer 2019 中只有不跨第一遍反传的连续嵌入混合表现接近 baseline，argmax 明显退化，跨两遍反传更差。离散版没有已证收益，优先级应低于路线 1。

### 3. 保留 TF，先强化连续 code-feature/解码运动监督

【建议】若目标是判断“是否必须改自身历史训练”，应同时保留一个更强的 TF 参照：冻结 VQ-VAE 的前提下，研究受控的连续码本特征正则、decoded-motion/reconstruction 或相邻码转移约束，而非立即移植连续扩散目标。

【理由】CodeTalker 和 StreamingTalker 都在冻结 VQ-VAE 的条件下提供连续特征或运动空间的直接监督，CodeTalker 的纯 CE 替代路径还表现较差。但经硬量化或 `argmax` 解码后，离散选择仍需 STE、软码本或 RL 等处理，连续特征回归或运动重建本身不能消除该梯度路径。此路线提供的是更直接的中间监督证据，不能宣称“增加重建即可绕开离散选择梯度”。

【风险】这是对现有监督接口的扩展，可能改变优化目标并被误当成 Q2 的回答。它应作为 TF 反例/对照分支，不能代替“自身历史是否纳入训练”的单独判断。

## 不应由此轮调研直接推出的结论

- 不宣称 Teacher Forcing 已被 Scheduled Sampling 取代。
- 不宣称 Transformer 两遍 SS 有显著提升。
- 不把 Diffusion Forcing、CMDM 的噪声化真值历史称为自身历史训练。
- 不把 Self Forcing 的视频扩散结果直接推广到 VQ 离散码 `argmax`。
- 不把固定绝对时间真值标签称为 DAgger 的完整 oracle。
- 不把本项目短 rollout、stop-gradient 或任一候选路线写成已批准方案。
- 不以现有相关性的诊断结果认定单码错误必然滚雪球。
- 不引入 RND 或显式多样性奖励；本版目标仍是复现真值。

## 来源清单

经典方法：

- Bengio et al., [Scheduled Sampling for Sequence Prediction with RNNs](https://arxiv.org/pdf/1506.03099)
- Huszár, [How (not) to Train your Generative Model](https://arxiv.org/html/1511.05101)
- Ross et al., [A Reduction of Imitation Learning and Structured Prediction to No-Regret Online Learning](https://arxiv.org/pdf/1011.0686)
- Lamb et al., [Professor Forcing](https://arxiv.org/pdf/1610.09038)，[作者代码](https://github.com/anirudh9119/LM_GANS)
- Mihaylova & Martins, [Scheduled Sampling for Transformers](https://aclanthology.org/P19-2049.pdf)，[作者代码](https://github.com/deep-spin/scheduled-sampling-transformers)

同领域与近期工作：

- Xing et al., [CodeTalker](https://openaccess.thecvf.com/content/CVPR2023/papers/Xing_CodeTalker_Speech-Driven_3D_Facial_Animation_With_Discrete_Motion_Prior_CVPR_2023_paper.pdf)，[作者代码](https://github.com/Doubiiu/CodeTalker)
- Yang et al., [StreamingTalker](https://arxiv.org/html/2511.14223v1)，[AAAI 2026 出版记录](https://ojs.aaai.org/index.php/AAAI/article/view/38162)
- Chen et al., [Diffusion Forcing](https://arxiv.org/html/2407.01392)，[作者代码](https://github.com/buoyancy99/diffusion-forcing)
- Huang et al., [Self Forcing](https://arxiv.org/html/2506.08009v2)，[作者代码](https://github.com/guandeh17/Self-Forcing)
- Xiao et al., [MotionStreamer](https://arxiv.org/html/2503.15451)，[作者代码](https://github.com/zju3dv/MotionStreamer)
- Yu et al., [Causal Motion Diffusion Models](https://arxiv.org/html/2602.22594)，[作者代码](https://github.com/lycorp-jp/CMDM)
- Zhang et al., [Autoregressive Action Sequence Learning for Robotic Manipulation](https://arxiv.org/html/2410.03132)，[作者代码](https://github.com/mlzxy/arp)

来源处理说明：本文只保留已直接打开或由一手出版页面确认的论文；未找到 Bengio 等、Huszár 或 DAgger 的作者官方实现，因此这些方法只依据原文。第三方复现、搜索摘要和未核实的 2026 年新方法未用于结论。
