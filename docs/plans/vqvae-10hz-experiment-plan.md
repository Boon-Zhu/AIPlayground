# VQ-VAE 10 Hz 首轮实验

> 状态：首轮自动训练与评估已完成（2026-10-10 12:39 +08:00）；R1 未改善整片段自回归质量，人工长片段复核尚未完成。
> 原计划：[vq-vae-plan.md](vq-vae-plan.md)；问题背景：[云端全量训练报告](../reports/cloud-full-training-run.md)。

## 实验问题

保留每 3 帧一个离散码，验证时间一致性或扰动一致性是否能在保住重建和
口部动态的同时，提高阶段 2 的自回归生成质量。码切换率下降本身不是成功。

## 固定条件

- RTX 5070 Ti Laptop GPU / 12GB，已接电；代码、数据与运行目录位于 Linux 文件系统。
- 28,631 片段；train 22,567 / val 3,031 / test 3,033。全部组共用
  `data/full/splits.json`，VQ-VAE 只在 train 训练；首轮不构造 test Dataset。
- 10 Hz、K=512、潜变量维度 256；原编码器、解码器和 Fusion Transformer 结构。
- 阶段 1：100 epoch、batch 32、lr 1e-4，原优化器和学习率日程。
- 阶段 2：30 epoch、batch 32、lr 5e-5；固定相同配置，仅替换对应 VQ-VAE 和离散码缓存。
- seed=42；所有组从相同初始化开始，DataLoader 与扰动使用独立随机数生成器。
- 帧级损失、帧间差分、commitment 和 EMA 均排除补零。只对完整的 3 帧分组
  更新码本；卷积仍可受到边界补零影响，编码上下文对照排除边缘 8 个离散码。
- 所有组以有效帧重建 MAE 选择最佳 VQ-VAE，实验正则不参与最佳权重选择。
- matmul TF32 关闭；cuDNN 使用 PyTorch 默认 TF32 设置，各组相同。
- HF 模型使用已有本地缓存，编排器开启离线模式，不下载模型。

## 组别与正则

| 组 | 时间一致性权重 | 扰动一致性权重 |
|---|---:|---:|
| B0 | 0 | 0 |
| T1 | 0.01 | 0 |
| T2 | 0.1 | 0 |
| R1 | 0 | 0.01 |
| R2 | 0 | 0.1 |

时间一致性：将原始 Blendshape 每 3 帧取均值，计算相邻均值的通道平均绝对差。
阈值取训练划分固定 1,000 片段的 25% 分位数（本次 0.0106432），只对不超过
阈值的有效相邻潜变量施加一致性约束。

扰动一致性：输入增加标准差 0.003 的高斯扰动，clip 到 [0,1]，补零帧保持零。
扰动分支只调用编码器，对照 clean 潜变量的 stop-gradient 目标，不重复更新 EMA。
重建目标仍为原始 Blendshape。

两种一致性均使用潜变量平方差除以有效 clean 潜变量的平均通道方差；分母
stop-gradient，最小值 1e-8。归一化排除无效潜变量，避免整体缩放或公共偏移
降低正则值。具体定义见 `src/training/vqvae_experiment.py`。

## 诊断与筛选

固定验证集 300 片段，每来源 100 条，按 <3s / 3–10s / ≥10s 分层。
诊断记录总体和口部 MAE/MSE/velocity MAE、快速口部变化区间误差、关键通道
振幅相对误差、码本分布、潜变量 RMS、量化边界距离差、编码上下文一致性，
以及标准差 0.001 / 0.003 / 0.01 的扰动敏感性。

候选须全部满足：

1. 整体和口部 MAE 不超过 B0 的 110%。
2. 快速口部变化区间 velocity MAE、关键通道振幅相对误差不超过 B0 的 110%。
3. 标准差 0.003 下的扰动换码率比 B0 至少降低 10%。
4. 有效码数 ≥25，最高频码占比 ≤10%。

通过者按扰动换码率选最多两组。门槛在读取候选结果前固定；若全部失败，
只运行 B0 的阶段 2 并记录失败原因，不自动放宽门槛或加入 K=256 实验。

## 阶段 2 验证

重新计算各组 train/val 离散码，保存 VQ-VAE 和 splits SHA256；音频特征只提取
一次并硬链接复用。缓存不匹配时拒绝复用；原有全量训练权重不覆盖。

对验证集固定 45 片段（每来源 15）比较首个 3 秒窗口的教师强制、首个窗口
自回归、整片段自回归，并保存纯 CE、离散码准确率和解码指标。整片段模式
按真值 Blendshape 时长裁剪缓存音频特征，属于模型隔离对照，不宣称端到端验收。
原始输出为主指标，另记录同一配置的 Blendshape 平滑结果。

基线包括 VQ-VAE 往返、训练集逐通道均值、当前片段真值均值（oracle）和第一帧
保持。每来源至少一条对比 PNG 与复核视频。峰值时刻和多次开合仍需人工复核，
自动筛选的振幅/velocity 条件不能替代该步骤。首轮为单种子筛选；结论成立后
再安排 B0 与赢家的三个配对种子复验。

## 入口与产物

配置：`configs/training/vqvae_round1.yaml`。

```bash
# 整轮编排；跳过已完成的阶段 1 训练，复算诊断并接着补齐缓存
.venv/bin/python scripts/run_vqvae_round1.py \
  training=vqvae_round1 data.synthetic.enabled=false

# 真实小样本预检（独立目录；本次已通过）
.venv/bin/python scripts/run_vqvae_round1.py \
  training=vqvae_round1 data.synthetic.enabled=false \
  training.vqvae_experiment.action=preflight
```

GPU 命令按仓库规则在沙箱外运行。训练阶段异常即停止编排，并写入
`outputs/vqvae_round1/status.json`，不继续消费未完成权重。

- `outputs/vqvae_round1/status.json`：当前阶段和编排 PID。
- `outputs/vqvae_round1/pause.json`：暂停前状态、缓存计数及续跑命令。
- `outputs/vqvae_round1/diagnostic_sample.json`：固定验证清单及划分指纹。
- `outputs/vqvae_round1/{group}/history.json`：逐 epoch 指标和耗时。
- `outputs/vqvae_round1/{group}/diagnostics.json`：逐片段诊断与聚合。
- `outputs/vqvae_round1/selection.json`：筛选结果和逐项通过状态。
- `outputs/vqvae_round1/{group}/stage2/`：训练、验证、PNG 和复核视频。
- `outputs/vqvae_round1/report.md`：随阶段更新的汇总报告。
- `checkpoints/vqvae_round1/{group}/`：最佳裸权重、best 和 last 训练状态。
- `data/vqvae_round1_features/`、`data/vqvae_round1_codes/`：独立缓存和版本指纹。

2026-10-09 暂停时音频特征与 B0 离散码已完成 13,191 / 25,598 片段，
R1 离散码尚未开始；2026-10-10 已按用户要求继续，当前进度以 status.json 为准。
续跑复用完整缓存文件；配置或权重指纹不符会拒绝复用。请保留实验配置、
数据划分、全部最佳权重与缓存目录，不将预检产物作为正式阶段 2 结果。

五组阶段 1 及 B0/R1 阶段 2 的自动实验已完成；五组结果、筛选解释、
训练退化现象与后续事项见
[首轮运行记录](../reports/vqvae-10hz-round1.md)。
续跑前已在真实窗口复现编码器对补零区域的高增益响应；最佳权重也存在
补零敏感性。本轮保持既定对照，阶段 2 使用完整片段截尾编码及冻结 VQ-VAE；
结果需保留该限制，不据此宣称阶段 1 已稳定。

## 首轮结果

同一批 45 条固定验证片段上，R1 的首窗口自回归整体 MAE 比 B0 低 8.75%，
但整片段整体 MAE 高 10.70%，口部 MAE 高 23.59%；两组整片段整体误差
均高于训练集均值与第一帧保持基线。B0/R1 的阶段 2 最佳验证损失分别位于
epoch 6 / 4，随后明显过拟合。本轮不选 R1 为赢家，不启动赢家的配对种子复验。

当前三条代表视频均小于 3 秒，人工长片段复核未完成。随后已完成冻结权重
对照，以及历史基线、条件探针、训练快照、编码上下文和媒体契约的顺序排查。
位置编码长度敏感性、自由生成离散码重复和条件映射过拟合有实证；下一步
保留 10 Hz，对比相同条件下连续口部 Blendshape 与离散码目标的可预测性，
继续区分表示、条件信息、划分分布及视觉标签问题，再确定修复方案。
完整证据与限制见 [首轮小结](../reports/vqvae-round1-summary.md)。
