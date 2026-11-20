# 训练与验证历史对照：独立复核

日期：2026-10-19。状态：独立复核完成；实验、产物及主报告最终文字均已审，
主报告已完成文字修订，review 无待修项。

## 审查对象与版本

审查了 `scripts/diagnose_train_val_history.py`、`configs/training/train_val_history.yaml`、
`tests/test_train_val_history.py` 和本轮协议。审查脚本版本为
`94db8cd970b0d335361ceae04f0c28f32ddfe5c1f7aa69b84c146ca8cdf1ed17`；
配置为 `1a99afadd50a5040854bfff855aa00fcbac193dbbf16d831512cf503e27608e9`；
测试为 `b25f1c911f77bc47e96d923b918e8fc451c9f33887429f54462ce7b26f3a2422`。
最终主报告版本为
`dfc810392612ba65c7ca925eb8f1d8b4399a313086dcda48ece0f9eb77c2f102`。

本地只读检查通过：

- `ruff check` 通过，`ruff format --check` 通过；
- `pyright` 为 0 errors、0 warnings、0 informations；
- `pytest tests/test_train_val_history.py -q` 为 3 passed。

GPU smoke 位于 `outputs/train_val_history_smoke/`，正式运行位于
`outputs/train_val_history_round1/`。本轮没有训练，没有修改 `src/`、权重、缓存或旧产物。

## 实现审查

未发现阻塞项。实现与协议的关键约束一致：

- 训练候选池为完整旧 train 划分与准入清单的交集，共 22,146 段；旧 900 段预测器缓存
  只用于旧 `training_phase_mean`，没有被当成完整训练集。
- 配对先读取原始 Blendshape 头得到 `frames`，再读取离散码文件长度，
  要求 `len(codes) == frames // 3`，有效码数为 `min(30, len(codes))`；
  `Dataset.valid_codes` 在推理前再次与候选头核对。
- 配对按旧 controls 的验证顺序执行，固定 `(abs(train_frames - val_frames),
  sha256(f"{seed}:{train_clip_id}"}), clip_id)`，选中后不放回；完整 45 对先生成，
  smoke 只从同一 manifest 取每来源首对。
- TF 使用右移真值历史，free 从空历史逐码 argmax；`soft_direct` 只解码同一份 logits，
  没有反馈给后续历史。物理评分先解码完整 30 码，再裁到 `3*valid_codes`。
- 验证侧复现旧 logits、完整 30 码真值、free 反馈、真值和保留的七条物理分支；
  phase mean 使用旧 `.pt` 的 `training_phase_mean`，没有在新配对上重新拟合。
- 输出目录拒绝覆盖，运行前后输入 hash 校验，根 `complete.json` 仅在全部检查后写入。

测试覆盖了配对确定性、同来源/同有效码约束、并列 SHA、不放回、smoke 的前缀性质、
码长断言、split 互斥和首窗口识别。测试没有再执行完整模型、旧 val 对账或 22,146 段
候选池扫描，这些由正式运行的断言和本文的独立核算覆盖。

## 完成标志与独立重算

smoke 与正式运行的根目录均标记完成。正式目录的 B0/R1 各有 45 个 pair 张量和 45
条结果，主报口径为准入 41 对、排除 4 对；完整配对 manifest 为 45 对，候选池为
22,146 段，manifest SHA256 为
`f811743f13c1eb39378d8e2ce2cbcf5d3d491d34c29841ec737d789677e90d2f`。

正式运行的旧 val 对账在 B0/R1 全部 45 对上通过：TF/free logits 最大差为 0，
argmax、free feedback、完整 30 码真值、Blendshape 真值和七条物理分支均精确复现；
`physical_max_error` 和 `prediction_max_error` 均为 0。

我另外直接读取保存的 `.pt` 和 `results.json`，用 NumPy 公式重算，不调用本轮新评分函数：

| 项目 | 结果 |
|---|---:|
| 组内 pair 记录 | 90（B0/R1 各 45） |
| 片段样本 | 180 |
| 物理分支 | 1,260（180 × 7） |
| 码 logits 轨迹 | 360（180 × 2） |
| 聚合桶 | 12（all/admitted/excluded/来源，B0/R1） |
| 最大物理/码指标差 | `3.552713678800501e-15` |
| 聚合差 | 0 |
| 旧 val 对账差 | 0 |
| 输入指纹 | 1,040 个路径，全部匹配 |
| 候选头核验 | 22,191 个（22,146 train + 45 val） |
| 完整配对重算 | 45 对 |

smoke 的同口径结果为 6 个组内 pair 记录、12 个样本、84 个物理分支、24 条码轨迹；
最大指标差约 `1.78e-15`，620 个输入路径全部匹配。

## 实际结果与可支持的结论

以下均为准入 41 对、片段等权。CE 的 `free−TF` 为每个片段独立计算后聚合；
四个组内“训练/验证 × B0/R1”均为 **41/41 个片段 free CE 更高**。

| 组 | 历史 | train TF / free CE | val TF / free CE | 训练 free−TF CE | 验证 free−TF CE |
|---|---|---:|---:|---:|---:|
| B0 | argmax | 4.1442 / 7.0283 | 4.6801 / 8.1392 | +2.8841 | +3.4591 |
| R1 | argmax | 4.1402 / 6.6501 | 4.7007 / 7.7303 | +2.5099 | +3.0296 |

训练片段上 free 仍明显差于 TF，说明“训练片段完全没有自主生成退化”已被排除。
同时训练侧 free CE 低于验证侧，验证侧额外多出约 1.1 CE；这与“模型见过的片段仍有
自主历史机制问题，验证分布再增加泛化损失”的描述一致。它不能识别具体机制，
不能给出机制与泛化的因果比例，也不能证明是过拟合造成的。

训练侧 `free_argmax` 的口部 Pearson 为 B0 `0.0565`、R1 `0.0310`；
平均口部振幅相对真值为 B0 `17.3%`、R1 `24.3%`。这些数字属于 `free_argmax`，
不能与 `free_soft_direct` 的 Pearson 或振幅混写。

物理中心化口部 MSE（10 Hz）的关键对照如下：

| 组 | 侧 | TF soft_direct 口部中心化 MSE（10 Hz） | free soft_direct 口部中心化 MSE（10 Hz） | roundtrip_window 口部中心化 MSE（10 Hz） | 真值振幅 |
|---|---|---:|---:|---:|---:|
| B0 | train | 0.0021667 | 0.0035783 | 0.0012059 | 0.030945 |
| B0 | val | 0.0028462 | 0.0041959 | 0.0016918 | 0.033418 |
| R1 | train | 0.0022433 | 0.0032721 | 0.0013342 | 0.030945 |
| R1 | val | 0.0028866 | 0.0039414 | 0.0018019 | 0.033418 |

训练侧 free 的物理指标优于验证侧，但仍差于 TF 和同窗真值码重建；自由生成的振幅很低，
不能把末端软化带来的局部改善称为动态恢复。`free_soft_direct` 的 Pearson 在训练侧约为
B0 `0.1595`、R1 `0.1696`，验证侧约为 `0.1151`、`0.0980`，仍不足以支持可用口型结论。

## 主报告结论边界

最终版主报告已实际填入结果，数值与独立审计一致，并使用了明确方向的
`val−train`、`free−TF` 描述。推荐保留的核心表述是：

> 当前 B0/R1 在已见训练片段上仍保留明显的 TF/free 条件预测差距，验证片段再出现
> 额外退化；结果与自主历史机制问题和泛化损失叠加相容。

以下说法不应出现：

- “已经定位某个历史反馈 bug”：本轮没有修改或隔离具体注意力、位置或反馈实现；
- “训练侧差就等于过拟合”：训练侧仍有很大的 TF/free 差距；
- “验证差就是数据不足”：匹配只控制来源与有效码数并最小化整段帧数，未控制说话人、
  影片、动作难度、标注质量或剩余分布；训练片段也可能与验证片段属于同一影片或相邻片段；
- “CE 差值可以分解机制与泛化的比例”：CE 的片段差是描述统计，不是因果份额；
- “数据质量可以排除”：`roundtrip_window` 仍低于真值动态，数据、标签、VQ-VAE 和预测
  路径都没有被单独控制；
- “扩容会修复”：本轮只有一个已训练 checkpoint，没有二次训练结果。

`training_phase_mean` 来自旧 900 段缓存，并包含 85 段当前准入范围外片段；
训练候选也可能与该统计重叠，因此相对 phase mean 的收益只能辅助，主比较应保留绝对
中心化 MSE、velocity、振幅、Pearson 及明确方向的 `val−train`、`free−TF` 差值。
`free_minus_tf` 中的 Pearson 有效通道计数差、`truth`/`training_phase_mean` 的零差
不应作为独立发现报告。

最终主报告已完成三项文字修订，且不涉及数值或实验结论：收尾实际运行
`tests/test_train_val_history.py` 与 `tests/test_history_perturbation.py` 为 **5 passed**；
无关的代理通信段已删除；物理表已明确写成 `TF argmax / free argmax` 口部中心化
MSE（10 Hz）。review 不再保留文字待修项。

## readiness 报告复核

`training-expansion-readiness.md` 的范围基本正确：素材导出不等于训练整合；默认阶段 1
与阶段 2 的划分入口不能混用；扩容必须重新建立按影片/人物隔离的清单；旧 45 段不能作为
最终验收集；阶段 2 只换数据不能检验 VQ-VAE 表示；当前 best checkpoint 的 TF 验证
选择也不等于自由生成验收。

需要注意的边界已经写入报告：过滤后的旧准入训练集是新的对照基线，不是历史 B0/R1
训练范围的精确复现；分支静态 blob 相同不代表运行集成完成；本轮 train-vs-val 结果
不能被当作扩容收益的估计。主报告最终版没有把待填数字或预期写成实测结论。

## 结论

本轮实验、实现和产物审计通过，没有发现会阻止正式运行的阻塞项。正式结果支持
“训练片段也保留自主生成退化，验证片段再叠加额外损失”；不支持定位具体 bug、
分解因果比例、排除数据质量或预测扩容收益。主报告只需按上述分支命名、符号和
解释边界收口即可。
