# 扩容后二次训练：入口与实验范围审查

日期：2026-10-19。仅只读审查，不切换分支、不执行素材发布或训练。
用户提到的 `feature/trainin` 在本地不存在，本轮按 `feature/training` 检查。
检查版本：当前 `fix/overfitting` 为 `a8be7e7`，扩容分支为 `8c2fd7d`。

## 结论与建议范围

2026-10-21 最新状态：`ACK-BERT-FIX-401` 已修复阶段 2 首次懒加载 BERT 未同步父
模型 train 模式的问题。冷启动首个训练 epoch 与每次 resume 首 epoch 现在使用 train
BERT；正常 eval 推理、BERT 参数冻结、投影可训练性与 VQ-VAE 恒 eval 均保持不变。
影响范围只限于上述首轮训练路径，未知的历史 train/val gap 归因与过拟合改善不在本轮
结论内。resume 在 BERT 未物化时使用 `strict=False`、从而忽略 checkpoint BERT 键的
独立问题仍未修复。修复证据与复现见
[BERT 文本编码器生命周期修复](text-encoder-lifecycle-fix.md)。

2026-10-20 后续修复补充：`ACK-FIX-301` 已修复阶段 2 `evaluate` 的
batch 依赖聚合，改为 CE/accuracy 按全局有效码、MSE/MAE 按有效帧×52、
velocity 按有效相邻帧对×52 分别累计，最后按配置权重组合 loss。
修复后的回归覆盖混长、余批、重排、零有效和 `valid_frames != 3*valid_codes`；
详见[阶段 2 验证聚合修复](validation-aggregation-fix.md)。修复前诊断与历史事实
仍见[自回归契约与验证聚合排查](autoregressive-contract-investigation.md)。

后续扩容训练必须使用修复后的评估口径。旧 `best.pt` 的 val loss 和 checkpoint
排名来自旧公式，不能与新口径直接比较；本轮没有追溯改算历史结果。resume 当前
不会恢复旧 `best_val`，首次有效验证会重新建立当前运行的 best 阈值。阶段 1
验证指标的同类聚合风险仍只记录在本轮修复报告中，本轮没有扩修。

**可以保留当前模型作为数据扩容的受控基线，但现有素材管线完成不等于训练整合已经完成。**
是否开展正式重训，应分别检查素材质量、清单消费和自由生成质量；不需要先把所有架构疑点解决，
也不应把扩容直接视为已知修复。最新模型侧证据见[训练/验证历史对照](train-val-history-investigation.md)。

## 实际消费链

1. `feature/training:src/data/film_expansion/runner.py:1738` 的 `export()` 只交付
   `approved` 片段；`export.py` 生成 `film_id + 片段ID + 修订` 的 raw 子目录及版本清单，
   待定条目不进入交付。`cli.py` 明确不自动执行 preprocess。
2. 扩容分支实现计划 I-30 明确首版不自动导入旧 `data/raw` 或更改训练清单；
   该计划正文也将训练清单替换、按影片分组列为后续整合。该边界不是本轮新发现的实现缺陷。
3. 现有 `scripts/make_dataset_splits.py` 只处理 etk、cncvs 和 cs2 三类既有命名及来源映射。
   用合法形状的示例编号 `film_001_clip_000001_r1` 调用其内存划分逻辑，来源被归为 `other`，
   并报“1 条片段无法确定划分”。此测试未读写任何训练数据。
4. 阶段 2 `src/training/train_transformer.py:155` 只扫描 `training.data_dir`，
   再消费显式 `training.transformer.splits_file`；不设置该项时按片段随机分组。
   发布 raw 不会自动产生训练所需的 Blendshape、音频特征和离散码，也不会更新旧 splits。
5. 默认阶段 1 `src/training/train_vqvae.py:94` 对发现的文件随机划分，
   **不会因为阶段 2 配了 splits 就自动使用同一划分**。
   现有实验入口 `src/training/vqvae_experiment.py:180` 则消费显式 splits，
   `scripts/run_vqvae_round1.py` 将其传给阶段 2。不能把默认入口与实验入口混为一谈。

通过 Git blob 比较，扩容分支与当前分支的 `train_vqvae.py`、`train_transformer.py`、
`model.py`、`fusion.py`、`make_dataset_splits.py` 完全相同。
取证结果保存在 `outputs/runs/workspace/training_expansion_readiness_round1/entry_audit.json`。
没有运行扩容分支的全套测试或规模验收，不能据此宣布整个素材管线已生产验收。

## 重训前最少需要闭合的事项

- 从有效交付清单选择当前 approved 修订，完成 preprocess、质量检查和特征提取；
  显式列出被拒绝或未完成的片段，不能将目录存在等同于训练准入。
- 固定一份按影片/来源组隔离的 train/val/test 清单，由两阶段实际消费；
  不把同一片源、角色的近邻切片随机散到验证集。历史人物分组与新影片分组的隔离单位需明确记录。
- 将旧准入训练集作为对照，新增数据仅增加到实验训练部分，保留固定的旧验证集与独立的新影片验证集；
  已反复用于调查的 45 段不能代替最终验收集。来源比例和独立影片/人物数要随小时数一并统计。
  过滤后的旧准入训练集应重新建立对照；它不是历史 B0/R1 所用旧训练范围的精确复现。
- 扩容模型与对照用相同初始化、模型、损失和评估流程。主比较匹配优化器更新预算，
  另列 epoch 和已见样本量；避免“相同 epoch、扩容组多做了数倍更新”后将收益全部归给数据。

建议先用同一冻结 VQ-VAE 为新旧数据编码，做阶段 2 的旧数据/旧+新增数据对照，
这样更容易判断新增配对数据对当前条件预测路径是否有帮助。
这不能检验“新数据能否改善 VQ-VAE 表示”；后续若重训阶段 1，应重新生成全部离散码缓存、
记录新码本指纹，并把整个两阶段重训视为另一项实验，不能与只扩阶段 2 数据的结果混用。

当前阶段 2 的 best checkpoint 由教师强制验证 loss 选择，generate smoke 每隔数个 epoch
仅取前 N 个窗口（默认 8 个）；它不是来源分层的可靠自由生成验收。
受控重训至少应固定检查自由生成的口部中心化 MSE、振幅、Pearson、velocity，
同时对照均值基线及同窗真值码重建，并保留少量固定复核视频。
以上是下一次训练的建议条件，本轮没有实现整合或启动训练。
