# 阶段 2 验证聚合修复

日期：2026-10-20。任务：`ACK-FIX-301`。源码基线：
`b06c3bbd42d894f7cf47fbc7c5369a22cfb7ca97`。

本轮只修改阶段 2 验证聚合及其回归测试；训练反向传播、训练 batch 内损失、
VQ-VAE、权重、数据和历史产物均未改动。没有训练、下载或使用 GPU。

## 结论

`src/training/train_transformer.py:evaluate` 原先先求每个 batch 的有效位置均值，
再按 batch 样本数加权。有效长度不同时，batch size、余批成员或样本顺序会改变
验证结果，并可能改变 `best.pt` 的候选排序。

修复采用全局有效位置平均。每个 batch 只累计该分量自己的分子与分母：

```text
CE                  = Σ_batch Σ_有效码 CE / Σ_batch 有效码数
accuracy            = Σ_batch 正确有效码数 / Σ_batch 有效码数
MSE / MAE           = Σ_batch Σ_有效帧 Σ_52通道误差 / Σ_batch(有效帧数 × 52)
velocity consistency= Σ_batch Σ_有效相邻帧对 Σ_52通道误差
                      / Σ_batch(有效相邻帧对数 × 52)
velocity MAE        = Σ_batch Σ_有效相邻帧对 Σ_52通道误差
                      / Σ_batch(有效相邻帧对数 × 52)
val loss            = weight_ce × 全局 CE
                      + weight_velocity_consistency × 全局 velocity consistency
```

因此 CE/accuracy、物理帧指标和 velocity 指标不会错误共用一个长度分母。
`loss` 只在全部 batch 处理完后按配置权重组合。

空验证集仍返回 `{}`。全零有效数据返回五个有限的 `0.0` 指标。只含零有效样本
的 batch 在调用损失和指标前跳过；它不占分母，也不会稀释其他 batch。

## Resume 与历史口径

检查当前 resume 路径后，没有发现旧 `best_val` 被恢复并与新口径比较：
checkpoint 保存 `val_metrics`，但不保存 `best_val`；`run()` 每次调用都从
`best_val = None` 开始，第一次有效验证后只与该次运行的新指标比较。

历史 `best.pt` 是在旧验证公式下选择的。其保存的 val loss 与新口径不能直接
比较，也不能据此重新宣称历史 best 排名。修复没有追溯改算或覆盖历史权重；
只有修复后的新训练运行才能产生新口径 best。

## 回归证据

历史诊断命令在修复前实际复现：

```text
.venv/bin/python -m pytest tests/test_validation_aggregation_audit.py -q --runxfail
1 failed, 2 passed
1.0500000268 != 0.2727273405
```

修复前新增常规回归为 7 failed、3 passed；修复后两个聚合测试文件为
**12 passed**。测试实际调用 `evaluate`、`multimodal_collate` 和现有
CE/velocity/Blendshape 指标，并使用独立解析 oracle，不复制生产累计器。

覆盖场景包括：

- 五条混长样本的 batch size 1/2/3/4、余批和两种重排；
- CE、accuracy、velocity consistency、MSE、MAE、velocity MAE 均非零；
- 零有效样本混入有效 batch 不给权重；
- 空验证集与全零验证集不产生 NaN；
- `valid_codes=16`、`valid_frames=49`，确认码、帧和相邻帧对使用独立分母。

独立 review 结论为当前实现通过。定向 Ruff、format 和 Pyright 均通过。
本轮没有运行任何训练 epoch 或全量测试。

证据保存在 `outputs/code_checks/training/validation_aggregation_fix_round1/`，其中
`old_red.xml` 是修复前历史命令结果，`regression_red.xml` 是修复前常规回归结果，
`regression_green.xml` 是最终回归结果。历史诊断与历史 best 输出保持原样。

## 阶段 1 只读风险说明

`src/training/train_vqvae.py:evaluate` 仍按 batch 样本数聚合带 `valid_frames`
掩码的 MSE/MAE/velocity MAE，因此混长验证集存在同类 batch 组成依赖风险。
另外其 `vqvae_loss` 调用没有传入 `valid_frames`，损失会包含补零位置。这是
既有的阶段 1 问题，本轮未修改，也不能把本轮阶段 2 回归宣称为阶段 1 已修复。
