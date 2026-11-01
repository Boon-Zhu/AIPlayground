# 01–09 集成测试证据

日期：2026-11-01。主仓库代码 checkpoint `46ea598`；10 正在独立 worktree 实现，未包含在本次套件中。测试仅 CPU、离线，不启用真实权重 opt-in；结果不代表真实模型质量。

## 06/07 合并交集

06 实现 `aa39673`，将含 07 的 integration 合入 06 为 `2a2a0f7`，再由 `58bcb7d` 合入 integration；07 实现 `975da9a`，同步 `32038a3`，由 `201cd3a` 合入 integration。冲突解决保留活动状态和锚点的 Dataset、loss、训练消费路径及各自全局验证归约；新增组合模式 fixture 同时启用两者。

在 06 合并 worktree 执行：

```bash
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 /home/boon_zhu/project/transformer_demo/.venv/bin/pytest -q tests/test_activity_supervision.py tests/test_key_state_anchors.py tests/test_losses.py tests/test_dataset.py tests/test_train_vqvae.py tests/test_validation_aggregation.py
```

结果：101 passed、2 failed；失败为下列既有零有效帧问题。未包含 `test_validation_aggregation.py` 的前一次交集为 94 passed；其运行时点早于组合 fixture 的追加。修改文件 Ruff check、format check 通过；Pyright 指定主仓库 venv 后 0 errors。

## 主仓库默认测试套件

```bash
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 .venv/bin/pytest -q tests/
```

结果：**958 passed、2 failed、1 skipped、1 warning**，耗时 44.97 秒。warning 为 `tests/test_vq_vae.py::TestQuantizer::test_ema_update_keeps_live_tensors_stable` 中 PyTorch deprecation；skip 为默认跳过项。本次没有设置 `RUN_INFERENCE_INTEGRATION`。

失败节点：

- `tests/test_validation_aggregation.py::test_zero_valid_batches_receive_no_weight`
- `tests/test_validation_aggregation.py::test_empty_and_all_zero_validation_sets_are_finite`

两者均在 `train_transformer.evaluate → multimodal_collate → unknown_blink_window_reference` 遇到零有效帧，窗口 `start_frame=0, end_frame=0` 抛 `ValueError: 未知眨眼参照窗口坐标无效`。在先前主仓库 checkpoint `201cd3a83344a522e689827f024f0c2ec9ce2ac3` 上亦独立复现，命令：

```bash
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 .venv/bin/pytest -q tests/test_validation_aggregation.py -k 'zero_valid_batches or empty_and_all_zero'
```

当时结果 2 failed、7 deselected。这是本轮 01–08 集成基线问题，须纳入最终独立 review 与 freshfix；修复后重跑节点及适用交集。10、11 的后续变更还需各自针对回归，本次套件不替代最终检查。

## 零有效帧修复后的定向验证

修复提交 `2772374`，由 `d1a928e` 合入 integration。2026-11-01 在主仓库 `d1a928e` 上执行：

```bash
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 .venv/bin/pytest -q tests/test_validation_aggregation.py::test_zero_valid_batches_receive_no_weight tests/test_validation_aggregation.py::test_empty_and_all_zero_validation_sets_are_finite
```

结果：**2 passed**。上面的 958 passed、2 failed 是修复前的历史套件结果，不作改写；修复后的全阶段默认套件待 10、11 完成后统一执行。
