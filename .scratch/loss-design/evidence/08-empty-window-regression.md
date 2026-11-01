# 08 零有效帧集成回归

日期：2026-11-01。基线为 integration `b711d7ff84372451de1b13a1c37e3f417b172f8d`；仅使用合成 fixture 和 CPU，未运行真实训练、标定、批量推理或磁盘评估。

## 问题与修复

`multimodal_collate` 对没有眨眼参照的零有效帧样本构造 `[start_frame, start_frame)` 未知参照时被拒绝，导致阶段 2 的零有效帧验证聚合不能到达计算阶段。阶段 1 `blendshape_collate` 有相同的缺省参照路径。未知参照构造允许非负的空区间，保留源片段身份和原始起止坐标，两眼状态均为 `incomplete_or_uncertain`，无事件、无可靠范围，`event_presence` 未知。负起点和倒置区间仍非法；从已知源片段构建参照的边界检查不变，包含源范围外非空窗口与空窗口的拒绝。`valid_frames` 未修改，也未创建一帧或负证据。

## 红绿与回归

以下命令从 worktree 运行，Python 工具均使用 `/home/boon_zhu/project/transformer_demo/.venv/bin/`。修复前既有回归：

```bash
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 /home/boon_zhu/project/transformer_demo/.venv/bin/pytest -q -p no:cacheprovider tests/test_validation_aggregation.py -k 'zero_valid_batches or empty_and_all_zero'
```

结果：2 failed、7 deselected，均为 `未知眨眼参照窗口坐标无效`。新增 `tests/test_dataset.py::TestCollate::test_zero_valid_frames_produce_unknown_empty_blink_references` 后、修复前单独运行该节点：1 failed，同一原因。修复后该节点和上述两个既有节点：3 passed。新增源片段越界测试覆盖负起点、超出源终点及已知源空区间。

```bash
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 /home/boon_zhu/project/transformer_demo/.venv/bin/pytest -q -p no:cacheprovider tests/test_blink_references.py tests/test_build_blink_references.py tests/test_missing_evidence.py tests/test_activity_supervision.py tests/test_key_state_anchors.py tests/test_losses.py tests/test_dataset.py tests/test_train_vqvae.py tests/test_train_transformer.py tests/test_validation_aggregation.py
```

结果：135 passed。以下检查均通过：

```bash
/home/boon_zhu/project/transformer_demo/.venv/bin/ruff check src/data/blink_references.py tests/test_dataset.py tests/test_blink_references.py
/home/boon_zhu/project/transformer_demo/.venv/bin/ruff format --check src/data/blink_references.py tests/test_dataset.py tests/test_blink_references.py
/home/boon_zhu/project/transformer_demo/.venv/bin/pyright --venvpath /home/boon_zhu/project/transformer_demo src/data/blink_references.py tests/test_dataset.py tests/test_blink_references.py
```

Pyright：0 errors、0 warnings。上述结果不代表真实数据或模型质量；未标定的生产参数未改动。
