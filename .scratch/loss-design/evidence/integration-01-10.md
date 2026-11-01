# 01–10 集成交集测试证据

日期：2026-11-01。主仓库代码 checkpoint `2e90b42`；10 实现 `c5d4b67`，同步 integration 为 `ac34380`，由 `2e90b42` 合入。11 正在独立 worktree 实现，不包含在本次检查中。

冻结清单消费修复合入后的主仓库 CPU 离线交集：

```bash
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 .venv/bin/pytest -q tests/test_verify_inference.py tests/test_model.py tests/test_inference_api.py tests/test_inference_cli.py tests/test_inference_evaluation.py tests/test_blink_references.py tests/test_build_blink_references.py tests/test_missing_evidence.py tests/test_validation_aggregation.py
```

结果：**152 passed in 8.96s**。该集合包含 10 的验收入口、模型自身预测历史、推理 API、眨眼/缺失证据以及 08 零有效帧修复后的验证归约回归。测试使用 fixture，未启用真实权重 opt-in，不证明真实模型质量或生产阈值。

此前 `46ea598` 的全量历史结果和 08 两项失败的修复复验见 [integration-01-09.md](integration-01-09.md)。本次未重跑全量；11 集成后需完成相应交集与最终套件。01–10 固定 `2e90b42` 的 Standards 与 Spec 独立审查正在进行，11 后续补审，完整最终审查尚未完成。
