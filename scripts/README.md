# 脚本目录说明

`scripts/` 同时包含稳定入口、实验驱动和早期排查脚本。新增脚本前先确认它属于哪一类，不要把一次性实验接进生产代码。

## 目录约定

| 位置 | 用途 | 是否属于生产入口 |
|---|---|---|
| `scripts/*.py` | 数据检查、训练辅助、推理验收、配置应用等稳定入口 | 是 |
| `scripts/experiments/<方向>/` | 可复现的实验脚本；必须关联实验报告和输出目录 | 否 |
| `scripts/experiments/scene_signals.py` | 场景边界信号法对照实验 | 否 |

影片 OCR/ASR 相关探针位于 `scripts/experiments/film_expansion/`，使用模块方式运行，例如：

```bash
.venv/bin/python -m scripts.experiments.film_expansion.probe_film_asr prepare_only=true
```

## 现有分类

- 产品/运维入口：`check_processed.py`、`verify_inference.py`、`make_dataset_splits.py`、`make_preprocess_batches.py`、`make_smoke_subset.py`、`apply_context_to_raw.py`、`apply_scene_summary_to_raw.py`、`gpu_batch_smoke.py`、`smoke_multimodal.py`、`web_search.py`。
- 早期实验/审计：`audit_vqvae_*`、`compare_vqvae_*`、`summarize_vqvae_*`、`diagnose_vqvae_controls.py`、`investigate_vqvae.py`、`run_vqvae_round1.py`、`probe_face_*`。这些脚本仍被报告或测试引用，暂留原位置；迁移时需同步更新测试和文档命令。
- 影片实验：`experiments/film_expansion/probe_film_asr*.py`、`probe_film_script_llm.py`、`probe_subtitle_*.py`、`probe_windows_gpu_memory.py`。

实验脚本不保证向后兼容；改动算法或输出字段时，应在对应报告的复现章节记录新的命令和产物根目录。

## 预处理生命周期与历史证据

2026-11-22 起，`check_processed.py` 与 `verify_inference.py` 通过预处理生命周期模块查询结果；旧批次必须显式导入，查询不会自动迁移。新批次不再输出旧 checkpoint／失败清单／片段角色 sidecar 供消费者解释状态。操作与验证见[预处理生命周期重构记录](../docs/reports/preprocess-lifecycle-refactor.md)，接口见[集中问题审阅契约](../docs/plans/failure-review-interface.md)。

`prepare_loss_experiment.py` 仍用于 `training=loss_round1/loss_round2` 绑定的历史证据转换，检查冻结 splits 指纹、历史清单与原始角色 sidecar；当前 `loss_dense_v3` 直接消费已冻结的准备结果。`investigate_vqvae.py` 为 `vqvae_investigation`／`vqvae_round1` 历史诊断保留原统计读取。它们不作为新生命周期批次的通用状态或准入入口；不能仅替换输入目录便假定适用，也不为运行它们重新生成兼容 sidecar。历史文件、SHA 与准入结论保持原事实。

`make_dataset_splits.py`、`make_smoke_subset.py` 只选择生命周期模块确认成功的片段，链接后登记只读来源引用，不复制旧 sidecar 或生命周期状态。派生目录通过模块查询原批次身份和结果；旧派生目录不自动补写引用。推理冻结验收清单缺少 `preprocess_contract_version` 时沿用历史 v1 必需证据；明确声明 `2` 的新清单不再要求旧角色 sidecar，仍校验媒体与其余冻结凭据。新清单由调用方显式编制，不改写已有冻结清单。
