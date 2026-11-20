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
