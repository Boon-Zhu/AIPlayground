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

- [阶段 2 隔离试跑](experiments/stage2_pilot.py) 默认只准备独立缓存。训练使用单独的 mode=train，[整片复核](experiments/stage2_review.py) 读取 artifacts 中的四路数组。参数、运行记录与结果见[五轮试跑报告](../docs/reports/stage2-pilot-results.md)。
- [阶段 2 重复诊断](experiments/stage2_abc.py) 和[数组复核](experiments/stage2_abc_review.py) 分别执行冻结推理和统计绘图，见[实验 A、B、C](../docs/reports/stage2-abc.md)。
- [阶段 2 试跑探针](experiments/stage2_probe.py) 只测损失、梯度和资源，输出到 `outputs/evidence/stage2/`。命令和边界见[调查报告](../docs/reports/stage2-pilot-proposal.md)。

- 产品/运维入口：`check_processed.py`、`verify_inference.py`、`make_dataset_splits.py`、`make_preprocess_batches.py`、`make_smoke_subset.py`、`apply_context_to_raw.py`、`apply_scene_summary_to_raw.py`、`gpu_batch_smoke.py`、`smoke_multimodal.py`、`web_search.py`。
- 早期实验/审计：`audit_vqvae_*`、`compare_vqvae_*`、`summarize_vqvae_*`、`diagnose_vqvae_controls.py`、`investigate_vqvae.py`、`run_vqvae_round1.py`、`probe_face_*`。这些脚本仍被报告或测试引用，暂留原位置；迁移时需同步更新测试和文档命令。
- 影片实验：`experiments/film_expansion/probe_film_asr*.py`、`probe_film_script_llm.py`、`probe_subtitle_*.py`、`probe_windows_gpu_memory.py`。

实验脚本不保证向后兼容；改动算法或输出字段时，应在对应报告的复现章节记录新的命令和产物根目录。

## 小幅 jawOpen 监督对照

通过 [候选实验报告](../docs/reports/vqvae-loss-candidates.md) 查看 CPU 复现命令、参数及输出。脚本 `experiments/vqvae/loss_candidates.py` 只计算梯度，不执行训练更新。

## 阶段 1 全帧原时间监督的 GPU 无更新核查

在仓库根目录运行以下探针。每次运行独立保存结果，输出目录已存在时会退出。探针核对冻结的数据指纹，调用生产消费者对 train、val 各一个真实批次执行前向与反向，再加载第一轮 epoch 70 权重复现补零故障、验证有效长度裁剪。全程使用 `eval()`，并核对包含码本和 EMA 的完整模型状态。[第二轮训练前检查](../docs/reports/vqvae-second-training-readiness.md) · [2026-12-08 核查结果](../outputs/code_checks/vqvae/dense_readiness_20261208/no_update/result.json)

```bash
probe_run_name="dense_readiness_$(date +%Y%m%d_%H%M%S)"
.venv/bin/python -B -m scripts.experiments.vqvae.probe_dense_readiness \
  --output "outputs/code_checks/vqvae/$probe_run_name/no_update" \
  --checkpoint checkpoints/loss_round1_20261107/vqvae/checkpoint_epoch_70.pt
```

## 预处理生命周期与历史证据

2026-11-22 起，`check_processed.py` 与 `verify_inference.py` 通过预处理生命周期模块查询结果；旧批次必须显式导入，查询不会自动迁移。新批次不再输出旧 checkpoint／失败清单／片段角色 sidecar 供消费者解释状态。操作与验证见[预处理生命周期重构记录](../docs/reports/preprocess-lifecycle-refactor.md)，接口见[集中问题审阅契约](../docs/plans/failure-review-interface.md)。

`prepare_loss_experiment.py` 仍用于 `training=loss_round1/loss_round2` 绑定的历史证据转换，检查冻结 splits 指纹、历史清单与原始角色 sidecar；当前 `loss_dense_v3` 直接消费已冻结的准备结果。`investigate_vqvae.py` 为 `vqvae_investigation`／`vqvae_round1` 历史诊断保留原统计读取。它们不作为新生命周期批次的通用状态或准入入口；不能仅替换输入目录便假定适用，也不为运行它们重新生成兼容 sidecar。历史文件、SHA 与准入结论保持原事实。

`make_dataset_splits.py`、`make_smoke_subset.py` 只选择生命周期模块确认成功的片段，链接后登记只读来源引用，不复制旧 sidecar 或生命周期状态。派生目录通过模块查询原批次身份和结果；旧派生目录不自动补写引用。推理冻结验收清单缺少 `preprocess_contract_version` 时沿用历史 v1 必需证据；明确声明 `2` 的新清单不再要求旧角色 sidecar，仍校验媒体与其余冻结凭据。新清单由调用方显式编制，不改写已有冻结清单。
