# 04 实现证据：可追溯训练尺度标定资产

状态：implemented，等待主代理独立审查与合并（2026-10-31）。

## 交付接口

- `scripts/make_loss_calibration.py` 是 Hydra CLI 入口，从显式
  `loss-calibration-scope/v1` 和 `splits.json` 构建资产；默认拒绝覆盖已有文件。
- `src/training/loss_scale_calibration.py` 提供构建、原子写入、结构/指纹校验和
  训练配置消费接口。
- `LossScaleCalibration.endpoint_scale()` 返回经独立端点下限保护的
  channel×span 尺度；`activity_reference()` 返回经独立活动下限保护的区间范围参照。
- `load_configured_loss_scale_calibration()` 校验 schema、精确 rule version、
  train split、splits 指纹、通道/跨度、分位数、pending 覆盖、source summary
  fingerprint 和每个 admitted 源文件 SHA。
- `train_vqvae.run()` 在训练启动前消费配置；验证后的资产传入既有
  `train_epoch()` / `evaluate()` / `vqvae_loss()` 高层调用，并在 checkpoint 记录
  asset fingerprint、coverage 和 quantile。

## 资产契约

- `schema_version=loss-scale-calibration/v1`，
  `rule_version=loss-design-ticket-04/v1`。
- 两个版本字段都必须精确匹配；重算内容指纹不能绕过未知 `rule_version`。
- 只在 `scope.split=train` 时生成或消费；scope 的 clip 集合必须与冻结
  `splits.train` 完全一致，含 pending/excluded 状态与原因。
- 通道集合排除 `_neutral`，顺序使用 `ACTION_CHANNEL_NAMES`；统计严格按
  channel×span 保存，不混合 pair。
- 每个 channel×span 记录 `valid_pair_count`、`invalid_pair_count`、
  `excluded_reason_counts` 以及 P90/P95/P99 候选。
- `reliable` 与 `interpolated` 端点可参与；`edge_copy`、`unknown` 不参与。
  统计逐原片段生成，不跨片段或窗口边界；窗口 padding 不在源片段资产范围内。
- P95 字段明确标为
  `P95_tentative_not_experimentally_optimal`；P90/P99 为对照候选。
- 端点尺度下限与活动范围下限分开保存。配置默认均为 `null`，未提供下限时
  训练消费遇到零尺度会明确失败。
- `coverage` 分离 `raw_train_clip_count`、`admitted_clip_count`、
  `calibrated_clip_count`、`pending_clip_count`、`excluded_clip_count` 和
  `admitted_coverage_ratio`。合法 excluded 只记录为已决范围，不属于合格分母。
- admitted 全覆盖且没有 pending 时可标记 `complete`；pending，或
  `calibrated_clip_count < admitted_clip_count`，只能写为
  `partial_evidence`，不能手工改写成 full。

## TDD 与验证证据

红测按以下行为逐片完成：

1. 新模块缺失导致收集失败。
2. 初次实现暴露证据位图与通道切片广播错误，修复为全片段证据码对齐。
3. 配置启用后训练入口起初静默忽略资产，测试失败；接入 loader 后转绿。
4. 资产可被历史文件覆盖，测试失败；writer 改为默认拒绝覆盖后转绿。
5. 无 pair 的窗口起初尝试读取空分位数失败；loss 对零 pair 返回有限 0 后转绿。
6. 无端点下限的零尺度起初可进入训练；启动前尺度校验明确失败后转绿。
7. `verify_sources=false` 起初能跳过 admitted 文件 SHA；训练消费改为无条件校验后转绿。
8. 重签资产后的 source summary fingerprint 起初未被发现；资产加载强制复算后转绿。
9. schema 正确但 rule version 未知的已重签资产起初可加载；精确版本校验后转绿。

最终针对性测试：

```bash
.venv/bin/pytest \
  tests/test_loss_scale_calibration.py \
  tests/test_train_vqvae.py \
  tests/test_losses.py \
  tests/test_missing_evidence.py \
  tests/test_dataset.py -q
```

结果：`71 passed`。Ruff check/format、Pyright 为 0 errors，
`git diff --check` 通过。

覆盖内容：

- 手算确认 5 个跨两个不同长度片段的 pair 等权，静止零增量仍计入；
- 内部插值端点有效，unknown/edge_copy 端点排除；
- 空 pair 记录为计数 0、分位数为 null，训练 loss 返回有限 0；
- P90/P95/P99 与端点尺度/活动范围独立下限；
- pending admitted 子集保持 partial，默认拒绝训练，显式 opt-in 可消费；
- 冻结准入理由排除 1 个 raw train 片段时，2/2 admitted 全覆盖仍可标为 complete；
- 无 pending 但 admitted 只测到 1/2 时仍明确拒绝 complete；
- schema 与 rule 版本、splits/source 指纹、通道、跨度、分位数和待标定覆盖错配明确失败；
- 训练配置即使出现 `verify_sources=false` 也仍校验 admitted 文件 SHA；
- 真实 Hydra CLI 子进程生成并回读资产；
- 阶段 1 真实入口只需 1 epoch 合成 fixture 即可完整消费，并在 checkpoint
  留下资产指纹；未运行真实训练。

静态检查：

```bash
.venv/bin/ruff check \
  src/training/loss_scale_calibration.py \
  src/training/losses.py \
  src/training/train_vqvae.py \
  scripts/make_loss_calibration.py \
  tests/test_loss_scale_calibration.py \
  tests/test_train_vqvae.py

.venv/bin/ruff format --check <同一文件集>

.venv/bin/pyright \
  src/training/loss_scale_calibration.py \
  src/training/losses.py \
  src/training/train_vqvae.py \
  scripts/make_loss_calibration.py \
  tests/test_loss_scale_calibration.py \
  tests/test_train_vqvae.py
```

worktree 本身没有复制环境；Pyright 执行时临时建立 `.venv` 符号链接指向主仓
`.venv`，完成后立即删除。该链接不进入交付，也不需要保留。后续若必须从 worktree
重跑 Pyright，可临时重建同类链接，或由主代理在其环境中执行。

## 证据边界

- 没有读取或评估真实训练集；历史 `21,354 / 22,146` 表示 raw train
  22,146 个、admitted 21,354 个、pending 792 个。即使 21,354 个 admitted
  已全覆盖，pending 仍使资产只能声明 partial evidence；历史统计未被改写或补全。
- 所有跨度、分位数、下限均为 fixture 内显式 `TEST ONLY` 合成值；它们不是
  生产冻结参数。
- 当前训练 loss 消费只覆盖既有相邻跨度 `span=1` 的归一化；多跨度归约和活动
  迟滞留给 05/06。
- 活动范围统计已经进入资产和 reader 接口，但当前阶段 1 loss 尚未消费它。
- 未修改 08 的眨眼事件/窗口三态逻辑。
- 未启动真实标定、训练、参数搜索、磁盘评估或 09–19 工作。

## 变更文件

- `configs/training/default.yaml`
- `configs/training/loss_calibration.yaml`
- `scripts/make_loss_calibration.py`
- `src/training/loss_scale_calibration.py`
- `src/training/losses.py`
- `src/training/train_vqvae.py`
- `tests/test_loss_scale_calibration.py`
- `tests/test_train_vqvae.py`
- `.scratch/loss-design/issues/04-traceable-training-scale-calibration-assets.md`
- `.scratch/loss-design/evidence/04-traceable-training-scale-calibration-assets.md`
