# 03 验收证据：Context 冲突检查与准入版本闭环

日期：2026-10-30

状态：实现完成，等待 feature 分支提交与集成。

## 交付边界

本票只实现 Context 冲突报告、阶段 2 冻结准入、判据/资产不足处理，以及文本摘要来源指纹与派生版本闭环。

- 阶段 1 不消费 Context 准入；Blendshape 质量、split、缺失证据、长缺失及其他准入规则仍由各自门禁负责。
- `build_data()` 仅在真实阶段 2 数据的既有构造边界应用 Context 清单；合成训练不受影响。
- 不实现自动语义冲突检测器。输入观察必须带有具体证据；没有证据且未复核的样本不会被自动判为可疑。
- 没有设置生产阈值。失败率、比较方式和系统性证据代码由显式判据文件提供，并随本轮清单冻结。

## 实现产物

| 文件 | 作用 |
|---|---|
| `src/training/context_admission.py` | 分类报告、冻结清单、SHA-256 回执、输入指纹校验和阶段 2 门禁 |
| `scripts/freeze_context_admission.py` | 生成一轮报告/清单的 CLI；`allow=0`、`block/unable_to_determine=2` |
| `src/data/text_provenance.py` | 摘要来源指纹、内容指纹、派生版本与侧车自洽校验 |
| `src/data/preprocess.py` | 摘要自动重建、已完成片段刷新和 `context_version_refresh.json` 审计 |
| `src/data/preprocess_split.py` | 串行与 split worker 之间传递 transcript/context 来源路径 |
| `src/training/train_transformer.py` | 真实阶段 2 启动时消费冻结准入清单 |
| `configs/pipeline/default.yaml` | 默认启用摘要版本侧车 |
| `configs/training/default.yaml` | 默认要求阶段 2 Context 冻结清单 |

## Fixture 与预期/实际

| Fixture | 判据版本 | 预期 | 实际 |
|---|---|---|---|
| 明确冲突、有依据疑点、未复核但无证据、复核无冲突混合样本 | `fixture-v1` | 前两类分别隔离于阶段 2；未复核无证据不排除；阶段 1 Context 排除为空 | 通过 |
| 5 片中已知冲突/疑点 2 片，`unresolved_fraction=0.4` | `fixture-threshold-v1`，`gte 0.4` | `block` | 通过 |
| 失败率未超阈值，但命中系统性证据代码 | `fixture-systemic-v1` | `block`，原因单列系统性证据 | 通过 |
| 缺少一个 clip 的观察 | `fixture-assets-v1` | `unable_to_determine` 并列出缺失 clip_id | 通过 |
| 判据缺少 threshold | `fixture-unknown-threshold-v1` | `unable_to_determine`，不默认放行 | 通过 |
| 摘要无来源侧车 | `fixture-provenance-v1` | `unable_to_determine` | 通过 |
| 同一已冻结轮次追加人工复核结果 | `fixture-freeze-v1` | 拒绝改写且三个冻结文件字节不变；新 round 可消费复核结果 | 通过 |
| 冻结后修改已登记摘要 | `fixture-assets-v2` | 加载时拒绝并指出输入资产失效 | 通过 |
| 真实阶段 2 split 中混入冲突和疑点 | `fixture-training-gate-v1` | 只构造冻结清单允许的 train/val/test 样本 | 通过 |
| 阶段 2 决策为 `block` | `fixture-block-v1` | `build_data()` 直接阻止启动 | 通过 |
| Context 输入变化后摘要已存在且 `force=False` | 合成确定性摘要配置 | 来源指纹和派生版本变化，摘要重建 | 通过 |
| 摘要文件被直接修改、侧车未同步 | 合成确定性摘要配置 | 拒绝复用并重建来源一致版本 | 通过 |
| checkpoint 已完成但上游 Context 已修订 | 合成确定性摘要配置 | 不重跑音视频，只刷新摘要并写版本审计 | 通过 |
| CLI 冻结 allow 轮次 | `fixture-cli-v1` | 输出 JSON，manifest/report/receipt 落盘，退出码 0 | 通过 |

## TDD 红绿证据

已观察到的有效红色失败包括：

1. 新模块尚未实现时，测试在导入 `src.training.context_admission` 处失败。
2. 失败率达到 `gte` 判据时，旧实现会因某 split 被全部隔离而抛错，而不是生成可审计的 `block` 清单。
3. 缺少观察覆盖时，旧实现直接抛错，没有产出 `unable_to_determine` 报告。
4. 训练启动边界原先忽略冻结清单，冲突片段仍进入 `MultimodalDataset`。
5. Context 变化后旧摘要仍被无条件复用，且没有 provenance sidecar。
6. checkpoint 已完成时旧 `process()` 提前返回，无法刷新失效摘要。
7. 无来源侧车的摘要原先可进入阶段 2 清单。

对应实现后，下列高层边界已转绿：

- 冻结 CLI、报告/清单加载与指纹验证。
- `ClipPreprocessor.process()` 的摘要重建和版本刷新审计。
- `train_transformer.build_data()` 的允许/阻止决策。
- 阶段 1 训练脚本未修改且既有测试通过。

## 已执行检查

- `pytest tests/test_context_admission.py tests/test_preprocess.py tests/test_preprocess_split.py tests/test_train_transformer.py tests/test_train_vqvae.py tests/test_text_summarize.py tests/test_dataset.py tests/test_check_processed.py -q`
  - 最新 integration `2bfcb37` 合入后实际：`154 passed in 24.18s`
- `ruff check`（本票修改的 9 个 Python 文件）：通过。
- `ruff format --check`（同上）：9 个文件均无需再格式化。
- `pyright --venvpath /home/boon_zhu/project/transformer_demo`（同上）：`0 errors, 0 warnings`。
- `git diff --check`：通过。
- integration 合入后已核对 `train_transformer.py` 同时保留 `N_ACTION_CHANNELS` 修正与 Context 冻结门禁。

## 失败边界与未验证项

- 本轮只使用合成 fixture，不运行真实数据、训练或 12–19 验证阶段。
- 未评估真实 Context 冲突覆盖率、失败率、系统性比例或人工复核效率，因此不能声称这些指标已通过。
- 未提供生产阈值；真实运行前必须用独立判据文件冻结 `criteria_version`、threshold、comparison 和系统性证据代码。
- 自动语义冲突检测器不在本票范围。观察报告的 `confirmed_conflict` 与 `evidence_backed_suspicion` 必须来自带具体 evidence 的上游检查/人工复核。
- 每个观察项必须登记 Context/摘要来源资产；登记摘要时会同时校验并冻结其 provenance sidecar。
