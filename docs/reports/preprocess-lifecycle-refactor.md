# 预处理片段生命周期重构记录

本记录对应 [Issue #5](https://github.com/Boon-Zhu/AIPlayground/issues/5) 与[已确认接口契约](../plans/failure-review-interface.md)，基线为 `a660713`。2026-11-22 的实现将结果判定、持久化、恢复、重试、历史导入和问题发布集中到生命周期模块；串行与 split 保留执行调度。工作项状态仍以 GitHub 为权威，本文记录代码行为与验证证据，不维护工作项进度。用户已在本次会话确认接口；本轮未远端同步 GitHub 正文，旧正文中的接口待定描述不构成本地实施阻塞。

## 实现与调用关系

| 位置 | 职责 |
|---|---|
| `src/data/preprocess_lifecycle.py` | `PreprocessLifecycle.batch` 管理单写者、来源核对和恢复；模块判定质量门、保留阶段成功证据、提交片段结果并汇总；`read_batch` 查询原批次，`read_results` 统一查询原批次或派生来源引用 |
| `src/data/failure_review.py` | 原子发布完整审阅快照、校验身份冲突、枚举与读取；不拥有处理状态或重试决定 |
| `src/data/preprocess.py` | 串行媒体任务与并发文本摘要调度，执行结果交生命周期模块；媒体执行期间也及时收割已完成的文本任务 |
| `src/data/preprocess_split.py` | 视频／音频 worker 与重启监督；协调者轮询提交完成阶段和文本结果，不等待全批 worker 退出才保存片段 |
| `scripts/check_processed.py` | 查询模块结果与阶段证据，同时独立检查当前产物；预处理成功不代替 QA |
| `scripts/verify_inference.py` | 经模块确认成功后才纳入预处理候选，继续执行自身采样与冻结证据检查 |
| `scripts/make_dataset_splits.py`、`scripts/make_smoke_subset.py` | 只选择模块确认成功的片段，保留划分／抽样规则，链接后由模块登记只读来源引用 |

串行与 split 不再分别解释 checkpoint、质量门或失败清单。片段结果包括 `success`、`av_failure`、`summary_failure`、`unconfirmed`、`incomplete`；模块公开查询不将“不在失败名单中”解释为成功。`BatchResult.failed_ids` 表示所有尚未确认成功的片段，包含未知和未完成；`complete` 表示片段均有终态，不表示全部成功或通过训练准入。

内部状态位于输出批次的 `.preprocess_lifecycle/`；调用方不直接解析。split 的 `.preprocess_worker_results/<run-id>/` 是执行结果传递记录，不是对外生命周期 interface。新批次不持续输出旧 `preprocess_checkpoint.json`、`preprocess_failures.json` 或供下游依赖的片段角色 sidecar。

## 操作入口

以下为命令用法，本轮没有对真实批次执行导入或媒体重跑。

```bash
# 新批次或来源不变的普通续跑；已记录失败不会自动重试。
.venv/bin/python -m src.data.preprocess data/raw_shards/B1 -o data/processed/B1

# 同一生命周期，使用 split 调度。
.venv/bin/python -m src.data.preprocess data/raw_shards/B1 -o data/processed/B1 \
  --mode split --video-workers 6 --audio-workers 1

# 仅导入旧证据，不执行音视频或文本摘要；旧记录保留。
.venv/bin/python -m src.data.preprocess data/raw_shards/B1 -o data/processed/B1 \
  --migrate-legacy

# 核查后指定片段重试，可重复传参；仅复用仍有可靠证据的成功阶段。
.venv/bin/python -m src.data.preprocess data/raw_shards/B1 -o data/processed/B1 \
  --retry-clip clip_a --retry-clip clip_b
```

`--force` 已撤销，明确报错，不能绕过状态或来源约束。`--migrate-legacy` 不与 `--retry-clip` 或 `--manifest` 混用。来源内容、片段集合或生产配置变化时要求新输出目录整批运行，保留旧批次；修改并发数等调度参数不属于媒体生产配置变化。

全部片段具有终态且状态／审阅快照保存完成时，CLI 返回 0 并显示失败数量与清单位置；存在未完成任务，或状态／快照保存失败时非零退出。发起重试及其中途状态仍保留原问题；完整重试通过才清除当前问题，历史原因保留。已授权重试中断后的普通续跑继续未完成工作。

旧输出导入必须提供完整批次来源。若历史 checkpoint、报告、失败清单或产物中出现输入清单未包含的片段，拒绝静默导入子集。充分证据可以确认结果，缺失或矛盾证据进入 `unconfirmed`；旧报告写着 `ok` 或产物存在本身均不能证明质量门通过。

## 只读查询与集中审阅

```python
from src.data.preprocess_lifecycle import read_results

results = read_results("data/processed/B1")  # 也可查询已登记来源引用的扁平根目录
for clip_id, result in results.items():
    print(clip_id, result.outcome, result.finished, result.issues)

# 原始预处理批次还可查询批次级完成情况；派生目录不是新批次。
from src.data.preprocess_lifecycle import read_batch

batch = read_batch("data/processed/B1")
print("批次完成:", batch.complete, "未完成:", batch.unfinished_ids)
```

派生扁平数据集通过 `register_selection(output_root, sources)` 登记来源引用；`sources` 为片段 ID 到原批次目录的映射。登记核验实际目标文件与源成功证据，绑定源 UUID 与片段结果指纹，不复制状态。源身份或结果变化后查询明确拒绝，派生目录不支持重试；应回到原批次核查。

查询只读取模块持久化记录，不启动媒体模型、不扫描源媒体、不隐式迁移；未导入的旧批次明确抛出 `MigrationRequired`。它报告已保存的预处理结果；当前文件损坏仍由独立 QA 或后续执行入口的证据核验发现。

集中根目录来自 `pipeline.preprocess.review_root`，默认 `outputs/evidence/failure_review`：

```python
from src.data.failure_review import list_snapshots, read_snapshot

for path in list_snapshots("outputs/evidence/failure_review"):
    snapshot = read_snapshot(path)
    print(path, snapshot["published_at"], snapshot["complete"], snapshot["issues"])
```

不存在、损坏或不支持版本的快照明确报不可用，不当成空问题。审阅快照是最近成功发布的结果，不是实时状态；没有在这里批准、重试或手工解决的操作。批次 UUID 在合法移动时保持，同 ID 的仍存在副本不能抢占集中快照。

## 历史冻结证据范围

新消费者只通过生命周期模块读取状态。以下历史证据读取保持原事实，不构成新批次的兼容状态出口：

- 推理冻结验收清单缺少 `preprocess_contract_version` 时按历史 v1 校验原六项产物；显式版本 `2` 使用四项预处理媒体／文本产物，仍要求其余冻结凭据与指纹一致，未知版本拒绝。该脚本读取调用方提供的清单，不自动生成或改写历史清单。
- `prepare_loss_experiment.py` 读取 `loss_round1/loss_round2` 绑定的旧状态 SHA 与历史帧证据；当前 `loss_dense_v3` 消费已冻结的准备结果。`investigate_vqvae.py` 保留旧 round1 诊断统计。二者不是新生命周期批次的通用状态或准入入口，不能只替换输入目录便假定适用。
- 新扁平数据集不复制旧角色 sidecar，也不复制生命周期状态。旧扁平目录未登记来源引用时不能猜测为成功；本轮没有自动改写这些历史目录。

范围依据见 [脚本说明](../../scripts/README.md)、[全帧原时间监督记录](dense-original-time-integration.md)及原冻结配置。没有迁移真实资产或改写历史 SHA、质量阈值及准入结论。

## 验证范围

具体实现与独立复核由不同子代理完成。测试使用本地合成数组、WAV、文本、故障注入和替代 worker；不构成真实媒体、GPU、模型质量或生产跑批验收。

2026-11-22 冻结实现后的单次联合验收：**203 passed in 9.54s**。全部 16 个变更／新增 Python 文件通过 `ruff check`、`ruff format --check`，`git diff --check` 通过。最终日志为 [pytest.txt](../../outputs/code_checks/preprocess/lifecycle_refactor_20261122_review_02/pytest.txt)、[命令与退出码](../../outputs/code_checks/preprocess/lifecycle_refactor_20261122_review_02/commands.json)、[静态检查](../../outputs/code_checks/preprocess/lifecycle_refactor_20261122_review_02/quality.json)。此前 `review_01` 的 200 项记录原样保留，不与最终次数相加。

```bash
.venv/bin/pytest -q \
  tests/test_preprocess_lifecycle.py \
  tests/test_preprocess_lifecycle_review.py \
  tests/test_preprocess_lifecycle_integration.py \
  tests/test_preprocess.py tests/test_preprocess_split.py \
  tests/test_check_processed.py tests/test_verify_inference.py \
  tests/test_make_dataset_splits.py \
  tests/test_film_expansion_integration.py::test_publish_interruption_recovers_and_corruption_is_reencoded
```

| 验收关注点 | 已执行证据 |
|---|---|
| 串行与 split 的成功、音视频失败、文本摘要失败一致 | `test_preprocess_lifecycle_integration.py` 对两个真实入口参数化，提交合成阶段产物，经真实生命周期判定 |
| 逐片段保存，不等整批结束 | 串行后续媒体任务阻塞时，首片段文本结果已可查询；split 使用真实监督循环与替代进程，在其他 worker 活跃时首片段终态已保存 |
| 普通续跑不重试失败，部分续跑不丢历史失败 | 两入口中断／续跑用例；核心 `test_failures_survive_resume_and_partial_batch`；无待执行片段时仍重建被移除的审阅快照 |
| 指定重试、可靠阶段复用、保留失败历史 | summary 重试不执行音视频，视频质量失败重试仅执行视频；发起／中断重试仍能看到原问题；完整通过后当前问题消失，历史原因保留 |
| 旧状态充分、缺失、矛盾与中断迁移 | 三类迁移参数化、旧成功报告与错误 sidecar 冲突、畸形失败列表、无质量统计、迁移中断恢复；原记录字节保留，输入子集不能漏掉历史失败 |
| 来源和生产配置变更 | 同长度不同内容的媒体、当前台词、片段集合及 ASR 配置变化拒绝旧目录；新目录建立独立批次；调度测试覆盖 worker 数、文本并发数、轮询与异步资源关闭数可变更续跑 |
| 质量门和媒体契约 | 空时间对齐信号、有效帧阈值边界／覆盖／非法值、统计矛盾、损坏 WAV；保留 `audio.wav` 优先、aligner 复用、`keep_video` 两分支的阶段执行测试 |
| 保存失败与未完成任务退出 | 实际子进程调用 CLI，注入片段保存／集中发布失败均非零；split CLI 未完成返回 1；完整但有片段失败的 CLI 正常返回并显示问题清单 |
| 并发、身份与原子发布 | 单批次第二写者拒绝；复制批次 ID 冲突；合法移动及旧路径复用后查询映射正确；快照替换失败保留最后发布字节；损坏／未知版本显式失败 |
| 统一消费者查询 | 真实新批次无旧 sidecar 时 QA 与推理采样可用；失败、未知／未登记片段不放行；QA 仍独立发现当前数组形状损坏 |
| 派生扁平集 | 两个 builder 排除四文件齐全但 summary 失败的片段；实际 builder／QA 接入；目标旧复制内容不匹配拒绝登记，源身份／结果改变拒绝查询，二级引用仍指向权威原批次 |
| 查询封装与冻结验收 | 查询不 hash 媒体、不改磁盘；修改返回的统计视图不污染内存或持久化状态；冻结清单 v1、v2、未知版本与媒体凭据缺失分别验证 |

独立复核新增 [test_preprocess_lifecycle_review.py](../../tests/test_preprocess_lifecycle_review.py) 的 27 项反例均包含在上述 203 项中。复核中发现并修复的主要问题包括旧迁移矛盾／畸形记录误判、历史片段遗漏、损坏 WAV 异常逃逸、终态被重复提交覆盖、合法移动后路径未持久化、串行文本结果延迟保存、便利入口在拒绝参数前执行切片，以及两个派生数据准备入口只按文件存在筛选。最终反例和联合回归均通过。

生产配置核对覆盖目标 FPS／采样率、Demucs 模型与跳过开关、Blendshape 提取配置、ASR 对齐配置、文本摘要配置及质量门。异步关闭 worker 数仅管理资源释放，和其他调度参数一起不参与媒体证据指纹；`keep_video` 仅控制中间文件保留。没有将调度调整误判为来源变更。

本轮未执行真实批次迁移、真实源媒体重跑、GPU 提取、训练或模型质量验收；没有提交或推送 Git。合成 ffmpeg 发布恢复测试只验证与预处理输入扫描的既有消费契约。全仓库测试未执行，当前结论限定于上述受影响路径与独立反例。
