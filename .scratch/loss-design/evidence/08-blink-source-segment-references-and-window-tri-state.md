# 08 验收证据：眨眼源片段参照与窗口三态

日期：2026-10-31

状态：实现完成，等待 feature 分支提交与集成。

## 交付边界

本票从完整源片段 Blendshape 与既有逐帧证据构建眨眼事件参照，再按源片段时间坐标映射到训练窗口。事件身份、代表时刻、完整持续时间、左右眼属性、前后关键状态和匹配窗口都保留在源片段坐标系中；重叠训练窗口只引用同一事件，不重新识别或复制事件。

实现覆盖：

- 左右眼时间邻近闭合配为一个事件；单眼闭合保留为单眼事件。
- 代表时刻取可靠闭合最大值平台的中点；双眼事件的代表时刻取两个眼睛闭合中心的中点。
- 匹配窗口按相邻事件代表时刻中点划分，首端延至 `0`，末端延至源片段末尾；采用左闭右开区间，恰好等于中点时归后一事件。
- 窗口分别给出 `complete / explicit_none / incomplete_or_uncertain` 三态及逐眼未知属性。
- 缺失、插值、边缘复制、源切片截断、窗口裁断和冲突证据不生成负事件证据；可靠可见峰值与轨迹保留。
- 同一持续闭眼内出现未知帧时仍维持一个事件身份，只给该事件增加未知属性。
- 真值与预测共享同一最大闭合定义；窗口未知范围只来自源片段真值证据，预测不能改写。
- sidecar 保存检测阈值、双眼配对容差、平台容差、源边界状态和规则版本，支持严格加载与坐标往返校验。

本票不计算眨眼次数偏差、漏事件、额外事件、匹配奖励或时长惩罚；这些属于 09。推理验收中的 `blink_event_score` 明确为 `null`。

## 实现产物

| 文件 | 作用 |
|---|---|
| `src/data/blink_references.py` | 源片段事件、双眼闭合、关键状态、匹配窗口、窗口三态、sidecar 读写与坐标映射 |
| `scripts/build_blink_references.py` | 显式判据 CLI；生成 `{clip_id}_blink_reference.json` |
| `src/data/dataset.py` | 阶段 1/2 Dataset 读取 sidecar，映射到窗口，并由 collate 保留事件详情 |
| `src/training/train_vqvae.py` | 阶段 1 Hydra 数据入口传递眨眼参照消费策略 |
| `src/training/train_transformer.py` | 阶段 2 Hydra 数据入口传递眨眼参照消费策略 |
| `scripts/verify_inference.py` | 片段验收读取三态并与推理结果同时写入 `metrics.json` 和报告 |
| `configs/data/default.yaml` | Dataset 消费开关；参照尚未成为正式训练硬前提，`required=false` |
| `configs/pipeline/default.yaml` | 生产检测阈值和规则版本保持 `null`，等待冻结协议 |

## Fixture 与预期/实际

所有检测数值仅用于合成 fixture，并标记为 `TEST ONLY`：

| Fixture | 预期 | 实际 |
|---|---|---|
| 双眼闭合平台为帧 `2..3` | 一个事件，代表时刻 `2.5`，每眼保留前状态、峰值、恢复状态 | 通过 |
| 左眼平台与右眼平台错开但在容差内 | 配为一个事件，左右眼各自保留最大闭合中心；预测入口使用同一平台规则 | 通过 |
| 单眼事件与四帧长闭眼 | 单眼事件不补另一眼；长闭眼完整保留 | 通过 |
| 三个事件代表时刻 `4.0 / 9.0 / 15.5` | 匹配窗口 `[0,6.5] / [6.5,12.25] / [12.25,20]` | 通过 |
| 代表时刻恰为相邻事件中点 `4.0` | 归后续事件，窗口无重叠、无缝隙 | 通过 |
| 事件代表时刻在窗口内但恢复在窗口外 | 事件身份和可靠峰值保留；`recovery`、`duration` 未知；空眼仍可明确无 | 通过 |
| 持续闭眼中一帧未知 | 仍是一个事件，增加 `process` 未知，不拆成两个事件 | 通过 |
| 源切片从闭合中途开始 | 可靠峰值保留；`start`、`duration` 未知 | 通过 |
| 窗口内全可靠且无闭合 | 双眼均为 `explicit_none` | 通过 |
| 无闭合但窗口含未知帧 | 保持 `incomplete_or_uncertain/event_presence`，不生成明确无 | 通过 |
| 一个左眼闭合与两个等距右眼闭合 | 无法唯一配对，明确失败 | 通过 |
| 重复事件身份、完整事件仍含未知属性、完整事件缺前状态、坐标越界 | 加载或映射明确失败 | 通过 |
| 重叠训练窗口 | 数据与 collate 保留同一事件 ID、代表时刻、匹配窗口和双眼详情 | 通过 |
| 片段推理验收 | `metrics.json` 保留三态，`blink_event_score=null`，报告明确硬事件评分尚未生成 | 通过 |

## TDD 红绿证据

观察到的有效红色失败：

1. 新模块尚不存在时，测试在 `src.data.blink_references` 导入处失败。
2. 匹配窗口字段尚未接入时，事件对象缺少 `match_start_frame/match_end_frame`。
3. Dataset 消费策略尚未接入时，训练入口无法从 Hydra 配置构造眨眼参照设置。
4. 窗口元数据只携带事件 ID 时，后续训练入口缺少完整代表时刻与匹配窗口。
5. 片段验收尚未读取参照时，`ClipOutcome` 没有 `blink_reference`。
6. 源切片起点未知时，初版只屏蔽 `start`，漏掉受影响的完整 `duration`。

对应实现后，上方 fixture 全部转绿。

## 已执行检查

- `pytest tests/test_blink_references.py tests/test_build_blink_references.py tests/test_dataset.py tests/test_missing_evidence.py tests/test_train_vqvae.py tests/test_train_transformer.py tests/test_verify_inference.py tests/test_inference_api.py::test_load_config_composes_inference_section tests/test_inference_api.py::test_load_config_missing_file -q`
  - 实际：`80 passed in 9.95s`
- `ruff check`（本票修改的 12 个 Python 文件）：通过。
- `ruff format --check`（同上）：12 个文件均已格式化。
- `pyright --venvpath /home/boon_zhu/project/transformer_demo`（同上）：`0 errors, 0 warnings, 0 informations`。
- `git diff --check`：通过。

## 失败边界与未验证项

- `close_threshold`、双眼配对容差和平台容差仍为 `null`；本票没有进行真实数据统计或参数标定。
- 未运行真实视频/Blendshape 批量重提取、真实权重推理、训练、实验对照或 09–19。
- 未实现 09 的硬事件匹配、次数偏差、漏/额外事件、时长误差或综合惩罚。
- `source_start_known/source_end_known` 为源切片上游证据，不能从窗口边界或模型预测反推。
- 匹配窗口端点恰好等于中点时采用左闭右开归属；这是当前参照表示的可复现规则，不代表生产评价门限已经冻结。
- `data.blink_reference.required` 当前为 `false`；在正式资产与冻结协议就绪前，缺 sidecar 会形成未知三态，不会被解释为明确无事件。
