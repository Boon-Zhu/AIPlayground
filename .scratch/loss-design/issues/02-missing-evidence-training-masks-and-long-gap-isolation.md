# 02: 缺失证据、训练掩码与长缺失隔离

**Stage:** 实现阶段

**What to build:** 把缺失证据生产或历史缺失中的“未知”、内部插值、可靠检测端点、原片段边缘复制补帧和窗口 padding 贯通到 Dataset 样本、实际 loss 掩码、梯度与训练日志；连续变化项据此对插值端点有限降权、对可靠端点间净变化继续约束，并对超过当前配置判据的长连续缺失隔离整个片段且留下可审计记录。

**Blocked by:** None (can start immediately)

**Status:** implemented

**Execution prerequisites:** 只允许必要测试和手工/合成 fixture，并让合成样本走通证据输入、数据加载、实际 loss 与日志；测试可使用明确标注的阈值、权重和阶段范围。不得借实现票启动真实全量缺失统计、批量重提取或正式训练；生产配置消费时仍须有证据和冻结协议。

**Scope limits:** 不删除或改写原数据和历史实验；历史缺失不得被猜测成可靠端点或明确无事件；不把插值帧当作可靠峰值、关键状态或完整眨眼证据；不把测试参数升级为生产阈值；不把尺度标定资格与训练监督掩码混为同一规则。

**Acceptance criteria:**

- [x] 缺失证据生产或历史未知状态被规范化为可追溯的“未知”证据并进入 Dataset 样本；不会因缺字段被默认推定为可靠或明确无事件。
- [x] Dataset 样本携带的证据状态被实际 loss 消费为掩码、端点组合和梯度条件，不是未被读取的旁路 metadata。
- [x] 在既有训练 loss 高层调用边界用实际消费链 fixture 验证 `valid_frames`、缺失证据掩码、窗口边界与源片段边界、阶段规则，确认互不适用的规则没有被串用。
- [x] 无效帧、窗口 padding、边缘复制补帧、跨源片段 pair 和不属于当前阶段的项不贡献相应 loss 或梯度。
- [x] 连续变化项涉及插值端点时按显式规则有限降权且保持非零下限；涉及两个可靠端点时仍能约束跨缺失净变化。
- [x] 原片段边缘复制补帧与窗口 padding 不贡献真实动作监督。
- [x] 超过冻结判据的长连续缺失隔离整个片段，并记录片段身份、原因、规则版本和受影响范围。
- [x] 空有效集合、全缺失片段和冲突证据返回稳定结果或明确失败输出，不通过隐式广播改变归约。
- [x] 手算小样本从证据输入经 Dataset 到实际 loss 和日志，覆盖历史未知、可靠端点、插值端点、边缘补帧、窗口边界和长缺失隔离，并验证掩码及梯度。
- [x] 交付记录包含可复现 fixture、合成参数标签、预期与实际日志、失败边界，并明确未运行真实全量缺失统计。

## Implementation evidence

实现基线为集成提交 `02a8d9283959c26af2af92f39c3095ab277cef49`；最终验收已合入
`2bfcb37a1fdd0fc6c2d595f9782e23e2378cd1cf`，其中包含 01 的统一动作通道筛选。

证据契约位于 `src/data/missing_evidence.py`，逐帧状态固定为
`reliable / interpolated / edge_copy / unknown`。`blendshape_extract` 在重新提取时
自动写 `{clip_id}_blendshape_evidence.json`；历史产物缺 sidecar 或必要字段时
规范化为 `unknown`，`unknown_policy=fail` 时在正式训练 Dataset 边界明确失败。

可复现 fixture 与独立手算判据：

- `tests/test_missing_evidence.py`：4 帧阶段 1 fixture 的可靠直接掩码为
  `[T,F,T,F]`，变化端点权重为 `[1,0.4,1,0]`。直接 L1 为 0；相邻 pair 权重为
  `[0.4,0.4,0]`；两个有效动作通道产生加权和 1，按 51 个动作通道平均后
  velocity 为 `2/51`，commitment 为 0。测试参数显式标注 `TEST ONLY`，
  不是生产标定值。
- 同一测试文件：Dataset padding 追加 `unknown` 且零权；内部插值端点使用配置的
  有限非零权重；全未知样本的 L1/velocity 为 0，commitment 权重职责保持。
- `tests/test_missing_evidence.py`：阶段 2 STE velocity 仅消费证据 pair；
  全 pair 零权时 loss 为 0。CE 仍由独立 `valid_codes` 控制，未套用帧证据规则。
- `tests/test_blendshape_extract.py`：5 帧生产提取 fixture 的 sidecar 为
  `[edge_copy, reliable, interpolated, reliable, edge_copy]`，原因分别为
  `[no_face, ok, no_face, ok, no_face]`，插值帧未被标成 reliable。
- `tests/test_missing_evidence.py` 与 `tests/test_train_vqvae.py`：3 帧连续缺失在
  显式 `long_gap_frames=2` 时隔离整个源片段，报告包含 `clip_id`、原因、规则版本、
  阈值与 `[1,4)` 受影响范围；隔离后训练集为空时明确失败并保留报告。
- `tests/test_verify_inference.py`：片段验收入口用显式判据排除长缺失片段，
  `sampling.json` 保留同一隔离记录；缺省 `--long-gap-frames=null` 不提供生产默认值。

红证据：接入前阶段 1 loss 不接受 `direct_frame_mask` /
`change_endpoint_weights`，抛 `TypeError`；Dataset 尚无证据字段时测试在
`src.data.missing_evidence` 导入阶段失败；验收入口不接受 `long_gap_frames`，
抛 `TypeError`。

绿证据：最终 integration 上 01/02 交集、Dataset、训练、推理验收与 VQ-VAE
回归 `127 passed`；默认全量测试 `848 passed, 1 skipped`。全仓 Ruff format/check
通过；本票及两票交集文件显式使用主仓库 `.venv` 的 Pyright 为 0 错误。联合 fixture
同时验证 `_neutral` 排除和逐帧证据权重：两个有效动作通道的加权 velocity 为
`2/51`，第一维 `_neutral` 不贡献。

失败边界：配置中的插值端点权重、下限和长缺失阈值均为 `null`，必须在真实训练消费前
依据冻结协议填写；测试常数不升级为生产值。本票未运行真实全量缺失统计、批量重提取、
真实数据训练、权重推理或 12–19 验证阶段。

独立 Spec 定向复核发现的标定范围不一致异常路径及修复证据见 [review-fixes evidence](../evidence/review-fixes.md#spec-定向复核新增-p1标定范围不一致的隔离审计)。
