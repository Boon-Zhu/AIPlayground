# 04: 可追溯训练尺度标定资产

**Stage:** 实现阶段

**Blocked by:** 02: 缺失证据、训练掩码与长缺失隔离

**Status:** implemented, awaiting main-agent review/merge (2026-10-31)

**What to build:** 提供可从合格训练 split 生成、校验和消费版本化尺度标定资产的工具与资产契约，覆盖逐通道逐跨度变化尺度、活动参照、近零下限、分位数候选、有效 pair 计数、排除原因和准入来源。标定按片内有效帧对等权并包含静止区间，内部线性插值仍可作为有效端点，不跨原片段边界；验证/测试集不参与标定。

**Execution prerequisites:** 只允许合成或极小 fixture 验证工具，测试可显式标注合成跨度、分位数、下限和排除判据。历史统计可复用为线索，但本票不得宣称完成真实全量标定；完整真实训练集标定属于验证阶段公共启动准备。不得启动正式训练、批量重提取或参数搜索。

**Scope limits:** P95 按已确认方向暂定采用，P90/P99 保留对照；不得把 P95 表述为已被实验证明最优。不从验证/测试集估计；不把达到某一比较结果前的候选误写成最终冻结值；不把 admitted 子集表述为全量完成；不覆盖历史资产。

**Acceptance criteria:**

- [x] 工具从具有明确准入版本和 split 身份的合格训练真值生成逐通道逐跨度统计，并记录有效 pair、无效和排除原因。
- [x] 所有有效片内帧对逐 pair 等权并包含静止区间，不按片段等权，不跨原片段或窗口边界构造 pair。
- [x] 内部线性插值帧及其端点可保留为尺度标定证据；原片段首尾复制补帧与窗口 padding 排除。
- [x] 资产把 P95 表示为暂定采用，同时支持 P90/P99 对照；活动参照及其独立下限与端点增量尺度分开估计，不能默认共用统计或下限。
- [x] 资产可表达端点尺度、分位数候选、活动参照和各自下限，且不会把当前代码中的默认值自动升级为已批准参数。
- [x] 资产生成和消费都校验版本、来源指纹、split、通道集合、跨度集合及 pending/覆盖信息；不兼容资产明确失败。
- [x] 验证集和测试集数据不会进入最终参照统计。
- [x] 工具能够把已有 admitted 子集统计标为部分证据，并拒绝将其改写为“完整真实全量标定”。
- [x] fixture 覆盖缺失端点、空 pair、不同通道/跨度、版本错配和待标定覆盖，并保留可复现的输入、产物与失败输出。

## Implementation evidence

实现、测试与可复现证据见
[`evidence/04-traceable-training-scale-calibration-assets.md`](../evidence/04-traceable-training-scale-calibration-assets.md)。

本票只完成工具、资产契约、配置和阶段 1 相邻跨度消费接缝。未执行真实全量标定、
真实数据训练、参数搜索或 09–19 范围工作；P95 与所有数值仍是暂定/合成 fixture。

覆盖完整性以合格 admitted 范围为分母：已有冻结准入版本和明确理由的 excluded
片段不参与标定，也不阻止 admitted 全覆盖；pending，或声明为 admitted 但未被实际
标定的片段，会阻止 `complete`。历史 `21,354 / 22,146` 因仍有 792 个 pending，
即使 21,354 个 admitted 已全部覆盖，也只能是 partial evidence。

合并前复核补充：资产加载必须同时精确匹配 `schema_version` 与
`CALIBRATION_RULE_VERSION`，即使手工重算 `asset_fingerprint` 也不能接受未知
`rule_version`。训练配置消费无条件校验 source summary fingerprint 和每个 admitted
源文件的 SHA；训练配置不提供跳过来源校验的开关。

独立 review 后续修复与限制见 [review-fixes evidence](../evidence/review-fixes.md)；原评审发现保留。
