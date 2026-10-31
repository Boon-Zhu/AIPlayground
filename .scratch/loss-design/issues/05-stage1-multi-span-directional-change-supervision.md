# 05: 阶段 1 多跨度变化监督

**Stage:** 实现阶段

**Blocked by:** 01: 排除 `_neutral` 的直接动作监督与评分; 04: 可追溯训练尺度标定资产

**Status:** integrated, follow-up fix required before completion (2026-10-31)

**What to build:** 为阶段 1 VQ-VAE 重建增加按原始时间轴比较预测增量与真值增量的多跨度带方向变化监督，使用版本化训练尺度归一化，支持相邻复用的跨度组合、L1 主候选和 Huber 对照；原有重建与内部训练项保留为可独立开关的基线和对照，不静默混成未定义的新位置目标。

**Execution prerequisites:** 只允许手算 fixture、契约测试和小样本集成测试，测试可使用明确标注的跨度上限、权重、分位数和尺度；不得启动阶段 1 正式训练、超参数搜索或批量重提取。真实训练配置消费时须有参数证据与冻结协议。

**Scope limits:** 不把增量除以跨度伪装成速率 loss；不跨原片段或窗口无效边界取 pair；不采用平方 L2 作为当前基准；不提前实现活动迟滞、功能组或眨眼事件专项。

**Acceptance criteria:**

- [x] 变化项比较预测增量与同时间跨度、同通道的真值增量，并保留方向语义。
- [x] 每个通道×跨度使用固定版本参照尺度；不规范化为全数据动态均值，也不从验证/测试集更新。
- [x] 不同跨度先各自归约再显式跨跨度组合，常见密集短跨度不会通过混合 pair 隐式主导总项。
- [ ] `_neutral`、边缘复制补帧、窗口 padding 和无效 pair 不贡献 loss 或梯度；默认证据配置满足，但多跨度模式仍可在 `data.missing_evidence.enabled=false` 时绕过。
- [x] 空 pair、缺失标定资产、未知跨度或零/非有限尺度产生稳定结果或明确失败，不静默广播。
- [x] 正反向 fixture 证明预测变化会改变对应分项，梯度有限，且原有重建与内部训练项作为独立对照可开关和分别观察。
- [x] 交付记录包含 fixture、参数来源、预期数值或排序、失败边界和执行证据；真实训练收益不在本票声称。

## Implementation evidence

实现、TDD 红绿、手算 fixture、最终检查与失败边界见
[`evidence/05-stage1-multi-span-directional-change-supervision.md`](../evidence/05-stage1-multi-span-directional-change-supervision.md)。

阶段 1 默认目标仍是旧 `adjacent_velocity`。多跨度模式必须显式启用 04 标定资产、
正 `multi_span_change` 总权重、覆盖率匹配的跨度权重及可选 Huber delta；两种动态
目标互斥。既有 L1 和 commitment 分项保留并单独观测。所有测试数值均为
`TEST ONLY`，未执行真实标定或训练。

## Follow-up blockers

1. 跨度校验当前只要求正整数、无重复、升序；会接受 `[1, 3]`，并把
   `[1.0, 2.0]` 截断为 `[1, 2]`。必须按规格严格校验原生整数和
   `d, 2d, 4d, ...` 的几何序列。
2. 多跨度目标未校验 `data.missing_evidence.enabled`。显式关闭后，真实
   `build_data → blendshape_collate` 仍标记 `edge_copy`，但会给出
   `direct_frame_mask=true`、`change_endpoint_weights=1.0`；多跨度 loss 因而消费该端点。
   多跨度模式必须在训练开始前 fail closed，要求 missing evidence 启用。

两项修复需增加真实配置/Dataset 消费链回归，重新执行 05 targeted 后再次登记完成。
