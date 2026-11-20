# 11: VQ-VAE 重建诊断与阶段 2 准入检查

**Stage:** 实现阶段

**Blocked by:** 06: 活动迟滞与功能组归约; 07: 有限关键状态锚点; 10: 连续自由生成与独立质量验收

**Status:** implemented; ready for review（仅合成 CPU 验证，生产参数待标定）

**What to build:** 提供阶段 2 前的 VQ-VAE 动作重建诊断和准入门禁能力：沿完整真值编码、量化/码本选择、解码路径与原始 GT 比较，区分 Encoder、量化选择、码本和 Decoder 证据，并检查发音口型、自然完整眨眼、静止稳定性及覆盖证据。VQ 诊断中的眨眼按阶段 1 原始时间语义评价，不能套用阶段 2 的宽事件匹配。门禁可返回通过、失败或证据不足，且不把重建单指标当成容量不足证明。

**Execution prerequisites:** 只允许 fixture、契约测试和小样本集成测试，测试可使用明确标注的合成门禁阈值和三态判据。本票只交付门禁能力与测试，不要求已有模型先通过；实际模型证据由 15 产出。不得启动阶段 1/2 正式训练、超参数搜索或批量重提取。

**Scope limits:** CE、commitment 与 `_neutral` 不进入动作质量评分；不把阶段 2 事件匹配时间语义下放到 VQ 重建诊断；不加入 latent auxiliary loss；“重建良好但生成仍差”不能直接触发码本修订；不预设修订轮次、解冻范围或阈值。

**Acceptance criteria:**

- [x] 诊断沿完整 GT 到重建路径运行，并与原始 GT 比较；各直接动作分项排除 `_neutral`，CE 和 commitment 独立于动作质量评分。
- [x] 眨眼重建按阶段 1 原始时间时机、幅度和过程语义评价，不借用阶段 2 的宽事件匹配或容差；阶段规则在报告中明确标注。
- [x] 输出能够保留并区分 Encoder、量化选择、码本和 Decoder 的可观察证据，同时明确单一重建结果不能单独证明码本容量不足。
- [x] 准入门禁分别检查三个基本能力与覆盖证据，并支持通过、失败和证据不足三态；证据不足默认阻止阶段 2。
- [x] 门禁失败可带具体证据进入受控修订调查，但本票不自动启动修订、解冻或更新离散码缓存。
- [x] pass/fail/insufficient fixture 均走同一高层检查边界；缺失权重、参照或缓存版本产生明确错误，不静默跳过子检查。
- [x] 交付记录包含可复现的诊断与门禁测试、失败原因和证据归属，并明确“能力已交付”不等于“当前模型已准入”。

## Implementation evidence

实现、同步后的合成 CPU 回归和边界见 [11 evidence](../evidence/11-vqvae-reconstruction-diagnostics-and-stage2-admission-checker.md)。能力交付不代表当前模型已准入，生产参数仍待标定。

最终增量 review 的 11-S1 / 11-S2 修复及协议变更见 [review-fixes evidence](../evidence/review-fixes.md#11-最终增量-review-修复11-s1--11-s2)，等待原 reviewer 定向复核。
