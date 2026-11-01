# 09 眨眼硬事件评价：实现与合成证据

状态：实现及合成 CPU 回归完成，待主代理复核。没有评价真实模型，也没有声明眨眼质量通过。所有数值仅为测试 fixture，不是生产协议。

## 消费接口（供 10）

`src.inference.blink_evaluation.BlinkEvaluationProtocol` 必须由调用方显式传入全部字段，包括规则版本、计数指数底数、漏事件惩罚、阶段 1 原时间幅度和时机容差、阶段 2 时机容差、时长容差、额外事件自然时长范围、质量权重及匹配质量惩罚上限比例；不提供生产默认值。`evaluate_blink_source(ground_truth, prediction, source=..., evidence_statuses=..., protocol=...)` 接受完整源片段和 08 的源片段参照，返回可序列化字典。现有 `scripts/verify_inference.py::evaluate_clip(..., blink_protocol=...)` 是高层入口；CLI 的 `--config` 使用 Hydra 组合入口，读取 `pipeline.blink_evaluation` 的完整协议并传入该边界。默认各字段均为 null；部分冻结报错，不传协议或缺少参照时返回 `insufficient_evidence`，历史 `blink_event_score` 保持 null。`blink_evaluation` 保留在 `metrics.json` 和 report-only 重建的数据中；原有验收门禁并不包含该项。

`stage1` 仅使用 VQ-VAE 往返重建轨迹，`stage2` 仅使用选定的生成器轨迹，分别标注 `trajectory`。`stage1` 使用可靠帧上的原时间幅度误差，以及逐事件逐眼的代表时刻、闭合幅度和闭合/恢复原时间过程误差，具有独立的帧数和事件眼数分母及独立时机容差。`stage2` 使用 08 的相邻真值中点窗口，输出逐事件匹配、时机、逐眼幅度、时长、恢复、相对进度过程和阶段时长、独立漏事件、额外事件及时长惩罚、计数差惩罚；计数分母为源片段。中点归后一窗口，预测事件仅用一次。原始匹配质量误差与有界惩罚同时输出：每个匹配质量惩罚严格小于 `miss_penalty * matched_quality_ceiling_fraction`，该比例由显式协议提供。次数差项是 `base**abs(delta)-1`；协议验证 `0 < miss_penalty < base**2-base`，确保其他条件相同时多一次、漏一次、多两次的排列。

不完整真值事件不计作完整漏事件或完整时长异常；按真值建立完整事件匹配窗口和未知事件匹配窗口：先匹配完整事件（仅当预测代表时刻落入完整真值事件匹配窗口），预测事件本身延伸至未知帧或边界不会使其免于匹配和受罚。剩余预测若代表时刻落在未知事件窗口，则不计为额外事件；其他可靠范围中的剩余预测计为额外事件。计数分母与排除区域由真值事件、真值证据和真值匹配窗口决定，匹配后的预测再一次计数，预测不能通过延长自身过程扩大排除区域。逐眼保留可靠可见帧数、原时间轨迹误差、峰值位置幅度误差、可知恢复误差及可知完整眼时长；属性未知处为 null。若完整真值事件邻接未知真值事件，完整事件仍按其自己的证据单独评价。08 的源边界未知可能传播到内部事件；只有其缺失属性确由源边界传播且事件及前后邻帧可靠时，才恢复内部事件的完整属性；其他未知属性不被预测改写。输出状态为 `insufficient_evidence` 时不得解释为通过。预测闭合至边界且 GT 范围可靠时依然参加计数，并因未恢复产生惩罚。

## 合成 fixture 与观察

全部 fixture 明示 `TEST ONLY`，经 `evaluate_clip` 高层边界验证：

- 单眼一致预测：一个命中，阶段 1/2 误差为零；双方明确无事件稳定返回零计数。
- 多一次、漏一次、多两次分别满足严格顺序，漏事件独立项为 2；额外闭眼过短和过长分别产生 1 和 4 的时长惩罚。
- 允许范围内一帧位移仍产生可解释的阶段 2 时机质量差异，阶段 1 使用独立原时间误差、0.5 帧时机容差与闭合过程误差；匹配质量惩罚低于指定上限比例。
- 一次持续闭眼覆盖两个真值事件仍仅匹配一个，另一个为漏事件；预测闭到源边界仍计入事件并因缺恢复受罚。
- 双眼真值只预测一眼输出缺眼和非零质量惩罚；单眼真值保留单眼要求。真值长闭眼正确复现不受额外事件自然时长范围处罚。
- 源边界不完整事件不产生漏事件，输出可靠三帧、可见轨迹与闭合误差、可知恢复误差，未知时长为 null；全未知帧、无参照、帧数不符以及左右配对冲突给出不同的证据不足原因。

TDD 红绿：先新增高层精确重现 fixture，因 `BlinkEvaluationProtocol` 尚不存在而失败，随后实现并通过；随后计数/阶段隔离 fixture 揭示恢复误差错误地使用 GT 原时刻，修正为各事件相对恢复状态后通过。

## 执行检查

- `/home/boon_zhu/project/transformer_demo/.venv/bin/pytest tests/test_verify_inference.py tests/test_inference_evaluation.py tests/test_blink_references.py tests/test_build_blink_references.py tests/test_missing_evidence.py -q`：46 passed。
- 同一 venv 的 `ruff check src/inference/blink_evaluation.py scripts/verify_inference.py tests/test_verify_inference.py`：通过。
- 同一 venv 的 `ruff format --check`，同上三个文件：通过。
- 同一 venv 的 `pyright --venvpath /home/boon_zhu/project/transformer_demo`，同上三个文件：0 errors、0 warnings。
- `git diff --check`：通过。

## 限制

参照事件由 08 的规则检测，其阈值和边界可信度必须有独立冻结证据；本票未校验真实数据上的有效性。尚无正式生产协议、真实标定、硬事件通过阈值或真实模型质量结论。事件被 GT 未知帧或源边界裁断时结果显式标注证据不足，局部观测仅是诊断，不可汇总为正式通过。未执行训练、真实标定、真实评价或批量推理。阶段 1 过程误差与阶段 2 相对进度误差不应混用。

## Merger 复核后的新增 fixture

- 从独立临时 Hydra 配置组合并运行 `main`，全量 `TEST ONLY` 协议进入 `metrics.json`；部分协议报错。默认配置所有生产参数保持 null。
- VQ-VAE 往返为真值、生成器为全零：阶段 1 零误差，阶段 2 独立报告漏事件，报告与 JSON 标明轨迹归属。
- 同一源片段含源边界不完整事件和完整内部事件，预测对不完整事件错位、对完整事件一直闭到未知尾帧：未知窗口预测不算 extra；完整内部事件仍被匹配，持续闭眼未恢复产生质量惩罚；整体证据状态仍为 insufficient。
- 新增 fixture 先于修复分别观察到轨迹字段缺失以及内部完整真值事件被错误排除，修复后通过。

## 代表时刻归窗复核

已移除过程重叠匹配：跨越多个真值窗口的一次持续闭眼只按预测代表时刻归属一个窗口；恰落中点归后一窗口，其他完整真值事件独立记漏。合成 fixture 先复现旧实现错误地匹配前一事件，修正后匹配后一事件并保留一个漏事件。

不完整真值仍不按完整事件计漏，逐眼记录可见闭合、恢复、时长和过程的已知性以及可观测误差；若某一眼完整，`complete_event_presence` 标为 confirmed，但当前仍不把这个部分未知的双眼事件纳入完整事件计数（`event_count_eligible=false`）。仅有可靠局部闭合不能推断完整眨眼存在。更细的事件存在计数口径等待 merger 给出具体反例，不能把证据不足解释为通过。
