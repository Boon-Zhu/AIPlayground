# 10：连续自由生成与独立质量验收证据

状态：实现及合成 CPU 回归完成，待主代理复核。仅运行 TEST ONLY fixture；没有真实训练、真实标定、真实模型评价或批量推理。fixture 所有数值只用于测试，不是生产参数。

## 消费契约

`scripts/verify_inference.py` 沿用现有 CLI、Hydra `--config`、`metrics.json` 和 `--report-only`。`pipeline.quality_evaluation` 默认所有字段为 null；部分配置报错，完整显式配置才启用。它冻结协议版本、样本清单路径和 SHA256、评价生成模式（目前仅 isolated）、口型和静止通道、变化指标及阈值、长期跨度、眨眼惩罚阈值，以及三项能力各自的最少覆盖片段数和单位数。口型通道限定 mouth/jaw，静止通道排除 `_neutral`。`pipeline.blink_evaluation` 同样必须完整冻结，否则眨眼证据不足；生产配置没有填入任何数值。

样本 JSON 为 `{"sample_version": ..., "clips": [...]}`。每项包含唯一 `clip_id`、`evidence_version`、`input_fingerprints`、`mouth_ranges` / `static_ranges` 和各自 `mouth_evidence` / `static_evidence` 的 `source` 与 `version`。区间是源片段帧坐标半开 `[start,end)`；空列表是有来源版本支持的明确不适用，空区间、越界、缺字段或不可靠适用帧是证据不足。`input_fingerprints(ClipRef)` 计算 SHA256，绑定六件套、眨眼源参照、逐帧缺失证据、台词及可选 context；缺少必需文件或与清单不一致阻止通过。样本版本、清单原文及 SHA256、配置 SHA256、完整权重 SHA1、生成模式和输入指纹写入产物。启用质量协议时以冻结清单的 `clip_id` 直接选择源片段，不受候选池、seed、per-source 或 sources 变化影响；只扫描清单内片段，缺失、被排除或跨批次重复均列出 ID 并拒绝通过。无质量协议时保留原分层抽样；空集和重复 source 不计分母。可先在无质量协议的 dry-run 中准备候选，再依据独立适用帧证据编制和审阅清单；本票没有为真实数据构造或认可此类标签。

每片段语音适用区间内逐相邻帧、逐口型通道比较预测与 GT 的带方向变化；同时输出适用帧、帧对数、GT 变化和误差，GT 变化不够则证据不足。静止区间按冻结通道比较预测减 GT 的残差：短期逐帧绝对变化和长跨度残差绝对幅度增长，分别输出帧对数及指标；不假设 GT 绝对静止。小于跨度、单帧及非法空区间稳定返回证据不足。眨眼复用 09 的完整源片段阶段 2 事件匹配结果，含单事件只计一次和各类过程惩罚；零事件且无额外事件的可靠片段标不适用，窗口参照明确为诊断且不进入正式分母。阶段 1 的往返和阶段 2 的 isolated 结果仍独立标注。

集合级逐能力统计适用片段数与单位数；不同源片段可以互补覆盖，显式不适用不计入该能力分母，所有适用片段必须通过且覆盖达到冻结下限。当前对证据不足保守阻止正式通过，不把缺失必需证据或生成失败改称不适用。三能力任何失败或不足不可由其他能力的平均值抵消。四级基线和两种生成模式逐片段必须齐备；逐模式契约错误带模式名，无效预测和无效往返基线不进入均值。报告包含逐片段三态和集合覆盖、free 结果与训练/TF 未评价的分组说明、基线阶梯；51 个动作通道诊断和源片段指纹保存在 JSON。空样本也写出可重建的失败报告。

`--report-only` 从片段证据重算覆盖和门禁，重新核对冻结清单原文摘要、集合和输入指纹，并保留原门禁失败原因；既有历史报告缺新协议时不被解释为正式通过。

## 合成验证

- 31 离散码超出 90 帧训练窗：每步 fusion 历史与本次自身预测前缀一致；65 码超位置上限明确报错，没有窗口重置或隐式截断。现有 API 的 30 秒音频上限不变。
- `main` 真实消费临时 Hydra 配置和三个互补源片段：发音、眨眼、静止各来自不同片段，集合充分覆盖时通过；每项分别有 pass/fail/insufficient fixture，单项失败不可由其余通过抵消；眨眼一事件只计一次。还覆盖语音 GT 动作不足、语音证据缺失、口型误配眉通道、静止短期抖动、长期残差扩大、残差收敛、长期跨度超过片段、单帧和非法空区间。
- 覆盖下限未达、指纹变化、清单不匹配、生成模式异常、第二模式 NaN/空输出、无效往返基线、空集合、部分协议及 report-only 旧通过/篡改快照均有合成回归；新失败不被重建抹掉。

## Merger 样本冻结修复

此前 `main` 先随机抽样再校验清单，候选池变化会导致冻结协议复验漂移。修复后读取协议和清单，再按清单解析候选；高层 `main` fixture 在新增损坏音频候选、改变 seed 与 per-source 后仍使用同一三个源片段，且清单片段缺件、排除、跨批次重复分别失败并记录 ID；空清单与清单内重复 ID 显式报错。指纹不符仍失败；无协议继续原抽样。`sampling.json` 标明选择模式及清单解析错误。

修复后针对回归：`OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 /home/boon_zhu/project/transformer_demo/.venv/bin/pytest tests/test_verify_inference.py -q`：43 passed。`ruff check`、`ruff format --check` 与 `pyright --venvpath /home/boon_zhu/project/transformer_demo` 对 `scripts/verify_inference.py tests/test_verify_inference.py` 均通过；`git diff --check` 通过。以下 140 项是修复前记录，本次没有重跑该组全部测试。

## 修复前执行检查

- `OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 /home/boon_zhu/project/transformer_demo/.venv/bin/pytest tests/test_verify_inference.py tests/test_model.py tests/test_inference_api.py tests/test_inference_cli.py tests/test_inference_evaluation.py tests/test_blink_references.py tests/test_build_blink_references.py tests/test_missing_evidence.py -q`：140 passed。
- `/home/boon_zhu/project/transformer_demo/.venv/bin/ruff check src/inference/quality_evaluation.py src/inference/evaluation.py scripts/verify_inference.py tests/test_verify_inference.py tests/test_model.py`：通过；同一组 `ruff format --check`：通过。
- `/home/boon_zhu/project/transformer_demo/.venv/bin/pyright --venvpath /home/boon_zhu/project/transformer_demo src/inference/quality_evaluation.py src/inference/evaluation.py scripts/verify_inference.py tests/test_verify_inference.py tests/test_model.py`：0 errors / 0 warnings。
- `git diff --check`：通过。

正式使用前仍需独立提供和冻结可靠语音/静止适用帧证据、样本清单、事件协议、覆盖要求及质量阈值；该实现和合成通过不证明其数值、样本、模型或生成质量适用于生产。真实标定和实验不在本次授权范围。
