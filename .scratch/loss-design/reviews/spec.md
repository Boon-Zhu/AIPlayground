# Loss design 01–10：Spec 轴独立审查

- 审查基线：`42c71530c548c4bdb5d06da99988ab582c07a692`；固定目标：`2e90b4238823b85ed8b83361bab57aa13407ab61`。
- 比较口径：`git diff 42c71530c548c4bdb5d06da99988ab582c07a692...2e90b42`；提交范围：`git log --oneline 42c71530c548c4bdb5d06da99988ab582c07a692..2e90b42`。目标与审查时检出的 HEAD 一致。
- 范围：spec 和 issue 01–10；11 正在实现，不当遗漏，12–19 不在本轮。只审 Spec，不读取另一轴报告。生产参数为 null、未做真实训练/标定和当前模型未准入均不构成发现。
- 结论：**未通过**。发现 5 项实质缺陷、1 项功能边界不完整。以下复现只使用合成 fixture；参数仅为测试值。

## 1. P1：标定 split 没有绑定阶段 1 实际 train/val 切分

- 位置：`src/training/loss_scale_calibration.py:308`–`321`，`src/training/train_vqvae.py:365`–`368`、`:871`–`:890`。
- 规格原文（`docs/plans/loss-design-spec.md:122`）：“参照尺度只来自经过质量/准入检查的训练 split 真值”；issue 04 要求“验证集和测试集数据不会进入最终参照统计”。
- 触发：准备一个 10 片段合成资产，其冻结 `splits.train` 包含排序后索引 4 的片段，且数据文件及 sidecar 指纹均匹配。资产加载器只检查该片段属于**资产自己的** `splits.train`；`build_data` 随后另行 `_split_train_val(10, 0)`，实际返回 val 索引 `[4]`，其余 9 个为 train。该训练启动路径没有比较资产 split 与实际数据集。冻结 split 中的 test/excluded 也可能被递归发现后随机分进实际 train。
- 影响：验证数据参与尺度统计，验证不再独立；训练还可能使用冻结准入排除范围以外的数据。标定资产内部指纹正确不能证明其与真正消费它的训练切分一致。

## 2. P1：Context 冻结清单没有绑定 Dataset 实际读取的摘要，且可以关闭门禁

- 位置：`src/training/context_admission.py:210`–`250`、`:636`–`:653`；`src/training/train_transformer.py:181`–`:198`；`src/data/dataset.py:685`–`:701`。
- 规格原文（`docs/plans/loss-design-spec.md:214`、`:217`）：“训练启动前必须提供 context 冲突报告”；“修订 context 或文本摘要后，必须重建依赖派生文本并升版本，不能混用旧产物。”
- 触发：合成 observation 中 `clip_id=A` 的 `source_files` 指向另一目录中合法、带自洽 provenance 的 `A_summary.json`；冻结后保持该文件不变，却修改或替换 `training.data_dir/A/A_summary.json`。冻结加载器只复核 observation 指定路径的哈希，`apply_context_admission` 只核对 clip ID 和 split；Dataset 随后从训练目录读取另一个摘要，未比较其路径、指纹或 provenance。即使修改实际摘要后也可通过该门禁。另一个直接触发是设置 `training.transformer.context_gate.enabled=false`，分支完全跳过报告与清单。
- 影响：经过审查的版本与实际训练文本可不同；Context 复核和版本闭环可被绕过。此处不是要求填入未标定参数，而是正式训练的冻结资产绑定缺失。

## 3. P1：眨眼源参照未绑定生成它的 GT 和缺失证据

- 位置：`src/data/blink_references.py:375`–`:385`、`:395`–`:422`；消费者 `scripts/verify_inference.py:558`–`:580`。`scripts/build_blink_references.py:76`–`:98` 使用 GT 和 evidence 建参照，但 sidecar 不保存两者哈希。
- 规格原文（`docs/plans/loss-design-spec.md:162`–`:163`）：“先从完整源视频片段构建眨眼事件……再按源片段身份与原始时间坐标映射”；“事件身份、完整持续时间、代表时刻和匹配窗口保留在源片段时间轴上。”
- 合成复现：9 帧、同一 clip ID、全 reliable；旧 GT 的左眼闭合在 `[3,5)`，生成 source reference；随后把 GT 更新为 `[6,8)`，预测设为更新后的 GT，帧数不变。`evaluate_blink_source(new_gt, new_gt, source=old_reference, ...)` 输出 `status=evaluated`、`timing_error_frames=3.0`、`penalty=0.4`，尽管预测与当前 GT 完全一致。正常加载仅校验 clip ID 和帧数，不检测旧 sidecar。冻结样本分别记录当前 GT 和 sidecar 的哈希也不能证明二者之间的生成关系。
- 影响：真实事件位置、缺失证据或规则来源更新后，可沿用旧事件及窗口对新真值评分，形成错误的漏/多/时间质量结论。该反例使用完整可靠 GT，不涉及把边界未知属性当漏事件。

## 4. P1：口型关键底线只检查变化量，固定错误口型仍可通过

- 位置：`src/inference/quality_evaluation.py:191`–`:207`；其 `pass` 经 `scripts/verify_inference.py:1075`–`:1094` 进入关键能力门禁。
- 规格原文（`docs/plans/loss-design-spec.md:194`–`:195`）：“已明确基本能力为发音相关口型、自然完整眨眼、静止稳定性”；“基本能力的关键底线优先于总 loss 或综合得分。”
- 合成复现：选 `jawOpen` 单通道，可靠 GT `[0.1,0.2,0.3,0.4]`，预测 `[0.6,0.7,0.8,0.9]`；设置测试用 `mouth_min_gt_change=0.01`、`mouth_max_change_error=0.001`。实际返回 `mouth.status=pass`、`change_error≈2.7e-8`，而逐帧位置误差恒为 0.5，且两序列均在合法值域。该实现没有可冻结的位置/形态底线，调低变化阈值也无法发现这个错误。
- 影响：发音口型明显偏离仍被记为该基本能力通过；其他通道足够好时，整体平均 MAE 可以掩盖这一关键失败，不能依靠独立的总均值门禁补救。

## 5. P2：分离的等高峰被误认为一个连续闭合平台

- 位置：`src/data/blink_references.py:623`–`:630`。
- 规格原文（`docs/plans/loss-design-spec.md:146`）：“代表时刻取最大闭合时刻；闭合平台取中点”；issue 08 明确“可靠闭合平台取中点，不存在平台时不以其他任意帧替代该定义”。
- 合成复现：7 帧左眼 `[0,0.6,1,0.6,1,0.6,0]`，阈值 `0.5`、平台容差 `0`、所有帧 reliable。一个连续闭合事件中，等高最大值分别在第 2、4 帧，中间第 3 帧是 0.6；实际返回 `platform_start_frame=2`、`platform_end_frame=4`、`representative_frame=3`。第 3 帧不是最大闭合，也不是可靠闭合平台。直接运行 `build_blink_source_reference` 即可复现。
- 影响：事件归窗、匹配窗口和时间误差基于不存在的峰/平台，影响 GT 和预测事件评价；应对不连续峰值采用明确、符合最大闭合定义的并列处理或明确失败。

## 6. P2：源片段连续 free 生成仅覆盖原推理 API 的时长上限

- 位置：`scripts/verify_inference.py:535`–`:537` 直接对完整片段调用 `engine.infer`；`src/inference/api.py:615`–`:617` 和 `:166`–`:177` 拒绝超限音频；`configs/pipeline/default.yaml:271` 默认为 30 秒。原 API 的约束未在 issue 10 的新入口得到续接处理。
- 规格原文（`docs/plans/loss-design-spec.md:282`）：“通过连续自身历史生成检查硬事件与关键质量底线”；issue 10 第 17 行：“生成按源片段连续传递自身预测历史……或隐藏长片段退化。”
- 合成复现：`check_audio_duration(31.0, 30.0)` 抛出 `ValueError: 音频时长 31.00s 超过上限 30.0s`；验收入口没有长源片段的续接生成与自身历史传递路径。更改阈值本身也不能证明 Whisper 特征和模型长度契约支持任意时长。
- 影响：超过推理 API 限制的源片段只能报告生成失败/证据不足，不能观察完整长片段上的自身历史退化。这是能力缺口，不是将失败伪装成通过；若正式协议明确将源片段限制在上限内，可视为该协议下的适用范围限制。

## 核验与限制

- `PYTHONDONTWRITEBYTECODE=1 .venv/bin/pytest -q -p no:cacheprovider tests/test_blink_references.py tests/test_activity_supervision.py tests/test_key_state_anchors.py tests/test_context_admission.py`：**55 passed**。这些现有测试通过不覆盖上述反例。
- 已执行上述代表时刻、旧参照、口型偏移、随机切分和音频时长 CPU 合成复现；Context 路径错配基于冻结生产者、清单检查与实际 Dataset 消费链静态核实。未运行真实数据、权重、训练、标定或批量推理。
- 边界不完整 GT 未被自动认定为完整漏事件；本报告眨眼反例均采用完整、可靠帧。未发现的风险不等于已经证明全量正确。
