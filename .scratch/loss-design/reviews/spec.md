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

## 统一 fix 候选定向复核（2026-11-01）

候选位于 `/tmp/loss-design-worktrees/review-fixes`，HEAD 为 `58f8d5b1afcb66644aa9be201e10d815bb84e0f1`；复核的是其未提交工作区。已跟踪文件的 `git diff --binary` SHA256 为 `bc4867294f1f63bcf1915d89c918ffc9adad1fd5f7e56e155ad3cf679ccc8398`；新文件 `src/data/fingerprints.py` SHA256 为 `1b758cc61352f8a53cca8a7469d50ead2f626a3d137a94d80ab98a75f94c9753`。此指纹只固定复核时的候选，不是提交。原初审发现保留在上文；11 不在本次范围。

**复核结论：原 1–5 项的具体反例已解决；但候选引入一项与 issue 02 有关的阻塞回归，不能按完整通过关闭复核。**

1. **原 1 已解决。** `src/training/train_vqvae.py:366`–`:385` 启用标定时先校验资产，再将实际 train 指向资产的 admitted ID，val 指向同一冻结 split 的 val；不再以随机划分决定训练/验证。`tests/test_train_vqvae.py::test_calibrated_build_data_excludes_pending_and_test` 实际构建 Dataset，覆盖 admitted、pending、excluded、val、test。下方新增回归涉及这个修复的异常路径，不推翻原 split 反例已关闭。
2. **原 2 已解决。** `src/training/train_transformer.py:184`–`:196` 对真实数据强制启用 Context，并传入实际 `data_dir`；`src/training/context_admission.py:697`–`:716` 比较每个 admitted clip 的实际摘要路径、冻结摘要及 provenance，并检查 provenance 自洽。`test_real_build_data_consumes_frozen_context_admission` 在真实 Dataset 构建边界检查复制到另一目录和禁用门禁均失败；synthetic 保留例外。
3. **原 3 已解决。** `src/data/blink_references.py:405`–`:441` 和 `:451`–`:509` 的 v2 绑定 GT、证据文件和参照内容；Dataset 两阶段和验收入口均传入实际 Blendshape 路径。`src/inference/blink_evaluation.py:104`–`:112` 另外比较实际数组与逐帧证据身份。`test_blink_clip_separates_roundtrip_from_generator` 在真实 `evaluate_clip` 路径把 GT 改为同长度另一事件后明确拒绝旧参照；证据改动亦有拒绝测试。旧 v1 sidecar 会明确失败，需获授权后重建。
4. **原 4 已解决。** `src/inference/quality_evaluation.py:198`–`:210` 同时要求变化误差和最差口型通道的平均位置误差不超过各自冻结阈值。`tests/test_verify_inference.py` 的 `mouth_offset` 在实际验收 CLI fixture 中保持变化一致但加固定偏移，口型底线返回失败。新位置阈值在生产配置中为 null，尚未标定；本结论只说明原反例被消除。
5. **原 5 已解决。** `src/data/blink_references.py:689`–`:707` 选择最早绝对最大值所在的连续容差平台，`src/inference/blink_evaluation.py:153`–`:159` 也使用该规则。`test_separated_equal_peaks_choose_earliest_actual_peak` 验证两个分离等高峰选择第一个实际峰，而非中间低谷；CLI fixture 同时覆盖预测评价调用。

### 新增 P1：标定 admitted 片段被长缺失隔离时，训练失败前未写隔离记录

- 位置：`/tmp/loss-design-worktrees/review-fixes/src/training/train_vqvae.py:413`–`:418` 在 `build_data` 内直接抛错；实际写报告位于同文件 `:924`–`:936`，调用因异常无法到达。
- 规格原文（`docs/plans/loss-design-spec.md:188`）：“长时间连续缺失优先隔离整个片段并记录实验日志”；issue 02 验收要求“超过冻结判据的长连续缺失隔离整个片段，并记录片段身份、原因、规则版本和受影响范围”。
- 合成复现：使用 `tests/test_train_vqvae.py::_make_multispan_calibration_fixture` 生成临时数据；将 admitted 片段 9 帧 evidence 设为 `reliable,reliable,interpolated,interpolated,interpolated,reliable,reliable,reliable,reliable`，以修改后数据重新生成完整 TEST ONLY 标定资产，使其指纹匹配；配置 `long_gap_frames=2`、插值权重 `0.4`、下限 `0.1`、启用该资产后调用 `run(cfg)`。实际立即返回 `ValueError: 标定 admitted train 与长缺失隔离后的训练范围不一致`，而新输出目录下 `missing_evidence_vqvae.json` 不存在。这个调用在训练循环前失败，没有执行模型训练。现有 `test_all_long_gap_clips_fail_clearly_and_write_report` 只覆盖未启用标定分支，未覆盖新分支。
- 影响：阻断训练本身是正确的，但异常只给范围不一致的通用提示，没有保存被隔离 clip ID、原因、规则版本和区间；若沿用旧输出目录，还可能留下上次报告，使本轮缺失记录更难辨别。应保留 fail-closed，同时保证失败前产出本轮可审计隔离记录，并在标定启用场景增加高层回归。

### 验证和适用范围

- 独立复跑候选的 12 个相关测试文件，命令与候选 evidence 的 213 项测试一致：**213 passed in 11.86s**。另执行上述长缺失合成反例；只在 `/tmp` 创建临时 fixture 和输出，未运行真实数据、真实权重、真实训练或真实标定。
- 原第 6 项按主代理依据本轮冻结输入/API 边界判定的适用范围处理：超限明确失败，支持范围内评价完整源片段自身历史；不要求任意长音频或架构扩展。候选 evidence 已记录此范围，后续正式协议与报告仍须明确该边界。

## 长缺失审计回归修复复核（2026-11-01）

**结论：通过。** 此次针对上节新增 P1 复核，保留上节发现作为修复前记录。候选仍为 `/tmp/loss-design-worktrees/review-fixes` 未提交工作区，HEAD `58f8d5b1afcb66644aa9be201e10d815bb84e0f1`；复核时已跟踪文件 `git diff --binary` SHA256 为 `245009082e8465f0eebd114996a4fb9e0e310a787f76592fc2c7d0a6fe8745f1`，未跟踪的 `src/data/fingerprints.py` 指纹沿用上节。该候选不是提交，也不是后续 11 的固定审查目标。

`src/training/train_vqvae.py:421`–`:427` 在标定 admitted train 发生长缺失隔离时，以 `CalibrationIsolationError` 携带本次 train/val 隔离记录；`:934`–`:948` 的 `run` 捕获异常，先通过 `write_isolation_report` 写本轮报告、记录路径，再重新抛错。`src/data/missing_evidence.py:408`–`:430` 使用临时文件和 `os.replace` 写入报告。高层合成 fixture `tests/test_train_vqvae.py::test_calibrated_long_gap_failure_writes_current_isolation_report` 先放置旧报告，验证新报告替换旧内容并包含 clip、原因、规则版本、阈值 2 和 `[2,5)`，同时断言未产出最终 checkpoint。

独立复跑 `tests/test_train_vqvae.py tests/test_loss_scale_calibration.py tests/test_activity_supervision.py tests/test_dataset.py`：**101 passed in 5.61s**。使用 CPU 合成 fixture；未运行真实数据、真实训练或真实标定。

至此，**01–10 本轮 Spec 原发现 1–5 已修复，复核时发现的长缺失审计回归也已修复**。原第 6 项按上节记录的适用范围处理。此结论仅针对所审候选及上述发现；11 尚未完成实现和补审，不预标完成。

## 01–11 最终固定目标：Spec 增量审查（2026-11-01）

- 固定 target：`61f6918d3b55a1649e6c32e28fa9771896abcbac`；增量：`git diff 173ab58...61f6918d3b55a1649e6c32e28fa9771896abcbac`，提交范围 `git log 173ab58..61f6918d3b55a1649e6c32e28fa9771896abcbac`。审查时 HEAD 与 target 一致。
- **结论：未通过。** 原 01–10 问题及其修复回归沿用上节已通过结论；11 与 06/07/10 的交集新增下列两项，须修复后重新定向复核。未以 15 尚无真实模型准入证据作为缺失。

### 11-S1 — P1：11 的冻结质量样本与 10 的清单结构不兼容，且忽略样本源文件指纹

- 位置：`src/inference/vqvae_admission.py:366`–`:377`、`:412`–`:424` 只对比每片段的嵌套 `applicability`；`:425`–`:450` 虽另行校验 11 清单中 GT/evidence 的文件指纹，但从不核对质量样本清单里的 `input_fingerprints`。10 的实际格式和 consumer 见 `tests/test_verify_inference.py:1332`–`:1345`、`scripts/verify_inference.py:417`–`:425`、`:1483`–`:1499`：`mouth_ranges`、`static_ranges`、证据和输入指纹直接位于片段对象，传入质量评价时也是该对象本身。
- 规格原文：`docs/plans/loss-design-spec.md:224` 要求正式实验冻结“统计集、排除规则、参照资产版本”；issue 10 `:25` 要求“可复现证据包含冻结样本与协议版本、输入指纹”；issue 11 `:20` 要求分别检查基本能力“与覆盖证据”。
- 合成 CLI 反例 A：基于 `tests/test_vqvae_admission.py::_fixture`，把样本 entry 内 `applicability` 展开为 10 实际使用的根级 `mouth_ranges`、`static_ranges`、`mouth_evidence`、`static_evidence`，保留相同 clip ID、相同区间内容并更新样本清单 SHA256；11 清单保持相同的嵌套 applicability。调用 `scripts.verify_inference.main(_args(...))` 抛 `ValueError: 适用区间与冻结清单不匹配`。因此同一份 10 样本清单不能直接进入 11；若去掉 11 中嵌套 applicability，两边 `.get` 均为 `None`，随后质量评价收到空对象而不是根级区间，只会给证据不足。
- 合成 CLI 反例 B：保留 11 fixture 的嵌套 applicability，在已冻结样本 entry 增加 `input_fingerprints={"_blendshape.npy": "0"*64, "evidence": "0"*64}`，其 GT 指纹与本轮实际 GT 不同；更新质量协议的样本 SHA256 并保持其余资产、缓存及 checkpoint 自洽。调用相同 CLI 后实际 `exit=0`、`status=pass`，即未核对已声明的冻结 GT/证据身份。这不是说根清单中 GT 没有哈希，而是样本的适用区间依据与实际 GT 的来源关系未被验证。
- 影响：真实 10 清单无法复用；而重新包装后的清单即使显式声明不同源数据指纹，也可获得阶段 2 准入通过，导致口型/静止适用范围的证据可能来自另一版本。应统一或显式版本化两入口的样本契约，并将样本中与该诊断相关的 GT、证据身份与实际消费资产绑定；缺失或不一致时拒绝或证据不足。

### 11-S2 — P2：锚点诊断总值按锚点数混合平均，未先按通道归约

- 位置：`src/inference/vqvae_admission.py:224`–`:230` 从 GT 生成每通道锚点；`:298` 使用 `error[anchors].mean()` 得到 `anchor_mae`；`:300`–`:304` 虽另列逐通道误差，但总值没有使用这些通道值，也没有显式通道/组权重。
- 规格原文（`docs/plans/loss-design-spec.md:178`）：“位置误差先按通道归约，再以显式通道或功能组权重组合，避免锚点多的通道隐式获得更大权重。” issue 07 要求“锚点较多的通道不会自动获得更大权重”。
- 合成 CLI 反例：运行 `tests/test_vqvae_admission.py::_fixture` 并调用 11 的真实高层 `main`，输出 105 个锚点；报告 `diagnostics.action.anchor_mae=0.0143605573`，而同一报告 51 个 `anchor_channel_mae` 的等通道平均为 `0.0127184452`。fixture 中 jawOpen 因振荡具有比其他通道更多的锚点，所以直接对锚点求平均会隐式提高它的贡献。等通道平均仅作说明，规格要求的是协议显式权重，不主张把它自动设为生产规则。
- 影响：报告中的全局锚点指标不能按规格解释为按通道/组组合的位置误差，可能误导重建瓶颈诊断；此值目前没有进入三能力准入判定，故本项不声称它单独造成错误准入。

### 已核验范围与限制

- 在 11 的真实 CLI 路径检查三态、质量覆盖、阶段 1 原时间眨眼、完整 GT→编码→量化→解码、缓存与 checkpoint/GT/内容的绑定，以及调用诊断前后模型训练标志和 EMA；相关 fixture 为合成数据。静态核查确认该路径不会触发训练、解冻或重提取缓存。
- 独立复跑 `tests/test_vqvae_admission.py tests/test_verify_inference.py tests/test_inference_evaluation.py tests/test_blink_references.py tests/test_build_blink_references.py tests/test_missing_evidence.py tests/test_key_state_anchors.py tests/test_activity_supervision.py`：**124 passed in 5.59s**。另执行上述两项 CLI 合成反例；测试全绿不覆盖这些缺陷。
- 未运行真实模型、真实数据、真实训练、真实标定或批量跑批；当前模型尚未完成第 15 项准入证据不属于本次代码缺陷。原第 6 项继续按主代理依据冻结输入/API 边界判定的适用范围处理：超限明确失败，正式协议和报告须写明适用范围。

## 11-S1 / 11-S2 修复候选定向复核（2026-11-01）

**结论：通过。** 复核对象为 `/tmp/loss-design-worktrees/review-fixes` 的未提交工作区，HEAD `61f6918d3b55a1649e6c32e28fa9771896abcbac`，复核前后 `git diff --binary` SHA256 均为 `84c5d69de64097e58f6d76af9996aaed4681548227a0c01342bb93701c2657c7`。该指纹固定本次候选，不代表修复已提交或已合入。上节保留修复前发现。

- **11-S1 已解决。** 候选 `src/inference/vqvae_admission.py:461`–`:478` 从与 10 相同的根级 sample entry 读取实际 GT 和 evidence 指纹并与消费文件逐一比较；`:559`–`:565` 将该 entry 直接交给质量评价。独立合成 CLI 复现中，10 根级格式返回 `pass`；把根级 `mouth_ranges` 改为空并重冻样本后，口型为 `not_applicable`、总结果为 `insufficient_evidence`；再把样本 GT 指纹改成全零并重冻样本，入口明确抛出“质量样本 GT 或证据指纹缺失或不一致”。新增参数化 fixture 还分别检查 GT/evidence 指纹缺失与不一致。
- **11-S2 已解决。** 候选 `src/inference/vqvae_admission.py:49`–`:63` 要求冻结完整 51 通道权重；`:245`–`:268` 先逐通道求锚点误差，再以显式权重归一组合。真实高层 CLI 的手算 fixture 中 jawOpen 4 点误差 0.1、browInnerUp 2 点误差 0.2，权重分别为 0.25/0.75，返回 `anchor_mae=0.175`；无完整权重明确失败。权重均为合成测试值，不代表生产配置。

独立复跑 11 与相关入口、眨眼、缺失证据、锚点、活动及提取测试共 **177 passed in 9.14s**。另执行上述根级样本、空范围和错误 GT 指纹的合成 CLI 检查。没有使用真实模型、真实数据、正式训练、真实标定或批量跑批。

**01–11 Spec 审查最终结论：此前已记录的发现及本次 11-S1/S2，均在各自复核对象中解决；对当前未提交修复候选，本轮定向复核通过。** 原第 6 项仍以既有 API 的冻结输入适用范围为条件：超限明确失败，正式协议和报告须明确适用范围。该结论不等于修复已经提交，也不等于当前模型已通过第 15 项生产准入。
