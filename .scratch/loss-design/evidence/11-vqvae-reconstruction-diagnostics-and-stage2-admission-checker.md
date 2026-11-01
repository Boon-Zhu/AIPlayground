# 11：VQ-VAE 重建诊断与阶段 2 准入证据

状态：实现与双轴复核完成，最终修复 `9817071` 由 `3f6e67a` 合入。此处所有测试阈值、权重和样本仅为合成 fixture，不是生产参数；没有真实训练、标定、批量推理或缓存重提取。能力交付不代表当前模型已经准入阶段 2。

## 工具与冻结契约

已有 `scripts/verify_inference.py --vqvae-admission MANIFEST --vqvae-admission-sha256 SHA256 --out OUT` 验证根清单 SHA256 后消费阶段 1 准入清单，并输出 `OUT/vqvae_admission.json`；只在 `pass` 返回 0，`fail` 和 `insufficient_evidence` 均返回 1。缺失或不匹配的强制资产明确报错。这个路径独立于阶段 2 free 评价，不加载 Transformer、不生成视频，也不修改离散码缓存。

清单包含非空 `version`、`model`、`checkpoint`、`cache_manifest`、`protocol`、唯一 `clips`。权重、缓存版本、每个 GT、眨眼参照、缺失证据和离散码通过 `{path, sha256}` 绑定；缓存清单要求 `schema_version=vqvae-code-cache-v1`、非空 `version` 和 `extraction_version`、`checkpoint_sha256`，每片段包含 `ground_truth_sha256` 和 `codes_sha256`。检查还用当前 checkpoint 对 GT 编码并比较缓存内容；历史无 checkpoint 绑定缓存不能默认合法，工具不自动重提取。眨眼与缺失证据规则版本显式校验，眨眼源参照与当前 GT/evidence 重建结果核对。质量协议引用 SHA256 冻结的样本清单，沿用 10 的根级片段字段：`mouth_ranges`、`static_ranges`、对应证据及 `input_fingerprints`；实际 GT 与 evidence 指纹须与该条目匹配，条目直接交给质量评价。完整清单、协议、输入指纹、实现文件哈希、权重与缓存版本保留在输出中。

协议包含非空 `version`、`quality`、`blink`、`activity`、`anchors` 和必填的 `anchor_channel_weights`。`quality` 复用 10 的口型、静止与三能力覆盖协议，包括口型位置误差字段 `mouth_max_position_error`；该字段只在合成 fixture 中赋值，生产配置保持 null；`blink` 单独要求 `max_peak_error_frames`、`max_amplitude_error`、`max_closing_mae`、`max_recovery_mae`、`max_frame_mae` 和 `max_false_closure_frames`。`activity` 显式提供 spans、逐通道/跨度独立活动参照、floor、alpha、beta；`anchors` 显式提供网格、上限、显著性和去冗余设置；`anchor_channel_weights` 完整覆盖 51 个动作通道，按通道归约后显式加权。没有任何生产阈值默认值。其具体示例仅见测试中的 fixture，正式使用前必须以独立证据冻结所需协议及资产。

真实 `VQVAE` 以 `eval` 和 `no_grad` 从原始 GT 经过 Encoder、量化选择、码本和 Decoder；保存并恢复调用者各模块训练标志。报告包括 Encoder 潜变量 RMS、选择索引/距离、码本使用数量与选中向量、Decoder 码查表重解码一致性、逐 51 动作通道及功能组误差、活动状态分项和原时间锚点。commitment 放内部指标，CE 为未评价，均不纳入动作质量；不引入 latent auxiliary loss。单次重建和码使用情况不能证明码本容量不足。尾帧不能完整编码时明确报告证据不足，不把截尾当作完整源片段通过。

阶段 1 眨眼直接在源坐标检查每眼峰时、幅度、闭合、恢复及完整性，额外记录整段眼睑误差与假闭合；不采用阶段 2 的相邻事件中点宽匹配。三能力独立输出状态和覆盖，任何失败或不足均不准入；输出用于调查，不触发修订、解冻或重提取。

## 同步后最终检查

基线：ticket-11 merge `aba0e35`，包含 11 候选 `c0a15c9` 和 integration `173ab58`；本票随后适配统一 `closure_platform` 和口型位置阈值的必填契约。没有修改 12–19，没有真实训练、真实标定、磁盘评估、批量推理或缓存重提取。

- `OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 /home/boon_zhu/project/transformer_demo/.venv/bin/pytest tests/test_vqvae_admission.py tests/test_verify_inference.py tests/test_inference_evaluation.py tests/test_blink_references.py tests/test_build_blink_references.py tests/test_missing_evidence.py tests/test_key_state_anchors.py tests/test_activity_supervision.py -q`：**124 passed**。
- `/home/boon_zhu/project/transformer_demo/.venv/bin/ruff check src/inference/vqvae_admission.py src/inference/quality_evaluation.py scripts/verify_inference.py tests/test_vqvae_admission.py`：通过。
- `/home/boon_zhu/project/transformer_demo/.venv/bin/ruff format --check src/inference/vqvae_admission.py src/inference/quality_evaluation.py scripts/verify_inference.py tests/test_vqvae_admission.py`：4 files already formatted。
- `/home/boon_zhu/project/transformer_demo/.venv/bin/pyright --venvpath /home/boon_zhu/project/transformer_demo src/inference/vqvae_admission.py src/inference/quality_evaluation.py scripts/verify_inference.py tests/test_vqvae_admission.py`：0 errors / 0 warnings。

同一高层入口覆盖 pass/fail/insufficient、各能力独立失败、口型位置底线、阶段 1 原时间偏移、缺权重/参照/缓存版本、旧参照失效、未绑定 checkpoint 的缓存和自洽但内容不符的缓存。另验证根清单 SHA256、51 通道与 neutral 排除、码查表 Decoder 一致性，以及诊断前后模型参数与 EMA 不变、模块训练状态恢复。所有数值均为测试协议，不证明任何生产阈值或当前模型满足准入。
