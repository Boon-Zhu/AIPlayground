# 独立 review 修复证据（TEST ONLY）

范围：Spec 1–5 与 Standards 三项；评审原文保留。基于 review-fixes worktree，未运行真实数据、真实训练、真实标定、磁盘评估或批量推理，生产参数未标定。

1. 启用阶段 1 标定时，build_data 先校验资产，直接使用冻结 train 的 admitted 列表及冻结 val，test、pending、excluded 和目录内其他文件不进入 train/val；admitted 再被长缺失隔离时拒绝启动。合成 fixture 包含无关文件及 pending/excluded/val/test。
2. 阶段 2 非 synthetic build_data 强制 Context 准入；冻结资产按 clip 记录 observation 的摘要路径，核对 Dataset 实际摘要和 provenance 的路径、冻结指纹与自一致性；改路径或关闭门禁失败。synthetic 入口保留。
3. blink-source-reference-v2 记录规范 float32 GT 和证据状态指纹，sidecar 记录实际 GT 和 evidence 文件字节摘要，并对来源、规则及 schema 计算内容指纹；生成时验证来源，消费时验证实际文件；窗口映射和纯评价拒绝来源不一致，旧 schema 拒绝且不自动重建。高层推理 fixture 将 GT 改为同长度新事件，拒绝旧参照；修改 evidence 也拒绝。
4. QualityProtocol 新增 `mouth_max_position_error`，生产配置 null；每个口型通道单独计算适用帧平均位置误差并取最大，与变化误差共同构成底线。合成 fixture 固定偏移但变化一致仍失败，不修改训练 loss。
5. 同一闭合事件中分离并列最大值选择最早实际最大值所在的连续容差平台，再取该平台中点；真值检测和预测原时间评价共用实现。
6. 原推理 API 的 30 秒上限与模型位置上限仍适用：超限明确失败，不能报告完整长片段质量或暗示完成跨块续接。未新增续接接口，也未验证更长片段。

Standards：训练/验证共用 loss 调用参数；两阶段 Dataset 共用眨眼参照加载与窗口映射；文本、标定、Context 和验收复用文件及 canonical JSON SHA256，序列化仍为 UTF-8、ensure_ascii=False、键排序、紧凑分隔符，保持原 digest 字节契约。

验证：仅 TEST ONLY 合成 fixture / CPU。`PYTHONDONTWRITEBYTECODE=1 /home/boon_zhu/project/transformer_demo/.venv/bin/pytest -q -p no:cacheprovider tests/test_blink_references.py tests/test_build_blink_references.py tests/test_verify_inference.py tests/test_train_transformer.py tests/test_train_vqvae.py tests/test_context_admission.py tests/test_loss_scale_calibration.py tests/test_dataset.py tests/test_activity_supervision.py tests/test_key_state_anchors.py tests/test_losses.py tests/test_loss_ranking.py`：213 passed。作用范围内 Ruff check、format --check 和 Pyright 通过；没有实测生产质量结论。

兼容性：旧 Context 冻结清单缺少逐 clip 摘要路径时不再允许真实阶段 2；旧 blink sidecar 因 v2 不兼容而拒绝，需要在获授权后重新产出。各测试中的数值仅为 fixture，不是生产推荐值。

Standards 复核追加：blink GT/evidence 文件摘要复用 `file_sha256`，保持 SHA256 文件字节契约；序列和状态的内存字节摘要保持原实现。`ruff check src/data/blink_references.py` 通过；`PYTHONDONTWRITEBYTECODE=1 /home/boon_zhu/project/transformer_demo/.venv/bin/pytest -q -p no:cacheprovider tests/test_blink_references.py tests/test_build_blink_references.py tests/test_verify_inference.py`：59 passed。

## Spec 定向复核新增 P1：标定范围不一致的隔离审计

合成 fixture 先按实际含 3 帧插值区间 `[2,5)` 的 evidence 构建并冻结自洽标定资产，再以 `long_gap_frames=2` 启动阶段 1。`build_data` 仍因 admitted train 与隔离后范围不一致失败；结构化异常携带本轮 train/val 隔离记录，`run` 原子写 `missing_evidence_vqvae.json` 后重新抛错。高层测试预先放置旧报告，核对其被本轮报告覆盖，内容包含 clip ID、原因、规则版本、阈值及区间；确认没有最终 checkpoint。fixture 参数仅供测试。

- TDD 红灯：`tests/test_train_vqvae.py -k calibrated_long_gap_failure` 原先因旧报告未被覆盖而失败；修复后该测试和原有未标定长缺失失败测试均通过。
- `PYTHONDONTWRITEBYTECODE=1 /home/boon_zhu/project/transformer_demo/.venv/bin/pytest -q -p no:cacheprovider tests/test_train_vqvae.py tests/test_loss_scale_calibration.py tests/test_activity_supervision.py tests/test_dataset.py`：101 passed。
- `ruff check`、`ruff format --check` 和 `pyright` 对 `src/training/train_vqvae.py tests/test_train_vqvae.py` 均通过；`git diff --check` 通过。未使用真实数据、真实标定或真实训练。
