# 阶段 2 准备与准入重构记录

本次重构覆盖训练启动前的数据准备和准入检查。对照基点为 `22a6501875d0aacc505ac4b0782fe2c28c0d829e`。需求与验收条件见 [Issue #8](https://github.com/Boon-Zhu/AIPlayground/issues/8)。动作、眨眼和离散码监督的公式与历史验证范围见 [Ticket 13/14 接入记录](stage2-supervision-integration-validation.md)。

## 如何定位准备失败

训练入口设置随机种子后调用 `prepare_stage2(cfg)`，取得全部准备结果才创建训练模型和优化器。冻结 VQ 重算会实例化 VQ-VAE；保持它早于训练模型，保留了重构前二者的初始化顺序。其他需要同等完整检查的调用者可以从返回值读取 `report`，或从 `Stage2PreparationError.report` 读取失败反馈。数据检查脚本如果只需原有的三组 Dataset，仍可调用 `build_data(cfg)`。完整准备使用本次配置与资产重新执行。[准备模块](../../src/training/stage2_preparation.py) · [训练入口](../../src/training/train_transformer.py)

按 `report.steps` 中的步骤名查看 `status`。`failed` 的 `detail` 含底层错误，`assets` 提供相关路径；`blocked` 的 `blocked_by` 列出缺少的直接前置步骤，可沿依赖找到根因。`passed` 表示实际执行通过，`coverage` 记录检查范围。`skipped` 表示当前模式未要求该步骤。只有整体验证通过，模块才返回可交给训练的 Dataset。

若 `data.synthetic.enabled` 无法解析为布尔值，先看 `data_mode` 的失败原因。独立的 `action_mode` 仍记录自己的检查结果；真实与合成数据路径、最终训练窗口和证据步骤均标为受阻，并将 `blocked_by` 指向 `data_mode`。

例如本次冻结 Context 清单与划分不匹配，同时缺少冻结 VQ 清单时，可以在同一次调用中读到两个原因。Dataset 和源监督缺少可信的片段划分。缓存绑定还缺少可信的 VQ 清单。在排除这些原因后，才可能发现某片段的实际离散码与缓存清单指纹不符。

启用动作监督时，`supervision_settings`、`supervision_calibration` 和 `supervision_blink` 分别核验监督配置、训练尺度标定与眨眼候选。标定通过后检查活动参照。活动参照、监督设置与眨眼候选齐备后，`supervision_assets` 才能组装各划分共用的资产。若标定与候选文件同时损坏，两处错误均可定位。若连动作监督模式都无法解析，`action_mode` 会记录配置错误，正式数据路径仍继续执行独立的 Context、VQ 检查。

各划分的 `supervision.train`、`supervision.val`、`supervision.test` 分别依赖共用资产和自己的 Dataset。`train_windows` 只检查训练划分最终是否有可用窗口。例如训练样本全部隔离且验证集证据文件损坏时，反馈会同时包含这两个原因。冻结 Context 输入的 `requested_input_count`、`checked_inputs`、`verified_inputs` 分别给出清单范围、实际检查的路径和指纹通过的路径。[Context 准入](../../src/training/context_admission.py)

核对片段范围时，分别查看 Context 准入的 ID、各 Dataset 中隔离的 ID、实际绑定缓存的 ID 和最终窗口数。长缺失隔离会移除训练窗口，但该片段仍需验证 GT 与离散码。全部源计划完成后，Dataset 才一起绑定窗口与监督。证据文件在本次运行的 `training.output_dir` 下，包括冻结 VQ 重算报告 `stage2_vq_preflight/vqvae_admission.json`、长缺失隔离报告 `missing_evidence_transformer.json` 及启用动作监督时的 `stage2_source_plans.json`。查看本次步骤反馈确认哪些文件实际生成。

## 训练与诊断的调用边界

| 调用方式 | 检查范围 |
|---|---|
| 正式数据训练 | Context、冻结 VQ 和实际 GT／离散码缓存绑定适用于动作监督和历史 CE／速度一致性损失两种配置。动作监督还需建立源参照、窗口计划和监督绑定。 |
| `build_test_dataset=false` | Context 仍核对冻结划分以及各划分准入片段的摘要与 provenance。只为 train、val 构造 Dataset 和核对实际 GT／离散码缓存。历史实验脚本 `run_vqvae_round1.py` 经 `run(cfg)` 使用此路径。 |
| 合成数据 | 普通训练通过样本索引划分 train、val、test；动作监督需要含源证据的文件 fixture 或正式数据。 |
| 恢复训练 | 正式数据启动通过后，恢复代码另行比对 checkpoint 中全部 `vqvae.*` 参数与 buffer，通过后才加载模型状态。紧凑实验仍在恢复时物化冻结编码器并恢复随机数状态。 |
| 普通诊断 | 9 份脚本直接实例化 `MultimodalDataset`。其中 `investigate_vqvae.dataset_for` 还供离散码可预测性对照、梯度审计复用。它们通过 `dataset.windows` 和样本字段切片，无需配置训练准入清单。 |

## 验证范围

2026-11-24，16 个相关测试文件一次联合运行，**333 passed in 20.36s**，其中本轮新增 10 项。覆盖实际训练入口的优化器创建前阻断与 resume VQ 绑定、多个独立故障、修复前置条件后的缓存漂移、已隔离片段的缓存范围及普通 Dataset。8 个变更 Python 文件通过 `ruff check` 和 `ruff format --check`。[pytest 日志](../../outputs/code_checks/stage2-preparation/issue8-mode-20261124-soteKD0Y/pytest.log) · [Ruff 日志](../../outputs/code_checks/stage2-preparation/issue8-mode-20261124-soteKD0Y/ruff.log)

初次独立审查定位了四个可复现的遗漏，涉及动作监督配置非法时遮蔽了独立故障，标定和眨眼候选故障无法同时定位，验证划分失败使空训练集漏报，以及 Context 指纹漂移后缺少实际扫描范围。四个用例均先在修复前重现，再纳入联合回归。后续复审另发现数据模式未知时，反馈遗漏了两条数据路径共用的窗口与证据步骤，已通过实际训练入口验证这些步骤均标明阻因，冻结 VQ 检查、两个 Dataset 构造和优化器创建均未执行。[数据模式定向回归](../../outputs/code_checks/stage2-preparation/issue8-mode-20261124-soteKD0Y/targeted.log) · [依赖故障复现](../../outputs/code_checks/stage2-preparation/issue8-review-20261124-nKE2XL2x/before.log) · [指纹覆盖复现](../../outputs/code_checks/stage2-preparation/issue8-review-20261124-nKE2XL2x/coverage-before.log)

以同一份磁盘 fixture、配置、冻结 VQ checkpoint 和固定 logits 对照基点与工作树。train、val、test 分别产生 3、1、1 个窗口，源 ID 和计划逐项相同。每个划分比较 8 个 batch 张量、7 个源张量、11 个损失分量及其对 logits 的 11 个梯度、7 个充分统计张量，共 132 个张量，逐字节相同。汇总窗口、源绑定与张量摘要后的两份 JSON 的 SHA-256 同为 `705e94e75a295128e20b00c42879a50d41a25369b014a2a8bd52dd5d0a969603`。[差分日志](../../outputs/code_checks/stage2-preparation/issue8-mode-20261124-soteKD0Y/differential.log)

另以 60 帧、95 帧片段 fixture 在基点与工作树上实际运行 `investigate_vqvae.dataset_for → first_samples → multimodal_collate`。两侧均产生窗口 `[(0, 0), (1, 0), (1, 3)]`，两个首窗的有效帧为 60、90，有效码为 20、30。按字段名排序汇总 batch 张量和非张量内容的 SHA-256 均为 `37f358620fb16daa30fa9a2642b94dc62dce91cc042d9f5dfc4668d3b0908e98`。[诊断调用实现](../../scripts/investigate_vqvae.py)

在仓库根目录可复运行联合测试。

```bash
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 HF_HUB_OFFLINE=1 .venv/bin/python -m pytest -q --disable-warnings \
  tests/test_stage2_preparation.py tests/test_stage2_supervision.py tests/test_stage2_blink.py \
  tests/test_train_transformer.py tests/test_losses.py tests/test_dataset.py \
  tests/test_activity_supervision.py tests/test_key_state_anchors.py \
  tests/test_context_admission.py tests/test_vqvae_admission.py tests/test_loss_scale_calibration.py \
  tests/test_blink_candidate_v4.py tests/test_blink_candidate_v4_windows.py \
  tests/test_blink_candidate_v4_penalty_b.py tests/test_missing_evidence.py tests/test_vqvae_experiment.py
```

以上对照使用本地 CPU 与测试资产。真实资产准入、GPU／混合精度和长训练质量仍需各自的验收。
