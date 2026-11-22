# Ticket 13 / 14：阶段 2 监督接入验证

2026-11-20。**13、14 的接入代码与本轮 CPU fixture 验收完成；Ticket 15 未执行。** 结论是消费链、梯度和启动门的代码验证，不是共享模型的动作质量、真实训练收益或生产准入。

执行依据：[本轮协议](../../.scratch/loss-design/PROTOCOL-13-14-2026-11-20.md)。基线 `6d26cae`，所有本轮更改仍在本地，未提交、未合并；此前用户未提交工作保留。

## 语义与接入

Ticket 12 已采用 `blink-dense-original-time-v4`。13 的历史相对进度、目标跟随预测平移、独立阶段时长训练项由该候选的现行原时间语义取代，不能继续声称实现了这些旧公式。

- 新运行时核位于 `src/training/blink/`，从已冻结 v4 核、v2 源几何和 v3 窗口计划迁入；旧实验源码保持原字节。新核将张量放在预测设备，去掉训练内的预测拓扑诊断；源 GT 建参照仍在 CPU。**本轮只验证 CPU float32/float64**。
- 完整 GT 事件逐眼比较原时间真实幅度与相邻变化，覆盖闭合、可选保持及恢复；一般项覆盖所有可靠帧。GT 未知不能成为预测自报未知的入口。次数、匹配、方案 B 连续质量与结构仍属独立评价，不加入 backward；没有新增时长、峰值或次数 loss。
- 只有 `eyeBlinkLeft/Right` 移交 v4；其他通道继续阶段 2 的多跨度带方向变化、独立尺度、源级活动迟滞、功能组归约与有限锚点。`eyeSquint*`、`eyeWide*` 仍有一般动作梯度。`_neutral` 退出直接动作项，输出维数不变，阶段 1 commitment 未改。
- `Stage2Sources` 在完整片段上建立参照并按计划重排实际 Dataset 窗口；迟滞和锚点不逐窗重建，重叠事件/帧/pair 按源级覆盖归权。参照采用有限 LRU 缓存，`collate` 和底层音文/离散码裁窗沿用既有实现。
- `Stage2Objective` 消费实际 batch 的源身份、原始 GT、证据和有效范围；通过冻结 VQ Decoder 的 STE 路径把动作梯度传回 logits。**无效离散码在卷积解码前被隔离**，避免 padding logits 经卷积影响有效帧梯度。CE 独立保留，不用真值码解码替换 GT。
- `train_epoch` 与 `evaluate` 实际消费新目标、记录分项；验证先合并充分统计，再归约状态/通道/组/跨度，与 batch 切分无关。新多跨度动作项与旧整脸 velocity 配方互斥。

接入配置是 [`training=stage2_action`](../../configs/training/stage2_action.yaml)。生产权重、标定及准入文件仍留空并拒绝启动，fixture 中的数值不自动升格为正式训练参数。真实阶段 2 启动现在必须提供冻结 VQ 准入清单，重新执行现有准入检查，并绑定当前权重、实际 GT 和离散码缓存。Context 冻结清单继续生效。恢复模型前另比对全部 `vqvae.*` 参数和 buffer，阻止 resume 覆盖已准入权重。

## 验证证据

完整产物：[结果 JSON](../../outputs/code_checks/training/ticket13_14_validation_20261120/results.json)、[pytest 日志](../../outputs/code_checks/training/ticket13_14_validation_20261120/pytest.log)、[JUnit](../../outputs/code_checks/training/ticket13_14_validation_20261120/pytest.xml)、[资源记录](../../outputs/code_checks/training/ticket13_14_validation_20261120/resources.txt)。

| 验证边界 | 实际结果 |
|---|---|
| 迁入核 vs 冻结原核 | 25 例 × float32/float64，逐分项数值及预测梯度一致；另验源窗口 loss/散射梯度等价 |
| 高层事件边界 | `Stage2Objective` 覆盖准确、错时、缺眼、明确无、未知边界、全未知、窗口外错位、长闭合、未恢复；控制解码前向并保留真实 Decoder Jacobian |
| 源/窗口边界 | 原始 GT、源身份、有效帧/码、direct mask、变化证据被篡改时拒绝；超长支持删除相交窗口、全空计划拒绝、混源排除隔离源；未编码尾帧拒绝 |
| 梯度与开关 | 动作变化/锚点/眨眼/CE 单项与组合均通过；VQ 无参数梯度；无效码 logits 梯度为零；全未知动作项为零但 CE 保留 |
| 训练与验证 | 实际 `train_epoch/evaluate` 消费分项；batch size 1/3 的验证结果一致 |
| 完整启动 | 实际 `run(cfg)` 使用微型 VQ-VAE/Fusion Transformer 和文件级合成资产完成一轮，保存 checkpoint；VQ 39 个参数/buffer 与启动权重一致（精确数量以结果 JSON 为准） |
| 启动拒绝 | Context 冲突/疑点/资产漂移、码缓存漂移、缺 VQ 清单、未冻结分项权重均在优化器创建前拒绝；VQ fail/insufficient_evidence 均拒绝；篡改 VQ 的 resume 在加载/更新前拒绝 |
| 定向回归 | **309 passed**，其中本轮新增 **92** 项；pytest 18.25s，整个命令 wall 19.59s |
| 静态检查 | 12 个变更 Python 文件 Ruff/format 通过，Pyright **0 errors, 0 warnings**；`git diff --check` 通过 |
| 冻结保护 | 本轮前后核验 Ticket 12 绑定的 **287** 个历史/新冻结文件，全部 SHA256 一致；实际采用记录与配置也再次校验 |

完整入口保存的[源计划](../../outputs/code_checks/training/ticket13_14_validation_20261120/startup_fixture/stage2_source_plans.json)、[VQ fixture 准入报告](../../outputs/code_checks/training/ticket13_14_validation_20261120/startup_fixture/vqvae_admission.json)、[训练日志](../../outputs/code_checks/training/ticket13_14_validation_20261120/startup_fixture/train_transformer.log)已独立留存。它们采用明确的合成协议和微型随机模型，不能作为真实权重准入资产。其他临时 fixture 位于 pytest 管理目录，可由测试代码重建。

复现命令：

```bash
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 .venv/bin/python -m pytest \
  tests/test_stage2_blink.py tests/test_stage2_supervision.py \
  tests/test_train_transformer.py tests/test_losses.py tests/test_dataset.py \
  tests/test_activity_supervision.py tests/test_key_state_anchors.py \
  tests/test_context_admission.py tests/test_vqvae_admission.py \
  tests/test_loss_scale_calibration.py tests/test_blink_candidate_v4.py \
  tests/test_blink_candidate_v4_windows.py tests/test_blink_candidate_v4_penalty_b.py \
  -q --disable-warnings
```

默认新测试用 `tmp_path` 构造 `TEST ONLY` 候选准入文件，不依赖本机被忽略的历史 `outputs`。真实 Ticket 12 采用记录的读取/指纹复核另外记录在本轮结果中。

## 独立复核与修复记录

使用 `mattpocock-skills:code-review` 两路独立只读代理，主代理负责实现、运行与最终验收。审查代理未重复执行整套测试，测试数量来自保存日志。

- **Standards：0 项剩余阻断。** 初审指出默认测试依赖被忽略历史产物；已改为自包含 fixture，复审通过。保留一项非阻断建议：以后可把 `Stage2Sources` 上的目标函数装配进一步移到训练入口。Dataset 挂载已使用前向类型，避免运行时循环导入。
- **Spec：0 项剩余阻断。** 修复 resume 覆盖已准入 VQ 的绕过路径；补齐高层眨眼矩阵、超长/空计划、非整码源尾及完整 `run` 启动失败矩阵，复审确认两个发现均关闭。
- 开发中曾出现测试导入路径错误、Context fixture 缺少观察记录、超长支持 fixture 的预期窗口非空假设错误。均修正 fixture 后通过；没有为测试成功放宽候选阈值或修改冻结结果。

## D13 / D14 与剩余边界

[D13 初始检查](../../.scratch/loss-design/evidence/ticket13-14-start-2026-11-20.json)、[D14 重检查](../../.scratch/loss-design/evidence/ticket13-14-d14-2026-11-20.json)：Windows E: 可用 160,736,587,776 字节；不采用 WSL 虚拟磁盘总量。CPU 串行测试峰值 RSS **1,171,304 KiB（约 1.12 GiB）**，低于 2 GiB 内存预算，无 swap。

考虑保留的 pytest 会话及既有 checkpoint 回归，D14 在运行前把产物预算从 256 MiB 修正为 **2 GiB，另留 1 GiB 安全余量**。结束时按唯一 inode 计，三个保留会话实际分配约 **2.006 GiB**，比产物估计多约 5.9 MiB，仍在合计 3 GiB 预留内。已停止测试，没有为回收空间手工删除任何产物、数据或权重。

仍需明确：

1. 高层事件矩阵控制了解码器输出，不能证明模型会生成相应曲线；一轮微型模型测试也不能证明质量改善。
2. 非 3 倍数的源长度当前直接拒绝初始化；不悄悄截尾、虚构尾码或把不完整覆盖记作通过。
3. GPU/混合精度、真实数据性能、全量正式标定、生产参数与实际 VQ 基本能力尚未验收。候选 R2/Q5.3 仍保留原有暂定边界。
4. 真实连续 free 生成质量与受控训练收益留给后续；**本轮没有执行 Ticket 15 或 16**。
