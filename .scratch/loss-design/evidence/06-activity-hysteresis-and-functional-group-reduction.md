# 06 验收证据：活动迟滞与功能组归约

状态：实现完成，待主代理复核。所有数值和生成数据均为 TEST ONLY。

## 消费链与边界

`training.loss_calibration` 复用 04 资产既有的 train split、指纹、来源、覆盖和跨度校验。`activity_supervision` 显式启用时，从同一资产的 `activity_reference` 独立统计读取指定分位数，要求独立活动下限非空，逐通道逐跨度读取；活动下限不使用端点变化尺度下限。资产跨度不匹配、下限缺失、分位数/通道缺失或无效值失败。生产配置活动开关为 false，分位数、alpha、beta、状态权和组权均为 null。

阶段 1 Dataset 在加载每个源片段时计算一次各跨度 GT 闭区间范围与逐通道迟滞状态，再按窗口裁切；短窗口 padding 对应 pair 为未定且通过现有端点证据权重排除。每片段初态独立，带内初态为未定；预测不参与状态生成。合成 Dataset 也按样本独立构建。collate 只接受一致跨度的完整状态批次。

多跨度 loss 按固定端点尺度计算归一化误差，对每通道的未定、静止、活动分别以有效 pair 权重求均值；未定固定为基础权重 1，静止和活动使用显式权重，按非空状态权重之和组合。零权或空状态跳过；无有效通道的组跳过。随后功能组内有效通道均值、显式组权求和，再按跨度权重求和。阶段 1 保留眨眼通道；阶段 2 的分组接口仅排除左右 eyeBlink，保留 eyeSquint/eyeWide；没有接入阶段 2 训练。

训练阶段每批进行上述归约。验证阶段逐跨度累加所有 batch 的状态×通道误差分子和 pair 权重分母，再统一做状态、通道、组和跨度归约；`loss_multi_span_change`、各 `loss_change_span_*` 及总 loss 中该分量使用全验证集口径。其他既有损失和指标维持原有样本数平均口径。checkpoint 记录资产指纹、活动分位数、门限比例、下限和组/状态权重。

## 可手算 fixture

- `GT=[0,1,0]`，跨度 2：端点相同但闭区间范围为 1，超过合成高门限而判活动。
- `GT=[0,1,0.6,0.6,0.6]`，跨度 1、`L=0.2/H=0.8`：状态 `[活动,活动,静止,静止]`，从第 1 帧裁窗仍继承活动。初始带内另测为未定。
- 阶段 2：眼睑组未知误差 2、活动误差 6，权重 1:3 得 5；口颌组静止误差 4、活动误差 8 得 7；组权 1 和 2 得 19。左右 blink 梯度为零，空 pair 返回零且梯度为零；未知状态权重固定 1，梯度为 0.25/0.75。
- 验证集由 3 个合成源片段构造，batch size 1 与 3 的活动损失及总损失一致。端到端 fixture 构建合成 04 资产并以 CPU 运行一次最小阶段 1 训练/验证，检查资产指纹、独立活动下限和非零验证变化项；不代表真实训练收益。

## 已执行检查

```bash
/home/boon_zhu/project/transformer_demo/.venv/bin/pytest \
  tests/test_activity_supervision.py tests/test_train_vqvae.py tests/test_dataset.py \
  tests/test_losses.py tests/test_loss_scale_calibration.py tests/test_missing_evidence.py -q
```

结果：111 passed。

对 `src/data/activity_references.py`、`src/data/dataset.py`、`src/training/activity_supervision.py`、`src/training/losses.py`、`src/training/train_vqvae.py`、`tests/test_activity_supervision.py` 执行 Ruff check、Ruff format check 和 Pyright，结果分别为通过、通过、0 errors。Pyright 使用临时 `.venv` 指向主仓库环境。

未执行真实训练、真实标定、参数搜索、批量推理或磁盘评估；未设定生产活动参数。已有 04 资产若为 partial evidence，仍受既有显式允许策略约束。

## Merger 阻塞修复（合成数据）

先读取 02 源帧证据。只有闭区间所有帧均为 RELIABLE 才用范围更新迟滞；任何 UNKNOWN、EDGE_COPY 或 INTERPOLATED 使该区间为未定并清除先前状态，直到完整可靠区间越过门限重新确定。插值不等同可靠 GT，仍按 02 的显式有限端点权重参加基础变化；未知和复制端点保持零权。跨缺失的可靠端点仍保留净变化 pair，不使用区间填充值构造标签。

真实 Dataset fixture 对同一可靠序列分别将无证据填充值设为 0 和 100，覆盖三种缺失状态、跨度 1/2 和重叠窗口，状态逐项一致；缺失后的可靠带内区间未定。span=2 跨缺失可靠端点的 loss 为 0.5、端点梯度非零。状态权和五个功能组权现在必须全部有限且严格为正，在训练配置入口、训练归约和验证归约共同校验；全零组、有效组零权和静止零权均失败。未定状态保持固定基础权重 1。

新增 fixture 在修复前复现四项失败；修复后通过。以上阈值与权重仅是 TEST ONLY，未设生产值。
