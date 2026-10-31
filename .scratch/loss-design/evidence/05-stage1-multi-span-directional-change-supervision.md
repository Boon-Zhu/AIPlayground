# 05 验收证据：阶段 1 多跨度带方向变化监督

日期：2026-10-31

状态：实现、定向修复、增量复核与 integration 合并均已完成（2026-10-31）。

## 交付边界

本票在既有阶段 1 `vqvae_loss` 高层调用边界增加互斥动态目标选择：

- `adjacent_velocity` 保留旧版相邻帧 velocity；相邻模式继续使用既有 L1 和
  `loss_weights.velocity`，不会同时取得多跨度项梯度。
- `multi_span_directional_change` 比较同通道、同跨度、同时间轴上的预测增量与真值
  增量，差值的符号保留方向和幅度，不除以跨度形成速率。
- 每个通道在各跨度内先按固定 `channel×span` 参照尺度归一化并归约；随后显式应用
  `span_weights`，禁止把不同跨度的 pair 混在一起求平均。
- L1 是本票主候选；Huber 仅通过显式 `change_penalty=huber`、正
  `change_huber_delta` 开启。未增加平方 L2 目标。
- `_neutral` 在所有动态分项中排除。窗口 padding、`edge_copy`、`unknown` 和无效
  pair 通过 02 的 `valid_frames` / `change_endpoint_weights` 零权；内部插值端点使用
  配置提供的有限非零权重。
- 标定资产必须启用并通过 04 的 train split、来源指纹、精确跨度集合、分位数及
  有限正尺度校验。训练入口在正式训练前失败，不静默跳过缺失资产。
- 某跨度超过当前窗口长度或没有正权 pair 时只跳过该跨度；仍可计算的短跨度继续
  贡献。缺失标定资产、资产缺跨度、零/非有限尺度和非法罚款配置明确失败。
- checkpoint 同时记录标定资产指纹、覆盖、分位数，以及阶段 1 动态目标、罚款、
  跨度和跨度权重。训练日志和验证指标分别保留 `multi_span_change` 与每个可用
  `change_span_<k>`。

## 实现产物

| 文件 | 作用 |
|---|---|
| `configs/training/default.yaml` | 默认保留旧 velocity；新增多跨度权重、目标、罚款和跨度权重占位，生产值保持未标定 |
| `src/training/loss_scale_calibration.py` | 训练消费前逐一校验所有已配置跨度的通道尺度，而非只校验 span=1 |
| `src/training/losses.py` | 相邻与多跨度互斥目标、带方向原增量、逐跨度归约、Huber 对照、固定尺度与证据掩码 |
| `src/training/train_vqvae.py` | Hydra 配置校验、既有训练/验证入口传参、分项日志与 checkpoint 审计 |
| `tests/test_loss_scale_calibration.py` | 手算数值、方向、跨度边界、Huber、掩码、梯度和 Dataset 到 loss 证据链 |
| `tests/test_train_vqvae.py` | 真实阶段 1 `run()` 联合消费标定资产、多跨度配置和 02 逐帧证据 |

## 手算 fixture 与预期

所有跨度、权重、分位数、尺度和 Huber delta 均明确为 `TEST ONLY`，不是生产冻结值。

| Fixture | 预期 | 实际 |
|---|---|---|
| 单动作通道，跨度 `1/2/4`，权重 `0.2/0.3/0.5`，各跨度先归约 | 原始带方向误差组合为 `0.18`，除以 51 个动作通道 | 通过 |
| 窗口长度 3、配置跨度 `1/2/4` | span=1/2 分别贡献，span=4 无 pair 而跳过，不把已存在的短跨度清零 | 通过 |
| 归一化误差 `4/8`，Huber delta=1，跨度权重 `0.25/0.75` | `(0.25×3.5 + 0.75×7.5)/51 = 6.5/51` | 通过 |
| 预测增量与真值增量方向相反 | 误差为两增量差的绝对值，结果 `0.4/51`，不会把同幅反向变化判为零 | 通过 |
| 边缘复制、窗口 padding、未知证据和 `_neutral` 非零预测 | 对应 pair 与通道无 loss、无梯度；其余动作梯度有限 | 通过 |
| 真实 Dataset 证据 `reliable/interpolated/reliable/edge_copy/unknown`，权重 `1/0.4/1/0/0` | 插值端点组成 pair；span=1 为 `0.25`，span=2 为 `0.5`，组合 `0.4375/51`；无效区和 `_neutral` 梯度为零 | 通过 |
| 缺失资产、未知资产跨度、零或 NaN 尺度、空 pair | 缺失/非法配置明确失败；合法空 pair 返回有限零，不广播到其他分量 | 通过 |
| 旧相邻 velocity | 默认模式仍使用原 L1 velocity；多跨度模式显式返回 `velocity=0` | 通过 |

## TDD 红绿证据

恢复时先核对 WIP `136462f` 与 integration `a533f80` 的合并提交 `17a6106`，六个 WIP
文件的树内容与快照一致。恢复前直接 targeted 测试为 `47 passed`，仅作为重新建立
基线的观察，不作为最终验收证据。

本轮新增行为用例观察到以下有效红灯：

1. 配置跨度 `1/4`、窗口仅有 3 帧时，初版在 `target.shape[1] <= max(spans)`
   处提前返回，正确可算的 span=1 也得到 0；期望 `0.25×0.1/51`，实际 `0.0`。
2. 移除全局提前返回后，循环按跨度分别跳过无 pair 的长跨度，短跨度结果与手算一致。
3. 新增真实 `BlendshapeDataset → blendshape_collate → vqvae_loss` 证据链用例；
   实现已消费 04 资产与 02 端点权重，测试固定 `0.4375/51` 及零梯度边界。

## 已执行检查

最终 targeted 测试：

```bash
/home/boon_zhu/project/transformer_demo/.venv/bin/pytest \
  tests/test_loss_scale_calibration.py \
  tests/test_train_vqvae.py \
  tests/test_losses.py \
  tests/test_missing_evidence.py \
  tests/test_dataset.py -q
```

结果：最终 `94 passed`。这是 05 完成记录采用的 targeted 结果；此前
`83 passed` 只代表修复前实现。

静态检查：

```bash
/home/boon_zhu/project/transformer_demo/.venv/bin/ruff check \
  src/training/loss_scale_calibration.py \
  src/training/losses.py \
  src/training/train_vqvae.py \
  tests/test_loss_scale_calibration.py \
  tests/test_train_vqvae.py

/home/boon_zhu/project/transformer_demo/.venv/bin/ruff format --check \
  <同一 Python 文件集>

/home/boon_zhu/project/transformer_demo/.venv/bin/pyright \
  <同一 Python 文件集>
```

结果：Ruff check 通过；5 个 Python 文件已格式化；Pyright
`0 errors, 0 warnings, 0 informations`；`git diff --check` 通过。

## Merger review

merger 对 `f4759ad..62002b4` 复核了原始带方向增量、多跨度独立归约、02 实际证据
消费、04 标定资产消费、长跨度空 pair 不影响短跨度，以及新旧 velocity 互斥边界。
在 `62002b4` 候选树上重新执行上述 targeted 测试，结果为 `83 passed in 5.53s`；
`git diff --check` 通过。Ruff/format 与 Pyright 结果沿用 worker 的最终执行记录，
merger 本轮未重复运行静态检查。复核无阻断问题，`integration` 已从 `1cba487`
快进到 `62002b4`。

## Follow-up diagnosis（历史）

后续定向检查用真实 `training config → build_data → blendshape_collate → vqvae_loss`
路径复现了两个缺口：

1. `[1, 3]` 在资产校验、loss 校验和训练配置解析中均被接受；`[1.0, 2.0]`
   会被 `int(...)` 截断成 `[1, 2]`。这与规格要求的 `d, 2d, 4d, ...` 不符。
2. 当 `data.missing_evidence.enabled=false` 且 sidecar 首帧为 `edge_copy` 时，
   Dataset/collate 仍输出 `evidence_status=2`、`direct_frame_mask=true`、
   `change_endpoint_weights=1.0`。多跨度 loss 对该端点产生非零 loss 和梯度；
   把该端点权重改为零时 loss/梯度均为零。默认配置因 `missing_evidence.enabled=true`
   不受影响，但新目标缺少显式关闭时的 fail-closed guard。

因此原 `83 passed` 和初次 merger review 不再足以登记 05 完成。

## Final follow-up resolution

修复提交为 `82e2ab6`，分支为
`feature/loss-design-05@e9934de01181ff182bcc64b8e73eec28f3cc5b82`，
integration 合并提交为 `85012f0fb844c1172d49589ff5b92c772dc69182`。

- span 校验已统一为原生正整数和 `d, 2d, 4d, ...`；`[1, 3]`、float 与浮点
  weight key 均失败，`d=2` 的 `[2, 4, 8]` 已在资产与训练链通过。
- shared span weights 与跨度一一对应，使用同一规范整数键校验。
- 多跨度入口要求 missing evidence 启用及插值端点参数显式配置；证据关闭时在
  Dataset/loss 生产链之前 fail closed。
- 长跨度无 pair 时仍保留短跨度贡献，新旧 velocity 保持互斥。

最终 targeted 为 `94 passed`；针对两项退回缺口的增量复核为 `12 passed`。
Ruff/format 通过，Pyright `0 errors`。先前 WIP `136462f` 与初次 `62002b4`
状态已被最终结果取代。

## 失败边界与未执行项

- 所有跨度、跨度权重、目标权重、尺度下限和 Huber delta 都是合成 fixture；
  默认生产配置中的多跨度权重仍为 `null`，没有参数被升级为冻结值。
- 未执行真实训练集尺度标定、阶段 1 正式训练、超参数搜索、批量重提取、真实权重
  推理或人工视觉实验；本票不声称真实训练收益。
- 未进行 06 的活动迟滞/功能组、07 的位置锚点、09–19 的后续工作，也未触发磁盘门。
- `adjacent_velocity` 与 `multi_span_directional_change` 当前互斥；组合消融、活动/
  静止差异聚合和最终参数选择留给冻结实验协议及后续票。
