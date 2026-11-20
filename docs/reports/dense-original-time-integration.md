# 阶段 1 全帧原时间监督替换

2026-11-11。用户在完成 [跨通道曲线对照](supervision-transfer-comparison.md) 后，明确授权将当前一般监督替换为「v3 误差公式，全帧位置监督」。本次已接入阶段 1 真实训练消费者与默认 CLI；仅完成代码、配置和验证，未启动真实训练。

## 当前行为

对原时间残差 `e = prediction - GT`，使用 `h(e) = relu(abs(e) - 1e-7)^2`，幅度尺度 1：

`total = mean_reliable_positions h(e) + 0.25 * mean_reliable_adjacent_pairs h(Δe) + 0.25 * commitment`。

51 个动作通道等权，包含双眼眨眼，排除 `_neutral`。位置项覆盖全部可靠帧，变化项只覆盖两端均可靠的相邻帧。插值、edge_copy、unknown、padding 和有效长度向下取整后舍弃的尾帧不提供直接位置或变化梯度；不跨证据缺口差分。先清除不可靠残差再计算，未知区域 NaN 不通过 `0 * NaN` 污染损失，可靠位置的非有限残差明确报错。

本次替换的是阶段 1 的一般动作监督；历史有限锚点、多跨度、标定尺度与活动/静态归约在新模式中关闭。早期规格中「只用有限锚点、不使用密集位置」的限制不再适用于这个经用户确认的新阶段 1 模式。阶段 2 的 CE/velocity、候选眨眼事件检测/匹配和既有准入门禁均未改动。

保留既有源滑窗采样和长度对齐，不引入眨眼候选的全源事件 `1/N` 覆盖归约。批内位置、相邻 pair 各用自己的有效数量作分母；验证通过分子/分母充分统计重新归约，避免变长和不同可靠证据比例造成 batch 切分漂移。commitment 保留量化器独立含义，验证按有效离散码数归约。日志中的实际监督 pair 与 loss 使用相同可靠掩码；插值等证据数量仍作为输入统计单独记录。

## 消费入口与历史复现

- 新生产模块：[dense_original_time.py](../../src/training/dense_original_time.py)；训练/验证共用 [train_vqvae.py](../../src/training/train_vqvae.py) 的分派入口。
- `python -m src.training.train_vqvae` 现在读取 [stage1_v3.yaml](../../configs/stage1_v3.yaml)，选择 [dense_v3.yaml](../../configs/training/dense_v3.yaml)。仍保留默认合成数据、原设备和资源配置，不会因替换监督而自动选择真实全量数据。
- 真实数据使用 [loss_dense_v3.yaml](../../configs/training/loss_dense_v3.yaml) 与原 `data=loss_round1`，新 checkpoint/output 目录、`resume=null`，紧凑保存契约不变。
- 历史 `config.yaml`、`training/default.yaml`、`loss_round1.yaml`、`loss_round2.yaml`、`losses.py` 及已冻结实验依赖保持原字节。显式 `training=default/loss_round1/loss_round2` 仍选择原监督；程序调用传入历史配置也保持原逻辑。原紧凑实验要求配置、代码和数据指纹全部相同，历史续跑必须恢复相应历史源码，而不能绕过指纹检查。

仅检查实际解析配置、不会训练的命令：

```bash
.venv/bin/python -m src.training.train_vqvae --cfg job
.venv/bin/python -m src.training.train_vqvae training=loss_dense_v3 data=loss_round1 --cfg job
.venv/bin/python -m src.training.train_vqvae training=loss_round2 data=loss_round1 --cfg job
```

将来获准启动真实实验时的完整入口如下，本次没有执行：

```bash
.venv/bin/python -m src.training.train_vqvae \
  training=loss_dense_v3 data=loss_round1 \
  hydra.run.dir=outputs/loss_dense_v3_20261111_hydra
```

不要用旧 round2 的 checkpoint/output 目录替代新目录，也不要把旧检查点当作新监督的同实验 resume。

## 数据范围与续跑

关闭数值标定不能关闭数据准入。新 [stage1_data_scope.py](../../src/training/stage1_data_scope.py) 独立校验配置给定的 split/scope SHA256、schema/admission 身份、train admitted IDs、重复和跨划分片段、实际文件存在性。校验失败明确停止，绝不退回随机 split。

真实 recipe 绑定原 `data/loss_round1_20261107`：train 21,741、val 2,826、test 0，train 与原标定 admitted 清单完全一致。仍通过 Dataset 读取逐帧证据、执行长缺失隔离；未因删除数值标定而放宽历史准入范围。已准入训练源发生隔离时依然拒绝静默缩减并输出隔离记录。原数据配置保留插值端点权重只为兼容 Dataset 的证据构造；新 loss 不消费该权重，实际 pair 资格严格为两端可靠。

普通与紧凑 checkpoint 都不能跨 loss 续跑。普通路径在加载模型/优化器状态之前检查新监督合同，绑定公式版本、全部动作通道、epsilon、幅度尺度、位置/变化/commitment 权重和可靠证据归约。旧→新、新→旧或新参数变化均拒绝；旧→旧保持历史行为。紧凑模式还保留已有全配置/代码/资产指纹检查。

## 验证边界

已覆盖实际 Hydra 默认/历史覆盖、固定 split 与 admitted 身份、未加载数值标定时可靠证据消费、51 通道/neutral 梯度、缺证据与 NaN、精确 GT 固定点、验证充分统计、resume 合同，以及真实 VQ-VAE CPU 单次前后向且不更新 EMA 的检查。独立核对由另一子代理在独立测试文件中执行。

实现侧检查：新增集成测试与有效长度、旧 loss、缺失证据回归合计 **32 passed**；旧阶段 1 数据构建/配置/验证路径的定向回归 **8 passed，31 deselected**。修改的 Python 文件通过 Ruff、格式检查和 Pyright；文档相对链接与 `git diff --check` 通过。未运行全库大检查点测试。独立检查文件为 [test_dense_v3_review.py](../../tests/test_dense_v3_review.py)，最终验收由主代理汇总。

主代理已实际执行默认入口及 `training=loss_dense_v3 data=loss_round1` 的 `--cfg job --resolve`，两者均正常退出；默认合成样本数覆盖为 2 后，经实际 `build_data` 得到 train/val=1/1。真实 scope 独立解析得到 train/val=21,741/2,826，旧 round2 检测为历史监督路径，新真实 recipe 保持 `resume=null` 和独立目录。这些是无训练的数据/配置消费检查。

本轮只证明消费者按确定公式执行，并保留必要的证据和恢复约束；不新增真实模型训练效果结论，不把原眨眼 v3 冻结失败改写成通过。
