# 第二轮 VQ-VAE 训练前检查与硬件评估

2026-11-30 制定准入清单，2026-12-08 完成本机测试。范围是阶段 1 在冻结真实数据上从头训练全帧原时间监督的 VQ-VAE。**RTX 5070 Ti Laptop 已通过数值回放、异常停机演练和两轮训练后恢复。可以在同机、同配置及同等监控条件下安排阶段 1 长训。** 本次按预算停在恢复后的第一个更新，最新持久检查点在第 2 轮末。下文清单的状态列保留 11 月 30 日评估，最新实测见本节。

## 2026-12-08 本机测试结果

本机使用干净的训练源码 `develop@59bd0057917ec5b4157160646e1ada43189ac221`、Torch 2.13.0+cu130、RTX 5070 Ti Laptop 12 GB。训练组合为 `training=loss_dense_v3 data=loss_round1`，保持 batch 32、4 个训练 workers、FP32、100 轮学习率日程。输入重新计算得到与 11 月 30 日相同的 73,701 项聚合指纹。提交 `59bd005` 优化历史活动归约，本轮全帧原时间损失走独立计算路径。本次轮时可用于安排此配置的训练，不能据此量化该提交给旧目标带来的加速。

| 准入项 | 本机观测与判定 |
|---|---|
| 故障回放与无更新预检 | 用历史 epoch 70 权重回放同一 72 帧坏片段，旧路径未加权 commitment 为 2,376,793,856，按有效长度裁剪为 0.192255。与 16、62 帧真片混批后，各段有效区重建与单独裁剪逐位一致，修改被丢弃的帧不影响输出，尾部输入梯度为零。新模型在真实 train/val 各 32 个窗口上总损失为 0.200717/0.202477，梯度范数 0.055476/0.055270，均有限。两个模型各自的参数和 EMA 指纹前后一致。含建集与查指纹用时 23.84 秒。[逐项结果](../../outputs/code_checks/vqvae/dense_readiness_20261208/no_update/result.json) |
| 异常停机 | 回放历史 70 轮验证日志，预设的应急线首次在第 36 轮命中。有限尖峰和心跳超时分别触发停机，每次都用一个隔离的主进程和四个子进程验证，退出后组内均无残留。真实短跑从首批起检查非有限值、加权 commitment ≥10 或总损失 ≥100，外部监控观察进程组、心跳、内存压力和 OOM。这两个数是本次防止失控的应急线，动作质量须另行验收。以同一外部监控注入 125 秒的过期心跳后，也实际触发 STOP 并回收全部子进程。[演练记录](../../outputs/runs/vqvae/dense_readiness_20261208/resource_monitor/drill/result.json) · [实时心跳演练](../../outputs/runs/vqvae/dense_readiness_20261208/resource_monitor/drill/live_stale_heartbeat/result.json) · [运行边界](../../outputs/runs/vqvae/dense_readiness_20261208/control/guard.json) |
| 有更新短跑与恢复 | 连续完成 3,506 次优化器更新、454 个验证批次和两次整轮保存，共 133.29 秒（含初始化）。随后新进程从同目录 `checkpoint_epoch_2.pt` 恢复，核对模型、优化器、学习率调度器、RNG 与 best 基线，在第 3 轮将 global step 从 3506 推进到 3507，验证模型参数和 EMA 均发生变化后退出。恢复段用时 13.23 秒。该验证步仅在内存中，下一次持久恢复点仍为 step 3506。[首段记录](../../outputs/runs/vqvae/dense_readiness_20261208/control/first.result.json) · [恢复事件](../../outputs/runs/vqvae/dense_readiness_20261208/control/resume.events.jsonl) · [检查点目录](../../checkpoints/dense_readiness_20261208/vqvae) |

| 完整轮次 | 训练 | 全量验证 | 从开始训练至检查点提交 | 验证总损失 | 验证加权 commitment |
|---|---:|---:|---:|---:|---:|
| 第 1 轮 | 66.96 秒 | 6.03 秒 | 73.21 秒 | 0.013458 | 0.00010915 |
| 第 2 轮 | 47.62 秒 | 2.82 秒 | 50.60 秒 | 0.010531 | 0.00011045 |

加权 commitment 的训练单批 P99 在第 1、2 轮分别为 0.03494 和 0.000145，最大值分别为 0.1210 和 0.000219。第 1 轮最大值出现在第 147 次更新前。全部验证批次的最大值为 0.000262。后续值守应分别参考启动期及后续轮次的分布，并继续从第一步监控严重尖峰和训练无进展。第 2 轮检查点 SHA-256 为 `b1b0bb6dd4b911fd4ae013b89a0d7c9340278a7d37914f9282be02753d7fb29b`。[逐轮训练、验证及保存事件](../../outputs/runs/vqvae/dense_readiness_20261208/control/first.events.jsonl)

**本机资源与排期。** 空载时 WSL 可用约 11.27 GiB，GPU 空闲 9,498 MiB，宿主 E 盘可用 128.39 GiB。连续两轮期间，训练进程组 PSS 采样峰值为 **3.91 GiB**，WSL 最低可用 **7.57 GiB**；首段及恢复段均无换入换出、full memory PSI 增长或 cgroup OOM。PyTorch 首段峰值 allocated/reserved 为 **2.64/2.67 GiB**，整卡采样最高 **4,796 MiB**（含桌面和其他 GPU 占用）。两段训练进程组退出后均无残留。[资源采样汇总](../../outputs/runs/vqvae/dense_readiness_20261208/resource_monitor/summary.json) · [首段退出](../../outputs/runs/vqvae/dense_readiness_20261208/resource_monitor/first/ended.json) · [恢复段退出](../../outputs/runs/vqvae/dense_readiness_20261208/resource_monitor/resume/ended.json)

如后续轮时落在本次观测到的 50.60–73.21 秒，同机 100 轮纯运行时间约 **84–122 分钟**，另计启动、人工检查及暂停。机器空闲且资源条件相当时，可以优先安排本机，无需为这套配置专门租卡。本次只覆盖前两轮及一次恢复更新。历史中后期数值稳定性和动作质量仍需独立验证。正式长训应保留本次验证过的异常停止与心跳监控；本次有更新测试使用了限定步数的外部控制脚本，直接调用默认训练 CLI 时须另外接入相应监控。

## 本轮究竟运行什么

| 项目 | 本次核对结果 |
|---|---|
| 代码与入口 | 评估基线为 `develop` 的 `b6c39f30c8bd0a6cf4a84bbde6f388956fd52ff5`。训练入口为 `src.training.train_vqvae`，Hydra 主配置为 `stage1_v3`。单独运行入口默认使用合成数据。 |
| 真实数据与目标 | 显式组合 `training=loss_dense_v3 data=loss_round1`，`resume=null`。这里的 `loss_round1` 是数据组名。11 月 8 日的 `training=loss_round2` 使用旧目标，其权重、优化器状态和验证 loss 只用于历史诊断。 |
| 冻结数据 | `data/loss_round1_20261107`。train 21,741 个源片段、56,075 个窗口，val 2,826 个源片段、7,246 个窗口，test 为空。后来整理的影片和预处理结果未进入这两个集合。 |
| 本轮规模 | 30 FPS、90 帧窗口、步长 45 帧，3 帧对应一个离散码，码本 K=512、潜变量维度 256。seed 42，100 轮，batch 32，训练 4 个 workers，每轮 1,753 次优化器更新和 227 个验证批次。 |
| 优化与保存 | FP32，AdamW 学习率 1e-4、weight decay 1e-4、梯度裁剪 1.0。前 1,000 步 warmup，再按 175,300 个总更新步衰减至 1e-6。每 10 步记录、每轮验证和保存，滚动保留最近两轮和 best。 |
| 输出与复现 | 正式启动时记录实际提交、工作树差异、完整配置、数据签名、设备及软件版本。默认训练日志在 `outputs/loss_dense_v3_20261111/stage1`，检查点在 `checkpoints/loss_dense_v3_20261111/vqvae`。给新运行覆盖 `training.checkpoint_dir`、`training.output_dir` 和 `hydra.run.dir`。训练日志与 Hydra 使用独立的同级子目录，避免 Hydra 提前写文件触发非空目录保护。 |

可直接复核配置。此命令只打印配置，便于发现误用了合成数据、旧目标或旧 checkpoint 目录。

```bash
.venv/bin/python -B -m src.training.train_vqvae \
  training=loss_dense_v3 data=loss_round1 --cfg job --resolve
```

Git 中与判断相关的是以下几次变更。提交 `7270645` 引入本轮阶段 1 入口。此后 `22a6501` 调整预处理，`e6749cf` 调整阶段 2 准备，`08f438a` 迁移资产并整理 Git 边界，`e69ae6f` 增加影片切片。从 `7270645` 到评估基线，阶段 1 训练器、scope 校验、紧凑检查点、全帧原时间损失及真实训练 recipe 保持一致。当前工作区中 `src/`、`configs/` 和 `scripts/` 与 HEAD 没有差异，Git 索引中另有一处既有 `DU .scratch/loss-design/PREPARATION-2026-11-03.md`。准备目标机时按提交和冻结输入重建环境；阶段 1 无需旧标定文件、阶段 2 Context 凭据或历史运行快照。[全帧原时间监督接入记录](dense-original-time-integration.md) · [真实训练配置](../../configs/training/loss_dense_v3.yaml)

## 按顺序签核

| 时点 | 操作、通过条件和应留证据 | 本次状态 |
|---|---|---|
| 1 · 冻结输入 | 在训练入口实际读取的 scope、splits、Blendshape 数组及逐帧证据上核对数量、签名、可读性和隔离结果。确认训练和验证片段归属、可靠帧掩码、窗口数与下表一致。 | 当前工作区通过。换机复制后复查。 |
| 2 · 故障回归 | 复核有效长度先按 3 向下对齐、先裁剪再卷积量化的行为。用第一轮 epoch 70 冻结权重，在目标卡回放历史坏片段 `cs2_video_0036_0011`（72 帧补至 90），再覆盖末尾余 1、2 帧和不同有效长度同批。对照逐段裁剪与混长输入的有效区间，核对重建、commitment 和梯度均有限，改变填充内容不会改变有效结果。 | 代码已有修复，目标卡真实数据回放待做。 |
| 3 · 新目标无更新预检 | 用同一 Hydra 组合、生产 Dataset、模型及损失函数，取真实 train/val 批次，在目标卡执行前向与反向。使用 `eval()` 保留梯度、关闭 EMA 更新，不调用优化器更新；记录分项、梯度范数、显存，核对位置与相邻变化的有效分母，以及前后整个 state_dict（含 EMA）一致。 | 当前缺少适用于该新配置的正式 GPU 预检记录。旧 `scripts/preflight_loss_experiment.py` 使用旧锚点和标定，不可凭其结果签核本项。 |
| 4 · 机器与停止机制 | 校验 RAM、共享内存、显存、磁盘的有效配额与实际余量，记录训练前空载基线。先约定谁来停、可接受的波动与观察时长，能在监控失联时发现异常。用历史坏日志回放检查有限尖峰告警，并确认人工或自动停机链路有效。 | 待在所选机器上确认。历史监控只写告警，训练会继续。 |
| 5 · 有更新的受控短跑 | 获准后使用正式配置，至少覆盖两次完整的训练、全量验证和保存，包括第二轮开始时的 DataLoader 重建。保留每轮耗时、峰值和组件曲线。检查实际读取最新完整 epoch 的恢复能力、运行签名、优化器、RNG 和 best 基线。短跑若继续用于长训，应从一开始就使用相同的正式配置和目录契约。 | 待执行。无更新批次不能验证优化器、EMA 的训练轨迹、全量验证或持久写入。 |
| 6 · 长训放行与持续监控 | 对照短跑核定容量余量与时长，登记 commitment 异常的数值与持续性判据。监控分项、非有限梯度报错、验证、worker、内存压力和训练心跳；遇到非有限值、失控的有限尖峰、持续换页伴随吞吐停滞或保存失败，暂停并保留证据。前两轮通过后仍重点值守历史中断附近和中后期。 | 待 2–5 项目标机证据齐备后决策。尚无证据支持承诺 100 轮稳定。 |
| 7 · 阶段 1 质量结论与阶段 2 交接 | 如要比较本轮质量，建议开训前登记候选选择方式与固定评估母集。向阶段 2 交付前，需按冻结协议做 VQ-VAE 重建及动作质量准入，绑定权重、缓存与协议 SHA，记录 `pass`、`fail` 或 `insufficient_evidence`。 | 独立动作质量评价此前已延期。当前配置的生产样本清单、SHA、阈值和最低覆盖数尚未填入。该限制影响质量结论及阶段 2 放行，阶段 1 探索训练可单独决策。 |

本轮的优化目标为可靠帧位置项 ×1 + 可靠相邻帧变化项 ×0.25 + commitment ×0.25。位置和相邻变化以各自有效元素数归约，作用于除 `_neutral` 外的 51 个通道，含双眼。这里没有单独的眨眼事件训练项。验证总损失只能用于本轮同一目标的比较；口型、眨眼和静态区域质量分别在独立评估中判断。[全帧原时间计算](../../src/training/dense_original_time.py) · [质量评价配置](../../configs/pipeline/default.yaml)

11 月 7 日第一次训练在 epoch 30 已出现训练尖峰，epoch 36 的验证 loss 达 482.0482，epoch 55 约为 1.38×10¹⁰；完成 70 轮后，在第 71 轮 step 124020 暂停。11 月 8 日第二次训练完成 5 轮，在第 6 轮 step 10490 后因持续换页、训练停滞而暂停。单独复算坏片段时，旧填充路径的未加权 commitment 约为 2.38×10⁹，按有效长度裁剪后约为 0.192。第二次启动前，用第一次训练 epoch 70 的冻结权重复算 7,246 个验证窗口，得到裁剪后加权 commitment 0.07254。这些数值可用于回放旧故障；新目标的正常区间要用本轮测量建立。现有梯度裁剪和有限性检查仍允许有限尖峰继续传播。[上轮复盘](vqvae-loss-training-20261107-08.md) · [有效长度实现](../../src/models/vq_vae.py) · [历史冻结验证](../../outputs/loss_round2_20261108/frozen_validation.json)

训练日志的每轮汇总包含 train/val 分项，TensorBoard 的 `train/loss/{component}` 可用于更早发现 commitment 偏离。中断后按最近完整 epoch 核对恢复点，轮内进度需要重算。`best.pt` 保存截至当时验证总损失最低的完整训练状态，`vqvae_final.pt` 导出最后一轮模型参数。若选 best，需要提取其中的 `model_state_dict`，单独导出、计算 SHA，并用选定权重生成对应的离散码缓存。正式质量入口严格加载裸权重，按源片段检查口型、眨眼和静态区域。当前实现对帧数不能被 3 整除的整段给出 `insufficient_evidence`，应预先登记评估母集、覆盖范围和这一限制。[训练与导出](../../src/training/train_vqvae.py) · [恢复契约](../../src/training/compact_checkpoint.py) · [VQ-VAE 质量准入](../../src/inference/vqvae_admission.py)

**短跑的调度选择。** 当前 CLI 用 `epochs × 每轮训练步数` 构造学习率日程，没有独立的 `stop_after_epoch` 开关。若目的是选机和计时，可在独立目录做两轮试验，然后从头开启正式 100 轮。若要沿用头两轮参数，则要从一开始使用正式日程，并在开始更新前验证按整轮暂停、恢复和授权范围内停机的方式。即使恢复检查容许更改总轮数，先按两轮衰减再延长也会改变训练轨迹。[学习率与保存逻辑](../../src/training/train_vqvae.py)

恢复的通过证据是在完整验证与原子写入完成后退出，显式指定该目录最新的 `checkpoint_epoch_N.pt` 重进同一次运行，确认从 N+1 轮开始、global step 衔接，下一批能实际更新。只读回检查点可提前发现损坏，但验证不到训练器恢复、取数与更新。值守时读取本次 `training.output_dir/train_vqvae.log` 和 `training.output_dir/tb/vqvae`，观察每 10 步的 `train/loss/commitment` 及每轮的 `val/loss_commitment`。数值与内存监控均从第一次更新启用。当前逐步文本只记录总损失和学习率，梯度裁剪遇非有限值会报错，梯度范数需在无更新预检中另行记录。[上轮训练复盘](vqvae-loss-training-20261107-08.md)

## 当前数据检查

| 生产数据入口实读 | train | val |
|---|---:|---:|
| 源帧 | 2,860,438 | 371,614 |
| 可靠帧 | 2,860,437 | 371,614 |
| 插值帧 | 1 | 0 |
| 隔离片段 | 0 | 0 |

核对全部 24,567 个 `(T, 52)` 的 float32 数组，值有限且位于 [0, 1]，每段至少 3 帧。分别重算 24,567 个数组和 24,567 份 evidence 的 SHA-256，与旧 compact run 清单逐文件一致。可选眨眼 sidecar 均未提供，配置允许缺失。训练用的两类必需文件共 779,101,581 字节，传输与空间估算还要计入清单、目录占用和落盘结果。[生产 Dataset](../../src/data/dataset.py) · [历史文件指纹清单](../../checkpoints/loss_round2_20261108/vqvae/compact_run.json)

在仓库根目录运行以下只读检查，可在目标机通过实际训练入口复算片段数、窗口数和隔离数。期望得到 `[(21741, 56075, 0), (2826, 7246, 0)]`。这段命令同时校验 scope/splits 与当前输入的内容指纹。

| 文件 | 本次 SHA-256 |
|---|---|
| `data/loss_round1_20261107/scope.json` | `510c51051766a17319ae16ef353ddd82b1e040d0dbd962614a587d9951b78fa8` |
| `data/loss_round1_20261107/splits.json` | `9fb1ec7de75fcbe3e298460fc9b9d2f5a8f86bf89aa18b91f6da5790c181f84f` |

```bash
.venv/bin/python -B - <<'PY'
import hashlib
import json

from hydra import compose, initialize
from src.training.compact_checkpoint import _data_assets
from src.training.train_vqvae import build_data

with initialize(config_path="configs", version_base=None):
    cfg = compose(config_name="stage1_v3", overrides=["training=loss_dense_v3", "data=loss_round1"])
    datasets = build_data(cfg)
    counts = [(len(ds.files), len(ds), len(ds.isolated_clips)) for ds in datasets]
    assert counts == [(21741, 56075, 0), (2826, 7246, 0)], counts
    assets = _data_assets(cfg, "vqvae")
    payload = json.dumps(assets, sort_keys=True, separators=(",", ":")).encode()
    digest = hashlib.sha256(payload).hexdigest()
    assert digest == "f5c2ad673d97214533e1e1242b9c8a5619f30673ea8eee8f214f6232096cf9c7", digest
    print(counts, digest)
PY
```

这段校验使用本次从仓库根目录、按配置中的相对路径取得的聚合摘要。它覆盖 49,134 份实存文件和 24,567 个可选文件的缺失状态。目标机可直接核验，无需搬运历史模型。若失败，应逐项对照历史清单定位差异，保留冻结指纹。

CPU 定向回归实跑 **28 passed，2 deselected**。覆盖全帧原时间监督公式与可靠帧、混合长度、补齐尾部梯度、每批一次 EMA 和验证分母，使用小模型与 fixture。两项未选用例进入训练 `run` 验证拒绝恢复；本次未测目标机同配置完整恢复。[监督接入测试](../../tests/test_dense_original_time_integration.py) · [边界用例](../../tests/test_dense_v3_review.py) · [有效长度测试](../../tests/test_vqvae_valid_lengths.py)

## 硬件选型

**先用已有设备做预检。如果需要租机，首选独占单张 RTX 4090 24 GB、实例实配约 32 GiB RAM、8–16 个有效 vCPU、持久 SSD。** 以 batch 32、4 个训练 workers 为比较基准。32 GiB 是选型预算；云商若按十进制标 32 GB，实际约 29.8 GiB。记录 cgroup 有效配额和启动时余量，再以短跑实测决定是否需要更大规格。

| 资源 | 证据 | 选择依据 |
|---|---|---|
| GPU | 本机 RTX 5070 Ti Laptop 报告 12,227 MiB，查询时空闲 9,560 MiB。旧配置曾测得 batch 32 无更新时 PyTorch 峰值分配约 98.4 MiB，监控另有整卡 2,303 MiB 的一次采样，两者口径不同。 | 本机 12 GB 卡适合先试真实混长批次。若本机整轮资源、稳定性与耗时均合适，也可作为正式候选。4090 24 GB 是项目使用过的单卡云机型号，可作为长训起点。当前没有证据要求多卡或更大显存。[旧配置预检](../../outputs/loss_round2_20261108/preflight.json) · [整卡采样](../../outputs/runs/loss/loss_round2_20261108/monitor/status.json) · [NVIDIA 4090](https://www.nvidia.com/en-us/geforce/graphics-cards/40-series/rtx-4090/) · [NVIDIA Laptop GPU](https://www.nvidia.com/en-us/geforce/laptops/50-series/) |
| 主机 RAM | 本机 WSL 总计 15.33 GiB，此次瞬时可用约 10.18 GiB。上次卡顿时，主训练进程及四个 workers 合计 4.78 GiB PSS、1.35 GiB SwapPss，编辑器占 3.71 GiB PSS、0.73 GiB SwapPss，pytest 又向 tmpfs 写入约 6.2 GiB。 | 优先给训练独立内存预算，避开并行重型测试。32 GiB 为独占候选，如果必须与其他任务共机，根据并发峰值考虑 64 GiB。历史 120 GiB 云实例属于可用记录，不能据此推出最低配额。[内存故障取证](../../.scratch/loss-design/evidence/15-memory-pressure-2026-11-08.md) · [云机记录](cloud-full-training-run.md) |
| CPU 与 workers | 单进程构建全量 train/val 并统计用时 8.61 秒，峰值 RSS 约 1.38 GiB。其中 Dataset 缓存约 641 MiB 数组。本机 Python 3.12 默认 `fork`，worker 初始共享父进程缓存页；预取、私有分配和写时复制仍会增加实际内存。 | 建议 8–16 个有效 vCPU 用于四个 workers 和训练主进程，按容器 `cpu.max` 核实。目标机若使用 `spawn` 或 `forkserver`，要重测 Dataset 传给 worker 后的占用。分别记录建集、训练、验证、下一轮 worker 重建的进程组 PSS。`data.max_cached_clips` 只作用于阶段 2。[Dataset 实现](../../src/data/dataset.py) · [DataLoader 实现](../../src/training/train_vqvae.py) |
| 持久盘 | 冻结数据目录实际占用约 954 MiB。旧单份完整检查点约 41.7 MiB。保存时存在 best、最近两轮、原子替换临时文件，另有最终导出和日志。本地环境目录约 6.5 GiB；Windows 宿主 E 盘此次查询可用约 129.7 GiB。 | 环境装好后建议预留 **10 GiB 可用持久 SSD**，包含本轮冻结数据、检查点、临时替换、日志和诊断。新环境另计依赖及安装缓存。检查实际写入挂载点、inode 与宿主 E 盘余量。测试临时文件用仓库的 `outputs/pytest-tmp/`，避免往内存盘写大文件。[开发命令](../../.codex/rules/development-commands.md) · [保存实现](../../src/training/train_vqvae.py) |

**目标机实测记录。** 开始前记录设备、驱动、Torch/CUDA、worker 启动方式与其他占用。在初始化、首批、完整训练、完整验证、保存、下一轮重建 workers 各阶段记录同一时间轴。GPU 同时记录 PyTorch 峰值 allocated/reserved 和整卡占用。RAM 看进程组 PSS/SwapPss、`MemAvailable`、cgroup 限额与 `memory.events`、PSI 和换入换出速率。从文本日志和 TensorBoard 取 step 数及各分项，另记录完整轮次墙钟和保存完成时刻。持续换页、PSI 升高并伴随训练无进展时应暂停排查，单次已用 swap 数字不足以判定卡死。

**耗时与租期。** 用正式 batch 和 workers 的完整轮次测量冷启动及稳定轮时，再按“一次初始化 + 100 个含训练、验证、保存的轮次”估算租期。若用独立两轮试验后重启正式日程，预算还要加上试验时间。旧目标约 8–9 分钟/轮，目标与计算路径均已变化，目前不能据此外推本轮 ETA。[上轮耗时记录](vqvae-loss-training-20261107-08.md)
