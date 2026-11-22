# 验证聚合修复与 BERT 生命周期独立复核

日期：2026-10-20。任务：`ACK-REV-303`。审查基线提交：
`b06c3bbd42d894f7cf47fbc7c5369a22cfb7ca97`。范围：CPU 只读检查和隔离
oracle；没有训练、下载、GPU 运行、提交、切分支或覆盖旧产物。

## 审查结论

**A 线修复与 B 线修订调查均可放行。** A 线 `evaluate` 已分别使用有效离散码、
有效帧和相邻有效帧对累计分子/分母，最后才组合总 loss；训练反向传播路径未改。
12 项聚合回归和独立解析 oracle 均通过，后者最大绝对差 `1.56e-7`。B 线修订版
使用真实临时 `save_pretrained/from_pretrained` 路径证明首轮 eval、后续 train、
resume 首轮再次 eval；强制对齐模式后连续 epoch 与 resume 差值为 0。正式产物与
独立隔离重放逐字段一致。

A 线只修复阶段 2 验证聚合。阶段 1 `evaluate` 的同类 batch 组成风险和未传
`valid_frames` 的既有损失问题保留为只读风险说明，本轮没有扩修。B 线只完成调查，
没有修改生产生命周期代码；后续是否让 BERT 恒 eval 或按父模式显式加载仍需要单独
授权和受控训练验证。

该 A 线修复当前仅存在于工作树，尚未提交或合入 `feature/training`。正式报告为
[validation-aggregation-fix.md](validation-aggregation-fix.md)，生命周期调查报告为
[text-encoder-lifecycle-investigation.md](text-encoder-lifecycle-investigation.md)。

## A 线：全局验证聚合

生产实现位于 [train_transformer.py](../../src/training/train_transformer.py)
的 `evaluate`。复核后各指标口径为：

| 指标 | 分子/分母 |
|---|---|
| CE | CE 总和 / 全部有效离散码数 |
| accuracy | 正确离散码数 / 全部有效离散码数 |
| MSE、MAE | 有效帧误差总和 / 全部有效帧×52 通道 |
| velocity consistency | 有效相邻帧对误差总和 / 全部有效帧对×52 通道 |
| velocity MAE | 同上口径的物理指标 |
| total loss | `ce_weight * 全局 CE + velocity_weight * 全局 velocity` |

只有两组都为零的 batch 被跳过；仅码有效的样本仍参与 CE/accuracy，仅帧有效的
样本仍参与物理指标和 velocity；仅一帧有效时只计 MSE/MAE，不产生 velocity。
训练 `train_epoch`、`losses.py` 和 `metrics.py` 未改。当前 `train_transformer.py`
SHA256 为 `6427dde98cf8a7e94ccf9efeaa6e348d43b4be814b08157c9ab8ab62705e35b5`；
`losses.py`、`metrics.py` 分别保持
`e7dd629c...`、`31afed62...`。

独立脚本
[aggregation_oracle.py](../../outputs/aggregation_lifecycle_review_round1/aggregation_oracle.py)
直接调用生产 `evaluate`，不复用生产聚合实现。它使用可解析的 CE、accuracy、
逐帧物理误差和逐帧对 velocity，并特意覆盖：

- `valid_codes` 与 `valid_frames` 独立变化，包括仅码有效、仅帧有效；
- 五次运行的有效码总数为 21、有效帧总数为 16、有效帧对总数为 12；
- batch size 1、2、3、5、8，覆盖非整批尾批；
- 两套完整重排，覆盖顺序不变性；
- 两个样本全部零有效，输出有限且各项为 0；
- 把无效码和无效 Blendshape 改成大哨兵值，结果差仍为 0；
- CE/velocity 权重改为 0.35/1.7，确认总 loss 在全局分量之后组合。

最终产物
[aggregation_oracle_final_release.json](../../outputs/code_checks/training/aggregation_lifecycle_review_round1/aggregation_oracle_final_release.json)
为 `passed`：期望总 loss `1.7152684303`，生产结果
`1.7152683950`；全部案例最大绝对差 `1.5562e-7`。无效 padding 五项差值均为
`0.0`。

worker 最终测试覆盖了固定预测候选翻转、5 个混合长度案例、重排、零有效、空集、
全部零有效，以及 `valid_codes=16`、`valid_frames=49` 的独立分母案例。独立
oracle 另补了无效 padding 哨兵、仅码有效和仅帧有效分支。两套测试分别验证解析
期望和真实 `evaluate` 调用链，不共享生产累计器。

## B 线：BERT 生命周期与 resume

实际生产链为：

1. `BlendshapeGenerator` 构造时 BERT 未物化，不进入
   `state_dict()` 或 optimizer。
2. 阶段 2 `run()` 构造模型并恢复 checkpoint；resume 分支在
   [train_transformer.py](../../src/training/train_transformer.py) 中以
   `strict=False` 加载。
3. 每个 `train_epoch()` 先执行 `model.train()`。冷启动或 resume 后的第一次
   forward 才调用 `AutoModel.from_pretrained`。
4. 当前安装的 transformers `4.57.6` 在
   `modeling_utils.py:5068` 明确执行 `model.eval()`。本地
   `bert-base-chinese` 离线实例也实际返回 `training=False`，dropout=0.1，
   参数量 102,267,648。
5. `evaluate()` 的 `model.eval()` 会把 BERT 置为 eval；下一次 epoch 的
   `model.train()` 则把已物化 BERT 置为 train。

因此当前真实生命周期是：冷启动/resume 的首个训练 epoch 使用 BERT eval，
之后训练 epoch 使用 BERT train；首个 `evaluate()` 及后续评估始终使用 eval。
参数始终 `requires_grad=False`，投影层可训练，VQ-VAE 始终 eval。这是可复现的
模式分段，但仓库 B3-3 只规定“冻结参数、训练投影”，没有规定 BERT 恒 eval；
不能仅凭该差异把它判成违反既有契约。

进一步用临时 `BertModel.save_pretrained()` 目录和
`AutoModel.from_pretrained(..., local_files_only=True)` 走真实 HF 加载入口，
没有联网（复核脚本
[pretrained_mode_probe.py](../../outputs/aggregation_lifecycle_review_round1/pretrained_mode_probe.py)）：
初始 `training=False`；调用 `.train()` 后仅为 `True`，再调用
`.eval()` 后仅为 `False`。预先设为 `requires_grad=False` 的参数在这两次模式切换
后仍全部冻结。因此 `.train()/.eval()` 传播的是模块 training 模式，不传播或修改
`requires_grad`。同一脚本还直接实例化生产
`BertTextEncoder` 并实际走该本地目录：父模型在 train 状态下首次 forward 后
BERT 为 eval；下一次父 `.train()` 后为 train，父 `.eval()` 后回到 eval，
投影层始终可训练。

独立使用生产一致 loader 重跑 worker harness 后，得到：

| 对照 | 最大绝对差 |
|---|---:|
| 首轮懒加载 eval vs 后续 train，同权重、同 seed | 0.495568 |
| 预物化后父 train vs 懒加载首轮 | 0.487531 |
| 连续 epoch 2 vs 新进程 resume 首轮 | 0.520465 |
| 修改 checkpoint BERT 后，resume 忽略项 vs canonical | 0.0 |

最后一项使用相同 seed、相同模式，证明 `strict=False` 确实可静默忽略不同 BERT
权重。前两项和 resume 差异则来自同权重下的 train/eval dropout 模式，不是参数
漂移。初版 worker 曾把 loader mock 成新建模型的 train 状态，修订后已改为真实
临时本地 `save_pretrained/from_pretrained`，并把旧结果另存为
`result.superseded-pre-loader-correction.json`。旧文件含
`superseded=true`、`superseded_by=ACK-LOADER-CORRECTION`，没有覆盖原诊断记录。
修订报告已清除初版错误结论和固定未归因百分比；最终产物只保留可测模式状态、
独立权重故障和不可估计的因果贡献边界。

正式
[result.json](../../outputs/text_encoder_lifecycle_round1/result.json) 与本次独立
隔离重放
[result.json](../../outputs/code_checks/training/aggregation_lifecycle_review_round1/text_encoder_lifecycle_replay/result.json)
SHA256 均为 `1d4e17b3...`，加载模式、生命周期、resume、日志、checkpoint、源码
fingerprint 与完成状态逐项相等。`source_fingerprints_before/after` 的 12 个文件
哈希与当前工作区逐项匹配。

冻结参数本身的证据有效：真实 `generator_final.pt`、smoke epoch 1/2 均含
199 个 BERT 张量，逐项等于本地缓存，BERT 摘要均为 `001d2147...`；smoke
epoch 1→2 的可训练状态摘要发生变化而 BERT 摘要不变。生产 B0 日志在 epoch 1
之前只加载 BERT 一次，历史 resume smoke 日志则在恢复和开始之后、epoch 2
之前加载一次。推理 API 会先物化再严格加载，随后调用 `generator.eval()`，
与训练 resume 的路径不同。

## 过拟合结论边界

当前证据支持“加载顺序会造成首轮与后续训练 epoch 的 BERT dropout 模式分段，
且训练 resume 可静默使用重新加载的 BERT 而非 checkpoint 中的 BERT”。它不支持
以下更强结论：

- 不支持说 BERT 生命周期是历史过拟合的根因；
- 不支持给出生命周期对历史 train/val gap 的百分比；
- 不支持说 resume 在本轮生产的相同缓存权重上已经造成可观察差异；
- 不支持把核心 BERT dropout 与 Fusion dropout 的贡献混淆后排序。

要估计训练影响，需要固定数据、权重和 RNG，至少比较“BERT 恒 eval”与“首轮
eval、后续 train”并从相同 checkpoint 重训若干 epoch；本轮没有执行训练。
历史 train/val gap 本轮仍未归因，也不能给出未归因比例或 BERT 生命周期贡献
百分比；需要后续受控训练才能量化。

## 实际命令与检查范围

本复核实际运行：

```bash
PYTHONPATH=. .venv/bin/python \
  outputs/aggregation_lifecycle_review_round1/aggregation_oracle.py \
  --json-out outputs/code_checks/training/aggregation_lifecycle_review_round1/aggregation_oracle_final_release.json

.venv/bin/python -m pytest \
  tests/test_validation_aggregation.py \
  tests/test_validation_aggregation_audit.py \
  -q -p no:cacheprovider

.venv/bin/python -m pytest \
  tests/test_train_transformer.py tests/test_losses.py tests/test_metrics.py \
  -q -p no:cacheprovider

.venv/bin/python -m pytest \
  tests/test_text_encoder_lifecycle_audit.py \
  -q -p no:cacheprovider

HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 .venv/bin/python -c \
  "from transformers import AutoModel; m=AutoModel.from_pretrained('bert-base-chinese', local_files_only=True); print(m.training)"

HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 .venv/bin/python \
  outputs/aggregation_lifecycle_review_round1/pretrained_mode_probe.py \
  --json-out outputs/code_checks/training/aggregation_lifecycle_review_round1/pretrained_mode_probe_encoder.json

HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 .venv/bin/python \
  scripts/audit_text_encoder_lifecycle.py training=text_encoder_lifecycle \
  training.text_encoder_lifecycle.root=outputs/aggregation_lifecycle_review_round1/text_encoder_lifecycle_replay \
  hydra.run.dir=/tmp/text_encoder_lifecycle_replay_hydra

.venv/bin/ruff check src/training/train_transformer.py \
  tests/test_validation_aggregation.py tests/test_validation_aggregation_audit.py \
  scripts/audit_text_encoder_lifecycle.py \
  tests/test_text_encoder_lifecycle_audit.py \
  outputs/aggregation_lifecycle_review_round1/aggregation_oracle.py \
  outputs/aggregation_lifecycle_review_round1/lifecycle_probe.py \
  outputs/aggregation_lifecycle_review_round1/pretrained_mode_probe.py
.venv/bin/ruff format --check src/training/train_transformer.py \
  tests/test_validation_aggregation.py tests/test_validation_aggregation_audit.py \
  scripts/audit_text_encoder_lifecycle.py \
  tests/test_text_encoder_lifecycle_audit.py \
  outputs/aggregation_lifecycle_review_round1/aggregation_oracle.py \
  outputs/aggregation_lifecycle_review_round1/lifecycle_probe.py \
  outputs/aggregation_lifecycle_review_round1/pretrained_mode_probe.py
.venv/bin/pyright src/training/train_transformer.py \
  tests/test_validation_aggregation.py tests/test_validation_aggregation_audit.py
.venv/bin/pyright scripts/audit_text_encoder_lifecycle.py \
  tests/test_text_encoder_lifecycle_audit.py
```

结果：A 聚合测试 `12 passed`；相关训练、loss、metrics `22 passed`；B 修订
生命周期测试 `7 passed`。两项定向 Pyright 均为 0；全部新增及修改 Python 文件的
Ruff 和 format 通过。正式 B 结果与隔离重放 SHA256 相同；独立 A oracle 为
`passed`，最大差 `1.5562e-7`。

未运行真实训练、GPU、真实 Whisper 提取、历史全量验证集或全 epoch checkpoint
重排；未修改生产权重、缓存或数据。A 线没有合入 `feature/training`；B 线没有修改
生产 BERT 生命周期实现。后续待办只有：按授权将 A 修复提交到目标分支，并另行决定
是否需要 BERT 模式修复及受控训练验证。

## 关键文件指纹

| 文件 | SHA256 |
|---|---|
| `src/training/train_transformer.py` | `6427dde98cf8a7e94ccf9efeaa6e348d43b4be814b08157c9ab8ab62705e35b5` |
| `tests/test_validation_aggregation.py` | `a7647ba8d828daf91ecf462dc9388dc6871041135dc253eaf47e4f6abd1540e9` |
| `tests/test_validation_aggregation_audit.py` | `482586319fb5a4765967cb5ce0f6a57164c67a79dee14108c4b4f69d0bc8fbd5` |
| `src/models/text_encoder.py` | `955f7d85007f1daa38e51bb7b58e800b05f0dec97208e00f255f7f551050d029` |
| `src/models/model.py` | `bd47b8bd149c14adca88449d6b0fe2406e4bfb5321ac37dfe85486d0c1a6a52c` |
| `scripts/audit_text_encoder_lifecycle.py` | `ce3b067895a87814dc4a68e2564ea7ab411b94204bcf60f9eea709f30cc83d3d` |
| `tests/test_text_encoder_lifecycle_audit.py` | `c01b4cc132238bbcc14fde7eb73428636839e31e75c489132e0d7470733e840c` |
| `outputs/text_encoder_lifecycle_round1/result.json` | `1d4e17b3df3d3b85a6276752e2ca556adc6014ad582fe17560d66c4ed5c5fe46` |
| `pretrained_mode_probe.py` | `12161236704d6b98c5ba24f51a4616d3fb130447b0380be166e4a9491ec9e8ec` |
| `pretrained_mode_probe_encoder.json` | `dc9c99fdea7b43bc48829141263470c8acceefbd11e387309b3213c39e31f916` |

