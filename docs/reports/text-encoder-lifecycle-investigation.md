# 冻结 BERT 文本编码器生命周期调查

日期：2026-10-20。任务：`ACK-INV-302`。修订：`ACK-LOADER-CORRECTION`。

本轮只诊断冻结 BERT 的懒加载、首次 `train()`、`evaluate()`、后续 `train()` 和
resume 生命周期。没有修改 `src/`、已有测试、生产权重、HF 缓存、训练配置或旧产物，
没有启动训练入口，也没有运行 GPU。

## 修正后的结论

首次版本把 mock 的 `from_pretrained` 返回值构造成 train 模式，因而错误地得出“首次
懒加载和预物化在 train 下等价”。独立复核指出该前提错误。本轮随后用临时本地
`save_pretrained` → `AutoModel.from_pretrained(local_files_only=True)` 实测：保存的
`BertModel.training=True`，重新加载后的 `training=False`。

修正后的结论是：

- 正式训练先调用 `model.train()`，但 BERT 在第一个训练前向中才懒加载；loader 返回
  eval，代码没有按父模型当前模式重新设置它。因此 **epoch 1 的训练前向使用 BERT
  eval**，即使父模型和 Fusion 都是 train。
- `evaluate()` 继续使用 eval。下一次 `train_epoch()` 再次执行 `model.train()`，此时
  BERT 已物化，会切到 train。因此 **从 epoch 2 起的训练前向使用 BERT train**。
- resume 在 BERT 未物化时加载 checkpoint，并在恢复后的第一篇训练前向中懒加载
  BERT；loader 仍返回 eval。因此 **resume 的首个训练 epoch 又回到 BERT eval**。
- 这是加载时序造成的同一训练入口模式不一致，已由真实 loader、真实父模型状态和输出
  差分共同证实。B3-3 只要求 `requires_grad=False`，没有明确规定 BERT 应该恒 eval
  或恒 train；因此不能仅凭 B3-3 宣称它违反了冻结参数契约，但“首轮 eval、后续 train”
  这一非预期训练生命周期差异是已证行为。
- BERT dropout 本身是契约允许的正则行为。问题不在“存在 dropout”，而在同一
  `train_epoch()` 入口的 BERT dropout 是否启用取决于对方是否已经物化。
- resume 的 `strict=False` 还会忽略 checkpoint 中的 BERT 权重。该机制真实可达，但
  审计到的生产 checkpoint BERT 与当前本地模型逐张量相同，因此本轮实际权重没有触发
  第二个、独立的权重不一致。
- 历史训练/验证差异的根因仍未完成因果分解；未知根因比例明确记为
  **`not_estimable` / `null`**。BERT 生命周期机制已经确认并真实到达训练流程，
  但不能据此给它在历史 val−train gap 中分配一个未测量的因果比例，也不能证明
  过拟合由它造成。

## 契约核对

[model-encoders-plan.md](../plans/model-encoders-plan.md) 的 B3-3 只规定音频和文本
编码器冻结、投影层可训练，并保留 `freeze` 开关。它没有把 `freeze=true` 定义成恒
`eval()`。[fusion-model-plan.md](../plans/fusion-model-plan.md) 的 B3-21 单独明确
VQ-VAE 全冻结并恒 eval，这也说明两个模块的生命周期不能直接互推。

因此契约判断分为两层：

1. BERT 参数冻结、投影可训练的行为符合 B3-3。
2. loader 默认 eval 与懒加载后不重新施加父模型模式，造成 epoch 1/resume 首轮与后续
   train epoch 的 BERT 模式不同。这是代码实际行为，不是由文档规定的合法恒 eval
   策略。

## 真实调用链

阶段 2 的实际顺序是：

1. `build_model()` 构造 `BertTextEncoder`，此时 `_bert is None`，BERT 不属于父模型
   `state_dict()`。
2. `build_optimizer()` 只收集当前 `requires_grad=True` 的参数。
3. `train_epoch()` 首先执行 `model.train()`。
4. 第一个训练前向进入 `BertTextEncoder.forward()` 后才调用
   `AutoModel.from_pretrained()`。该调用返回 eval 模式的 BERT；随后只执行
   `requires_grad=False`，没有执行 `bert.train(self.training)`。
5. `evaluate()` 执行 `model.eval()`，已物化 BERT 随之 eval。
6. 后续 `train_epoch()` 执行 `model.train()`，因为 BERT 已在模块树中，它会传播为
   train。
7. resume 在模型未物化时执行 `load_state_dict(..., strict=False)`，然后进入
   `train_epoch()`；第一个前向加载 eval BERT，因此 resume 首轮再次使用 eval。

生产 B0 日志第 1 行开始阶段 2，第 2 行首次加载 BERT，第 184 行完成 epoch 1，第
368 行完成 epoch 2；训练段内只加载一次。历史 resume smoke 日志则依次为恢复、开始、
加载 BERT、epoch 2。日志证明上述加载时点真实发生，模式由真实 loader 探针和父模型
状态直接判定，不依赖 `evaluate()` 汇总值。

推理路径的 `load_generator_checkpoint()` 会先物化 BERT 再做严格加载，之后调用
`generator.eval()`，因此本调查的训练期首轮差异不改变该推理入口最终 eval 的结论。

## CPU 最小可复现

实现位于 [audit_text_encoder_lifecycle.py](../../scripts/audit_text_encoder_lifecycle.py)，
配置为 [text_encoder_lifecycle.yaml](../../configs/training/text_encoder_lifecycle.yaml)，
测试为 [test_text_encoder_lifecycle_audit.py](../../tests/test_text_encoder_lifecycle_audit.py)。

harness 使用：

- transformers 的真实 `BertModel` 实现和真实本地 save/load；
- 临时目录中的小型随机 BERT 权重；
- 确定性离线 tokenizer；
- 真实 `WhisperAudioEncoder.forward` 投影、真实 `BertTextEncoder`、真实
  `AlignmentEmbedding`、`FusionTransformer`、`VQVAE` 和完整
  `BlendshapeGenerator.train/eval/forward`；
- 满足父模型长度契约的 CPU 合成 batch。

只 mock `AutoModel.from_pretrained` 的外层参数传递，使每次加载仍实际执行临时本地
`BertModel.from_pretrained(local_files_only=True)`；没有网络访问。

正式修订产物：

- [result.json](../../outputs/text_encoder_lifecycle_round1/result.json)
- `outputs/text_encoder_lifecycle_round1/config.json`
- `outputs/runs/training/text_encoder_lifecycle_round1/hydra-loader-correction/`

初版错误结果保存在
`outputs/text_encoder_lifecycle_round1/result.superseded-pre-loader-correction.json`，
文件内已标记 `superseded=true`、`superseded_by=ACK-LOADER-CORRECTION`，不再作为结论
依据。

## Loader 与模式证据

临时本地 save/load 探针：

| 状态 | training |
|---|---:|
| 保存前的真实小型 BertModel | true |
| 本地 `from_pretrained(local_files_only=True)` 返回 | false |

真实父模型生命周期：

| 时点 | 父模型 train | TextEncoder train | BERT train | BERT 全冻结 | 投影可训练 | VQ-VAE train |
|---|---:|---:|---:|---:|---:|---:|
| 构造后、首次前向之前 | true | true | 未加载 | 未加载 | true | false |
| 首次 train 前向之后 | true | true | **false** | 39/39 | true | false |
| `evaluate()` 后 | false | false | false | 39/39 | true | false |
| 后续 `train()` 后 | true | true | **true** | 39/39 | true | false |

首次 train 前向和后续 train 前向在同一组权重下也产生明显差异：

| 对照 | 最大绝对差 |
|---|---:|
| 预物化后 train vs 首次 train 前向懒加载 eval | 0.487531 |
| 首次 train 前向 eval vs 后续 train 前向 train | 0.496821 |
| 强制 BERT eval vs 已物化后的 train | 0.487531 |
| 相同模式、相同 seed 的重复调用 | 0.0 |
| eval 相同输入的重复调用 | 0.0 |

前两项是本次核心故障证据。最后两项说明差异不是同一模式内的非确定性抖动。

## Dropout 来源区分

BERT dropout 和 Fusion dropout 都能单独造成输出变化：

| 对照 | 不同 seed 最大绝对差 |
|---|---:|
| 仅 BERT train、Fusion eval | 0.036930 |
| BERT eval、仅 Fusion train | 1.468440 |

因此不能把输出变化笼统归因给 Fusion dropout，也不能只观察到 train/eval 差异就宣称
BERT 有问题。本调查的故障是 **BERT 是否启用 dropout 在同一训练入口的首轮和后续轮次
不同**；契约允许 BERT train 模式 dropout，但不允许这一模式由“是否已经懒加载”
偶然决定。

## Resume 一致性

用同一真实父模型、同一 checkpoint 比较：

| 路径 | BERT 模式 | 与连续 epoch 2 的最大绝对差 |
|---|---|---:|
| continuous epoch 2 | train | 基准 |
| resume 第一篇训练前向 | eval | 0.520465 |
| resume 后再次调用 `train()` | train | 0.0 |

backward 后 BERT 梯度张量数为 0，证明差异不是 BERT 更新。额外执行一次
`model.train()` 后输出与连续 epoch 2 相同，说明差异直接来自首次加载后没有传播父
模式。

生产 smoke epoch 1→2 的非 BERT 可训练状态摘要从 `94e35362…` 变为 `41a17d29…`，
证明第二轮真实发生训练更新；BERT 摘要两轮都不变。生产 B0 epoch 1、epoch 2 的训练
loss 分别为 5.4628、4.8273，且第一次加载后没有重复加载，支持同一进程从 BERT eval
首轮进入 BERT train 后续轮次。

## 恢复权重遗漏与生产到达性

resume 在 BERT 未物化时 `strict=False` 加载，会报告 199 个生产 unexpected keys；
在小型 harness 中对应 39 个 BERT keys。这不是模式差异本身，而是独立的第二个机制。

故障注入将 checkpoint 中实际使用的 BERT 层权重改变 1.0。该权重被 canonical resume
静默忽略；忽略后与 train 模式修复的 resume 最大差为 0，与预先物化后严格恢复故障
权重的输出最大差为 0.109820。因此“resume 忽略不同 BERT 权重”具备可观察后果。

但生产到达性没有成立。只读核对现有三个 checkpoint：

| checkpoint | BERT 键数 | 与本地缓存最大差 | BERT 摘要 |
|---|---:|---:|---|
| smoke epoch 1 | 199 | 0.0 | `001d2147…` |
| smoke epoch 2 | 199 | 0.0 | `001d2147…` |
| 生产 `generator_final.pt` | 199 | 0.0 | `001d2147…` |

本地缓存修订为 `8f23c25b06e129b6c986331a13d8d025a92cf0ea`。全部 checkpoint 的 199
个 BERT 张量均与该缓存逐项相等。它们与重新加载的基准相同，因此本轮实际 resume
没有因“忽略 BERT 权重”产生第二层差异；已证的主要实际差异仍是首个 epoch 的 eval
模式。

## 既有报告关系

[training-smoke-validation.md](training-smoke-validation.md) 与
[cloud-full-training-run.md](cloud-full-training-run.md) 已记录 BERT 懒加载造成
严格加载 unexpected keys。本轮新增并修正的是生命周期的模式部分：

- 旧报告没有区分 `requires_grad=False` 与模块 `.training`；
- 本轮真实 loader 探针确认加载返回 eval；
- 首次训练与后续训练因此存在实际模式切换，resume 首个训练 epoch 也会重现。

## 未知根因与过拟合

| 项目 | 本轮判断 |
|---|---|
| 首次训练/后续训练 BERT 模式不一致 | **已证**；真实 loader + 状态 + 输出差分 |
| resume 首轮再次进入 eval | **已证**；真实状态 + 与连续流程的输出差分 |
| 历史 train/val 差异中的未知根因比例 | **`not_estimable` / `null`**；本轮不能构造有意义的份额 |
| BERT 生命周期对历史差异的量化贡献 | **未估计（null）** |
| “BERT dropout 导致过拟合” | **未证**；只证模式会改变正则路径 |
| “resume 漏恢复不同 BERT 权重导致历史差异” | **未证**；现有权重没有不同 |

历史 val−train gap 仍可能叠加 Fusion dropout、优化、容量、数据、标签及其他因素。
本轮没有进行生产逐 batch 因果重放、完整 12 层 BERT 的 train/eval A/B 或重新训练，
不能给出这些因素的排序。

## 验证与限制

实际通过：

```text
pytest tests/test_text_encoder_lifecycle_audit.py -q
7 passed

ruff check scripts/audit_text_encoder_lifecycle.py \
  tests/test_text_encoder_lifecycle_audit.py
All checks passed

ruff format --check scripts/audit_text_encoder_lifecycle.py \
  tests/test_text_encoder_lifecycle_audit.py
2 files already formatted

pyright scripts/audit_text_encoder_lifecycle.py \
  tests/test_text_encoder_lifecycle_audit.py
0 errors, 0 warnings, 0 informations
```

正式命令：

```bash
.venv/bin/python scripts/audit_text_encoder_lifecycle.py \
  training=text_encoder_lifecycle \
  hydra.run.dir=outputs/runs/training/text_encoder_lifecycle_round1/hydra-loader-correction
```

修订产物的输入源码 fingerprint 在运行前后一致。`text_encoder.py` 为
`955f7d85…`，`model.py` 为 `bd47b8bd…`，`train_transformer.py` 为
`6427dde9…`，`train_vqvae.py` 为 `bff4b9bb…`，修订脚本为 `ce3b0678…`，测试为
`c01b4cc1…`。

限制是：生命周期 harness 的小型 BERT 只有 2 层，生产冻结 BERT 为 12 层；生产
历史进程没有逐 batch 记录 `bert.training`。模式在生产中的到达性由真实 loader 行为、
调用顺序、生产日志和 checkpoint 张量共同支持。本轮没有修改生产代码，也没有实施
“加载后把 BERT 设置为父模型当前模式”的候选修复。

## 后续修复状态

2026-10-21，`ACK-BERT-FIX-401` 已按“懒加载成功后令 BERT 同步父模型当前模式”修复
上述生命周期问题。修复没有改为恒 eval，没有改变 `requires_grad` 规则，也没有修改
历史 checkpoint 或旧调查产物。正常 eval 推理输出在修复前后保持同一指纹；影响范围
收口到冷启动首个训练 epoch 与每次 resume 首 epoch，不承诺过拟合改善。

旧结果继续作为修复前证据保留在
`outputs/text_encoder_lifecycle_round1/result.json`。修复后的结论、红绿证据和 RNG
控制见[BERT 文本编码器生命周期修复](text-encoder-lifecycle-fix.md)；新正式产物位于
`outputs/code_checks/training/text_encoder_lifecycle_fix_round1/`。新复现应运行更新后的
[audit_text_encoder_lifecycle.py](../../scripts/audit_text_encoder_lifecycle.py)，
并为 `training.text_encoder_lifecycle.root` 指定新的隔离目录，避免覆盖旧结果。
