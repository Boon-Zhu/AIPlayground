# 自回归契约与验证聚合：独立复核

日期：2026-10-20。对应任务：`ACK-REVIEW-202`。审查基线：
`f21b19012f6d06aaa4cf7a39b8152963fa452fc0`。本轮只做 CPU 只读检查和离线
差分测试；未训练、未下载模型、未修改 `src/`、权重、缓存或既有报告。

## 审查范围与文件差异

实际训练入口为 [`src/training/train_transformer.py`](../../src/training/train_transformer.py)，
当前检出没有任务说明中提到的 `src/training/transformer_epoch.py`。训练循环位于
该文件的 `train_epoch`，验证入口位于 `evaluate`，二者分别调用
[`losses.py`](../../src/training/losses.py) 和
[`metrics.py`](../../src/training/metrics.py)。

核对过的核心路径为 [`model.py`](../../src/models/model.py)、
[`fusion.py`](../../src/models/fusion.py)、[`vq_vae.py`](../../src/models/vq_vae.py)、
训练入口、损失、指标和 [`dataset.py`](../../src/data/dataset.py) 的窗口/collate
实现。`feature/training` 与当前 `HEAD` 中训练入口、`losses.py`、`metrics.py`
的 Git blob 相同。

契约测试的精确运行边界是：文本 tokenizer/BERT 加载使用离线 mock；
`WhisperAudioEncoder.extract` 和真实 Whisper 编码没有运行；测试把确定性随机
的 1280 维特征直接送入真实的 `WhisperAudioEncoder.forward` 投影和插值，再经过
真实 Fusion Transformer 与 VQ-VAE。因此，worker 报告中“text/Whisper stubs”
的概括不够精确，不能据此声称 Whisper 提取链路被测试。

## 教师强制、因果 mask 与生成

静态实现与计划中的契约一致：

| 契约 | 实现 | 静态结论 |
|---|---|---|
| 教师强制右移 | `model.py` 第 99–108 行：`[start, code_emb[:, :-1]]`，目标 logits 从码块起点切片 | 位置 `i` 使用码目标 `0..i-1` 和 start，预测目标码 `i` |
| 码块因果 | `fusion.py` 第 81–94 行：`triu(..., diagonal=1)` 后打开音频块，并让码查询可看全部音频 | 码位置看不到未来码；音频块双向；音频查询看不到码块 |
| 生成逐码推断 | `model.py` 第 187–205 行：每次仅追加 argmax 码的码嵌入 | 第 `k` 步的码序列是前缀 `0..k-1`，与训练右移语义一致 |
| 末端解码 | `model.py` 第 207–215 行及 `vq_vae.py` 第 405–414 行 | 生成码按实际长度查码本并调用完整 VQ-VAE Decoder |

冻结主模型的 CPU 差分测试已验证这些关系。修订后的测试文件 SHA256 为
`3fdb03138921aa455baa1439ed848a1a7dab287a25865a335ee3547beb1f25c3`。
默认运行：

```text
.venv/bin/python -m pytest tests/test_autoregressive_contract_audit.py \
  -q -p no:cacheprovider
9 passed
```

正式修订产物为 `outputs/code_checks/training/autoregressive_contract_round1/revised_contract.json`
（SHA256 `d9bfb96009734d8d73591d474637d0c8326852976bd5f8fb8d6baa36662bacb0`）。
其状态为 `completed`、`missing_cases` 为空，六个契约检查和三个故障注入均
完整；实测 source hash 与工作区逐项匹配，测试 hash 为上列 `3fdb…`。
旧 `worker.json` 保留为修订前历史记录，不能替代最终契约证据。

观测结果如下（小型随机权重、CPU、float32）：

- 完整教师强制 logits 与逐前缀真历史前向的末位置 logits：码长 3/7/10 的
  最大绝对差分别为 `2.38e-7`、`3.58e-7`、`3.58e-7`，均低于 `2e-6`。
- 修改未来码后，未来扰动检查的绝对差为 `0.0`。
- 取消因果 mask 的故障注入产生 `6.44e-3` 的提前泄漏；取消右移产生
  `3.56e-1` 的前缀差异，说明检测器具备红色的故障识别能力。
- 独立逐码 argmax 循环与 `generate_codes` 逐元素相等，生成 Blendshape 与
  完整 VQ-VAE 解码相等，重复调用也精确一致；测试长度为 4 个码，并非 30 码。
- `train()` 不改变冻结 VQ-VAE 的 `state_dict`，参数均不需要梯度；直接让
  VQ-VAE 进入训练并执行前向会改变状态，说明状态比较器不是恒真。

这里没有发现教师强制右移、因果 mask 或生成循环的静态实现 bug。上述证据也
不覆盖真实权重、长序列、GPU 数值路径或预训练 Whisper；不能据此宣称整个
主模型没有其他错误。已有的 Decoder 补零边界、弱辅助梯度和位置长度敏感性
属于前序报告已记录的局限，本轮没有把它们重新当作新根因。

### memory-padding 缺口已闭合

初版 worker 的 `_padded_memory_max_diff` 构造了 `changed_memory` 并修改其被
mask 的位置，却把原始 memory 送进两次前向，属于比较两次相同执行的证据缺口。
主代理已修订测试第 295–320 行：`changed_memory` 现在直接传给真实的 Fusion；
带 mask 时要求输出不变，取消 mask 时同一扰动必须产生大于 `1e-4` 的可见差异。
`revised_contract.json` 记录 `padded_memory_effect_max_abs=0.0`，同时敏感性
断言通过，因此该缺口已闭合。旧 `worker.json` 的 0 只保留为历史记录。

## 验证聚合缺陷

`evaluate` 对每个 batch 先由 `cross_entropy_loss` 求该 batch 的有效码平均，
由 `velocity_consistency_loss` 求有效相邻帧对平均，由
`compute_blendshape_metrics` 求有效帧/像素平均；随后在
`train_transformer.py` 第 365–373 行乘以该 batch 的样本数 `len(idxs)`，最后
除以总样本数。若 batch `b` 有 `n_b` 个样本、有效码总数为 `C_b`，样本 `i`
的有效码损失为 `L_i`，当前聚合等价于：

```text
global_CE = Σ_b [n_b / (N C_b)] Σ_{i∈b} c_i L_i
```

因此样本权重是 `n_b/(N C_b)`。当有效长度不同且 batch 组成不同，这个权重
既不是全局有效码平均 `Σ c_i L_i / Σ c_i`，也不是严格的逐样本等权平均
`mean_i(L_i)`。固定 batch 内仅调整样本顺序、且成员不变时，权重不变；改变
batch size，或让尾部非整批成员跨 batch 移动时，结果会改变。

实际反例使用原 `evaluate`、`multimodal_collate`、CE、velocity 和指标函数，
把预测器替换为固定 logits，并将真实 VQ-VAE 参数置零以令 velocity 恒为零。
两个 30 有效码长样本和两个 3 有效码短样本得到：

| 批次划分 | 候选 A loss | 候选 B loss |
|---|---:|---:|
| batch=1 | 1.0500000 | 0.8000000 |
| batch=2，长长/短短 | 1.0500000 | 0.8000000 |
| batch=2，长短/长短 | 0.2727273 | 0.8000000 |
| batch=4 | 0.2727273 | 0.8000000 |

候选 A 的长样本 CE 为 0.1、短样本 CE 为 2；候选 B 所有样本恒为 0.8。
等样本平均 A 为 1.05，全局有效码平均为 0.2727273。因此同一组固定样本仅
改变 batch 划分就能翻转候选优劣，且第 494–497 行用该 `val_metrics["loss"]`
选择 `best.pt`，确有改变 checkpoint 选择的可能。这不证明历史训练中的
best 实际翻转，也不证明反向传播或自主生成退化由该问题造成。

验证测试默认结果为 `2 passed, 1 xfailed`；使用 `--runxfail` 时预期不变性
断言实际失败，`1.0500000268 != 0.2727273405`，另有 2 项通过。Ruff、格式和
Pyright 检查均通过。现场 `aggregation_probe()` 与
`validation_aggregation.json` 的 18 条记录逐字段最大差为 `0.0`。

该反例实际变化的输出是 `loss` 和 `code_acc`；由于全零 VQ-VAE 解码器输出
恒定，`mse`、`mae`、`velocity_mae` 在这个特定反例中恰好相同。它们随
batch 组成改变是由相同的归一化结构导致的代数推论，但本轮没有为这三项
各构造一个变化的数值案例。修复前不应把“三项指标都已实测翻转”写入证据。

## 旧 41 段准入首窗口的复核

`saved_cohort_aggregation.json` 从
`outputs/train_val_history_round1/{B0,R1}/results.json` 读取已保存的逐片段
教师强制 CE，保持原有真值和预测不变，只按当前公式重新聚合。我用独立
Python 算式重算，源文件 SHA256 与片段数、有效码数一致；`clips` 顺序与
`selected_pair_ids` 的产物顺序相同。这个顺序是旧对照产物的顺序，不能据此
假定它等于任意生产 `evaluate` 数据集的遍历顺序。准入 41 段的 CE 为：

| 组 | batch=1 | batch=8 | batch=32 | batch=41 |
|---|---:|---:|---:|---:|
| B0 | 4.680099 | 4.670932 | 4.681443 | 4.683897 |
| R1 | 4.700689 | 4.700820 | 4.711460 | 4.714105 |

B0 在每个划分中都低于 R1，未出现相对排序反转；这不支持“上一轮最佳权重
已经因聚合公式选错”的强结论。它仍只覆盖 CE，覆盖的是 41 条准入首窗口，
不是全量验证集、总 loss、velocity 或历史逐 epoch 的 checkpoint 排名。
因此不能从这组数字估计历史 best 是否改变，也不能把该聚合问题归因于
过拟合。

## 严重性与主报告边界

| 发现 | 严重性 | 证据边界 |
|---|---|---|
| `evaluate` 的 batch 依赖聚合 | **中-高，实验评估缺陷** | 真实 loss/collate/evaluate 反例可翻转固定候选；不改变训练反向传播。新扩容对照开始前应统一全局权重口径；历史 best 是否翻转未证。 |
| memory-padding 测试证据 | **已闭合，无生产缺陷** | 修订 helper 真实传入扰动 memory，并验证取消 mask 时扰动可见；masked 输出差为 0。 |
| 右移/因果/generate/冻结 VQ-VAE | 未发现新 bug | 小型随机 CPU 契约通过；真实 checkpoint、长序列、GPU 和 Whisper 未覆盖。 |

主报告中的“已复现代码缺陷”“不直接更改反向传播”“不是自主生成根因”以及
“旧 41 段 CE 未反转”均应保留。主报告现已明确 batch 依赖应理解为批次成员
划分依赖，并注明初版 memory 证据缺口、修订 helper 和最终产物；无需继续
保留“待修”状态。

## 运行与未覆盖项

复审实际运行了两个修订测试文件的联合测试，结果为 `11 passed, 1 xfailed`
（本机独立运行 5.97 秒）；Ruff、格式检查和定向 Pyright 为 0 errors。
`--runxfail` 的预期失败仍保留为聚合缺陷的红色信号。未运行真实训练、GPU、
真实 Whisper `extract`、全量验证集，也没有重算历史所有 epoch 的 checkpoint
排序。后续若要采用聚合修复，应先明确全局有效位置平均或逐样本平均，并分别
累计 CE、velocity、Blendshape MSE/MAE 所需的分子与分母；只把一个乘数改成
有效码数会错误地混用不同分母。
