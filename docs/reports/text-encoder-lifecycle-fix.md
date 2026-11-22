# BERT 文本编码器生命周期修复

日期：2026-10-21。任务：`ACK-BERT-FIX-401`。审查基线：
`ba1c841`。本轮只修复阶段 2 的 BERT 懒加载模式传播，没有启动训练、下载模型、
使用 GPU、提交或切换分支。

## 结论

`BertTextEncoder` 在 BERT 懒加载成功后执行
`bert.train(self.training)`，把真实 `from_pretrained` 默认返回的 eval 模式同步为
父模型当前模式。修复没有把冻结 BERT 改成恒 eval，也没有改变任何
`requires_grad` 规则。

修复后：

- 父模型 train 后首次懒加载，BERT、文本编码器、Fusion 均为 train；
- 父模型 eval 后首次加载或后续切换，BERT 为 eval；
- 父模型再次 train 后，已物化的 BERT 继续通过模块传播切回 train；
- 同权重、同输入和受控 RNG 下，首次懒加载与预物化 train 输出相同；
- 连续 epoch 2 与 resume 首 epoch 输出相同；
- 正常 eval 推理的修复前、修复后输出指纹相同；
- BERT 参数仍全部 `requires_grad=False`，投影层仍可训练，VQ-VAE 仍恒 eval。

影响范围只包括阶段 2 冷启动首个训练 epoch 和每次 resume 的首个训练 epoch 的
BERT dropout 模式。已物化后的后续 train、正常 eval 推理和参数冻结规则不变。
本轮没有估计历史 train/val gap 的因果份额，也没有证明或声称过拟合改善。

## 修复前红灯

先新增生命周期目标回归，再在未修改生产代码时运行：

```text
.venv/bin/python -m pytest tests/test_text_encoder_lifecycle_fix.py \
  -q -p no:cacheprovider
3 failed, 2 passed
```

失败项直接命中用户描述的故障：

- train 首次懒加载后 `bert.training=False`；
- lazy train 与 preloaded train 最大绝对差约 `0.9291`；
- resume 首轮 `bert.training=False`。

完整输出保存在
[pytest-before-fix.log](../../outputs/code_checks/training/text_encoder_lifecycle_fix_round1/pytest-before-fix.log)。

## 修复后证据

正式审计产物为
[result.json](../../outputs/code_checks/training/text_encoder_lifecycle_fix_round1/result.json)，
`complete=true`，全部九项验证为 true。

| 检查 | 结果 |
|---|---:|
| 真实本地 `save_pretrained` 源模型 training | true |
| 真实本地 `from_pretrained` 返回 training | false |
| 父 train 首次懒加载后 BERT training | true |
| 父 eval 后 BERT training | false |
| 后续父 train 后 BERT training | true |
| 首次 train 与后续 train 最大绝对差 | `0.0` |
| lazy train 与 preloaded train 最大绝对差 | `0.0` |
| 连续 epoch 2 与 resume 首 epoch 最大绝对差 | `0.0` |
| 每次 train 可重复输出最大绝对差 | `0.0` |
| BERT 梯度张量数 | `0` |

小型真实 BERT 有 39 个参数张量；39 个全部冻结。投影层保持可训练。审计脚本同时
保留独立问题的证据：resume 在当前 BERT 尚未物化时使用 `strict=False`，仍会得到
39 个 BERT unexpected keys；故障权重注入仍可证明该遗漏能静默忽略 BERT 权重。
该问题是独立的 `strict=False` 恢复路径问题，本轮没有修改。

## 正常 eval 输出不变

修复前后使用同一组父模型和 BERT 权重、同一个 seed 与输入，比较“懒加载 eval”和
“预物化 eval”两条路径：

| 产物 | lazy SHA256 | preloaded SHA256 | 最大绝对差 |
|---|---|---|---:|
| [修复前](../../outputs/code_checks/training/text_encoder_lifecycle_fix_round1/normal-eval-before-fix.json) | `30054427...f64b61` | `30054427...f64b61` | `0.0` |
| [修复后](../../outputs/code_checks/training/text_encoder_lifecycle_fix_round1/normal-eval-after-fix.json) | `30054427...f64b61` | `30054427...f64b61` | `0.0` |

两个 JSON 文件逐字节相同。该对照覆盖了正常 eval 推理路径；生产推理仍是
`generator.eval()` 后运行。

## RNG 控制

审计脚本在每次真实本地 `from_pretrained` 前后保存并恢复 Python、NumPy 和 Torch
CPU RNG 状态。每次前向也按 seed 重设三个随机源，结束后恢复调用方状态。这样
lazy/preloaded、连续/resume 的比较只反映模型模式与权重，不把 HF loader 构造模型
时的随机初始化副作用误当成生命周期差异。

## 实施与历史边界

生产改动只有
[text_encoder.py](../../src/models/text_encoder.py) 懒加载完成后的模式同步一行。
原有严格冻结、投影和 VQ-VAE 生命周期未改。`state_dict()` key 与张量布局不变，
因此既有 checkpoint 不需要转换；本轮没有写任何生产 checkpoint。

旧调查
[text-encoder-lifecycle-investigation.md](text-encoder-lifecycle-investigation.md)
和旧结果 `outputs/text_encoder_lifecycle_round1/result.json` 保留为历史证据，旧
结果 SHA256 仍为
`1d4e17b3df3d3b85a6276752e2ca556adc6014ad582fe17560d66c4ed5c5fe46`。
旧结论描述修复前行为，本轮没有覆盖它。

## 复现命令

```bash
.venv/bin/python -m pytest \
  tests/test_text_encoder.py \
  tests/test_text_encoder_lifecycle_audit.py \
  tests/test_text_encoder_lifecycle_fix.py \
  -q -p no:cacheprovider

HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
.venv/bin/python scripts/audit_text_encoder_lifecycle.py \
  training=text_encoder_lifecycle \
  training.text_encoder_lifecycle.root=<新的隔离目录> \
  hydra.run.dir=<新的隔离目录>/hydra
```

正式审计脚本拒绝覆盖已有 `result.json`。重放时使用新的隔离 root。

## 验证范围

本轮实际执行 CPU 小型真实 BERT、真实本地 save/load、真实父模型前向与反向、
相关 pytest、定向 Ruff/format 和 Pyright。最终文本生命周期相关的 24 项测试全过；
父模型与推理 API 的 `tests/test_model.py`、`tests/test_inference_api.py` 另有
56 项通过。未运行真实训练、真实 BERT-zh 训练前向、GPU、历史验证集重放或全 epoch
重训，因此不提供历史差异或生产质量的定量改善。
