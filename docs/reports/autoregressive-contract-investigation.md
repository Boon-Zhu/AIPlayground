# 自回归契约与验证聚合代码排查

日期：2026-10-20。源码基线：`f21b19012f6d06aaa4cf7a39b8152963fa452fc0`。
范围：CPU 离线差分与反例，不训练、不修改生产代码、权重、数据或旧产物。

## 与受控扩容的关系

建议并行准备数据和排查代码；无需等待扩容训练完成才开始代码审查。
本轮发现验证聚合缺陷，建议在正式扩容对照开始前修正并统一两个实验组的评估口径。
素材生产、预处理、分组清单准备可以继续。该缺陷不是自主生成退化的已证根因。
本轮仅调查，修复与采用哪一种全局加权口径留待讨论。

## 问题一：教师强制和自主生成的实现契约

限定检查：同一音频和历史下完整教师强制与逐前缀 logits 是否一致；
未来离散码和被掩蔽的 memory 是否影响当前预测；
真实 generate 是否与独立逐码 argmax 循环及完整 VQ-VAE 解码一致；
train/eval 切换是否改变冻结 VQ-VAE 状态。

测试采用小型随机权重、真实主模型/Fusion Transformer/VQ-VAE；
BERT 加载用离线桩，音频输入为合成特征，仍调用真实音频投影/插值，不运行 Whisper 提取。
通过去掉因果掩码、取消右移、错误启用 VQ-VAE EMA 的局部故障注入验证检测能力。
这检验实现契约，不代表真实权重、长序列、GPU 精度和预训练编码器已全面排除 bug。
实际 9 项测试通过：完整/逐前缀 logits 最大差约 3.58e-7，
未来离散码和 memory padding 扰动对当前 logits 的影响为 0，
生成离散码及完整解码逐元素一致，冻结参数/缓冲未漂移；三个故障注入均被捕获。
结果见配套[独立复核](autoregressive-contract-review.md)及
`outputs/code_checks/training/autoregressive_contract_round1/revised_contract.json`。

独立复核发现初版 memory 扰动测试没有实际传入扰动值；已修正为向 Fusion
直接传入修改后的 memory，并增加取消掩码时扰动必须可见的敏感性断言。
旧 `worker.json` 保留为修订前记录，该项的最终证据以 `revised_contract.json` 为准。

## 问题二：验证结果是否依赖 batch 划分

**已复现代码缺陷。** `src/training/train_transformer.py:346` 开始计算批内
CE、velocity 和指标，它们分别按有效码、有效帧对、有效帧归一化；
随后第 365–373 行用该 batch 的样本数加权，再除总样本数。
有效长度不同时，这既不是全局有效位置平均，也不是严格的逐样本等权平均。
同一批固定预测仅改变 batch 大小或样本顺序，验证结果就可能变化。

实际反例通过原 `evaluate`、`multimodal_collate`、CE、velocity 和指标函数；
仅将预测器替换为固定 logits，真实 VQ-VAE 参数置零，确保 velocity 为零以隔离聚合。
不修改生产函数、不执行 optimizer.step，不需要真实权重或 GPU。

四个样本：两条长样本各 30 个有效离散码，两条短样本各 3 个。
固定候选 A 的长样本 CE=0.1、短样本 CE=2；候选 B 所有位置 CE=0.8。

| 验证划分 | A 的验证 loss | B 的验证 loss | 更低者 |
|---|---:|---:|---|
| batch=1 | 1.0500000 | 0.8000000 | B |
| batch=2，长长/短短 | 1.0500000 | 0.8000000 | B |
| batch=2，长短/长短 | 0.2727273 | 0.8000000 | A |
| batch=4 | 0.2727273 | 0.8000000 | A |

等样本平均的 A 是 `(0.1+0.1+2+2)/4=1.05`；
全局有效码平均是 `(60*0.1+6*2)/66=0.2727273`。
两种目标各有解释，但都不应由物理 batch 划分隐式决定。
将四条样本的有效长度全部改为 30 后，所有 batch 大小恢复一致，形成负对照。

第 494–497 行按此 `val_metrics["loss"]` 选择 best.pt，因此反例证明其具有改变
候选选择的能力。它不直接更改反向传播；本轮没有证明历史 best 排序实际改变、
训练损失下降是伪象，或该聚合问题导致自主生成失败。
`feature/training` 的训练入口、losses、metrics 与本轮 HEAD 的 Git blob 相同。

## 保存的真实预测：影响范围检查

对上一轮 B0/R1 的 41 条准入验证首窗口，保持每条已保存的教师强制 CE 不变，
按当前公式重聚合（只做 CPU 算术，没有重新推理）：

| 权重 | batch=1 | batch=8 | batch=32 | batch=41 |
|---|---:|---:|---:|---:|
| B0 | 4.680099 | 4.670932 | 4.681443 | 4.683897 |
| R1 | 4.700689 | 4.700820 | 4.711460 | 4.714105 |

这组小样本上变动较小且 B0/R1 相对次序没有反转。它不是全量验证，
只含 CE，不能用于推算历史总 loss 或重新选择 checkpoint。
上一轮明确采用片段等权的诊断表不因此失效；缺陷位于生产验证的混合聚合规则。

## 复现与证据

- `tests/test_validation_aggregation_audit.py`：反例、等长度对照和预期不变性。
- `outputs/code_checks/training/autoregressive_contract_round1/validation_aggregation.json`：
  18 条实际 evaluate 记录、解析参考值、源码及测试 SHA256。
- `outputs/code_checks/training/autoregressive_contract_round1/saved_cohort_aggregation.json`：
  原结果文件 SHA256、片段 ID、有效码数、逐片段 CE 及重聚合值。
- `tests/test_autoregressive_contract_audit.py`：问题一的契约与故障注入检查。

```bash
.venv/bin/python -m pytest tests/test_validation_aggregation_audit.py -q --runxfail
```

上述命令实际结果为 **1 failed、2 passed**，失败点为固定预测在 batch=1 与
batch=4 的 loss 不同。该失败是本轮保留的诊断证据。
默认运行将尚未修复的不变性测试标记为 strict xfail，不冒充已修复。
修订后两个新增测试文件联合运行结果为 **11 passed、1 xfailed**；
Ruff、format 和定向 Pyright 均通过，修订产物中源码指纹与工作区一致。
后续修复应先选择全局有效位置平均或逐样本平均，分别累计 CE/velocity/物理指标
所需的分子与分母，随后将该不变性测试转为普通回归测试。
不要只把当前乘数从样本数换成有效码数，因为其他分量使用不同的有效位置数。

既有短片段 Decoder 补零边界、弱辅助梯度与位置长度敏感性不是本轮新发现，
仍以各自原报告的证据边界为准。

## 2026-10-20 修复追加（ACK-FIX-301）

以上“问题二”及其 batch=1/2/4 数据是修复前历史诊断，继续保留为原始事实。
阶段 2 的 `evaluate` 已改为全局有效位置平均：CE/accuracy 使用有效码数，
MSE/MAE 使用有效帧数×52，velocity 使用有效相邻帧对数×52；各分量先累计原始
分子/分母，最后按配置权重组合 loss。零有效 batch 不进入分母。

修复后的复现命令为：

```bash
.venv/bin/python -m pytest \
  tests/test_validation_aggregation_audit.py \
  tests/test_validation_aggregation.py -q
```

当前结果为 **12 passed**。旧 `autoregressive_contract_round1` 证据没有被覆盖；
本轮 red/green、源码与测试指纹保存在 `outputs/code_checks/training/validation_aggregation_fix_round1/`。
历史 best 和旧 val loss 不能与新口径直接比较，修复也没有追溯改选历史权重。
完整结论见[阶段 2 验证聚合修复](validation-aggregation-fix.md)。
