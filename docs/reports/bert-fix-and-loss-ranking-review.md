# BERT 生命周期修复与 fixed-candidate loss 排序独立复核

日期：2026-10-21。任务：`ACK-REVIEW-403`。审查基线：`ba1c841`。
范围限定为 A 线 BERT 生命周期修复及相关回归、B 线已保存候选与 CE/total 补表的
独立核算、文档索引和最终范围/哈希检查。没有训练、下载、GPU 推理、重新生成
TF/free logits、新增候选、新增接缝实验或提交。

## 结论

**在收窄后的任务范围内，两线均可放行。** A 线真实 HF loader 的 eval 默认模式会在
懒加载后同步到父模型当前 train/eval 模式，参数冻结规则未改；cold、warm、eval、
再次 train 和 resume 首轮回归通过。B 线实际调用生产 CE/STE velocity 前向与独立
物理评分，候选张量、truth 参照、CE/total 补表和现有复算器均通过独立核算。

放行不把任何结果提升为过拟合的因果证明。B 线的循环移位结果包含首尾接缝，
均值 logits 是使用整段有效信息的离线控制，TF 均值仍受真值历史条件影响；
这些候选都不是生产策略。只有后续改变监督并受控重训，才可能回答 velocity 项是否
导致训练行为变化。

## A 线：BERT 懒加载模式同步

生产修复只有 [text_encoder.py](../../src/models/text_encoder.py) 中的模式传播：
`AutoModel.from_pretrained` 返回后执行 `bert.train(self.training)`。
`freeze=true` 仍只把 BERT 参数设为 `requires_grad=False`，投影层保持可训练；
没有改为恒 eval，也没有改变 checkpoint key 或张量布局。

独立执行的三文件回归为 **24 passed**：

```text
.venv/bin/python -m pytest tests/test_text_encoder.py \
  tests/test_text_encoder_lifecycle_audit.py \
  tests/test_text_encoder_lifecycle_fix.py -q -p no:cacheprovider
24 passed in 4.56s
```

另行用现有 fake loader 检查了 `freeze=false` 分支：父模块 eval 首次加载后 BERT
为 eval，所有 BERT 参数仍可训练，父模块 train 后 BERT 同步为 train。

正式修复产物 `outputs/code_checks/training/text_encoder_lifecycle_fix_round1/result.json` 的
`complete=true`：

- 真实本地 `save_pretrained` 源模型为 train，`from_pretrained` 返回 eval；
- 父 train 首次懒加载后 BERT 为 train；
- 后续 eval/train 继续随父链切换；
- lazy 与 preloaded train 最大绝对差为 `0.0`；
- 连续 epoch 2 与 resume 首轮最大绝对差为 `0.0`；
- BERT 参数全冻结、梯度张量数为 0，投影仍可训练；
- 正常 eval 修复前后输出 SHA256 相同。

旧调查与旧结果未覆盖。旧 `outputs/text_encoder_lifecycle_round1/result.json`
SHA256 仍为
`1d4e17b3df3d3b85a6276752e2ca556adc6014ad582fe17560d66c4ed5c5fe46`。

resume 在 BERT 未物化时仍使用 `strict=False`，这会静默忽略不同 checkpoint 中的
BERT 键；该问题已保留并明确标为未修复。当前生产 checkpoint 的 BERT 与本地缓存
逐张量相同，因此本轮实际 `cold/warm/resume` 等价没有受第二类权重差异污染。

## B 线：fixed-candidate loss 与物理排序

B 线只读取 `outputs/train_val_history_round1` 已保存的 TF/free logits、truth 和
准入清单，加载 B0/R1 冻结 VQVAE 后比较四个候选：original、循环移位 1、循环移位 3、
有效段 logits 时间均值广播。没有重新运行 BERT 或 Fusion。

真实完整窗口口径正确：

- 主分析 `common_30`：每组 28 条准入验证片段，B0/R1 共 56 clip；
- `all_valid`：每组 41 条，13 条不足 30 码，另报；
- 原 45 段全集另有 29 条完整 30 码窗口，不能与准入 41 或 45 混称完整窗口。

每组保存 41 clip × TF/free × 4 候选 = 328 条候选轨迹，两组共 656 条；truth-code
参照两组共 82 条。候选均先从完整 30 码 decoder 解码，再只在前 `3*valid_codes`
帧评分。短段无效尾未被候选变换改写，但 decoder 的双边卷积仍允许尾部影响有效
前缀，报告已明确这一边界。

独立审阅并执行
[verify_results.py](../../outputs/loss_ranking_round1/verify_results.py)：

- 它没有导入或调用主审计脚本的损失/物理评分函数；
- CE 从保存 logits 用 `F.cross_entropy` 单独重算；
- 硬码自行 argmax，VQVAE 从 checkpoint 重新解码；
- full-52/口部 velocity、MSE、Pearson 和振幅均独立计算；
- 重算 656 个候选与 82 个 truth 参照，未访问缺失行；
- CE 最大差 `9.54e-7`、velocity 最大差 `5.59e-9`；
- 候选预测最大差 `5.36e-7`、truth 参照最大差 `5.66e-7`；
- 93 个直接输入 SHA256 全部匹配，变换、无效尾和状态检查无错误。

该执行实际返回 `complete=true`，B0/R1 各 328 条候选、主集各 28 条、全集各 41 条。

### CE/total 补表独立核算

短算式
[verify_ce_total_supplement.py](../../outputs/bert_loss_review_round1/verify_ce_total_supplement.py)
只读取已完成的 `candidate_rows`，逐 clip 对四候选的 6 个 pair 比较 CE 与 total
变化方向，并重算 winner、mean-broadcast 差值和 strict 反例交集。结果写入
[ce_total_independent.json](../../outputs/bert_loss_review_round1/ce_total_independent.json)。

| 组 / 父分支 | CE-total pair 同向 | winner 相同 | total 下降 clips | strict 反例 | strict 且 total 下降 |
|---|---:|---:|---:|---:|---:|
| B0 TF | 168/168 | 28/28 | 12/28 | 15/28 | 6/15 |
| B0 free | 168/168 | 28/28 | 18/28 | 4/28 | 1/4 |
| R1 TF | 168/168 | 28/28 | 17/28 | 16/28 | 7/16 |
| R1 free | 168/168 | 28/28 | 20/28 | 1/28 | 0/1 |

四行与 worker 补表逐字段一致，`supplement_mismatches=[]`。这说明在当前四个固定
候选上，加入 production velocity 没有改变 CE 的候选排序；它不说明任意候选、
任意训练步或梯度更新中 total 必然等同 CE。

### 52 维训练项与口部评价

生产 velocity consistency 是 30 FPS、全部 52 维的一阶差分 L1；训练物理表要求同时
保留这一指标和口部 27 通道的 velocity、振幅、10 Hz 中心化 MSE、Pearson。两者用途
不同，也没有被替换或混算。独立复算确认每行 production `velocity` 与
`physical_velocity_mae_52` 一致。

因此，即使 52 维 velocity 下降，也不能推出口部位置、振幅或相关性改善。当前结果中
固定码 logits 均值广播在 B0/R1 的 TF 分支 28/28 个完整窗口上降低 velocity，却产生
15/28、16/28 个“velocity 更低、口部振幅不升、中心化 MSE 更差、Pearson 更低”的
strict 反例。该现象只支持目标口径可能错位，不能证明 velocity 项导致历史过拟合。

### 混杂、错位与证据边界

- 循环移位仅执行正向 1/3 码，且发生在有效段内部；结果同时包含时间错位和
  `last → first` 接缝。final 范围没有新增接缝拆分实验，因此移位结果只能作为
  含边界混杂的敏感性对照，不能解释为纯相位或纯时序效应。
- `mean_broadcast` 使用整段有效 logits 的均值，是离线事后控制；TF 版本的输入
  logits 本身又由各位置真值历史条件化，不能当在线可达策略，也不能据此把收益
  或损失单独归因给音频、历史或某条反馈错误。
- free 分支的候选在 argmax 后常塌缩为少量或单一硬码，部分 clip 没有可用于排序
  的不同候选 pair；报告保留了信息量，没有把塌缩 pair 当独立观测。
- B0/R1、TF/free 与候选比较是相关家族，只做 clip 内配对和描述性区间；
  没有把这些相关比较池化为独立样本。
- B 线仍是同一旧 checkpoint、同一批评测片段上的静态候选统计。它不能证明
  “过拟合由 CE/velocity 排名造成”，也不能估计增数据或更换损失后的收益。

## 静态检查与最终范围

定向检查对象包括 A 的生产/审计/测试文件、B 的主审计/测试/独立复算脚本，以及本轮
短算式。`ruff check` 通过，`ruff format --check` 为 9 files already formatted；
`pyright` 为 0 errors、0 warnings、0 informations。B 的
`tests/test_loss_ranking.py` 独立执行为 **6 passed**。

实际变更范围限定为：

- A：`src/models/text_encoder.py`、生命周期审计/测试与两份相关报告更新；
- B：`scripts/audit_loss_ranking.py`、配置、测试和 investigation 报告；
- review：本报告、`docs/README.md` 索引和
  `outputs/bert_loss_review_round1` 下的短算式与结果。

未运行真实训练、GPU、新 logits、全仓测试或新接缝实验。A 的 resume
`strict=False` 权重遗漏仍是独立未修复问题；B 的循环接缝仍是不可分解混杂。
除此之外，本轮没有发现会阻止当前修复与静态排序证据交付的 blocking 问题。
