# 单个历史离散码替换：独立复核

日期：2026-10-18。状态：实现与正式产物复核完成。本轮只复核冻结模型下的历史离散码替换诊断，不解码 Blendshape、不训练、不修改生产代码或既有产物。

## 实审范围与证据等级

已逐行阅读 [diagnose_history_perturbation.py](../../scripts/diagnose_history_perturbation.py)、[history_perturbation.yaml](../../configs/training/history_perturbation.yaml)、[test_history_perturbation.py](../../tests/test_history_perturbation.py) 和[运行前协议](history-perturbation-investigation.md)，并对照 AGENTS、GLOSSARY、开发规则、旧音频历史报告、旧脚本及现有产物。

审查版本：

| 文件 | SHA256 |
|---|---|
| `scripts/diagnose_history_perturbation.py` | `38cafbc96a1db8eefae1c13619523459f053ab5bcb9367426c112a73d03f988f` |
| `configs/training/history_perturbation.yaml` | `919d1e7311e09403ec998c416db567d27b2079d948de0d767d9ff4eb0a481213` |
| `tests/test_history_perturbation.py` | `0b366f5c62bcce5fa0a3d06d5f573bd9b421cf54278c8529d6786c97bae18502` |

实际执行过的是静态检查：Ruff check、Ruff format check、Pyright 均通过。另以只读方式读取 `outputs/history_perturbation_smoke/` 和 `outputs/history_perturbation_round1/` 的产物，用 NumPy/Torch 公式重算保存张量的历史、评分、配对差和聚合字段；没有重新运行 GPU，没有运行 pytest，也不把主代理报告的测试结果记成本复核者执行。

## 已通过的实现检查

四分支由同一 `audio`、`memory` 和 `mask` 执行。干净前缀为 `target[:, :k]`；扰动前缀只把 `j=k-1` 替换为非真值码。教师强制分支逐步追加 `target[:, k+offset]`，自由分支只追加每步 `argmax`。评分目标为 `target[:, k:k+10]`，注入的 `j` 不进入评分。

替换码由旧教师强制在 `j` 的 logits 排除真值后选取；同时记录 `original_argmax_j`、`original_argmax_wrong`、`replacement_equals_original_argmax`、排名和概率。代码与报告未再使用“自然错误”作为子集名称。

`score_branches` 对每支保存逐步 CE、真值准确率、与 clean TF 的一致率及与对应 clean 分支的一致率。配对差定义为 `perturbed_tf - clean_tf`、`perturbed_free - clean_free`，交互项为前者之差 `delta_free - delta_tf`。聚合保留逐距离均值、每片段十步均值，以及原 argmax 已错/正确两层。

只读检查现有 smoke 张量后确认：初始扰动前缀只在 `j` 改变；自由分支释放后不再注入真值；反馈后缀等于各步 argmax；替换码确实排除真值并与旧 logits 的最高非真值码一致。重算 smoke 的 CE、准确率和两种一致率，与 JSON 保存值的最大差约为 `8.9e-16`、准确率差为 0、一致率差为 0。smoke 的四组首步差均为 0；旧 clean TF 重放最大差约 `3.8e-6`，clean free 与旧反馈精确复现。

## 先前门禁的最终处理

1. **45/准入 41 与队列身份。** 两组正式结果各有 45 段、准入 41 段、排除 4 段。我独立比较了正式 `selected_ids` 与旧 audio-history `selected_ids`，顺序逐项相同；又按旧产物重算 `valid_codes >= k+10` 的 k=5/10 队列身份，得到的 ID 列表逐项相同。B0 的 k=5/10 为 43/37（准入 39/36），R1 同样是 43/37（准入 39/36）。这次运行的身份门禁闭合。脚本本身仍未把这一断言写成代码门禁，但已由主代理的正式断言和本复核的独立核对覆盖；后续复用仍需保留同一检查。

2. **首步位级门禁。** 本轮四分支全部使用同一步进计算形状，clean/perturbed TF 与对应 free 的首步 logits 在全部 160 个前缀记录中位级相等；旧 clean TF 的全序列对账仍使用原 `atol/rtol=1e-4`。保留位级首步门禁是更严格的实现约定，不是对旧 TF 对账的放宽。正式数据中 clean TF 对旧 TF 的最大差为 `4.77e-6`（B0；R1 为 `3.81e-6`），argmax 逐项一致；clean free 对旧续写 logits 与 feedback 精确一致。

3. **组级完成与根级完成。** 组级 `complete=True` 只表示该组完成；正式结论只使用根目录 `complete.json` 与 `fingerprints.json`。我读取时二者均在两组结束后落盘，根目录 `complete.json` 为 `complete=true`、`fingerprints_verified=true`，`fingerprints.json` 声明 `verified=true`。这作为本轮产物约定成立，不把单组标志当作整次运行成功的依据。

## 正式产物独立核验

根目录完成标志和指纹文件存在；`fingerprints.json` 记录 664 个不同路径。我逐个用 SHA256 重新计算，664 个均匹配。两组 `results.json` 的 `selected_ids` 与 `clips` 身份一致；每段 `valid_codes >= k+10` 的固定队列覆盖成立。

我没有导入新脚本的 `score_branches`、聚合函数或其他评分实现。直接从 160 个保存的 `.pt` 前缀记录和对应的 `results.json` 重算：

| 核验范围 | 结果 |
|---|---|
| 替换码与位置 | 160 个前缀记录的 `j=k-1`、非真值最高分、原 argmax 状态、替换码与旧 logits 逐项一致 |
| 四分支反馈 | 640 条分支记录的初始前缀、自由后缀、TF 真值反馈及第 1 步同输入约束逐项通过 |
| CE、准确率、一致率 | 与保存字段最大绝对差 `2.66e-15` |
| 逐片段均值与配对差 | 最大绝对差 `1.78e-15` |
| 全体/准入/排除/来源/原 argmax 分层聚合 | 72 个聚合队列，最大绝对差 `2.66e-15` |
| 旧 clean TF 对账 | B0/R1 最大差 `4.77e-6`/`3.81e-6`，argmax 精确一致 |
| 旧 clean free 对账 | logits 与 feedback 精确一致 |

抽样前缀包括准入与原 argmax 已错记录，也包括排除片段和原 argmax 正确记录：B0 `cncvs_s00076_001_00089` 的 k=5/10、B0 `cs2_video_0054_0079` 的 k=5、R1 `cncvs_s00076_001_00017` 的 k=5、R1 `cs2_video_0045_0066` 的 k=5/10。它们的替换码都从指定旧 TF logits 排除真值后复算得到；相关 CE、反馈和配对差也与保存值一致。

## 结论审阅

主报告的数值与保存产物一致。准入组的第 2–10 步平均 ΔTF 约为 B0/5 `+0.00394`、B0/10 `+0.01461`、R1/5 `+0.01508`、R1/10 `+0.01255`，相对于首步约 `+0.42` 至 `+0.62` 明显减小；“近零”应理解为后续平均影响减弱，而不是每个片段或位置都恢复。自由分支的决策差异更持久，但 CE 放大不一致，逐步曲线有正有负；不能把轨迹差异直接解释为更差的预测。

交互项也支持不做单一方向的结论：B0/10 的准入交互均值为负而中位数为正，R1/5 的均值为正而中位数为负；四组的逐步曲线均非单调。主报告的“不证明统一错误累积”“不证明口型恢复”“不证明训练修复”边界正确。原 argmax 正确层样本仅 4–6 段，报告只作描述统计，符合约定。整个复核范围不包括 Decoder 物理评分、训练或数据/权重/缓存修改。
