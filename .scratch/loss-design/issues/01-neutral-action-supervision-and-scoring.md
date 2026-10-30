# 01: 排除 `_neutral` 的直接动作监督与评分

**Stage:** 实现阶段

**What to build:** 让阶段 1 和阶段 2 的所有直接 Blendshape 动作监督、动态变化、位置锚点和动作质量评分统一排除 `_neutral`，同时保持该维仍在现有 52 维输出中，并保持 commitment 等内部训练项及现有输入输出契约不变。

**Blocked by:** None (can start immediately)

**Status:** implemented

**Execution prerequisites:** 只允许实现所需的单元、契约和小样本集成验证；测试可使用明确标注的合成参数。不得启动正式数据实验、训练、超参数搜索或批量重提取；真实跑批或生产配置仍须有参数证据与冻结协议，执行代理不得自行升级合成参数。

**Scope limits:** 不删除、清零或改写 `_neutral` 的输出语义；不迁移到 `tongueOut`；不取消 commitment 或其他与动作质量评分职责不同的内部训练项；保持现有条件输入，不新增情绪向量、时间节点或其他输入结构，不迁移完整 ARKit 输出契约。

**Acceptance criteria:**

- [x] 所有直接动作 loss、动态变化、位置锚点和动作质量指标都使用同一份有效动作通道语义，且 `_neutral` 不贡献 loss、指标或梯度。
- [x] 推理结果仍包含 `_neutral`，其存在、顺序和当前输出契约未被静默改变。
- [x] commitment 及其他内部训练项按原职责继续工作，不被误当成动作质量指标排除。
- [x] 手算小样本证明改变 `_neutral` 不影响直接动作项，而改变有效动作通道会改变对应项。
- [x] 缺失、重复或无法识别的通道元数据产生明确失败输出，不采用位置猜测或静默降级。
- [x] 交付记录包含可复现的输入 fixture、预期结果、实际结果、失败边界和执行证据。

## Implementation evidence

实现基线为集成提交 `02a8d9283959c26af2af92f39c3095ab277cef49`。共享语义位于 `src/blendshape.py`：52 个有序输出通道中仅将 `_neutral` 排除，直接动作集合固定为其余 51 维；显式通道子集也按同一规范顺序校验。

可复现 fixture 与手算判据：

- `tests/test_losses.py`：6 帧、1 批、52 维常数 fixture。只改 `_neutral` 时阶段 1 L1/velocity 均为 0；51 个动作通道重建值均为 0.5、目标为 0 时 L1 为 0.5，`_neutral` 梯度逐元素为 0，有效动作通道梯度非零。commitment 输入 0.4、权重 0.25 时输出仍为 0.1。
- `tests/test_losses.py`：阶段 2 以 argmax 硬码解码结果为目标，只改 `_neutral` 时 STE velocity 小于 `1e-6`，改一个动作通道时 loss 增大。
- `tests/test_metrics.py` 与 `tests/test_inference_evaluation.py`：3 帧 fixture 中令 `_neutral` 误差为 1.0，MSE/MAE/velocity 均为 0；再令一个动作通道误差为 0.2，MSE/MAE 分别为 `0.04/51`、`0.2/51`。推理契约检查仍接受 `(T, 52)`。
- `tests/test_inference_visualize.py` 与 `tests/test_inference_evaluation.py`：输出通道仍为 52，`_neutral` 保持索引 0；逐动作通道排名返回 51 项且不含 `_neutral`。
- `tests/test_metrics.py`：缺失 `noseSneerRight`、重复 `jawOpen`、未知 `unknownChannel`、乱序完整元数据及只含 `_neutral` 的集合分别显式抛出 `ValueError`。

红证据：共享模块与参数尚不存在时，`pytest tests/test_metrics.py -q` 以 `ModuleNotFoundError: src.blendshape` 失败；接入指标通道后，阶段 1 `_neutral` fixture 的 L1 为 `4.8076925` 而非 0，阶段 2 `_neutral` fixture 的 velocity 为 `6.47e-05` 而非 0，推理指标调用因缺少 `channel_names` 参数产生 `TypeError`。

绿证据：最终相关测试集合为 `157 passed`；Ruff check、Ruff format check 和显式使用主仓库 `.venv/bin/python` 的 Pyright 均为 0 错误。详见交付报告的命令与计数。

失败边界：本票未实现新的位置锚点或眨眼动态项；共享动作索引已提供给后续票。未运行真实数据、真实权重推理、正式训练、超参数搜索、批量重提取或 12–19 验证阶段。历史实验与旧报告未重跑，旧报告中的历史数值不被解释为当前口径结果。
