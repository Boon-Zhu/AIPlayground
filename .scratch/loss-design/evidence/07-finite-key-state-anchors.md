# 07 有限关键状态锚点证据

仅使用合成 fixture 与 CPU 回归。未扫描生产数据、进行真实标定或训练，也未执行 12–19。网格间距、上限、显著性、去冗余距离和通道/总权重均无生产默认值；启用须显式提供并标记冻结，且总位置权重必须小于所选变化项权重。该系数约束不证明实际位置损失或梯度小于变化项；实际贡献及梯度比例留待获授权的受控训练评估。

`select_key_state_anchors` 从完整片段可靠帧确定共享网格，按可靠连续段比较网格邻域，在两侧范围达到显著性时选择峰谷及平坦峰谷首个网格点；恢复候选先要求偏离初始状态，再返回其显著性范围。每个通道保留首末可靠状态、按显著性排序并去冗余，最多保留配置数量。该算法是待标定候选，非经数据验证的生产选点规则。候选在源时刻取 GT，绝不吸附峰值；阶段 2 仅排除 eyeBlinkLeft/Right 固定时间锚点，事件匹配由 13 后续实现。

阶段 1 Dataset 对每个源片段仅构建一次掩码，裁取重叠窗口并对 padding 补 false；collate、train_epoch、evaluate 和 run 消费同一掩码。有限锚点损失先逐通道平均，再按显式通道权重归一组合，替代旧密集 L1。无可靠源帧、空 batch 锚点、非法坐标或配置明确失败；布尔掩码本身无法表达重复锚点。空窗口锚点不会补造；源参照携带完整源锚点掩码及片段、窗口起止身份，loss 校验源非空、坐标及裁窗与掩码一致。训练和验证中的合法空窗位置贡献为零并继续动态监督；缺失或不匹配的源参照明确失败。整个验证集无有效锚点时显式失败；验证跨 batch 累计逐通道误差和数量后再加权归约。

验证：

- `OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 /home/boon_zhu/project/transformer_demo/.venv/bin/pytest -q tests/test_key_state_anchors.py tests/test_losses.py tests/test_dataset.py tests/test_train_vqvae.py`：77 passed。包括慢峰、平台、恢复、非网格峰值、blink 阶段语义、窗口身份、padding、权重错误与互斥，以及合成 `run` 的训练/验证路径。
- `/home/boon_zhu/project/transformer_demo/.venv/bin/ruff check` 和 `ruff format --check`：对本票六个 Python 文件通过。
- `/home/boon_zhu/project/transformer_demo/.venv/bin/pyright`：对本票六个 Python 文件 0 errors、0 warnings。

本票没有实现阶段 2 的事件位置项，不能将第二阶段的 blink 排除解释为已完成事件监督。需由主代理处理与 06 对共享文件的合并及合并后回归。

- 追加验证：改变 batch_size=1/2/3/4（含锚点稀疏通道和末批）时，验证锚点损失均为 0.25；该 fixture 使用显式的合成值。

- 合成文件 Dataset 实测包含有锚点及合法空裁窗，batch_size=1 和 2 均运行 train_epoch/evaluate，空窗动态项非零；全空验证集失败。单独测试缺失参照、错误片段身份及掩码与源裁窗不一致。阶段 2 本票仅提供眨眼选点排除语义；13/14 事件端到端未实现。
