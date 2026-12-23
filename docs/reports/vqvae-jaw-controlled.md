# jawOpen 三组受控微调 · 2026-12-21

[对照曲线](../../outputs/evidence/vqvae/jaw_abc_20261221_222741/curves.pdf) · [六例](../../outputs/evidence/vqvae/jaw_abc_20261221_222741/cases.csv) · [验证窗口](../../outputs/evidence/vqvae/jaw_abc_20261221_222741/windows.csv) · [指纹](../../outputs/evidence/vqvae/jaw_abc_20261221_222741/weights.json) · [训练计划与批序](../../outputs/runs/vqvae/jaw_abc_20261221_222741/plan.json)

同一 E100 裸权重（含 EMA），各自新建 AdamW，固定 1e-5，FP32，batch 32，相同 8192 个不重复训练窗口，每组 256 步。GPU 实测单组训练及保存约 10.4 / 9.1 / 9.0 秒，不含加载与评估。逐步有限性与停机阈值检查通过。B、C 各 255 步附加损失非零。结果权重在 checkpoints/jaw_abc_20261221_222741/，只保存模型状态。原训练配方与检查点未更新。

按源片段排除前两组梯度对照和九例已查看样本，另抽取原验证集 512 个不同片段各一窗，每窗等权。非独立测试集。小幅组为可靠帧极差 (0.005, 0.05]。均值和全零对照仅替换下颌输出，按原始下颌位置与相邻变化代价比较。码位响应指仅将可靠帧下颌输入置为均值时至少一枚码变化。

|权重|小幅 MAE|小幅相邻变化 MAE|小幅走势相关中位数|输给均值 / 74|输给零 / 74|码位响应 / 74|大幅 MAE|全部窗口双眼 MAE|全部窗口动作 MAE|
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
|E100|.019567|.004255|.245|73|70|32|.050630|.037767|.020796|
|A 原损失|.018722|.004082|.256|72|71|21|.050856|.038147|.020788|
|B change|.018337|.003986|.255|72|71|22|.050661|.038287|.020780|
|C centered|.017783|.003922|.262|72|69|21|.050681|.038115|.020785|

C 相比 A 小幅位置与变化误差分别下降约 5.0% 和 3.9%，逐窗 69 和 71 条改善。但动态仍弱。6.1 走势相关约 0.042、置平后零码改变；2.1 只改变 1/57。1.1 则 B 最好（0.720）。近静态仅 7 窗，C 位置误差 .019327，介于 A 与 E100 之间。眼部指标为帧误差，不代表事件通过。单种子短跑无法证明长期收益。保留 C 作进一步诊断，不替换正式权重。优先区分开口整体偏置缩小与真实起伏恢复。

[训练脚本](../../scripts/experiments/vqvae/controlled.py) · [验证脚本](../../scripts/experiments/vqvae/check_controlled.py) · [配置](../../configs/training/vqvae_control.yaml)。复现需另用未占用的 trial 名，两个命令使用同名。

    CUBLAS_WORKSPACE_CONFIG=:4096:8 OMP_NUM_THREADS=3 .venv/bin/python -B -m scripts.experiments.vqvae.controlled trial=NEW
    OMP_NUM_THREADS=3 MPLBACKEND=Agg .venv/bin/python -B -m scripts.experiments.vqvae.check_controlled trial=NEW
