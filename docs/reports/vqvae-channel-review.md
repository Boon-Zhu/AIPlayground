# 阶段 1 跨通道复查与阶段 2 实验判断

2026-12-22。除小幅 jawOpen 外，右侧嘴角横拉、左侧压唇、外眉抬升等也有明显走势损失。保留阶段 2 诊断性短跑的价值，暂未启动。曲线差异尚未通过角色渲染或原视频跟踪复核。

[三例共同偏差](../../outputs/evidence/vqvae/channel_review_20261222/paired/curves.pdf) · [六通道各自高误差样例](../../outputs/evidence/vqvae/channel_review_20261222/examples.pdf) · [逐通道统计](../../outputs/evidence/vqvae/channel_review_20261222/summary.csv) · [逐片段指标](../../outputs/evidence/vqvae/channel_review_20261222/metrics.csv) · [输入指纹](../../outputs/evidence/vqvae/channel_review_20261222/manifest.json)

## 方法

复用 [A/B/C 微调](vqvae-jaw-controlled.md) 的 512 个验证源片段（ETK 328、CNCVS 116、CS2 68），这次读取整片。按 [离散码提取](../../src/data/feature_extract.py) 截掉末尾不足 3 帧的部分，直接 encode 和 decode_from_codes，无 Transformer、无平滑。保留段均有可靠证据。E100 和 C 各 51 个动作通道，合计 52,224 条记录。按片段与通道配对，未按时长加权，不代表独立测试或阶段 2 实际数据分布。

summary.csv 中 all 为全部，large 为原始极差至少 0.10，wide 为 GT 第 90 百分位减第 10 百分位至少 0.20。最后一组是此次选定的观察切片，减少单帧尖峰影响，不等于连续动作时长或合格门槛。priority 仅复用 V1.1 整段最高优先档，不判断局部提醒或其他档次。worse 表示按原位置和相邻变化代价输给可靠帧 GT 均值常量。shape_worse 在扣除预测平均偏移后再比，差分不变。该常量已知 GT，仅用于诊断。强偏移和丢失起伏需要分开看。

## 发现

排除 jawOpen 后有 41 个通道在至少一例满足 wide，共 5,340 条、504 个片段。其余 9 个通道没有这类样例，不能据此判定质量。下表各列口径不同，不能相加。

|权重|优先复核|输给均值|去偏移后仍输给均值|
|---|---:|---:|---:|
|E100|273|143|44|
|C|275|145|41|
|两组同一片段同一通道均出现|239|118|31|

共同优先复核涉及 135 个片段，共同去偏移后仍输给均值涉及 28 个片段。单片可有多个通道问题。不能据此当作视觉失败率。

|通道|wide 数|E100 优先|C 优先|E100 去偏移后仍输给均值|
|---|---:|---:|---:|---:|
|mouthStretchLeft|31|21|21|0|
|eyeSquintLeft|357|40|40|4|
|eyeSquintRight|342|37|36|3|
|browOuterUpLeft|234|20|20|6|
|browOuterUpRight|188|16|17|6|
|eyeBlinkLeft|309|3|3|2|
|mouthPucker|332|2|2|1|
|mouthSmileLeft|129|0|0|1|
|jawOpen（单列）|170|18|21|9|

前三行按 E100 标为优先的样本均属于走势弱且总变差比低于 0.40。mouthStretchLeft 的分母很小，且均值对照显示仍保留部分信息。三例共同偏差图为事后挑选，分别来自三个来源，均满足两组去偏移后仍输给均值。六通道图按每通道 E100 最大 MAE 选取，不代表典型水平。

## 阶段 2

[生成模型](../../src/models/model.py) 冻结 VQ，目标离散码准确复现时会带回相同的解码偏差。不同的预测码也可能偶然补偿偏差，不能把此值说成理论下界。单次训练可定位预测环节增加了多少误差，不能隔离“小幅问题”对训练的因果效应。建议先统一权重、可用片段与时间范围，比较真值码重建、真实历史条件下的预测和自由生成，相对原始 GT 分通道、分幅度记录。若需归因，再对改进前后权重分别重建缓存，配对训练并核查其余通道变化。

当前 [启动入口](../../src/training/stage2_preparation.py) 要求 Context、冻结 VQ 清单及实际 GT 与离散码的绑定。默认 models/vqvae.pt 与 E100、C 指纹不同。[动作监督配置](../../configs/training/stage2_action.yaml) 的准入和多项系数仍为空。未运行正式准入检查或重建缓存。

## 复现

[扫描脚本](../../scripts/experiments/vqvae/channel_review.py) · [选例绘图](../../scripts/experiments/vqvae/channel_examples.py) · [配置](../../configs/training/vqvae_channel_review.yaml)。先扫描再绘图，两次使用同一新目录。

    OMP_NUM_THREADS=2 MPLBACKEND=Agg .venv/bin/python -B -m scripts.experiments.vqvae.channel_review report=outputs/evidence/vqvae/NEW
    OMP_NUM_THREADS=2 MPLBACKEND=Agg .venv/bin/python -B -m scripts.experiments.vqvae.channel_examples report=outputs/evidence/vqvae/NEW
