# 项目目录结构

```
transformer_demo/
├── src/
│   ├── data/                    # 数据处理管线
│   │   ├── preprocess.py        # 批量编排器（音轨提取 + demucs 人声分离 + 帧率重采样 + 三脚本串联）
│   │   ├── asr_align.py         # Qwen3-ASR-1.7B 词级对齐
│   │   ├── blendshape_extract.py # MediaPipe Face Mesh 提取
│   │   ├── text_summarize.py    # 远程 LLM API 文本摘要
│   │   └── dataset.py           # PyTorch Dataset + collate
│   ├── models/
│   │   ├── audio_encoder.py     # Whisper large-v3 encoder + 投影
│   │   ├── text_encoder.py      # bert-base-chinese encoder
│   │   ├── alignment.py         # 时间对齐嵌入层
│   │   ├── fusion.py            # Cross-Attention Transformer Decoder
│   │   ├── vq_vae.py            # VQ-VAE (encoder + codebook + decoder)
│   │   └── model.py             # 主模型 BlendshapeGenerator 组装
│   ├── training/
│   │   ├── train_vqvae.py       # 阶段1：VQ-VAE 预训练
│   │   ├── train_transformer.py # 阶段2：Transformer 训练
│   │   ├── losses.py            # 损失函数集合
│   │   └── metrics.py           # 评估指标 (MSE, MAE, Velocity)
│   └── inference/
│       └── api.py               # Python 推理 API
├── configs/                     # Hydra 配置 (model / data / pipeline / training 四组)
│   ├── config.yaml              # Hydra 入口
│   ├── model/
│   │   └── default.yaml         # 模型架构超参数
│   ├── data/
│   │   └── default.yaml         # 数据参数
│   ├── pipeline/
│   │   └── default.yaml         # 管线参数（blendshape_extract / asr_align / text_summarize / preprocess）
│   └── training/
│       └── default.yaml         # 训练超参数 (epochs, lr, batch_size, optimizer)
├── tests/                       # pytest 测试 (镜像 src/ 结构)
│   ├── test_audio_encoder.py
│   ├── test_text_encoder.py
│   ├── test_fusion.py
│   ├── test_vq_vae.py
│   ├── test_blendshape_extract.py
│   ├── test_asr_align.py
│   ├── test_text_summarize.py
│   ├── test_preprocess.py
│   └── test_dataset.py
├── scripts/                     # 工具脚本
├── docs/                        # 项目文档
│   ├── ModelConstruction.md     # 需求 + 架构设计
│   ├── CodeStandards.md         # 代码规范
│   ├── ADR.md                   # 架构决策记录
│   └── 基于长上下文的和语音的表情生成AI.md
├── requirements.txt
├── requirements-dev.txt
└── README.md
```
