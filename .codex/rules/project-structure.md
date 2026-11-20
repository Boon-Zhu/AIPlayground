# 项目目录结构

```
transformer_demo/
├── src/
│   ├── data/                    # 数据处理管线
│   │   ├── preprocess.py        # 批量编排器（音轨提取 + demucs 人声分离 + 帧率重采样 + 三脚本串联）
│   │   ├── asr_align.py         # Qwen3-ASR-1.7B 词级对齐
│   │   ├── blendshape_extract.py # MediaPipe Face Mesh 提取
│   │   ├── text_summarize.py    # 远程 LLM API 文本摘要
│   │   ├── video_splitter.py    # PyAV stream copy 视频切分（Q13）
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
│   ├── model/default.yaml       # 模型架构超参数
│   ├── data/default.yaml        # 数据参数
│   ├── pipeline/default.yaml    # 管线参数（各管线模块节 + inference 推理参数）
│   └── training/default.yaml    # 训练超参数
├── tests/                       # pytest 测试（镜像 src/ 结构，165 项）
├── scripts/                     # 工具脚本
├── docs/                        # 项目文档
│   ├── README.md                # 文档索引
│   ├── architecture/            # 需求、架构设计、ADR
│   ├── standards/               # 代码规范
│   ├── plans/                   # 各模块实现计划
│   ├── reports/                 # 调研与评估
│   └── archive/                 # 历史草稿
├── requirements.txt
├── requirements-dev.txt
├── CLAUDE.md / AGENTS.md        # Claude Code / Codex 项目指导
├── .claude/                     # Claude Code 配置（settings + rules + skills）
└── .codex/                      # Codex 配置（config.toml + execpolicy.rules + rules + skills）
```
