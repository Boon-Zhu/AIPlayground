# 开发命令

## 代码质量

```bash
ruff check src/ tests/                   # Lint 检查
ruff format src/ tests/                  # 自动格式化
pyright src/ tests/                      # 类型检查
```

## 测试

```bash
pytest tests/ -v                         # 全量测试（201 项）
```

冒烟测试（VQ-VAE 端到端，无需真实数据）见 [smoke-test.md](smoke-test.md)。

## 数据管线 CLI

```bash
python -m src.data.blendshape_extract video.mp4 -o blendshape.npy
python -m src.data.asr_align audio.wav -t "台词文本" -o alignment.json
python -m src.data.text_summarize -l "台词" -c "上下文" -r "角色概述"
python -m src.data.preprocess data/raw/ -o data/processed/  # 批量预处理编排器
python -m src.data.feature_extract data/processed/ --vqvae-checkpoint models/vqvae.pt  # 离线特征提取（音频特征 + 离散码）
python -m src.data.video_splitter segments.json -o data/raw/  # 视频切分（源在 manifest 内指定，Q13）
```

## 训练（Hydra 驱动）

```bash
python -m src.training.train_vqvae       # 阶段1：VQ-VAE 预训练（合成数据默认）
python -m src.training.train_transformer # 阶段2：Transformer 训练（需 models/vqvae.pt）

# 常用覆盖（Hydra 组合后键位于 training 组下）
python -m src.training.train_vqvae training.epochs=1 training.batch_size=8 \
  training.device=cpu training.num_workers=0   # 冒烟（合成数据）
python -m src.training.train_vqvae training.resume=checkpoints/vqvae/checkpoint_epoch_10.pt
```

训练默认配置与 GPU 选型建议见 [docs/plans/training-scripts-plan.md](../../docs/plans/training-scripts-plan.md)（T-13：推荐 RTX 4090/24GB）。
