# VQ-VAE 冒烟测试

无需真实数据，验证 VQ-VAE 端到端（编码→量化→重建）。

```bash
python -c "
from omegaconf import OmegaConf
from src.data.dataset import SyntheticBlendshapeDataset
from src.models.vq_vae import VQVAE
cfg = OmegaConf.create({
    'n_blendshape': 52, 'latent_dim': 256, 'codebook_size': 512,
    'commitment_cost': 0.25, 'ema_decay': 0.99, 'ema_epsilon': 1e-5,
    'activation': 'gelu',
})
ds = SyntheticBlendshapeDataset(num_samples=4, seq_len=90, seed=42)
model = VQVAE(cfg)
out = model(ds[0].unsqueeze(0))
print(f'In: (1,90,52) → Recon: {out[\"reconstructed\"].shape}, Codes: {out[\"code_indices\"].shape}')
"
```

## 训练冒烟测试（第四批，无需真实数据与 GPU）

```bash
python -m src.training.train_vqvae training.epochs=1 training.batch_size=8 \
  training.device=cpu training.num_workers=0 \
  training.output_dir=/tmp/train_smoke/outputs training.checkpoint_dir=/tmp/train_smoke/checkpoints
# 预期：checkpoints/vqvae/{checkpoint_epoch_1,best,vqvae_final}.pt + outputs/tb/vqvae/events.*
```

阶段 2 冒烟需 mock BERT（见 `tests/test_train_transformer.py`），正式运行在租用 GPU（RTX 4090 推荐）上执行。
