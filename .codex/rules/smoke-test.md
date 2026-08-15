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

