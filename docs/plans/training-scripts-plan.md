# 第四批 实现计划（训练脚本）

> 日期：2026-08-31 | 对应 [ModelConstruction.md](../architecture/ModelConstruction.md#1051-第三批与数据集实现次序决议) §10.5.1 第 5 步 | 决策完成（T-1…T-13，记录见 §十二）
> 状态：Grilling 完成（2026-08-31），待实施

## 一、Context

按 §10.5.1 执行次序，第一批（VQ-VAE）、第二批（数据管线）、第三批（模型 + 多模态 Dataset）及真实样本端到端冒烟（2026-08-28）均已完成，本批次实现第 5 步：**训练脚本（损失函数、评估指标、train_vqvae、train_transformer）**，产出可供第五批推理 API 消费的 checkpoint。

依赖链：

```
模型接口（Batch 3）──定义 tensor shape──→ 多模态 Dataset（Batch 3 收尾）──喂数据──→ 训练脚本（Batch 4）──checkpoint──→ 推理 API（Batch 5）
```

已就绪的输入契约（实现本批时直接消费，不改动）：

- `BlendshapeGenerator.forward(audio_features_1280, text, timestamps, codes, memory_mask) -> {"logits": (B, T, K)}`（B3-20/B3-32）
- `multimodal_collate` 产出 `valid_frames` / `valid_codes` / `memory_mask`（B3-31/B3-32，为损失掩码预留）
- `VQVAE.forward` 返回 `reconstructed / code_indices / commitment_loss / latent / latent_q`（commitment loss 在量化器内部计算，决议 #18）
- `models/vqvae.pt`：VQVAE 裸 state_dict（B3-21，阶段 2 与 feature_extract 共用契约）
- `data/processed/{0001,0005,0007}`：三个完整真实片段（五件套齐全），供真实数据路径冒烟

### 本次范围

| 文件 | 职责 | 核心依赖 |
|------|------|---------|
| `src/training/losses.py` | 阶段 1 重建损失 + 阶段 2 离散码 CE + 直通估计（STE）velocity 一致性 | VQVAE（冻结解码） |
| `src/training/metrics.py` | MSE / MAE / Velocity MAE / 码准确率（帧级与码级掩码） | torch |
| `src/training/train_vqvae.py` | 阶段 1 训练脚本（Hydra + 种子 + TensorBoard + checkpoint） | `BlendshapeDataset` / `SyntheticBlendshapeDataset` + `VQVAE` |
| `src/training/train_transformer.py` | 阶段 2 训练脚本（同上 + 数据划分 + vqvae_checkpoint 加载） | `MultimodalDataset` / `SyntheticMultimodalDataset` + `BlendshapeGenerator` |
| `src/training/__init__.py` | 空包文件 | — |
| `src/data/dataset.py` | `BlendshapeDataset` 增加可选 `files` 参数（文件级划分） | 现状小改，向后兼容 |
| `configs/training/default.yaml` | 公共键 + `transformer:` 子节（阶段 2 参数） | — |
| `requirements.txt` | 追加 `tensorboard` | — |
| `tests/test_losses.py` 等 4 个测试文件 | 单元 + 集成测试 | pytest / pytest-mock |

### 延后项目（❌ 见 §十三）

推理 API + 后处理（第五批）、角色/场景分组划分（v0.2）。

## 二、设计决策

| 决策编号 | 决策项 | 选择 | 理由 |
|---------|--------|------|------|
| T-1 | 数据划分落地（B3-27） | 训练脚本内置按 clip_id/文件随机 80/10/10（`cfg.seed` 可控）；`splits_file`（JSON `{"train","val","test"}`）非 null 时优先直接使用；角色/场景分组留待 v0.2 元数据就绪 | B3-27 已定「划分由训练脚本/manifest 负责」；当前无角色/场景元数据，先保证可复现与可测试 |
| T-2 | 阶段 2 辅助损失形式 | CE 主损失 + **直通估计（STE）velocity 一致性**（ADR 0004）：前向 `argmax` 选码经冻结 VQ-VAE 解码得到真实重建，反向用 `softmax(logits/t) @ 冻结码本` 路径回传梯度到 logits；权重默认 1.0 | 纯 softmax 加权解码实测梯度 ~1e-10、输出近常数（ADR 0004）；STE 与量化器内部同款，前向与推理一致、反向有有效梯度 |
| T-3 | checkpoint 与验证评估 | 每 epoch 保存**完整训练状态**（model/optimizer/scheduler/epoch/val_metrics）+ 滚动保留最近 `keep_last_epochs=5` + 里程碑 `milestone_interval=10`（epoch 1/11/21…永久保留）+ `best.pt` + 支持 `resume`；阶段 1 结束导出裸 `vqvae_final.pt`、阶段 2 导出裸 `generator_final.pt`；阶段 2 验证 = teacher-forced 全量（3 指标 + 码准确率）+ 每 `generate_smoke_interval=5` epoch 少量自回归冒烟（不参与 best）；best 按验证加权总 loss 选择 | 长训练可断点续跑且磁盘可控；teacher-forced 有乐观偏差，低频自回归冒烟提前暴露误差累积；单一最优准则 |
| T-4 | 阶段 1 velocity 损失形式 | 重建 Blendshape 与目标帧间差分的 **L1**（权重 10.0 沿用决议 #20） | 与重建 L1 同风格，对异常帧更鲁棒；权重已确认 |
| T-5 | 阶段 1 真实数据划分粒度 | 按 `.npy` **文件**粒度划分（`BlendshapeDataset` 新增 `files` 参数，显式列表替代目录 glob） | `BlendshapeDataset` 现只接受目录，无法按文件分 train/val；参数可选，默认 None 完全向后兼容 |
| T-6 | 阶段 2 训练超参默认 | `transformer:` 子节默认沿用阶段 1 值（epochs=100/lr=1e-4/batch_size=32/warmup=1000/min_lr=1e-6），全部可 Hydra 覆盖 | 阶段 2 超参尚无已确认决议；沿用已确认的 #20 作为起点，不引入新默认猜测 |
| T-7 | 训练精度与并行 | 模型 dtype 为 float32；单 GPU；无 AMP / 分布式 / Lightning；启用 `cudnn_benchmark`；正式训练推荐 RTX 4090/24GB（T-13） | v0.1 数据规模（30~50h）单卡足够；音频特征 `.pt` 若为 bf16 由 `audio_encoder.forward` 自动转换（既有行为）；float32 下性价比取决于 FP32 吞吐（4090 最优） |
| T-8 | 数据源切换 | `data.synthetic.enabled=true` 时用合成数据集（完成 TODO 桥接，读取 `synthetic.seed`），否则用真实数据 | 沿用仓库既有配置；默认合成便于无数据冒烟 |
| T-9 | 配置组织 | `training/default.yaml` 顶层新增公共键（device/data_dir/checkpoint_dir/output_dir/num_workers/log_interval/eval_interval/resume）；**既有顶层键保持为阶段 1 参数不动**；阶段 2 全部参数放入 `transformer:` 子节 | 避免破坏已确认的 #17/#20 参数位置；两阶段共用公共键，各读各的训练键 |
| T-10 | splits 文件校验 | `splits_file` fail-fast：JSON 三个键均需存在且为字符串列表；**每个 id 必须存在于 `discover_clip_ids` 结果中，未知 id 抛 `ValueError`**；允许只覆盖子集 | 拼写错误立即暴露，避免静默少数据；与 `MultimodalDataset` 对 clip_ids 的 fail-fast 风格一致（B3-27） |
| T-11 | 阶段 1 评估掩码 | 评估指标按 `valid_frames` 帧级掩码；`BlendshapeDataset` 新增公开方法 `window_valid_frames(idx)`（附加式，不破坏现有返回张量的接口）；**训练损失不掩码**（zero-pad 区目标与输入自洽，velocity 差分在 pad 区恒 0，仅消耗少量容量） | 短片段（如 0001 仅 38 帧）zero-pad 区不应计入公平评估（呼应 B3-31 掩码哲学）；训练侧避免 API 破坏与 batch 适配复杂度 |
| T-12 | 测试运行默认 | 训练脚本测试在 CPU（`device="cpu"`）、`num_workers=0`、`warmup_steps=0` 下跑 1 epoch，断言 loss 有限 + checkpoint 产物存在，**不断言收敛** | 无 GPU 环境可全量回归；冒烟目的为链路通畅而非训练效果 |
| T-13 | GPU 选型与显存假设 | 推荐 **RTX 4090/24GB**（FP32 82.6 TFLOPS、1.88 元/h，FP32/元 = 43.9 最高）；3090 预算备选、5090 提速备选；排除 V100（SM70 无 bf16）/ A4000（慢）/ H20/H800/A800/PRO 6000（性价比低）；本地 5070Ti/12GB 用于开发与冒烟；阶段 2 batch=32 训练显存估算 2–3GB | v0.1 float32 小模型（~22M 可训练参数），瓶颈是 FP32 吞吐而非显存；GPU 型号选择不影响代码与超参，仅影响租机成本与墙钟时间（用户确认，详见 §九） |

## 三、文件变更

| 文件 | 操作 |
|------|------|
| `src/training/losses.py` | 新增（§四） |
| `src/training/metrics.py` | 新增（§五） |
| `src/training/train_vqvae.py` | 新增（§六） |
| `src/training/train_transformer.py` | 新增（§七） |
| `src/training/__init__.py` | 新增（空包） |
| `src/data/dataset.py` | `BlendshapeDataset.__init__` 增加 `files: list[str] \| None = None`（§八） |
| `configs/training/default.yaml` | 扩展公共键 + `transformer:` 子节（§九） |
| `requirements.txt` | 追加 `tensorboard` |
| `tests/test_losses.py` / `tests/test_metrics.py` / `tests/test_train_vqvae.py` / `tests/test_train_transformer.py` | 新增（§十一） |
| `tests/test_dataset.py` | 新增 1 项 `files` 参数兼容测试 |
| `docs/plans/training-scripts-plan.md` | 新增（本计划落盘） |
| `CLAUDE.md` / `AGENTS.md` / `.codex/rules/implementation-status.md` / `.claude/rules/implementation-status.md` | 实现收尾时更新状态与测试计数（保留 AGENTS.md 现有未提交的用户改动） |

## 四、模块1：`src/training/losses.py`

### 4.1 模块结构

```python
def vqvae_loss(
    out: dict[str, torch.Tensor],
    target: torch.Tensor,
    weights: DictConfig,
) -> dict[str, torch.Tensor]: ...

def cross_entropy_loss(
    logits: torch.Tensor,
    codes: torch.Tensor,
    valid_codes: torch.Tensor,
) -> dict[str, torch.Tensor]: ...

def velocity_consistency_loss(
    logits: torch.Tensor,
    blendshape: torch.Tensor,
    valid_frames: torch.Tensor,
    vqvae: VQVAE,
    temperature: float = 1.0,
) -> dict[str, torch.Tensor]: ...
```

### 4.2 API 细节

- `vqvae_loss(out, target, weights)`：
  1. `l1 = F.l1_loss(out["reconstructed"], target)`（T-4）
  2. `velocity = F.l1_loss(diff(out["reconstructed"]), diff(target))`，`diff(x) = x[:, 1:] - x[:, :-1]`（帧间差分，T-4）
  3. `commitment = out["commitment_loss"]`（量化器内置未加权，决议 #18）
  4. `total = weights.l1*l1 + weights.velocity*velocity + weights.commitment*commitment`
  5. 返回 `{"total", "l1", "velocity", "commitment"}`（各分量已乘权重）
- `cross_entropy_loss(logits, codes, valid_codes)`：
  1. `ce = F.cross_entropy(logits.permute(0, 2, 1), codes, reduction="none")` → `(B, T)`
  2. 掩码 `mask = torch.arange(T)[None, :] < valid_codes[:, None]`；`loss = (ce * mask).sum() / mask.sum().clamp(min=1.0)`
  3. 返回 `{"ce": loss}`
- `velocity_consistency_loss(logits, blendshape, valid_frames, vqvae, temperature=1.0)`（T-2/ADR 0004，**直通估计**）：
  1. `hard_idx = argmax(logits, dim=-1)` → `z_q_hard = vqvae.quantizer.decode_from_codes(hard_idx)`（前向真码，冻结码本）→ `(B, T, latent_dim)`
  2. `soft = F.softmax(logits / temperature, dim=-1)`；`z_q_soft = soft @ vqvae.quantizer.codebook`（反向梯度路径）
  3. `z_q = z_q_soft + (z_q_hard - z_q_soft).detach()`（STE：前向值 = 硬码、反向梯度经软权重，与量化器内部同款方向相反）
  4. `pred = vqvae.decoder(z_q)` → `(B, 3T, 52)`（`3T == blendshape.shape[1] == seq_len`，冻结解码，B3-21）
  5. velocity 差分后按 `valid_frames` 派生帧级掩码：位置 i（i≥1）要求帧 i 与 i-1 均有效；`loss = (L1(pred_v, target_v) * mask_v).sum() / mask_v.sum().clamp(min=1.0)`
  6. 返回 `{"velocity_consistency": loss}`；梯度经软权重路径回传 logits

## 五、模块2：`src/training/metrics.py`

### 5.1 模块结构

```python
def compute_blendshape_metrics(
    pred: torch.Tensor,
    target: torch.Tensor,
    valid_frames: torch.Tensor,
) -> dict[str, float]: ...

def code_accuracy(
    logits: torch.Tensor,
    codes: torch.Tensor,
    valid_codes: torch.Tensor,
) -> float: ...
```

### 5.2 API 细节

- 入参 `pred` / `target` 均为 `(B, T, 52)` 值域 [0,1] 的 Blendshape（阶段 1 为重建 vs 目标；阶段 2 为 `decode_codes(argmax(logits))` vs 目标）。
- `compute_blendshape_metrics`：按 `valid_frames` 帧级掩码计算并返回：
  - `mse = F.mse_loss(pred, target, reduction="sum") / mask.sum()`
  - `mae = F.l1_loss(pred, target, reduction="sum") / mask.sum()`
  - `velocity_mae`：帧间差分后仅计相邻两帧均有效的位置，同法平均
- `code_accuracy(logits, codes, valid_codes)`：`(argmax(logits, -1) == codes)` 且 `arange < valid_codes` 的掩码正确率（float）。
- 不硬编码阈值（MSE<0.01 / MAE<0.05 / Velocity MAE<0.02 记录于 ModelConstruction §五，仅文档化）。

## 六、模块3：`src/training/train_vqvae.py`（阶段 1）

### 6.1 模块结构

```python
def build_data(cfg: DictConfig) -> tuple[Dataset, Dataset]: ...
def build_model(cfg: DictConfig) -> VQVAE: ...
def build_optimizer(cfg: DictConfig, model: nn.Module) -> torch.optim.Optimizer: ...
def build_scheduler(cfg: DictConfig, optimizer: torch.optim.Optimizer, steps_per_epoch: int) -> torch.optim.lr_scheduler.LRScheduler: ...
def train_epoch(model, loader, optimizer, scheduler, criterion, device, cfg) -> dict[str, float]: ...
def evaluate(model, loader, device, cfg) -> dict[str, float]: ...
def run(cfg: DictConfig) -> None: ...
@hydra.main(config_path="../configs", config_name="config", version_base="1.3")
def main(cfg: DictConfig) -> None: ...
```

### 6.2 API 细节

- `build_data`：
  - `cfg.data.synthetic.enabled=true`（T-8）：`SyntheticBlendshapeDataset(num_samples=cfg.data.synthetic.num_samples, seq_len=cfg.data.seq_len, noise_std=cfg.data.synthetic.noise_std, seed=cfg.data.synthetic.seed)`，按样本索引随机 80/10/10 后 `torch.utils.data.Subset` 包 train/val。
  - 否则：扫描 `cfg.training.data_dir` 下全部 `.npy/.pt` 文件列表，按文件随机划分（`torch.manual_seed(cfg.seed)` 后 `randperm`），复用 §7.2 `split_clip_ids` 同款精确规则取 n_val（n≥2 时 `max(1, floor(0.1·n))`，否则 0），其余归 train；分别构造 `BlendshapeDataset(data_dir, seq_len=cfg.data.seq_len, stride=cfg.data.stride, files=...)`（T-5）。例：n=3 → train 2 / val 1；n=2 → 1/1；n=1 → 1/0（val 为空时跳过评估与 best，T-3）。
- `build_model`：`VQVAE(cfg.model)`（构造参数全部来自 `cfg.model`，决议 #10）。
- `build_optimizer`：`torch.optim.AdamW(model.parameters(), lr=cfg.lr, betas=cfg.optimizer.betas, weight_decay=cfg.optimizer.weight_decay)`（`optimizer.name == "adamw"` 校验，决议 #20）。
- `build_scheduler`：`LambdaLR` 实现 warmup + cosine（warmup_steps 内线性升到 1，之后余弦退火到 `min_lr/lr`，总步数 = `epochs × steps_per_epoch`，公式见 §6.3）。
- `train_epoch`：`model.train()`；逐 batch `out = model(x)` → `loss_dict = vqvae_loss(out, x, cfg.loss_weights)` → backward → `clip_grad_norm_(model.parameters(), cfg.grad_clip_norm)` → optimizer step → scheduler step；返回各项损失均值 + 步数。
- `evaluate`（T-11）：`model.eval()` + `torch.no_grad()`；不依赖 DataLoader，按 batch 大小手动切分 val Dataset，`x = stack([ds[j]])` 且 `valid_frames = stack([ds.window_valid_frames(j)])` → `out = model(x)` → `compute_blendshape_metrics(out["reconstructed"], x, valid_frames)` 返回 3 项指标（zero-pad 区被掩码，短片段评估公平）。
- 训练损失不掩码（T-11）：`train_epoch` 仍用 DataLoader 直接消费张量，`vqvae_loss` 不接收 valid_frames。
- `run(cfg)` 主流程：
  1. `torch.manual_seed(cfg.seed)` / `numpy.random.seed` / `random.seed`
  2. `torch.backends.cudnn.benchmark = cfg.training.cudnn_benchmark`（T-13）
  3. `device = resolve_device(cfg.training.device)`；模型 `.to(device)`
  4. 构造 train/val DataLoader（`batch_size=cfg.batch_size, shuffle=True, num_workers=cfg.training.num_workers, drop_last=False`；val 不 shuffle）
  5. 建 `SummaryWriter(f"{cfg.training.output_dir}/tb/vqvae")` + 文件日志（logging stdout + `{output_dir}/train_vqvae.log`）
  6. 若 `cfg.training.resume` 非 null：`torch.load(weights_only=True)` 恢复 model/optimizer/scheduler/epoch，`start_epoch = epoch + 1`
  7. 逐 epoch：train_epoch → 每 `log_interval` 步打印 + 写 TensorBoard（loss 各项/lr）→ 每 `eval_interval` epoch `evaluate` → 保存 checkpoint（§6.4）
  8. 训练结束导出裸 `vqvae_final.pt`、关闭 writer、打印汇总指标

### 6.3 Warmup + Cosine 公式

```python
def _lr_lambda(step: int, warmup: int, total: int, min_ratio: float) -> float:
    if step < warmup:
        return step / max(warmup, 1)
    if total <= warmup:
        return min_ratio
    progress = (step - warmup) / (total - warmup)
    return min_ratio + 0.5 * (1.0 - min_ratio) * (1.0 + math.cos(math.pi * progress))
```

（`min_ratio = cfg.lr_scheduler.min_lr / cfg.lr`，阶段 2 同构，读 `cfg.transformer.lr_scheduler`。）

### 6.4 Checkpoint 契约

- 目录 `{cfg.training.checkpoint_dir}/vqvae/`（`os.makedirs`），原子写（tmp + `os.replace`，沿用 B3-36 风格）。
- `checkpoint_epoch_{N}.pt`：`{"epoch", "model_state_dict", "optimizer_state_dict", "scheduler_state_dict", "val_metrics"}`。
- 滚动保留（T-3）：保存 `checkpoint_epoch_{N}.pt` 后删除 `checkpoint_epoch_{k}.pt`（`k < N - keep_last_epochs` 且非里程碑）；里程碑 = `(k - 1) % milestone_interval == 0`（默认 10 → epoch 1/11/21…）永久保留，`milestone_interval=0` 时关闭里程碑。
- `best.pt`：验证加权总 loss（`vqvae_loss` 的 total）最小时的完整状态；验证集为空（真实数据仅 1 个片段）时跳过 best 选择并 WARNING（滚动 checkpoint 与 final 导出不受影响）。
- 结束导出 `vqvae_final.pt`：**裸 `model.state_dict()`**（B3-21 / feature_extract 契约，无前缀）。

## 七、模块4：`src/training/train_transformer.py`（阶段 2）

### 7.1 模块结构

```python
def discover_clip_ids(data_dir: str) -> list[str]: ...
def load_splits(path: str | None) -> dict[str, list[str]] | None: ...
def split_clip_ids(clip_ids: list[str], seed: int) -> tuple[list[str], list[str], list[str]]: ...
def build_data(cfg: DictConfig) -> tuple[Dataset, Dataset, Dataset]: ...
def build_model(cfg: DictConfig) -> BlendshapeGenerator: ...
def build_optimizer(cfg: DictConfig, model: nn.Module) -> torch.optim.Optimizer: ...
def build_scheduler(cfg: DictConfig, optimizer: torch.optim.Optimizer, steps_per_epoch: int) -> torch.optim.lr_scheduler.LRScheduler: ...
def train_epoch(...) -> dict[str, float]: ...
def evaluate(...) -> dict[str, float]: ...
def run(cfg: DictConfig) -> None: ...
@hydra.main(config_path="../configs", config_name="config", version_base="1.3")
def main(cfg: DictConfig) -> None: ...
```

### 7.2 API 细节

- `discover_clip_ids(data_dir)`：列出 `data_dir/*/`，保留含 `MultimodalDataset._REQUIRED_FILES` 五件套全部文件的片段，排序返回（缺失片段跳过并 WARNING，不阻断训练）。
- `load_splits(path)`：JSON 读入并校验三个键（train/val/test）均为字符串列表；**每个 id 必须在 `discover_clip_ids` 结果中，未知 id 抛 `ValueError`；允许只覆盖子集**（T-10）。校验失败均抛明确 `ValueError`。
- `split_clip_ids(clip_ids, seed)`：`torch.manual_seed(seed)` 后 `randperm` 乱序，精确切分规则：`n_val = max(1, floor(0.1·n))`（n≥2 时）否则 0；`n_test = max(1, floor(0.1·n))`（n - n_val ≥ 2 时）否则 0；`n_train = n - n_val - n_test`。例：n=3 → 1/1/1；n=2 → 1/1/0；n=1 → 1/0/0；n≥10 → 严格 80/10/10。
- `build_data`（T-1/T-8）：
  - 真实数据：`splits_file` 非 null → `load_splits` 直接使用；否则 `discover_clip_ids` + `split_clip_ids`。分别构造三个 `MultimodalDataset(data_dir, clip_ids, seq_len=cfg.data.seq_len, stride=cfg.data.stride, fps=cfg.data.fps, max_words=cfg.data.max_words, audio_feature_dim=cfg.data.audio_feature_dim, audio_feature_fps=cfg.data.audio_feature_fps, max_cached_clips=cfg.data.max_cached_clips)`。
  - 合成数据：`SyntheticMultimodalDataset(num_samples=cfg.data.synthetic.num_samples, seq_len=cfg.data.seq_len, max_words=cfg.data.max_words, codebook_size=cfg.model.codebook_size, noise_std=cfg.data.synthetic.noise_std, seed=cfg.data.synthetic.seed)`，按样本索引随机 80/10/10 用 `Subset` 包三个子集（test 集构造但训练脚本仅打印规模，v0.1 不做测试集评估）。
- `build_model`：`VQVAE(cfg.model)` → `BlendshapeGenerator(cfg.model, vqvae)` → `load_vqvae_checkpoint(cfg.transformer.vqvae_checkpoint)`（文件不存在抛 `ValueError`）；`.to(device)`。优化器参数 `filter(lambda p: p.requires_grad, model.parameters())`（VQ-VAE 恒冻结，B3-21；编码器默认全冻结，B3-3）。
- `train_epoch`：`model.train()`（generator.train() 覆写保证 vqvae 恒 eval，B3-21）；逐 batch：张量 `.to(device)` → `out = model.forward(audio_features, text, timestamps, codes, memory_mask)` → `ce = cross_entropy_loss(out["logits"], codes, valid_codes)` + `vel = velocity_consistency_loss(out["logits"], blendshape, valid_frames, model.vqvae, cfg.transformer.softmax_temperature)` → `total = ce*cfg.transformer.loss_weights.ce + vel*cfg.transformer.loss_weights.velocity_consistency` → backward / clip / step / scheduler step。
- `evaluate`（T-3）：`model.eval()` + `torch.no_grad()`；`out = forward(...)` → `codes_pred = argmax(logits, -1)` → `pred = model.decode_codes(codes_pred)` → `compute_blendshape_metrics(pred, blendshape, valid_frames)` + `code_accuracy(logits, codes, valid_codes)`，返回 `{"mse", "mae", "velocity_mae", "code_acc"}`。
- 自回归冒烟（T-3）：每 `cfg.transformer.generate_smoke_interval`（默认 5）个 epoch，取验证集前 `generate_smoke_samples`（默认 8）个样本（不足取全部；验证集为空跳过），`model.generate(audio_features, text, timestamps, max_codes=seq_len//3, memory_mask=memory_mask)` → `compute_blendshape_metrics(pred, blendshape, valid_frames)`，指标写 TensorBoard `val/generate_*`，不参与 best。
- `run(cfg)`：与 §6.2 阶段 1 同构（seed / device / DataLoader（`collate_fn=multimodal_collate`）/ TensorBoard `tb/transformer` / 日志 `train_transformer.log` / resume / 逐 epoch 循环 / checkpoint），best 按验证 `ce×w_ce + velocity_consistency×w_vc` 加权 total（T-3）；验证集为空时跳过 best 选择并 WARNING；结束导出裸 `generator_final.pt`（供第五批，加载时需先构造含预训练编码器的完整模型）。

## 八、模块5：`src/data/dataset.py` 小改

- `BlendshapeDataset.__init__(self, data_dir: str, seq_len: int = 90, stride: int = 45, files: list[str] | None = None)`：
  - `files=None`（默认）：现有目录 glob 行为不变（向后兼容，既有 22 项 dataset 测试不破坏）。
  - `files` 非 None：跳过 glob，直接使用显式文件列表（排序），仍校验文件存在与形状 `(T, 52)`（决议 #21）。
- 新增公开方法 `window_valid_frames(idx: int) -> int`：返回 `min(seq_len, T - start)`（T 为该窗口所属文件帧数）——供阶段 1 评估掩码使用（T-11），不改变 `__getitem__` 返回张量的现有接口。
- 用途：阶段 1 真实数据按文件划分 train/val（T-5）+ 评估掩码（T-11）。新增 2 项测试（显式列表只加载指定文件；`window_valid_frames` 对短片段返回实际帧数）。

## 九、配置变更

`configs/training/default.yaml` 最终形态（既有键保留不动，新增公共键 + `transformer:` 子节）：

```yaml
# 训练公共参数（阶段 1/2 共用，第四批新增）
device: cuda              # 运行时经 resolve_device() 解析（G17，训练需 NVIDIA GPU）
cudnn_benchmark: true     # cuDNN 自动选最优卷积算法（VQ-VAE 卷积加速，T-13）
data_dir: data/processed  # 真实数据根目录（含 {clip_id}/ 子目录）
checkpoint_dir: checkpoints/
output_dir: outputs/      # TensorBoard 与运行日志
num_workers: 4
log_interval: 10          # 每 N 步打印 + TensorBoard
eval_interval: 1          # 每 N 个 epoch 验证
resume: null              # 断点续跑：checkpoint 完整状态路径
keep_last_epochs: 5       # 滚动保留最近 N 个完整 checkpoint（T-3）
milestone_interval: 10    # 里程碑 checkpoint 间隔：epoch 1, 1+N, ... 永久保留；0=关闭（T-3）

# VQ-VAE 训练超参数（决议 #17, #20；既有键不动，供阶段 1）
epochs: 100
lr: 1e-4
batch_size: 32
optimizer:
  name: adamw
  betas: [0.9, 0.999]
  weight_decay: 1e-4
grad_clip_norm: 1.0
lr_scheduler:
  name: cosine
  warmup_steps: 1000
  min_lr: 1e-6
loss_weights:
  l1: 1.0
  velocity: 10.0
  commitment: 0.25

# 阶段 2：Transformer 训练（第四批新增，T-6 默认沿用阶段 1 值）
transformer:
  epochs: 100
  lr: 1e-4
  batch_size: 32
  optimizer:
    name: adamw
    betas: [0.9, 0.999]
    weight_decay: 1e-4
  grad_clip_norm: 1.0
  lr_scheduler:
    name: cosine
    warmup_steps: 1000
    min_lr: 1e-6
  loss_weights:
    ce: 1.0
    velocity_consistency: 1.0
  softmax_temperature: 1.0
  vqvae_checkpoint: models/vqvae.pt
  splits_file: null       # JSON {"train": [...], "val": [...], "test": [...]}
  generate_smoke_interval: 5  # 自回归冒烟频率（epoch，T-3）
  generate_smoke_samples: 8   # 自回归冒烟验证集样本数（取前 N 个，T-3）
```

- `configs/config.yaml` 不动（`seed: 42` 已有，两阶段共用）。
- `configs/data/default.yaml` 不动（`seq_len/stride/max_words/audio_feature_*/max_cached_clips/synthetic` 均由训练脚本桥接读取，synthetic.seed 的 TODO 在本批完成）。
- `requirements.txt` 追加 `tensorboard`（CodeStandards §八已要求，当前缺失）。

### GPU 选型建议（T-13，2026-08-31）

v0.1 为 float32 单卡训练、可训练参数 ~22M、阶段 2 batch=32 训练显存估算 2–3GB——**瓶颈是 FP32 吞吐而非显存**，故按 FP32 算力/价格比选型：

| GPU | FP32 (TFLOPS) | 显存 | 价格（元/h） | FP32/元 | 结论 |
|-----|--------------|------|-------------|---------|------|
| RTX 4090 | 82.6 | 24GB | 1.88 | 43.9 | ✅ 推荐（性价比最高） |
| RTX 5090 | 104.8 | 32GB | 2.78 | 37.7 | 提速备选（墙钟最快） |
| RTX 3090 | 35.6 | 24GB | 1.32 | 27.0 | 预算备选 |
| RTX PRO 6000 | 125 | 96GB | 5.98 | 20.9 | 贵，不推荐 |
| A4000 | 19.2 | 16GB（清单标 24GB） | 0.92 | 20.9 | 慢，不推荐 |
| V100 | 15.7 | 32GB | 1.88 | 8.4 | 排除（SM70 无 bf16） |
| H800 | 51–67 | 80GB | 8.88 | 5.7–7.5 | 贵，不推荐 |
| H20 | 44 | 96GB | 7.58 | 5.8 | 贵且 FP32 弱，不推荐 |
| A800 | 19.5 | 80GB | 4.98 | 3.9 | 贵，不推荐 |

- 本地 RTX 5070Ti mobile（12GB，FP32 40.6 TFLOPS）：开发、测试与合成数据冒烟完全够用（batch=32 显存估算 2–3GB），也可跑小规模真实数据训练；正式全量训练（30~50h 数据、100 epoch）建议租 RTX 4090/24GB。
- 选型只影响租机成本与墙钟时间，**不改代码与超参数**；代码侧仅需 `device: cuda` 与 `cudnn_benchmark: true` 两个运行环境键。

## 十、实施顺序

1. `configs/training/default.yaml` 扩展 + `requirements.txt` 追加 tensorboard
2. `src/training/__init__.py` + `src/training/losses.py` + `src/training/metrics.py`（先固化可测纯函数）
3. `src/data/dataset.py`：`BlendshapeDataset.files` 参数
4. `src/training/train_vqvae.py`（阶段 1，无预训练模型依赖，先做）
5. `src/training/train_transformer.py`（阶段 2，依赖 vqvae_checkpoint 与多模态数据）
6. `tests/test_losses.py` + `tests/test_metrics.py` + `tests/test_train_vqvae.py` + `tests/test_train_transformer.py` + `tests/test_dataset.py` 新增项
7. 全量验证：`ruff check` / `ruff format` / `pyright` / `pytest`
8. 收尾：更新 `AGENTS.md` / `CLAUDE.md` / `.codex/rules/implementation-status.md` / `.claude/rules/implementation-status.md`（第四批 ✅ + 测试计数）

## 十一、验证步骤

```bash
ruff check src/ tests/          # Lint
ruff format src/ tests/         # 格式化
pyright src/ tests/             # 类型检查（forward 全标注）
pytest tests/ -v                # 全量回归：201 + 新增 ≈ 240 项
python -m src.training.train_vqvae epochs=1 batch_size=8   # 合成数据冒烟（默认 synthetic.enabled=true）
python -m src.training.train_transformer epochs=1 batch_size=2  # 合成多模态数据冒烟（mock 场景由测试覆盖）
```

- 测试矩阵（每条对应已声明功能点）：
  - `tests/test_losses.py`：L1/velocity/CE 数值正确性（构造已知输入）；`valid_codes` 掩码截尾；`velocity_consistency` **STE 语义**（前向数值 = `decode_codes(argmax(logits))`、反向梯度经软权重回传 logits、帧级掩码、温度与权重缩放、冻结解码器无梯度）（T-2/ADR 0004）
  - `tests/test_metrics.py`：MSE/MAE/Velocity MAE 已知值；`valid_frames` 掩码；`code_accuracy` 正确性
  - `tests/test_train_vqvae.py`：合成数据 `epochs=1` 跑 `run(cfg)`（tmp_path 覆盖 output/checkpoint 目录，CPU/num_workers=0）→ `checkpoint_epoch_1.pt` / `best.pt` / `vqvae_final.pt` 存在且裸导出可被 `load_state_dict` 加载；loss 有限（T-12）；`resume` 恢复 epoch（T-3）；**滚动保留 + 里程碑保留**（如 keep_last=1、milestone_interval=2：epoch 2 保存后 epoch 1 仍保留、epoch 3 保存后 epoch 2 删除）（T-3）；验证集为空跳过 best（T-3）；splits/seed 划分可复现；真实文件列表划分（T-5）
  - `tests/test_train_transformer.py`：沿用 `test_model.py` 的 `_FakeBert/_FakeTokenizer` mock 模式（不触发下载）；合成数据 `epochs=1`（CPU/num_workers=0）→ checkpoint 产物、`vqvae_checkpoint` 加载、teacher-forced 评估 3 指标 + `code_acc`、memory_mask 参与（B3-32）、resume；`discover_clip_ids` / `load_splits` / `split_clip_ids` 单测（tmp_path 造 2 个完整片段）；**splits fail-fast（未知 id 抛 ValueError，子集合法）**（T-10）；自回归冒烟触发后 TensorBoard 出现 `val/generate_*`（T-3）
  - `tests/test_dataset.py`：新增 `files` 参数只加载指定文件（T-5）；`window_valid_frames` 对短片段返回实际帧数（T-11）
- 真实数据冒烟（可选）：`data/processed/{0001,0005,0007}` 三片段跑阶段 1/2 各 1 epoch，验证完整链路；需 GPU + 预训练模型，CI 不跑。

## 十二、决策记录

> 日期：2026-08-31（T-1…T-13）| ✅ 决策完成 | 已决议 13 项；T-1/T-2/T-3/T-13 经用户确认，T-4/T-10/T-11/T-12 经 Grilling 确认，T-5…T-9 为计划默认值

| # | 问题 | 决议 | 影响范围 |
|---|------|------|---------|
| T-1 | 数据划分落地（B3-27） | 随机 80/10/10（seed 可控）+ `splits_file` 优先；角色/场景分组 v0.2 | §二、§七 |
| T-2 | 阶段 2 辅助损失形式 | CE + **直通估计（STE）velocity 一致性**（ADR 0004：前向 argmax 硬解码、反向 soft 权重梯度），权重默认 1.0 | §二、§四 |
| T-3 | checkpoint 与验证评估 | 完整状态每 epoch + 滚动保留最近 5 + 里程碑每 10 epoch 永久保留 + best + resume；裸导出 vqvae_final/generator_final；阶段 2 验证 teacher-forced 3 指标 + code_acc + 每 5 epoch 自回归冒烟；best 按验证加权总 loss | §二、§六/七 |
| T-4 | 阶段 1 velocity 损失形式 | L1（权重 10.0） | §二、§四 |
| T-5 | 阶段 1 真实数据划分粒度 | 按文件划分；`BlendshapeDataset` 新增可选 `files` 参数（向后兼容） | §二、§八 |
| T-6 | 阶段 2 超参默认 | 沿用阶段 1 值，`transformer:` 子节可覆盖 | §二、§九 |
| T-7 | 训练精度与并行 | float32、单 GPU、无 AMP/分布式、cudnn_benchmark；推荐 RTX 4090/24GB（T-13） | §二、§六/七/九 |
| T-8 | 数据源切换 | `data.synthetic.enabled` 控制合成/真实，合成读取 `synthetic.seed` | §二、§六/七 |
| T-9 | 配置组织 | 顶层公共键 + 阶段 1 既有键不动 + `transformer:` 子节 | §二、§九 |
| T-10 | splits 文件校验 | fail-fast：未知 clip_id 抛 ValueError；允许子集 | §二、§七 |
| T-11 | 阶段 1 评估掩码 | 评估按 valid_frames 掩码（新增 `window_valid_frames`）；训练损失不掩码 | §二、§六/八 |
| T-12 | 测试运行默认 | CPU/num_workers=0/warmup_steps=0 跑 1 epoch，断言产物与 loss 有限，不断言收敛 | §二、§十一 |
| T-13 | GPU 选型与显存假设 | 推荐 RTX 4090/24GB；3090 预算、5090 提速；排除 V100/A4000/H20/H800/A800/PRO6000；batch=32 显存估算 2–3GB；本地 5070Ti 用于开发/冒烟 | §二、§六/七/九 |

## 十三、不在本次范围

- ❌ 推理 API + 后处理（Savitzky-Golay 平滑、可视化导出，第五批）
- ❌ 角色/场景分组划分器（v0.2 元数据就绪后实现）
- ❌ 在线可微调音频/文本编码器（B3-3 保留 `freeze` 开关，v0.1 默认冻结）
- ❌ 阶段 3 端到端微调（对抗/感知损失，ModelConstruction §10.3）
- ❌ AMP / 分布式 / 多 GPU 训练
- ❌ 测试集评估与人工 MOS 流程（v0.1 数值指标 + 第五批人工抽验）
- 假设：正式训练租用 RTX 4090/24GB（FP32 性价比最高）；3090 预算备选、5090 提速备选；V100 因 SM70 不支持 bf16 排除；阶段 2 batch=32 训练显存估算 2–3GB，本地 5070Ti/12GB 与 24GB 均有余量；GPU 型号不影响代码与超参（仅 `device`/`cudnn_benchmark` 与运行环境相关，详见 §九）。

## 十四、修订记录

- 2026-08-31：初稿（含 T-1…T-9 决议与用户确认项）。
- 2026-08-31：Grilling 修订——T-2 改直通估计（ADR 0004 + GLOSSARY.md 术语「velocity 一致性损失」同步落盘）、T-3 细化（滚动/里程碑保留、自回归冒烟、best 准则）、新增 T-10…T-12。
- 2026-08-31：GPU 选型修订（T-13）——按 FP32 算力/价格比推荐 RTX 4090/24GB，新增 `cudnn_benchmark` 配置键与 §九 选型表。
