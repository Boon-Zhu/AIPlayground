# AutoDL 4090 全量训练报告（四阶段 + 瓶颈诊断）

> 日期：2026-10-03 ｜ 设备：AutoDL RTX 4090 24GB（驱动 580.76.05，CUDA 13.0）｜ 数据：28,631 片段 / 35.4h
> 关联：[training-smoke-validation.md](training-smoke-validation.md)（本机 L0–L3 冒烟）、
> [preprocess-production-run-plan.md](../plans/preprocess-production-run-plan.md)（§一 划分规则）、
> [.codex/rules/development-environment.md](../../.codex/rules/development-environment.md)

## 一、目的与结论

在云端 4090 实例上跑通「阶段 1 VQ-VAE → feature_extract → 阶段 2 Transformer」全量链路，并解释训练期间观察到的
GPU 利用率偏低（约 50%）与验证损失过早反弹两个现象。

结论：

1. **四阶段全部完成**，链路总墙钟 **约 2 小时 21 分**（远低于本机报告预估的 5–9 小时）：阶段 1 30min、feature_extract 32min、
   阶段 2 79min（30 epoch）。
2. 首次训练在 epoch 5 崩溃，根因是 **VQ-VAE EMA 更新的显存泄漏**（已修复并补回归测试，commit `475a18f`）。
3. 阶段 2 存在**明确的过拟合**：验证损失在 epoch 4–8 触底后单调上升。降 LR（1e-4→5e-5）+ 缩短日程（100→30 epoch）
   改善同 epoch 表现但未改变拐点位置。
4. **缩容量 + 加正则**（fusion 6→4 层、dropout 0.1→0.2、weight_decay 1e-4→1e-3）把退化量降低 60%，
   但**峰值能力不变**（4.7679 vs 4.7715）——说明瓶颈不是模型容量。
5. 基线诊断给出更本质的解释：**VQ-VAE 的离散码序列接近逐帧随机**（相邻码 92–94% 不同、游程中位数 1），
   主模型相对"只用前一个码"的平凡基线只赢 1.36 个百分点。**真正的杠杆在 VQ-VAE 的离散化方式，而不是数据量或模型规模。**
6. GPU 利用率 50% 是结构性的：稳态已经跑到计算上限的 74%；谷值来自 epoch 边界的验证循环（主进程串行加载），
   占墙钟 13%。

## 二、环境与数据准备

### 2.1 实例

| 项 | 值 |
|---|---|
| GPU | RTX 4090 24GB，驱动 580.76.05（CUDA 13.0） |
| CPU 配额 | 16 核（`nproc` 显示 128 为宿主机） |
| 内存配额 | 120 GiB（对比无卡模式仅 2 GiB） |
| 数据盘 | 180 GB（本地 NVMe，扩容后） |
| 系统盘 | 30 GB，venv 与系统库来自此前保存的镜像 |

镜像已包含：`/root/venvs/aip`（Python 3.12 + torch 2.13.0+cu130 + torchcodec 0.16.0）、`/root/aip-env.sh`
（HF/pip/torch 缓存指向数据盘）、mediapipe 所需系统库（libegl1 等）。

### 2.2 需要单独上传的内容

`.gitignore` 排除了 `/data/*` 与 `/models/*`（仅保留 README 与 `data/context` 总结产物），因此克隆仓库后
以下内容必须单独上传：

| 内容 | 大小 | 方式 | 耗时 |
|---|---|---|---|
| 仓库（git bundle，含全部分支） | 1.0 MB | scp + `git clone` | 秒级 |
| `models/` 三个权重资产（vqvae.pt / landmarker task / ArcFace onnx） | 29 MB | scp | 约 6 s |
| 划分依据（CN-CVS 清单 2.0M + cs2 meta.csv 440K） | 2.5 MB | scp | 同批 |
| HF 缓存（whisper-large-v3 2.9G + bert-base-chinese 393M） | 3.5 GB | tar 流（`find` 产出文件列表后打包） | 5 min |
| `data/processed`（B1..B5 嵌套，28,676 片段） | 5.4 GB | tar 流（本地 `tar cf -` 管道到远端 `tar xf -`） | 7.5 min |

`data/processed` 有 2.9 万个目录、17 万个文件，逐文件 `scp -r` 会因往返开销极慢，实测 **tar 流约 13 MB/s**，
是最优通道（与 AutoDL 官方"小文件多时用 tar 流"的建议一致）。

### 2.3 扁平根目录与 splits（新脚本）

阶段 2 的 `discover_clip_ids` 只扫描一层 `{clip_id}/`，而 preprocess 产物按 `B1..B5` 嵌套；本机冒烟阶段是用
`scripts/make_smoke_subset.py` 手工拍平的，全量需要正式工具，因此新增
[`scripts/make_dataset_splits.py`](../../scripts/make_dataset_splits.py)：

```bash
python scripts/make_dataset_splits.py --out data/full \
  --exclude-file data/quality/alignment-overrun.json
```

它做四件事：扫描四件套齐全片段 → 同盘硬链接拍平 → 按 §一 规则写 `splits.json` → 写 `dataset_manifest.json`。
实测结果（12 秒、17.2 万个硬链接、零额外数据占用）：

```
候选 28,676 → 排除 45（超 30s 音频 19 + alignment 越界 26）→ 进入训练 28,631
来源：etk 19,136 / cncvs 7,259 / cs2 2,236
划分：train 22,567 / val 3,031 / test 3,033（窗口数 57,822 / 7,686 / 7,967）
```

排除清单 `data/quality/alignment-overrun.json` 由全量重扫生成（与冒烟报告 §5.1/§5.2 的 19/26 条一致），
而非手工转写；时长超限的 19 条由脚本按 `_vocals.wav` 实测时长自动排除。
脚本与清单已提交（commit `34059f6`），含 26 项单测。

## 三、四阶段执行结果

| 阶段 | 命令要点 | 结果 | 耗时 |
|---|---|---|---|
| 1 阶段 1 VQ-VAE | `train_vqvae`，100 epoch，batch 32 | best val loss **0.1183**（epoch 26）；最终 val 0.1203 / MAE 0.0205 / velocity_MAE 0.0087 | **30 min** |
| 2 feature_extract | `feature_extract data/full --vqvae-checkpoint .../vqvae_final.pt` | **28,631 处理 / 0 跳过 / 0 失败**，15.05 clip/s，产出 108 GB | **31 min 42 s** |
| 3 prune | — | **无需执行**：28,631 条片段的 `_audio_features.pt` 与 `_codes.npy` 全部齐全 | — |
| 4 阶段 2 Transformer | `train_transformer`，30 epoch，lr 5e-5 | best val loss **4.7715**（epoch 4，code_acc 8.95%）；末轮 5.3424（5.97%） | **79 min** |

阶段 1 收敛曲线（val）：epoch 1 `0.1724` → 10 `0.1219` → 26 `0.1183`（best）→ 50 `0.1195` → 100 `0.1203`；
MAE 从 0.0722 降到 0.0205。

## 四、发现并修复的缺陷

### 4.1 VQ-VAE EMA 显存泄漏（阻断性，已修复）

**现象**：首次阶段 1 训练在 epoch 5（约 1.2 万步）抛 `torch.OutOfMemoryError`，报 23.50 GiB 占用/24 GB 上限。
显存从启动起**单调增长约 2 MB/步**，与 cudnn benchmark、DataLoader、pin_memory 均无关（对照实验已排除）。

**根因**：`_VQVAEQuantizer._ema_update` 对持久 buffer 做 in-place 运算时喂入了需要梯度的张量
（`one_hot.T @ z_flat`），使 `_ema_embed_avg` 被挂上 `grad_fn`，**autograd 图随训练步数累积**。
每步泄漏一张 `(B·T, K) = 960 × 512` 的 one-hot 及其转置（≈1.97 MB），与实测增量吻合：

| 实验 | 300 步后 `memory_allocated` | 存活张量 |
|---|---|---|
| 修复前（含 EMA） | 148 → 617 MiB | 每步 +1 个 (960,512) 与 (512,960) |
| 跳过 EMA 更新 | **恒定 53 MiB** | 无增长 |
| 修复后（含 EMA） | **恒定 53 MiB** | 无增长 |

**修复**：`_ema_update` 整体包进 `torch.no_grad()`，并把 `self.codebook.data = ...` 改为 `self.codebook.copy_(...)`
（保持 buffer 对象身份）。新增两条回归测试：`grad_fn is None` 与"多步后存活张量数不增长"。
提交 `475a18f`。

### 4.2 阶段 2 过拟合

基线配置（lr 1e-4、100 epoch）在 epoch 4 触底后单调恶化，因此提前终止（当时跑到 epoch 14）并改用
**lr 5e-5、30 epoch** 重训（余弦日程能在 30 个 epoch 内走完）：

| epoch | 基线（lr 1e-4） | 重训（lr 5e-5） |
|---|---|---|
| 4 | **4.7980** | **4.7715**（best，code_acc 8.95%） |
| 10 | 5.1717 | 4.8615 |
| 14 | 5.6+ | 4.9812 |
| 30 | — | 5.3424（code_acc 5.97%） |

降低 LR 让同 epoch 数值变好、退化变慢，但**拐点仍在 epoch 4**：训练 CE 持续下降（5.43 → 4.13）而验证 CE 上升，
是典型的过拟合形态。

## 五、瓶颈诊断

### 5.1 GPU 利用率只有约 50%

逐条统计训练日志中每 10 步的时间戳，并配合 1 秒粒度采样：

| 观测 | 数值 |
|---|---|
| 稳态每步耗时 | 中位 **75 ms**、P90 79 ms（波动极小） |
| GPU 利用率（3 分钟采样） | 中位 **52%**、P90 60%、**低于 20% 的时段占 10%** |
| epoch 边界尖峰 | 每 1,807 步出现一次，持续 **20–22 s** |
| 每 epoch 构成 | 训练 135 s + 边界 21 s ⇒ 边界占墙钟 **13%** |

**谷值成因**：`evaluate()` 在**主进程串行**加载 7,686 个验证窗口（`multimodal_collate([val_dataset[j] ...])`，
不经过 DataLoader worker），CPU 瞬间拉满 5–6 核、GPU 空转；同一时刻还要落盘 checkpoint。

**稳态上限**：绕开 DataLoader、用预置 batch 测得的纯计算耗时为 **55.8 ms/step**（573 items/s），实际 75 ms/step
已达到该上限的 **74%**。数据管道不是瓶颈：

| 配置 | ms/step | items/s |
|---|---|---|
| batch 32 / 4 workers（当前） | 71.1 | 450 |
| batch 32 / 12 workers | 72.7 | 440 |
| batch 32 / 12 workers + pin_memory | 77.2 | 415 |
| batch 64 / 12 workers + pin | 165.5 | 387 |
| 纯计算（无 DataLoader） | **55.8** | **573** |

即：加 worker、开 pin_memory、加大 batch 都**没有收益**（batch 64 反而更差）。磁盘同样不是瓶颈——110 GB 特征
基本常驻 120 GB page cache，训练期间 `/proc/<pid>/io` 的 `read_bytes` 10 秒内为 0。

**结论**：50% 利用率是"小模型 + 每步固定 kernel 启动/Python 开销"的结构性结果。要进一步提高需改代码
（验证用 DataLoader 多进程预取、`persistent_workers`、checkpoint 异步落盘、`torch.compile`），属于后续优化项。
**"双进程错开半个周期"不可行**：同一训练无法拆成两个独立进程（那等于跑两份重复训练），要并行需 DDP，
而当前脚本未支持 DDP 且对小模型收益有限；可填补的只有那 13% 的边界谷值。

### 5.2 缩容量 + 加正则的对照实验

| 项 | 基线 | 实验 |
|---|---|---|
| fusion 层数 | 6 | **4** |
| dropout | 0.1 | **0.2** |
| weight_decay | 1e-4 | **1e-3** |
| 可训练参数 | 26.8M | **18.4M（−31%）** |
| 裸权重体积 | 311 MB | 292 MB |

| epoch | 基线 val | 实验 val |
|---|---|---|
| 4 | **4.7715**（基线 best） | 4.7829 |
| 8 | 4.7947 | **4.7679**（实验 best） |
| 12 | 4.9342 | 4.8247 |
| 20 | 5.1962 | 4.9410 |
| 30 | 5.3424 | 4.9927 |

**结论**：退化量从 0.571 降到 **0.225（−60%）**，拐点从 epoch 4 推迟到 epoch 8，但**峰值几乎不变**
（4.7679 vs 4.7715，差异在噪声范围内；code_acc 8.93% vs 8.95%）。说明**瓶颈不是模型容量**。

### 5.3 基线诊断：目标本身接近随机

用全量离散码（train 987,787 / val 132,260 个码）计算"不看输入"的平凡基线：

| 基线 | val CE | val code_acc |
|---|---|---|
| 均匀分布（理论最优瞎猜） | 6.2383 | 0.20% |
| 训练集边缘分布 | 6.2913 | 0.35% |
| 一阶马尔可夫（只用前一个码） | **5.5814** | **7.57%** |
| **主模型（音频 + 文本）** | **4.7679** | **8.93%** |

码序列统计：

| 指标 | train | val |
|---|---|---|
| 相邻码不同比例 | 94.0% | 92.0% |
| 相同码游程长度（中位/均值/最长） | 1 / 1.07 / 39 | 1 / 1.09 / 18 |
| 码本使用 | 512/512 个码，最高频码占 0.41% | 512/512 |

（若码完全独立，相邻码不同比例应为 99.8%。）

**解读**：VQ-VAE 逐帧独立量化，导致码序列近乎随机；主模型相对"只用前一个码"只高 1.36 个百分点，
**音频与文本的增量信息很小**。这解释了为什么缩容量、加正则、换 LR 都只能改变曲线的"形状"而抬不高上限。

## 六、产物与交付

### 6.1 训练产物

| 路径 | 内容 | 体积 |
|---|---|---|
| `checkpoints/full/vqvae/` | best + 里程碑 + 滚动 + `vqvae_final.pt` | 511 MB |
| `checkpoints/full/transformer/` | `best.pt`（完整训练状态）+ 里程碑 + `generator_final.pt`（裸 state_dict） | 5.5 GB |
| `data/full/` | 扁平根目录 + `_audio_features.pt`（108 GB）+ `_codes.npy`（13 MB） | 108 GB |
| `outputs/full/` | TensorBoard + 训练日志 | 4.9 MB |
| `checkpoints/exp_small/` | 「缩容量 + 加正则」对照实验产物（best + 里程碑 + 滚动） | 约 2.5 GB |

### 6.2 第五批推理 API 需要的两个文件（已下载到本地）

| 文件 | 体积 | 说明 |
|---|---|---|
| `checkpoints/full/vqvae/vqvae_final.pt` | 12 MB | 裸 VQVAE state_dict |
| `checkpoints/full/transformer/generator_final.pt` | 311 MB | 主模型裸 state_dict（**best 权重**，见下） |

**交付权重选择**：`best.pt` 是完整训练状态（含优化器，540 MB），`generator_final.pt` 才是推理用裸权重。
按训练脚本原样导出的是**第 30 epoch** 权重（val 5.3424），明显差于 `best.pt`（epoch 4，val 4.7715），
因此本轮已把 `best.pt` 的 `model_state_dict` 另存为 `generator_best.pt` 并覆盖 `generator_final.pt`，
原 epoch-30 版本保留为 `generator_final_epoch30.pt`。

加载契约已验证：主模型的 BERT 是懒加载冻结子模块，直接 `load_state_dict(strict=False)` 会报 199 个
"unexpected"（全是 BERT 权重）；**先触发一次 forward 让 BERT 物化后再加载，`missing = 0 / unexpected = 0`**，
359 个参数全部匹配。

## 七、复现命令

```bash
# 0) 扁平根目录 + splits（含时长与 alignment 排除）
python scripts/make_dataset_splits.py --out data/full \
  --exclude-file data/quality/alignment-overrun.json

# 1) 阶段 1：VQ-VAE，100 epoch
HF_HUB_OFFLINE=1 python -m src.training.train_vqvae \
  data.synthetic.enabled=false training.data_dir=data/full \
  training.epochs=100 training.checkpoint_dir=checkpoints/full \
  training.output_dir=outputs/full

# 2) feature_extract（原地写入 _audio_features.pt 与 _codes.npy）
HF_HUB_OFFLINE=1 python -m src.data.feature_extract data/full \
  --vqvae-checkpoint checkpoints/full/vqvae/vqvae_final.pt --device cuda

# 3) prune（仅当 extract 有失败片段时）。
#    本轮 0 失败，改用产物完整性校验替代：
python - <<'PY'
import json, pathlib
full = pathlib.Path("data/full")
splits = json.loads((full / "splits.json").read_text())
ids = [c for v in splits.values() for c in v]
missing = [c for c in ids
           if not ((full / c / f"{c}_audio_features.pt").is_file()
                   and (full / c / f"{c}_codes.npy").is_file())]
print("缺产物:", len(missing))
PY

# 4) 阶段 2：Transformer，30 epoch / lr 5e-5
HF_HUB_OFFLINE=1 python -m src.training.train_transformer \
  data.synthetic.enabled=false training.data_dir=data/full \
  training.transformer.vqvae_checkpoint=checkpoints/full/vqvae/vqvae_final.pt \
  training.transformer.splits_file=data/full/splits.json \
  training.transformer.epochs=30 training.transformer.lr=5e-5 \
  training.checkpoint_dir=checkpoints/full training.output_dir=outputs/full

# 对照实验（缩容量 + 加正则）
HF_HUB_OFFLINE=1 python -m src.training.train_transformer \
  data.synthetic.enabled=false training.data_dir=data/full \
  training.transformer.vqvae_checkpoint=checkpoints/full/vqvae/vqvae_final.pt \
  training.transformer.splits_file=data/full/splits.json \
  training.transformer.epochs=30 training.transformer.lr=5e-5 \
  training.transformer.optimizer.weight_decay=1e-3 \
  model.fusion.n_layers=4 model.fusion.dropout=0.2 \
  training.checkpoint_dir=checkpoints/exp_small training.output_dir=outputs/exp_small
```

## 八、本次新增/修改文件

| 文件 | 说明 |
|---|---|
| `scripts/make_dataset_splits.py` | 新增：全量扁平根目录 + §一 规则 splits + 时长/清单排除（commit `34059f6`） |
| `tests/test_make_dataset_splits.py` | 新增：26 项单测 |
| `data/quality/alignment-overrun.json` | 新增：26 条 alignment 越界片段排除清单（全量重扫生成） |
| `src/models/vq_vae.py` | 修改：`_ema_update` 加 `torch.no_grad()`、`codebook.copy_`（commit `475a18f`） |
| `tests/test_vq_vae.py` | 修改：新增两条 EMA 显存泄漏回归测试 |
| `requirements.txt` | 修改：补 `torchcodec==0.16.0`（TorchAudio 2.9+ 的 save/load 后端） |
| `docs/standards/CodeStandards.md` | 修改：§九 依赖清单同步实际文件，新增"系统依赖"小节 |
| `.gitignore` | 修改：纳入 `/data/quality/*.json` |

## 九、云端跑批注意事项（更新版踩坑清单）

在原冒烟报告 §九 之外，本轮新增以下实操要点：

1. **HF 必须离线**：不设 `HF_HUB_OFFLINE=1` 时，transformers 即使缓存命中也会先请求 huggingface.co，
   无代理环境下逐步超时退避，表现为"训练/提取莫名卡住"（实测从 26 秒变成十几分钟）。
2. **`models/` 资产不在 git**：`/models/*` 被忽略，新实例必须重新上传 `vqvae.pt`、`face_landmarker_*.task`、
   `w600k_mbf.onnx`，否则建模型直接失败。
3. **系统库缺口**：精简镜像缺 `libEGL.so.1` 会让 mediapipe 初始化直接 `OSError`（14 项测试失败/挂起）；
   需 `apt-get install -y libegl1 libgl1 libgles2 libglib2.0-0 libsm6 libxext6 libxrender1`。
4. **无卡模式内存上限 2 GiB**（`/sys/fs/cgroup/memory.max`）：`hf_transfer` 多连接下载会被 OOM kill，
   不要在无卡模式下开 `HF_HUB_ENABLE_HF_TRANSFER`；模型权重建议从本机 tar 流上传（实测 13 MB/s，
   云端单线程拉 HF CDN 只有 0.15–0.35 MB/s）。
5. **pip 镜像需测速**：阿里云源在实例上实测仅 0.85 MB/s（官方文档也提示高峰限速），
   换 bfsu/清华后可达 **16.9 MB/s**；装依赖前先测。
6. **数据盘容量要提前算**：全量 28.6k 片段下 `data/full` 达 **108 GB**（每片段 3.84 MB 特征）+
   checkpoint 约 8 GB。新增 1 万片段约再涨 38 GB。本轮数据盘扩容到 180 GB 后占用 117 GB。
7. **硬链接拍平零成本**：`make_dataset_splits.py` 在同盘建硬链接，实测总占用仅增加 0.2 GB（目录项本身），
   不要额外复制数据。
8. **GPU 利用率不是越高越好**：见 §5.1，稳态已达计算上限 74%，进一步压榨需要改代码或改模型结构。

## 十、后续建议

1. **优先改 VQ-VAE 的离散化方式**（本轮诊断指向的真正瓶颈）：
   - 降低码率：由"每 3 帧一个码（10 Hz）"改为每 6–9 帧（3.3–5 Hz），或先做时间平滑再量化；
   - 损失侧加入时间平滑项，惩罚相邻 latent 的码跳变；
   - 目标是让同一表情的码序列稳定下来，使阶段 2 有可学的信号。
2. **用端到端指标评估**：`code_acc` 是苛刻代理，产品关心解码后的 Blendshape 质量
   （本轮 val mse 0.0086 / MAE 0.0390；generate 冒烟 mse 0.0322 / MAE 0.0869）。在改离散化前先确认
   当前质量是否已够用，避免过度优化代理指标。
3. **数据扩容仍然有价值**，但预期收益受离散化方式限制；建议与第 1 项并行推进。
4. **模型容量不必再调**：26.8M 与 18.4M 峰值等价，可用更小配置（更快、更省显存、退化更慢）。
5. **推理 API（第五批）可立即启动**：所需两个权重已下载到本地并验证加载。

## 十一、成本与实例管理

- 本轮实例（4090 24G + 180 GB 数据盘）按量计费；数据盘即使关机仍按 0.0066 元/GB/日计费，
  180 GB 约 **1.2 元/天**。
- 训练产物中只有 `data/full`（108 GB）无法本地重建（需重跑 feature_extract 约 32 分钟），
  其余（仓库、`data/processed`、`models/`、HF 缓存、checkpoint）本地均有备份。
- 因此：**短期内要继续做 VQ-VAE 对照实验 → 关机保留**；**确定要间隔较久 → 释放实例**，
  重建成本约 45 分钟（重传 data/processed 8 分钟 + feature_extract 32 分钟）。
