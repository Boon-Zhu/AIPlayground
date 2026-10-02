# 本地训练脚本冒烟验证报告（L0–L3）

> 日期：2026-10-02 ｜ 设备：RTX 5070 Ti Laptop 12GB（**离电**运行）｜ 结论：L0–L3 全部通过
> 关联：[training-scripts-plan.md](../plans/training-scripts-plan.md)（第四批训练脚本）、
> [preprocess-production-run-plan.md](../plans/preprocess-production-run-plan.md) §五（下游衔接）、
> [.codex/rules/smoke-test.md](../../.codex/rules/smoke-test.md)

## 一、目的与结论

在服务器跑全量之前，用**少量正式数据**在本机把「阶段 1 VQ-VAE → feature_extract → 阶段 2 Transformer」
完整链路走通，确认训练脚本无阻塞性问题，并确定服务器全量需要排除的片段。

结论：

1. L0–L3 五级验证全部通过，训练脚本、断点续跑、splits fail-fast、自回归冒烟均按设计工作。
2. 发现 **19 条 CN-CVS 片段超过 30s 音频上限**，feature_extract 必然失败；必须在服务器生成 splits 前排除。
3. 另发现 **26 条 alignment 末尾越界 >0.2s** 的片段（L3 命中其中 4 条），属 preprocess 源数据质量问题，
   不阻塞训练，可选择性排除。
4. 修复了训练脚本文件日志不完整的问题（`_setup_logging`）。

## 二、抽样设计

由新增脚本 [`scripts/make_smoke_subset.py`](../../scripts/make_smoke_subset.py) 生成，规则：

- 仅取四件套齐全（blendshape / vocals / alignment / summary）的片段；
- 来源内按**时长桶**分层（`T<90` 走 zero-pad 单窗口 / `90≤T≤180` / `T>180`）；
- 来源内按**分组键轮转**（etk 录制组 `G\d+` / cncvs 说话人 `s\d+` / cs2 视频），避免单组主导；
- 用**同盘硬链接**拼成 `{clip_id}/` 直接位于根目录的扁平结构（阶段 2 的 `discover_clip_ids` 只扫一层），
  源目录 `data/processed` 不被修改（已复查：源目录 codes / audio_features 仍为 0）；
- 同时写出 `smoke_manifest.json`（clip 清单）与 `splits.json`（来源内分层 80/10/10）。

| 子集 | 总量 | etk | cncvs | cs2 | splits（train/val/test） |
|---|---|---|---|---|---|
| L2 `data/smoke_l2` | 36 | 21 | 10 | 5 | 28 / 4 / 4 |
| L3 `data/smoke_l3` | 2,400 | 1,399 | 641 | 360 | 1,921 / 239 / 239（prune 后） |

生成命令：

```bash
python scripts/make_smoke_subset.py --size 36   --out data/smoke_l2 --seed 42
python scripts/make_smoke_subset.py --size 2400 --out data/smoke_l3 --seed 42
python scripts/make_smoke_subset.py --out data/smoke_l3 --prune   # feature_extract 之后剔除失败片段
```

## 三、执行结果

| 级别 | 内容 | 结果 | 耗时 |
|---|---|---|---|
| L0 | `pytest tests/test_train_vqvae.py tests/test_train_transformer.py` | **16 passed** | 9.4s |
| L1 | 合成数据 GPU 冒烟（`device=cuda`），两级各 1 epoch | 通过，产物齐全 | 阶段 1 6s / 阶段 2 20s |
| Lp | `check_processed.py` 数据体检 | L2：36/36 通过（0 ERROR / 0 WARN） | <1 min |
| Lp | 同上 | L3：通过 2,396 ｜ ERROR 4 ｜ WARN 14 | ≈15 min |
| L2 | 36 条真实数据完整链路（阶段 1 → feature_extract → 阶段 2，各 2 epoch） | 通过，`best.pt` 产出，`generate` 冒烟触发 | 5s + 15s + 12s ≈ 32s |
| L3 | 2,400 条完整链路，1 epoch | 通过（含 fail-fast 与 resume 各一次） | 阶段 1 7s；feature_extract 7m26s；阶段 2 50s |

L2/L3 覆盖三来源 × 三个时长桶；L3 训练收敛趋势正常（epoch 1 → epoch 2：val loss 1.565 → 1.298，
code_acc 0.396 → 0.442），证明数据、码本、模型三者的 dtype/device/形状契约一致。

## 四、实测吞吐与服务器 ETA 修正

本机离电实测：

| 阶段 | 实测 | 折算全量（28,676 条 / 74,874 窗口） |
|---|---|---|
| feature_extract | **5.37 clip/s ≈ 0.186 s/clip** | 单进程 ≈1.5h（本机离电）；4090 约 0.7–1.2h |
| 阶段 1 VQ-VAE（batch 32） | ≈35 ms/step | 1 个 epoch ≈1.4 min；100 epoch 本机离电 ≈2.3h |
| 阶段 2 Transformer（batch 32） | ≈240 ms/step | 1 个 epoch ≈7.5 min；100 epoch 本机离电 ≈12.5h |

据此修正服务器（4090）全量估算：

| 步骤 | 修正后 |
|---|---|
| 阶段 1 VQ-VAE 100 epoch | 0.5–1.5 h |
| feature_extract 28,676 条 | **0.7–1.2 h**（单进程；比计划里的 0.8s/clip 快 4 倍以上） |
| 阶段 2 Transformer 100 epoch | **4–6.5 h**（现为主导项） |
| **合计** | **约 5–9 h** |

注意：阶段 2 每 epoch 需读取约 110GB 的 `_audio_features.pt`，若数据放在网络盘而非实例本地 NVMe，
耗时可能显著增加（建议同时调大 `data.max_cached_clips`）。

## 五、发现的问题

### 5.1 超过 30s 音频上限的片段（19 条，必须排除）

`WhisperAudioEncoder.extract` 的时长上限为 `max_audio_duration: 30.0`（`configs/model/default.yaml`），
超限片段会直接抛 `ValueError`，导致 `_audio_features.pt` / `_codes.npy` 均不产出。全量扫描 28,676 条
可用片段，全部 19 条超限片段均来自 CN-CVS：

| # | clip_id | 来源 | vocals 时长 (s) | 帧数 |
|---|---|---|---|---|
| 1 | `cncvs_s02026_001_00005` | cncvs | 103.96 | 3118 |
| 2 | `cncvs_s01603_001_00012` | cncvs | 58.92 | 1767 |
| 3 | `cncvs_s01154_001_00016` | cncvs | 46.28 | 1388 |
| 4 | `cncvs_s01603_001_00004` | cncvs | 42.76 | 1282 |
| 5 | `cncvs_s01603_001_00015` | cncvs | 42.20 | 1266 |
| 6 | `cncvs_s01619_001_00006` | cncvs | 41.28 | 1238 |
| 7 | `cncvs_s02026_001_00010` | cncvs | 38.28 | 1148 |
| 8 | `cncvs_s01856_001_00017` | cncvs | 34.84 | 1045 |
| 9 | `cncvs_s02026_001_00006` | cncvs | 34.28 | 1028 |
| 10 | `cncvs_s01541_001_00006` | cncvs | 34.08 | 1022 |
| 11 | `cncvs_s01825_001_00017` | cncvs | 33.88 | 1016 |
| 12 | `cncvs_s00983_001_00020` | cncvs | 33.20 | 996 |
| 13 | `cncvs_s01533_001_00020` | cncvs | 32.68 | 980 |
| 14 | `cncvs_s00505_001_00034` | cncvs | 32.44 | 973 |
| 15 | `cncvs_s01344_001_00022` | cncvs | 31.68 | 950 |
| 16 | `cncvs_s00831_001_00022` | cncvs | 31.28 | 938 |
| 17 | `cncvs_s00397_001_00022` | cncvs | 30.88 | 926 |
| 18 | `cncvs_s00564_001_00013` | cncvs | 30.80 | 924 |
| 19 | `cncvs_s01638_001_00004` | cncvs | 30.60 | 918 |

服务器全量动作：**在生成 splits 前排除这 19 条**。最省事的预筛方式是读 `_vocals.wav` 时长 > 30s。

### 5.2 alignment 末尾越界 >0.2s 的片段（26 条，建议评估后排除）

`check_processed.py` 的判据为 `max(word.end) > vocals 时长 + 0.2s`。全量扫描共 26 条，
其中 **4 条落在 L3 子集内**（下表 ✅ 标记，即 L3 体检报出的 4 个 ERROR）：

| # | clip_id | 来源 | vocals (s) | alignment 末尾 (s) | 超出 (s) | 在 L3 内 |
|---|---|---|---|---|---|---|
| 1 | `cncvs_s00701_001_00048` | cncvs | 0.480 | 1.200 | 0.720 |  |
| 2 | `etk_G00009_42_14_018` | etk | 0.504 | 1.120 | 0.616 |  |
| 3 | `cs2_video_0057_0024` | cs2 | 1.472 | 2.000 | 0.528 |  |
| 4 | `cs2_video_0040_0010` | cs2 | 1.472 | 2.000 | 0.528 |  |
| 5 | `cncvs_s00748_001_00002` | cncvs | 0.400 | 0.880 | 0.480 | ✅ |
| 6 | `cs2_video_xjzw_00017` | cs2 | 1.920 | 2.400 | 0.480 | ✅ |
| 7 | `cs2_video_0040_0038` | cs2 | 1.472 | 1.920 | 0.448 |  |
| 8 | `cs2_video_0007_0009` | cs2 | 1.557 | 2.000 | 0.443 |  |
| 9 | `etk_G00009_51_12_009` | etk | 1.565 | 2.000 | 0.435 |  |
| 10 | `cs2_video_0054_0022` | cs2 | 2.645 | 3.040 | 0.395 |  |
| 11 | `etk_G00015_39_21_031` | etk | 1.542 | 1.920 | 0.377 |  |
| 12 | `cncvs_s00079_001_00015` | cncvs | 3.640 | 4.000 | 0.360 |  |
| 13 | `cs2_video_0057_0005` | cs2 | 1.643 | 2.000 | 0.357 |  |
| 14 | `cs2_video_0049_0018` | cs2 | 2.688 | 3.040 | 0.352 |  |
| 15 | `cncvs_s00343_001_00047` | cncvs | 2.720 | 3.040 | 0.320 |  |
| 16 | `etk_G00004_16_09_033` | etk | 0.641 | 0.960 | 0.319 |  |
| 17 | `cs2_video_0045_0049` | cs2 | 3.691 | 4.000 | 0.309 |  |
| 18 | `etk_G00005_37_06_018` | etk | 1.724 | 2.000 | 0.276 |  |
| 19 | `etk_G00007_63_14_009` | etk | 2.765 | 3.040 | 0.275 |  |
| 20 | `cs2_video_0034_0002` | cs2 | 3.264 | 3.520 | 0.256 | ✅ |
| 21 | `cncvs_s00564_001_00015` | cncvs | 0.400 | 0.640 | 0.240 |  |
| 22 | `cncvs_s00627_001_00001` | cncvs | 0.400 | 0.640 | 0.240 | ✅ |
| 23 | `cncvs_s00076_001_00087` | cncvs | 0.560 | 0.800 | 0.240 |  |
| 24 | `cs2_video_0031_0009` | cs2 | 3.776 | 4.000 | 0.224 |  |
| 25 | `cs2_video_0024_0092` | cs2 | 1.792 | 2.000 | 0.208 |  |
| 26 | `cs2_video_0034_0011` | cs2 | 2.837 | 3.040 | 0.203 |  |

说明：这 26 条 **不阻塞训练**——L3 包含其中 4 条并训练成功，因为 `MultimodalDataset` 会按窗口过滤
时间戳。是否需要排除属数据质量取舍，建议与 5.1 一起在 splits 生成阶段处理。

### 5.3 冻结帧 WARN（L3 内 14 条，仅告警）

相邻帧完全一致占比 >5% 的片段（短片段中占比偏高属预期，短片段本身信息密度低）：

| # | clip_id | 帧数 | 冻结帧 | 占比 |
|---|---|---|---|---|
| 1 | `etk_G00007_01_14_026` | 52 | 11 | 0.216 |
| 2 | `cs2_video_xjzw_00058` | 57 | 12 | 0.214 |
| 3 | `cncvs_s00529_001_00002` | 52 | 10 | 0.196 |
| 4 | `cncvs_s01360_001_00002` | 78 | 15 | 0.195 |
| 5 | `cncvs_s00335_001_00001` | 81 | 13 | 0.163 |
| 6 | `cs2_video_0013_0004` | 124 | 15 | 0.122 |
| 7 | `cncvs_s00612_001_00002` | 72 | 6 | 0.085 |
| 8 | `cs2_video_xjzw_00002` | 67 | 5 | 0.076 |
| 9 | `cncvs_s00701_001_00012` | 80 | 5 | 0.063 |
| 10 | `etk_G00001_04_02_004` | 71 | 4 | 0.057 |
| 11 | `cs2_video_0031_0001` | 127 | 7 | 0.056 |
| 12 | `cs2_video_xjzw_00009` | 72 | 4 | 0.056 |
| 13 | `cs2_video_xjzw_00014` | 80 | 4 | 0.051 |
| 14 | `etk_G00001_02_02_014` | 140 | 7 | 0.050 |

### 5.4 训练日志落盘不完整（已修复）

现象：`outputs/{output_dir}/train_*.log` 只记录了 `src.*` logger 的输出（例如仅两行 BERT 加载），
训练脚本自身的 epoch / val / 保存日志没有进文件。原因是脚本以 `python -m src.training.train_vqvae`
运行时模块 logger 名为 `__main__`，而 `_setup_logging` 只把 handler 挂在 `src` logger 上；
完整日志此前只存在于 Hydra 的 `outputs/{date}/{time}/train_*.log`。

修复：`_setup_logging` 改为把 FileHandler 挂到 **root logger**，并复用 root 既有控制台 handler
（Hydra 已配置）避免重复打印；同时按路径登记/替换自家 FileHandler，避免多轮运行句柄泄漏。
验证结果：stdout 与文件均为 16 行且无重复；训练单测 16 项仍全部通过。

### 5.5 其他

- `check_processed.py` 在 2,400 条上耗时约 15 分钟（≈0.38s/clip），全量 2.87 万条预计约 3 小时，
  服务器上建议按批次并行执行。
- 阶段 2 单个完整 checkpoint 实测 515 MiB（540 MB，含 bf16 BERT state_dict + AdamW 状态），
  `generator_final.pt` 为 310 MiB（326 MB）；按保留策略 100 epoch 约保留 8–9GB。

## 六、服务器全量前动作项

1. 生成 splits 时排除 5.1 的 19 条超长片段（硬性，否则 feature_extract 失败 +
   splits fail-fast）。
2. 决定是否排除 5.2 的 26 条 alignment 越界片段（软性，不阻塞训练）。
3. 数据放在实例本地 NVMe，并适当调大 `data.max_cached_clips`（阶段 2 每 epoch 读约 110GB）。
4. 全量跑批前先按批执行 `check_processed.py` QA，避免把源数据问题带进训练。

## 七、复现命令

```bash
# L0
pytest tests/test_train_vqvae.py tests/test_train_transformer.py -q

# L1（合成数据 GPU 冒烟）
python -m src.training.train_vqvae training.epochs=1 training.batch_size=8 \
  training.device=cuda training.num_workers=0 \
  training.output_dir=outputs/smoke_syn training.checkpoint_dir=checkpoints/smoke_syn
python -m src.training.train_transformer training.transformer.epochs=1 \
  training.transformer.batch_size=4 training.device=cuda training.num_workers=0 \
  training.output_dir=outputs/smoke_syn training.checkpoint_dir=checkpoints/smoke_syn

# Lp
python scripts/check_processed.py data/smoke_l2 --jobs 8

# L2 / L3（真实数据完整链路，以 L3 为例）
python -m src.training.train_vqvae data.synthetic.enabled=false \
  training.data_dir=data/smoke_l3 training.epochs=1 training.batch_size=32 \
  training.device=cuda training.num_workers=4 \
  training.output_dir=outputs/smoke_l3 training.checkpoint_dir=checkpoints/smoke_l3
python -m src.data.feature_extract data/smoke_l3 \
  --vqvae-checkpoint checkpoints/smoke_l3/vqvae/vqvae_final.pt --device cuda
python scripts/make_smoke_subset.py --out data/smoke_l3 --prune
python -m src.training.train_transformer data.synthetic.enabled=false \
  training.data_dir=data/smoke_l3 \
  training.transformer.vqvae_checkpoint=checkpoints/smoke_l3/vqvae/vqvae_final.pt \
  training.transformer.splits_file=data/smoke_l3/splits.json \
  training.transformer.epochs=1 training.transformer.batch_size=32 \
  training.transformer.generate_smoke_interval=1 \
  training.device=cuda training.num_workers=4 \
  training.output_dir=outputs/smoke_l3 training.checkpoint_dir=checkpoints/smoke_l3
```

## 八、本次新增/修改文件

| 文件 | 说明 |
|---|---|
| `scripts/make_smoke_subset.py` | 新增：三来源分层抽样 + 硬链接扁平根目录 + splits + `--prune` |
| `src/training/train_vqvae.py` | 修改：`_setup_logging` 文件日志挂到 root logger（train_transformer 复用） |
| `docs/reports/training-smoke-validation.md` | 新增：本报告 |

## 九、全量训练注意事项（踩坑清单）

以下问题在冒烟验证中都实际遇到过或由代码契约直接决定，服务器全量跑批前逐条核对。

### 9.1 数据与目录

1. **`data/processed/B1..B5` 的嵌套结构不能直接喂阶段 2**。阶段 2 的 `discover_clip_ids`
   只扫描 `data_dir` 下的**一层** `{clip_id}/`（`train_transformer.py:55`），把 `B1` 当 clip_id 会找不到文件。
   阶段 2 的 `--data_dir` 必须是扁平根目录：把片段硬链接/合并成 `{root}/{clip_id}/`。
   阶段 1 走 `rglob("*_blendshape.npy")`（`train_vqvae.py:61`），嵌套结构可以直接用。
   参考 `scripts/make_smoke_subset.py` 或 `preprocess-production-run-plan.md` §五.1 的合并做法。
2. **只纳入 feature_extract 成功的片段**。失败片段缺 `_codes.npy`/`_audio_features.pt`，会被
   `discover_clip_ids` 跳过；若它仍在 `splits_file` 中，阶段 2 会直接抛
   `ValueError: splits 文件 ... 含未知 clip_id`（T-10 fail-fast，`train_transformer.py:88`）。
   全量必须先排除第 5.1 节的 19 条超长片段，并评估第 5.2 节的 26 条 alignment 越界片段。
3. **阶段 1 的数据源建议单独整理**。阶段 1 只认 blendshape，会把没有 `_summary.json` 的失败片段
   一起训进去（它的划分只看 `.npy` 文件列表），如需严格对齐，给阶段 1 也准备一个只含 ok 片段的根目录。
4. **splits 划分依据**：etk 按录制组、CN-CVS 按说话人清单、cs2_video 按 `mode`，不要用全局随机
   （`preprocess-production-run-plan.md` §一 split 映射）。v0.1 不评估 test 集，只打印规模。

### 9.2 配置项（Hydra 覆盖）

5. **必须显式关掉合成数据**：`configs/data/default.yaml` 默认 `synthetic.enabled: true`，
   真实训练两级都要传 `data.synthetic.enabled=false`。
6. **`vqvae_checkpoint` 路径要覆盖**：默认值是 `models/vqvae.pt`，而阶段 1 只导出到
   `checkpoints/vqvae/vqvae_final.pt`。阶段 2 与 feature_extract 必须指向**同一个** checkpoint。
7. **相对路径从启动目录解析**：`configs/config.yaml` 设了 `hydra.job.chdir: false`，
   `data_dir` / `checkpoint_dir` / `output_dir` 都是相对 cwd；在仓库根目录启动。
8. **阶段 2 的 epoch 数在子节里**：`training.epochs` 是阶段 1 的，阶段 2 用
   `training.transformer.epochs`（其余同理：`lr/batch_size/loss_weights/...`）。
9. **断点续跑**：`training.resume=checkpoints/.../checkpoint_epoch_N.pt`（完整状态）；
   checkpoint 保留策略为最近 5 个 + 每 10 epoch 里程碑永久保留。

### 9.3 数据产物依赖与一致性

10. **`codes.npy` 与 VQ-VAE 码本绑定（B3-25）**：任何 VQ-VAE 重训都会让已有码失效。
    重跑时先删除 `_codes.npy` 再执行 feature_extract（它会只补缺失的码）；
    若用 `--force` 则连 110GB 的 `_audio_features.pt` 一起重算，代价很大。
    反过来，两个产物都在时 feature_extract **整片跳过**，只换 checkpoint 参数不会生效。
11. **feature_extract 需要 `_vocals.wav`**（Whisper 输入）；阶段 1 不需要音频，可以并行先跑。
    `_audio_features.pt` 与 VQ-VAE 无关，只有 `_codes.npy` 依赖 checkpoint。

### 9.4 运行环境

12. **必须有 NVIDIA GPU**：`resolve_device()` 在 CUDA 不可用时直接抛 `RuntimeError`；
    容器/沙箱内注意 GPU 可见性（本机沙箱内 NVML 被拦截，需在普通终端或沙箱外运行）。
13. **HF 权重就位**：feature_extract 用 `openai/whisper-large-v3`，阶段 2 用 `bert-base-chinese`
    （`freeze: true` 但仍需前向）。离线环境设 `HF_HUB_OFFLINE=1`；下载可用已登记的 `hf-mirror.com`。
14. **阶段 2 只训练 fusion + code_proj + code_head + start（≈26.8M 参数）**，Whisper / BERT /
    VQ-VAE 全冻结；训练路径只用预计算的 `_audio_features.pt`，**不会加载 Whisper**。
15. **DataLoader 与 I/O**：`training.num_workers=4`；阶段 2 每个 epoch 要读完全部
    `_audio_features.pt`（约 110GB/epoch）。数据放实例本地 NVMe，并适当调大
    `data.max_cached_clips`（默认 32，仅缓存 32 个片段）。

### 9.5 产物与日志

16. **日志**：`_setup_logging` 已修复，`outputs/{output_dir}/train_*.log` 现在包含完整训练过程；
    Hydra 另写一份 `outputs/{date}/{time}/train_*.log`。
17. **TensorBoard**：`outputs/{output_dir}/tb/vqvae|transformer/`，关键标量
    `train_epoch/*`、`val/*`、`val/generate_*`（自回归冒烟，默认每 5 epoch）。
18. **最终交付权重**：`checkpoints/vqvae/vqvae_final.pt`（裸 VQVAE state_dict，供 feature_extract
    与阶段 2）与 `checkpoints/transformer/generator_final.pt`（裸主模型 state_dict，供第五批推理 API；
    含懒加载后的 BERT，加载需 `strict=False`）。v0.1 不产出推理 API、Savitzky-Golay 平滑与可视化。

## 十、全量训练存储估算（基于当前数据）

口径：四件套齐全的片段共 28,676 条，其中 19 条超长片段会被排除，实际进入训练约 28,657 条；
下表按 28,676 条**上限**估算。两级各 100 epoch，checkpoint 保留策略为
「最近 5 个 + 每 10 epoch 里程碑」。大小按**十进制 GB** 计；`du -sh` 显示 GiB 时会小约 7%，
另外 2.9 万个片段目录的小文件 4KB 块开销约 0.5 GB。

| 项目 | 计算依据 | 大小 |
|---|---|---|
| `data/processed`（preprocess 产物） | `du` 实测 5.4 GB（vocals 3.86 GB + blendshape 0.74 GB + json/状态文件） | **5.4 GB** |
| `_audio_features.pt`（feature_extract 产出） | 28,676 × (1500×1280) bf16 = 3.84 MB/clip | **110.1 GB** |
| `_codes.npy` | 28,676 × (T//3) int64，语料合计 382 万帧 | **0.01 GB**（9.7 MiB） |
| 阶段 1 checkpoint | 16 个保留点 × 32.7 MB + `vqvae_final.pt` 11.6 MB | **0.53 GB** |
| 阶段 2 checkpoint | 16 个保留点 × 540 MB + `generator_final.pt` 326 MB | **9.0 GB** |
| TensorBoard + 运行日志 | 两级合计约 42 万训练步，按 `log_interval=10` 记录 | **< 0.5 GB** |
| HF 权重（whisper-large-v3 + bert-base-chinese） | 实际只需单份权重（缓存目录含多份修订，本机为 24 GB + 1.6 GB） | **4–7 GB** |
| Python 环境（.venv，含 CUDA 版 torch） | 本机实测 | **6.4 GB** |
| **合计（不含 data/raw 与上传暂存）** | | **≈ 136 GB** |
| **建议预留** | 含上传暂存/解包、失败重跑、日志余量 | **180–200 GB** |

补充说明：

- 扁平根目录用**同盘硬链接**合并时额外占用为 0；若跨文件系统复制，需要 +5.4 GB（复制全部四件套）
  或 +115 GB（连同特征产物）。
- 阶段 2 每次 checkpoint 落盘瞬时多写 1 个文件（540 MB），峰值比最终值高不到 1 GB。
- 若服务器同时保留原始数据集（CN-CVS 106 GB + EmotionTalk 68 GB + CH-SIMS 12 GB ≈ 186 GB），
  存储需求会翻倍以上；训练本身**不需要**这些原始素材。
- 若选择「本地跑 feature_extract + 上传产物」的方案，则服务器上省掉 110 GB 的本地计算，
  但上传量从 5.4 GB 变成约 115 GB，需要在带宽与算力之间权衡。
