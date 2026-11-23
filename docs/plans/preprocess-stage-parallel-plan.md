# Preprocess 阶段级并行编排器（双角色并发池）

> 生命周期契约更新（2026-11-22）：本文保留历史设计与运行事实。后续结果判定、续跑、指定重试及状态查询统一通过生命周期模块，旧结果仅显式导入；以[集中问题审阅接口契约](failure-review-interface.md)为准。历史 checkpoint／失败清单格式不再作为新调用方接口。

> 日期：2026-09-24 ｜ 状态：**已实现**（标定待接电后执行）｜ 依赖：[preprocess-production-run-plan.md](preprocess-production-run-plan.md)、[reports/cncvs-yield-timing-eval.md](../reports/cncvs-yield-timing-eval.md)
> 结论摘要：串行全管线受 MediaPipe 逐帧推理主导（etk 单 clip ≈ 视频 9.2s / 音频 0.4s，CPU 实际只用 ~1.7/20 核），
> 改为「V 个纯 CPU 视频 worker + A 个 GPU 音频 worker 并发」后，AC 标定确认单 clip 提速 **2.3–2.5×**，
> 全语料（29,082 clip）墙钟 **39h → ≈13–19h**（V=6，生产默认已设为 6）。

## 一、决策（2026-09-24 定稿）

| # | 决策 | 结论 |
|---|---|---|
| P1 | 并发拓扑 | **双角色并发池**：V 个视频 worker（重采样 + MediaPipe，纯 CPU）与 A 个音频 worker（音轨提取 + demucs + 16k 重采样 + ASR，GPU）同时运行，父进程只做扫描/进度/门禁/摘要/报告 |
| P2 | 落地形态 | 扩展现有 CLI：`python -m src.data.preprocess --mode split`；实现放新模块 `src/data/preprocess_split.py`；**serial 仍为默认** |
| P3 | 失败语义 | 角色独立：视频失败的 clip 仍可能留下 `_vocals.wav`/`_alignment.json`（不影响训练消费）；finalize 按「视频失败优先」归类 |
| P4 | 默认并发 | `video_workers: 4`、`audio_workers: 1`、`worker_restart_limit: 2`（写进配置，CLI 可覆盖；待标定后调整） |
| P5 | 长跑容错 | 父进程监督 worker；非零退出时按「缺状态 sidecar」的剩余 clip 重启补跑，达到上限则留待续跑并以退出码 1 结束 |
| P6 | 验收方式 | 扩展 `scripts/gpu_batch_smoke.py --mode split`：同一批样本对 V=2/4/6 各跑一轮，沿用显存/RAM/AC 采样 |

## 二、实现

**配置与 CLI**

- `configs/pipeline/default.yaml` 的 `preprocess:` 新增：`mode: serial`、`video_workers: 4`、`audio_workers: 1`、`worker_restart_limit: 2`、`progress_poll_seconds: 2`。
- CLI 新增 `--mode {serial,split}`、`--video-workers`、`--audio-workers`、`--restart-limit`；split 结束时若有未完成 clip → 退出码 1（可重跑续跑），其余（含 clip 级失败）退出码 0，与串行一致。

**阶段方法与产物**

- `ClipPreprocessor` 拆出三个**不含质量门**的阶段方法，serial 的 `_process_one` 按「音频准备 → 视频 → ASR」调用它们并保留原有门禁，行为与产物不变：
  - `prepare_vocals` → `{clip}_vocals.wav`
  - `extract_blendshape` → `{clip}_blendshape.npy`（原子写）+ 帧统计
  - `align_transcript` → `{clip}_alignment.json`（原子写）+ 词数
- Blendshape/Alignment 产物改为**原子写**（tmp + `os.replace`），使「文件存在 = 完整」在并行/续跑下成立。
- 新状态 sidecar（原子写、保留供审计）：`{clip}_video_status.json` / `{clip}_audio_status.json`，含 `status/error/step/category/steps/stats|word_count`。
- 父进程 finalize 集中判定门禁（有效帧占比 `min_valid_frame_ratio`、时间对齐词数 ≥1），写出与串行同 schema 的 `preprocess_report.json` / `preprocess_failures.json` / checkpoint；报告条目新增可选 `stats`。
- 运行摘要写入 `{output}/preprocess_split_run.json`：workers / restarts / unfinished / wall_seconds / succeeded / failed。
- `preprocess.py` 的 `torch`/`torchaudio` 改为方法内懒加载，视频 worker 不再加载 torch（RAM 余量换并发度）。

**生产用法（每 shard 一条命令）**

```bash
python -m src.data.preprocess data/raw_shards/B1 -o data/processed/B1 \
  --mode split --video-workers 4 --audio-workers 1
```

续跑：同命令重跑即按 checkpoint + 状态 sidecar 跳过已完成部分；`--force` 全量重算。

## 三、测试与验收

- 单元测试：`tests/test_preprocess_split.py`（17 项）覆盖分片确定性、sidecar 原子写、finalize 合并与门禁（视频/音频失败、占比不足、stats 缺失跳过、空对齐、摘要失败）、checkpoint 与阶段级续跑、worker 重启监督、CLI 分发与退出码；另在 `test_blendshape_extract.py` / `test_asr_align.py` 各加 1 项原子写测试。
- 回归：串行模式全部既有测试通过（**全量 624 passed**）。
- 已完成的真实链路验证：2 条 CN-CVS 经 `--mode split --video-workers 2 --audio-workers 1` 跑通（2 成功 / 0 失败 / 0 未完成），产物含 5 个契约文件 + 2 个 sidecar；二次运行「所有片段已完成，无需处理」。
- **产物一致性（4 条 CN-CVS，serial vs split(V=2,A=1)）**：`_blendshape.npy` **逐元素完全一致**；
  `_summary.json`、报告状态、失败清单、checkpoint **完全一致**。`_vocals.wav` / `_alignment.json`
  存在微小差异（词数一致、`max|Δt| ≤ 0.08s`）——**serial 连跑两次同样出现**（vocals `max|Δ|=5.8e-3`），
  属 demucs/ASR 的既有 GPU 非确定性，与 split 无关，训练窗口按 3s 切分不受影响。
- **AC 标定结果（2026-09-24，`ac_online=1` 全程记录）**，单位 s/clip：

  | 样本 | V=1 | V=2 | V=3 | V=4 | V=5 | V=6 | 串行 N=2 基线 | V=6 提速 |
  |---|---|---|---|---|---|---|---|---|
  | CN-CVS（24 条） | 1.80 | 1.21 | 0.96 | 0.88 | 0.88 | **0.88** | 2.17 | **2.5×** |
  | cs2_video（12 条） | 3.76 | 2.59 | 2.09 | 1.92 | 1.92 | **1.59** | 3.72 | **2.3×** |
  | mix（36 条：30 etk + 6 cs2） | 10.31 | 5.76 | 4.37 | 3.87 | 3.09 | **2.92** | 6.71 | **2.3×** |

  V=6 资源：峰值显存 4.2–4.7GB、峰值 RAM 6.2–8.7GB、平均忙碌核数 6.8–8.8/20、重启 0、未完成 0。
  CN-CVS 在 V=4 即饱和（小视频被启动开销主导）；mix 在 V=6 仍略优。**生产默认 `video_workers: 6`**。

  **全语料估算**：小样本口径（启动开销未摊销）≈19h；按 7k clip/分片摊销后 ≈13h → 取 **≈13–19h**
  （串行 N=2 的 39h → 2.1–3×）。建议首个生产分片跑完后用 `preprocess_split_run.json` 复核实际摊销值。

- **长跑容错与续跑验收**：8 条 etk、V=1，运行 25s 时 `kill -9` 视频 worker（已完成 2/8）→ 监督日志
  「重启补跑 6 个 clip」，最终 **8 成功 / 0 失败 / 0 未完成（重启 1 次）**；同 shard 重跑 → 全部跳过（0 成功 / 0 失败）。

## 四、假设

- 串行模式保持默认；split 为生产模式，待标定后切换。
- MediaPipe 降采样 / 两阶段 ROI / 帧跳过不在本方案内（单独质量验证任务）。
- LLM 摘要不在场内（v0.1 为确定性装配），finalize 由父进程串行完成。
- 每个 shard 由一个编排器进程管理，不再需要「两个终端各跑一个 full-pipeline worker」。
