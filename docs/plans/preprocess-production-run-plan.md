# Preprocess 生产跑批方案（etk + cs2_video + CN-CVS）

> 生命周期契约更新（2026-11-22）：本文保留历史设计与运行事实。后续结果判定、续跑、指定重试及状态查询统一通过生命周期模块，旧结果仅显式导入；以[集中问题审阅接口契约](failure-review-interface.md)为准。历史 checkpoint／失败清单格式不再作为新调用方接口。

> 日期：2026-09-24（重排）｜ 状态：**五批全部完成（2026-10-01）**，实测 28,676 可用 clip / 35.43h / 墙钟 11.75h
> 依据：[reports/real-data-training-eval.md](../reports/real-data-training-eval.md)、[reports/cncvs-yield-timing-eval.md](../reports/cncvs-yield-timing-eval.md)、[preprocess-stage-parallel-plan.md](preprocess-stage-parallel-plan.md)
> 范围：data/raw 中 **etk 19,250 + cs2_video 2,356 + CN-CVS 7,476 = 29,082 clip**；aqgy3/4/5、csbgs2、test*（2,047 clip）经人眼检查为影视原片直截、多人脸频发，本轮排除（保留在 data/raw，可后续追加批次）。
> 执行模式：**阶段级并行 `--mode split --video-workers 6 --audio-workers 1`**（AC 标定 2026-09-24）；文本摘要为确定性装配（无 API、无谷段排期）。

## 一、范围与量

| 数据集 | clip 数 | 原始时长 | 可用率（抽样估 → **生产实测**） | **可用 clip** | **可用时长** |
|---|---|---|---|---|---|
| EmotionTalk（etk_*，15 组） | 19,250 | 23.60h | 96.7% → **99.44%**（19,142/19,250） | **19,142** | **23.46h** |
| CH-SIMS video 家族（cs2_video_*） | 2,356 | 2.38h | 72.2%（26/36）→ **95.46%**（2,249/2,356） | **2,249** | **2.27h** |
| CN-CVS（cncvs_*，122 说话人） | 7,476 | 10.02h | 96.7% → **97.45%**（7,285/7,476） | **7,285** | **9.70h** |
| **合计** | **29,082** | **36.00h** | 加权 **98.60%** | **28,676** | **35.43h** |

> 上表为 **2026-10-01 五批全部跑完后的实测终值**（可用时长按 `_vocals.wav` 时长求和，不含 16 条残留产物的失败 clip）。
训练量对照：v0.1 目标 30–50h，**35.43h 落在区间内、已过下限**；进一步增量由后续数据源（CN-CVS 扩容 / CHEAVD 等）另行评估。
> cs2_video 的抽样可用率（72.2%，36 条样本）明显低估：B4 全量 2,356 条实测失败率仅 4.5%，
> 说明「多人脸/检不到脸」主要集中在被排除的 aqgy 家族，cs2_video 本身质量好得多。

**split 映射（供下游训练划分，preprocess 阶段不消费）**

| 源 | 划分依据 | train | val | test |
|---|---|---|---|---|
| etk | 录制组级固定 | G00002/04/05/06/07/08/09/10/11/13/14（15,413） | G00001/G00012（1,908） | G00003/G00015（1,929） |
| cs2_video | meta.csv `mode` | 1,424 | 461 | 471 |
| CN-CVS | 清单 `split`（`data/cn-cvs/cncvs_speech_v1_manifest.json`） | 6,051（98 说话人） | 763（12） | 662（12） |

**起跑前置条件（已满足）**：cs2_video 背景上下文已就绪——`data/raw` 中 **1,631 条 `context.json`**
（2026-09-27 网页端 AI 补齐最后 172 条后全量 `validate_context` 通过，其中 777 条含场次情节概述
`scene_summary`）；其余 725 条按既有可选契约使用空上下文（第 1 层 deferred 的 14 个家族，含人工判定
不可标注的 `0055`）。文本摘要为确定性装配，无需 API 放行与谷段排期。

## 二、执行方式

### 2.1 输入农场（硬链接，不占数据空间、不污染 data/raw）

按批次生成 `data/raw_shards/{B1..B5}/{clip_id}/`，对每个 clip 硬链接 `video.mp4`、`transcript.txt`、
`audio.wav`（etk 与 CN-CVS 有；cs2_video 无——音轨在 `video.mp4` 内，走 PyAV 分支）、`context.json`
（存在时）。`labels.json` 等标注文件不参与 preprocess 链路（Dataset 也不需要），农场不复制，需要标注时
从 `data/raw` 读取。中间产物（`*_raw.wav`、`*_30fps.mp4`）只落在农场目录并在阶段结束时清理，`data/raw` 始终只读。

```bash
python scripts/make_preprocess_batches.py             # 建 5 批农场 + 写 clip_ids.json/manifest + 打印命令
python scripts/make_preprocess_batches.py --dry-run   # 只看计划（2026-09-27 实测：5 批 29,082 clip）
python scripts/make_preprocess_batches.py --clean --batches B1   # 该批跑完/QA 后清理农场
```

脚本要点：批次定义与 §三一致（etk 整组不拆；cs2_video 归 B4、CN-CVS 归 B5）；同盘硬链接、跨盘自动回退
`shutil.copy2`；幂等（重跑只补缺失文件，因此**补齐 cs2_video 剩余 context 后重跑即可补链**）；产出
`data/raw_shards/{B}/clip_ids.json` 与 `data/raw_shards/batches_manifest.json`；构建后校验每 clip 的
`video.mp4`/`transcript.txt` 是否齐备，缺失则退出码 1。

### 2.2 每批一条命令（阶段级并行）

```bash
python -m src.data.preprocess data/raw_shards/B1 -o data/processed/B1 \
  --mode split --video-workers 6 --audio-workers 1
```

- 角色：6 个纯 CPU 视频 worker（视频重采样 + MediaPipe）+ 1 个 GPU 音频 worker（音轨提取 + demucs + 16k 重采样 + ASR 对齐）；父进程做扫描、门禁、确定性摘要、报告与 checkpoint。
- 资源包络（AC 标定）：峰值显存 **≤4.7GB**、峰值 RAM **≤8.7GB**、平均忙碌核数 7–9/20；**同一时间只跑一个批次**。
- 续跑：同命令重跑即跳过已完成部分（checkpoint + 阶段 sidecar）；`--force` 全量重算。
- 容错：worker 被 OOM/kill 后自动重启补跑（默认每 worker 重启上限 2）；超限的 clip 不写 checkpoint、退出码 1，重跑即续跑。
- 监控产物：`preprocess_split_run.json`（restarts / unfinished / wall_seconds）、`preprocess_report.json`、`preprocess_failures.json`，以及每 clip 的 `*_video_status.json` / `*_audio_status.json`。

### 2.3 单 clip 产物（Dataset 契约）

`{clip_id}_vocals.wav`（16k 单声道）、`{clip_id}_blendshape.npy`（T,52，原子写）、`{clip_id}_alignment.json`（词级时间戳 ≥1，原子写）、`{clip_id}_summary.json`（`{emotion, traits, context}`，确定性装配，≤512 token）；另保留两个状态 sidecar 供审计。

## 三、批次划分与墙钟

批次只用于**调度与 QA 粒度**：各批输入/输出/checkpoint 独立，可自由拆分或合并；etk 保持「整组进同一批」，不破坏后续组级 split。

| 批 | 内容 | clip 数 | 墙钟（稳态估算） | 墙钟（保守上界） |
|---|---|---|---|---|
| B1 | etk train G00002/04/05/06 | 4,960 | ≈3.2h | ≈4.1h |
| B2 | etk train G00007/08/09 | 5,069 | ≈3.2h | ≈4.2h |
| B3 | etk train G00010/11/13/14 | 5,384 | ≈3.4h | ≈4.5h |
| B4 | etk val/test G00001/03/12/15 + cs2_video 全量 | 6,193 | ≈2.8h | ≈4.2h |
| B5 | CN-CVS 全量 | 7,476 | ≈0.8h | ≈1.8h |
| **合计** | 29,082 | — | **≈13.4h** | **≈18.8h** |

口径说明：稳态估算用标定样本扣除启动摊销后的速率（etk ≈2.3 / cs2_video ≈0.58 / CN-CVS ≈0.375 s/clip @V=6）；保守上界直接用标定实测（etk 2.92 / cs2_video 1.59 / CN-CVS 0.88 s/clip，小样本启动开销未摊销）。**建议 B1 跑完后用 `preprocess_split_run.json` 的 wall_seconds 复核并回填本表**；若稳态接近上界，可把 B1/B2 再各拆两半。

**B1 实测回填（2026-09-27，AC、`--mode split --video-workers 6 --audio-workers 1`）**：

| 指标 | 实测 | 对照 |
|---|---|---|
| 墙钟 | **2.63h**（9,462.7s） | 稳态估算 3.2h / 保守上界 4.1h |
| 单 clip | **1.91s** | 标定小样本 2.92s（启动摊销后更低） |
| 成功 / 失败 | **4,942 / 18**（yield **99.64%**） | etk 抽样期望 96.7% |
| 失败分类 | 连续缺失超限 17 + 全帧无人脸 1 | 均在既有 category 内 |
| 重启 / 未完成 | 0 / 0 | — |
| 产物磁盘 | 928MB（≈190KB/clip） | — |
| 农场中间件残留 / data/raw 污染 | 0 / 0 | — |

**B2 实测回填（2026-09-28，同一口径）**：

| 指标 | 实测 | 对照 |
|---|---|---|
| 墙钟 | **2.58h**（9,299.2s） | 稳态估算 3.2h / 保守上界 4.2h |
| 单 clip | **1.84s** | B1 实测 1.91s |
| 成功 / 失败 | **5,059 / 10**（yield **99.80%**） | etk 抽样期望 96.7% |
| 失败分类 | 连续缺失超限 9 + 全帧无人脸 1 | 均在既有 category 内，全部落在 blendshape 步 |
| 重启 / 未完成 | 0 / 0 | — |
| 产物磁盘 | 916MB（≈181KB/clip） | B1 928MB |
| 农场中间件残留 / data/raw 污染 | 0 / 0 | — |
| 抽查（10 条） | vocals 16k 单声道、blendshape (T,52) float32、对齐词数 8–35、summary 三字段齐备 | 失败片段无 blendshape 残留 |

**B5 实测回填（2026-09-29，同一口径）**：

| 指标 | 实测 | 对照 |
|---|---|---|
| 墙钟 | **1.10h**（3,971.4s） | 稳态估算 0.8h / 保守上界 1.8h |
| 单 clip | **0.53s** | 标定 0.88s；**瓶颈是音频角色（≈1.03 s/clip @1 worker），不是视频** |
| 成功 / 失败 | **7,285 / 191**（yield **97.45%**） | CN-CVS 抽样期望 96.7%（实测更优） |
| 失败分类 | 连续缺失超限 178 + 有效帧占比不足 12 + 全帧无人脸 1 | 全部落在 blendshape 步 |
| 重启 / 未完成 | 0 / 0 | — |
| 产物磁盘 | 1.5GB（≈210KB/clip） | — |
| 农场中间件残留 / data/raw 污染 | 0 / 0 | — |
| 抽查（500 条） | vocals 16k 单声道、**静音 0 条**（`audio.wav` 分支生效）、blendshape (T,52) float32、对齐词数 ≥1 | — |

角色耗时实测（B5 运行中抽样 2 分钟）：视频 230 clip/min（≈1.6 s/clip/worker，V=6 合计 0.26 s/clip 墙钟）；
音频 58.5 clip/min（**≈1.03 s/clip**，A=1）。视频约 25 分钟即全部做完，之后只有音频 worker 在跑，
因此 CN-CVS 是**音频长杆**——A=1 时 B5 下界约 2.1h（受视频提前完成后 CPU 释放加速，实测 1.10h）。
若后续要压 CN-CVS 时长，优先把 `--audio-workers` 提到 2（需先确认显存余量），而非加视频 worker。

**B4 实测回填（2026-09-30，同一口径）**：

| 指标 | 实测 | 对照 |
|---|---|---|
| 墙钟 | **2.70h**（9,718.8s） | 稳态估算 2.8h / 保守上界 4.2h |
| 单 clip | **1.57s** | cs2_video 段 ≈1.08s、etk 段 ≈1.84s 的加权 |
| 成功 / 失败 | **6,029 / 164**（yield **97.35%**） | 分层看：**cs2_video 95.46%**（2,249/2,356）、**etk 98.51%**（3,780/3,837） |
| 失败分类 | 连续缺失超限 125（cs2 91 + etk 34）+ 全帧无人脸 35（etk 23 + cs2 12）+ 有效帧占比不足 4（cs2） | 全部落在 blendshape 步 |
| 重启 / 未完成 | 0 / 0 | — |
| 产物磁盘 | 1.1GB（≈180KB/clip） | — |
| 农场中间件残留 / data/raw 污染 | 0 / 0 | — |
| **mp4 音轨回退分支** | cs2_video 音频 2,356/2,356 全成功；抽查 40 条 vocals 静音 0 条（RMS 0.007–0.126），时长 1.26–8.85s | 该分支首次在生产量级验证通过 |
| 抽查（10 条混合） | vocals 16k 单声道、blendshape (T,52) float32、对齐 6–48 词、summary 三字段齐备；有 `context.json` 的 cs2 clip 产出「情感/性格/剧情语境」装配摘要 | — |

**B3 实测回填（2026-10-01，同一口径）**：

| 指标 | 实测 | 对照 |
|---|---|---|
| 墙钟 | **2.74h**（9,869.2s） | 稳态估算 3.4h / 保守上界 4.5h |
| 单 clip | **1.83s** | etk 各批 1.84–1.91s |
| 成功 / 失败 | **5,361 / 23**（yield **99.57%**） | etk 抽样期望 96.7% |
| 失败分类 | 连续缺失超限 22 + 全帧无人脸 1 | 全部落在 blendshape 步，失败 clip 无残留产物 |
| 重启 / 未完成 | 0 / 0 | — |
| 产物磁盘 | 997MB（≈185KB/clip） | — |
| 农场中间件残留 / data/raw 污染 | 0 / 0 | — |
| 抽查（10 条） | vocals 16k 单声道、blendshape (T,52) float32、对齐 3–38 词、summary 三字段齐备 | — |

### 3.1 五批实测总表（2026-10-01 全量完成）

| 批 | 内容 | clip | 成功 | 失败 | yield | 墙钟 | 单 clip | 重启/未完成 | 残留 blendshape |
|---|---|---|---|---|---|---|---|---|---|
| B1 | etk G00002/04/05/06 | 4,960 | 4,942 | 18 | 99.64% | 2.63h | 1.91s | 0 / 0 | 0 |
| B2 | etk G00007/08/09 | 5,069 | 5,059 | 10 | 99.80% | 2.58h | 1.84s | 0 / 0 | 0 |
| B3 | etk G00010/11/13/14 | 5,384 | 5,361 | 23 | 99.57% | 2.74h | 1.83s | 0 / 0 | 0 |
| B4 | etk G00001/03/12/15 + cs2_video | 6,193 | 6,029 | 164 | 97.35% | 2.70h | 1.57s | 0 / 0 | 4 |
| B5 | CN-CVS | 7,476 | 7,285 | 191 | 97.45% | 1.10h | 0.53s | 0 / 0 | 12 |
| **合计** | — | **29,082** | **28,676** | **406** | **98.60%** | **11.75h** | 1.45s | **0 / 0** | **16** |

产物总量 ≈5.4GB（B1 928MB / B2 916MB / B3 997MB / B4 1.1GB / B5 1.5GB），磁盘余量 725GB，无中间件残留、无 `data/raw` 写入。
**全量墙钟 11.75h，落在稳态估算 13.4h 与保守上界 18.8h 之下**；失败 406 条（1.40%）全部为 blendshape 类既有 category，
0 条「其他」、0 条 LLM/摘要失败、0 次 worker 重启、0 条未完成。

分批理由：单批 3–4.5h 可在工作日内跑完并当场 QA；B4 把 etk 的 val/test 组与 cs2_video 放在一起，避免与 train 组混跑；B5（CN-CVS）特征差异大（224×224、mp4 无音轨、yield 结构不同）单独成批，便于独立验收。

## 四、质量门与逐批 QA

已由 `ClipPreprocessor` 强制（失败即 `status=error`，写入 `preprocess_failures.json`）：

1. **时间对齐信号词数 ≥1**（空对齐视为失败）；
2. **Blendshape 有效帧占比 ≥ `blendshape_extract.min_valid_frame_ratio`（默认 0.5）**；
3. 全帧无人脸 / 连续缺失 >15 帧 / 多人脸占比 >50% 等既有异常分类。

每批完成后：

- 核对 `preprocess_report.json` 的 `total / succeeded / failed` 与**生产实测** yield 是否吻合（etk ≈99.4%、cs2_video ≈95.5%、CN-CVS ≈97.5%）；
- 查看 `preprocess_failures.json` 的 category 分布（预期集中在 blendshape 类；出现「其他」需排查环境）；
- 抽查 10 条（听 vocals、看 blendshape 幅度、读 alignment 词数与 summary）；
- 记录本批 `wall_seconds / restarts / unfinished`（写入批次日志）。

## 五、下游衔接

1. **合并**：各批产物保留在 `data/processed/{B1..B5}`（批次间 clip 目录互不重叠）；feature_extract 可按批执行，或把可用 clip 目录硬链接合并到统一根目录。
   **必须排除失败 clip**：合并/feature_extract 的输入清单取自每批 `preprocess_report.json`（`status=ok`），并减去
   `preprocess_failures.json` 的 `av_failures`。原因：`有效帧占比不足` 属 finalize 门禁，视频阶段产物已原子写入，
   失败 clip 仍会留下 `_blendshape.npy`（已跑批次合计 **16 条**：B5 12 + B4 4，B1/B2 为 0）；它们缺 `_summary.json`，`MultimodalDataset`
   的 `_REQUIRED_FILES` 会拒绝加载，但 `feature_extract` 只校验 vocals+blendshape，**会**白跑这些 clip。
2. **feature_extract**：GPU ≈0.8s/clip，可用 ≈27.5k clip ≈ **6.1h（单进程）/ 1.5–2h（N=3–4）**；无 MediaPipe，显存需求低；产物 `.pt`(1500,1280) + `codes.npy`（bf16 约 82GB）。
3. **划分文件**：按 §一 的 split 映射（etk 组级 / cs2_video mode / CN-CVS 清单）生成阶段 2 训练所需 splits，仅纳入 `status=ok` 的 clip。
4. **文本输入**：`summary_mode=deterministic`——cs2_video 使用 `current_emotion + traits + 场次情节概述 + 对话上下文`，CN-CVS 使用当前台词 + ±2 邻句，etk 仅当前台词；缺失字段以「未知」占位。

## 六、风险与待办

| 项 | 状态 / 动作 |
|---|---|
| **生产跑批本体** | ✅ **五批全部完成（2026-09-27 → 2026-10-01）**：29,082 clip → 28,676 可用（98.60%）/ 406 失败，墙钟 **11.75h**，0 重启 / 0 未完成 |
| 失败 clip 排除 | ⏳ 合并与 feature_extract 前必须按 §五.1 生成 ok 清单（减去 406 条 `av_failures`；其中 16 条仍留有 `_blendshape.npy`） |
| 批次农场脚本 | ✅ 已落地 `scripts/make_preprocess_batches.py`（幂等/清理/必备文件校验；2026-09-27 dry-run 实测 5 批 29,082 clip 与 §三一致） |
| MediaPipe 逐帧优化（0.5× 检测输入，≈−15h） | 未做：Blendshape 输出有 mean&#124;Δ&#124; 0.02–0.10、部分帧最大 0.26 的漂移，需先做质量验证；CN-CVS 不适用 |
| cs2_video 上下文覆盖 | **1,631/2,356 有 `context.json`（第 2 层池 1,631 条 100% 覆盖，含 777 条 `scene_summary`）**；其余 725 条属第 1 层 deferred（variety / short_drama / 人工判定不可标注），按空上下文处理（契约允许）。2026-09-27 网页端 AI 补齐最后 172 条后全量 `validate_context` 通过 |
| 排除的 cs2 家族 | 2,047 clip 保留在 data/raw；如后续做多人脸策略/裁剪，可追加批次 |
| 长跑中断 | worker 级自动重启 + checkpoint/sidecar 续跑已验收（kill -9 → 重启补跑 → 0 未完成） |
| 并发上限 | 本机 12GB 显存 / 15GB RAM 下不要并行跑两个批次；如需进一步缩短总时长，优先 MediaPipe 质量验证 → 24GB 租机 |
