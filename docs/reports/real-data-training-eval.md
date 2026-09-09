# 真实数据训练准备评估（data/raw 全量盘点）

> 日期：2026-09-06 ｜ 范围：data/raw（CH-SIMS `cs2_*` 4,403 条 + EmotionTalk `etk_*` 19,250 条，共 23,653 clip）进入 feature_extract → MultimodalDataset → 训练的就绪度评估。
> 结论先行：**代码链路与 raw 契约已就绪；但本评估机 GPU 不可用、且可用语料总量 ≈25.4h 未达 30h 目标下限，不建议在当前机器直接启动全量生产跑批**（决策点见 §9）。

## 一、环境前置核查

评估机：WSL2 / Ubuntu，项目 `.venv`（torch 2.13.0+cu130 CPU 可用、CUDA False；torchaudio 2.11 + torchcodec 0.16；av 18.1；demucs 4.1；transformers 4.57.6；qwen-asr 0.0.6）。

| 检查项 | 结果 | 说明 |
|--------|------|------|
| GPU | ✅（沙箱外）/ 沙箱内不可见 | 沙箱内 `nvidia-smi` 报 `GPU access blocked by the operating system` 系沙箱限制；**沙箱外实测**：RTX 5070 Ti Laptop 12GB、Driver 596.36、CUDA 13.2、capability (12,0)、torch CUDA 可用。qwen-asr GPU/bf16 路径已在沙箱外复测通过（见 §3.1）。沙箱内的 198 条样本批因看不到 GPU，使用 CPU 覆盖（`asr_align.device=cpu`、`dtype=float32`） |
| gcc / build-essential | ✅ | `/usr/bin/gcc` 15.2.0、g++、make 均在位（若后续 GPU 环境编译 triton C 扩展不缺失） |
| 系统 FFmpeg | ✅ | ffmpeg / ffprobe 8.0.1 + 系统 libav* 在位；`torchaudio.load`（torchcodec）实测正常，**无需** PyAV 共享库 + `LD_LIBRARY_PATH` 临时方案 |
| 模型就位 | ✅ | HF 缓存：Qwen3-ForcedAligner-0.6B、adefossez/HTDemucs、openai/whisper-large-v3、bert-base-chinese；`models/face_landmarker_v2_with_blendshapes.task`、`models/vqvae.pt` 在位；`HF_HUB_OFFLINE=1` 全链路离线可跑 |
| DEEPSEEK_API_KEY | ✅ | 环境变量已配置；沙箱内直连被网络策略拦截，**放行后** `api.deepseek.com/v1/models` 200（0.19s），真实 `LLMTextSummarizer.summarize` 返回合法 `{emotion, traits, context}`（2.7s/次）——摘要 API 不构成生产阻塞 |
| 配置基线 | ✅ | `configs/pipeline/default.yaml` 的 blendshape_extract / asr_align / text_summarize / preprocess / emotiontalk 各节与运行时一致；与 model/data 配置契约核对无冲突 |

环境性注意：
- 本报告全部音视频处理在 **CPU 覆盖配置**下完成（仅评估用途，未改仓库配置）；生产 GPU 机使用 YAML 默认 `cuda` + `bfloat16`。
- 沙箱限制网络，故样本批的 `text_summarize` 全部使用 **mock 摘要**（固定模板，已在产物中标注）。摘要不影响音视频链路与 yield 结论。
- MediaPipe 冒烟日志出现 matplotlib 缓存告警（`~/.config` 不可写），仅噪声，不影响结果。

## 二、raw 契约与元数据全量盘点（23,653 clip）

### 2.1 CH-SIMS（cs2_*，4,403 条）

| 维度 | 结果 |
|------|------|
| 目录 ↔ meta.csv | 4,403/4,403 匹配（命名 `cs2_{video_id}_{clip_id}`，ADR 0005） |
| 契约完整率 | `video.mp4` 100%、`transcript.txt` 100%；无 `labels.json`、无 `audio.wav`（C-9 设计：标注唯一来源为 data/ch-simsv2s/meta.csv；语音在 video.mp4 音轨） |
| transcript vs meta.text | 逐字一致（0 差异）、空转录 0 |
| mode | train 2,722 / test 1,034 / valid 647 |
| 情感标注（annotation） | Negative 2,123 / Positive 1,747 / Neutral 533 |
| 时长（全量 ffprobe） | **合计 4.32h**，均值 3.54s、中位 3.21s、范围 0.56–42.72s |
| 视频规格 | 25fps 67%、24fps 27%、30fps 4%（其余 ~1.7% 为 24.4–24.8 等）；1080p 49%、720p ~16%；音轨 100% 存在（aac 为主） |
| 视频/音频流时长差 | 中位 0.001s、p99 0.33s、12 条 >0.5s（最大 0.78s） |

### 2.2 EmotionTalk（etk_*，19,250 条）

| 维度 | 结果 |
|------|------|
| 契约完整率 | `video.mp4` / `audio.wav` / `transcript.txt` / `labels.json` 均 100%（ADR-0006/E-9：audio.wav 为可选语音源，本数据集全量提供） |
| labels.json 可解析率 | 19,250/19,250（100%），字段/schema 校验通过 |
| split | train 15,413（80.1%）/ val 1,908（9.9%）/ test 1,929（10.0%）；15 录制组（G00001–G00015），组 × speaker = 30 个说话人（E-7：split 按录制组推导） |
| 情绪（multimodal） | neutral 6,853 / angry 3,698 / happy 3,592 / surprised 1,661 / disgusted 1,371 / sad 1,153 / fearful 922 |
| 时长（paragraphs.duration） | **合计 23.60h**，均值 4.41s、中位 3.56s、范围 0.31–24.90s |
| transcript | 均值 24.1 字符、中位 19、最大 106、空转录 0；[over/]【】等 38 类标记已按 E-4 剥离（raw 内无标记可抽样） |
| wav vs paragraphs.duration | 抽样 120 条全对：相对偏差均值 0、最大 2e-05（wav 已按句切好） |
| mp4 视频/音频轨时长 | 抽样相对偏差均值 0.71%、最大 5.8%；mp4 音轨为低音量占位（不消费，见 §3） |

两源合计：**27.92h 原始时长**。

## 三、小规模端到端真实冒烟（6 条）

样本：cs2 2 条（train Negative / valid Positive 各 1）+ etk 4 条（覆盖 G00001[val]、G00002[train]、G00012[val]、G00015[test] 与 neutral/angry/fearful 等、长短转录）。硬拷贝到 `/tmp/eval_raw_smoke/`，产物写 `/tmp/eval_processed_smoke/`，未触碰 `data/processed/` 与 `data/raw/`。

结果：**5/6 成功**；唯一失败为 cs2 一条视频全 106 帧无人脸（属预期 yield 失败类别，见 §6）。全部成功 clip 断言通过：

| 产物 | 断言 | 结果 |
|------|------|------|
| `{clip_id}_vocals.wav` | 16k 单声道 | ✅ 5/5（cs2=mp4 音轨分支、etk=audio.wav 分支） |
| `{clip_id}_blendshape.npy` | (T,52)、有限值、T≈30×时长 | ✅ 5/5（T=73–250） |
| `{clip_id}_alignment.json` | 词级非空 | ✅ 5/5（10–35 词） |
| `{clip_id}_summary.json` | 存在（本评估为 mock 标注） | ✅ 5/5 |
| checkpoint / report | 结构与 G-P4/G-P8 一致 | ✅ |

audio.wav 分支证据：etk 的 mp4 音轨 RMS 0.019（低音量占位），而经 audio.wav 分支产出的 vocals RMS 0.080 且 ASR 对齐出 15+ 词——若错误消费 mp4 音轨将得到近静音 vocals，无法对齐出有效词级结果。

### 2026-08-28 五项修复回归（当前代码路径，含 audio.wav 分支）

1. **MediaPipe VIDEO 模式接口** ✅：真实视频逐帧检测并产出 (T,52)。
2. **qwen-asr `.items` 返回结构** ✅：真实 `ForcedAlignResult`（含 `.items` 列表，元素含 `text/start_time/end_time/score`）经映射输出词级 JSON，非空。
3. **Whisper 1-D 入参** ✅：离线特征提取走 1-D numpy 路径，输出 (1500,1280)。
4. **bfloat16 ↔ float32 dtype 不一致** ✅：`audio_encoder.forward()` 入参转投影层 dtype 的代码在位；CPU 冒烟无 dtype 错误。
5. **BERT 与投影层 device 不一致** ✅：`text_encoder.forward()` 输出转 `self.proj.weight.device/dtype` 的代码在位；模型冒烟通过。

### 3.1 GPU 复测（2026-09-06，沙箱外 RTX 5070 Ti，cuda + bfloat16）

- 6 条冒烟（同 §3 样本）以 YAML 默认 GPU 配置（`asr_align.device=cuda`、`dtype=bfloat16`）重跑：**5/6 成功**，失败 clip 与 CPU 一致（cs2 全帧无人脸），产物断言全部通过。
- qwen-asr GPU 路径：首次调用（含模型加载/内核编译）6.3s，稳态 **≈1.0–1.2s/clip**（短 clip 下每 clip 重建 0.6B 模型的开销占主导，GPU 推理优势在更长音频上才显著）。
- demucs：**0.18–0.48s/clip**（较 CPU 0.9–1.9s 快约 3–4×）。
- feature_extract（cuda/bf16）：产物 `.pt` 为 (1500,1280) bfloat16；稳态 ≈0.8s/clip（含 Whisper 加载约 0.8–1.3s/clip 档位）。
- BlendshapeGenerator（cuda/bf16 输入、模型 float32）：forward logits (14,30,512)、generate (14,90,52) 通过，generate 0.26s。
- **MediaPipe 环境口径（已由普通终端确认）**：沙箱内 ≈1.0–1.6s/clip 为异常偏快值（不用于生产）；普通 WSL2 终端实测 **6.91s（114 帧）**，升级权限直跑 6.1–6.5s 一致 → 生产口径 ≈6–7s/clip（55–70ms/帧，XNNPACK CPU，GPU 不参与），全量墙钟影响见 §8.2。

## 四、feature_extract + MultimodalDataset + 模型契约冒烟

- feature_extract（CPU 覆盖，`--device cpu --dtype float32`，VQ-VAE `models/vqvae.pt`）：5 条成功 clip 全部产出 `{clip_id}_audio_features.pt`（1500,1280）与 `{clip_id}_codes.npy`（T//3）；缺 blendshape 的失败 clip 被正确隔离（B2-12）。
- MultimodalDataset（5 clip → 14 个窗口）：audio (150,1280)、codes (30,)、timestamps 重叠词过滤、valid_frames/valid_codes（短 clip 73 帧→valid_codes 24）、clip_id/start_frame 与 B3-33 契约一致；collate 产出 memory_mask (B,1+N)。
- BlendshapeGenerator（CPU）：forward logits **(14,30,512)**、generate blendshape **(14,90,52)**，与 smoke-test / multimodal-dataset-plan 契约一致。
- 样本全量统计：166 条可用 clip 共 418 个窗口（≈2.52 窗口/clip）；按可用语料外推约 **61.5k 训练窗口**（90 帧、50% 重叠）。

## 五、分层抽样设计

- 总量 **198 条**（cs2 78 + etk 120），随机种子 20260906，控制在音视频处理预算内（总源时长 ≈14.1min）。
- cs2：按 mode × annotation 分层（train 49 / valid 12 / test 17，78 条），来源家族构成 aqgy3 4 / aqgy4 7 / aqgy5 27 / csbgs2 2 / video_* 36 / test* 2。
- etk：15 录制组 × 每层 8 条（合计 120），组内按 7 类 multimodal 情绪配额（稀有情绪保底 1 条）：neutral 29 / angry 16 / sad 15 / happy 15 / disgusted 15 / surprised 15 / fearful 15；覆盖 train 88 / val 16 / test 16、30/30 说话人；时长范围 0.44–13.3s。
- 执行：ClipPreprocessor.process() 对临时根目录跑真实音视频（demucs → MediaPipe → qwen-asr），摘要 mock；逐帧人脸统计与分阶段计时由评估脚本探针采集，未改仓库代码。

## 六、Yield 评估结果（198 条实测）

### 6.1 总体

| 源 | 样本 | 可用 | 可用率（clip） | 失败明细 |
|----|------|------|----------------|----------|
| cs2 | 78 | 50 | **64.1%**（95% CI ≈ ±10.6pp） | 全帧无人脸 19（24.4%）、连续缺失 >15 帧 9（11.5%） |
| etk | 120 | 116 | **96.7%**（95% CI ≈ ±3.2pp） | 连续缺失 >15 帧 4（3.3%） |
| 合计 | 198 | 166 | 83.8%（样本加权）/ **≈90.6%（总体加权）** | 全部失败均为 blendshape 阶段 |

- demucs、音频提取/重采样、视频重采样、ASR：**0 失败**；可用 clip 中 **空 alignment = 0**（词数 ≥3）。
- cs2 失败与时长无关（失败均值 3.7s vs 可用 3.4s）；mode/annotation 无区分度，**主要集中于来源家族**：aqgy5 27 条仅 12 可用（44%）、video_* 72%（26/36）、aqgy4 100%（7/7）、aqgy3 75%（3/4）。若不纳入 aqgy5，其余 cs2 样本可用率 74.5%（38/51）。

### 6.2 逐帧人脸统计

| 源 | 有效帧占比（总） | 每 clip 有效帧占比（均值/中位） |
|----|------------------|-------------------------------|
| cs2 | 69.9% | 68.7% / 98.6%（min 0） |
| etk | 98.2% | 97.2% / 100%（min 3.8% 的 1 条失败 clip） |

结论：etk 为专业单人近景录制，人脸可用性极高；cs2 为影视剧截取，存在无脸/大段离脸镜头，**aqgy5 家族质量风险显著**。

### 6.3 文本与对齐

| 源 | transcript 长度（样本，均值/中位/max） | alignment 词数（均值/中位/min–max） |
|----|---------------------------------------|-------------------------------------|
| cs2 | 17.4/16/47（全量 17.0/16/47） | 16.4 / 15 / 3–34 |
| etk | 24.1/19/106（全量同） | 22.3 / 20 / 3–83 |

对齐成功率：198/198 次 ASR 调用全部产出非空词级结果（含口吃/重复类转录如「那那我我回家」）；空 alignment 视为失败的口径下失败率为 0。

### 6.4 片段长度结构

- Blendshape 帧数（30fps）：cs2 可用 clip 均值 T=103.7（≈3.46s），etk 均值 T=142.6（≈4.75s）。
- 短于单窗口（T<90，即 <3s）占比：cs2 22/50（44%）、etk 39/116（34%）；etk 尚有 13 条 T<30（<1s）。短 clip 在 Dataset 走单窗口 zero-pad（决议 #13），不阻塞但训练信息密度低。

### 6.5 时长一致性

- etk：wav 与 `paragraphs.duration` 偏差 ≤2e-05（抽样 120 全对）；vocals（重采样产物）与源时长偏差 ≤1.2e-04。
- cs2：video/audio 流时长差中位 0.001s（全量 ffprobe），无音画不同步风险。

## 七、全量外推与训练目标对照

点估计（结合分层样本率与全量元数据）：

| 源 | 可用 clip | 可用时长 |
|----|-----------|----------|
| cs2（4,403 / 4.32h） | ≈2,822（64.1%±10.6pp → 2.4–3.3k） | ≈2.69h（±0.46h） |
| etk（19,250 / 23.60h） | ≈18,608（96.7%±3.2pp → 18.0–19.2k） | ≈22.75h（±0.75h） |
| **合计** | **≈21.4k（总体加权可用率 ≈90.6%）** | **≈25.4h（区间约 24.2–26.6h）** |

对照 v0.1 训练目标 **30–50h**：

- **唯一可用语料总量 ≈25.4h，未达 30h 下限**（缺口 ≥4.6h，相对可用量 ≈18%）；即使 blendshape/ASR 全部通过也不足。
- **2026-09-06 生产范围决策**：人眼检查确认 aqgy3/4/5、csbgs2、test* 为影视原片直截、多人脸频发，本轮仅处理 **etk + cs2 video 家族**（21,606 clip / 25.98h）。该范围可用 ≈20,309 clip / ≈24.5h（≈94%），缺口 ≈5.5h。
- 若按 90 帧窗口（50% 重叠）统计训练样本，约 **61.5k 窗口 ≈ 51h 窗口时长**，但其中 50% 为重叠内容，不能视为独立语料增量。
- 结论：单靠 cs2+etk 无法满足 30h 目标；需补充数据源（如 CN-CVS / CHEAVD，见 datasets-survey）或下调目标下限；EmotionTalk 单源可用 ≈22.7h，是主体。

## 八、单 clip 耗时与全量墙钟估算

### 8.1 CPU 实测（本机，逐阶段秒数，均值（中位））

| 阶段 | cs2 | etk |
|------|-----|-----|
| 音频提取（wav 直读 / PyAV） | 0.03（0.01） | 0.02（0.02） |
| demucs htdemucs | 1.01（0.86） | 1.29（1.06） |
| 音频重采样 16k | 0.02（0.02） | 0.02（0.02） |
| 视频重采样 30fps | 0.72（0.65） | 1.04（0.94） |
| MediaPipe blendshape（沙箱内，仅参考） | 0.69（0.66） | 1.10（0.98） |
| qwen-asr 对齐（含每次重建 0.6B 模型 ~1–2s，见注） | 1.21（1.02） | 1.13（1.04） |
| 单 clip 阶段合计 | 3.23（2.94） | 4.55（4.01） |

实测批墙钟：198 条 **834.6s ≈ 4.2s/clip**（含扫描/checkpoint/失败提前终止）。feature_extract 实测 ≈2.4–2.6s/clip（Whisper large-v3 CPU 2.2s/条 + VQ 编码）。真实 DeepSeek 摘要单次 ~2.7s，管线限速 5 rps。

**MediaPipe 生产口径（2026-09-06 非沙箱/普通终端实测）**：同一视频在沙箱内 ≈1.0–1.6s（异常偏快，不作生产依据），在普通 WSL2 终端与升级权限直跑均为 **6.1–6.9s/clip**（cs2 1080p/25fps、88 帧 = 6.12s；etk 30fps、114 帧 = 6.13–6.91s），折合约 55–70ms/帧，且为 XNNPACK CPU delegate（GPU 不参与）。生产估算采用 **≈6–7s/clip（短 clip）**、按帧数线性外推。

> 注：当前 `preprocess` 每 clip 新建 ASRAligner（含模型重载）与 BlendshapeExtractor（后者为 G8 设计所需）。ASR 重载约占每 clip 1–2s CPU（全量 ≈ 8–13h），建议后续批量跑批复用进程级 aligner 实例（行为安全，属优化建议，非本次改动）。

### 8.2 全量墙钟估算

| 场景（单进程串行） | preprocess（本轮 21,606） | feature_extract（可用 ~20.3k） | LLM 摘要 | 合计 |
|---------------------|---------------------------|-------------------------------|----------|------|
| **生产（普通终端实测，N 档见注）** | 单进程 ≈51.6h（8.6s/clip）；N=2 ≈27.2h；N=3 ≈20.5h | CPU ≈13.5–14.7h / GPU ≈4.5–5.6h | ≥1.13h（5rps 网络上限） | N=2 + GPU feature ≈32–34h；单进程 ≈66–72h |

生产档说明（2026-09-06 实测）：N=1/2/3 并发冒烟（48 条，46 ok）单 clip 节奏 8.60s / 4.53s / 3.41s，扩展效率 ≈95% / 84%；峰值显存 6.4GB / 9.9GB / **11.8GB（12GB 卡余量 <0.5GB）**，峰值 RAM 6.4 / 9.4 / 11.7GB（总 15GB）。**MediaPipe（XNNPACK CPU）为墙钟主导且 GPU 不参与**，GPU/CPU 的 preprocess 差异仅来自 demucs/ASR（<2h）。**生产建议（本轮范围 21,606）：本机 N=2（安全、≈27h，分 3 批每批 ≈9h）；租 24GB 显存主机 N=4（≈15h）；N=3 仅在本机且错峰启动+断点续跑兜底时考虑。MediaPipe GPU delegate / 降分辨率优化另见 to-do-prompt.md。**

> 本轮生产范围 21,606（etk 19,250 + cs2 video 2,356）的 3 批划分、命令与 QA 见 [docs/plans/preprocess-production-run-plan.md](../plans/preprocess-production-run-plan.md)。全语料 23,653（含已排除家族）参考：单进程 56.5h / N=2 29.8h / N=3 22.4h。

### 8.3 分批与续跑建议

- raw 目录可按 `cs2_` / `etk_G00xxx`（或 split）分片，每片独立进程 + 独立 `preprocess_checkpoint.json`，天然支持断点续跑与并发伸缩。
- 建议执行顺序：先 etk（可用率 96.7% 且占时长 85%），再 cs2 非 aqgy5 子集；每片结束后 QA（见 §9）再进入 feature_extract。
- feature_extract 产物磁盘：`.pt` bf16 ≈3.8MB/clip → 可用 ~21.4k ≈ **82GB**（float32 约 165GB）；vocals/blendshape/alignment/summary 合计 <10GB。

**N=1/2/3 并发冒烟（2026-09-06 普通终端实测，48 条：etk 40 + cs2 8）**：

| N | wall（48 条） | per-clip | 峰值显存 / RAM | 备注 |
|---|--------------|----------|----------------|------|
| 1 | 413.0s | 8.60s | 6.4 / 6.4GB | 单进程基线 |
| 2 | 217.6s | 4.53s | 9.9 / 9.4GB | 扩展效率 ≈95%，显存余量 ~2.3GB |
| 3 | 163.7s | 3.41s | **11.8 / 11.7GB** | 扩展效率 ≈84%；显存余量 <0.5GB，OOM 风险高 |

三轮均 46/48 ok，两例失败为确定性数据问题（cs2_aqgy5_0028_00028、etk_G00001_26_01_017，人脸缺失/连续缺帧类），与跑批稳定性无关。

- 本机（RTX 5070 Ti Laptop 12GB / RAM 15GB / 20 线程）：**建议 2 个并发 worker**（≈30h 全量；显存/RAM 均有安全余量）。N=3 全量 ≈22h 但显存余量 <0.5GB，长期跑批 OOM 风险高，不推荐无人值守。
- 租用 24GB 显存 GPU 主机（RAM ≥32GB）：建议 **4 worker** → ≈15h（峰值显存预计 ~19GB，留有余量）；8GB 显存机型则 1–2 worker。
- 分片原则：每 worker 独占互不相交的 clip 集合与独立输出/checkpoint 根目录（避免 checkpoint 文件并发写）；feature_extract 阶段（无 MediaPipe，VRAM 需求更低）可放宽到 3–4 worker。
- **决策点（结合训练量决策）**：本机 N=2 ≈30h 可接受则可直接分批（如按 etk/cs2 或 split 分 4–8 片逐片续跑）；若希望一天内出全量则租 24GB 主机 N=4。工具脚本：`scripts/gpu_batch_smoke.py`。

## 九、阻塞项与建议动作（需用户决策）

1. **GPU/执行环境（决策点 1）**：GPU 沙箱外可用（RTX 5070 Ti Laptop 12GB / CUDA 13.2，qwen-asr GPU/bf16 冒烟通过）；N=1/2/3 并发冒烟已完成（§8.3）。生产跑批在普通 WSL2 终端执行（沙箱内看不到 GPU、MediaPipe 计时失真）。分片：本机 N=2 ≈30h；租 24GB 主机 N=4 ≈15h。
2. **训练量目标（决策点 2）**：可用语料 ≈25.4h < 30h 下限。三选一：(a) 接受 ≈25h 先行训练（窗口口径 ≈61.5k/51h）；(b) 补充 CN-CVS / CHEAVD 等源（另立数据任务）；(c) 下调 v0.1 目标下限。
3. **cs2 质量分层（已决策 2026-09-06）**：人眼检查确认 aqgy3/4/5、csbgs2、test* 为影视原片直截、多人脸频发 → **本轮排除**，仅保留 etk + cs2 video 家族（video 家族可用率 72.2%）。恢复条件：若未来引入多人脸策略/人脸裁剪再做评估。
4. **生产质量门（建议小改，附测试后可并）**：当前 ASR 失败（空 alignment）不会让 clip 失败（写空列表仍报 ok）。建议 preprocess/QA 增加「alignment 词数 ≥1」与「blendshape 有效帧占比」门槛；本次实测空 alignment 为 0，属防御性增强。
5. **API 与配额（决策点 4）**：DeepSeek API 已确认可达且 schema 合法；全量 23,653 次摘要 ≥1.31h（5rps）。需确认生产网络策略（沙箱直连被拦）与 API 配额/费用；摘要可复用已有 mock/缓存产物。
6. **工具链无需处理**：ffmpeg / gcc / 模型缓存均已就位，无需 sudo 安装。

## 十、就绪度结论

- **代码与数据契约：就绪**。冒烟全链路（preprocess → feature_extract → MultimodalDataset → BlendshapeGenerator）通过；五项历史修复回归有效；audio.wav 分支首次在完整真实链路上验证通过；etk labels/契约 100% 完整，cs2 契约 100% 完整。
- **不建议立即在本机启动全量生产跑批**：可用语料总量（本轮范围 ≈24.5h）低于训练目标下限；墙钟层面 MediaPipe ≈52h 级串行（GPU 不可加速当前实现），需按 3 批 N=2 分片执行（方案见 ../plans/preprocess-production-run-plan.md）。
- **推荐路径**：确认 §六（API/质量门/脚本落地）→ 按 3 批 N=2 执行（B1 ≈9.3h 可先行，B2/B3 逐日）→ 批内 QA → 合并后 feature_extract → 训练。

## 附：复现与产物位置（均为 /tmp 临时物，未污染 data/processed、data/raw）

- 抽样清单与统计：`/tmp/eval_sample.json`、`/tmp/sample_ids.json`、`/tmp/cs2_table.tsv`、`/tmp/etk_table.tsv`
- 全量 ffprobe：`/tmp/cs2_probe.jsonl`（4,403 条）
- 处理报告：`/tmp/eval_report_sample200.json`（198 条，含分阶段计时与逐帧人脸统计）、`/tmp/eval_processed_sample200/`
- 冒烟产物：`/tmp/eval_report_smoke.json`、`/tmp/eval_processed_smoke/`
- GPU 复测产物：`/tmp/eval_report_smoke_gpu.json`、`/tmp/eval_processed_smoke_gpu/`（cuda/bf16，RTX 5070 Ti）
- 聚合统计：`/tmp/agg.json`、`/tmp/agg_all.json`、`/tmp/etk_dur_sample.json`、`/tmp/cs2_dur_agg.json`
