# 实现状态历史记录（2026-10-08）

> 状态：历史归档；2026-11-22 从 `.codex/rules/implementation-status.md` 迁入。
> 范围：原文件记录的 v0.1 分批实现、文件清单与截至 2026-10-08 的测试统计；归档时未重新执行验证。
> 以下完成标记、接口描述、路径与测试数量均保留历史口径，不代表当前实现、模型质量或当前任务进度。
> 当前任务的设计、进度与验证结论请从 [文档索引](../README.md) 查找对应计划或报告。

## 第一批（VQ-VAE + Dataset）✅ | 2026-07-17

设计决议见 [docs/plans/vq-vae-plan.md](../plans/vq-vae-plan.md)。

## 第二批（数据管线）✅ | 2026-07-28（video_splitter 收尾 2026-08-10）

设计决议见 [docs/plans/mediapipe-plan.md](../plans/mediapipe-plan.md)；video_splitter 见 [docs/plans/video-splitter-plan.md](../plans/video-splitter-plan.md)。

## 第三批前半（Whisper 音频编码器 + BERT-zh 文本编码器 + 时间对齐嵌入层）✅ | 2026-08-15

设计决议见 [docs/plans/model-encoders-plan.md](../plans/model-encoders-plan.md)（B3-1…B3-14）。

## 第三批后半（Fusion Transformer + 主模型组装）✅ | 2026-08-22

设计决议见 [docs/plans/fusion-model-plan.md](../plans/fusion-model-plan.md)（B3-15…B3-24）。

## 第三批收尾（多模态 Dataset）✅ | 2026-08-26

设计决议见 [docs/plans/multimodal-dataset-plan.md](../plans/multimodal-dataset-plan.md)（B3-25…B3-36）。

## 第四批（训练脚本）✅ | 2026-08-31

设计决议见 [docs/plans/training-scripts-plan.md](../plans/training-scripts-plan.md)（T-1…T-13）；GPU 选型（T-13，推荐 RTX 4090）与 STE 损失（ADR 0004）见 [docs/architecture/ADR.md](../architecture/ADR.md)。

## 第五批（推理 API + 后处理）✅ | 2026-10-05

设计决议见 [docs/plans/inference-api-plan.md](../plans/inference-api-plan.md)（I-1…I-13）。结构为「一个核心库 + 三种入口」：库 `BlendshapeInference`、CLI（`infer` / `batch` / `serve`）、常驻 stdio 服务，三者共用同一请求/响应 schema。后处理含 Savitzky-Golay 平滑与 52 维曲线 PNG 可视化；音频 ≤30s（超出报错），Whisper 特征按真实时长裁剪。

## 第六批（推理验收可视化）✅ | 2026-10-08

设计决议见 [docs/plans/inference-visualization-plan.md](../plans/inference-visualization-plan.md)（V-1…V-13）。把第五批的「52 条曲线叠画 PNG」升级为**可验收的证据链**：按来源分层抽样 45 条真实片段，跑「模型隔离（注入真值对齐 + 真值摘要，主指标）」与「端到端（ASRAligner + 确定性摘要，次指标）」两种模式，产出四级基线阶梯（全零 / 逐通道均值 / copy-last / VQ-VAE 往返）、聚合图与带音轨的复核视频（1920×1080 H.264+AAC，左原视频 + 右双热力图/8 关键通道曲线/波形与时间对齐信号/当前台词）。门禁为硬事实三项：契约违规 / 推理失败 / 主模型整体 MAE 未赢 copy-last；绝对阈值本轮只报告分布。展示层包装、3D 渲染与引擎对接不在本批（V-13）。

## 已完成文件

| 文件 | 内容 |
|------|------|
| `src/models/audio_encoder.py` | `WhisperAudioEncoder` — `extract()` 离线提取 1280 维特征（ADR 0001）+ `forward()` 投影 1280→d_model + 插值到 30 FPS（B3-10/B3-11） |
| `src/models/text_encoder.py` | `BertTextEncoder` — [CLS] 池化 + Linear(768,512)，保留序列维=1；模块级 `summary_to_text()`（B3-13） |
| `src/models/alignment.py` | `AlignmentEmbedding` — 词级 (start,end) 固定正弦频率基（64 freq）+ Linear(256,512)，无预训练模型（B3-12） |
| `src/models/fusion.py` | `FusionTransformer` — 30→10Hz 平均池化 + [音频;码嵌入] 拼接 + Sinusoidal 位置 + 块掩码 + 6 层 Decoder（B3-15…B3-24） |
| `src/models/model.py` | `BlendshapeGenerator` — forward/generate/decode_codes 三入口 + code_proj/码预测头 + VQ-VAE 冻结 + load_vqvae_checkpoint（B3-20/B3-21）+ forward/generate memory_mask 透传（B3-32） |
| `src/models/vq_vae.py` | `_VQVAEEncoder` / `_VQVAEQuantizer` / `_VQVAEDecoder` / `VQVAE`，5层残差，K=512，EMA 码本 |
| `src/data/dataset.py` | `BlendshapeDataset`（滑动窗口）+ `SyntheticBlendshapeDataset`（正弦波+噪声）；`MultimodalDataset`（LRU 缓存、窗口起点 %3 对齐、valid_frames/valid_codes、元数据）+ `SyntheticMultimodalDataset` + `multimodal_collate`（B3-26…B3-35） |
| `src/data/feature_extract.py` | `FeatureExtractor` — Whisper 音频特征 `.pt` + VQ-VAE 离散码 `.npy`，原子写入（tmp+os.replace）+ 最长完整前缀续跑 + CLI（B3-25…B3-36） |
| `src/data/utils.py` | `resolve_dtype`（bfloat16→float16→float32 降级链）+ `resolve_device`（CUDA 缺失时 RuntimeError） |
| `src/data/blendshape_extract.py` | `BlendshapeExtractor` — MediaPipe FaceLandmarker → (T, 52) .npy，支持插值/copy_last/drop；**检测前三级回退**（整帧 → `crop_letterbox` 裁黑边 → `horizontal_tiles` 横向分块），修复信箱式/小脸片段「整段检不出人脸」；`_make_mp_image` 用 `ascontiguousarray` 修掉「切片视图导致 MediaPipe 静默失败」 |
| `src/data/asr_align.py` | `ASRAligner` — Qwen3-ForcedAligner-0.6B → 词级时间戳 [{start, end, text, score}] |
| `src/data/text_summarize.py` | `DeterministicSummarizer`（v0.1 默认，2026-09-23）— 由 `context.json`/台词确定性装配 {emotion, traits, context}，缺失字段「未知」占位、按优先级预算裁剪至 ≤512；`LLMTextSummarizer` — DeepSeek API（`summary_mode=llm`，保留）；`build_summarizer()` 工厂 |
| `scripts/apply_scene_summary_to_raw.py` | `scene_summary` 幂等迁移 — `plan_*/summary_*` → 中间产物 + `data/raw` 的 `context.json`（备份只写一次、dry-run、报告 `scene_summary_apply_report.json`）；已补写 777/1,459 条 |
| `scripts/make_preprocess_batches.py` | 生产批次农场（2026-09-27）：5 批 ID 清单 + 同盘硬链接农场（跨盘回退 copy2）+ `clip_ids.json`/`batches_manifest.json` + 命令打印；幂等（重跑只补缺失文件，便于补齐 context 后补链）、`--dry-run`/`--force`/`--clean`、必备文件校验（缺 video/transcript → 退出码 1） |
| `scripts/check_processed.py` | **预处理产物体检**（2026-09-29）：批次/片段目录 → 六件套齐备、(T, 52) float32/[0,1]/无 NaN、T==`video_status.total_frames`、T≈`vocals.wav` 时长×30fps、时间对齐信号单调且不越界且词数自洽、文本摘要三字段、失败清单与残留 `.npy` 交叉比对、全零帧/冻结帧告警；`--jobs`/`--frame-tolerance`/`--json`，有 ERROR 时退出码 1（B1+B2+B5 实测 17,505 片段 ≈12s） |
| `src/data/preprocess.py` | `ClipPreprocessor` — 批量编排器，PyAV 音轨提取 + demucs 人声分离 + OpenCV 帧率重采样 + 三脚本串联 + 断点续跑 + 文本摘要线程池并发；可选 `audio.wav` 语音源优先（ADR-0006/E-9）；空 `transcript.txt` warn + skip（N-9）；ASRAligner 进程内复用 `_get_aligner()`（2026-09-23，省 0.84s/clip） |
| `src/data/preprocess_split.py` | `run_split()` — **阶段级并行编排器**（2026-09-24）：V 个纯 CPU 视频 worker + A 个 GPU 音频 worker 并发（`spawn`），父进程监督重启（`worker_restart_limit`）、按状态 sidecar 续跑、finalize 集中判定门禁并写同 schema 报告/失败清单/checkpoint；`preprocess_split_run.json` 记录 restarts/unfinished/wall |
| `ClipPreprocessor` 新阶段方法 | `prepare_vocals` / `extract_blendshape` / `align_transcript`（不含质量门，serial 与 split 共用）；Blendshape 与 Alignment 产物改**原子写**（tmp + `os.replace`）；`torch`/`torchaudio` 改懒加载（视频 worker 不加载 torch） |
| `src/data/video_splitter.py` | `VideoSplitter` — PyAV stream copy → {clip_id}/（video.mp4 + transcript.txt + context.json），2 层源优先级（Q13），B2-12 错误隔离 + Q4 失败清理 |
| `src/data/ch_sims_import.py` | `ChSimsImporter` — CH-SIMS v2 → data/raw 整理（C-1…C-9）：溯源复合 clip_id（ADR 0005）+ 硬链接 + ffprobe 预检 + allowlist legacy 清理 + 幂等/force/dry-run + 报告 JSON + CLI |
| `tests/test_ch_sims_import.py` | 13 项测试（产物/硬链接 / 垃圾计数 / 幂等 / force / corrupt / 预检 fail-fast / 清理语义 / dry-run / CLI 退出码） |
| `src/data/emotiontalk_import.py` | `EmotionTalkImporter` — EmotionTalk 四模态 JSON + 媒体 → data/raw（E-1…E-9）：labels.json 四模态归一（官方键名/类型归一/split）+ 溯源 clip_id（ADR 0005）+ 硬链接 video/audio（ADR 0006）+ ffprobe 预检（mp4 不要求有效音轨）+ 零删除 + 幂等/force/dry-run + 报告 JSON + CLI |
| `tests/test_emotiontalk_import.py` | 11 项测试（产物/硬链接/labels schema / 标记剥离 / 幂等 / force 零删除 / 预检 fail-fast / 组计数校验 / corrupt / WARNING / dry-run） |
| `src/data/cn_cvs_import.py` | `CnCvsImporter` — CN-CVS/Speech 已切分说话人树 → data/raw（N-1…N-12）：`cncvs-speech-v1` 选人规则（`md5(spkid)` 序 + 单人 300s 配额 + 10h 目标 + 说话人级 80/10/10 划分）+ 硬链接 video/audio（mp4 无音轨，ADR-0006/E-9 wav 分支）+ `transcript.txt` 取源 txt 第一行 + 同源 ±2 句 `context.json`（character_overview 留空、不调 LLM）+ 集中清单 `cncvs_speech_v1_manifest.json`（方案 B：不落 per-clip labels.json）+ 空转写跳过（N-12）+ 清单复用/`--rebuild-selection` + ffprobe 预检 + 零删除 + 幂等/force/dry-run + CLI |
| `tests/test_cn_cvs_import.py` | 27 项测试（选人规则门槛/配额/停止/确定性/前缀稳定 / 空转写跳过 / 重复记录去重 / 4 产物与硬链接 / context ±2 句与边界与不跨 videoid / 清单 schema+两版 URL+字节幂等+与 raw 双向一致 / clip_id 与规则校验 / 幂等+force+inode WARNING / 清单复用回归 / dry-run / 报告 / media_check corrupt 与 healthy） |
| `src/data/context_generate.py` | cs2_video 背景上下文生成（`docs/plans/cs2-context-generation-plan.md`）：第 1 层家族来源识别（双通道 4+4 帧/家族，`deepseek-flash` 视觉 + reasoning(low) + 以画面演员为准的 `cast_on_screen`/`candidates`）→ `family_classification.json`/`source_provenance/*.md`；**D8/D8b 置信度机制**：脚本判定 `verified_confidence` + 双通道一致性 + 冲突降级（不一致→`medium`+`review_status=pending`）+ `review_candidates` 合并 + `usage_layer1/2/review.json` 计费落盘；**P3 家族级复核**（`review` 子命令：第三组帧候选投票 + 二选一 + 无多数转人工 `review_queue.json`，`needs_human` 阻塞第 2 层）；第 2 层按家族摊销生成 `context.json`（当前台词/对话上下文/角色概述），**跳过 `pending`/`needs_human` 家族**；D6 暂缓（variety/短剧品牌多桥段/unknown）；抽帧/校验/幂等/增量落盘/逐项失败隔离/输出截断与 JSON 失败自动提升额度重试/dry-run/CLI |
| `tests/test_context_generate.py` | 69 项测试（家族扫描/抽帧下标/第二通道与投票抽帧/暂缓判定/分类规范化/来源一致性比较/结构化置信度分级/双通道提交/未知来源有候选转复核/context.json 契约校验/JSON 解析与失败重试/图片编码/第 1 层写入+reasoning+force 保留其它家族+失败隔离/usage 落盘/P3 复核：投票定案、平票转人工、not_required 跳过、legacy 记录推断、dry-run 零副作用/第 2 层写入+幂等+暂缓与 pending 跳过+片段失败隔离+qa_report 落盘/validate/真实 ffmpeg 抽帧/后端请求构造(thinking 开关与 temperature)/空 content 与截断输出提升/重试与 thinking 回退/限流/CLI 子进程） |
| `src/data/face_cluster.py` | cs2_video **身份聚类**（计划 §12.19/§12.20：替代被否决的「文本推断说话人」路线，身份 = 聚类（自动）+ 命名（人工））：`embed`（抽帧 → 复用 blendshape 的「整帧→裁黑边→横向分块」级联检测 → 取**像素面积最大**人脸 → 5 点对齐 ArcFace 模板 → 512 维嵌入，落 `embeddings/{family}.npz`）；`cluster`（自实现平均链接层次聚类 + 余弦阈值，语义与 sklearn `AgglomerativeClustering(average, cosine, distance_threshold)` 逐点一致 → `character_clusters.json`（`name` 留空待人工填）+ 簇人脸拼图 `clusters/{family}/cluster_NN.jpg` + `cluster_report.json`）；`evaluate`（多阈值扫：混人簇/碎片化/命名后上限）；创建 onnxruntime 会话前置 `ORT_DISABLE_TELEMETRY=1`（否则进程 CWD 会生成 `:memory:.ses`） |
| `tests/test_face_cluster.py` | 37 项测试（抽帧下标/5 点像素坐标/像素面积/对齐输出尺寸/级联检测四种路径（整帧、裁黑边、分块、全失败）/ArcFace 归一化/遥测关闭回归/`embed_clip` 取最大脸与无脸返回 None/视频缺失报错/npz 缓存往返与空家族/片段目录排序/余弦距离矩阵/平均链接合并与阈值单调性与边界/**与 sklearn 划分一致**/簇排序/评估（零混人、混人计数、碎片化、未知折叠、未标注忽略）/标注文件读取/拼图尺寸与空输入报错/`run_embed` 缓存命中/`run_cluster` 产物/`run_evaluate` 多阈值/CLI） |
| `docs/plans/ch-sims-import-plan.md` | CH-SIMS v2 导入实现计划 + 9 项决议（C-1…C-9）；ADR 0005 见 docs/architecture/ADR.md |
| `src/data/script_parse.py` | **剧本解析（唯一权威实现）**：合并原先三份实验解析器（`script_match`/`script_inventory`/`script_pipeline`，已于 2026-09-17 删除）。支持**两类排版**：①`角色：台词` 同行格式（绝大多数第三方整理剧本）②**说话人独占一行**的拍摄定稿（《流浪地球》定稿；`detect_speaker_line_labels` 先整体探测，要求名字行重复 ≥3 次、候选 ≥2 个、合计 ≥20 行，**且同行对白行不占优**——这条防住了 `《西虹市首富》` 109 行「画面切回」类提示导致的误判，那次误判会把 475 行对白解析成 231 行）。场次标记支持 6 种写法（`N 地点 内 日` / `N、内景 地点 日` / `N-1.` 子场次 / `N 序` / `1 海边外，日` / `4.饭厅 夜 内景`）；折行台词拼接；站点噪声与署名行过滤；定稿格式下**行内动作前缀只剥前缀、保留台词**（`（走出帐篷）早点睡。`）；对白行「左半」允许含空格与动作词，由 `normalize_speaker` 做**真前缀优先、精确兜底**的归一（`思诺笑着`→思诺）并**去名字内部空格**（`郑 微`→郑微）；名册含 2–4 字标签 + 重复 ≥2 次的单字名（`李`）；剧本↔家族匹配支持精确/最长包含/**1 字差异近似**；`scene_blocks` 保留整场原文供情节概述。`0018` 实测：对白行 35 → **1,371**、说话人 14 个真角色，其余 23 份剧本解析结果零变化、`0015` 准确率无回归 |
| `src/data/script_context.py` | **剧本驱动的背景上下文生成（§12.19 四步产品化）**：`plan`（②人脸簇用剧本说话人投票命名 → 同名簇合并、冲突时簇名优先；③台词↔剧本行**单调 DP 对齐**，仅相似度 ≥ 阈值的匹配被接受 → 场次（地点/日夜）+ **±2 句对白**的对话上下文，未匹配片段回填邻场）→ `summary`（④⁰ 场次情节概述：整场原文 → 3–5 句 + 关键情节点）→ `traits`（④′ 每角色一次调用产出稳定角色级标签，避免跨场漂移）→ `emotion`（④ 每场次一次调用产出 `current_emotion`，提示词**锁定叙述视角**为「本片段说话人」）→ 组装 `context.json` 并复用 `validate_context` 校验；子命令 `coverage/plan/summary/traits/emotion/validate/evaluate`，支持 `--dry-run`/`--reuse`/`--force`/`--limit`。`0015` 实测：角色 **39/41=95%**（对照 P5 49%）、场次边界 **P94%/R75%**、校验 41/41、成本 ≈¥0.046/家族（40 次调用） |
| `tests/test_script_parse.py` | 49 项测试（6 套场次标记 / 噪声行 / 对白与动作行区分 / 括号说话人 / 场次与序号 / 折行拼接开关 / 句末标点不拼接 / 首场前对白 / 原文块含动作 / 相似度与错字宽容 / 归一化（含动作后缀标签回归、名字内部空格）/ 名册规则（含重复单字、空格归一）/ 对白计数 / 卡司两种顺序 / 作品名与标题归一 / 剧本匹配精确优先、规避字、找不到 / **定稿格式探测与解析**（名字独占行探测、同行格式不误判、同行占优不切换的回归、括号行跳过、行内动作前缀保留台词、句末标点后另起一句）） |
| `tests/test_script_context.py` | 32 项测试（片段扫描 / 对齐单调性与阈值门控 / 空输入 / 簇命名多数决、低分票剔除、平票不命名、名册外标签不投票 / 冲突消解 5 种组合 / 计划场次与对话上下文、未匹配回填、簇读取 / 情节概述喂整场原文、角色 traits 每角色一次调用、情绪提示词含概述与视角约束、未知名才给 traits / 组装（角色级 traits 优先、键归一、未知名兜底）/ 写出与校验（含台词不一致报错）/ JSON 容错 / 覆盖清单（跳过暂缓家族、**剧本体检指标**）/ 评估（角色 + 场次边界）/ 缺真值报错）——LLM 步骤全部注入假后端，不联网 |
| `scripts/experiments/scene_signals.py` | **场景聚合信号法基线**（无剧本，保留作对照）：窗口级 `setting_break`（左右各 5 片段画面分布）+ 窗口级 `participant_break`（出场人脸簇集合 Jaccard）− 0.5×`shot_continuity`（仅负向）。`0015` 实测最优 F1 ≈ 0.65（低于剧本法 0.86）；`shot_continuity > 0.9` 的 4 个相邻对里 0 个是真边界（印证「镜头切换 ≠ 换场」） |
| `docs/reports/cs2-source-identify-prompts.md` | 网页端 AI（带联网搜索）来源识别**提示词**（单片段版 + 批量版）：强制先检索、区分「画面所见 / 外部资料」、说话人必须由「这张脸是谁」判定、证据不足则弃权，输出与 `context.json` 对齐的 JSON + 证据链；含跨模型评估口径（出处正确率 / 说话人正确率 / 弃权率与误答率分开统计） |
| `scripts/experiments/script_pipeline.py` | **§12.19 四步流水线端到端实验**（计划 §12.26）：`build`（②人脸簇用剧本说话人命名 + ③单调对齐定位场次与带说话人标签的剧本对白）→ `traits`（④′ 每角色一次调用产出稳定 traits）→ `emotion`（④ 每场次一次调用产出 `current_emotion`，支持 `--reuse` 不重复花钱）→ `evaluate`（对人工真值算角色正确率，并与 `data/raw` 的 P5 旧结果对照）。`0015` 实测：角色 **39/41 = 95%**（P5 为 49%）、场次边界 **P94%/R75%**、`validate_context` **41/41**、成本 **≈¥0.013/家族**；冲突消解采用「人脸簇名（聚合证据）优先于剧本直配」，命名阈值 0.45 |
| `data/context/cs2_video/human_role_grouping.json` | 用户人工标注的 `0015` **逐片段角色归属**（8 角色 / 41 片段），用于评估四步流水线的说话人准确率 |
| `data/context/cs2_video/human_scene_grouping.json` | 用户人工整理的 `0015` **同一场景分组真值**（41 片段 → 21 组），供两种场景聚合方案同口径评测 |
| `docs/plans/emotiontalk-import-plan.md` | EmotionTalk 导入实现计划 + 9 项决议（E-1…E-9）；ADR 0006 见 docs/architecture/ADR.md |
| `docs/plans/cn-cvs-import-plan.md` | CN-CVS/Speech 导入实现计划 + 12 项决议（N-1…N-12，✅ 已实施 2026-09-14）；含选人规则、raw 契约映射、集中清单 schema 与实施记录 |
| `configs/config.yaml` | Hydra 入口，引用 model/data/pipeline/training |
| `configs/model/default.yaml` | VQ-VAE 超参数 + 共享 d_model（B3-22）+ audio_encoder/text_encoder/alignment/fusion 四节（B3-7/B3-22） |
| `configs/data/default.yaml` | 数据参数（30 FPS, seq_len=90, stride=45, 合成数据配置）+ 多模态契约（max_words / audio_feature_dim / audio_feature_fps / max_cached_clips） |
| `configs/pipeline/default.yaml` | 管线参数（blendshape_extract / asr_align / text_summarize / context_generate / face_cluster / preprocess / video_splitter / ch_sims / emotiontalk / cncvs 十节）；text_summarize 含 `summary_mode=deterministic` / `unknown_placeholder` / 字节预算键（2026-09-23）；blendshape_extract 含 `async_close_workers` |
| `configs/training/default.yaml` | 训练参数：公共键（device/cuda、cudnn_benchmark、data_dir/checkpoint_dir/output_dir、resume、keep_last_epochs/milestone_interval）+ 阶段 1（epochs=100, lr=1e-4, AdamW, cosine）+ `transformer:` 阶段 2 子节（T-6/T-9/T-13） |
| `src/training/losses.py` | `vqvae_loss`（L1 + velocity L1 + commitment，T-4）/ `cross_entropy_loss`（valid_codes 掩码，B3-31）/ `velocity_consistency_loss`（STE，T-2/ADR 0004） |
| `src/training/metrics.py` | `compute_blendshape_metrics`（MSE/MAE/Velocity MAE，valid_frames 掩码，T-11）+ `code_accuracy` |
| `src/training/train_vqvae.py` | 阶段 1 训练脚本：合成/真实数据（T-5/T-8）、warmup+cosine、TensorBoard、完整状态 checkpoint + 滚动/里程碑保留（T-3）+ 裸 vqvae_final.pt（B3-21） |
| `src/training/train_transformer.py` | 阶段 2 训练脚本：clip_id 划分 + splits 文件 fail-fast（T-1/T-10）、teacher-forced 评估 + 自回归冒烟（T-3）、best 按验证加权总 loss、裸 generator_final.pt |
| `tests/test_vq_vae.py` | 19 项测试（形状 / 量化 / EMA / 码本使用率 / 梯度流 / 合成数据） |
| `tests/test_blendshape_extract.py` | 33 项测试（输出形状 / 值域 / 缺失帧 / 多人脸 / N2 间隙 / 文件 I/O / CLI / `BlendshapeFrameStats` 有效帧统计 / **检测前预处理 10 项**：黑边裁剪含暗场保护、横向分块、切片连续化回归、分块回退命中即停、无回退时按缺失、多人脸不触发回退） |
| `tests/test_asr_align.py` | 12 项测试（输出格式 / N12 命名 / N7 score / 时间单调 / 文件 I/O / CLI） |
| `tests/test_text_summarize.py` | 13 项 LLM 测试（三字段 / G13 超长 / 401/5xx 重试 / JSON 解析 / G18 同步 / CLI）+ 9 项确定性摘要与工厂测试（字段映射 / 占位符 / dict-JSON 等价 / 预算裁剪 / 模式选择，2026-09-23） |
| `tests/test_apply_scene_summary.py` | 5 项测试（plan/summary 映射 / 幂等补写 / 不改入参 / 补写后通过 `validate_context`） |
| `tests/test_make_preprocess_batches.py` | 9 项测试（批次映射与组全覆盖校验 / 硬链接与幂等 / 新增文件补链 / dry-run 不落盘 / 必备文件校验 / CLI 构建与清理 / 未知批次退出码） |
| `tests/test_check_processed.py` | 6 项测试（合规片段通过 / 形状与数值域违约 / 帧数与音频时长不符 / 时间对齐信号越界与词数不符 / 已登记失败却残留 `.npy` / 离散码长度与值域），tmp_path 合成片段 |
| `tests/test_preprocess.py` | 49 项测试（配置 / 片段扫描（含空转写 warn+skip，N-9）/ 处理管线 / B2-13 skip-force / B2-12 错误恢复 / checkpoint / 报告 / 限速 / keep_video / CLI / audio.wav 语音源 6 项 / 17 项质量门与 `preprocess_failures.json`） |
| `tests/test_video_splitter.py` | 26 项测试（配置校验 / manifest 解析 / PyAV mock 切分 / 契约文件 / Q4 失败清理 / CLI） |
| `tests/test_audio_encoder.py` | 10 项测试（extract/forward 形状 / 冻结 / 懒加载 / 梯度流 / device-dtype 传递 / 加载失败包装） |
| `tests/test_text_encoder.py` | 10 项测试（形状 / [CLS] 池化 / 冻结 / 截断 / summary_to_text / 加载失败包装） |
| `tests/test_alignment.py` | 6 项测试（形状 / 确定性 / 时间敏感 / 空序列 / 梯度流 / 频率基 buffer） |
| `tests/test_fusion.py` | 14 项测试（池化 / 长度契约 / 块掩码 / 位置编码 / memory / 确定性 / 梯度） |
| `tests/test_model.py` | 15 项测试（forward 形状 / 教师强制 / 冻结 / checkpoint / generate / 插值一致性 / memory_mask 透传） |
| `tests/test_dataset.py` | 22 项测试（窗口对齐 / valid_codes / 时间戳过滤 / 音频切片 / LRU / collate memory_mask / 合成数据） |
| `tests/test_feature_extract.py` | 11 项测试（产物形状 / T%3 截尾 / 原子写入 / 续跑 / force / 错误隔离 / CLI） |
| `tests/test_losses.py` | 9 项测试（vqvae_loss 数值 / CE 掩码 / STE 前向硬解码与反向软梯度 / 帧级掩码 / 温度 / 冻结解码器） |
| `tests/test_metrics.py` | 5 项测试（MSE/MAE/Velocity MAE 已知值 / 掩码 / 码准确率） |
| `tests/test_train_vqvae.py` | 8 项测试（合成跑通 + checkpoint / resume / 滚动与里程碑保留 / 空验证集 / 真实文件划分 / 确定性） |
| `tests/test_train_transformer.py` | 8 项测试（合成跑通 + checkpoint / resume / vqvae_checkpoint 校验 / 冒烟指标 / discover / splits fail-fast / 精确划分） |
| `tests/test_dataset.py` | 22→26 项（新增 `files` 参数 + `window_valid_frames`，T-5/T-11） |
| `src/inference/api.py` | **推理 API 核心**（第五批 I-1…I-13）：`InferenceRequest` / `InferenceResult` / `BlendshapeInference`（一次构建多次 infer）+ 请求响应 schema + `smooth_blendshape`（Savitzky-Golay，奇数窗口校验 + clip）+ `plot_blendshape`（Agg 后端 PNG）+ `write_blendshape`（npy / 裸 float32 bin / json）+ `load_config`（Hydra 组合入口，与训练侧同一份 defaults）+ 时长换算与音频 16k 单声道读取（重采样/降混）。管线：可选 demucs → ASRAligner（或预计算时间对齐信号）→ Whisper 特征按真实时长裁剪 → 确定性文本摘要 / 预装配摘要 → `summary_to_text` → `generate_codes` → `decode_codes` → 平滑 → clip |
| `src/inference/cli.py` | 推理 CLI：`infer`（单次，支持 `--summary/--alignment` 文件或内联 JSON、`--plot`、`--format`、`--separate-vocals`）/ `batch`（JSONL 请求 → JSONL 响应，单条失败不阻塞）/ `serve`（常驻，stdin/stdout 每行一个 JSON，日志走 stderr，单条失败返回 `status=error` 且进程存活）；三种入口共用 `_EngineHolder` 单例引擎（冷启动 ≈15s 只付一次） |
| `configs/pipeline/default.yaml` | 新增 `inference:` 段（I-8）：权重目录/显式权重路径、device/dtype、`max_audio_duration=30`、`output_dir`、`output_format`、`smoothing`（默认 9/2）、`separate_vocals`（默认关）、`visualization` |
| `src/models/model.py`（第五批增量） | I-3/I-9：`generate()` 拆出 `generate_codes()`（自回归循环与解码分离，行为不变，供推理 API 取离散码）；新增 `load_generator_checkpoint()`（先物化 BERT-zh 再 `strict=True` 加载，保证 missing/unexpected 均为 0）与 `_materialize_frozen_encoders()` |
| `tests/test_inference_api.py` | 37 项测试（请求/响应 schema 校验与往返 / 错误码分类 / 帧数与码数换算 / 时长校验 / 音频 16k 单声道读取（重采样、降混、缺失与坏文件）/ 平滑（确定性、值域、奇数窗口与 polyorder 校验、短序列跳过）/ 三种输出格式 / 响应字段 / 可视化 PNG / `load_config` / 桩模型下的 infer 编排（时长裁剪、预装配摘要优先、预计算对齐跳过 ASRAligner、>30s 报错、过短报错、max_words 截尾）） |
| `tests/test_inference_cli.py` | 10 项测试（infer 响应与落盘 / 必填参数退出码 / 失败退出码 1 / summary 文件与内联角色概述 / batch JSONL（含坏行继续）/ 缺失请求文件 / serve 容错（ok、非 JSON、内部异常后存活）/ 空行跳过 / CLI 覆盖项落到配置） |
| `tests/test_inference_integration.py` | 1 项 opt-in 集成测试（`RUN_INFERENCE_INTEGRATION=1` 且本地有权重与样本时运行）：固定片段 `data/processed/B5/cncvs_s00429_001_00021` 真实端到端，断言 (93, 52) / 31 码 / 值域 [0,1] / MSE < 0.06（实测 0.0227） |
| `docs/plans/inference-api-plan.md` | 第五批实现计划 + 13 项决议（I-1…I-13）+ 实测记录 |
| `docs/plans/training-scripts-plan.md` | 第四批实现计划 + 13 项决议（T-1…T-13） |
| `docs/plans/multimodal-dataset-plan.md` | 多模态 Dataset 实现计划 + 12 项决议（B3-25…B3-36） |
| `requirements.txt` | 新增 transformers>=4.50, mediapipe, opencv-python, httpx, qwen-asr, openai, torchaudio, soundfile, librosa, demucs, tqdm, scipy, av |
| `requirements-dev.txt` | 新增 pytest-mock、pyright[nodejs] |
| `pyrightconfig.json` | pyright venv 解析配置（venvPath=.venv，pythonVersion=3.12） |

## 第六批已完成文件

| 文件 | 内容 |
|------|------|
| `src/inference/visualize.py` | **验收可视化内核**（第六批 V-1…V-10）：`BLENDSHAPE_NAMES`（52 项 ARKit 顺序常量，取自 `.task` 的 `category_name`）+ `KEY_CHANNELS`（8 个重点通道）+ `CHANNEL_GROUPS`（眉/眼/口/颔/鼻/颊）+ `plot_comparison`（分组曲线 + 双热力图 + 差值热力图 PNG）+ `render_comparison_video`（1920×1080@30fps H.264+AAC：左原视频按**时间戳**取样、右双热力图/关键通道曲线/波形与词边界/当前台词；静态层只渲染一次，逐帧叠加游标与读数）+ `plot_metric_distribution` / `plot_error_vs_duration` / `plot_channel_ranking`；中文文案经 PIL + Noto Sans CJK 渲染 |
| `src/inference/evaluation.py` | **验收指标与基线阶梯**（V-4/V-8/V-12，纯计算）：`compute_metrics`（MSE / MAE / velocity_MAE）、`per_channel_mae`（52 维降序排名）、`overlap_pair`（重叠前缀口径）、`check_contract`（形状 / 值域 / NaN / 帧数偏差 ≤2）、`constant_baseline`（全零 / 逐通道均值）、`copy_last_baseline`、`vqvae_roundtrip`（真值→码→解码，解码器天花板，尾部按 B3-30 截尾） |
| `scripts/verify_inference.py` | **验收编排**（V-6/V-7/V-9/V-11）：按来源分层抽样（seed 20261008、每来源 15 条）+ 排除（失败清单 / alignment 越界清单 / 六件套缺失 / 时长 >30s 或 <0.5s）+ 双模式推理 + 四级基线阶梯 + 逐片段复核视频与对比 PNG + 聚合图 + `metrics.json` / `report.md` + 门禁退出码；`--dry-run` 只出抽样清单、`--report-only` 从 `metrics.json` 秒级重建报告。**首次实测（2026-10-08，CPU/float32，45 条×2 模式，415s）**：isolated MAE 0.0771 / copy_last 0.0566 / mean 0.0352 / VQ-VAE 往返 0.0226 → **门禁不通过**（主模型未赢平凡基线），契约违规与推理失败均为 0 |
| `tests/test_inference_visualize.py` | 9 项测试（通道常量契约 / 分组与重点通道完整性 / 对比 PNG / 三张聚合图 / 复核视频 PyAV 回读（1920×1080、30fps、帧数、含 AAC 音轨）/ 无源视频 / 长度不等 / 坏形状） |
| `tests/test_inference_evaluation.py` | 11 项测试（指标手算对照 / 重叠帧口径 / velocity MAE / 逐通道排名与名称校验 / 契约违规逐项 / 三个基线函数 / 桩 VQ-VAE 往返与截尾） |
| `tests/test_verify_inference.py` | 7 项测试（来源判定 / 排除规则 / 抽样确定性与分层 / `--dry-run` 不加载模型 / 门禁三条件） |
| `docs/plans/inference-visualization-plan.md` | 第六批实现计划 + 13 项决议（V-1…V-13）+ 公开接口与产物清单 |
| `docs/reports/inference-acceptance-{date}.md` | 运行产出的入库验收报告（结论 / 指标阶梯 / 分层结果 / 最差通道 / 违规清单 / 复核指引 / 环境指纹） |

## 2026-09-19 补充：剧本分配与真值

- **新增 `scripts/apply_context_to_raw.py`**（§12.40）：把第 2 层新产物写入
  `data/raw/{clip}/context.json`（`preprocess` 的可选输入）。**默认先备份**旧文件到
  `data/context/cs2_video/raw_backup_p5/`，写前逐条 `validate_context`，支持 `--dry-run` 与
  `--prune-stale`。2026-09-22 执行：**1,459 条覆盖成功（0 条校验不过）**，残留 207 条
  （172 条待跑 + `0055` deferred 35 条）。
- **`web_ai_ingest` 增补**：`name_aliases.json` 第二批别名（用户复核的 4 个冲突簇）+
  新增 `web_ai_checklist.json`（**55 条孤立名字抽检清单**，含截图路径）。
  人工复核落地后名冲突簇 **19 → 0**。

- **新增 `src/data/web_ai_ingest.py`**（§12.38）：回收网页端 AI（豆包）产物 →
  `context.json`。**不采信模型**的三处：`current_line` 用 `transcript.txt`（修掉 8% 标点差异）、
  `dialogue_context` 用相邻片段转写 + 说话人标签（模型给的 99.7% 为空）、`traits` 按**角色级聚合**
  （同角色取众数，避免逐片段漂移）。名字归一化（去括号补充/间隔号）+ 可选 `name_aliases.json`。
  产出与剧本路线**同一交付目录** `script_context/contexts/`，并写 `web_ai_report.json` /
  `web_ai_conflicts.json`（人脸簇内名字冲突 → 人工复核 + 别名建议）。
  实测 21 家族 / 681 片段，`validate_context` **681/681 通过**，名冲突 19 簇。
  **§12.39 增补**：新增 `clip_overrides.json`（`{clip_id: 正确角色名}`，人工确认「这个片段标错人」时用，
  优先级高于 `name_aliases.json` 的别名表）。落地用户复核结果后：名冲突 19 → **4**、人工覆盖 9 条、
  校验仍 681/681。**结论：标错片段不必重跑**（覆盖表免费且确定），应改为抽检「无法交叉验证」的
  孤立名字（56 条 / 8%）与 `unknown`（16 条）。

- **`face_cluster` 新增 `stills` 子命令**：为「无剧本家族 → 网页端 AI」路线导出**每片段一张截图**
  （`layer2_identify/{family}/{clip_id}.jpg` + `manifest.json`）。取帧优先用聚类时选中的**主脸帧**
  （利于「这张脸是谁」），无嵌入则退化为时长 90% 处；**裁掉信箱黑边**（cs2 内容常只占宽度 12–41%）。
  实测 25 家族 / 853 张 / 84MB，852 张来自主脸帧。
- **第 2 层路线划分**：剧本路线 22 家族 / 778 片段（已产出）；网页端 AI 路线 **25 家族 / 853 片段**
  （23 个无剧本 + `0018`/`0022` 剧本不可用）。

- **剧本路线全量生成完成**：22 个家族 / **778 个 `context.json`**，`validate_context` **778/778 通过**，
  情绪与 traits 无空值；700 次 LLM 调用 ≈ **¥0.76**（空闲段）。3 家族真值准确率：
  `0015` 95%、`0014` 100%、`0002` 76%。预检闸门拦截 `0018`（定稿噪声，25%）与 `0022`（剧本是日版，0%）。
  `label_emotions` 新增**缺口自动重试**（模型漏键 / 整场不可解析 / `unknown` 缺片段级 traits），
  首轮 6 处缺口重试后清零。

- **剧本↔家族改为全局分配**（`src/data/script_parse.assign_scripts`）：精确 > 最长包含 > 1 字差异，
  一个剧本只给一个家族，并支持 `data/context/cs2_video/script_overrides.json` 人工覆盖
  ——修正「同名不同版本」（`致青春.txt` 实为电影版剧本，与 `0060` 对齐 95%，按标题会被分给电视剧 `0013` 仅 17%）。
- **`human_role_grouping.json` 扩充为 3 个家族**（`0015` 8 角色/41 片段、`0002` 13 角色/38 片段、`0014` 5 角色/18 片段）；
  真值里 `未知N` 按「未指定」处理、不计入准确率分母。
- **人脸聚类覆盖全部 47 个第二层家族**（`embed` 14 分 36 秒，检不出人脸仅 16/1631 = 1%；`cluster` 47 家族 ≈500 簇）；
  聚类使剧本路线的有名字覆盖从 68% 提升到 **88%**。

## 待实现

1. ~~VQ-VAE + Dataset~~ ✅
2. ~~数据管线（MediaPipe 提取、ASR 对齐、文本摘要）~~ ✅（v0.1 默认确定性装配，LLM 备用）
3. ~~多模态 Dataset~~（§10.5.1 次序 3）✅
4. ~~训练脚本~~（损失函数、评估指标、训练循环）✅
5. ~~推理 API + 后处理~~ ✅（2026-10-05，I-1…I-13）

### 测试总计：747 项（`pytest tests/ -q` 实测 2026-10-08：**746 passed / 1 skipped**，skip 为需真实权重的 opt-in 集成测试；增量：404（09-14）→ blendshape 预处理 10 → `face_cluster` 39 → `script_parse`+`script_context` 68 → 场次兜底 + 截图导出 9 → `web_ai_ingest` 18 → 逐片段覆盖表 2 → MediaPipe 固定开销修复 10 → 确定性文本摘要 + scene_summary 迁移 17 → ASR 复用 2 → 阶段级并行 17 + 原子写 2 → 批次农场 9 → 全量 splits 26 → 推理 API 52（第五批，2026-10-05）→ 验收可视化 28（第六批，2026-10-08）→ **747 项**）
