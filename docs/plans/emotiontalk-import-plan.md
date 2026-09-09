# EmotionTalk 导入（data/raw 整理）实现计划

> 日期：2026-09-05 ｜ 对应 [datasets-survey.md](../reports/datasets-survey.md) §三 建议组合 与 [ModelConstruction.md](../architecture/ModelConstruction.md) §四 训练数据 ｜ 决策：E-1…E-9 ✅ ｜ 状态：✅ 实现完成（2026-09-05）：真实运行 19250 创建 / 0 失败 / 0 损坏 / WARNING 22，重跑全 skip

## 一、Context

EmotionTalk（BAAI，arXiv 2505.23018，CC BY-NC-SA 4.0）是中文双人对话多模态情绪数据集：19 名专业演员、19,250 条 utterance、约 23.6h 语音，提供 7 类离散情绪、5 维连续情感（-2…+2）与 4 维说话风格描述标注。v0.1 目标为「语音音频 + 台词文本 → 52 维 Blendshape」；EmotionTalk 可作为真实训练语料补充：语音（Audio wav）+ 转录（Text/Audio JSON）+ 人脸视频（Multimodal mp4，utterance 级单人特写）可直接产出训练三要素；其情绪/说话风格标注可为辅助监督信号。

用户已下载至 `data/Emotiontalk/`（约 68G，115,507 文件）。多模态 Dataset / 数据产物规范见 [multimodal-dataset-plan.md](multimodal-dataset-plan.md)；上一数据集导入方案与契约见 [ch-sims-import-plan.md](ch-sims-import-plan.md)（C-1…C-9，ADR-0005）。

## 二、已核实事实（2026-09-05 实测）

### 2.1 目录布局（四模态各自独立目录）

```text
data/Emotiontalk/
├── Audio/{json,wav}/      # 19,250 json + 19,250 wav
├── Video/json/            # 19,250 json（Video 模态无独立视频文件）
├── Text/json/             # 19,250 json（转录在 content 字段，官方 file_name 指向的 .txt 不存在）
├── Multimodal/{json,mp4}/ # 19,250 json + 19,250 mp4
├── Audio.tar / Multimodal.tar / Text.tar / Video.tar   # 冗余归档，用户手动清理
└── README.md
```

媒体路径规则（四模态同 stem 一一对应，无缺无余）：

```text
G00010/G00010_18/G00010_18_08/G00010_18_08_021.wav|.mp4|.json
│       │          │          └─ utterance 号（同一说话人在该场对话中的第 N 句）
│       │          └─ 说话人目录（本场两位说话人各占一个第三层目录）
│       └─ 场次（dyad 对话场次号）
└─ 录制组（dyad 对）
```

- 顶层 15 个录制组 G00001…G00015，各对应一对演员（如 G00010 = 演员 05×08）；19 位演员 id ∈ {01,02,05…21}（缺 03/04），演员可跨组出现。
- 共 742 场 dyad 对话；除 8 个单说话人目录外，每场含 2 个说话人目录。
- **utterance 号在两说话人目录中独立递增**；完整对话 = 同场两目录按 Audio JSON `paragraphs.startTime` 合并排序。单场时间跨度约 0.4~135s（~2 分 15 秒）。

### 2.2 官方划分可由目录推导（无需外部 csv）

README 三划分按**录制组**聚合，实测与表完全一致：

| 子集 | 录制组 | utterance 数 |
|------|--------|-------------|
| Train | G00001…G00015 中除下述组 | 15,413 |
| Val | G00001 + G00012 | 1,908 |
| Test | G00003 + G00015 | 1,929 |

### 2.3 四模态 JSON 结构（同 stem，示例 G00010_18_08_021）

每个 utterance 四个 JSON 各由 5 名标注者（A~E）独立标注，**同 utterance 的模态标签允许不一致**（如 Text=happy、Audio=neutral）——这正是 README 声明的模态独立标注设计，也是 raw 中标注需要「按模态区分」的原因。

| 模态 | 顶层键 | 说明 |
|------|--------|------|
| Text | `data`、`speaker_id`、`emotion_result`、`file_name`、`content` | `content` 为转录（含 `[over/]` 重叠标记）；`file_name` 指向不存在的 .txt |
| Audio | 同 Text + `paragraphs`、`sourceAttr`、`file_path` | `paragraphs={startTime,endTime,duration}` 为**会话内绝对时间**，实测 `wav 时长 = duration`（每 wav 已按句切好）；`sourceAttr={emo_cap,spe_cap,style_cap,caption_1…5}`；`content` 用 `【over/】` 标记 |
| Video | `data`、`speaker_id`、`emotion_result`、`file_name` | `file_name` 指向 **Multimodal/mp4 同一文件**（无声观看标注） |
| Multimodal | 同 Video + 每标注者 `Continuous_label`、顶层 `Continuous label_result` | `file_name` 同样指向 Multimodal/mp4 |

`data` 每标注者：`emotion`（7 类）+ `Confidence_degree`（标注者自评置信度，字符串数字）+ Multimodal 另有 `Continuous_label`（整数 -2…2）。字段含义以论文 Datasheets（第 15 页）为准，用户 2026-09-05 手动提供：

> emotion: Emotion label. ／ Confidence_degree: Annotator's self-rated confidence in the emotion label. ／ Continuous_label: 5-dimensional sentiment labels. ／ speaker_id: Unique speaker identifier. ／ emotion_result: Final aggregated emotion label. ／ Continuous label_result: Final averaged sentiment labels aggregated from five annotators. ／ content: Transcript of the utterance. ／ startTime/endTime/duration: utterance 时间。 ／ emo_cap / spe_cap / style_cap / caption_1–caption_5: 说话风格描述（情绪类型强度 / 音质 / 语速语调 / 整体情感说话风格）。

### 2.4 媒体与下游适配（关键事实）

- **Audio wav**：PCM s16le、44.1kHz、双声道、真实人声，与 Transcript JSON 1:1。
- **Multimodal mp4**：H.264、1080×1920 竖屏、30fps、时长与 wav 一致；**自带 AAC 音轨为静音**（实测 mean ≈ −38.7dB，语音真实来源是独立 wav）。
- 随机抽 6 个 utterance 帧用项目自带 FaceLandmarker 检测：**每帧恰好 1 张人脸、画面中上部单人近景**——utterance 级单人特写，与现有 MediaPipe 单人 blendshape 管线兼容。
- 现有 raw 消费契约（video_splitter / preprocess / ch_sims_import）：`{clip_id}/video.mp4`（**带音轨，供 ASR 对齐**）+ `transcript.txt`；`preprocess._extract_audio()` 从 video.mp4 抽音轨 → demucs → Qwen3-ForcedAligner。EmotionTalk mp4 静音轨无法直接满足该契约。
- `data/raw/` 当前已有 4,403 个 `cs2_*` clip（CH-SIMS 完成态）；`data/` 整体被 `.gitignore` 忽略，数据不入库。

## 三、参照基线（CH-SIMS 导入，决策编号 C-1…C-9）

| 决策 | CH-SIMS 选择 | 对 EmotionTalk 的启示 |
|------|-------------|------------------------|
| C-1 | clip_id = `{prefix}_{video_id}_{clip_id}`，ADR-0005 | 沿用；前缀候选 `etk_`，来源 ID 取完整相对路径段 |
| C-2 | 导入范围 = 有文本标注的行 | Etk 全量 19,250 均有转录与四模态标注 |
| C-3 | 硬链接落盘 | 仅在「原样复用」可行处适用（wav/mp4 原文件）；若需音轨重封装则退化为新文件 |
| C-6 | 清理仅限 allowlist | 沿用；但 Etk 冗余归档由**用户手动清理**，脚本不触碰 |
| C-7 | ffprobe 预检（可解码/时长/音轨） | 沿用但音轨判据需适配 Etk（wav 为语音源） |
| C-8 | 报告 JSON + 退出码 | 沿用 |
| C-9 | raw 仅最小文件、标注唯一来源 meta.csv | Etk 无官方 csv，标注来源为逐句 JSON——需新决议是否合成 manifest/标注文件 |

## 三·五、E-1 兼容性评估与决议（2026-09-05）

**E-1 ✅ 方案 A：扩展 raw 契约，允许 clip 目录携带可选 `audio.wav`。** raw 扫描仍强制 `video.mp4` + `transcript.txt`；当 clip 目录存在 `audio.wav` 时，preprocess 音频链路以 `audio.wav` 为语音源，否则回退 `video.mp4` 音轨（既有 clip 行为不变）。EmotionTalk 落盘 = `video.mp4`（原 mp4 硬链接，画面）+ `audio.wav`（原 wav 硬链接，语音）+ `transcript.txt`。

### 兼容性证据（读代码核实，2026-09-05）

- **`video.mp4` 音轨的唯一消费者是 `preprocess._extract_audio()`**（PyAV 解码为中间 wav）。此后 demucs → `{clip_id}_vocals.wav` → ASR 对齐 / feature_extract 全部消费独立 wav；blendshape 消费 `{stem}_30fps.mp4`（cv2 重编码，本就不含音轨）。不存在其他 mp4 音轨读取点（`rg video.mp4 src/ tests/` 核实）。
- `_scan_clips()` 忽略目录中多余文件，`audio.wav` 不影响扫描与 checkpoint/report 结构。
- CH-SIMS 4,403 个既有 clip 无 `audio.wav` → 回退分支与原代码路径一致，行为不变；现有 250 项测试中音频用例均 mock `_extract_audio/_separate_vocals/_resample_audio`，不受影响。
- 语义边界：`video.mp4` 仍是画面强制件（blendshape 源）；`audio.wav` 是可选语音优化源（Etk mp4 音轨静音不可用，wav 为唯一真实语音）。不强制 Etk 之外的数据集提供 audio.wav。
- 实现改动点：`ClipInfo` 增加 `audio_path: Path | None`；`_scan_clips` 探测 `audio.wav`；`_extract_audio` 支持「已有 WAV 直读（mono、保持原采样率）」与「PyAV 从 mp4 解码」双分支；新增 audio.wav 分支测试（E-9 细化）。
- 此决策记 ADR-0006（见 [docs/architecture/ADR.md](../architecture/ADR.md)）。

## 三·六、E-2 决议：导入范围与标注形态（2026-09-05）

**E-2 ✅ 全量 19,250 条导入；raw 每 clip 目录 = `video.mp4` + `audio.wav` + `transcript.txt` + `labels.json`（合成）。**

- 导入范围全量：Etk 19,250 条均有完整四模态标注与媒体（§2.3/2.4 核实），无缺无余；导入为硬链接，成本与源规模无关，筛选留给训练划分。
- `labels.json` 在导入时读取同 stem 的 4 个模态 JSON，**归一化为单个结构化标注文件**（四模态 `emotion_result`、5 名标注者明细含 `Confidence_degree`/`Continuous_label`、顶层 `Continuous label_result`、`sourceAttr`、`paragraphs`、`speaker_id`、源相对路径）；**源 JSON 不拷贝进 raw**。
- 归一化同时完成 1:1 配对与字段完整性校验，缺/坏标注在导入时失败并进入报告。
- 源 JSON 是唯一权威标注源；`labels.json` 是派生产物，支持 `--force` 重建，无双源漂移。
- 与 C-9 的关系：C-9「raw 最小文件」的前提是 CH-SIMS 有集中 `meta.csv` 可反查；Etk 标注分散于 77,000 个 JSON，合成一次是导入产物的合理形态。labels.json 的 schema 与字段取舍见 E-5。

## 三·七、E-3 决议：clip_id 命名（2026-09-05）

**E-3 ✅ clip_id = `etk_{录制组}_{场次}_{说话人}_{句号}`（如 `etk_G00010_18_08_021`），前缀 + 四段来源 ID。**

- 沿用 ADR-0005「数据集前缀 + 来源 ID」；前缀 `etk_`，与 `cs2_` 隔离。
- 四段完整保留录制组（→ 官方划分推导）、场次（→ 会话上下文归并）、说话人、句号；ID 可直接反推源媒体相对路径。
- 工程约束：导入预检校验 clip_id 全局唯一（正则 `[A-Za-z0-9_]+` + 去重）。

## 三·八、E-4 决议：转录来源与清洗（2026-09-05）

**E-4 ✅ transcript.txt 以 Text JSON `content` 为权威源；剥离全部非言语/重叠标记（38 类 `[...]`/`【...】` token），trim 首尾空白；不做标点规范化。**

- 全量扫描依据：移除全部标记后 Text 与 Audio 转录 19,228/19,250（99.9%）逐字一致，仅 22 条标点级差异（`.。` vs `。。`、全角空格、`。`vs`！`），无语义差异。
- 选 Text content 理由：Text 是台词文本模态的转录，与 v0.1「当前台词」输入语义一致；Audio 侧标记符号更杂（全角 `【】` 更多），清洗面更大且无信息增益。
- 剥离全部 38 类标记（`over`/`interrupted`/`laughing`/`Sobbing`/`crying` 等），避免括号噪声进入 ASR 对齐参考文本与文本编码；情绪线索由音频/视频模态承担，不依赖文本括号。
- 剥离标记后与 Audio content 不一致的 ~22 条：记入报告 WARNING（供抽查），不阻塞导入、不改写文本（对齐 video_splitter/CH-SIMS 的 `text.strip()` 行为）。

## 三·九、E-5 决议：labels.json schema（2026-09-05）

**E-5 ✅ 完整 schema：四模态 `emotion_result` + 5 名标注者明细 + 连续标签 + `sourceAttr` + `paragraphs` + 溯源。** 结构：

```json
{
  "clip_id": "etk_G00010_18_08_021",
  "speaker_id": "08",
  "split": "train",
  "source": {
    "group": "G00010", "dialogue": "G00010_18",
    "speaker_dir": "G00010_18_08", "utterance": "G00010_18_08_021",
    "video": "Multimodal/mp4/G00010/G00010_18/G00010_18_08/G00010_18_08_021.mp4",
    "audio": "Audio/wav/G00010/G00010_18/G00010_18_08/G00010_18_08_021.wav"
  },
  "modalities": {
    "text":       { "emotion_result": "happy",   "annotators": { "A": { "emotion": "happy",   "Confidence_degree": 7 }, "B": { "...": "..." }, "C": { "...": "..." }, "D": { "...": "..." }, "E": { "...": "..." } } },
    "audio":      { "emotion_result": "neutral", "annotators": { "A": { "emotion": "neutral", "Confidence_degree": 7 }, "B": { "...": "..." }, "C": { "...": "..." }, "D": { "...": "..." }, "E": { "...": "..." } } },
    "video":      { "emotion_result": "happy",   "annotators": { "A": { "emotion": "happy",   "Confidence_degree": 9 }, "B": { "...": "..." }, "C": { "...": "..." }, "D": { "...": "..." }, "E": { "...": "..." } } },
    "multimodal": { "emotion_result": "neutral", "Continuous label_result": 0.0,
                    "annotators": { "A": { "emotion": "neutral", "Confidence_degree": 9, "Continuous_label": 0 }, "B": { "...": "..." } } }
  },
  "paragraphs": { "startTime": 70.35, "endTime": 78.09, "duration": 7.74 },
  "sourceAttr": { "emo_cap": "...", "spe_cap": "...", "style_cap": "...",
                  "caption_1": "...", "caption_2": "...", "caption_3": "...",
                  "caption_4": "...", "caption_5": "..." }
}
```

- 字段名保留官方 Datasheets 原键（含 `Confidence_degree`、带空格的 `Continuous label_result`），不另造别名；`clip_id`/`source` 为 Etk 导入命名空间。
- `split` ∈ {train, val, test}，按录制组推导（E-7）。
- 不含 transcript（唯一消费者是 `transcript.txt`）；数值字段类型归一（`Confidence_degree`→int、时间→float、`Continuous_label`→int），类型不符记 error。
- 模态标签不一致是 Etk 设计特征（模态独立标注），明细保留供后续置信度过滤/模态差异分析/说话风格 caption 辅助监督。

## 三·十、E-6 决议：会话上下文（2026-09-05）

**E-6 ✅ 不落会话级 manifest；对话重组为下游职责。**

- E-5 的 labels.json 已含 `source.dialogue`（场次）与 `paragraphs.startTime`（会话内绝对时间），重组所需信息齐备：按 clip_id 前缀 `etk_G00010_18_` 匹配同场 clip、按 `startTime` 排序即可还原完整 dyad 对话。
- raw 保持「每 clip 独立自包含」，不生成 `etk_sessions.json` 或类似映射产物（与 C-1 否决 manifest 映射同一哲学：额外映射文件需长期维护、易与 raw 漂移）。
- 会话重组 → 对话上下文生成（text_summarize 输入）作为后续前置工具另行设计，记入「本次不做」（§六）。

## 三·十一、E-7 决议：官方划分（2026-09-05）

**E-7 ✅ labels.json 内置 `split` 字段（train/val/test），按录制组推导；导入器对 15 组 clip 计数做强校验（fail-fast）。**

- 推导规则：Val = {G00001, G00012}、Test = {G00003, G00015}、其余 11 组为 Train（与 README 统计实测一致，见 §2.2）。
- 导入器按录制组统计 clip 数并与已知计数（840/903/793/1429/1055/1573/1813/1608/1648/1368/1154/1068/1383/1479/1136）比对，不一致即 fail-fast，把「官方划分可推导」固化进代码而非仅文档。
- 训练时的自定义划分（分层采样等）另行生成 splits 文件覆盖，与官方 split 字段不冲突（同 CH-SIMS meta.mode 思路）。

## 三·十二、E-8 决议：清理与幂等语义（2026-09-05）

**E-8 ✅ 零删除（不做任何清理/失败回滚删除）；`--force` 仅覆盖本 clip 自己的 4 个产物。**

- 导入器不删除任何文件、不清理 raw 根目录（含 cs2 4,403 个目录）与源目录（tar/zip 由用户手动清理）。
- 幂等：目标 `etk_*` 目录 4 产物齐全且 transcript/labels 内容一致 → skip；不完整/不一致且未 `--force` → 记 error 继续；`--force` → 仅覆盖该 clip 的 `video.mp4`/`audio.wav`（重建硬链接）/`transcript.txt`/`labels.json`，不触碰目录内其他内容。
- 单条导入失败不自动删除本次已建的部分产物（与 ch_sims Q4「失败清理」不同，E-8 更严格）：半成品目录由重跑的 error（不完整）暴露，`--force` 覆盖自愈；不完整目录不参与 skip 判定。
- 比 C-6 更严格：Etk 无 legacy 残留，allowlist 清理逻辑不适用（无删除需求）。

## 三·十三、E-9 决议：preprocess audio.wav 适配（2026-09-05）

**E-9 ✅ 自动探测式双分支：clip 目录存在 `audio.wav` 时音频链路以 wav 为源，否则回退 `video.mp4` 音轨；无新增配置项。**

- `ClipInfo` 增加 `audio_path: Path | None`（默认 None，仅内部构造）；`_scan_clips()` 探测 `entry/audio.wav`。
- `_process_one` 音频源解析：`audio_path` 存在 → wav 分支；否则 mp4 分支（cs2 行为不变）。
- `_extract_audio` 双分支：mp4 → PyAV 解码（原路径）；wav → `torchaudio.load` → 多声道 mean 转单声道 → 写 `{clip_id}_raw.wav`（保持原始采样率，重采样仍统一在 demucs 之后）。
- 直接引用源 wav 不可行（`_process_one` finally 会 unlink raw 中间件），必须生成 clip 目录内副本。
- 错误语义：`audio.wav` 存在但损坏/无法解码 → 记 failed，不回退 mp4 静音轨。
- 测试：`test_preprocess.py` 新增 wav 分支用例（44.1k stereo 小 wav，mock demucs/ASR，断言 `_extract_audio` 输出 mono 原采样率中间件）。

## 四、设计决策记录（grilling 完成，E-1…E-9 全部定稿）

1. ~~E-1 媒体产物形态~~ ✅ 方案 A：`video.mp4` + `audio.wav`（可选）+ `transcript.txt`（2026-09-05，ADR-0006）
2. ~~E-2 导入范围与标注形态~~ ✅ 全量 19,250；每 clip 合成 `labels.json`（四模态归一，源 JSON 不拷贝，2026-09-05）
3. ~~E-3 clip_id 命名~~ ✅ `etk_G00010_18_08_021`（前缀 + 组/场/说话人/句号，2026-09-05）
4. ~~E-4 转录来源与清洗~~ ✅ Text JSON content 为权威；剥离 38 类标记 + trim，不做标点规范化；22 条差异记 WARNING（2026-09-05）
5. ~~E-5 labels.json schema~~ ✅ 完整 schema（官方键名 + 四模态明细 + sourceAttr + paragraphs + 溯源 + 类型归一），2026-09-05
6. ~~E-6 会话上下文~~ ✅ 不落 manifest；dialogue + startTime 已足够下游重组，上下文生成为后续工作（2026-09-05）
7. ~~E-7 官方划分~~ ✅ labels.json 内置 split（按录制组推导 + 15 组计数强校验），2026-09-05
8. ~~E-8 清理与幂等语义~~ ✅ 零删除（无失败回滚删除）；--force 仅覆盖本 clip 4 产物（2026-09-05）
9. ~~E-9 preprocess audio.wav 适配~~ ✅ 自动探测双分支（wav 存在即优先，否则 mp4），无新增配置；损坏不回退静音轨（2026-09-05）

## 五、模块设计（实现规格）

### 5.1 配置与 CLI

```yaml
emotiontalk:
  source_root: "data/Emotiontalk"   # 四模态根（json/wav/mp4）
  output_dir: "data/raw"
  id_prefix: "etk"
  media_check: true                 # ffprobe 预检（仅待创建/--force 行）
  ffprobe_workers: 8
  ffprobe_timeout: 10.0
  force: false
  dry_run: false
```

```text
python -m src.data.emotiontalk_import [--cfg configs/pipeline/default.yaml]
                                      [--source_root ...] [--output_dir ...]
                                      [--id_prefix ...] [--no-media-check]
                                      [--force] [--dry-run]
```

官方划分规则与组计数固化为模块常量：`val_groups = {G00001, G00012}`、`test_groups = {G00003, G00015}`、15 组预期计数（840/903/793/1429/1055/1573/1813/1608/1648/1368/1154/1068/1383/1479/1136）。

### 5.2 行为

1. **预检（fail-fast）**：
   - 扫描源树，按相对 stem（如 `G00010/G00010_18/G00010_18_08/G00010_18_08_021`）要求六文件齐备：四模态 JSON + Audio wav + Multimodal mp4；缺失统计并 fail-fast（列出前 20 + 总数）。
   - clip_id = `etk_` + stem 去斜杠；正则 `[A-Za-z0-9_]+` 校验 + 全局唯一。
   - 15 录制组 clip 计数与常量比对，不一致 fail-fast（固化官方划分推导）。
   - `media_check`：对**待创建或 `--force`** 的行并行 ffprobe——mp4 可解码且时长 > 0（**不要求有效音轨**，静音是 Etk 规格）；wav 可解码且时长 > 0；不合格 → `corrupt_skipped` 不进 raw。已完整且一致的行重跑不再触发。
2. **JSON 归一（逐条，失败记 error 继续）**：
   - 读取 4 模态 JSON，校验键结构（`data` 含 A~E、`emotion_result` 等）；数值类型归一（`Confidence_degree`→int、时间→float、`Continuous_label`→int），类型不符记 error。
   - transcript = Text JSON `content` 剥离全部 `[...]`/`【...】` 标记 + trim；与剥离标记后的 Audio `content` 不一致 → 计入报告 `warnings`（不阻塞）。
   - 输出 labels.json 按 E-5 schema（含 `split` 推导，E-7）；JSON 以固定键序 + `ensure_ascii=False` 写入，保证重跑字节一致（幂等比较基准）。
3. **导入（逐条）**：`mkdir {output_dir}/{clip_id}` → `os.link(mp4 → video.mp4)`、`os.link(wav → audio.wav)` → 写 `transcript.txt` → 最后写 `labels.json`。单条失败保留已建部分产物（E-8 零删除），记 error 继续。
4. **幂等**：4 产物齐全且 transcript/labels 文本一致 → skip；不完整/不一致且未 `--force` → error（提示 `--force`）；`--force` 仅覆盖本 clip 4 产物。
5. **dry-run**：预检（含 media_check）+「将创建」清单；零写入；退出码 0。
6. **报告**：`{source_root}/import_report.json`，字段含 `total_rows / created / skipped / failed / corrupt_skipped / warnings / group_counts / errors`；CLI 打印摘要 + 前 10 条；failed/corrupt > 0 退出码 1。

### 5.3 测试计划

`tests/test_emotiontalk_import.py`（tmp_path 构造迷你四模态树 + 合成 wav/mp4）：

- 产物：4 文件齐全、inode 与源一致；transcript 标记剥离正确（`[over/]`/`【over/】`/`[laughing]` 等）；labels.json schema（官方键名、类型归一、`split` 推导、固定键序字节一致）。
- 幂等：二次运行全 skip；`--force` 重建；不完整未 `--force` → error。
- 零删除：目标目录含未知文件不被触碰；raw 根其他数据集目录（模拟 cs2）不被触碰。
- 预检：缺 JSON/媒体 fail-fast；ID 冲突；15 组计数不符 fail-fast；media_check 失败（mock 不可解码/时长 0）→ `corrupt_skipped` 不建目录；已完成行重跑不触发 media_check。
- WARNING：Text/Audio 剥离标记后不一致 → warnings 计数。
- dry-run 零变更；报告计数与退出码。

`tests/test_preprocess.py` 新增（E-9）：clip 含 audio.wav → `_extract_audio` 走 wav 分支（44.1k stereo 小 wav，mock demucs/ASR，断言输出 mono 原采样率 `{clip_id}_raw.wav`）；clip 无 audio.wav → 既有 mp4 分支不变。

代码走 `ruff check` + `ruff format` + `pyright`；全量 `pytest tests/ -v` 无回归。

### 5.4 验收标准

- 真实运行后 `data/raw` 下 `etk_*` 目录数 = 19,250 − corrupt_skipped；抽查 `etk_G00010_18_08_021/`：video.mp4/audio.wav 与源 inode 相同、transcript.txt 为清洗后 Text content、labels.json 与源 4 JSON 可逐字段反查（含 `split`）。
- 报告 `warnings` ≈ 22（Text↔Audio 转录差异），failed = 0（预期）；重跑全 skip。
- `preprocess` 单 clip 冒烟：带 `video.mp4 + audio.wav + transcript.txt` 的 Etk clip 走通音频链路（音频来自 wav），产出 `{clip_id}_vocals.wav` / `_blendshape.npy` / `_alignment.json`。
- `ruff` / `pyright` / `pytest` 全绿。

## 六、范围

### 本次

- 新增 `src/data/emotiontalk_import.py` + `configs/pipeline/default.yaml` 的 `emotiontalk:` 节。
- Etk 全量 19,250 clip 落盘 `data/raw/`：每目录含 `video.mp4` + `audio.wav` + `transcript.txt` + `labels.json`。
- 新增 `tests/test_emotiontalk_import.py`；`test_preprocess.py` 增补 audio.wav 分支用例。
- `preprocess` 音频链路 audio.wav 适配（E-9/ADR-0006）+ 真实运行一次。

### 本次不做

- 不触碰 `Audio.tar/Multimodal.tar/Text.tar/Video.tar` 与 `Multimodal/mp4/G00015/G00002.zip`（用户手动清理）。
- 不做媒体转码/分辨率/音质重采样（导入仅整理；blendshape 与 ASR 的重采样属 preprocess）。
- 不做训练划分文件（T-1 或后续统一决议）。
- 不做会话重组 / 对话上下文生成（后续 text_summarize 前置工具，E-6）。
- 不生成对话上下文摘要（text_summarize 职责）。

## 七、决议记录（grilling）

| 日期 | 决议 | 记录 |
|------|------|------|
| 2026-09-05 | E-1 ✅ | 方案 A 定稿（video.mp4 + 可选 audio.wav + transcript.txt），兼容性评估通过，ADR-0006 记录 |
| 2026-09-05 | E-2 ✅ | 全量导入 + 每 clip 合成 labels.json（四模态归一，源 JSON 不拷贝）；schema 待 E-5 |
| 2026-09-05 | E-3 ✅ | clip_id = etk_G00010_18_08_021（前缀 + 四段来源 ID），预检含唯一性校验 |
| 2026-09-05 | E-4 ✅ | transcript 以 Text content 为权威，剥离全部标记 + trim，不做标点规范化，22 条差异记 WARNING |
| 2026-09-05 | E-5 ✅ | labels.json 完整 schema（官方键名、四模态明细、sourceAttr、paragraphs、溯源、类型归一） |
| 2026-09-05 | E-6 ✅ | 不落会话 manifest；labels.json 的 dialogue + startTime 足够下游重组，上下文生成后续另设工具 |
| 2026-09-05 | E-7 ✅ | labels.json 内置 split（train/val/test 按录制组推导），导入器 15 组计数强校验 |
| 2026-09-05 | E-8 ✅ | 零删除（含失败不回滚删除）；--force 仅覆盖本 clip 4 产物；幂等 skip/error 判定对齐 ch_sims |
| 2026-09-05 | E-9 ✅ | preprocess 自动探测双分支（audio.wav 优先，否则 mp4 音轨），无新增配置；损坏不回退静音轨 |
| 2026-09-05 | 实现 | `src/data/emotiontalk_import.py` + `configs/pipeline` 的 emotiontalk 节 + `test_emotiontalk_import.py` 11 项 + `test_preprocess.py` audio.wav 用例 6 项（总计 267）；真实运行与验收见 §5.4 |

## 八、收尾文档同步

实现完成后更新 `.codex/rules/implementation-status.md` 与 `.claude/rules/implementation-status.md`；关键架构决策追加 [docs/architecture/ADR.md](../architecture/ADR.md)。
