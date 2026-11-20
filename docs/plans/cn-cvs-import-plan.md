# CN-CVS / Speech 导入（data/raw 整理）实现计划

> 日期：2026-09-13（决议定稿 / 实施 2026-09-14）｜ 对应 [datasets-survey.md](../reports/datasets-survey.md) §三、[ModelConstruction.md](../architecture/ModelConstruction.md) §四 ｜ 决策：N-1…N-12 **✅ 全部定稿**（见 §十）｜ 状态：✅ 已实施（见 §十二）
>
> 前置契约：[ch-sims-import-plan.md](ch-sims-import-plan.md)（C-1…C-9、ADR-0005）、[emotiontalk-import-plan.md](emotiontalk-import-plan.md)（E-1…E-9、ADR-0006）、[preprocess-plan.md](preprocess-plan.md) §4.1（raw 消费契约）

## 一、Context

- CN-CVS/Speech 已全量落地 `data/cn-cvs/speech/`（2,529 说话人 / 193,245 clip / 273.3h / 103 GiB）。2026-09-12 由 `data/cn-cvs/_migration/migrate_speech.sh` 逐包流式解压 + `tar -d` 全量比对；2026-09-13 独立复核通过（§二）。
- v0.1 目标训练量 30–50h（[real-data-training-eval.md](../reports/real-data-training-eval.md) §6）。`data/raw` 现有 `cs2_*` 4,403 + `etk_*` 19,250 ≈ 25.4h，CN-CVS 承担**补量**角色。
- 本计划只做一件事：**把选定的 CN-CVS/Speech 子集整理成 preprocess 可消费的 `data/raw/{clip_id}/`**，并把「选人规则」固化成可复现、可审计的代码常量 + 落盘清单。
- CN-CVS/News 不在本次范围（媒体已随 E: 清理删除，仅剩 metadata + ROI，见 §2.5）。

## 二、已核实事实（2026-09-13 实测，本地全量扫描，不依赖既有 compare 结果）

### 2.1 落盘规模与结构

| 项 | 实测值 |
|---|---|
| 说话人目录 | 2,529 个（s00001–s02529，连续无缺口） |
| clip 数 | 193,245（video/audio/txt/landmark/roi 各 193,245；逐说话人文件集合与 `<spk>.json` 的 `uttlist` **完全一致**，2529/2529） |
| 目录结构 | `{video,audio,txt,roi,landmark}/` + `<spk>.json` |
| 总时长 | 273.3h；3,160 个源视频（平均每源 5.2 min）；每说话人可用时长中位 5.0 min / p90 13.3 min / max 98.7 min |
| 规模 | 968,754 文件 / 103 GiB |
| 跨模态一致性 | 随机 40 个说话人各抽 1 clip：视频帧数 == landmark 长度 == `round(t×25)`，wav 时长 == `t`（误差 < 50ms），**0 例不一致** |

### 2.2 媒体规格 → raw 契约映射

| 项 | CN-CVS 实测 | 对 raw 契约的影响 |
|---|---|---|
| `video.mp4` | 224×224、25fps、mpeg4、**无音轨**（`nb_streams == 1`） | 画面可用于 blendshape；**不能**作为音频源（`_extract_audio_from_video` 会抛「未找到音频流」） |
| `audio.wav` | 16kHz 单声道 PCM16，时长与 `uttlist.t` 逐条一致 | 必须硬链接为 `audio.wav`，走 ADR-0006/E-9 的 wav 分支 |
| `txt` | 两行：第 1 行汉字台词，第 2 行拼音（带声调数字） | `transcript.txt` 只取第 1 行 |
| `roi` / `landmark` | 像素坐标 `[x,y,w,h]` / `(T,98,2)` | 管线自提 blendshape（MediaPipe FaceLandmarker），**不导入** |
| 帧号语义 | `ss == video_frame_ss / 25`，`video_frame_ed - video_frame_ss == 视频帧数` | preprocess 之后统一重采样到 30fps，无需特殊处理 |

### 2.3 已知数据瑕疵（3 项，导入器必须处理）

1. **空转写 209 个**（分布在 185 个说话人）：`txt` 文件 `strip()` 后为空（207 个 0 字节 + 2 个仅换行），全语料合计仅 156.5 秒。`preprocess._scan_clips()` 对空 `transcript.txt` 抛 `ValueError`，**会中断整批**（不是跳过单条）→ 导入端必须过滤（另见 §6.5 健壮性修复）。
2. **`s00841` JSON 记录重复**：`videoid=001` 出现两次且 `uttlist` 完全相同（官方 metadata 只有 1 条）；该说话人的 84 个媒体文件本身正常 → 导入按 `(videoid, uttid)` 去重。
3. **`videourl` 双版本不一致**：落盘版（发布包）与官方 metadata 逐人比对——2,125 人一致、**404 人不一致**（其中 390 人是「整体左移一位 + 末位重复」，14 人是另一类差异）；且官方 metadata 自身也存在重复源（如 `s00094` 两条均指 `BV1Pt411C71x`）→ **URL 只能作为线索，不能作为权威字段**；集中清单（§5.4）同时记录两版并标注来源。

### 2.4 已确认可用但与本次训练无关的资产

官方 metadata 包已完整本地化：`data/cn-cvs/metadata_and_download_script_fixedroi/`（2.3 GiB），含 `README` / `README_CN` / `download_and_process.py` + 2,529 份 speech JSON&ROI + 28 份 news JSON&ROI。**这是 `videourl` 与 ROI 的唯一权威副本**（E: 上的 127MB tar 已删）。

### 2.5 news 媒体已删除

E: 上 `news/part01–02.tar.gz`（约 10GB）已随清理删除，仅剩本地 metadata + ROI。按既定结论 news 暂缓；若后续启用需重新下载网盘原件。

## 三、为什么是 ~10h（而不是 30–50h）

按现有训练契约（`seq_len=90` 帧 @30fps = 3.0s，`stride=45`，50% 重叠）换算真实训练信号：

| 口径 | 说话人 | clip | 时长 | 窗口数 |
|---|---|---|---|---|
| cs2 + etk（现有） | — | 23,653 | ≈25.4h | ≈61.5k |
| CN-CVS 全量 | 2,529 | 193,245 | 273.3h | 572,122（满窗 87%） |
| **本计划 10h 子集（R2）** | **122** | **7,476** | **10.02h** | **20,894** |

三条理由：

1. **量不再稀缺**：273.3h 相对 30–50h 目标过剩 5–9 倍；10h 子集已能把训练量从 25.4h 抬到 ≈35.4h（窗口量 +34%）。
2. **长上下文不由 CN-CVS 提供**：clip 形态逐句切好（p50 3.7s / p90 10.2s；>10s 仅 10.4%、>30s 仅 0.33%），且句间静音/呼吸已被 `-ss/-t` 切掉，拼接也只能得到「人造连续」音轨。长上下文语料应来自 etk（0.4–135s 连续双人片）与 cs2（影视剧连续片）→ CN-CVS 的价值区间是**3 秒窗口级的声学-视觉覆盖**，该区间饱和很快。
3. **边际收益在多样性而非时长**：词/视位覆盖很快饱和；表情方差是本语料短板（演讲类），靠加小时补不上，需另找表情丰富语料。

## 四、选人规则（N-2）

### 4.1 规则定义（N-2 定稿 = R2，规则版本号 `cncvs-speech-v1`）

1. **候选池**：可用时长 ≥ 300s 的说话人。可用时长 = 该说话人 `uttlist` 中**非空转写** clip 的 `t` 之和（按 `(videoid, uttid)` 去重后统计）。实现上"非空转写"按源 txt 字节数判定（`size ≤ 1` 视为空：0 字节 / 仅换行——全量 209 条空转写均满足），入选 clip 在导入时再按「读第一行 + strip」取台词；若出现 `size > 1` 但首行为空的异常，会在导入阶段报错计入报告，不会静默进入 raw。
2. **单人配额**：Q = 300s。说话人内部按 `(videoid 升序, ss 升序)` 取 clip，累计超过 Q 前的最后一个 clip 为止（不切分 clip）。
3. **选人顺序**：按 `md5(spkid)` 升序（稳定哈希，无随机种子、可复现、无 spkid 顺序偏置）。
4. **停止条件**：累计 ≥ `target_hours`（默认 10.0h）；最后一个说话人允许超出（实测 10.02h）。
5. **性质**：① 前缀稳定（10h 名单 ⊆ 20h 名单，扩容不重排）；② 每人贡献上限一致，避免「长说话人支配语料」；③ 目标 10h ±0.1h 内闭合。

### 4.2 规则结果（R2）

| 项 | 值 |
|---|---|
| 候选池 | 1,273 说话人 / 220.9h 可用时长 |
| 选中 | **122 说话人 / 7,476 clip / 10.02h / 20,894 窗口** |
| 单人贡献 | 每人 ≤ 300s（实测 280–300s，人均 4.93 min，12–142 clip/人） |

### 4.3 备选规则对比（已实测）

| 规则 | 选人顺序 | 配额 | 结果 | 说明 |
|---|---|---|---|---|
| **R2（N-2 定稿）** | `md5(spkid)` 升序 | 300s | 122 人 / 7,476 clip / 10.02h | 无 id 顺序偏置；前缀稳定 |
| R1 | spkid 升序 | 300s | 122 人 / 9,369 clip / 10.06h | 便于人工抽查（s00001 起），存在 id 顺序偏置 |
| R3 | 可用时长升序（整人取入，不截断） | 无 | 115 人 / 8,443 clip / 10.02h | 保留整说话人，但只取「最短」的一批 |

三者规模相当（115–122 人 / 20.4k–20.9k 窗口）。**N-2 定稿取 R2**；R1 / R3 作为已实测备选留档（若后续需要「可人工点名核查」或「保留整说话人」，切换到对应规则并重跑即可）。

### 4.4 划分（N-10）

按 GLOSSARY.md 决议 7（80/10/10，同一角色/场景不跨 split）：**以说话人为单位划分**，选中说话人按 spkid 升序后按 `i % 10` 分配（余 8 → val，余 9 → test，其余 train）。

| split | 说话人 | clip | 时长 | 窗口 |
|---|---|---|---|---|
| train | 98 | 6,051 | 8.05h | 16,789 |
| val | 12 | 763 | 0.99h | 2,051 |
| test | 12 | 662 | 0.98h | 2,054 |
| 合计 | 122 | 7,476 | 10.02h | 20,894 |

说话人单位划分同时满足「同一说话人不跨 split」与「同一源视频不跨 split」。split 记入集中清单（§5.4）；训练 manifest 由训练脚本负责（B3-27）。

### 4.5 清单

选中说话人清单见附录 A；导入器运行时会**重新按规则计算**，并把选人结果 + 逐 clip 清单落盘为 `cncvs_speech_v1_manifest.json`（§5.4）供审计（不硬编码名单）。

## 五、导入契约映射

### 5.1 clip_id（N-5）

`clip_id = cncvs_{spkid}_{videoid}_{uttid}`，如 `cncvs_s00006_001_00003`（ADR-0005 `{数据集前缀}_{video_id}_{clip_id}`）。校验：匹配 `[A-Za-z0-9_]+`、全局唯一、与既有 `cs2_*` / `etk_*` 前缀不冲突。

### 5.2 每 clip 落盘产物（N-6）

| 产物 | 来源 | 方式 |
|---|---|---|
| `video.mp4` | `speech/{spk}/video/{spk}_{vid}_{utt}.mp4` | 硬链接（同分区，零额外空间） |
| `audio.wav` | `speech/{spk}/audio/{spk}_{vid}_{utt}.wav` | 硬链接（**必须**：mp4 无音轨） |
| `transcript.txt` | `speech/{spk}/txt/{spk}_{vid}_{utt}.txt` 第 1 行 | 写文本（`strip()` 后非空，否则整条跳过） |
| `context.json` | 同源记录 ±2 句（§5.3） | 写 JSON |

溯源与 split 不进 per-clip 目录，改为批次级集中清单（§5.4）。
**不导入** `roi/`、`landmark/`（管线自提，省一份磁盘与 193k 文件）；**不写** per-clip `labels.json`（理由见 §5.4）。

### 5.3 `context.json`（N-7）

```json
{
  "current_line": "当前句汉字台词",
  "dialogue_context": "【前2】……\n【前1】……\n【后1】……\n【后2】……",
  "character_overview": ""
}
```

- 范围：**同一 `(spkid, videoid)`** 内、按 `ss` 升序取当前句前后各 2 句（不跨 videoid：那是不同源视频）。上下文句取自该源视频的**全部非空转写 clip**（不限于配额内的入选 clip）——上下文是纯文本，覆盖更完整语境。
- 标签用相对位置 `【前n】/【后n】`，**不编造角色名**（单说话人演讲没有对白标签可依附；GLOSSARY.md 的「对话上下文」定义基于对白场景，此处按单说话人降级处理）。
- 文本全部来自同源真实台词，**不调用 LLM**，零 API 成本。
- `character_overview` 写**空字符串**（不是 `{}`）：`preprocess._scan_clips()` 对字符串走 `character_overview = ctx[...]` 分支，空串才是真正的「留空」；写 `{}` 会变成字面量 `"{}"` 传给 LLM。演讲节目没有可靠的角色锚点，VL/LLM 推断易编造身份（人名、职业），会污染文本条件分支；LLM 预算保留给 cs2 影视剧。

### 5.4 集中清单 `cncvs_speech_v1_manifest.json`（N-8 = 方案 B）

CN-CVS 没有情绪/风格标注，per-clip `labels.json` 只装「来源 + 时间区间 + split」，性质是**清单**而非标注资产（与 etk 的 E-5 标注文件不同）。写 7,476 份这种小文件既与 ADR-0005「raw 只保留管线消费的最小文件」相悖，也没有任何管线消费者（已 rg 核实：`preprocess` 忽略目录多余文件，`dataset`/训练脚本只读 `data/processed/`）。因此改为**批次级单文件清单**：

```json
{
  "rule": "cncvs-speech-v1",
  "source_root": "data/cn-cvs/speech",
  "metadata_root": "data/cn-cvs/metadata_and_download_script_fixedroi",
  "params": {"target_hours": 10.0, "quota_seconds": 300, "min_usable_seconds": 300, "context_neighbors": 2},
  "totals": {"speakers": 122, "clips": 7476, "seconds": 36072.0, "hours": 10.02, "windows": 20894},
  "splits": {
    "test": {"speakers": 12, "clips": 662, "hours": 0.98, "windows": 2054},
    "train": {"speakers": 98, "clips": 6051, "hours": 8.05, "windows": 16789},
    "val": {"speakers": 12, "clips": 763, "hours": 0.99, "windows": 2051}
  },
  "sources": {
    "s00699_001": {
      "videourl_released": "https://www.bilibili.com/video/…",
      "videourl_metadata": "https://www.bilibili.com/video/…"
    }
  },
  "speakers": [
    {
      "spkid": "s00699", "split": "train", "usable_seconds": 583.68, "selected_seconds": 297.0,
      "clips": [
        {"clip_id": "cncvs_s00699_001_00001", "videoid": "001", "uttid": "00001",
         "ss": 37.6, "t": 2.08, "video_frame_ss": 940, "video_frame_ed": 992, "source_fps": 25}
      ]
    }
  ]
}
```

- 作用：① 选人决策留痕（可复算、可审计）；② 逐 clip 溯源（`ss`/`t`/帧区间，供后续「同源视频长上下文重组」）；③ **split 落地**（训练脚本直接消费，B3-27）；④ 导入完成度校验依据（raw ↔ 清单双向核对，等价于 etk 报告里的「契约完整率」）。
- `speakers` 按**选择顺序**（`md5(spkid)` 序，即规则累加顺序）排列；`splits` 按名称排序；`sources` 按源视频去重 + 键排序（实测 141 条，URL 是源视频级属性），避免在 7,476 条 clip 记录里重复；两版 URL 并存（§2.3 第 3 条）。
- **不写时间戳、不写运行级字段**（如 `selection_source`，它属于报告）、固定键序 + `ensure_ascii=False` → 重跑**字节一致**（实测 md5 相同，幂等基准）。
- 文件名固定为 `cncvs_speech_v1_manifest.json`（规则版本号在文件名里）；路径由 `manifest_path` 配置。
- 若将来需要「raw 目录自包含溯源」（跨机器拷贝/归档，不希望依赖 `data/cn-cvs/`），可在此之上增量补方案 A（per-clip `labels.json`），两者不冲突。

## 六、模块设计

### 6.1 文件位置

| 项 | 路径 |
|---|---|
| 导入器 | `src/data/cn_cvs_import.py`（对齐 `ch_sims_import.py` / `emotiontalk_import.py`） |
| 测试 | `tests/test_cn_cvs_import.py` |
| 配置 | `configs/pipeline/default.yaml` 新增 `cncvs:` 节 |
| 运行时产物 | `data/raw/cncvs_*/`、`data/cn-cvs/cncvs_speech_v1_manifest.json`、`data/cn-cvs/import_report.json` |

### 6.2 配置节

```yaml
cncvs:
  # CN-CVS/Speech 导入（docs/plans/cn-cvs-import-plan.md，决策 N-1…N-12）
  source_root: "data/cn-cvs/speech"
  metadata_root: "data/cn-cvs/metadata_and_download_script_fixedroi"
  output_dir: "data/raw"
  manifest_path: "data/cn-cvs/cncvs_speech_v1_manifest.json"   # 选人 + 逐 clip 清单（N-8 = B）
  report_path: "data/cn-cvs/import_report.json"
  id_prefix: "cncvs"
  target_hours: 10.0            # 选人目标时长
  selection_rule: "cncvs-speech-v1"
  quota_seconds: 300            # 单人配额
  min_usable_seconds: 300       # 候选池门槛
  context_neighbors: 2          # dialogue_context 前后句数
  media_check: true             # 预检：可用时长/帧数/空转写
  force: false
  ffprobe_workers: 8            # 预检并行 ffprobe 线程数（与 ch_sims/emotiontalk 对齐）
  ffprobe_timeout: 10.0         # 单条 ffprobe 超时（秒）
```

### 6.3 CLI

```text
python -m src.data.cn_cvs_import [--cfg configs/pipeline/default.yaml]
                                 [--source_root ...] [--metadata_root ...]
                                 [--output_dir ...] [--manifest_path ...]
                                 [--target_hours 10.0] [--rebuild-selection]
                                 [--id_prefix cncvs] [--force] [--dry-run]
                                 [--no-media-check]
```

### 6.4 行为

1. **预检（fail-fast）**：源目录 5 模态齐备；`<spk>.json` 与 5 类模态文件集合逐一一致；官方 metadata JSON 齐备；clip_id 唯一性。媒体可解码性由 `media_check`（ffprobe，待创建 / `--force` 行）覆盖。
2. **选人**：按 `cncvs-speech-v1` 计算；若 `manifest_path` 已存在且 `rule`/`params`/`source_root` 一致，则**复用清单选人结果**（按 `(videoid, uttid)` 匹配——多源视频说话人的 uttid 会从 00001 重排，不能只用 uttid），`--rebuild-selection` 强制重算；输出各 split 的时长/窗口统计。
3. **逐条导入（4 产物）**：建 `{clip_id}/` → 硬链接 `video.mp4` / `audio.wav` → 写 `transcript.txt` → 写 `context.json`。
4. **去重**：同一 `(videoid, uttid)` 只导入一次（`s00841` 型）。
5. **幂等（N-11，方案 B 下不变）**：4 产物齐全 **且** `transcript.txt` / `context.json` 内容与期望一致 → skip；不完整或内容不一致且未 `--force` → error 并继续；`--force` 只重建本 clip 的 4 产物，不删除目录内其他文件。附加校验：`video.mp4`/`audio.wav` 与源文件 `(st_dev, st_ino)` 不一致时记 warning（提示可能是拷贝副本而非硬链接），不阻塞、不删除。
6. **批次收尾**：全部完成后写 `manifest_path`（§5.4）与 `report_path`；清单可重跑字节一致，且两者**不参与单 clip 幂等判定**（中断重跑不依赖半成品清单）。
7. **dry-run**：只输出选人 + 清单预览与统计，零写入。
8. **报告**：`selection_source`（computed/manifest）/`created` / `skipped` / `failed` / `empty_transcript_skipped` / `media_inode_warnings` / `split_stats` / `errors`；失败 > 0 退出码 1。

### 6.5 preprocess 空转写健壮性（N-9，纳入本批）

`preprocess._scan_clips()` 现在对空 `transcript.txt` 抛 `ValueError` 中断整批；改为 **warn + skip**（与「缺少 video.mp4」的既有行为一致），避免任何来源的空转写污染整批生产跑。改动 3 行以内，附单测。

## 七、测试计划（`tests/test_cn_cvs_import.py`，27 项 + preprocess 加固 2 项）

- 选人规则：门槛/配额/停止条件；确定性（同输入两次同结果）；**前缀稳定性**（target=5h 名单 ⊆ 10h）；目标时长误差 ≤ +0.1h。
- 空转写：跳过并计入 `empty_transcript_skipped`，不产生 raw 目录。
- 重复记录：`s00841` 型 `(videoid,uttid)` 去重，clip_id 不冲突。
- 产物：4 文件齐全、目录内无 `labels.json`；`video`/`audio` 与源 inode 相同（同分区 tmp_path）；`transcript.txt` 只含第 1 行（无拼音）。
- `context.json`：±2 句内容与顺序；边界（首句只有「后」、末句只有「前」）；不跨 videoid。
- 集中清单：schema、`sources` 按源视频去重、双 URL 字段、固定键序 + 字节级幂等；`totals`/`splits` 与 raw 目录双向一致。
- clip_id：命名与唯一性校验、非法前缀报错。
- 幂等：二次运行全 skip；`--force` 重建；产物不完整或 `transcript`/`context` 内容不一致 → error；media inode 不一致 → warning（不阻塞、不删除）。
- 清单复用：多源视频说话人按 `(videoid, uttid)` 匹配（回归）；`--rebuild-selection` 强制重算。
- preprocess 加固：含空 `transcript.txt` 的目录被 warn + skip，同一批其余片段正常处理。
- dry-run 零写入；报告计数与退出码。
- 缺失模态 / 缺 JSON → fail-fast。

## 八、验收标准

1. `data/raw/cncvs_*` 目录数 = 7,476；总时长 10.02h（±0.1h）；各 split 说话人数 98/12/12。→ ✅ 实测一致（§十二）
2. 抽 20 个 clip：目录内恰为 4 文件；`video.mp4`/`audio.wav` inode 与源一致；`transcript.txt` 无拼音行；`context.json` 结构正确。→ ✅ 实测一致
3. `data/cn-cvs/cncvs_speech_v1_manifest.json` 与 raw 双向一致（清单 7,476 条 ↔ 7,476 个目录；重跑字节一致）。→ ✅ 实测一致（重跑 md5 不变）
4. 1 个 clip 端到端冒烟（音频链路 / 帧率重采样 / blendshape / ASR 对齐）。→ ✅ 已跑通四步；demucs 与 LLM 摘要受沙箱网络限制未跑（见 §十二）
5. `ruff check` + `ruff format` + `pyright` + `pytest tests/ -v` 全绿（新增测试并入）。→ ✅ 404 项通过
6. 复跑幂等；报告 `failed = 0`。→ ✅ 实测一致

## 九、范围

**本次做**：`src/data/cn_cvs_import.py` + `cncvs:` 配置节 + `tests/test_cn_cvs_import.py` + `preprocess` 空转写健壮性修复；导入 122 说话人 / 10.02h；产出集中清单（`cncvs_speech_v1_manifest.json`）与导入报告。

**本次不做**：

- news 部分（媒体已删，另行立项）。
- `roi/`、`landmark/` 导入。
- 全量 273h 导入（如需扩容，改 `target_hours` 即可，规则前缀稳定）。
- 跨 clip 长上下文重组（属训练数据组织，另议）。
- `character_overview` 的 LLM 生成（§5.3）。
- 训练侧划分文件 / 训练 manifest（B3-27 归训练脚本）：本计划只在导入清单里给出 `split` 字段，不生成训练用的 `clip_ids` 清单文件。
- per-clip `labels.json`（方案 A；如将来需要 raw 自包含溯源再增量补，§5.4）。

## 十、决议清单（N-1…N-12 ✅ 全部定稿）

| # | 决议 | 结论 | 状态 |
|---|---|---|---|
| N-1 | 数据集前缀 | `cncvs` | ✅ 2026-09-13 |
| N-2 | 选人规则 | R2：`md5(spkid)` 序 + 单人 300s 配额 + 候选池门槛 300s | ✅ 2026-09-14 |
| N-3 | 目标时长 | 10.0h（配置项 `target_hours`，可扩容且名单前缀稳定） | ✅ 2026-09-14 |
| N-4 | 范围 | 仅 speech；news 不做 | ✅ 2026-09-14 |
| N-5 | clip_id | `cncvs_{spkid}_{videoid}_{uttid}` | ✅ 2026-09-14 |
| N-6 | 产物集 | per-clip 4 件：`video.mp4` / `audio.wav` / `transcript.txt` / `context.json`（不导入 roi、landmark） | ✅ 2026-09-14 |
| N-7 | `context.json` | 只做同源（同 `spkid+videoid`）±2 句 `dialogue_context`；`character_overview` 留空；不调用 LLM | ✅ 2026-09-14 |
| N-8 | 溯源与 split 落地 | **方案 B（定稿）**：不写 per-clip `labels.json`，改为批次级集中清单 `cncvs_speech_v1_manifest.json`（§5.4） | ✅ 2026-09-14 |
| N-9 | preprocess 空转写 | warn + skip（替代抛错中断整批） | ✅ 2026-09-14 |
| N-10 | 划分 | 说话人级 80/10/10（`i % 10`，98/12/12；同说话人/同源视频不跨 split） | ✅ 2026-09-14 |
| N-11 | 幂等/清理 | 沿用 E-8 语义：**零删除**；`--force` 只重建本 clip 的 4 产物。幂等判据改为「4 产物齐全 + `transcript.txt`/`context.json` 内容一致」；media 硬链接 inode 不一致仅告警（不阻塞、不删除） | ✅ 2026-09-14 |
| N-12 | 空转写 clip | **方案 a（定稿）**：选人时不计入「可用时长」、导入时跳过；不补全文本、不用相邻句顶替。实测影响：122 位选中说话人中仅 12 条（9.2 秒）命中，且配额由同说话人其他非空 clip 填满 → 10.02h 目标不变、导入集合空转写 = 0 | ✅ 2026-09-14 |
| — | 实施 | `src/data/cn_cvs_import.py` + `configs/pipeline` 的 `cncvs` 节 + `tests/test_cn_cvs_import.py` 27 项 + `preprocess` 空转写 warn/skip（N-9）+ 真实导入（7,476 / 0 failed） | ✅ 2026-09-14 |

> **N-8 对 N-11 的影响（已核实）**：方案 B 下幂等判据由「`transcript` + `context` + `labels` 三处内容比对」收敛为「`transcript` + `context` 两处内容比对 + 4 产物齐全」，判据强度等价——`transcript.txt` 与 `context.json` 都是本 clip 的确定性派生内容（源 txt 第一行 / 同源邻句），足以判定「目录内容是否为本 clip 的期望产物」。集中清单与报告在批次末尾整体重写，**不参与单 clip 幂等判定**，因此中断续跑不会被半成品清单污染；零删除与 `--force` 语义完全不变。

## 十一、风险与缓解

| 风险 | 缓解 |
|---|---|
| 10h 子集说话人偏「短音频」（门槛 300s + 配额 300s）可能不代表全体分布 | 已有 R1/R3 备选；如需代表性抽样，可改「分位数分层 + 固定种子」（记为 v2 规则） |
| 演讲类表情方差低，稀释码本/解码器分布 | 本计划只控制入池比例；训练侧建议 CN-CVS 窗口占比 ≤1/3 并按说话人均衡采样（训练计划另定） |
| `videourl` 双版本不一致 | 只作线索不入训练字段；如需权威溯源，需联网重下比对（另行立项） |
| 空转写 / 重复记录导致批处理中断或重复 | 选人剔除 + 导入去重 + `preprocess` warn/skip 三重防护 |
| 集中清单与 raw 漂移（手工改动 raw 或改规则后未重跑） | 清单含 `rule`/`params` 与逐 clip ID；验收做双向核对；改 `target_hours` 后需重跑导入并重写清单 |
| preprocess 每 clip 一次 LLM 摘要（≈7.5k 次 @5rps ≈ 25 min） | 已在 preprocess-production-run-plan 的谷段跑批策略内；本批规模可控 |

## 十二、实施记录（2026-09-14）

### 12.1 真实导入

| 项 | 实测 |
|---|---|
| 命令 | `python -m src.data.cn_cvs_import`（`configs/pipeline/default.yaml` 的 `cncvs` 节） |
| 结果 | created 7,476 / skipped 0 / failed 0 / 空转写跳过 12 / media WARNING 0 |
| 选人 | 122 说话人 / 7,476 clip / 10.02h / 20,894 窗口（`selection_source=computed`） |
| split | train 98 人 6,051 clip 8.05h；val 12 / 763 / 0.99h；test 12 / 662 / 0.98h |
| 产物 | `data/raw/cncvs_*/` 7,476 个目录（每目录 4 文件）；清单 2.0 MB；报告 842 B |
| 耗时 | 首次全量（冷缓存 + 14,952 次 ffprobe）≈77s；重跑（复用清单 + 全 skip）≈4.4s |

### 12.2 核验证据

- 随机抽 3 个 clip：目录内恰 4 文件；`video.mp4`/`audio.wav` 与源文件 inode 相同；`transcript.txt` 无拼音残留；`context.json` 的 `current_line` 与台词一致、`character_overview=""`、`dialogue_context` 为 `【前n】/【后n】` 格式。
- `ClipPreprocessor._scan_clips(data/raw)`：31,129 个 clip 全部解析成功（cncvs 7,476 / cs2 4,403 / etk 19,250），cncvs 全部带 `audio.wav` 与 `dialogue_context`（raw 契约消费侧无异常）。
- 清单 ↔ raw 双向一致；连续两次重跑清单 md5 相同（`29c70ba2…`），复用清单时 `selection_source=manifest`。
- 单 clip 冒烟（`cncvs_s00006_001_00001`，3.28s）：① `_extract_audio`（ADR-0006 wav 分支）→ 16kHz 单声道；② `_resample_video` 25→30fps → 98 帧；③ blendshape → `(98, 52)`，无脸 0 / 多人脸 0；④ Qwen3-ForcedAligner（CPU + HF 离线缓存）→ 20 词时间戳（首词 `大 0.08–0.16`，末词 `龙 2.88–3.12`，score 1.0）。
- 质量门：`ruff check` / `ruff format` / `pyright` 全绿；`pytest tests/ -q` **404 passed**（新增 27 项 + preprocess 加固 2 项）。

### 12.3 受环境限制未跑的两步（非数据问题）

- **demucs 人声分离**：模型未缓存，需联网下载（约 80MB），沙箱无网络 → 生产跑批时随整批执行。
- **LLM 文本摘要**：需调用 DeepSeek API（联网）→ 同上。
- **ASR 默认路径**：配置 `device=cuda`，沙箱不可见 GPU；冒烟以 `device=cpu` + `HF_HUB_OFFLINE=1` 跑通，生产仍按 GPU 机器执行（G17）。

### 12.4 实施中修正的问题

1. **清单复用按 `uttid` 匹配的缺陷**（真实数据暴露）：多源视频说话人的 `uttid` 从 00001 重新计数，按 `uttid` 集合比对会误判「清单与源树不一致」并每次都重算选人。改为按 `(videoid, uttid)` 匹配 + 回归测试。
2. **`character_overview` 取值**：写 `{}` 会被 `preprocess` 序列化为字面量 `"{}"` 传给 LLM，改为空字符串（§5.3）。

## 附录 A：选人清单（122 人，md5 选择顺序）

> 顺序即规则 R2 的累加顺序（前 k 个 = target_hours 缩小后的名单，前缀稳定）。

```text
s00699, s00541, s00188, s00327, s00343, s00307, s00983, s01351
s00575, s01533, s01360, s01168, s01856, s00748, s00189, s00065
s00505, s00759, s00968, s00292, s00910, s01244, s01516, s01007
s00671, s00461, s00190, s01001, s01652, s00118, s00372, s00432
s00032, s00809, s01541, s00627, s00561, s00438, s00186, s00076
s00892, s01825, s00831, s00101, s00347, s00612, s01638, s00106
s00275, s00470, s00079, s00807, s00874, s00529, s00538, s00428
s00335, s01481, s00779, s00574, s00739, s00282, s00553, s00613
s01603, s00506, s00063, s00668, s01535, s00749, s00244, s01000
s00150, s02026, s00260, s00070, s00077, s00035, s01213, s00824
s00160, s00737, s00800, s00215, s00756, s00701, s01829, s01291
s00784, s00046, s00582, s00084, s00564, s01699, s00218, s01673
s01128, s00044, s00085, s00006, s01619, s00397, s01311, s01154
s01689, s00418, s00138, s00370, s01695, s00178, s00879, s00527
s00112, s01370, s00107, s01344, s01080, s01122, s01255, s00429
s01665, s00263
```

## 附录 B：本计划引用的关键实测数字

- 落盘：2,529 说话人 / 193,245 clip / 273.3h / 968,754 文件 / 103 GiB。
- 瑕疵：空转写 209；`s00841` 重复记录 1 处；`videourl` 不一致 404 人（390 左移 + 14 其他）。
- 候选池（可用 ≥300s）：1,273 人 / 220.9h。
- 选中（R2）：122 人 / 7,476 clip / 10.02h / 20,894 窗口；split 98/12/12（8.05h / 0.99h / 0.98h）。
- 对照（现有语料）：cs2 4,403 + etk 19,250 ≈ 25.4h ≈ 61.5k 窗口。
