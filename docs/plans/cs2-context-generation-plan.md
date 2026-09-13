# cs2_video 背景上下文生成计划（preprocess 生产前置）

> 状态：**v1.2（2026-09-11）** ｜ D1–D8b 全部已定；P0/P1、D8 置信度机制、**P3 家族级复核**均已落地；全量执行（P2 → P3 → P4/P5 → P6 → P7）待通知
> 依据：A/B 对照实验结论（[reports/cs2-context-ab-experiment.md](../reports/cs2-context-ab-experiment.md)）+ [preprocess-production-run-plan.md](preprocess-production-run-plan.md) §六.5
> 术语：本计划中的「背景上下文」= `context.json`（`current_line` + `dialogue_context` + `character_overview`），术语以 [CONTEXT.md](../../CONTEXT.md) 为准。

## 一、背景与目标

- `preprocess.py` 把 `context.json` 作为**可选输入**：读 `dialogue_context`（str）与 `character_overview`（嵌套对象 → `json.dumps`），交给 `text_summarize` 生成 `{emotion, traits, context}` 摘要（preprocess-plan §4.1/§4.3、G-P5）。**无需改动 `preprocess.py`。**
- `text_summarize.py` 当前只发送字符串 `content`，**无任何图片/vision 代码**；按用户决议**不修改已有脚本**，视觉能力放在新增脚本中。
- 后端已定：**`deepseek-flash`（DeepSeek-V4.1-Flash，2026-09-10 12:00 上线并降价）**。原生多模态、OpenAI 兼容（base64 / 外部 URL / Files API），图片仅在 `user` 消息、支持 JPEG/PNG/GIF/WebP；旧名 `deepseek-v4-flash`、`deepseek-v4-flash-vision-exp` 已下线但被临时路由到 V4.1-Flash。脚本把后端做成可配置接口，换模型只改 `configs/pipeline/default.yaml`。
- **图片计费口径已变（影响成本模型）**：图片先按 token 计费，进入模型前自动缩放（<≈544×544 的放大；更大的缩到约 1300×1300），**单图上限 1024 tokens**（旧 vision-exp 为 384）。`detail:"low"` 会先缩到 512×512 省 token，但会牺牲字幕/台标/表情细节。全量视觉仍 ≤约 50 万 tokens、绝对金额 ≤¥1（见 §六），**成本不是 A/B 取舍的主导因素**。
- CH-SIMS 导入时明确**不生成** `context.json`（ch-sims-import-plan C-9），raw 目录当前只有 `video.mp4` + `transcript.txt`。
- 生产跑批 §六.5 已把「cs2_video 背景上下文就绪」列为全量 preprocess 的**前置条件**。
- 本计划目标：为 cs2_video **61 家族 / 2,356 clip** 产出家族级来源档案；仅对**可确认为单一影视剧叙事**的家族产出 `context.json`，使 preprocess 的 LLM 摘要阶段拿到合格输入。

## 二、范围与量

| 项 | 数量 | 说明 |
|---|---|---|
| cs2_video 家族 | 61 | `video_0001`–`video_0060` + `video_xjzw` |
| cs2_video clip | 2,356 | 与生产跑批范围一致 |
| 第 1 层识别 | 61 家族 | 每家族 8 帧（双通道 4+4，D8），共 488 帧 |
| 家族级复核（P3） | 判定为 `medium`/`low` 的家族（12 家族实测 8 个，≈67%） | 候选投票 + 二选一 + **人工介入兜底**（§3.3），≈40 家族 × 2–3 次调用 |
| 第 2 层 `context.json` | 仅 `film_or_tv` 且复核通过（`high`/`resolved_by_vote`）的家族 | 实验样本 75% 影视剧、≈38.6 clip/家族 → 上限 ≈1,700 clip；扣除暂缓与待人工后实际预计 ≈1,100–1,500，以 P3 冻结清单为准 |
| `variety` 家族 | 只标类别 | 止步第 1 层，不产 `context.json`（D2/D6） |
| `short_drama` / 品牌多桥段家族 | 只标类别 | **新增暂缓**：止步第 1 层（D6，见 §3.1 与 §七） |
| `unknown` 家族 | 只标类别 | 止步第 1 层，进人工队列（D6） |
| 片段级选择性 B（P6） | ≈10%–15% 的第 2 层 clip | 低置信片段补 1 帧，≈150–240 帧 |
| 明确不做 | aqgy3/4/5、csbgs2、test* | 本轮 preprocess 已排除，不产上下文 |

## 三、总体架构

```text
61 家族
  │
  ├─[P2] 第 1 层 家族来源识别（视觉，双通道 4 帧 × 2/家族）
  │        └─→ family_classification.json + source_provenance/{family}.md
  │             ├─ film_or_tv 且 verified=high ────────────────┐
  │             ├─ film_or_tv 但 verified=medium/low ──┐       │
  │             ├─ variety     → deferred，止步第 1 层 │       │
  │             ├─ short_drama → deferred，止步第 1 层 │       │
  │             └─ unknown     → deferred，止步第 1 层 │       │
  │                                                    ▼       │
  ├─[P3] 家族级复核（D8b：候选投票 + 二选一 + 人工介入）        │
  │        ├─ resolved_by_vote ────────────────────────────────┤
  │        └─ needs_human → review_queue.json（阻塞第 2 层）    │
  │                                                            ▼
  ├─[P4/P5] 第 2 层 逐片段 context 生成（策略 A：文本，按家族摊销）
  │        ├─ 输入：family provenance + 当前台词 + ±2 邻居台词
  │        ├─ LLM：`deepseek-flash`（V4.1-Flash），JSON 模式、关闭 thinking
  │        └─→ data/raw/{clip_id}/context.json（D3 决定落盘）
  │
  ├─[P6] 片段级选择性 B（视觉，低置信片段补 1 帧）
  │        └─→ 修正 speaker / current_emotion，覆盖重写 context.json
  │
  └─[P7] QA + 人工复核 + 交付 preprocess 生产批
```

### 3.0 执行架构：生产用脚本，开发/试点用 subagent（回答 Q2）

- **生产（正式跑批）**：新增脚本按家族发起**无状态**视觉请求，每家族 1 次调用、4 帧；家族之间互不共享会话。图片不会在任一上下文中累积，天然规避「同会话逐帧看图」的上下文膨胀。结果落 `family_classification.json` + `source_provenance/*.md`。文本侧按家族组织请求，`source_provenance` 作为可缓存前缀。
- **开发/试点/人工抽检（含本次规划期）**：用**按家族拆分的 subagent**（一个 subagent 只识别一个家族，返回紧凑 JSON ≈300–500 tokens）；主 agent 只汇总 JSON，不接触图片。可并行 4–8 个家族，主线程上下文占用与家族数近似无关。
- **不要**用单个长会话逐张看 61×4 帧：图片与推理轨迹会线性累积，且串行慢。subagent 方案的额外开销是每家族重复一份 system prompt（远小于图片 token）。
- **边界**：生产跑批不依赖 Codex subagent（非确定性、难 checkpoint、按家族编排成本高），只依赖脚本；subagent 是开发期加速与主上下文保护手段。

### 3.1 第 1 层：家族来源识别（视觉）

- 抽帧：每家族 4 帧，按家族 clip 序列均匀取点（首/1-3/2-3/末），帧存 `data/context/cs2_video/frames/{family}/`。
- 识别内容：`category`（`film_or_tv` / `variety` / `short_drama` / `unknown`）、`source`、`cast`、证据、`confidence`、`multi_story`、`deferred`。
- 产出：
  - `family_classification.json`（机器读）；
  - `source_provenance/{family}.md`（人读，证据链）。
- **暂缓规则（D6）**：
  - `variety`（综艺/演讲/选秀）→ `deferred=true`，`defer_reason=variety`；
  - `short_drama` 或 `multi_story=true`（品牌级多桥段，如陈翔六点半）→ `deferred=true`，`defer_reason=brand_multi_story`；
  - `unknown` 或 `confidence=low` → `deferred=true`，`defer_reason=source_unidentified`。
  - 暂缓家族**仍产出 `source_provenance.md`**（能识别到品牌/节目名就记录），但**不产 `context.json`**，停在第一层。

### 3.2 第 2 层：逐片段 `context.json`（策略 A，文本）

- 仅处理 `category=film_or_tv && deferred=false` 的家族。
- 按家族组织请求：同一家族的 `source_provenance` + 卡司作为**可缓存前缀**（DeepSeek context caching），每个 clip 只追加「当前台词 + ±2 邻居」。
- 一次调用同时产出：
  - `current_line`：直接取 `transcript.txt`（脚本填入，不交给 LLM 改写）；
  - `dialogue_context`：±2 句，带说话人标签（LLM 用卡司推断）；
  - `character_overview`：当前说话人的 `name` / `traits` / `current_emotion`。
- 额外产出内部元数据（不写入 `context.json`，写 QA 侧车文件）：`speaker_candidates`、`confidence`、`needs_frame`。
- 置信度策略：家族 `confidence=high` 走常规门控；`confidence=medium` 的家族**默认所有 clip 走选择性 B**；`confidence=low` 已 deferred。
- 幂等：`context.json` 已存在且非空 → 跳过；`--force` 覆盖；按家族/片段 checkpoint。

### 3.3 家族级复核（D8b：候选投票 + 二选一 + 人工介入）

第 1 层判定为 `medium`/`low` 的家族，**必须在生成 `context.json` 之前**复核，避免用错误来源污染第 2 层。顺序上这是第 2 层的**前置门**（见 §五 P3）。

- **候选清单**：合并两个通道的 `source` 与 `candidates`（去重、去掉 `unknown`），得到 2–4 个候选。
- **补帧投票**：再取第三组帧（与两个通道都不同），把候选**枚举进提示词**，要求模型只在这些候选里选（约束式选择，避免引入新的错误项）。默认投 2 轮取多数。
- **二选一**：候选恰好 2 个时，直接呈现双方的 `cast_on_screen` 证据做强制选择。
- **人工介入（必要兜底）**：以下任一情况**不得自动定论**，写入 `review_queue.json` 并**阻塞该家族第 2 层**：
  1. 投票无多数；
  2. 投票结果与两个通道都不同；
  3. 候选清单为空，或全部候选都不是具体来源；
  4. 复核后判定仍为 `low`。
- **产出**：家族记录新增 `review_status`（`not_required` / `resolved_by_vote` / `needs_human`）与 `review_evidence`（票数、每票来源、补帧清单）。
- **成本**：每需复核家族 2–3 次调用 ≈ ¥0.07；按 12 家族实测 8 个需复核（≈67%）估算，61 家族 <¥4。
- **Gate**：`needs_human` 家族在人工确认前**不进入第 2 层**；`high` 与 `resolved_by_vote` 才解锁。

### 3.4 片段级选择性 B：低置信补帧（视觉）

> 与 §3.3 的**家族级**复核不同：这里处理的是「来源已确认，但某个片段说不清是谁在说/什么情绪」。

- 触发规则（可配置）：
  1. `speaker_candidates` > 1 且无称呼/关系消歧；
  2. LLM 自评 `confidence` < 0.7；
  3. 家族级 A 说话人错误率 > 10%（`multi_story` 家族默认命中）；
  4. 高情绪片段（哭泣/争吵/临终/强感叹）；
  5. 家族来源为 `resolved_by_vote` 且复核后仍为 `medium`（§3.3）。
- 每命中片段抽 1 帧（片段中点），视觉后端给出「说话人性别/身份线索 + 当前情绪」，脚本据此重写 `character_overview` 与 `dialogue_context` 标签。
- 预算上限：默认不超过第 2 层 clip 的 15%；超限的片段标记 `needs_human_review`，不静默降级。
- 成本注：V4.1-Flash 单图 ≤1024 tokens，补帧的边际成本可忽略（§六），因此**准确性优先于省帧**。

### 3.5 QA 与人工复核

- 自动 QA 门槛（全部硬校验，失败即 `status=error`）：
  - 三字段齐全、`character_overview` 为嵌套对象、子字段仅 `name/traits/current_emotion`、类型正确；
  - `current_line` 与 `transcript.txt` 完全一致；
  - `name` ∈ 家族卡司白名单，否则必须为 `unknown`；
  - `dialogue_context` 含说话人标签且不引用未出现的角色；
  - JSON 可被 `preprocess.py` 读取（dry-run 校验）。
- 分层抽检：100% 低置信 + 10% 随机 + 每个 `film_or_tv` 家族至少 1 个 clip 人工看。
- 家族级人工介入见 §3.3（`needs_human` 队列）；片段级全量人工复核不属本任务，另立任务，本计划只产出 `review_queue.json`。

## 四、数据契约

### 4.1 `context.json`（写入 `data/raw/{clip_id}/`，preprocess-plan §4.1）

```json
{
  "current_line": "角色正在说的台词",
  "dialogue_context": "前后2-3句对白，带说话人标签",
  "character_overview": {
    "name": "角色名",
    "traits": ["标签1", "标签2"],
    "current_emotion": "完整当前情感描述"
  }
}
```

### 4.2 `family_classification.json`（新增，家族级）

```json
{
  "video_0001": {
    "category": "film_or_tv",
    "source": "电影《李茶的姑妈》（2018，开心麻花）",
    "confidence": "high",
    "multi_story": false,
    "deferred": false,
    "defer_reason": null,
    "cast": ["黄沧海", "李茶", "莫妮卡", "王安迪", "露露", "梁杰瑞"],
    "provenance": "source_provenance/video_0001.md",
    "n_clips": 35
  },
  "video_0057": {
    "category": "short_drama",
    "source": "陈翔六点半（品牌级网络短剧）",
    "confidence": "high",
    "multi_story": true,
    "deferred": true,
    "defer_reason": "brand_multi_story",
    "cast": ["陈翔", "蘑菇头", "王阿姨"],
    "provenance": "source_provenance/video_0057.md",
    "n_clips": 25
  }
}
```

### 4.3 侧车文件（不进入 preprocess 契约）

- `data/context/cs2_video/vision_observations.json`：每帧观察记录（家族/片段/时间点/画面描述/后端/时间戳），供复现与审计。
- `data/context/cs2_video/qa_report.json`：逐 clip 校验结果与置信度。
- `data/context/cs2_video/review_queue.json`：人工复核队列。

## 五、分阶段执行（每阶段有 gate，未过不进入下一阶段）

| 阶段 | 内容 | 量 | 产出 | Gate |
|---|---|---|---|---|
| P0 ✅ 09-10 | 脚本/配置/单测 + 零 API dry-run | — | `src/data/context_generate.py` | ✅ ruff / pyright / 单测 |
| P1 ✅ 09-10~11 | 第 1 层 pilot（12 家族）+ 人工复核 | 48 帧 | classification + provenance | ⚠️ 未达标 10/12 → 触发 D8（§十二） |
| P2 ✅ 09-11 | 第 1 层全量（双通道 D8） | 61 家族 / 488 帧 | classification + `verified_confidence` + `usage_layer1.json` | ✅ 61/61、0 失败（§12.9） |
| **P3 ✅ 09-11** | **家族级复核（D8b）**：`medium`/`low` → 候选投票 + 二选一 + **人工介入** | 25 家族 / 67 次调用 | `review_queue.json` + 家族清单 | ⚠️ 12 家族未定案 → 待人工（§12.9）；36 家族已解锁第 2 层 |
| P4 | 第 2 层 pilot（每确认家族 3 clip） | ≈144 clip | context.json | schema 100% + 人工抽检 ≥ 90% |
| P5 | 第 2 层全量 | ≈1,666 clip（48 家族） | 全量 context.json | QA 通过率 + 成本对账（含 `usage_layer2.json`） |
| P6 | 片段级选择性 B（§3.4） | ≈150–240 帧 | 修正后的 context.json | 补帧后错误率下降 |
| P7 | QA + 人工复核 + 交付 | — | qa/review + preprocess 可读 | 生产跑批 §六.5 关闭 |

> **顺序变更（2026-09-11）**：原计划是「先生成 `context.json`，再做复核」。现改为**第 1 层第一轮之后就复核**（P2 → P3 → P4）。理由：家族级只有 61 个决策单元、复核便宜（≈¥0.07/家族），而第 2 层是 1,200+ 个片段；先冻结来源再生成，可避免用错误卡司批量污染 `context.json`。

## 六、成本模型（`deepseek-flash` / V4.1-Flash，2026-09-10 价格）

> 单价单位：元 / 百万 tokens；来源：官方「模型 & 价格」页（2026-09-10 12:00 生效）。峰段 = 北京时间周一至周五 9:00–12:00、14:00–18:00；**其余为空闲段**（含夜间与周末），空闲价 = 峰段价的一半。
> 图片按 token 计费，单图上限 1024 tokens（旧 vision-exp 为 384）。下表为数量级估算；执行前以官方计算器 + 脚本 `--dry-run --estimate` 读回 `usage` 实测为准。

deepseek-flash 单价（空闲 / 峰段）：输入缓存命中 **0.02 / 0.04**；输入缓存未命中 **1 / 2**；输出 **4 / 8**。

| 项 | 量 | 估算 | 空闲段 | 峰段 |
|---|---|---|---|---|
| 第 1 层视觉 | 244 帧 × ≤1024 | ≤0.25M input tok | ≤¥0.25 | ≤¥0.50 |
| 选择性 B 视觉 | ≤240 帧 × ≤1024 | ≤0.25M input tok | ≤¥0.25 | ≤¥0.49 |
| 第 2 层文本输入（缓存未命中） | ≈1,400 × ≈0.5k | ≈0.70M tok | ≈¥0.70 | ≈¥1.40 |
| 第 2 层文本输入（家族前缀缓存命中） | ≈1,400 × ≈2k | ≈2.80M tok | ≈¥0.06 | ≈¥0.11 |
| 第 2 层文本输出 | ≈1,400 × ≈300 | ≈0.42M tok | ≈¥1.68 | ≈¥3.36 |
| **合计** | — | — | **≈¥3** | **≈¥6** |

- 结论：**成本仍非主导因素**，全量约 ¥3–6（每家族两次 12:00/谷段窗口即可再减半量级）。实验期「B 比 A 多 10.6× 图片 / +180 万 vision tokens」的**相对**倍数仍成立，但绝对金额可忽略；选择依据是产出质量、QA 人力与可复现性。
- 关键杠杆：① **谷段执行**——批量排到夜间/周末，空闲价即峰段一半；② **context caching**——家族 provenance 作稳定前缀，缓存命中输入仅 ¥0.02/M（比未命中便宜 50×），且 V4.1 的 KV cache 比上代小 4×，命中率更高。
- 注意事项：V4.1-Flash **默认开启 thinking（effort=high）**，思维链按输出 token 计费（¥4/¥8）。第 2 层结构化抽取已显式关闭；**第 1 层按 D7 开启**，因此第 1 层的开销重心是 thinking 输出 token（P1 实测单家族可达 1 万+ tokens），上表「第 1 层视觉」一行为低估，实际以「输出 token」计价、量级仍在数元。
- 执行前先跑 `--dry-run --estimate`：按 pilot 实测的 input/output token 均值 × 全量 clip 数，给出「空闲段/峰段」两列估算，超预算即停。

## 七、风险与缓解

| 风险 | 缓解 |
|---|---|
| 视觉识别错来源/卡司 | 每家族 4 帧 + provenance 证据链 + pilot 人工抽检；置信度低于阈值 → deferred 或升级到更多帧 |
| 文本推断说话人错误（实验已复现 1/9） | 选择性 B 补帧；家族级错误率监控；`name=unknown` 不硬猜 |
| **短剧/品牌多桥段家族摊销失效**（陈翔六点半） | **D6 暂缓**：`short_drama`/`multi_story` 止步第 1 层，不产 `context.json`；保留 provenance 供后续复用 |
| 综艺/演讲类无稳定角色 | 已按 D2 止步第 1 层 |
| 来源无法确认 | `unknown` 止步第 1 层并进人工队列，不强行生成 |
| 幻觉人名 | `name` 必须来自家族卡司白名单，否则写 `unknown` 并进人工队列 |
| API 限流/涨价 | 限速 + 指数退避 + checkpoint + dry-run 预算门 |
| 人工复核瓶颈 | 分层抽检 + 风险排序队列；全量复核另立任务 |

### 7.1 短剧来源识别难度评估（回答 Q3）

- **品牌级识别：易–中。** 陈翔六点半有固定片头/logo 与固定班底，`source` 可识别（用户已确认）。
- **逐片段剧情/角色识别：难。** 该家族是**自包含桥段的合集**（`video_0057` 的 25 个 clip 分属互不相关的短剧），角色随桥段更换，不存在可摊销的「本剧剧情 + 本剧卡司」；A/B 实验在 `video_0057_0025` 上**两种策略都未能命名**一次性配角（收账男子），策略 A 的家族摊销前提失效。
- **结论：短剧/品牌多桥段家族暂缓（D6）。** 识别投入换来的是「品牌」而非可用的 `character_overview`，性价比低。若后续确有下游需求，再单独立项走「逐片段视觉 + 单集资料检索」策略，不混入本轮。

## 八、与现有计划/代码的关系

- **不改** `preprocess.py` / `text_summarize.py`：`context.json` 已是既有输入契约；`text_summarize.py` 无图片代码，视觉能力放新模块。
- **已新增（P0 落地）**：`src/data/context_generate.py`（子命令 `scan` / `classify` / `generate` / `validate`；家族扫描、抽帧、第 1 层视觉识别、第 2 层摊销生成、D6 暂缓、契约校验、幂等、dry-run）+ `configs/pipeline/default.yaml` 的 `context_generate:` 节。
- **已更新**：`preprocess-production-run-plan.md` §六.5（暂缓范围说明）；`docs/README.md` 索引；`.codex/rules/implementation-status.md` 文件清单。批次农场脚本落地时需把 `context.json` 一起硬链接（待办）。
- 测试：`tests/test_context_generate.py`（41 项：mock 后端 + schema + 幂等 + 增量落盘 + 逐项失败隔离 + dry-run 零副作用 + deferred 跳过；真实 ffmpeg 抽帧；后端请求构造（thinking 开关 / temperature 抑制）；空 content 提升与上限；重试与 thinking 回退；限流；CLI 子进程）。
- `configs/pipeline/default.yaml` 的 `text_summarize.model` 已随 D1 改名 `deepseek-v4-flash` → `deepseek-flash`（旧名仍被路由，改名是为不依赖废弃别名）。

## 九、决策表（D1–D7）

| # | 决策 | 结论/推荐 | 状态 |
|---|---|---|---|
| D1 | 视觉/文本后端 | **已定**：`deepseek-flash`（V4.1-Flash，2026-09-10 上线）；新增独立脚本、不改 `text_summarize.py`；旧名 `deepseek-v4-flash`/`-vision-exp` 已被路由 | ✅ |
| D2 | 范围 & 综艺 | 仅未 deferred 的 `film_or_tv` 产 `context.json`；综艺只标类别 | ✅ |
| D3 | `context.json` 落盘位置 | 直接写 `data/raw/{clip_id}/context.json` | ✅ |
| D4 | 人工复核深度 | LLM 初稿 + 自动 QA + 分层抽检，全量复核另立任务 | ✅ |
| D5 | 执行时序 | 确认后先实现脚本+单测+零 API dry-run；降价通知后再跑全量 | ✅ |
| D6 | 暂缓策略 | 综艺 / 短剧品牌多桥段 / `unknown` 均止步第 1 层；仍留 provenance | ✅ 已确认 |
| D7 | thinking & 图片 detail | 第 1 层 `thinking=enabled`（effort 由 high 降为 **low**，2026-09-11）；第 2 层 `thinking=disabled`；`detail=original` | ✅ 用户决议 |
| D8 | 置信度机制 | **已实现**：脚本用 `cast_on_screen`/`candidates` 算 `verified_confidence` + 双通道一致性（换帧再判）+ 冲突降级 + `usage` 落盘；实测 `high` 精确率 3/3，不一致命中全部已知错判（见 §12.7） | ✅ |
| D8b | 不一致时的处置 | **已定（2026-09-11）**：降为 `medium`，家族进入 **P3 家族级复核**（候选投票 + 二选一 + **人工介入兜底**）；`needs_human` 阻塞第 2 层 | ✅ |
| D9 | 识别是否引入「联网搜索的 Agent」 | **已验证（5/5 命中，对照脚本 0/5）**：provider 内置搜索在 DeepSeek 下不可用，改走 A′ 独立检索脚本（`scripts/web_search.py` + 窄 allow 规则）。建议作为「候选冲突/证据不足」时的检索验证步骤并入主流程 | ✅ 可行（待并入） |
| D10 | 低质剧目（青春校园恋爱类）处置 | **提案**：不以风评淘汰；改用可测指标（Blendshape 动态方差 + 嘴型-音频一致性）筛选，并先产出候选清单交人工把关 | ⏳ 待确认 |

## 十、交付物清单

- 计划：本文件（转正式后更新状态与决议）。
- 代码：`src/data/context_generate.py` + 配置 `configs/pipeline/default.yaml` 的 `context_generate:` 节（已落地）。
- 测试：`tests/test_context_generate.py`。
- 数据产物：`family_classification.json`、`source_provenance/*.md`、`usage_layer1/2.json`、`qa_report.json`（已实现）；`review_queue.json`（P3 待实现）、`vision_observations.json`、片段级选择性 B 编排（P6 待实现）。
- 文档更新：`preprocess-production-run-plan.md`、`docs/README.md`。

## 十一、决议记录与待办

- ✅ **D6 已确认（2026-09-09）**：短剧品牌多桥段 / 综艺 / `unknown` 均止步第 1 层，**保留 `source_provenance.md`，不产 `context.json`**。
- ✅ **实验报告已归档**：`docs/reports/cs2-context-ab-experiment.md`（并在 `docs/README.md` 索引）。
- ✅ **后端已定（2026-09-10）**：`deepseek-flash`（V4.1-Flash，原生多模态、单图 ≤1024 tok、已降价）。旧 vision-exp 下线但被路由，无需改已有脚本。
- ✅ **D7 已定（2026-09-10）**：第 1 层开启 reasoning（effort=high）；第 2 层关闭 thinking；图片 `detail=original`。
- ✅ **P0 已落地（2026-09-10）**：`src/data/context_generate.py` + `context_generate:` 配置 + 41 项单测；`ruff`/`pyright`/`pytest`（330 项）全绿；对真实 `data/raw` 跑通零 API dry-run（61 家族 / 2,356 片段，抽帧下标与暂缓跳过符合预期），未写 `data/raw`。ffmpeg 抽帧、后端请求构造、重试/回退、限流、CLI 均已纳入测试。
- ⏳ **下一步**：实现 P3 家族级复核（候选投票 + 二选一 + `review_queue.json` 人工介入），再跑 P2 全量（61 家族）→ P3 → P4/P5 `generate` → P6 片段级选择性 B → P7 QA；建议排空闲段（半价）。

## 十二、P1 试点结果与人工复核（2026-09-10 ~ 09-11）

> ⚠️ 人工复核（用户逐片段看画面）推翻了本轮的部分自动判定，也推翻了一处**历史实验结论**，详见下。

### 12.1 复核结论

| 家族 | 机器判定 | 人工复核 | 结果 |
|---|---|---|---|
| `0001` | 电影《李茶的姑妈》 | 一致 | ✅ |
| `0010` | 电视剧《小欢喜》 | 一致（台词含方一凡/磊儿） | ✅ |
| `0020` | 电影《狗十三》 | 一致（台词含物理/天文小组） | ✅ |
| `0027` | 首轮：电影《活着》→ 改提示词后：电视剧《福贵》→ 再修后：电影《活着》 | **电影《活着》（1994，张艺谋，葛优/巩俐）** | ✅（但过程见 §12.2） |
| `0030` | 电视剧《白鹿原》→ 再修后：电视剧《山海情》 | **电影《百鸟朝凤》（陶泽如/焦三爷）** | ❌ |
| `0040` | 电影《中国合伙人》 | 一致 | ✅ |
| `0045` | 《超级演说家》（variety） | 一致 | ✅ |
| `0050` | 《家有儿女》 | 一致（宋丹丹） | ✅ |
| `0054` | 《演技派》（variety） | 一致 | ✅ |
| `0057` | 陈翔六点半（short_drama） | 一致 | ✅ |
| `0060` | 《一起同过窗》→ 再修后：`unknown` | **电影《致我们终将逝去的青春》（郑凯/许开阳、江疏影/阮莞）** | ❌（第二次为「诚实弃权」，未污染第 2 层） |
| `xjzw` | 《新喜剧之王》 | 一致 | ✅ |

- 严格正确率 **10/12（83%）**：`0030`、`0060` 未识别正确；`0060` 的第二次运行给出 `unknown`（deferred），属安全失败。
- **P1 质量门（≥10/12 正确）在「人工眼睛为准」的口径下并未通过**——首轮自动判定只有 9/12 正确；把 `0027` 修正后为 10/12，但仍有 `0030` 明确错误。

### 12.2 两个必须记录的教训

1. **历史实验报告（A/B 实验）对 `0027` 的结论是错的。** 归档报告 [cs2-context-ab-experiment.md](../reports/cs2-context-ab-experiment.md) 判为「电视剧《福贵》（2005）」并声称「画面无葛优/巩俐、4:3 电视剧制式」。人工复核证明它就是 1994 电影《活着》：`0027_0005` 为葛优、`0027_0021` 为巩俐，画幅 1920×1040。**原因是 4 帧/家族的采样恰好避开了决定性画面**，而报告把「这 4 帧里没看到」当成了「不存在」。
2. **由此我给第 1 层加的错误提示词，反而把本来正确的答案改错了。** 机器首轮判《活着》是对的；我把「不得默认最知名的改编版本」并把《活着》/《福贵》当反例写进提示词后，`0027` 被改判成《福贵》。**不得把尚未人工确认的结论固化成提示词约束**。现已删除该反例，改为「以画面上实际出现的演员为准」。

### 12.3 已修复

- 提示词去偏：删除《活着》/《福贵》反例与「不得默认最知名改编」；改为要求 `cast_on_screen`（演员名+帧号+可辨认特征）与 `candidates`（备选+排除依据），并明确 `high` 需「≥2 名卡司对上 ≥2 帧 + 能排除主要备选」。
- `reasoning_effort`：`high` → `low`（用户指出 high 导致思维链过长）。实测 **low 仍可能占满 8192**，因此保留「content 为空 → 自动翻倍重试（上限 65536）」。
- 去偏后重跑三例：`0027` ✅ 恢复为《活着》；`0030` 变为《山海情》（仍错）；`0060` 变为 `unknown`（弃权）。

### 12.4 置信度机制失效（本次核心结论）

- **自评置信度没有区分力**：12/12 全部自评 `high`，包括全部错判。
- **答案不稳定即信号**：同一家族在提示词微调下 answer 漂移（`0027` 活着→福贵→活着；`0030` 白鹿原→山海情；`0060` 一起同过窗→unknown）。**这种不稳定性可以自动检测**，是最便宜、最可靠的降级信号。
- 因此 D4 的「低置信 → 补帧/人工」不能建立在模型自评上，需要见 §12.5 的机制（待 D8 确认后实现）。

### 12.5 D8 提案：三层置信度机制（脚本判定，不采信模型自评）

1. **结构化证据取代标量自评**：脚本用 `cast_on_screen` / `candidates` 计算 `verified_confidence`：
   - `high`：≥2 名卡司在 ≥2 帧上被人脸对上，且主要备选都写出了排除依据；
   - `medium`：只满足部分条件（如仅 1 帧可对上，或有备选未排除）；
   - `low`：`cast_on_screen` 少于 2 条 / 缺失，或 `category=unknown`。
2. **双通道一致性（self-consistency）**：对同一家族用**另一组帧**（例如另取 4 帧）独立再判一次；两次 `source` 一致 → 保留等级，不一致 → **强制 `low`**。本次三处漂移会被这一条直接捕获。
3. **冲突降级**：`cast_on_screen` 与 chosen 卡司无交集、`candidates` 有项但 `why_not` 为空、两次判定不一致 → 降级并进 P5 复核/人工队列。
4. **成本**：第 1 层单家族约 ¥0.04（P1 实测：12 家族 + 多次重跑合计 ¥0.45，空闲段计价）。双通道翻倍仍在 ¥0.1/家族量级，61 家族 <¥10。

### 12.6 成本实测

- P1 全部调用（含多次重跑）**¥0.45**（空闲时段计价）。第 1 层开销重心是 thinking 输出 token，不是图片 token。
- `usage` 仍未落盘；D8 落地时一并补 `usage` 记录，供全量对账。

### 12.7 D8 落地后的重测（2026-09-11，双通道 + `usage` 落盘）

已实现：脚本判定置信度（`verified_confidence`）、双通道一致性（换一组帧独立再判）、冲突降级、`usage_layer1.json` / `usage_layer2.json`。

12 家族重测（`--force`，24 次调用）：

| 家族 | 判定来源 | 自评 | **判定** | 双通道一致 | 生产决策 |
|---|---|---|---|---|---|
| `0001` | 电影《李茶的姑妈》 | medium | low | ❌（另一通道：屌丝男士） | 止步 |
| `0010` | 电视剧《小欢喜》 | high | **high** | ✅ | 进入第 2 层 |
| `0020` | 电影《狗十三》 | medium | low | ❌（另一通道：你好，旧时光） | 止步 |
| `0027` | 电视剧《福贵》 | medium | low | ❌（另一通道：**电影《活着》**） | 止步 |
| `0030` | 电视剧《平凡的世界》 | high | low | ❌（另一通道：**《百鸟朝凤》**） | 止步 |
| `0040` | 中国合伙人 | medium | low | ❌（另一通道：被光抓走的人） | 止步 |
| `0045` | 《超级演说家》（variety） | high | **high** | ✅ | 止步（category=variety） |
| `0050` | 家有儿女 | high | **high** | ✅ | 进入第 2 层 |
| `0054` | 《演技派》（variety） | high | **high** | ✅ | 止步（category=variety） |
| `0057` | 陈翔六点半（short_drama） | medium | low | ✅ | 止步（short_drama） |
| `0060` | unknown | low | low | ❌（另一通道：**致我们终将逝去的青春**） | 止步 |
| `xjzw` | 新喜剧之王 | high | **high** | ✅ | 进入第 2 层 |

**结论**：

1. **`high` 的精确率 3/3**：判为 `high` 的三个 `film_or_tv` 家族（`0010`/`0050`/`xjzw`）人工复核全部正确；两个 variety 也正确。**脚本判定置信度区分力成立**（对比：模型自评 12 个里给 6 个 `high`，其中 `0030` 是错的）。
2. **双通道不一致恰好命中全部 3 个人工确认的错误家族**（`0027`/`0030`/`0060`），且**这三个家族的正确答案都出现在另一通道里**（`活着`/`百鸟朝凤`/`致青春`）。说明「不一致」是可靠的不确定性信号，且答案往往已在候选中——P5 的视觉复核有明确抓手。
3. **代价是召回大幅下降**：12 家族里只有 3 个 `film_or_tv` 进入第 2 层，其余因通道不一致被降级。`0001`/`0020`/`0040` 的判定来源其实是对的，也一并被降级。
4. **成本**：24 次调用，输入 79,692 tokens（缓存命中 27,003 / 未命中 52,689）、输出 89,694 tokens，合计 169,386 tokens ≈ **¥0.41**（空闲段，输出占 ¥0.36）。折合 **≈¥0.034/家族**，第 1 层全量 61 家族 ≈ **¥2**。`usage` 已落盘，成本模型得到实测支持。

**D8b 已定（2026-09-11）：`medium` + P3 家族级复核。**

- 双通道不一致 → `verified_confidence=medium` + `review_status=pending`，**不再直接降 `low`/暂缓**；家族进入 §3.3 的候选投票 + 二选一 + **人工介入**。
- 复核通过前 `generate` 直接跳过该家族（`review_status in (pending, needs_human)`），因此不会用未确认的来源生成 `context.json`。
- 本轮 12 家族中 8 个会进入 P3（`0001`/`0020`/`0027`/`0030`/`0040`/`0060` 及两个 variety 之外的判定），其中 `0001`/`0020`/`0040` 的来源实际正确、有望靠投票救回。
- ~~**尚未实现**：P3 本身~~ → ✅ 已实现，验证见 §12.8。

### 12.8 P3 家族级复核落地与真实验证（2026-09-11）

已实现 `review` 子命令（`src/data/context_generate.py`）：

- **候选清单**：合并两个通道的 `source` 与 `candidates`（去重、剔除 unknown）；
- **补帧投票**：第三组帧（偏移取样，与主通道/第二通道都不同），候选**枚举进提示词**做约束式选择，默认 2 轮多数决；候选恰为 2 个时即为「二选一」；
- **人工介入**：无多数 / 与两通道都不同 / 候选为空 / 复核异常 → 写入 `review_queue.json` 且 `review_status=needs_human`，**阻塞第 2 层**；
- `review_status` 取值 `not_required`（verified=high）/ `resolved_by_vote` / `needs_human`；旧记录缺该字段时按 `verified_confidence` 保守推断。

**真实验证（挑最难的 3 个家族）**：

| 家族 | 复核前状态 | P3 结果 |
|---|---|---|
| `0030` | medium（通道 A：平凡的世界 / 通道 B：**百鸟朝凤**） | ✅ **resolved_by_vote → 电影《百鸟朝凤》**（2 票一致，与人工复核结论相同） |
| `0060` | medium（6 个候选，含正确的「致青春」） | ⚠️ 转人工：两票分投「青春派」「致青春」→ 无多数 → `needs_human` |
| `0027` | high（两通道**一致**判《福贵》，实为《活着》） | ❌ **未被 P3 覆盖**（`not_required`） |

**顺带修掉的健壮性问题**：

- `finish_reason=length` 但 content 非空（JSON 写一半）此前不会重试 → 现按「输出未完成」处理；
- JSON 解析失败 → 提升 `max_tokens` 重试一次（`_complete_json`）；
- 输出未完成的提升由「单次」改为「最多 3 次循环」直到 `max_output_tokens_ceiling`；
- `review.max_tokens` 2048 → 8192（2048 时复核频繁因 thinking 截断失败）；
- 来源未辨但候选非空的家族改为进 P3，而不是直接暂缓。

**已知局限（诚实记录）**：

1. **双通道一致 ≠ 正确**。`0027` 两轮都判《福贵》，agreement=True → `high` → 跳过 P3。**自洽性只能发现「不稳定」，发现不了「稳定地错」**——这类错误只能靠人工抽检或第 6 层片段级视觉复核兜底。
2. 投票也可能不收敛（`0060` 1:1）。此时人工介入是唯一出路，这正是 D8b 保留人工兜底的原因。

### 12.9 P2/P3 全量执行结果（2026-09-11）

**P2（第 1 层全量）**：61/61 家族、0 失败。

- 49 个新家族跑了 97 次调用（其中 1 个家族片段数不足、无双通道）。
- 判定分布：`verified_confidence` high 27 / medium 29 / low 5；`category` film_or_tv 48 / variety 10 / short_drama 3。
- 成本：808,356 tokens（输入 319,449：缓存命中 106,492 / 未命中 212,957；输出 488,907）≈ **¥2.2**（空闲段）。**输出仍占 ~90% 开销**。
- `thinking` 截断很常见：本轮出现多次「输出未完成 → 提升额度重试」，最多升到 32768。基础 8192 偏小，后续可考虑直接给 16384。

**P3（家族级复核）**：25 个 pending 家族、67 次调用（394,192 tokens ≈ ¥1.1）。

- **13 个 `resolved_by_vote`**（多数决通过，含 `0005`/`0006`/`0013`/`0015`/`0016`/`0024`/`0026`/`0028`/`0030`/`0036`/`0037`/`0039`/`0058`）。
- **12 个 `needs_human`**：`0003`（孔雀 vs 归来）、`0008`（余欢水 vs 烈日灼心）、`0009`（锦绣未央 vs 独孤天下）、`0011`（甄嬛传两种写法）、`0014`（动物世界两种写法）、`0017`（投票出「无问西东」）、`0022`（地久天长 vs 隐秘的角落）、`0023`（一票无效）、`0031`（神话 vs 大秦帝国）、`0038`、`0047`、`0055`。
  - 其中 **4 例是「同一作品的不同写法」**（`0011`/`0014` 等），说明平票判定可以放宽为「归一化后相同即算多数」，能省掉一批无谓的人工。
- **最终可用清单**：36 家族 / **1,226 片段**可进入第 2 层；12 家族 / 440 片段待人工；13 家族 / 690 片段（variety + short_drama）按 D6 止步。

**执行中修掉的一个真实事故**：`run_review` 原先只把 `not_required` 视为终止状态，导致 `resolved_by_human` 的家族被重新投票覆盖——`0027` 一度被 P3 改回《福贵》。已修复（`resolved_by_human` 视为终止）并补了回归测试；12 个人工结论已用 `human_review.json` 重新应用。

**清单数据**：人工结论留档在 `data/context/cs2_video/human_review.json`；待人工队列在 `review_queue.json`。

### 12.10 人工定案 12 家族 + 关键统计（2026-09-12）

用户逐帧鉴定完 `review_queue.json` 的全部 12 个待人工家族（`0003` 唐山大地震 / `0008` 烈日灼心 / `0009` 东宫 / `0011` 甄嬛传 / `0014` 动物世界 / `0017` 无问西东 / `0022` 解忧杂货店 / `0023` 超时空同居 / `0031` 花木兰(2009) / `0038` 我只喜欢你 / `0047` 保持沉默 / `0055` 匆匆那年(2014 剧版)），已全部落库为 `resolved_by_human`，人工队列清空。

**最终清单**：**48 家族 / 1,666 片段**可进入第 2 层；13 家族 / 690 片段（综艺 10 + 短剧 3）按 D6 止步。

**关键统计（决定下一步技术路线）**：

| 指标 | 数值 |
|---|---|
| 人工定案家族总数 | 21（9 来自 P1 + 12 来自 P3） |
| **真值出现在 P3 候选清单中的比例** | **6/12（50%）** |
| 真值不在候选清单中的 | 6/12（`0003`/`0009`/`0022`/`0023`/`0031`/`0038`） |

→ 也就是说：**半数错判的正确答案从未进入模型的候选空间**，投票/自洽性在这类家族上无能为力。这些并非「看错画面」，而是「认不出演员/作品」的**知识检索失败**（如 `0003` 画面是张静初/陈瑾，模型却给《孔雀》《归来》；`0009` 给《锦绣未央》《独孤皇后》而非《东宫》）。这为「引入联网搜索的 Agent 做识别」提供了直接依据（见 §十三 D9）。

**顺带修复**：「同一作品不同写法」被当成两票导致平票转人工（用户发现 `甄嬛传` 被拆成两个选项）。已新增 `_work_key()`（去括号内容/媒介词/季数/标点/数字）并用于投票聚类与通道一致性判断；`0011`、`0014` 这类会直接自动定案，不必转人工。已补回归测试，明确保证《活着》vs《福贵》、《致青春》剧版 vs 影版**不会**被合并。

**D9 基准中的新发现（可直接并入脚本，零 API 成本）**：子 Agent 用 `ffprobe` 读容器元数据（分辨率/帧率）区分电影与电视剧——`0027` 全部片段为 **1920×1040 + 23.976 fps**（电影制式），而 2005 年电视剧《福贵》是 25fps 电视制式。这一条**现有流水线完全没用**，但对「同一原著的不同改编」这类最难的判定非常有效。建议在第 1 层提示词中加入该元数据（或作为通道不一致时的先验）。

### 12.11 D9 基准结果与 A′ 落地（2026-09-12）

**A 方案（provider 内置 web_search）已否决**：DeepSeek Responses 的 Tools 表明确
「`web_search` / `file_search` / `code_interpreter` / `computer_use` / `mcp` 等内置工具 → **忽略**」，
且「不支持的参数会被静默忽略、不会报错」。故内置搜索在 DeepSeek 下永远不会生效（配置项保留仅为将来切 provider）。

**A′：独立检索脚本（已落地）**

- 新增 `scripts/web_search.py`（Tavily API）；密钥走 `--key-file` 或环境变量 `TAVILY_API_KEY`，**不写入仓库**。
- `.codex/execpolicy.rules` 增加**仅针对该脚本**的 `allow` 规则（`.venv/bin/python scripts/web_search.py` 等三种解释器写法）；通用 curl / wget 仍为 `forbidden`。
- 检索结果渲染为紧凑文本（摘要 + top-N 标题/URL/片段），便于喂给识别 Agent 且控制 token。

**基准结果（5/21 家族，全部正确）**

| 家族 | 人工真值 | 脚本 pipeline | Agent + 检索 |
|---|---|---|---|
| `0027` | 电影《活着》(1994) | ❌ 双通道一致误判《福贵》 | ✅ |
| `0023` | 《超时空同居》(2018) | ❌ 真值不在候选 | ✅ |
| `0009` | 电视剧《东宫》(2019) | ❌ 真值不在候选 | ✅ |
| `0003` | 电影《唐山大地震》(2010) | ❌ 候选为《孔雀》《归来》 | ✅（14 次检索；逐帧比对陈瑾眉上黑痣等特征） |
| `0031` | 《花木兰》(2009) | ❌ 候选为神话/大秦帝国 | ✅（用台词专名「文泰/拓跋宏/门独」+ 卡司表锁定，并排除剧版） |

- **命中率 5/5**；同样这 5 个家族上脚本 pipeline 是 **0/5**。
- Agent 用到的、脚本目前完全没有的手段：① 外部检索卡司表/剧照做**双向人脸比对**；② **ffprobe 帧率/画幅**判电影 vs 电视剧；③ 台词**专名**反查。
- 成本：Tavily 每次检索 1 credit（dev key 免费额度 1000/月），5 个家族合计约 40 次检索；**无 LLM provider 侧搜索费用**。
- 全程**零审批**（此前带前缀规则的批准被记住；`.codex/execpolicy.rules` 的 allow 条目在重启后成为持久保障）。

**结论**：D9 可行且价值显著，建议作为「候选冲突 / 证据不足」时的**检索验证**步骤并入主流程；剩余 16 个家族未跑（按用户要求只做可行性验证）。

### 12.12 「检索验证」并入流水线 + 首轮抽检（2026-09-13）

**并入方式（不再依赖 subagent 临时调用）**

- 新增 `src/data/web_search.py`：Tavily 检索逻辑（密钥走 `--key-file` 或环境变量 `TAVILY_API_KEY`，不落仓库）；`scripts/web_search.py` 变为薄 CLI，仍受窄 allow 规则覆盖。
- `src/data/context_generate.py` 新增 **`verify` 子命令**：
  - 目标集合：未 `deferred` 且 `review_status != resolved_by_human`（即**所有未经人工核对**的家族）；
  - 每家族先跑 ≤`searches_per_family` 次检索（候选卡司表 / 画面演员反查 / 当前判定剧情），再把「当前判定 + 候选清单 + 画面可辨认演员 + 检索证据」交给模型判定；
  - `verdict=revise` **不静默改判**，只置 `needs_human`；结果落 `retrieval_report.json`，用量落 `usage_verify.json`；
  - `--families` 支持抽检指定家族。
- 配置新增 `context_generate.verify`（searches_per_family / max_results / key_file / api_key_env / max_tokens）。

**首轮抽检（8/27，覆盖 `not_required`(high) 与 `resolved_by_vote`(medium) 两类）**

| 家族 | 流水线判定 | 检索验证 | 外部证据要点 |
|---|---|---|---|
| `0002` 西虹市首富 | high | confirm | 常远/李立群/张一鸣 均在该片卡司表 |
| `0018` 流浪地球 | high | confirm | 吴孟达/屈楚萧/李光洁 对上，并排除《流浪地球2》《上海堡垒》 |
| `0019` 色，戒 | high | confirm | 梁朝伟→易先生、汤唯→王佳芝 |
| `0026` 我不是药神 | voted | confirm | 徐峥→程勇 |
| `0033` 重庆森林 | high | confirm | 金城武→223、梁朝伟→633 |
| `0036` 影 | voted | confirm | 邓超/胡军/郑恺 对上，并排除《绣春刀2》《三国》 |
| `0048` 家有儿女 | high | confirm | 张一山→刘星、高亚麟→夏东海 |
| `0005` 十二公民 | voted | **inconclusive** | 仅能坐实韩童生出演，四名画面演员无法同时对上 → 待人工 |

- **7/8 confirm、0 revise、1 inconclusive**。价值在于给出**可核验的卡司证据链**，而不只是一个置信度分数。
- 成本：8 家族 × 4 次检索 = 32 credits（Tavily 免费额度 1000/月）+ 8 次 LLM 判定调用。
- 注意：`verify` 的 `agree` 只表示「检索判定与流水线是否同一作品」；`inconclusive` 也可能是同一作品（如 `0005`），此时**不改变生产决策**，仍进第 2 层。
- 运维提示：密钥文件放 `/tmp` 会随环境清理丢失；建议在 shell profile 里 `export TAVILY_API_KEY=...`（或放 `~/.config/tavily/api_key`）。

### 12.13 事故与恢复：`verify` 曾把分类文件覆盖成子集（2026-09-13）

**发生了什么**：`--families` 抽检 8 个家族时，`main()` 先把 `records` 过滤成子集，`verify` 又把该子集**整文件写回** `family_classification.json`，导致 **61 条记录被冲成 8 条**（21 条人工定案、13 条投票定案全部消失）。

**恢复**（数据无永久损失）：

- `source_provenance/*.md` 有全部 **61 份**来源档案（含类别/来源/自评与脚本判定/画面与台词证据/卡司/cast_on_screen/candidates）；
- `human_review.json`（21 条人工结论）+ `review_queue.json`（13 条投票结论）+ `retrieval_report.json`（8 条检索验证）作为覆盖层；
- 用三者重建 `family_classification.json`，结果与原状态一致：**21 human / 27 not_required / 13 voted，13 条 deferred，8 条已检索验证，48 家族 / 1,666 片段**可进第 2 层。

**根因修复**：新增 `persist_classification(out_root, records, touched=...)`——**按 touched 家族合并写回**，绝不整文件覆盖；`verify` 改为接收 `family_ids` 过滤参数（而非依赖调用方预过滤），并用合并写回。补了直接复现该事故的回归测试
（`test_verify_never_clobbers_unrelated_families`）。

**教训**：凡是「按子集处理」的步骤，写回磁盘时都必须**合并**而不是覆盖——这类 bug 在 09-11 已经犯过一次（`--force` 清空其它家族），这是第二次，现已从写入 API 层面消除。

### 12.14 P4 试点结果与一个新发现（2026-09-13）

**P4 执行**：48 家族 × 3 片段 = **144 个 `context.json`，写入 144 / 跳过 0 / 失败 0**，`validate` 144/144 通过；两次运行各约 2.5 分钟（第 2 层关闭 thinking，单次调用 ~1s，很便宜）。

**首轮发现的两个质量缺陷（已修）**：

1. `dialogue_context` 把**片段编号**当成说话人标签（63%）——因为提示词里每行就是 `<clip_id>：台词`，模型直接照抄。
2. `character_overview.name` 有 56% 是 `unknown`——卡司表太短，模型走了"最安全"分支。

修法：对话行改为 `[序号] 台词` 并明确「序号不是说话人」；`name` 取值改为三级优先（档案卡司 → 台词中被称呼/自报的角色名 → 简短身份描述，最后才是 unknown）。
**修后**：片段号标签 **63% → 0%**，`name=unknown` **56% → 20%**。

**新发现（未修，阻塞第 2 层全量）：来源被改判后 `cast` 表没有跟着更新，导致角色名张冠李戴。**

| 家族 | 当前来源 | 记录里的 `cast` | 后果 |
|---|---|---|---|
| `0031` | 《花木兰》(2009) | `['义渠王（高云翔）','芈月（孙俪）']` ← 来自《芈月传》 | 第 2 层把说话人写成**芈月/义渠王** |
| `0005` | 十二公民 (2014) | `['李响','李有田','唐小龙','赵立冬']` ← 来自《狂飙》 | 同类错误 |

根因：P3 投票 / 人工定案只改 `source`，没有同步更新 `cast`（只有用户明确给了卡司的 `0027`/`0030`/`0060`/`0003` 是对的）。
影响面：约 13 个「改判过」的家族。

**建议修法**（待确认后执行）：
1. `verify` 步骤除判定来源外，**额外输出结构化 `cast`**（演员名/角色名），用检索到的卡司表覆盖已失效的旧值；
2. 加一条不变量：`source` 变化时必须清空或重算 `cast`（`cast_stale` 标记），杜绝"新瓶装旧酒"；
3. 重跑受影响家族的 `verify` + 第 2 层（成本：verify ~27×4 次检索、第 2 层 144 次调用，约 10 分钟）。

### 12.15 修法与重跑结果（2026-09-13）

**已实现的修法**

1. `verify` 提示词新增 `cast` 字段（只提取**该作品**的演员/角色），判定一致时回填 `cast`；
2. 新增不变量 `set_source()`：来源一变，旧 `cast` 立即清空并标 `cast_stale`（P3 投票改判处已接入）；
3. 新增 `--include-human-verified`：人工定案家族也做检索验证，但**只回填 cast、绝不改来源**（检索与人工冲突时记 `human_override`，人工优先）。

**48 家族 verify（覆盖第 2 层池 100%）**：**37 confirm / 1 revise / 10 inconclusive**；43 个家族回填了检索到的卡司。

- 唯一 `revise` 是 `0047`（检索认为画面演员与《保持沉默》不符），但它已由人工定案 → 记 `human_override`，**未推翻人工结论**。
- 10 个 `inconclusive` 的判定来源都与流水线一致（`agree=True`），多数是证据偏薄，不影响生产决策。
- 事后抽查发现 3 个家族仍是陈旧卡司（`0022` 带《隐秘的角落》演员、`0031` 带《芈月传》、`0047` 带 TVB 演员）——已清空并标 `cast_stale`。

**P4 重跑（卡司修正后）**：144 个 `context.json`，写入 144 / 失败 0。质量对比：

| 指标 | 首轮 | 修提示词后 | 修卡司后 |
|---|---|---|---|
| `dialogue_context` 用片段号当说话人 | 63% | 0% | **0%** |
| `character_overview.name = unknown` | 56% | 20% | **12%** |

抽查效果：`0031` 由「芈月/义渠王」变为**花木兰/门图**（正确）；`0005` 由《狂飙》人物变为**3号/8号陪审员**（正确）。

**阶段状态澄清**：P4（第 2 层 pilot，3 片段/家族）**已完成并修正**；P5（第 2 层全量，48 家族 × 全部片段 ≈1,666）**尚未运行**。

### 12.16 第 2 层提示词与卡司格式修复（2026-09-13）

**改动**

1. **占位符修复**：`dialogue_context` 提示词不再出现可照抄的「角色名：」模板，并明确禁止把说明里的格式词写进结果；
2. **卡司格式统一**：`verify` 改为输出「角色名（演员名）」（如 `8号陪审员（何冰）`）；第 2 层新增 `render_cast()`，把条目渲染成 `葛优·徐福贵` 这种**两个名字都给**的形式——这样历史的「演员（角色）」格式无需重跑也照样能用；
3. **补跑 9 个只有演员名的家族**的 verify（3 confirm / 6 inconclusive），拿到如 `黄沧海（黄才伦）`、`伊谷春（段奕宏）`、`雍正帝（陈建斌）`。

**P4 第三次重跑（144 个）质量对比**

| 指标 | 首轮 | 修提示词 | 修卡司 | 本轮 |
|---|---|---|---|---|
| 片段号当说话人 | 63% | 0% | 0% | **0%** |
| `name = unknown` | 56% | 20% | 12% | **9%** |
| 出现格式占位符 | — | 8% | 8% | **3%** |

`0008 烈日灼心` 现在给出 `杨自道` / `辛小丰`，与画面台词吻合。

**残余问题的根因已不是提示词，而是卡司不全**（13 个 unknown 集中在 7 个家族）：

- `0022`、`0047`：检索没取到卡司（`cast` 为空）→ 各 2–3 个 unknown；
- `0001`：卡司缺「露露 / 李茶」等主要角色（只取到 4 条）→ 3 个 unknown；
- `0028`、`0009`、`0014`、`0055`：卡司偏薄。

→ 下一步应是**补全卡司**（再跑一轮 verify，或在 P6 的选择性检索里按片段回填），而不是继续调提示词。

### 12.17 补全卡司后：第 2 层质量收敛（2026-09-13）

按方案一，把 `verify` 的 `cast` 要求改为「**尽量列全**主要角色与重要配角（8–15 条，不要只列前几位）」，对 7 个卡司偏薄/为空的家族补跑一轮（4 confirm / 3 inconclusive）。效果：

| 家族 | 补卡司前 | 补卡司后 |
|---|---|---|
| `0001` | 4 条，缺「露露/李茶」 | **9 条**，含 `李茶（宋阳）`、`姑妈（卢靖姗）` |
| `0022` | **空** | **6 条**：`小波（王俊凯）`、`彤彤（迪丽热巴）`… |
| `0047` | **空** | **5 条**：`端木兰（周迅）`、`吴正为（吴镇宇）`、`田景程（祖峰）` |
| `0028` | 3 条 | **12 条** |
| `0055` | 5 条 | **6 条** |
| `0009` | 1 条 | 1 条（仍偏薄） |

**P4 第四次重跑（144 个）后的收敛曲线**

| 指标 | 首轮 | 修提示词 | 修卡司 | 补全卡司 |
|---|---|---|---|---|
| 片段号当说话人 | 63% | 0% | 0% | **0%** |
| `name = unknown` | 56% | 20% | 12% | **6%** |
| 格式占位符 | — | 8% | 8% | **2%** |

`0001` 现在正确给出 **露露 / 露露母亲**。残余 8 个 unknown 分布在 5 个家族（`0001`/`0009`/`0022`/`0031`/`0055`），留待 P6 的选择性检索按片段回填。

### 12.18 P5 全量结果（2026-09-13）

**P5 执行**：48 家族 × 全部片段 = **1,666 个 `context.json`**，写入 1,522 / 跳过 144（P4 已产）/ **失败 0**；`validate` **1,666/1,666 通过**。耗时约 28 分钟。

**质量**

| 指标 | P4 收敛值 | **P5 全量** |
|---|---|---|
| `name = unknown` | 6%（144 抽样） | **2.5%（41/1666）** |
| `dialogue_context` 用片段号当说话人 | 0% | **0%** |
| 出现格式占位符 | 2% | **1.6%（26）** |

- 残余 unknown 集中在 5 个家族：`0055`(17)、`0031`(4)、`0001`(3)、`0038`(3)、`0009`(2)。
- **成本**：1,286,653 tokens（输入 1,041,935：缓存命中 632,704 / 未命中 409,231；输出 244,718）≈ **¥1.40**（空闲段）。缓存命中率 61%。
- 阶段状态：**P4 ✅、P5 ✅**；剩余 P6（片段级选择性复核：检索 + 视觉补帧）与 P7（QA + 交付）。
