# cs2_video 背景上下文生成计划（preprocess 生产前置）

> 状态：**v1.0（2026-09-10）** ｜ 方案已定；P0（脚本/配置/单测/零 API dry-run）已落地，全量执行待通知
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
| 第 1 层识别 | 61 家族 | 每家族 4 帧（沿用实验口径），共 244 帧 |
| 第 2 层 `context.json` | 仅 `film_or_tv` 且未 deferred 的家族 | 实验样本 75% 影视剧、≈38.6 clip/家族 → 上限 ≈1,700 clip；扣除暂缓后实际预计 ≈1,200–1,600，以第 1 层分类为准 |
| `variety` 家族 | 只标类别 | 止步第 1 层，不产 `context.json`（D2/D6） |
| `short_drama` / 品牌多桥段家族 | 只标类别 | **新增暂缓**：止步第 1 层（D6，见 §3.1 与 §七） |
| `unknown` / 低置信来源 | 只标类别 | 止步第 1 层，进人工队列（D6） |
| 选择性 B 补帧 | ≈10%–15% 的第 2 层 clip | 低置信片段补 1 帧，≈150–240 帧 |
| 明确不做 | aqgy3/4/5、csbgs2、test* | 本轮 preprocess 已排除，不产上下文 |

## 三、总体架构

```text
61 家族
  │
  ├─[P1/P2] 第 1 层 家族来源识别（视觉，4 帧/家族）
  │        └─→ family_classification.json + source_provenance/{family}.md
  │             ├─ film_or_tv（未 deferred） ─────────────┐
  │             ├─ variety      → deferred，止步第 1 层   │
  │             ├─ short_drama  → deferred，止步第 1 层   │
  │             └─ unknown/low  → deferred，止步第 1 层   │
  │                                                        ▼
  ├─[P3/P4] 第 2 层 逐片段 context 生成（策略 A：文本，按家族摊销）
  │        ├─ 输入：family provenance + 当前台词 + ±2 邻居台词
  │        ├─ LLM：`deepseek-flash`（V4.1-Flash），JSON 模式、关闭 thinking
  │        └─→ data/raw/{clip_id}/context.json（D3 决定落盘）
  │
  ├─[P5] 选择性 B（视觉，低置信片段补 1 帧）
  │        └─→ 修正 speaker / current_emotion，覆盖重写 context.json
  │
  └─[P6] QA + 人工复核 + 交付 preprocess 生产批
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

### 3.3 选择性 B：低置信补帧（视觉）

- 触发规则（可配置）：
  1. `speaker_candidates` > 1 且无称呼/关系消歧；
  2. LLM 自评 `confidence` < 0.7；
  3. 家族级 A 说话人错误率 > 10%（`multi_story` 家族默认命中）；
  4. 高情绪片段（哭泣/争吵/临终/强感叹）；
  5. 家族来源 `confidence=medium`（§3.2）。
- 每命中片段抽 1 帧（片段中点），视觉后端给出「说话人性别/身份线索 + 当前情绪」，脚本据此重写 `character_overview` 与 `dialogue_context` 标签。
- 预算上限：默认不超过第 2 层 clip 的 15%；超限的片段标记 `needs_human_review`，不静默降级。
- 成本注：V4.1-Flash 单图 ≤1024 tokens，补帧的边际成本可忽略（§六），因此**准确性优先于省帧**。

### 3.4 QA 与人工复核

- 自动 QA 门槛（全部硬校验，失败即 `status=error`）：
  - 三字段齐全、`character_overview` 为嵌套对象、子字段仅 `name/traits/current_emotion`、类型正确；
  - `current_line` 与 `transcript.txt` 完全一致；
  - `name` ∈ 家族卡司白名单，否则必须为 `unknown`；
  - `dialogue_context` 含说话人标签且不引用未出现的角色；
  - JSON 可被 `preprocess.py` 读取（dry-run 校验）。
- 分层抽检：100% 低置信 + 10% 随机 + 每个 `film_or_tv` 家族至少 1 个 clip 人工看。
- 全量人工复核不属本任务，另立任务；本计划只产出 `review_queue.json`。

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
| P0 | 决策确认 + 脚本/配置/单测落地 + 零 API dry-run | — | 代码 + 4 家族回归 | 单测 + ruff/pyright |
| P1 | 第 1 层 pilot（含已有 4 家族，共 12 家族） | 48 帧 | classification + provenance | 人工抽检 ≥ 10/12 正确；暂缓规则分类正确 |
| P2 | 第 1 层全量 | 61 家族 / 244 帧 | 全量 classification | 人工抽检 + 置信度分布 + **deferred 清单冻结** |
| P3 | 第 2 层 pilot（每未 deferred 的 `film_or_tv` 家族 3 clip） | ≈100–140 clip | context.json | schema 100% + 人工抽检 ≥ 90% |
| P4 | 第 2 层全量 | ≈1,200–1,600 clip | 全量 context.json | QA 通过率 + 成本对账 |
| P5 | 选择性 B | ≈150–240 帧 | 修正后的 context.json | 补帧后错误率下降 |
| P6 | QA + 人工复核 + 交付 | — | qa/review + preprocess 可读 | 生产跑批 §六.5 关闭 |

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
- 注意事项：V4.1-Flash **默认开启 thinking（effort=high）**，思维链按输出 token 计费（¥4/¥8）。结构化抽取必须显式 `extra_body={"thinking":{"type":"disabled"}}`（既有 `text_summarize.py` 已如此，新增脚本沿用），否则输出成本可能翻数倍。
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
- 测试：`tests/test_context_generate.py`（35 项：mock 后端 + schema + 幂等 + dry-run 零副作用 + deferred 跳过；真实 ffmpeg 抽帧；后端请求构造（thinking 开关 / temperature 抑制）；重试与 thinking 回退；限流；CLI 子进程）。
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
| D7 | thinking & 图片 detail | 第 1 层 `thinking=enabled`（effort=high）；第 2 层 `thinking=disabled`；`detail=original` | ✅ 用户决议 |

## 十、交付物清单

- 计划：本文件（转正式后更新状态与决议）。
- 代码：`src/data/context_generate.py` + 配置 `configs/pipeline/default.yaml` 的 `context_generate:` 节（已落地）。
- 测试：`tests/test_context_generate.py`。
- 数据产物：`family_classification.json`、`source_provenance/*.md`、`context.json`、`qa_report.json`（已实现）；`review_queue.json`、`vision_observations.json`、选择性 B 编排（P5/P6 待实现）。
- 文档更新：`preprocess-production-run-plan.md`、`docs/README.md`。

## 十一、决议记录与待办

- ✅ **D6 已确认（2026-09-09）**：短剧品牌多桥段 / 综艺 / `unknown` 均止步第 1 层，**保留 `source_provenance.md`，不产 `context.json`**。
- ✅ **实验报告已归档**：`docs/reports/cs2-context-ab-experiment.md`（并在 `docs/README.md` 索引）。
- ✅ **后端已定（2026-09-10）**：`deepseek-flash`（V4.1-Flash，原生多模态、单图 ≤1024 tok、已降价）。旧 vision-exp 下线但被路由，无需改已有脚本。
- ✅ **D7 已定（2026-09-10）**：第 1 层开启 reasoning（effort=high）；第 2 层关闭 thinking；图片 `detail=original`。
- ✅ **P0 已落地（2026-09-10）**：`src/data/context_generate.py` + `context_generate:` 配置 + 35 项单测；`ruff`/`pyright`/`pytest`（324 项）全绿；对真实 `data/raw` 跑通零 API dry-run（61 家族 / 2,356 片段，抽帧下标与暂缓跳过符合预期），未写 `data/raw`。ffmpeg 抽帧、后端请求构造、重试/回退、限流、CLI 均已纳入测试。
- ⏳ **全量执行（待通知）**：`classify` → 人工抽检第 1 层 → `generate` → 选择性 B（P5）→ QA；建议排空闲段（半价）。
