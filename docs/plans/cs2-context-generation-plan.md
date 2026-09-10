# cs2_video 背景上下文生成计划（preprocess 生产前置）

> 状态：**草案 v0.3（2026-09-09）**，D6 已确认；待 `deepseek-v4.1-flash` 文档公布 + 通知后转正式
> 依据：A/B 对照实验结论（[reports/cs2-context-ab-experiment.md](../reports/cs2-context-ab-experiment.md)）+ [preprocess-production-run-plan.md](preprocess-production-run-plan.md) §六.5
> 术语：本计划中的「背景上下文」= `context.json`（`current_line` + `dialogue_context` + `character_overview`），术语以 [CONTEXT.md](../../CONTEXT.md) 为准。

## 一、背景与目标

- `preprocess.py` 把 `context.json` 作为**可选输入**：读 `dialogue_context`（str）与 `character_overview`（嵌套对象 → `json.dumps`），交给 `text_summarize` 生成 `{emotion, traits, context}` 摘要（preprocess-plan §4.1/§4.3、G-P5）。**无需改动 `preprocess.py`。**
- `text_summarize.py` 当前只发送字符串 `content`，**无任何图片/vision 代码**；按用户决议**不修改已有脚本**，视觉能力放在新增脚本中。
- 视觉后端：当前可用 `deepseek-v4-flash-vision-exp`（2026-08-20 上线，OpenAI 兼容，支持 base64 / URL / Files API，**单图 ≤384 tokens**，价格与 V4-Flash 同档）；**待定** `deepseek-v4.1-flash`（用户 2026-09-09 告知：明天上新，识图更好、价格更低，技术文档未公布）。后端在脚本里做成可配置接口，换模型只改 `configs/pipeline/default.yaml`。视觉成本从实验期按 OpenAI 公式估的「≈1k tokens/图」降到「≤384 tokens/图」，**绝对成本不再是 A/B 取舍的主导因素**（见 §六）。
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
  │        ├─ LLM：DeepSeek（deepseek-v4-flash 或降价后档位），JSON 模式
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
- 成本注：vision-exp 单图 ≤384 tokens，补帧的边际成本可忽略（§六），因此**准确性优先于省帧**。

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

## 六、成本模型（视觉 ≤384 tokens/图，文本按 V4-Flash 同档价）

> 价格为数量级估算；执行前以官方 pricing 页 + 脚本 `--dry-run --estimate` 实测为准。
> 视觉后端待定：若 `deepseek-v4.1-flash` 价格更低，本表视觉行只会更小；文本行不受影响。

| 项 | 量 | 估算 | 小计 |
|---|---|---|---|
| 第 1 层视觉 | 244 帧 | ≤384 tok/图 → ≤9.4 万 tokens | < ¥1 |
| 选择性 B 视觉 | ≈150–240 帧 | ≤384 tok/图 → ≤9.2 万 tokens | < ¥1 |
| 第 2 层文本输入（缓存未命中部分） | ≈1,400 次 × ≈0.5k tokens | ≈0.7M tokens | 数元 |
| 第 2 层文本输入（缓存命中前缀） | ≈1,400 次 × ≈2k tokens | ≈2.8M tokens | < ¥1 |
| 第 2 层文本输出 | ≈1,400 次 × ≈300 tokens | ≈0.42M tokens | 数元 |
| **合计** | — | — | **约 ¥5–20（数量级）** |

- 结论：**token 成本不再是 A/B 取舍的主导因素**。实验期「B 比 A 多 10.6× 图片 / +180 万 vision tokens」的**相对**倍数仍成立，但在 384 tok/图上限下**绝对金额可忽略**；选择依据转为产出质量、QA 人力与可复现性。
- 省钱杠杆仍保留：DeepSeek context caching（家族 provenance 作为稳定前缀）、谷段计价、pilot 先校准 prompt 再全量。
- 执行前先跑 `--dry-run --estimate`：按 pilot 实测的 input/output token 均值 × 全量 clip 数，给出「降价前/降价后」两列估算，超预算即停。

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

- **不改** `preprocess.py` / `text_summarize.py`：`context.json` 已是既有输入契约；`text_summarize.py` 无图片代码，视觉能力放新脚本。
- 需要**新增**：`scripts/cs2_context.py`（子命令 `classify` / `generate` / `validate` / `qa`，共享视觉后端与配置）或等价拆分脚本，以及 `configs/pipeline/default.yaml` 的 `context_generate:` 节。
- 需要**更新**：`preprocess-production-run-plan.md` §六.5 状态；`docs/README.md` 文档索引；批次农场脚本需把 `context.json` 一起硬链接。
- 测试：`tests/test_context_generate.py`（mock LLM/视觉后端、schema、幂等、断点、限速、QA 门槛、deferred 家族跳过）。

## 九、决策表（D1–D6）

| # | 决策 | 结论/推荐 | 状态 |
|---|---|---|---|
| D1 | 视觉后端 | 新增独立脚本、不改 `text_summarize.py` 已定；具体模型**待定**：优先 `deepseek-v4.1-flash`（待文档），回退 `deepseek-v4-flash-vision-exp` | ⏳ 待文档 |
| D2 | 范围 & 综艺 | 仅未 deferred 的 `film_or_tv` 产 `context.json`；综艺只标类别 | ✅ |
| D3 | `context.json` 落盘位置 | 直接写 `data/raw/{clip_id}/context.json` | ✅ |
| D4 | 人工复核深度 | LLM 初稿 + 自动 QA + 分层抽检，全量复核另立任务 | ✅ |
| D5 | 执行时序 | 确认后先实现脚本+单测+零 API dry-run；降价通知后再跑全量 | ✅ |
| D6 | 暂缓策略 | 综艺 / 短剧品牌多桥段 / `unknown` 均止步第 1 层；仍留 provenance | ✅ 已确认 |

## 十、交付物清单

- 计划：本文件（转正式后更新状态与决议）。
- 代码：`scripts/cs2_context.py`（或等价拆分）+ 配置 `configs/pipeline/default.yaml` 的 `context_generate:` 节。
- 测试：`tests/test_context_generate.py`。
- 数据产物：`family_classification.json`、`source_provenance/*.md`、`context.json`、`qa_report.json`、`review_queue.json`、`vision_observations.json`。
- 文档更新：`preprocess-production-run-plan.md`、`docs/README.md`。

## 十一、决议记录与待办

- ✅ **D6 已确认（2026-09-09）**：短剧品牌多桥段 / 综艺 / `unknown` 均止步第 1 层，**保留 `source_provenance.md`，不产 `context.json`**。
- ✅ **实验报告已归档**：`docs/reports/cs2-context-ab-experiment.md`（并在 `docs/README.md` 索引）。
- ⏳ **视觉后端待定**：`deepseek-v4.1-flash`（2026-09-10 上新，识图更好、价格更低，文档未公布）。确定后通知我，只改配置项；在此之前不跑全量。
- ⏳ **执行时序（D5）**：收到模型文档/通知后 → 实现 `scripts/cs2_context.py` + 单测 + 零 API dry-run → 再跑全量。
