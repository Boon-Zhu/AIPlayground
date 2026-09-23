# Preprocess 生产跑批方案（etk + cs2 video 家族）

> 日期：2026-09-06 ｜ 依据：[docs/reports/real-data-training-eval.md](../reports/real-data-training-eval.md)（yield/墙钟实测）与用户决策：本轮仅处理 EmotionTalk + CH-SIMS `video_*` 家族（aqgy3/4/5、csbgs2、test* 经人眼检查为影视原片直截、多人脸频发，本轮排除）。
> 目的：23,653 → **21,606 clip** 的分批生产 preprocess 排期与执行规范。feature_extract / 训练另立任务，本方案只覆盖 preprocess（含 LLM 摘要阶段）。

> **2026-09-23 更新（本方案待重排）**：
> 1. **范围扩大**：CN-CVS 已导入（7,476 clip / 10.02h，yield 96.7%），生产范围应为 **29,082 clip**；全语料可用 ≈27,536 clip / **≈33.8h**（30h 下限已满足）。见 [cncvs-yield-timing-eval.md](../reports/cncvs-yield-timing-eval.md)。
> 2. **墙钟基线已失效**：§二 的 8.60 / 4.53 / 3.41 s/clip 是 blendshape 重构后、MediaPipe 固定开销修复前的数据；该开销已于 2026-09-23 修复（惰性 IMAGE + 异步关闭），CN-CVS 端到端降至 N=1 3.08 / N=2 2.42 s/clip。etk / cs2 需按新代码重测后再重排批次。
> 3. 批次划分（§二）与时间线（§七）仍按旧范围书写，待 etk/cs2 新计时与用户确认后重排。

## 一、范围与量

| 数据集 | clip 数 | 原始时长 | 可用率（实测抽样） | 预计可用 clip | 预计可用时长 |
|--------|--------|----------|--------------------|---------------|--------------|
| EmotionTalk（etk_*，15 组） | 19,250 | 23.60h | 96.7%（116/120，CI ±3.2pp） | ≈18,608 | ≈22.75h |
| CH-SIMS video 家族（cs2_video_*） | 2,356 | 2.38h | 72.2%（26/36，CI ±14.5pp） | ≈1,701 | ≈1.72h |
| **合计** | **21,606** | **25.98h** | 加权 ≈94% | **≈20,309** | **≈24.5h** |

- cs2 video 家族 mode：train 1,424 / valid 461 / test 471（来自 meta.csv）；annotation：Negative 1,287 / Positive 721 / Neutral 348。
- etk split 为组级固定：train 组 G00002/04/05/06/07/08/09/10/11/13/14（15,413）、val 组 G00001/G00012（1,908）、test 组 G00003/G00015（1,929）。
- 排除的 cs2 家族（2,047 clip / ~1.97h）保留在 data/raw，不入本轮任何批；后续如需纳入按本方案追加批次即可。

## 二、墙钟与分 3 批的依据

N=1/2/3 并发冒烟实测（48 条、46 ok）：8.60s / 4.53s / 3.41s per clip；峰值显存 6.4 / 9.9 / 11.8GB（12GB 卡）。全量按 **N=2（本机安全上限）** 折算：21,606 × 4.53s ≈ **27.2h**。

**分 3 批是合理的**：

- 单批 ≈7,000–7,400 clip / ≈9h（N=2 内部双 worker），可在一个工作日内跑完并当场 QA，避免 27h 无人值守单程；
- 首批完成后即有 ≈6,600+ clip 可用产物，可与后续批并行推进 QA/feature_extract 预演；
- 批即断点单元：某批中断/异常不影响其余批，checkpoint 续跑粒度更细。

### 批次划分（按 etk 组序连续切 + cs2_video 分三段）

| 批 | 内容 | clip 数 | 预计 wall（N=2） |
|----|------|--------|------------------|
| B1 | etk G00001–G00006 + cs2_video 段 1（785） | ≈7,378 | ≈9.3h |
| B2 | etk G00007–G00010 + cs2_video 段 2（785） | ≈7,222 | ≈9.1h |
| B3 | etk G00011–G00015 + cs2_video 段 3（786） | ≈7,006 | ≈8.8h |

（etk 组 clip 数：G00001 840、G00002 903、G00003 793、G00004 1,429、G00005 1,055、G00006 1,573、G00007 1,813、G00008 1,608、G00009 1,648、G00010 1,368、G00011 1,154、G00012 1,068、G00013 1,383、G00014 1,479、G00015 1,136。cs2_video 按目录名排序均分三段。）

备选口径：若改租 24GB 显存主机（N=4），全量 ≈15h，可压缩为 2 批或单批；本方案按本机 N=2 展开。

## 三、执行方式（零代码改动方案）

`ClipPreprocessor` 按输入根目录扫描全部 clip，无内置过滤清单；本方案用**同文件系统硬链接输入农场**隔离批次（data 与项目同盘，硬链接不占数据空间），不修改 preprocess 源码：

1. 生成批 clip 清单：

   ```bash
   # 生成 3 个 id 清单（etk 按组前缀、cs2_video 按排序均分）
   python - <<'PY'
   import json
   from pathlib import Path
   raw = Path("data/raw")
   etk = sorted(d.name for d in raw.iterdir() if d.name.startswith("etk_"))
   cs2 = sorted(d.name for d in raw.iterdir() if d.name.startswith("cs2_video_"))
   # B1/B2/B3 的 etk 组范围（G00001-06 / G00007-10 / G00011-15）
   def group_range(lo: int, hi: int):
       return [c for c in etk if lo <= int(c.split("_")[1][1:]) <= hi]
   n3 = len(cs2) // 3
   cs2_chunks = [cs2[:n3], cs2[n3:2*n3], cs2[2*n3:]]
   batches = [
       group_range(1, 6) + cs2_chunks[0],
       group_range(7, 10) + cs2_chunks[1],
       group_range(11, 15) + cs2_chunks[2],
   ]
   for i, b in enumerate(batches, 1):
       Path(f"/tmp/batch_ids_B{i}.json").write_text(json.dumps(b, ensure_ascii=False))
       print(f"B{i}: {len(b)}")
   PY
   ```

2. 建输入农场（硬链接，幂等可重跑）：

   ```bash
   # data/raw_shards/B{i}/{clip_id}/ 内硬链接 video.mp4/audio.wav/transcript.txt
   # 中间产物（*_raw.wav 等）只落在农场目录，绝不污染 data/raw
   ```

3. 每批内按 N=2 拆两个 worker（clip 清单轮询均分），独立输出与 checkpoint：

   ```bash
   # 终端 A
   python -m src.data.preprocess data/raw_shards/B1/w0 -o data/processed/B1/w0
   # 终端 B
   python -m src.data.preprocess data/raw_shards/B1/w1 -o data/processed/B1/w1
   ```

   两个 worker 各占 ~4GB 显存（实测峰值合计 9.9GB/12GB）；不同时开第 3 个 preprocess worker。

4. LLM 文本摘要：默认配置 5 rps + 3 次指数退避；可用 ≈20.3k 次调用 ≥1.13h（网络上限）。执行前需确认 API 放行与配额（§六）。

5. **执行顺序与谷段计价控制（2026-09-07 确认）**：当前 `ClipPreprocessor.process()` 的顺序是 **先跑完整批音视频（Phase 1），批末才执行 LLM 文本摘要（Phase 2）**——冒烟时摘要因预写 mock 被 B2-13 秒跳过，并非脚本前置。若要控制摘要落在 DeepSeek 谷段计价窗口，需**解耦为独立前置任务**：摘要仅依赖当前台词 + 对话上下文 + 角色概述（不含媒体产物），可先于媒体批在谷段执行并写入各批输出目录；媒体批随后运行，Phase 2 命中「摘要已存在」自动跳过。前置代价：媒体阶段最终失败 clip（本范围 ≈6%）也会先消耗调用，flash 档成本极低，可接受。落地形态：新增 `scripts/summarize_first.py` 或 preprocess 增加 `--summarize-first`（待 §六 决策后实现；cs2_video 摘要须等背景上下文就绪）。

## 四、断点续跑与失败处理

- 每 worker 独立 `preprocess_checkpoint.json`：完成即记；中断后同命令重跑自动跳过已完成 clip。
- phase1 失败（blendshape 无人脸/连续缺帧等）会记入 checkpoint 不再重试——这类失败对同一数据是确定性的；**OOM/中断导致的未完成 clip 不在 checkpoint，重跑自动补齐**。
- 每批完成后核对 `preprocess_report.json`：ok 数、失败明细归类（全帧无人脸 / 连续缺失超限 / 多人脸占比超限 / 时间对齐信号为空 / 有效帧占比不足 / 其他）、alignment 空列表数（应为 0，非 0 需查）。
- 结构化失败清单 `preprocess_failures.json` 与 checkpoint/report 同目录同生命周期，音视频失败（`av_failures`）与 LLM 文本摘要失败（`llm_failures`）分列，元素为 `{clip_id, step, error, category}`，供机器读取：etk/cs2 video 的 blendshape 类失败建议直接淘汰（对应 yield 表已扣除）；"其他"类（环境/OOM/API）用 `--force` 或清 checkpoint 局部重试。

## 五、QA 与下游衔接

1. 每批 QA 门槛（自动化 + 抽查）：产物齐全（vocals 16k 单声道 / blendshape (T,52) / alignment 词数 ≥1 / summary 存在）；其中 alignment 词数 ≥1 与 blendshape 有效帧占比 ≥ `blendshape_extract.min_valid_frame_ratio`（默认 0.5）已由 `ClipPreprocessor` 强制为 `status=error`，失败明细见 `preprocess_failures.json`；抽查 10 条人工听/看。
2. 三批完成后合并产物：data/processed/B1..B3 → 统一根（同盘硬链接或分批喂给 feature_extract）。
3. feature_extract：GPU 约 0.8s/clip，可用 ≈20.3k ≈ 4.5h（单进程）/ 1.2–1.5h（N=3–4，无 MediaPipe，显存需求低）。
4. 训练 split：etk 用官方组级 split；cs2 video 用 meta.csv mode（train/valid/test）；v0.1 最终划分另立任务，但**建议本批产物按 clip_id 直接可映射，无需重跑**。

## 六、待用户决策/确认项

1. **API 放行与配额**：生产批的 DeepSeek 摘要是否放行网络？配额/费用确认（≈20.3k 次、总量约 15–25M tokens）。
2. ~~**质量门小改**~~ ✅（2026-09-08 落地）：preprocess 已增加时间对齐信号词数 = 0 → error、Blendshape 有效帧占比 < `min_valid_frame_ratio`（默认 0.5）→ error，并输出 `preprocess_failures.json`（`av_failures` / `llm_failures` 分列）。
3. **分片清单脚本落地**：上表"生成批清单/建农场"目前为方案草图；确认后实现为 `scripts/make_preprocess_batches.py`（生成 3 批清单 + 硬链接农场 + 打印两条运行命令），附幂等/清理选项与测试。
4. **摘要前置任务落地**：实现 `scripts/summarize_first.py`（或 preprocess `--summarize-first`），使谷段窗口先跑摘要、媒体批后跑自动跳过。
5. **起跑时机（2026-09-09 更新）**：**等待 cs2_video 背景上下文（context.json：对话上下文 / 角色概述）就绪后再开始全量处理**；生成方案见 [cs2-context-generation-plan.md](cs2-context-generation-plan.md)（草案 v0.3，待 `deepseek-v4.1-flash` 文档/通知后执行）。就绪后顺序为：落地批次/摘要脚本 → 谷段执行摘要前置 → B1/B2/B3 媒体批。**范围说明**：综艺、短剧品牌多桥段（如陈翔六点半）、来源 unknown/低置信家族止步第 1 层、不产 `context.json`；preprocess 对缺失 `context.json` 的 clip 使用空上下文（既有可选契约），属预期而非故障。CN-CVS 申请结果与训练量缺口（可用 ≈24.5h < 30h）并行跟进，不阻塞 preprocess。

## 七、时间线建议（示例）

| 日 | 动作 | 产出 |
|----|------|------|
| D0（前置） | cs2_video 背景上下文就绪 → 批次/摘要脚本落地 → 谷段窗口执行摘要前置 | 全部 clip 的 summary（含对话上下文/角色概述） |
| D1 | 启动 B1（≈9.3h，摘要已就绪则 Phase 2 秒过） | data/processed/B1（≈6.9k 可用估算） |
| D2 | B1 QA + 启动 B2（≈9.1h） | B2 产物 + B1 QA 报告 |
| D3 | B2 QA + 启动 B3（≈8.8h） | B3 产物 |
| D4 | 三批 QA/合并 → feature_extract 决策 | 全量可用产物 + 失败清单 |
