# OCR 疑点与剧本语义匹配接入：环节 1～8 试跑

日期：2026-10-16。使用实际 OCR、DeepSeek、Qwen3-ForcedAligner、匿名人脸定位与 ArcFace，完成四个代表区间的完整管线测试。没有在环节 6 引入 LLM，没有运行 preprocess、更新训练清单或批准训练数据。

## 先从哪里检查

先打开 **[人工复核入口](../../../outputs/film_expansion/llm_pipeline_20261016/work/lierizhuoxin_llm_trial/review/README.md)**。入口汇总 7 个最终候选的裁剪视频、同范围原画面、独立 WAV、可直接阅读的 context、台词总表和待定切点。

本次 7 个片段全部 pending。开启 `allow_unreviewed_drafts=true` 是为了让尚未完成命名抽查的自动簇名能够生成完整预览；这些是未批准草稿。片段级 approved 不能绕过命名复核，正式导出数为 0。没有借用旧簇编号或伪造用户批准。

本轮是 **122 秒代表区间**的端到端测试，不是整部 69 分钟影片的 1～8 全量生产。原片四段为 598～628、1190～1220、1788～1820、2390～2420 秒；分别涵盖自我介绍、工地盘问、山道谈案及文件标题。

## 人工编辑哪些文件

只修改模板字段值，不修改程序生成的编号和 `.index.json`。空 status 或 pending 均未批准。本轮可以先保存核查意见，不导入或发布。

- 最终片段及 context 复核：[review/clip_514aa58e5a54fe990c3ea85b6f61de7f14dc87e692e8716d6f9ac625a73dbaf8.json](../../../outputs/film_expansion/llm_pipeline_20261016/work/lierizhuoxin_llm_trial/review/clip_514aa58e5a54fe990c3ea85b6f61de7f14dc87e692e8716d6f9ac625a73dbaf8.json)；配套 [素材说明](../../../outputs/film_expansion/llm_pipeline_20261016/work/lierizhuoxin_llm_trial/review/clip_514aa58e5a54fe990c3ea85b6f61de7f14dc87e692e8716d6f9ac625a73dbaf8.md)。
- 人脸簇命名复核：[review/cluster_9ea608873a2afd80995350259a7215b02a6d5c86287162c0466dd3a10b9a6245.json](../../../outputs/film_expansion/llm_pipeline_20261016/work/lierizhuoxin_llm_trial/review/cluster_9ea608873a2afd80995350259a7215b02a6d5c86287162c0466dd3a10b9a6245.json)；配套 [素材说明](../../../outputs/film_expansion/llm_pipeline_20261016/work/lierizhuoxin_llm_trial/review/cluster_9ea608873a2afd80995350259a7215b02a6d5c86287162c0466dd3a10b9a6245.md)。
- 自动命名批次抽查：[review/naming_batch_2062eaab301910287f35ea844747141374620b976a0176900b168b73e14a4eaa.json](../../../outputs/film_expansion/llm_pipeline_20261016/work/lierizhuoxin_llm_trial/review/naming_batch_2062eaab301910287f35ea844747141374620b976a0176900b168b73e14a4eaa.json)；配套 [素材说明](../../../outputs/film_expansion/llm_pipeline_20261016/work/lierizhuoxin_llm_trial/review/naming_batch_2062eaab301910287f35ea844747141374620b976a0176900b168b73e14a4eaa.md)。
- 切点复核：[review/cut_5118d1cb8df2eb1e0249c2aecf7e5a1e91dd0d203604c56cbce927ba3ed4f0cf.json](../../../outputs/film_expansion/llm_pipeline_20261016/work/lierizhuoxin_llm_trial/review/cut_5118d1cb8df2eb1e0249c2aecf7e5a1e91dd0d203604c56cbce927ba3ed4f0cf.json)；配套 [素材说明](../../../outputs/film_expansion/llm_pipeline_20261016/work/lierizhuoxin_llm_trial/review/cut_5118d1cb8df2eb1e0249c2aecf7e5a1e91dd0d203604c56cbce927ba3ed4f0cf.md)。
- 台词、说话人、场次复核：[review/text_89f870a43058fcb6822b4017979556c95579506e376965697bb4359c5acf8a3e.json](../../../outputs/film_expansion/llm_pipeline_20261016/work/lierizhuoxin_llm_trial/review/text_89f870a43058fcb6822b4017979556c95579506e376965697bb4359c5acf8a3e.json)；配套 [素材说明](../../../outputs/film_expansion/llm_pipeline_20261016/work/lierizhuoxin_llm_trial/review/text_89f870a43058fcb6822b4017979556c95579506e376965697bb4359c5acf8a3e.md)。

最终片段表预填 start/end、traits、current_emotion、notes；检查后填写 status。当前台词或角色错误时，请记录 notes 并保持 pending 或 rejected，再由上游文本/命名复核修正，不在 context JSON 中自行改写当前台词。

命名抽查与片段复核是不同决定：前者确认簇是谁，后者确认切片和 context。修正上游后下游会重新生成模板，因此本轮先保留反馈，避免对旧模板连续导入。

## 每一步的产物与核查方法

以下链接均位于工作目录 `outputs/film_expansion/llm_pipeline_20261016/work/lierizhuoxin_llm_trial/`。

| 环节 | 本次结果 | 产物与核查方式 |
|---|---|---|
| 1 素材与剧本准备 | 原片与音轨有效；解析 584 条剧本台词、143 个完整场次。 | [来源、原片范围及媒体信息](../../../outputs/film_expansion/llm_pipeline_20261016/work/lierizhuoxin_llm_trial/source.json)<br>[剧本台词](../../../outputs/film_expansion/llm_pipeline_20261016/work/lierizhuoxin_llm_trial/script/parsed.json)<br>[完整场次正文](../../../outputs/film_expansion/llm_pipeline_20261016/work/lierizhuoxin_llm_trial/script/scenes.json) |
| 2 固定 OCR、规则清理与 LLM 疑点核对 | 244 次采样 → 26 条候选。1 条规则疑点“你哪的”获 keep，未改字；本轮未发生 LLM 背景删除或复杂去噪。 | [逐帧 OCR](../../../outputs/film_expansion/llm_pipeline_20261016/work/lierizhuoxin_llm_trial/transcripts/segments.json)<br>[字幕带、保留/排除框、投票](../../../outputs/film_expansion/llm_pipeline_20261016/work/lierizhuoxin_llm_trial/transcripts/ocr/cleanup.json)<br>[LLM 前候选](../../../outputs/film_expansion/llm_pipeline_20261016/work/lierizhuoxin_llm_trial/transcripts/ocr/rule_merged.json)<br>[LLM 输入、建议与错误](../../../outputs/film_expansion/llm_pipeline_20261016/work/lierizhuoxin_llm_trial/transcripts/ocr/llm_review.json)<br>[LLM 后候选](../../../outputs/film_expansion/llm_pipeline_20261016/work/lierizhuoxin_llm_trial/transcripts/merged.json)<br>[剩余 OCR 疑点](../../../outputs/film_expansion/llm_pipeline_20261016/work/lierizhuoxin_llm_trial/transcripts/ocr/pending.json) |
| 3 连续台词与剧本匹配 | 4 批 LLM 核对，26 条均返回，引用检查零错误；24 条台词、2 条文件说明文字。短人名仍有可疑强配，见下文。 | [规则基线](../../../outputs/film_expansion/llm_pipeline_20261016/work/lierizhuoxin_llm_trial/script/rule_matches.json)<br>[候选场次、完整输入、模型返回、检查结果](../../../outputs/film_expansion/llm_pipeline_20261016/work/lierizhuoxin_llm_trial/script/semantic_review.json)<br>[后续消费的时间线](../../../outputs/film_expansion/llm_pipeline_20261016/work/lierizhuoxin_llm_trial/script/timeline.json)<br>[台词对应 MP4/WAV 与预填内容](../../../outputs/film_expansion/llm_pipeline_20261016/work/lierizhuoxin_llm_trial/review/text.index.json) |
| 4 音频强制对齐 | 24 条台词均返回时间对齐信号，没有运行异常；发现相邻台词相互重叠的定位疑点。 | [逐字原片坐标](../../../outputs/film_expansion/llm_pipeline_20261016/work/lierizhuoxin_llm_trial/alignment/timeline.json)<br>[原片混合音轨](../../../outputs/film_expansion/llm_pipeline_20261016/work/lierizhuoxin_llm_trial/audio/source.wav) |
| 5 连续人脸定位与身份识别 | 117 个视觉候选：36 usable、72 轨迹过短、9 裁剪冲突。36 个嵌入形成 7 簇，其中 2 簇自动候选名为伊谷春，均未批准。 | [逐帧脸框、轨迹编号、终止原因、裁剪范围](../../../outputs/film_expansion/llm_pipeline_20261016/work/lierizhuoxin_llm_trial/candidates/visual.json)<br>[簇、命名投票、角色关联证据](../../../outputs/film_expansion/llm_pipeline_20261016/work/lierizhuoxin_llm_trial/faces/identity.json)<br>[7 簇对照图](../../../outputs/film_expansion/llm_pipeline_20261016/work/lierizhuoxin_llm_trial/review/cluster_contact_sheet.jpg)<br>[各簇素材与证据索引](../../../outputs/film_expansion/llm_pipeline_20261016/work/lierizhuoxin_llm_trial/review/cluster.index.json) |
| 6 安全切片 | 7 个候选，总长约 11.76 秒，单片 1.20～2.08 秒；另 7 项待定。切点仍仅由代码确定。 | [切片范围、完整词、裁剪框和当前台词](../../../outputs/film_expansion/llm_pipeline_20261016/work/lierizhuoxin_llm_trial/candidates/clips.json)<br>[过短、不安全边界或无完整词等原因](../../../outputs/film_expansion/llm_pipeline_20261016/work/lierizhuoxin_llm_trial/candidates/pending.json)<br>[切点复核规格及预填范围](../../../outputs/film_expansion/llm_pipeline_20261016/work/lierizhuoxin_llm_trial/review/cut.index.json) |
| 7 context 标注 | 1 次角色性格、2 次场次情节概述、7 次当前情绪调用。7 片复用同一组 6 个稳定标签，当前台词未由 LLM 改写。 | [完整 context、状态、预览目录](../../../outputs/film_expansion/llm_pipeline_20261016/work/lierizhuoxin_llm_trial/annotations/final.json)<br>[逐片剧本/实际对话来源](../../../outputs/film_expansion/llm_pipeline_20261016/work/lierizhuoxin_llm_trial/annotations/context_evidence)<br>[全部提示词、模型用量、生成结果与缓存](../../../outputs/film_expansion/llm_pipeline_20261016/work/lierizhuoxin_llm_trial/annotations/cache) |
| 8 人工复核与导出入口 | 7 个候选均有带音轨的裁剪与原画面、独立 WAV 和 context；等待人工核查，导出 0。 | [逐片阅读、听看与填写入口](../../../outputs/film_expansion/llm_pipeline_20261016/work/lierizhuoxin_llm_trial/review/README.md)<br>[14 个 MP4 的实际解码音轨检查](../../../outputs/film_expansion/llm_pipeline_20261016/work/lierizhuoxin_llm_trial/reports/media_checks.json)<br>[未获批准因此未发布](../../../outputs/film_expansion/llm_pipeline_20261016/work/lierizhuoxin_llm_trial/reports/export.json)<br>[当前状态与所有复核模板路径](../../../outputs/film_expansion/llm_pipeline_20261016/work/lierizhuoxin_llm_trial/reports/status.json) |

OCR 原始采样、截图及缓存位于 `transcripts/ocr/<signature>/`，只有一个本次签名目录。扫描计时见 [transcripts/ocr/02c50bf14d72ba1409fb891a1ec94e56cc018251de1562c589fdf20ca2fe1ee2/summary.json](../../../outputs/film_expansion/llm_pipeline_20261016/work/lierizhuoxin_llm_trial/transcripts/ocr/02c50bf14d72ba1409fb891a1ec94e56cc018251de1562c589fdf20ca2fe1ee2/summary.json)；同目录 `samples.jsonl` 按原片时间排序，`crops/sample_XXXXX.jpg` 对应同编号采样。

字幕候选 start/end 是字幕附近的音频搜索范围，不是发音真值或最终切片范围。逐字发音查看 `alignment/timeline.json`；最终切片查看 `candidates/clips.json`。原始音轨及搜索片段保存在 `audio/`。

匿名轨迹没有另写 `tracks.json`；每个视觉候选的 `track_id`、`frames`、`termination` 都在 `candidates/visual.json` 中。身份嵌入与脸图分别在 `faces/embeddings/`、`review/faces/`。不要把视觉候选数当作独立角色数或最终片段数。

最终素材命名为 `review/clips/<clip_id>/<signature>/<clip_id>.mp4`、`<clip_id>_original.mp4`、`<clip_id>.wav` 与 `context.json`，无需从哈希猜对应关系。复核入口也将 context 转为可直接阅读的文字。

## 最终候选

| 编号 | 自动角色 | 原片起止（秒） | 当前台词 |
|---|---|---|---|
| clip_000002 | 伊谷春 | 602.337–604.417 | 你们都协警吧 |
| clip_000003 | 伊谷春 | 611.717–613.237 | 日后各位要跟着我 |
| clip_000004 | 伊谷春 | 618.057–619.257 | 行了不打扰了 |
| clip_000005 | 伊谷春 | 618.497–620.417 | 有机会再聊 |
| clip_000006 | 伊谷春 | 626.337–627.937 | 你哪的 |
| clip_000009 | 伊谷春 | 1791.707–1793.467 | 但我认为完全扯蛋 |
| clip_000010 | 伊谷春 | 1798.787–1800.467 | 同性恋会强奸女孩吗 |

稳定性格为：警觉多疑、执法严厉、重情重义、关怀下属、执着追凶、理性克制。数量符合本次 3～6 个稳定标签要求；具体标签及情绪仍需人工结合角色和表演判断。

本轮只产生短片段，没有覆盖超过 30 秒的连续发言拆分；不能据此验证长段语义边界或完整表演保留效果。

## 需要重点核查的问题

1. **`clip_000004` 与 `clip_000005` 有重叠。** 最终区间分别为 618.057～619.257 和 618.497～620.417 秒，重叠约 0.76 秒。强制对齐中的两句发音区间也相互重叠，“有机会再聊”的“机”字还是零时长。这超过了两端正常留白的解释范围，需要听音判断对齐误差。现有安全切片主要检查单条内部词序和边界，没有消除这种同角色、不同条目之间的错误重叠。本轮保留原结果供核查，没有用 LLM 生成新切点。
2. **`cluster_000005` 自动名为伊谷春，需要重点复核。** 该簇同时有“这人”和“伊谷春”的台词关联，投票为 1 比 2；仅凭一张脸出现在某条发言时段不能证明它是说话人，仍可能是听者或画外音。该自动名没有人工批准，第 1 簇也有少量角色冲突。请看簇图和带音轨的命名预览，不只看自动名。其余五簇未命名，因此本轮没有生成这些簇的最终片段。
3. **`utterance_000026`“阿道”被匹配到第 135 场“嫌犯”。** 本段之前是第 56 场文件标题，单个人名不足以证明跨场匹配成立。原文引用合法，但语义关联可疑；该角色不在选定主角范围，没有形成最终候选。本轮未按推测改写其台词或身份。
4. **OCR 疑点清理的真实覆盖仍小。** 本轮只处理了一条短句疑点，没有实际验证中间混入车牌、多个版本反复冲突等复杂案例。代码测试覆盖了已有版本删尾、拒绝造字和拒绝删除否定词，不能替代更多真实素材核验。
5. **没有达到训练准入结论。** 7 个 context 是文本与剧本依据的初稿，未让视觉 LLM 核对实际表演，也没有运行 preprocess 的 Blendshape 质量门。短切片、角色命名和情绪是否合适仍由本次人工检查确认。

这些问题分别涉及环节 3、4/6 和角色命名；不能因为它们出现，就直接推断环节 6 需要 LLM。先看实际片段，再决定后续修正范围。

## 计时与实际调用

| 代码阶段 | 本次墙钟（秒） |
|---|---:|
| prepare | 0.49 |
| transcribe | 58.31 |
| match | 94.04 |
| align | 17.15 |
| track | 121.38 |
| identify | 49.96 |
| select | 15.92 |
| annotate | 33.29 |
| export | 0.00 |

上述阶段合计约 **390.56 秒**，约 6 分 31 秒；不含本报告整理、媒体复查和测试。计时与资源峰值原始记录为 [state.json](../../../outputs/film_expansion/llm_pipeline_20261016/work/lierizhuoxin_llm_trial/state.json)。

OCR 扫描墙钟约 54.28 秒，其中累计解码约 50.77 秒，累计 OCR 工作线程时间约 41.37 秒，两者有并行重叠，不能相加作为墙钟。为了覆盖原片四段，扫描从片头顺序解码到 2420 秒，不是 122 秒纯 OCR 吞吐。

match 的 94.04 秒包含 LLM 和逐条带音轨 MP4/WAV 生成；不是 LLM 调用耗时。track/identify 包含真实人脸模型、逐帧定位、嵌入、聚类和命名预览。

实际 DeepSeek 调用共 **15 次**：OCR 疑点 1 次、剧本匹配 4 次、稳定性格 1 次、场次情节概述 2 次、当前情绪 7 次。用量为输入 36,032、输出 3,638、合计 **39,670 tokens**。仅上传文字证据，没有上传影片文件；密钥未写入日志或证据。原始用量与生成提示词见 `annotations/cache/*.evidence.json`，汇总见 `reports/trial_summary.json`。

14 个最终 MP4（裁剪/原画面各 7 个）均实际解码出音轨，RMS 范围约 0.08058～0.22381；这确认了文件存在非静音音轨，不代表台词定位或听感已经人工通过。

## 复现与工作区

输入、解析后的配置、日志位于 `outputs/film_expansion/llm_pipeline_20261016/` 下的 `input.json`、`config.yaml` 和 `run.log`。复核页构建脚本 `build_review.py` 只整理素材和解码检查，不批准、导入或发布。

```bash
.venv/bin/python -m src.data.film_expansion pipeline=film_expansion \
  pipeline.film_expansion.manifest=outputs/film_expansion/llm_pipeline_20261016/input.json \
  pipeline.film_expansion.work_root=outputs/film_expansion/llm_pipeline_20261016/work \
  pipeline.film_expansion.export_root=outputs/film_expansion/llm_pipeline_20261016/exports \
  pipeline.film_expansion.allow_unreviewed_drafts=true
```

需要现有 DeepSeek 环境变量与可用 GPU。CLI 返回 2 表示人工待定，并非模型运行崩溃。九个代码阶段均 complete，仅表示阶段完成和产物登记；人工准入状态独立，本次导出阶段明确返回“没有已通过的片段”。修改输入或人工决定后只重算受影响阶段，成功 OCR 和 LLM 调用保留内容缓存。

验证：全量 **824 passed / 1 skipped**，最终测试记录见实验根目录 `tests.log`；Ruff 全部源码/测试 lint、format 通过，修改模块及测试的定向 Pyright 通过。新增检查覆盖 LLM 文字来源、否定词保护、错误引用保留待定、跨角色引用拒绝、默认 OCR/匹配实际编排，以及未复核簇名的草稿不能因片段 approved 被发布。

本轮修改、测试、报告及素材留在工作区；没有提交 Git，没有覆盖此前人工复核文件。
