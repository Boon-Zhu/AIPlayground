# 独立人脸参照与联合对齐修复：第二轮完整试跑

日期：2026-10-16。保留上一轮所有产物，在新的隔离目录对同样四个区间共 122 秒运行环节 1～8。环节 6 没有引入 LLM；未批准片段、未发布训练数据、未运行 preprocess、未提交 Git。

## 复核入口与填写位置

- **先看 [完整片段复核入口](../../../outputs/film_expansion/llm_repair_20261016/work/lierizhuoxin_repaired/review/README.md)**：同编号裁剪视频、原画面、独立 WAV、可直接阅读的 context、全部台词及待定切点。
- **再看 [全部人脸匹配核查入口](../../../outputs/film_expansion/llm_repair_20261016/work/lierizhuoxin_repaired/review/identity_accuracy.md)**：覆盖自动匹配成功和未匹配候选。填写 [识别准确率核查表](../../../outputs/film_expansion/llm_repair_20261016/work/lierizhuoxin_repaired/review/identity_accuracy.json) 中的 expected_character_name、notes，分别填“辛小丰”“伊谷春”“非目标角色”或“无法判断”。此表只用于实验统计，不批准命名。
- 最终片段/context复核：[review/clip_0a1be648ed94603735f521818c5b307f0739defe135af8e4a73218ce25320b06.json](../../../outputs/film_expansion/llm_repair_20261016/work/lierizhuoxin_repaired/review/clip_0a1be648ed94603735f521818c5b307f0739defe135af8e4a73218ce25320b06.json)；[带素材链接的说明](../../../outputs/film_expansion/llm_repair_20261016/work/lierizhuoxin_repaired/review/clip_0a1be648ed94603735f521818c5b307f0739defe135af8e4a73218ce25320b06.md)。只修改字段值，不修改编号或索引。
- 簇命名复核：[review/cluster_dc4ce699abaa10b287eb712d894b99860a3da9c9d252a8635fcfa1fd7842d815.json](../../../outputs/film_expansion/llm_repair_20261016/work/lierizhuoxin_repaired/review/cluster_dc4ce699abaa10b287eb712d894b99860a3da9c9d252a8635fcfa1fd7842d815.json)；[带素材链接的说明](../../../outputs/film_expansion/llm_repair_20261016/work/lierizhuoxin_repaired/review/cluster_dc4ce699abaa10b287eb712d894b99860a3da9c9d252a8635fcfa1fd7842d815.md)。只修改字段值，不修改编号或索引。
- 当前台词、角色、场次复核：[review/text_67ffef95d2c236c6c94059203baa55a7f0b96a839cceb4a85d5e35d6d7873b7d.json](../../../outputs/film_expansion/llm_repair_20261016/work/lierizhuoxin_repaired/review/text_67ffef95d2c236c6c94059203baa55a7f0b96a839cceb4a85d5e35d6d7873b7d.json)；[带素材链接的说明](../../../outputs/film_expansion/llm_repair_20261016/work/lierizhuoxin_repaired/review/text_67ffef95d2c236c6c94059203baa55a7f0b96a839cceb4a85d5e35d6d7873b7d.md)。只修改字段值，不修改编号或索引。
- 切点复核：[review/cut_22e55283c7ae9f61fb0608aa47df180c83dd0c6971dc2bcd82363e7088c84b5a.json](../../../outputs/film_expansion/llm_repair_20261016/work/lierizhuoxin_repaired/review/cut_22e55283c7ae9f61fb0608aa47df180c83dd0c6971dc2bcd82363e7088c84b5a.json)；[带素材链接的说明](../../../outputs/film_expansion/llm_repair_20261016/work/lierizhuoxin_repaired/review/cut_22e55283c7ae9f61fb0608aa47df180c83dd0c6971dc2bcd82363e7088c84b5a.md)。只修改字段值，不修改编号或索引。

空 status 或 pending 都未批准。当前阶段先保存复核意见，无需导入。片段填写 approved 不会绕过待定的命名复核；全部预览仍属于未确认草稿。

2026-10-17 用户补充：已核查全部人脸与相似度及两份最终切片，确认识别和切片无问题。以下关于参照标签疑似对调的历史怀疑不再作为阻塞，实际低产出问题见 [切片修复报告](film-cut-yield-repair.md)。

## 人脸参照需要重新确认（历史疑点，已由用户核查解除）

旧人工记录被原样用于本轮参照，但根据实际参照图，辛小丰与伊谷春的标签疑似对调。**没有自动交换标签，也没有按台词/可见脸共现来纠正。** 本轮两片身份及其角色相关 context 均不能当作已验证正确。请先确认 [实际使用的四张参照](../../../outputs/film_expansion/llm_repair_20261016/work/lierizhuoxin_repaired/review/references_used.jpg)；如需替换，提供每角色 1～2 张明确标注姓名的清晰单人图片。命名算法已改为独立参照，但参照自身是否正确是另一项必要输入。

未继续使用这批存疑标签追加模型实验或发布数据。下面结果仅记录本轮实际运行事实。

## 修复内容与依据

1. **独立人脸参照命名。** 删除正式管线中“当前台词时画面只有一张脸，因此它是说话人”的投票路径。使用此前用户明确确认的旧第 1 簇辛小丰、旧第 3 簇伊谷春，各两份代表人脸及对应同模型 ArcFace 嵌入。参照来源、候选编号和原人工决定记录均写在本轮 input.json 的 face_references 中。无需补充新图片，也未使用未经确认的联网图片。新簇不继承旧簇编号的批准。
2. **逐候选匹配，允许同角色多簇。** 每张候选脸分别对两角色参照计算余弦相似度，阈值 0.3、角色分差 0.05；一个角色可以命中多个簇，冲突保留未知。隔离草稿只使用候选自身的匹配，不把簇名盲目传播给未匹配成员。所有分数均保存供复核。
3. **连续字幕联合对齐。** 同场次、同处理区间的相邻窗口在 30 秒上限内联合输入对齐器，再按观察文字范围分配。检查整组文字一致和时间单调，避免独立窗口各自把同一段声音分给不同句子；单字零时长本身不作为台词缺失判据。
4. **补齐局部剧本候选并允许放弃。** 较长精确锚点补入前后相邻场次，给 LLM 连续情节与重复短句的多处位置，明确允许 uncertain。第 57 场由通用邻场检索进入，没有针对“阿道”硬编码正确场次。
5. **OCR 疑点使用剧本语境。** 先规则整理，再初步语义匹配，之后提供相邻字幕、匹配场次全文及匹配建议处理 OCR 疑点。只输出疑点决定，不输出整份剧本；剧本不能补造 OCR 未识别文字。文字如有变化则重新匹配，仍有语义歧义则保留待定。

参照来自同片旧人工确认素材，部分与测试区间重合；不是独立影片或独立拍摄条件的泛化实验。人工核查表未填写前，不计算准确率或召回率，更不能把“命中参照”当作人工识别成功。

## 本轮结果

- 台词时间线：{'ready': 22, 'pending': 2, 'excluded': 2}。
- 联合对齐：9 组，9 组完成。
- 人脸簇：7 簇；自动角色建议为 [('cluster_000001', '辛小丰'), ('cluster_000002', '未知'), ('cluster_000003', '伊谷春'), ('cluster_000004', '未知'), ('cluster_000005', '未知'), ('cluster_000006', '未知'), ('cluster_000007', '未知')]。这些均未获本轮人工批准。
- 最终候选 2 个；待定切点项 8 个；候选状态 {'pending': 2}，正式发布 0。

“行了不打扰了”与“有机会再聊”的联合对齐发音范围现为 **618.257～619.057**、**619.777～620.257 秒**，不再重叠；“机”为 **619.857～619.937 秒**。请继续听最终候选，确认文本覆盖与听感，而非仅凭时间检查认定正确。

“阿道”本轮匹配为 **第 57 场辛小丰**，符合上一轮人工核查倾向。两条短句“快点”“干嘛呢”被 LLM 返回 uncertain，暂不切片；2/26 为本轮候选的 7.7%，只表示此小样本的放弃比例。其理由偏向没有逐字对应，可能存在放弃过度；请结合原声判断，不将 uncertain 解释为证明剧本没有对应。

| 片段 | 角色建议 | 原片范围（秒） | 当前台词 |
|---|---|---|---|
| clip_000003 | 伊谷春 | 1788.280～1789.880 | 还有人说是同性恋 |
| clip_000004 | 伊谷春 | 1791.640～1793.400 | 但我认为完全扯蛋 |

## 每一步的产物与核查方式

| 环节 | 产物 | 查看内容 |
|---|---|---|
| 1 素材/剧本 | [原片、范围、来源](../../../outputs/film_expansion/llm_repair_20261016/work/lierizhuoxin_repaired/source.json)<br>[解析台词](../../../outputs/film_expansion/llm_repair_20261016/work/lierizhuoxin_repaired/script/parsed.json)<br>[完整场次正文](../../../outputs/film_expansion/llm_repair_20261016/work/lierizhuoxin_repaired/script/scenes.json) | 584 条解析台词、143 个场次。 |
| 2 OCR 规则整理 | [逐帧识别](../../../outputs/film_expansion/llm_repair_20261016/work/lierizhuoxin_repaired/transcripts/segments.json)<br>[保留/排除框及投票](../../../outputs/film_expansion/llm_repair_20261016/work/lierizhuoxin_repaired/transcripts/ocr/cleanup.json)<br>[原始候选](../../../outputs/film_expansion/llm_repair_20261016/work/lierizhuoxin_repaired/transcripts/merged.json)<br>[规则疑点](../../../outputs/film_expansion/llm_repair_20261016/work/lierizhuoxin_repaired/transcripts/ocr/pending.json) | 244 次采样，26 条候选；此时尚未调用 OCR LLM。 |
| 3 剧本与 OCR LLM | [规则基线](../../../outputs/film_expansion/llm_repair_20261016/work/lierizhuoxin_repaired/script/rule_matches.json)<br>[候选场次、连续输入、返回及引用检查](../../../outputs/film_expansion/llm_repair_20261016/work/lierizhuoxin_repaired/script/semantic_review.json)<br>[带剧本的 OCR 疑点核对](../../../outputs/film_expansion/llm_repair_20261016/work/lierizhuoxin_repaired/transcripts/ocr/llm_review.json)<br>[核对后的文字及关联](../../../outputs/film_expansion/llm_repair_20261016/work/lierizhuoxin_repaired/script/cleaned_ocr.json)<br>[文本复核后的时间线](../../../outputs/film_expansion/llm_repair_20261016/work/lierizhuoxin_repaired/script/timeline.json) | OCR LLM 只处理“你哪的”，实际收到第 19 场全文与相邻 10 条字幕，未输出整个剧本。 |
| 4 联合音频定位 | [联合窗口与状态](../../../outputs/film_expansion/llm_repair_20261016/work/lierizhuoxin_repaired/alignment/groups.json)<br>[逐条分配的时间对齐信号](../../../outputs/film_expansion/llm_repair_20261016/work/lierizhuoxin_repaired/alignment/timeline.json) | 重点核对 utterance_000008/000009；search start/end 不等于发音边界。 |
| 5 匿名定位与身份 | [逐帧框、轨迹及裁剪](../../../outputs/film_expansion/llm_repair_20261016/work/lierizhuoxin_repaired/candidates/visual.json)<br>[独立参照、逐候选相似度和簇](../../../outputs/film_expansion/llm_repair_20261016/work/lierizhuoxin_repaired/faces/identity.json)<br>[全部匹配/未匹配人脸](../../../outputs/film_expansion/llm_repair_20261016/work/lierizhuoxin_repaired/review/identity_accuracy.md)<br>[人工真值填写表](../../../outputs/film_expansion/llm_repair_20261016/work/lierizhuoxin_repaired/review/identity_accuracy.json) | 没有使用台词共现命名；命名正确不等于验证正在开口。 |
| 6 安全切片 | [最终规格、词范围及裁剪](../../../outputs/film_expansion/llm_repair_20261016/work/lierizhuoxin_repaired/candidates/clips.json)<br>[无法切片的原因](../../../outputs/film_expansion/llm_repair_20261016/work/lierizhuoxin_repaired/candidates/pending.json)<br>[切点复核索引](../../../outputs/film_expansion/llm_repair_20261016/work/lierizhuoxin_repaired/review/cut.index.json) | 继续使用完整词、停顿和视觉范围；未增加 LLM 切点。 |
| 7 context | [context、预览和状态](../../../outputs/film_expansion/llm_repair_20261016/work/lierizhuoxin_repaired/annotations/final.json)<br>[实际/剧本来源](../../../outputs/film_expansion/llm_repair_20261016/work/lierizhuoxin_repaired/annotations/context_evidence)<br>[提示词、用量与缓存](../../../outputs/film_expansion/llm_repair_20261016/work/lierizhuoxin_repaired/annotations/cache) | 跨场次稳定性格 3～6 标签、完整场次情节概述、当前角色的情绪初稿。 |
| 8 复核与导出入口 | [同编号视频/原画面/WAV/context](../../../outputs/film_expansion/llm_repair_20261016/work/lierizhuoxin_repaired/review/README.md)<br>[实际解码音轨检查](../../../outputs/film_expansion/llm_repair_20261016/work/lierizhuoxin_repaired/reports/media_checks.json)<br>[未批准所以未发布](../../../outputs/film_expansion/llm_repair_20261016/work/lierizhuoxin_repaired/reports/export.json)<br>[全部复核文件路径](../../../outputs/film_expansion/llm_repair_20261016/work/lierizhuoxin_repaired/reports/status.json) | 先看片听音，再填 JSON；没有运行后续 preprocess。 |

OCR 截图与逐帧缓存仍在 `transcripts/ocr/<signature>/crops/`、`samples.jsonl`、`summary.json`；联合音频窗口在 `audio/joint_*.wav`，原片混合音轨为 `audio/source.wav`。每个最终预览目录含 `<clip_id>.mp4`、`<clip_id>_original.mp4`、`<clip_id>.wav`、`context.json`。复核入口可直接阅读 context，无需先打开 JSON。

## 尚需人工确认

- 身份：全部候选中的误认、漏认及同角色多簇情况。请同时检查未匹配项，不只检查有名字的簇。参照与部分测试画面重合，结果不能外推至整片。
- 台词/切点：当前音频是否混入未写出的邻句，是否保留完整发言及合理停顿。长于 30 秒的发言拆分仍未在此样本中覆盖。
- 语义：第 57 场是否正确，两条 uncertain 是否应保留；本轮仍未覆盖大量真实 OCR 复杂噪声。
- context：当前情绪是否符合实际表演，性格是否稳定；文本 LLM 没有看实际表演，也不替代 preprocess 质量检查。

## 耗时、调用与验证

| 阶段 | 墙钟秒 |
|---|---:|
| prepare | 0.54 |
| transcribe | 55.55 |
| match | 100.13 |
| align | 13.94 |
| track | 118.78 |
| identify | 51.08 |
| select | 23.61 |
| annotate | 12.51 |
| export | 0.00 |

阶段合计 376.13 秒，计时含媒体编码与模型运行，不是纯 LLM 耗时。实际调用分布：{'script_match': 4, 'ocr_cleanup': 1, 'emotion': 2, 'scene': 1, 'traits': 1}；用量 {'prompt_tokens': 39632, 'completion_tokens': 3469, 'total_tokens': 43101, 'prompt_cache_hit_tokens': 1280, 'prompt_cache_miss_tokens': 38352}。

最终 4 个 MP4 均实际解码出非静音音轨：True。这仅确认音轨存在，不证明台词或听感已人工通过。

回归检查先在旧实现上得到 3 项失败（邻场漏召回、独立对齐重叠、可见听者被命名），修复后全部通过。全量 **829 passed / 1 skipped**；随后对语义复核再次运行的边界调整定向 **6 passed**。Ruff lint/format 与修改模块/测试的 Pyright 通过。日志与测试记录分别为实验根目录的 `run.log`、`tests.log`。

使用 diagnosing-bugs 技能完成复现与回归：[SKILL.md](/home/boon_zhu/.codex/skills/matt/engineering/diagnosing-bugs/SKILL.md)。

输入清单及解析配置保存在实验根目录 `input.json`、`config.yaml`。复现：

```bash
.venv/bin/python -m src.data.film_expansion pipeline=film_expansion \
  pipeline.film_expansion.manifest=outputs/film_expansion/llm_repair_20261016/input.json \
  pipeline.film_expansion.work_root=outputs/film_expansion/llm_repair_20261016/work \
  pipeline.film_expansion.export_root=outputs/film_expansion/llm_repair_20261016/exports \
  pipeline.film_expansion.allow_unreviewed_drafts=true
```

需要现有 GPU 与 DeepSeek 环境变量；CLI 返回 2 表示待人工复核。参照图片与 NPZ 目前指向此前人工确认素材的工作目录，路径与来源均在 input.json，整理旧工作区时需保留或迁移这些参照。
