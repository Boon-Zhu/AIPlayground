# 三部影片抽样验证

> 日期：2026-10-19。正式管线基线：`8c2fd7d`。实验调用 `FilmRunner` 的实际阶段，未替换模型结果，未导入人工批准；生产代码及配置保持基线。

本轮提供待人工复核的样本与失败记录，尚不能据此启动整片生产。语义匹配的批次处理问题在新影片中重现，最终候选的内容质量还需用户看片听音确认。

**人工入口：[三片复核总页](../../../outputs/film_expansion/three_film_20261019/README.md)。** 每部页面同时列出最终视频、同范围原画面、WAV、context、待定切点、全部台词以及可填写的 JSON 模板。人脸核查提供逐簇代表图、分页图与各角色余弦相似度。

## 实际执行范围

抽取 9 个区间、合计 390 秒，按少量抽帧选择目标角色、不同镜头和表演条件，并非随机统计抽样；不能外推整片产出率。

| 影片 | 原片区间（秒） | 本轮主角 |
|---|---|---|
| 唐人街探案2 | [[1385, 1430], [2390, 2435], [2990, 3035]] | 秦风、唐仁 |
| 我不是药神 | [[585, 630], [3465, 3510], [5755, 5800]] | 程勇 |
| 烈日灼心 | [[598, 628], [890, 935], [2985, 3030]] | 辛小丰、伊谷春 |

实际新增素材为《唐人街探案2》，使用对应的第二部剧本。用户明确确认候选 A 秦风、B 唐仁、C 程勇，每人两张，实际参照由已有 cs2_video 家族干净人脸及嵌入生成；《烈日灼心》复用已确认的辛小丰、伊谷春参照，并复制到本轮目录。

两部新片有中英双行字幕，中文字幕 ROI 使用 `[0.10, 0.80, 0.90, 0.91]`；《烈日灼心》使用 `[0.12, 0.80, 0.88, 0.96]`。保持 0.5 秒固定采样、4 个 OCR 工作线程、每实例 2 线程及原有质量阈值。

《唐人街探案2》含两条单声道音轨。1396～1408 秒短样本核验中，默认取音与第一音轨 PCM 完全相同，两轨均转写为同段中文对白；正式流程继续使用 OCR，ASR 仅作这次音源预检。[记录](../../../outputs/film_expansion/three_film_20261019/preflight/audio_validation.json)

## 数量、状态与实际检查

| 影片 | OCR 候选 | 匹配 ready / pending / excluded | 对齐错误 | 最终候选 | 待定切点 |
|---|---:|---|---:|---:|---:|
| 唐人街探案2 | 67 | 22 / 45 / 0 | 0 | 3 | 0 |
| 我不是药神 | 47 | 15 / 32 / 0 | 0 | 1 | 0 |
| 烈日灼心 | 36 | 24 / 12 / 0 | 0 | 2 | 9 |

待定切点按候选与发言的组合记录，可能与最终候选引用相同的台词，不能直接相加作为独立发言数。最终候选均未批准，`export` 发布数为 0；这是复核门的预期状态，不是成功交付训练数据。

### 唐人街探案2

- [片段与全部台词](../../../outputs/film_expansion/three_film_20261019/work/tangrenjie2/review/README.md)；[人脸分页](../../../outputs/film_expansion/three_film_20261019/work/tangrenjie2/review/identity_pages.md)。
- 媒体音轨：6/6 个最终候选 MP4 有可解码非静音音轨；完整解码与同步检查错误数：0。
- 几何：检查 153 个片段相交帧，未覆盖目标脸框 0，与其他已检测脸相交 0；候选关联缺失 0。
- 最终候选角色：{'秦风': 3}；稳定性格标签数：{'clip_000001': 6, 'clip_000002': 6, 'clip_000003': 6}。
- 标注错误：[]；待定切点原因：`{}`。

- 区间 [1385, 1430]：OCR 26 条；匹配状态 {'pending': 17, 'ready': 9}；最终编号 ['clip_000001', 'clip_000002']。
- 区间 [2390, 2435]：OCR 29 条；匹配状态 {'pending': 16, 'ready': 13}；最终编号 ['clip_000003']。
- 区间 [2990, 3035]：OCR 12 条；匹配状态 {'pending': 12}；最终编号 []。
- 语义批次 0，涉及 16 条：utterance_000016: 原文引用不是逐字证据。
- 语义批次 2，涉及 16 条：utterance_000028: 原文引用缺少可核验的角色及原句; utterance_000029: 原文引用缺少可核验的角色及原句。
- 语义批次 4，涉及 12 条：标注依据 50710 字符超过预算，需要显式分批，不截断 JSON 或剧本。

### 我不是药神

- [片段与全部台词](../../../outputs/film_expansion/three_film_20261019/work/yaoshen/review/README.md)；[人脸分页](../../../outputs/film_expansion/three_film_20261019/work/yaoshen/review/identity_pages.md)。
- 媒体音轨：2/2 个最终候选 MP4 有可解码非静音音轨；完整解码与同步检查错误数：0。
- 几何：检查 46 个片段相交帧，未覆盖目标脸框 0，与其他已检测脸相交 0；候选关联缺失 0。
- 最终候选角色：{'程勇': 1}；稳定性格标签数：{'clip_000001': 6}。
- 标注错误：[]；待定切点原因：`{}`。

- 区间 [585, 630]：OCR 27 条；匹配状态 {'pending': 16, 'ready': 11}；最终编号 ['clip_000001']。
- 区间 [3465, 3510]：OCR 20 条；匹配状态 {'pending': 16, 'ready': 4}；最终编号 []。
- 区间 [5755, 5800]：OCR 0 条；匹配状态 {}；最终编号 []。
- 语义批次 0，涉及 16 条：utterance_000001: 引用剧本包含不同说话人; utterance_000002: 引用剧本包含不同说话人; utterance_000009: 原文引用不是逐字证据; utterance_000011: 原文引用不是逐字证据。
- 语义批次 2，涉及 16 条：utterance_000043: 原文引用缺少可核验的角色及原句。

### 烈日灼心

- [片段与全部台词](../../../outputs/film_expansion/three_film_20261019/work/lierizhuoxin/review/README.md)；[人脸分页](../../../outputs/film_expansion/three_film_20261019/work/lierizhuoxin/review/identity_pages.md)。
- 媒体音轨：4/4 个最终候选 MP4 有可解码非静音音轨；完整解码与同步检查错误数：0。
- 几何：检查 98 个片段相交帧，未覆盖目标脸框 0，与其他已检测脸相交 0；候选关联缺失 0。
- 最终候选角色：{'辛小丰': 2}；稳定性格标签数：{'clip_000001': 6, 'clip_000006': 6}。
- 标注错误：[]；待定切点原因：`{'no_complete_word': 4, 'unsafe_start': 2, 'unsafe_end': 2, 'too_short': 1}`。

- 区间 [598, 628]：OCR 10 条；匹配状态 {'ready': 10}；最终编号 ['clip_000001']。
- 区间 [890, 935]：OCR 18 条；匹配状态 {'pending': 12, 'ready': 6}；最终编号 []。
- 区间 [2985, 3030]：OCR 8 条；匹配状态 {'ready': 8}；最终编号 ['clip_000006']。

几何检查依据已有检测结果，不能发现原检测器漏掉的人脸；音轨非静音不证明台词完整、角色正在发言或情绪描述正确。角色参照被确认，也不等于本轮所有自动簇命名已核查。

## 本轮发现与后续边界

语义匹配目前先验证整批返回，批内一条引用不合格会让整批标记 `semantic_review_failed`；候选场次召回与邻场扩展也可能让材料超过 48,000 字符预算。保守暂缓避免错误材料进入后续，但会连带损失同批其他候选，因此阶段状态 complete 不等于所有台词处理成功。

《唐人街探案2》的 utterance_000024（约 1423 秒）与 utterance_000050（约 2427 秒）被剧本匹配为唐仁，而重叠可见候选参照匹配为秦风，因此没有因画面中出现秦风就强行赋予唐仁台词。这是身份与发言分离的实际记录，仍需人工核对台词和人物。没有命中同名视觉候选，不等于角色一定未出镜，也可能是漏检或参照匹配失败；未审核簇名的隔离草稿还会比批准后的结果更保守。

《烈日灼心》clip_000006 也需重点复核：当前台词为“这么多年其实每天都没”，下一条 utterance_000034“都没指望还有明天”同样已识别且 ready，并非后句漏识别。两条对齐发音之间约有 4.40 秒间隔，超过现有 continuity_pause=0.8 秒，因而分别组织发言；是否应跨这一停顿保留完整表演，需要听音看片确认，不能仅凭完整词检查认定语义及表演完整。

本轮不改阈值、不绕过引用核验、不用人工真值填补自动结果。建议优先修复按实际输入预算拆批与单条失败隔离，再重跑同一清单比较影响；最终切点是否需要调整仍以用户核查为准。

本轮运行正式影片脚本的 prepare→export，并额外检查实际预览媒体；未运行 preprocess / Blendshape 提取、未替换角色旧素材、未修改训练划分。不能将脚本运行到 export 等同于宏观方案节点 I 的全部准入通过。

自动 cut 复核说明为 6 个安全候选提供了尚未生成的 cuts 目录链接。本轮仅在实验 Markdown 中将其改为对应实际最终预览，未修改复核 JSON、索引或生产代码；修正记录为实验根目录 review_link_repairs.json。最终 29 个 Markdown 文件共 1,056 个本地链接检查无缺失，见 link_checks.json。

## 各环节产物及人工操作

以下位置均相对于 `outputs/film_expansion/three_film_20261019/work/<film_id>/`；film_id 为 `tangrenjie2`、`yaoshen`、`lierizhuoxin`。各片复核页给出可点击链接。

| 环节 | 实际阶段 | 产物 | 核查重点 |
|---|---|---|---|
| 1 | prepare | source.json、script/parsed.json、script/scenes.json | 媒体版本、角色、完整场次原文 |
| 2 | transcribe | transcripts/segments.json、transcripts/ocr/cleanup.json、transcripts/merged.json | 原始 OCR、规则投票、背景字符排除 |
| 2/3 | match | transcripts/ocr/llm_review.json、script/semantic_review.json、script/timeline.json | OCR LLM 修改依据、连续台词候选场次、引用错误、最终说话人 |
| 4 | align | alignment/groups.json、alignment/timeline.json | 联合音频范围、原片坐标时间对齐信号、对齐失败 |
| 5 | track/identify | candidates/visual.json、faces/identity.json | 轨迹、固定框子区间、独立参照匹配及未知簇 |
| 6 | select | candidates/selection_visual.json、candidates/clips.json、candidates/pending.json | 连续轨迹重组、实际切点、完整词、未通过原因 |
| 7 | annotate | annotations/final.json、review/clips/<编号>/<签名>/ | 同编号 mp4、_original.mp4、WAV、context.json |
| 8 | export / 本轮核查 | reports/export.json、reports/media_checks.json、reports/decoded_media_checks.json、reports/geometry_checks.json | 待复核、发布 0、实际媒体与逐帧检查 |
| 覆盖审计 | 本轮核查 | reports/utterance_coverage.json | 每条台词的状态、身份候选、最终及待定片段关联 |

填写意见时打开各片 `review/README.md` 中‘人工填写哪个文件’列出的 `clip_<签名>.json`、`cut_<签名>.json`、`text_<签名>.json`，只改已有字段值。无需重写键名、角色名或手工寻找目录签名；不要修改 `*.index.json` 或直接编辑 `decisions.json`。本轮不自动导入填写内容。

人脸准确率统计可填写 `review/identity_accuracy.json` 的 expected_character_name 和 notes，未填前不报告准确率；图表仅覆盖成功提取嵌入的候选，不能据此计算全流程人脸检出率，未嵌入及过短轨迹另见 faces/identity.json 与 candidates/visual.json。正式簇命名复核仍使用 `cluster_*.json` 或命名批次模板。反馈也可直接采用‘影片名 + 编号 + 问题’。

## 实测墙钟与复现

主流程约 34 分 34 秒（首个 prepare 至最后 export，包含复核素材编码，不含前期抽帧、参照与音轨预检及后续产物检查）。下表使用 state.json 内部阶段计时，不含输入签名计算与阶段后的清理，外层调用耗时见日志 DONE 行。

| 阶段 | 唐人街探案2（秒） | 我不是药神（秒） | 烈日灼心（秒） |
|---|---:|---:|---:|
| prepare | 0.68 | 0.67 | 0.39 |
| transcribe | 108.71 | 184.18 | 57.62 |
| match | 350.39 | 273.96 | 156.56 |
| align | 7.21 | 1.54 | 2.48 |
| track | 296.92 | 222.72 | 145.12 |
| identify | 86.69 | 57.83 | 54.99 |
| select | 1.05 | 0.41 | 9.97 |
| annotate | 18.02 | 6.95 | 14.05 |
| export | 0.01 | 0.01 | 0.01 |

| 影片 | LLM 调用类型与次数 | prompt / completion tokens |
|---|---|---|
| 唐人街探案2 | {'ocr_cleanup': 5, 'script_match': 4, 'emotion': 3, 'scene': 2, 'traits': 1} | 83440 / 7032 |
| 我不是药神 | {'script_match': 4, 'scene': 1, 'ocr_cleanup': 3, 'emotion': 1, 'traits': 1} | 39947 / 5553 |
| 烈日灼心 | {'emotion': 2, 'ocr_cleanup': 3, 'script_match': 4, 'scene': 2, 'traits': 1} | 42932 / 4563 |

match/identify 的墙钟包含复核视频编码，不能直接作为 LLM 或 ArcFace 推理耗时。抽样 OCR 仍顺序解码到最后选定区间，包含中间未选画面的解码开销；转录阶段还提取完整原片音轨，不能按本轮样本时长线性推算整片成本。逐片配置、来源签名、阶段状态和运行日志均保留；没有复用旧片段的上游结果。

[实验根目录与运行日志](../../../outputs/film_expansion/three_film_20261019/README.md) · [实际日志](../../../outputs/film_expansion/three_film_20261019/run.log) · [统计](../../../outputs/film_expansion/three_film_20261019/validation_summary.json) · [结构检查](../../../outputs/film_expansion/three_film_20261019/summary.json)

```bash
HF_HUB_OFFLINE=1 PYTHONPATH=. .venv/bin/python outputs/film_expansion/three_film_20261019/run_validation.py
```

需本地 CUDA 与既有 DeepSeek 配置；默认复用本轮有效阶段缓存。原片、原剧本及其他实验产物保持不变。
