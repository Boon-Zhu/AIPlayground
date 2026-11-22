# 三片试跑产出复核

2026-11-18 复核 10 月 19 日的三片、9 段、390 秒产出。6 个最终候选中发现了实际换镜和角色标注依据错误。人工作出的片段结论仍以原反馈为准，整片生产继续暂停。[人工二审片单](/home/boon_zhu/project/transformer_demo/outputs/evidence/film_expansion/three_film_review_20261118/README.md) · [原批次总页](/home/boon_zhu/project/transformer_demo/outputs/film_expansion/three_film_20261019/README.md)

## 之前复核到了哪里

- 10 月 16 日的“第二轮完整试跑”是《烈日灼心》122 秒修复轮。用户核过人脸与两个最终片段。10 月 17 日复用上游、重跑切片后得到 5 个候选。这两组片段编号都局限于各自批次。[修复轮](film-llm-repair-trial.md) · [切片产出修复](film-cut-yield-repair.md)
- 10 月 19 日另跑三片。原报告核查了阶段完成情况、媒体解码、已检测脸框的几何关系、逐台词关联、失败批次及少数具体片段。[当日验证](three-film-validation.md)
- 10 月 22 日已有人工看片反馈。《唐人街探案2》的三个成片噪声较大，秦风有一个簇漏命名；低清是用户当时的判断。《烈日灼心》`clip_000006` 因剧情中有人撞到辛小丰而中断，用户接受这一表现。《我不是药神》`utterance_000006/008` 的宽窗混有相邻内容，`000026` 的宽窗末尾切到吕受益。此次复核查回了这两条原始对话。此次二审反馈前，三片 150 条文本、31 个簇、6 个最终片段的签名表均无人工状态，154 行逐脸真值为空。口头反馈与正式批准各自保留。

## 本次覆盖

### 随机样本的人工二审结果

6 项反馈已收齐。最终候选中，第 1 项《唐人街探案2》和第 2 项《我不是药神》的 `clip_000001` 均获用户通过；第 3 项《烈日灼心》`clip_000001` 经人工确认尾部换人。第 2 项的看片结论与下文所列程勇性格标签的输入来源问题分别记录。

第 4、5 项都是带声原画宽窗。用户确认唐探 `utterance_000034` 中秦风与宋义都在画面中发言，`utterance_000024` 中唐仁与秦风都在画面中发言。第 6 项烈日 `candidate_000200 × utterance_000005` 中，用户看到说话人持续在画面中，额头和眼部有兜帽阴影。记录中的发音从 609.280 秒开始，该候选轨迹到 609.704 秒才开始；人工观察把这里的问题缩小到人物已入画、自动轨迹覆盖不足，成因尚待核实。[原片单与逐项意见](/home/boon_zhu/project/transformer_demo/outputs/evidence/film_expansion/three_film_review_20261118/README.md)

后续验证暂时排除《唐人街探案2》。用户判断当前片源的低分辨率使人脸裁切后模糊，影响检出与身份匹配。本轮统计仍覆盖当时实际处理的三片。

### 三片产出数量

三份原片及剧本的 SHA-256 均与批次记录一致。下表按台词编号去重；一段成片可以包含多条台词。视觉重叠按既有同名参照候选统计，发言者是否在开口仍须结合原声与镜头判断。

| 影片 | OCR 台词 | 匹配 ready / pending | ready 中的目标角色 | 其中有同名候选重叠 | 进入成片的台词 | 最终片段 | 待定切点组合 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 唐人街探案2 | 67 | 22 / 45 | 17 | 4 | 4 | 3 | 0 |
| 我不是药神 | 47 | 15 / 32 | 8 | 1 | 1 | 1 | 0 |
| 烈日灼心 | 36 | 24 / 12 | 21 | 10 | 2 | 2 | 9 |
| 合计 | 150 | 61 / 89 | 46 | 15 | 7 | 6 | 9 |

### OCR、剧本与时间对齐

- 查阅了全部 150 条台词各自的代表字幕图，以及没有归入候选的 408 个采样区域。《唐人街探案2》`utterance_000028` 的原图是“说了我半天”，时间线漏掉了“说”。《我不是药神》5755–5800 秒的 90 张字幕区域没有对白字幕，两个 OCR 字串来自背景。本次另用本地 Qwen3-ASR 0.6B 对这 45 秒原声分三段转写，只返回感叹声；这段没有足够证据评估对白召回率。[唐探原图](/home/boon_zhu/project/transformer_demo/outputs/film_expansion/three_film_20261019/work/tangrenjie2/transcripts/ocr/4677d1900d0aeeec62b123c1c43f2a3ab075dedab6e056e6735afc4d6defd459/crops/sample_00095.jpg)
- 89 条 pending 中，64 条落在四个引文校验失败的批次，错误信息直接点名 8 条，同批另有 56 条一起暂缓；12 条所在批次超过输入预算；其余 13 条是语义匹配明确返回不确定。56 条的逐条可用性仍未知。[唐探批次](/home/boon_zhu/project/transformer_demo/outputs/film_expansion/three_film_20261019/work/tangrenjie2/script/semantic_review.json) · [药神批次](/home/boon_zhu/project/transformer_demo/outputs/film_expansion/three_film_20261019/work/yaoshen/script/semantic_review.json)
- 61 条 ready 的引文均可在指定场次找到，但有引文支持不了具体发言。《唐人街探案2》第 24 场的 `000044/045` 两次“唐仁”都记为唐仁自报姓名，原片英文字幕分别为陈述和反问；`000046`“是呀”引用宋义“唐仁？没听说过啊！”。这处肯定回答与所引原句的含义相冲突，实际说话人宜连看 `044–047`。[匹配时间线](/home/boon_zhu/project/transformer_demo/outputs/film_expansion/three_film_20261019/work/tangrenjie2/script/timeline.json)
- 16 个联合对齐组覆盖 61 条 ready。385 个字符时间项中，37 个起止相同，涉及 30 条台词；385 项的 score 均为 1.0。《我不是药神》`000046`“勇哥”在 3505.0 秒采到字幕，对齐却落在 3503.90–3503.98 秒，早于本条搜索窗的起点 3504.0 且仍是前一个人的镜头。相邻重复台词值得连听。零时长字也出现在唐探 `clip_000003`、药神 `clip_000001`、烈日 `clip_000001`，仅凭字符长度无法判定成片截字。[药神对齐](/home/boon_zhu/project/transformer_demo/outputs/film_expansion/three_film_20261019/work/yaoshen/alignment/timeline.json)

### 人脸、切点与实际媒体

- 查阅 10 张参照、154 张成功提取嵌入的代表图，以及四个无成片区间各 9 帧。46 条目标角色 ready 台词中有 31 条没有同名参照候选重叠。人物在画外、漏检、短轨和身份未命中都可能留下这样的记录，现有材料无法把这 31 条折算为漏检率。《我不是药神》`candidate_000140` 的代表图实际是墙上圆钟，却被保留为可用人脸并分到未知簇；该钟在最终裁剪之外。[圆钟代表图](/home/boon_zhu/project/transformer_demo/outputs/film_expansion/three_film_20261019/work/yaoshen/review/faces/candidate_000140.jpg)
- 《唐人街探案2》`candidate_000093/095/096` 是同场黄镜片男子，与原画中的唐仁外观一致，相似度分别为 0.2971、0.2736、0.2682，均未命名。《烈日灼心》`cluster_000009` 的三张同行者照片刚越过 0.30，被建议为伊谷春；第 71 场剧本在这一位置写的是杨自道，仍需结合人物参照核名。[唐探相似度](/home/boon_zhu/project/transformer_demo/outputs/film_expansion/three_film_20261019/work/tangrenjie2/review/identity_accuracy.md) · [烈日人脸页](/home/boon_zhu/project/transformer_demo/outputs/film_expansion/three_film_20261019/work/lierizhuoxin/review/identity_pages.md)
- 逐帧浏览全部 6 个裁剪预览，共 290 帧，并将 6 个同范围原画预览与原片画面逐帧比对。**《烈日灼心》`clip_000001` 尾部混入另一个人。** 第 21/23 帧仍是辛小丰；第 22、23 帧已换成戴兜帽的人，对应原片 599.412、599.454 秒。记录词尾为 599.200，片段终点为 599.500，错镜发生在尾部留白。`candidate_000001` 穿过换镜，原几何检查仍报 0 个未覆盖帧。其余五条逐帧浏览未见相同的主体切换。[换镜前后六帧](/home/boon_zhu/project/transformer_demo/outputs/evidence/film_expansion/three_film_review_20261118/lierizhuoxin_clip_000001.jpg) · [原几何检查](/home/boon_zhu/project/transformer_demo/outputs/film_expansion/three_film_20261019/work/lierizhuoxin/reports/geometry_checks.json)
- 对 6 份 WAV 和 12 个 MP4 的音轨，分别取首尾波形与原片第一音轨相关匹配，位置偏差均在 0.4 毫秒内。另将 6 份最终 WAV 独立送入本地 Qwen3-ASR 0.6B，使用中文、不给剧本提示。忽略标点后有四条与成片文字一致；唐探 `003` 多识别了一个重复的“还”，烈日 `001` 把“张所”识成“张总”。这两处保留为听音分歧。药神 `utterance_000006` 的旧宽窗转写含“老板”，`000008` 的旧宽窗也听取了前后相邻内容，与此前人工反馈一致。药神 `000026` 的发音记录为 626.04–627.08 秒，该条没有生成成片。
- 核对了《烈日灼心》9 条待定组合及对应原画。其中 `clip_000002/003/004/005/007` 有切点模板和裁剪预览，另四条因 `no_complete_word` 仅能通过候选和台词配对定位：`candidate_000200/039/075/165` 分别对应 `utterance_000005/012/023/035`。6 个最终候选的 `cut.index.json` 仍指向缺失的切点目录；原片复核页和本次片单链接到实际媒体。[待定组合](/home/boon_zhu/project/transformer_demo/outputs/film_expansion/three_film_20261019/work/lierizhuoxin/candidates/pending.json)

唐探 `utterance_000024` 发音期间，1424.033、1424.900 秒均可见唐仁与秦风同框，管线缺少唐仁的同名候选。药神 `utterance_000026` 对齐时段内抽取的三帧可见程勇，而重叠的候选记录是 6 条短轨和 1 条裁剪碰撞。烈日的 9 条待定均未找到足以直接放行的证据，其中 `clip_000003` 的“拿出来”和下一句“抱头”的对齐间隔仅 40 毫秒，值得人工判断前一句能否独立保留。[唐探片段与全部台词](/home/boon_zhu/project/transformer_demo/outputs/film_expansion/three_film_20261019/work/tangrenjie2/review/README.md) · [烈日待定切点与预览](/home/boon_zhu/project/transformer_demo/outputs/film_expansion/three_film_20261019/work/lierizhuoxin/review/README.md)

### 角色概述、对话上下文与导出

- 六份预览 context 与最终标注逐条相同。四份的前后对话都取自本轮观测。唐探 `clip_000002` 的后两句、烈日 `clip_000001` 的前两句来自剧本补充。六份情绪标注请求只读取文本，实际语气留给看片核对。
- **《我不是药神》`clip_000001` 的角色概述依据串角。** 程勇性格请求所用的 254 条剧本台词中，5 条属于程勇爸爸，3 条属于程勇前妻。例如“气死我了！”出自父亲，“算了，找律师聊吧”出自前妻。被污染的是实际模型输入；目前不能据此逐个判定哪项性格标签错误。[角色依据](/home/boon_zhu/project/transformer_demo/outputs/film_expansion/three_film_20261019/work/yaoshen/annotations/context_evidence/clip_000001.json) · [模型请求依据](/home/boon_zhu/project/transformer_demo/outputs/film_expansion/three_film_20261019/work/yaoshen/annotations/cache/ee59effc05412ebb343bfed6dd211994029b96250bfe42a1e4f1c63319ef5702.evidence.json)
- 《唐人街探案2》`clip_000003` 的场景概要写宋义自报排名约 1998。第 24 场中，宋义只说“一千多左右”，看手机报出 1998 的人是唐仁。[最终标注](/home/boon_zhu/project/transformer_demo/outputs/film_expansion/three_film_20261019/work/tangrenjie2/annotations/final.json) · [第 24 场原文所在文件](/home/boon_zhu/project/transformer_demo/outputs/film_expansion/three_film_20261019/work/tangrenjie2/script/scenes.json)
- 三份导出报告均为零发布。二审后，唐探、药神各有一个最终候选的片段模板已填 `approved`。正式管线尚未导入本轮意见。
