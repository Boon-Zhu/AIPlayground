# 《烈日灼心》和《我不是药神》切片产出复验

**人工验收结论：实物看片单中的 14 个候选实例已逐片核实，裁切全部合格。用户认为本次实验基本合格。** 三组分别有 7、4、3 个实例，两次《烈日灼心》试跑重复覆盖 3 条相同台词。[实际候选视频、对照原画和 WAV](/home/boon_zhu/project/transformer_demo/outputs/film_expansion/yield_review_20261118/acceptance/candidate-review.md)

## 人工看片与分场产出

用户另行查看了《烈日灼心》122 秒试跑“全部台词与排除项”中的 26 条记录，并按原片判断说话人是否入画、动作场面是否适合切片。[26 条台词与排除项](/home/boon_zhu/project/transformer_demo/outputs/film_expansion/llm_repair_20261016/work/lierizhuoxin_repaired/review/README.md)

| 场次 | 人工观察 | 产出判断 |
|---|---|---|
| 29 | 大量动作画面，整场几乎没有可用片段 | 可切机会很少 |
| 34 | 用户核查了该场 | 全部产出 |
| 19 | 有 5 条台词的说话人脸在画面中 | 实际产出 3 条，按这 5 条计为 60% |

在两片的 46 条目标台词中，实际成片完整覆盖 11 条；沿用本轮对齐与同名轨迹，具备整句裁剪条件的上界为 14 条。这两个工程指标都包含画外发言、跨镜或动作场面。评价场次产出时，应先由原片判断有多少可切机会。用户据上述样本判断本轮产出效率并不低。其余场次缺少逐条人工可切分母，未合算全片效率。

## 基线与计数口径

《烈日灼心》122 秒试跑原为 2 个最终候选，10 月 17 日的切片修复已增至 5 个。基线采用已有修复后的 5 个。另两组分别有 2 个和 1 个最终候选。两次《烈日灼心》试跑的原片 598–628 秒完全重叠，包含 10 条相同字幕和一个重复片段。[既有切片修复](film-cut-yield-repair.md)

按原片 SHA-256、字幕首次和末次出现时间及文字去重，保留 99 条独立字幕记录。基线的 39 条为已匹配的目标角色台词，另有 46 条匹配待定、12 条其他角色和 2 条已排除记录。冻结分母始终为 39，另以新增匹配的目标角色台词扩充第二个分母。每条台词在同一片段内保留其全部发音文字才计数；整句、局部保留、多条合成一片分别登记。分母含镜外发言和跨镜台词；全量可制作的真实条数尚无人逐句判定。[冻结清单](/home/boon_zhu/project/transformer_demo/outputs/film_expansion/yield_review_20261118/acceptance/frozen.json)

基线重放实际执行三个工作根的选择、标注和导出，复现 5、2、1 个预览，发布均为零。去重后共覆盖 7/39 条整句；其中《烈日灼心》“张 张所”的末尾换人已经人工确认，剔除后为 6/39。余下 32 条中，2 条全程有同名可用轨迹，8 条仅在部分发音时间有同名可用轨迹，19 条发音时有其他或未知视觉候选，3 条没有相交候选。[逐句覆盖](/home/boon_zhu/project/transformer_demo/outputs/film_expansion/yield_review_20261118/acceptance/baseline_coverage.json) · [发音区间与视觉轨迹账本](/home/boon_zhu/project/transformer_demo/outputs/film_expansion/yield_review_20261118/acceptance/historical_loss.json)

## 剧本匹配与真实音频对齐

《我不是药神》原先任一条引用核验失败都会使该批其他台词一起暂缓。逐条核验后，保持原始观察、剧本和模型缓存，匹配 ready 从 15 条增至 38 条，其中程勇从 8 条增至 15 条，新增编号为 004、005、012、013、040、041、042。原先引用冲突的 001 继续暂缓。一次 OCR 请求因输入随匹配结果改变而缺少完全相同的历史响应，涉及的 030、035、037 均保留待定。两次《烈日灼心》的匹配结果未新增目标台词。扩展分母由 39 增至 46。[药神匹配复验](/home/boon_zhu/project/transformer_demo/outputs/film_expansion/yield_review_20261118/text/match/yaoshen/replay.json)

药神的 38 条 ready 台词进入正式对齐入口，共 9 个组。8 组实际重新调用本地 Qwen3-ForcedAligner，使用生产配置的 CUDA、bfloat16，单个输入音频窗为 3–25.5 秒。另 1 组使用相同输入签名的历史缓存。三个工作根的组级错误数均为零。匹配和对齐的增量是否变成成片，仍须在选择和媒体阶段逐条记账。[对齐执行日志](/home/boon_zhu/project/transformer_demo/outputs/film_expansion/yield_review_20261118/acceptance/combined-align-gpu.log)

## 从原片重新生成候选

三组均从原片重新逐帧运行 MediaPipe 检测、轨迹关联、固定框拆分和独立参照匹配，随后在完整的新匹配及对齐时间线上运行选择。用于扫描视觉数据的逐条范围在本次匹配前后相同。暗场换镜增加了对足够面积亮暗布局反转的判断；轨迹拆框可使用与最终裁剪相同的边距回退，每次回退都重新校验目标覆盖和与其他脸的交集。[原生视觉执行记录](/home/boon_zhu/project/transformer_demo/outputs/film_expansion/yield_review_20261118/visual/native.log)

复验保留各历史批次的影片 manifest、时间范围、字幕 ROI 及已确认角色参照，视觉回放在历史配置上显式启用当前默认的暗场换镜判据，选择与媒体阶段使用当前默认管线配置并允许隔离草稿。另行测试老快照缺少新增字段时的行为：10 月 16 日原配置仍按独立轨迹切片，补齐默认配置后才会应用后续的连续轨迹合并。历史的两片结果与上述新配置结果分别记录。

| 影片或计数口径 | 基线完整覆盖 | 本次完整覆盖 |
|---|---:|---:|
| 烈日灼心，31 条目标台词 | 6/31 | 8/31 |
| 我不是药神，初始 8 条，另恢复 7 条 | 1/8 | 3/15 |
| 两片，固定分母 | 7/39（17.9%） | 9/39（23.1%） |
| 两片，计入新增目标台词 | 7/39（17.9%） | 11/46（23.9%） |
| 两片，全部可定位字幕观测 | 7/99 | 11/99 |

旧有 7 条的文字覆盖均保留。烈日新增“没见人啊”“你们都协警吧”，两句均能追踪到戴兜帽的说话人。药神新增饭桌段的“认识大家算是缘份一场”和“你们叫我一声勇哥”。前一片段关联台词 040、041，其成片文字只完整保留 041；040 发音期间镜头切到其他人。药神 026“你赶紧走吧”仍缺少可贯穿发音的同名轨迹。两片候选的裁切人工结论见上文。[药神新增台词发音阶段的原画](/home/boon_zhu/project/transformer_demo/outputs/film_expansion/yield_review_20261118/acceptance/speech_frames/added_yao.jpg) · [逐句新旧覆盖](/home/boon_zhu/project/transformer_demo/outputs/film_expansion/yield_review_20261118/acceptance/combined_coverage.json)

《烈日灼心》122 秒批次有 7 个候选，120 秒批次有 4 个，药神 135 秒批次有 3 个。烈日两批重合的三句使用同一原片范围，共计 11 条独立整句。14 组实物候选各有裁剪视频、同范围原画和 WAV，28 个 MP4 均经完整音视频解码，14 个 WAV 均有非零信号。裁剪视频共解码 574 帧，对应视觉记录内的 584 个相交帧均覆盖目标框、与其他已检测脸框无交集。工程核查另抽取了每段首尾及中间共 7 个位置，对照原画与裁剪。

已知错镜“张 张所”的新规格为 598.412–599.412 秒。两个批次的原画预览逐帧回查原片，末帧均对应 599.370 秒，599.412 秒开始的兜帽人镜头均未落入片尾。按已知错镜扣减，固定分母可从原有的 6/39 与现在的 9/39 对照。[对应原片时间与逐帧差值](/home/boon_zhu/project/transformer_demo/outputs/film_expansion/yield_review_20261118/acceptance/corrected_shot.json)

本次选择在三个独立工作根分别得到 7、4、3 个候选。审计使用精确匹配的已有模型响应；正常 `annotate` 在各自的首个缺失响应处停止，**三个工作根的新完整 context 数均为 0**。另行逐片运行缓存诊断，14 项都缺少完整响应，再按实际选段规格独立编码了上述复核媒体。此次没有新增外部模型请求、已发布片段或 preprocess 输入。[执行和离线标注边界](/home/boon_zhu/project/transformer_demo/outputs/film_expansion/yield_review_20261118/acceptance/combined-final.log)

## 50% 与本轮暂停位置

在 46 条扩展目标台词中，11 条有整句候选。另 3 条存在覆盖全部发音的同名轨迹，但烈日“头儿”“抱头”的时长或可用余量不足，药神“价格差二十倍啊”紧接“滚滚滚”，两句的对齐时间没有安全停顿。其余 32 条中，10 条的同名轨迹只覆盖部分发音，20 条在发音时有视觉候选却无同名可用轨迹，2 条没有重叠候选。该分类依据现有记录，“无同名轨迹”同时可能涉及画外发言、镜头切换、检测断裂或身份匹配失败。[逐条损失账本](/home/boon_zhu/project/transformer_demo/outputs/film_expansion/yield_review_20261118/acceptance/combined_loss.json)

即使 3 条都能交付，扩展口径也只有 **14/46（30.4%）**，冻结口径至多 **11/39（28.2%）**。超过 50% 分别要达到 24/46、20/39，仍需为至少 10 条或 9 条缺少完整轨迹的发言补充可验证证据。真正的镜外对白和中途换镜仍受单人连续画面约束。继续明显提高整句覆盖，需要改变上游的人脸检出、遮挡与短轨身份求证，并区分镜外发言；单改切点的收益已不足以接近目标。本轮按“需要较大变动”的条件暂停。[逐句必要条件与上界](/home/boon_zhu/project/transformer_demo/outputs/film_expansion/yield_review_20261118/visual/limits_summary.json)

## 复核报告中的其他问题

视觉专项还在 22 个困难帧上比较了原检测、水平翻转、局部对比度增强和较低检测置信阈值。药神 615.2–618.0 秒的 5 个侧脸样本，四种方式都没检出程勇；增强画面和降低阈值还各引入一处背景误检。烈日戴帽者在 609.28、609.48、609.60、609.72 秒已有检测，609.60 秒另一个脸框靠近目标，原生轨迹仍在 609.662–609.704 秒出现缺口。这样的片段需要逐帧判断人物和遮挡；本轮没有将这几个变体设为默认。[困难样例的检测对照与原画](</home/boon_zhu/project/transformer_demo/outputs/film_expansion/yield_review_20261118/visual/README.md>)

- 《我不是药神》程勇性格标注的原始台词依据由 254 行改为 227 行，包括明确标为程勇的 212 行和可由动作署名规则识别的 15 行。“程勇爸爸”5 行和“程勇前妻”3 行均已剔除。部分动作或语气写进署名且缺少明确分隔符的台词会保守舍弃。核验的是模型输入；新一轮性格标签还需重新标注。[实际输入的增删明细](/home/boon_zhu/project/transformer_demo/outputs/film_expansion/yield_review_20261118/text/evidence_review/summary.json)
- 复核新增逐条发音原声页，列出当前台词的对齐起止和对应 WAV，可与原画宽窗交叉核听。本轮 22、24、38 条 ready 台词均生成了音频。该页揭示时间定位；药神相邻“勇哥”的异常对齐、单个零时长字符仍需单独解决。例中药神 026 的宽窗包含邻人，独立 WAV 则覆盖更新后的发音区间。[药神逐句发音与宽窗](/home/boon_zhu/project/transformer_demo/outputs/film_expansion/yield_review_20261118/acceptance/combined/yao135/yaoshen/review/alignment.md)
- 有切点提议的待定项和安全候选都生成对应的原画预览，复核素材按原片、时间范围、编码配置和实际裁剪框复用。完全没有完整词的组合仍登记于 `candidates/pending.json`，不伪造可播放的独立切片。角色身份漏检、非人脸假阳性、仅靠剧本引用误判某次发言等问题仍保留在原批次的问题台账中。[三片产出复核](three-film-output-review.md)

## 复现与工程核验

在本机用以下命令可从现存实验产物重算逐句覆盖、视觉上界和错镜帧数。验证工作树与媒体仓库使用绝对路径，脚本把派生的复验 JSON 写回本次独立实验目录。

```bash
main=/home/boon_zhu/project/transformer_demo
code=/home/boon_zhu/project/transformer_demo.worktrees/feature-training
audit="$main/outputs/film_expansion/yield_review_20261118"
python3 "$audit/acceptance/measure.py" combined
python3 "$audit/acceptance/loss_ledger.py" combined
PYTHONPATH="$code" "$main/.venv/bin/python" "$audit/visual/upper_bound.py"
"$main/.venv/bin/python" "$audit/acceptance/verify_corrected_shot.py"
```

按最新版切点预览与模板实现重跑三组，候选数仍为 7、4、3。24 个切点原画链接和 84 个对齐 WAV 全部存在；84 份 WAV 合计约 2.74 MiB。编码中断恢复、缓存内容损坏、裁剪框或编码参数改变、旧配置缺少可选字段、未导入模板的 A→B→A 恢复均有回归覆盖。本次使用本机文件系统硬链接复用相同编码。

影片、字幕和原始数据契约的定向套件共 **62 项通过**。影片模块与相应测试通过 Ruff、格式检查，改动的生产模块和测试通过 Pyright。原生视觉与下游实物复验串行运行；后者的进程组峰值 RSS 为 1,362 MiB。[最终回放日志](/home/boon_zhu/project/transformer_demo/outputs/film_expansion/yield_review_20261118/acceptance/combined-verified.log) · [链接检查](/home/boon_zhu/project/transformer_demo/outputs/film_expansion/yield_review_20261118/acceptance/link_checks.json) · [测试结果](/home/boon_zhu/project/transformer_demo/outputs/film_expansion/yield_review_20261118/acceptance/pytest-final.log) · [类型检查](/home/boon_zhu/project/transformer_demo/outputs/film_expansion/yield_review_20261118/acceptance/pyright-delivery.log)
