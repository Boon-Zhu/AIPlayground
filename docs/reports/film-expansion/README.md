# 影片数据扩容实验系列

本目录收拢剧本辅助影片扩容的方向讨论、实现验收、OCR/ASR 探针、剧本与 LLM 试跑、切片修复及人脸求证。各报告保留写作时的时间、代码状态和产物路径，不用本页替代原文。

## 当前状态

- 宏观方向与[实现计划](../../plans/film-expansion-implementation-plan.md)已确认，首版 A～D 已有代码入口。
- 2026-10-14 首批 18 条人工验收未通过，整片试跑与批量生产暂停；没有批准或发布训练数据。
- 后续在隔离目录完成两轮 122 秒试跑。第二轮改用独立人脸参照与连续字幕联合对齐，用户已确认识别、人脸匹配和两个最终片段无问题；切片低产出问题随后修复，候选数 2→5。
- 当前仍处于“修复后可复核”的状态，不等同于整片验收通过。ASR/OCR 结果属于探针证据，不自动成为生产默认路线。
- 2026-10-19 使用当前默认 OCR 管线完成三片 390 秒抽样，得到 6 个最终候选、9 条切点待定记录，均未批准。新片暴露了语义匹配整批暂缓及输入预算超限问题，尚不建议进入整片生产；见[三部影片抽样验证](three-film-validation.md)。
- 2026-11-18 完成上述三片产出的并行复核及 6 项抽样人工二审。三个抽中的最终候选里，唐探和药神各一条通过，烈日一条确认尾部换人。另三项宽窗确认了两处双人发言，以及一处说话人持续可见但轨迹覆盖不足。后续验证暂时排除当前低分辨率片源《唐人街探案2》。[复核结果](three-film-output-review.md) · [人工片单与逐项反馈](/home/boon_zhu/project/transformer_demo/outputs/evidence/film_expansion/three_film_review_20261118/README.md)

- 2026-11-18 修复后，《烈日灼心》和《我不是药神》的 14 个实物候选经用户逐片核查，裁切全部合格。烈日第 29 场几乎无可用画面，第 34 场全部产出，第 19 场在 5 条说话人脸入画的台词中产出 3 条。用户据此判定本次实验基本合格。[人工验收与产出复验](film-yield-validation.md)

## 推荐阅读顺序

1. [方向讨论](film-expansion-discussion.md)：先确认片段边界、角色与发言、多人同框等原则。
2. [宏观方案](../../plans/film-expansion-plan.md)：扩容目标、阶段与质量门。
3. [实现计划](../../plans/film-expansion-implementation-plan.md)：模块边界、记录契约、复核操作与 I-1～I-39 决议。
4. [首版实现验证](film-expansion-implementation-validation.md)：代码入口、合成媒体闭环与真实代表区间。
5. [首批 18 条质量复核](film-expansion-quality-audit.md)：为什么暂停，以及“测试通过不等于验收通过”的证据边界。
6. [节点 I 试跑](film-expansion-node-i-trial.md)：单片段走完复核与 preprocess 的隔离结果。
7. OCR 三份：[固定扫描对照](subtitle-scan-probe.md)、[整片计时](subtitle-full-probe.md)、[相邻帧清理与并行](subtitle-cleanup-parallel-probe.md)。
8. 剧本/LLM 三份：[小样本对照](film-script-llm-probe.md)、[环节 1～8 首轮](film-llm-pipeline-trial.md)、[独立参照与联合对齐修复](film-llm-repair-trial.md)。
9. [切片产出率修复](film-cut-yield-repair.md)：连续轨迹被几何拆分导致的低产出。
10. [三部影片抽样验证](three-film-validation.md)：新片验证、人脸参照确认、实际产物与当前生产阻碍。
11. ASR 三份：[双模型对照](film-asr-probe.md)、[整片输入失败](film-asr-full-probe.md)、[单块长度与显存对照](film-asr-memory-probe.md)。
12. 人脸求证三份：[身份识别](face-identity-probe.md)、[连续定位](face-tracking-probe.md)、[先切片后聚类](face-tracks-first-probe.md)。

## 结论台账

| 文档 | 日期 | 结论与用途 | 关系 |
|---|---|---|---|
| [film-expansion-discussion.md](film-expansion-discussion.md) | 2026-10-12 | Q1–Q12 已确认原则：连续发言、切镜、多人同框与复核边界 | 方向依据 |
| [face-identity-probe.md](face-identity-probe.md) | 2026-10-11 | MediaPipe + ArcFace 能在部分帧识别非最大人脸，但不足以可靠批量裁剪 | 实现前置求证 |
| [face-tracking-probe.md](face-tracking-probe.md) | 2026-10-12 | 相邻帧关联能改善连续定位，检测与身份薄弱区间仍会断轨 | 实现前置求证 |
| [face-tracks-first-probe.md](face-tracks-first-probe.md) | 2026-10-12 | “匿名逐脸定位 → 裁剪 → 聚类”可运行，真实遮挡仍有漏切 | 实现前置求证 |
| [film-expansion-implementation-validation.md](film-expansion-implementation-validation.md) | 2026-10-13/14 | 首版实现、合成媒体闭环、真实 56 秒区间；18 条验收未通过 | 实现与验收 |
| [film-expansion-quality-audit.md](film-expansion-quality-audit.md) | 2026-10-14 | 计算窗口到实际台词时间线存在结构性错误；暂停整片与批量 | 问题定位 |
| [film-expansion-node-i-trial.md](film-expansion-node-i-trial.md) | 2026-10-14 | 1 个片段走完节点 I；完成媒体核验、context 与 preprocess，未批准 | 隔离试跑 |
| [subtitle-scan-probe.md](subtitle-scan-probe.md) | 2026-10-13 | 固定 0.5 秒扫描比像素变化触发更省且覆盖不降；仍需文本与 ASR 核对 | OCR 基线 |
| [subtitle-full-probe.md](subtitle-full-probe.md) | 2026-10-15 | 69 分 22 秒整片 OCR 实际 15 分 32.96 秒，约 4.46 倍实时 | OCR 成本 |
| [subtitle-cleanup-parallel-probe.md](subtitle-cleanup-parallel-probe.md) | 2026-10-15 | 8,325 次识别清理为 716 条候选（644 规则支持、72 待核对）；4 线程 2.66 倍 | OCR 清理 |
| [film-script-llm-probe.md](film-script-llm-probe.md) | 2026-10-15 | 完整场次/角色材料改善 context；12 条 OCR 候选匹配为 10 条台词、2 条非台词 | 小样本对照 |
| [film-llm-pipeline-trial.md](film-llm-pipeline-trial.md) | 2026-10-16 | 4 个区间 122 秒走完环节 1～8；7 个候选，0 导出；7 项切点待定 | 首轮完整试跑 |
| [film-llm-repair-trial.md](film-llm-repair-trial.md) | 2026-10-16 | 独立参照、联合对齐、邻场召回；2 个最终候选，用户已确认识别与片段 | 修复轮 |
| [film-cut-yield-repair.md](film-cut-yield-repair.md) | 2026-10-17 | 连续轨迹几何拆分修复，候选 2→5；未导入批准、未发布 | 修复轮后续 |
| [three-film-validation.md](three-film-validation.md) | 2026-10-19 | 三片 390 秒，6 个最终候选；新片语义批次容错与预算问题待修复，未发布 | 小范围验收 |
| [film-asr-probe.md](film-asr-probe.md) | 2026-10-13 | 0.6B/1.7B 转写快，人名与低声片段仍有问题，1.7B 未明显解决 | ASR 探索 |
| [film-asr-full-probe.md](film-asr-full-probe.md) | 2026-10-14 | 0.6B 整片直传出现长重复并失败；60 秒窗口改善不一致 | ASR 探索 |
| [film-asr-memory-probe.md](film-asr-memory-probe.md) | 2026-10-14 | 重复生成在未观察到明显共享显存增长时仍可复现；缩短不保证正常 | ASR 探索 |

## 证据边界

- 报告按时间保留，后续报告可能修正前一份的结论。例如 `film-llm-repair-trial` 修正了首轮的参照与联合对齐问题；`film-asr-memory-probe` 修正了“整片失败可用显存增长解释”的假设。
- `outputs/` 不在 Git 中，报告里的复核视频、WAV、context 与 JSON 链接只在保留这些产物的本机可打开。
- “测试通过”“规则支持”“自动命名”都不等于人工验收；只有明确写出的 approved 与用户核查结论才可作为放行依据。
- 部分报告写于提交前，正文中的“未提交/留在工作区”描述的是当时状态。2026-10-18 起，本目录 17 份报告、影片实验脚本、配置和回归测试均已入库；实验产物仍留在本地 `outputs/`。

## 相关入口

- 实现与契约：`src/data/film_expansion/`、[原始片段契约](../../standards/RawDataContract.md)、[OCR 契约](../../standards/FilmExpansionOCR.md)。
- 实验驱动：`scripts/experiments/film_expansion/`。
- 配置：`configs/pipeline/film_expansion.yaml` 及同目录下 `film_*_probe.yaml`、`subtitle_*_probe.yaml`。
- 测试：`tests/test_film_*.py`、`tests/test_subtitle_probes.py`、`tests/test_raw_contracts.py`。
