# 文档索引

本目录是项目文档的唯一入口。文档按**类型**分层，不按模块分层；新增文档时请先确认下表的归属与命名。

## 目录结构

```
docs/
├── README.md          # 本文件
├── architecture/      # 需求、架构设计、架构决策记录（ADR）
├── standards/         # 代码规范
├── plans/             # 各模块实现计划（含已完成）
├── reports/           # 调研、评估与盘点
├── cooperate/         # 跨智能体调查任务与交接
└── archive/           # 历史草稿与归档记录
```

领域术语表在仓库根目录 [GLOSSARY.md](../GLOSSARY.md)，是命名唯一权威来源。

## 按任务查找

| 我要做什么 | 先读 |
|-----------|------|
| 了解项目需求与整体架构 | [architecture/ModelConstruction.md](architecture/ModelConstruction.md) |
| 查架构选型理由 | [architecture/ADR.md](architecture/ADR.md) |
| 查功能依赖或推进预处理、影片复核、阶段 2 准备、checkpoint 深模块改造 | [架构调查与用户决议（2026-11-20）](../.scratch/architecture-review-2026-11-20/README.md)（历史调查；预处理当前实现见[生命周期重构记录](reports/preprocess-lifecycle-refactor.md)，其他候选以对应议题为准） |
| 写代码前查规范 | [standards/CodeStandards.md](standards/CodeStandards.md) |
| 确认领域术语 | [GLOSSARY.md](../GLOSSARY.md) |
| 修改 VQ-VAE | [plans/vq-vae-plan.md](plans/vq-vae-plan.md) |
| 讨论表情生成 loss、口型与眨眼监督设计 | [plans/loss-design-discussion.md](plans/loss-design-discussion.md) |
| 查眨眼 v2 候选公式、尺度与验证契约 | [plans/blink-candidate-v2-design.md](plans/blink-candidate-v2-design.md)、[独立核对](reports/blink-candidate-v2-review.md)、[统一验收：不可采用](reports/blink-candidate-v2-validation.md) |
| 查原时间眨眼 v3 对照候选 | [plans/blink-candidate-v3-design.md](plans/blink-candidate-v3-design.md)、[独立核对](reports/blink-candidate-v3-review.md)、[统一验收与曲线对照](reports/blink-candidate-v3-validation.md) |
| 查保留事件项、一般位置改为全可靠帧的眨眼 v4 | [旧 hard 验收](reports/blink-candidate-v4-validation.md)（历史不可采用）；[方案 B 全量重新优化验收](reports/blink-candidate-v4-penalty-b-validation.md)、[独立审查](reports/blink-candidate-v4-penalty-b-review.md)（25例合成候选可采用；未接阶段2） |
| 讨论眨眼 penalty 的微扰稳定性与新评价语义 | [逐项决议](reports/blink-penalty-algorithm-options.md)、[方案 B 规格](plans/blink-penalty-b-design.md)、[独立审查](reports/blink-penalty-b-review.md)、[首次冻结实验](reports/blink-penalty-b-validation.md)（已实施；暂定项待实验后复核） |
| 复用历史眨眼语义，核对方案 B 剩余问题 | [历史语义复用与问题映射](reports/blink-penalty-semantics-reconciliation.md)（R1 暂不新增次数训练约束；R2 整个事件时长暂定转实验，容差候选未标定） |
| 比较眨眼 v3 原时间核与一般监督在其他通道的优化 | [实验协议](plans/supervision-transfer-experiment.md)、[49 通道曲线对照与推广边界](reports/supervision-transfer-comparison.md) |
| 查阶段 2 实际训练和自主生成 | [五轮隔离试跑、四路曲线和研究标记](reports/stage2-pilot-results.md) |
| 查阶段 2 自主生成重复、采样和真实历史干预 | [实验 A、B、C 复核](reports/stage2-abc.md) |
| 查阶段 2 全帧原时间监督试跑参数 | [真实数据无更新回放与候选配方](reports/stage2-pilot-proposal.md)（已按此方案试跑，结果见上行） |
| 查阶段 2 准备失败的原因、各步骤检查了哪些片段 | [阶段 2 准备与准入重构记录](reports/stage2-preparation-refactor.md) |
| 查阶段 2 动作/眨眼/CE 接入及准入边界 | [Ticket 13/14 接入验证](reports/stage2-supervision-integration-validation.md)（309 项 CPU fixture 回归通过；15/16 未执行） |
| 查当前阶段 1 全帧原时间监督与新训练入口 | [已接入实现、证据边界与历史复现](reports/dense-original-time-integration.md) |
| 查 Issue #10 训练后小幅 jawOpen 的损失与梯度 | [真实训练窗口回放](reports/vqvae-dense-loss-audit.md)（冻结权重，未更新参数） |
| 查幅度、变化和梯度上限候选对照 | [小幅 jawOpen 监督候选实验](reports/vqvae-loss-candidates.md)（无更新，未接生产） |
| 查小幅 jawOpen 三组受控微调 | [256 步实测及验证](reports/vqvae-jaw-controlled.md) |
| 查 jawOpen 以外的明显动作重建问题 | [512 个完整片段的跨通道复查](reports/vqvae-channel-review.md) |
| 查 11 月 7–8 日新 loss 两次训练、数值失稳与内存故障 | [训练结果与组织方式复盘](reports/vqvae-loss-training-20261107-08.md)（历史实验未完成，不代表当前监督方案） |
| 准备第二轮 VQ-VAE 真实数据训练和选择硬件 | [训练前检查、准入与硬件评估](reports/vqvae-second-training-readiness.md)（2026-12-08，本机 GPU 回放、停机演练、两轮短跑与恢复实测） |
| 审阅表情生成 loss 语义规格与待标定边界 | [plans/loss-design-spec.md](plans/loss-design-spec.md) |
| 修改数据管线（MediaPipe / preprocess） | [plans/mediapipe-plan.md](plans/mediapipe-plan.md)、[plans/preprocess-plan.md](plans/preprocess-plan.md) |
| 修改预处理生命周期或查询／导入旧批次 | [集中问题审阅接口契约](plans/failure-review-interface.md)（2026-11-22 确认）、[重构行为与验证](reports/preprocess-lifecycle-refactor.md) |
| 修改 video_splitter | [plans/video-splitter-plan.md](plans/video-splitter-plan.md) |
| 跑 preprocess 生产批次 | [plans/preprocess-production-run-plan.md](plans/preprocess-production-run-plan.md) |
| 生成 cs2_video 背景上下文（preprocess 前置） | [plans/cs2-context-generation-plan.md](plans/cs2-context-generation-plan.md) |
| 修改音频/文本编码器与对齐层 | [plans/model-encoders-plan.md](plans/model-encoders-plan.md) |
| 修改 Fusion Transformer / 主模型 | [plans/fusion-model-plan.md](plans/fusion-model-plan.md) |
| 修改多模态 Dataset | [plans/multimodal-dataset-plan.md](plans/multimodal-dataset-plan.md) |
| 修改训练脚本 | [plans/training-scripts-plan.md](plans/training-scripts-plan.md) |
| 开发 / 调用推理 API（库 / CLI / 常驻服务） | [plans/inference-api-plan.md](plans/inference-api-plan.md) |
| 修改数据集导入（CH-SIMS / EmotionTalk / CN-CVS） | [plans/ch-sims-import-plan.md](plans/ch-sims-import-plan.md)、[plans/emotiontalk-import-plan.md](plans/emotiontalk-import-plan.md)、[plans/cn-cvs-import-plan.md](plans/cn-cvs-import-plan.md) |
| 选型训练数据集 | [reports/datasets-survey.md](reports/datasets-survey.md) |
| 评估真实数据就绪度 | [reports/real-data-training-eval.md](reports/real-data-training-eval.md) |
| 做训练脚本冒烟验证 / 查需排除的片段名单 | [reports/training-smoke-validation.md](reports/training-smoke-validation.md) |
| 查云端全量训练结果 / GPU 利用率与过拟合诊断 | [reports/cloud-full-training-run.md](reports/cloud-full-training-run.md) |
| 查 VQ-VAE 首轮实验结论与后续验证重点 | [reports/vqvae-round1-summary.md](reports/vqvae-round1-summary.md) |
| 查 VQ-VAE 10 Hz 首轮实验定义与运行情况 | [plans/vqvae-10hz-experiment-plan.md](plans/vqvae-10hz-experiment-plan.md)、[reports/vqvae-10hz-round1.md](reports/vqvae-10hz-round1.md) |
| 查 B0/R1 位置编码、音频掩码与真值历史依赖对照 | [reports/vqvae-controls-round1.md](reports/vqvae-controls-round1.md) |
| 查时间坐标、码块位置与局部对齐的架构调查 | [reports/temporal-architecture-investigation.md](reports/temporal-architecture-investigation.md) |
| 查 CE、码本向量监督与末端解码的证据复核 | [reports/target-supervision-investigation.md](reports/target-supervision-investigation.md) |
| 查冻结主模型同历史三分支解码的实测与复核 | [reports/main-model-decoding-investigation.md](reports/main-model-decoding-investigation.md)、[独立复核](reports/main-model-decoding-review.md) |
| 查固定历史的音频收益与真值前缀续写退化 | [reports/audio-history-investigation.md](reports/audio-history-investigation.md)、[复核记录](reports/audio-history-review.md) |
| 查单个历史离散码错误的持续影响与反馈累积 | [reports/history-perturbation-investigation.md](reports/history-perturbation-investigation.md)、[独立复核](reports/history-perturbation-review.md) |
| 查训练片段是否同样自主生成退化 | [reports/train-val-history-investigation.md](reports/train-val-history-investigation.md)、[独立复核](reports/train-val-history-review.md) |
| 查自回归实现契约与验证 batch 聚合缺陷 | [reports/autoregressive-contract-investigation.md](reports/autoregressive-contract-investigation.md)、[独立复核](reports/autoregressive-contract-review.md) |
| 查 Q2 自身预测历史训练的相关团队研究 | [reports/self-history-training-research.md](reports/self-history-training-research.md)（文献调研完成；Q2 候选方向已确认，具体方法与训练对照待验证；未批准或启动实验） |
| 查固定验收片段 52 维真值 Blendshape 的幅度与时间尺度 | [reports/truth-motion-statistics-investigation.md](reports/truth-motion-statistics-investigation.md) |
| 查真实训练片段能否支持简单眨眼／恢复阈值 | [reports/blink-threshold-investigation.md](reports/blink-threshold-investigation.md) |
| 查验证聚合修复、BERT 懒加载与 resume 生命周期复核 | [验证聚合修复](reports/validation-aggregation-fix.md)、[生命周期调查](reports/text-encoder-lifecycle-investigation.md)、[独立复核](reports/aggregation-fix-and-lifecycle-review.md) |
| 查 BERT train/eval 生命周期修复与固定候选 loss/物理排序复核 | [BERT 修复](reports/text-encoder-lifecycle-fix.md)、[loss 排序](reports/loss-ranking-investigation.md)、[独立复核](reports/bert-fix-and-loss-ranking-review.md) |
| 判断扩容后二次训练的入口与对照条件 | [reports/training-expansion-readiness.md](reports/training-expansion-readiness.md) |
| 查冻结 VQ-VAE 表示上限、可训练参数量与窗口重复率 | [reports/architecture-capacity-investigation.md](reports/architecture-capacity-investigation.md) |
| 查历史基线、训练拐点、编码窗口及媒体契约顺序排查 | [reports/vqvae-investigation-round1.md](reports/vqvae-investigation-round1.md) |
| 比较相同条件下连续 Blendshape 与离散码的可预测性 | [reports/vqvae-predictability-round1.md](reports/vqvae-predictability-round1.md) |
| 查音频投影/上下文、容量正则与文本摘要覆盖的后续对照 | [reports/vqvae-audio-context-round1.md](reports/vqvae-audio-context-round1.md) |
| 查同等回归系数、正则下的离散码对照与交叉熵收敛复核 | [reports/vqvae-code-regularization-round1.md](reports/vqvae-code-regularization-round1.md) |
| 查连续潜变量/码本向量预测及实际训练损失梯度 | [reports/vqvae-latent-gradient-round1.md](reports/vqvae-latent-gradient-round1.md) |
| 找首轮需要人工复核的口型片段与视频 | [reports/vqvae-manual-review-round1.md](reports/vqvae-manual-review-round1.md) |
| 手动交给 DeepSeek 继续排查阶段 2 代码 | [cooperate/vqvae-code-investigation-handoff.md](cooperate/vqvae-code-investigation-handoff.md) |
| 查训练准入范围审计与动态损失分解实验设计 | [cooperate/vqvae-next-investigation-findings.md](cooperate/vqvae-next-investigation-findings.md) |
| 查 cs2_video 来源识别 A/B 实验结论 | [reports/cs2-context-ab-experiment.md](reports/cs2-context-ab-experiment.md) |
| 查影片扩容方向、实现验收、OCR/ASR、切片修复与人脸求证 | [reports/film-expansion/README.md](reports/film-expansion/README.md) |
| 规划剧本辅助的影片数据扩容 | [plans/film-expansion-plan.md](plans/film-expansion-plan.md) |
| 查影片扩容实现阶段、接口、复核与验收 | [plans/film-expansion-implementation-plan.md](plans/film-expansion-implementation-plan.md) |
| 给网页端 AI 做来源识别取提示词 | [reports/cs2-source-identify-prompts.md](reports/cs2-source-identify-prompts.md) |

## 文档清单

### architecture/

| 文档 | 内容 |
|------|------|
| [ModelConstruction.md](architecture/ModelConstruction.md) | 需求文档 v0.1 + 详细架构设计（§10） |
| [ADR.md](architecture/ADR.md) | 架构决策记录 0001–0006 |

### standards/

| 文档 | 内容 |
|------|------|
| [CodeStandards.md](standards/CodeStandards.md) | 项目代码规范 v1.0 |
| [RawDataContract.md](standards/RawDataContract.md) | 原始片段共享契约、历史兼容与影片严格交付 |
| [FilmExpansionOCR.md](standards/FilmExpansionOCR.md) | 影片 OCR 默认入口、并行采样、清理与下游产物契约 |

### plans/

| 文档 | 范围 | 状态 |
|------|------|------|
| [vq-vae-plan.md](plans/vq-vae-plan.md) | 第一批：VQ-VAE | ✅ 完成 |
| [vqvae-10hz-experiment-plan.md](plans/vqvae-10hz-experiment-plan.md) | 保留 10 Hz 的五组阶段 1 与阶段 2 对照 | 自动实验完成；R1 未改善整片段生成 |
| [mediapipe-plan.md](plans/mediapipe-plan.md) | 第二批：数据管线 | ✅ 完成 |
| [video-splitter-plan.md](plans/video-splitter-plan.md) | 第二批：视频切分 | ✅ 完成 |
| [film-expansion-plan.md](plans/film-expansion-plan.md) | 剧本辅助影片扩容：切片、上下文、质量门与训练整合 | 宏观方向已确认；首批实现未通过验收，暂停批量生产 |
| [film-expansion-implementation-plan.md](plans/film-expansion-implementation-plan.md) | 影片扩容实现与 I-1～I-39 决议 | 首版已实现；18 条验收未通过后完成两轮隔离修复试跑，整片与批量仍暂停 |
| [preprocess-plan.md](plans/preprocess-plan.md) | 第二批：preprocess 编排器 | 历史设计；生命周期以新契约为准 |
| [failure-review-interface.md](plans/failure-review-interface.md) | 集中问题审阅与预处理生命周期 interface、旧结果导入及派生集引用 | 2026-11-22 用户确认 |
| [preprocess-production-run-plan.md](plans/preprocess-production-run-plan.md) | 生产跑批方案（etk + cs2 video） | 进行中 |
| [preprocess-stage-parallel-plan.md](plans/preprocess-stage-parallel-plan.md) | Preprocess 阶段级并行编排器（双角色并发池，`--mode split`） | ✅ 已实现（标定待接电） |
| [cs2-context-generation-plan.md](plans/cs2-context-generation-plan.md) | cs2_video 背景上下文生成（preprocess 前置） | v2.0：第 1 层 61/61；第 2 层剧本路线 22 家族 / 778 片段已产出（§十二 起为实验日志） |
| [model-encoders-plan.md](plans/model-encoders-plan.md) | 第三批前半：Whisper / BERT-zh / 对齐层 | ✅ 完成 |
| [fusion-model-plan.md](plans/fusion-model-plan.md) | 第三批后半：Fusion Transformer + 主模型 | ✅ 完成 |
| [multimodal-dataset-plan.md](plans/multimodal-dataset-plan.md) | 第三批收尾：多模态 Dataset | ✅ 完成 |
| [training-scripts-plan.md](plans/training-scripts-plan.md) | 第四批：训练脚本 | ✅ 完成 |
| [loss-design-discussion.md](plans/loss-design-discussion.md) | 表情生成 loss 的口型约束、眨眼事件匹配与未决问题 | 讨论中；未实施、未实验 |
| [loss-design-spec.md](plans/loss-design-spec.md) | 两阶段 loss 的语义、验收边界与暂定参数清单 | 本地语义规格；未实现；参数待标定 |
| [blink-penalty-b-design.md](plans/blink-penalty-b-design.md) | 方案 B 固定 GT 连续质量、独立结构与计数／时长验证 | 隔离实现与首次验证完成；Q5.3／R2 暂定，不改训练目标 |
| [inference-api-plan.md](plans/inference-api-plan.md) | 第五批：推理 API + 后处理（库 / CLI / 常驻服务、Savitzky-Golay、可视化） | ✅ 完成（2026-10-05） |
| [inference-visualization-plan.md](plans/inference-visualization-plan.md) | 第六批：推理验收可视化（分层抽样、指标阶梯、复核视频内核） | ✅ 完成（2026-10-08） |
| [ch-sims-import-plan.md](plans/ch-sims-import-plan.md) | CH-SIMS v2 导入 | ✅ 完成 |
| [emotiontalk-import-plan.md](plans/emotiontalk-import-plan.md) | EmotionTalk 导入 | ✅ 完成 |
| [cn-cvs-import-plan.md](plans/cn-cvs-import-plan.md) | CN-CVS/Speech 导入（选人规则 + raw 整理） | ✅ 完成（2026-09-14） |

### reports/

| 文档 | 内容 |
|------|------|
| [preprocess-lifecycle-refactor.md](reports/preprocess-lifecycle-refactor.md) | 预处理统一生命周期、显式迁移与指定重试、集中审阅、派生集来源引用及独立验证 |
| [blink-penalty-b-validation.md](reports/blink-penalty-b-validation.md) | 方案 B 实现、25 例重评、16 项反例检查、时长敏感性与 4 条逐步轨迹；暂定方案仍待复核 |
| [blink-penalty-b-review.md](reports/blink-penalty-b-review.md) | 固定域、证据缺口、联合平移与数值契约的独立审查及冻结后结果核对 |
| [blink-candidate-v4-penalty-b-validation.md](reports/blink-candidate-v4-penalty-b-validation.md) | ticket 12 全部25例重新优化，沿 v4 监督按 B 验收；仅合成候选可采用，预测复现旧结果 |
| [blink-candidate-v4-penalty-b-review.md](reports/blink-candidate-v4-penalty-b-review.md) | 新验收的独立反例检查、3025状态审计、50端点评价重算及候选边界 |
| [film-expansion/](reports/film-expansion/README.md) | 影片扩容系列（17 篇）：方向与实现、验收缺陷、OCR/ASR 探针、LLM 试跑、切片修复及人脸求证 |
| [datasets-survey.md](reports/datasets-survey.md) | v0.1 训练数据候选调研与建议组合 |
| [real-data-training-eval.md](reports/real-data-training-eval.md) | data/raw 全量盘点与训练就绪度评估 |
| [training-smoke-validation.md](reports/training-smoke-validation.md) | 本地训练脚本冒烟验证（L0–L3）：抽样、耗时、排除名单、训练注意事项与全量存储估算 |
| [cloud-full-training-run.md](reports/cloud-full-training-run.md) | AutoDL 4090 全量训练（四阶段）：VQ-VAE EMA 显存泄漏修复、GPU 利用率/过拟合瓶颈诊断、码序列近乎随机的基线分析、交付权重选择 |
| [vqvae-round1-summary.md](reports/vqvae-round1-summary.md) | 10 Hz 首轮实验与顺序排查小结：证据强弱、训练规模前提校正及下一步验证 |
| [model-architecture-capacity-review.md](reports/model-architecture-capacity-review.md) | 当前架构、参数量与 27.64 小时训练数据的容量证据边界 |
| [vqvae-10hz-round1.md](reports/vqvae-10hz-round1.md) | 五组阶段 1、B0/R1 阶段 2 结果复核、过拟合与补零边界问题及后续建议 |
| [vqvae-loss-training-20261107-08.md](reports/vqvae-loss-training-20261107-08.md) | 新 loss 两次未完成训练、有效长度修复、pytest 内存压力及与 10 Hz 首轮的耗时和组织方式复盘 |
| [vqvae-controls-round1.md](reports/vqvae-controls-round1.md) | 冻结权重对照：位置编码长度敏感性、音频掩码、教师强制历史依赖与时间坐标 |
| [temporal-architecture-investigation.md](reports/temporal-architecture-investigation.md) | 位置干预原始结果复算、固定窗口反证、时间坐标与局部对齐设计边界 |
| [target-supervision-investigation.md](reports/target-supervision-investigation.md) | 同 CE 三分支反证、连续向量收益边界、实际梯度与 CodeTalker 监督接口对照 |
| [main-model-decoding-investigation.md](reports/main-model-decoding-investigation.md) | 冻结 B0/R1 主模型，同历史三分支末端解码的 45/41 段实测与动态边界 |
| [main-model-decoding-review.md](reports/main-model-decoding-review.md) | 主模型解码实验的独立实现审查、指标复算与轨迹对账 |
| [audio-history-investigation.md](reports/audio-history-investigation.md) | 冻结主模型的音频错配与真值前缀续写：条件收益、历史退化及证据边界 |
| [audio-history-review.md](reports/audio-history-review.md) | 音频与历史诊断的设计/实现独立审查及最终产物核算 |
| [history-perturbation-investigation.md](reports/history-perturbation-investigation.md) | 冻结主模型单个历史离散码替换：真值反馈与自主反馈的配对诊断 |
| [history-perturbation-review.md](reports/history-perturbation-review.md) | 单个历史离散码替换的独立设计、实现与产物复核 |
| [train-val-history-investigation.md](reports/train-val-history-investigation.md) | 冻结主模型在来源及长度匹配的训练/验证片段上的教师强制与自主生成对照 |
| [train-val-history-review.md](reports/train-val-history-review.md) | 训练/验证历史对照的独立设计、实现与产物复核 |
| [self-history-training-research.md](reports/self-history-training-research.md) | Q2 自身预测历史训练的团队文献调研与候选边界；方向已决，具体方法与训练对照待验证 |
| [truth-motion-statistics-investigation.md](reports/truth-motion-statistics-investigation.md) | 固定验收片段 45 片的 52 维真值幅度、时间尺度、眼部/其他组及来源差异；不设定 loss 数值 |
| [blink-threshold-investigation.md](reports/blink-threshold-investigation.md) | 21,352 个零缺失训练片段的眼部系数分布与时序阈值敏感性；未找到可直接采用的统一阈值 |
| [autoregressive-contract-investigation.md](reports/autoregressive-contract-investigation.md) | 自回归契约差分、验证聚合反例与扩容对照的影响边界 |
| [autoregressive-contract-review.md](reports/autoregressive-contract-review.md) | 自回归及验证聚合排查的独立实现与证据复核 |
| [validation-aggregation-fix.md](reports/validation-aggregation-fix.md) | 阶段 2 验证全局有效位置聚合修复、独立分母回归、resume 与阶段 1 风险边界 |
| [text-encoder-lifecycle-investigation.md](reports/text-encoder-lifecycle-investigation.md) | 冻结 BERT 懒加载、首轮 eval、后续 train、resume 与 checkpoint 权重遗漏调查 |
| [aggregation-fix-and-lifecycle-review.md](reports/aggregation-fix-and-lifecycle-review.md) | 验证全局聚合修复、混合长度 oracle 与 BERT train/eval/resume 生命周期复核 |
| [text-encoder-lifecycle-fix.md](reports/text-encoder-lifecycle-fix.md) | BERT 懒加载后同步父模型 train/eval 模式、真实本地 loader 与 resume 回归 |
| [loss-ranking-investigation.md](reports/loss-ranking-investigation.md) | 固定 TF/free logits 的 CE+STE velocity、全 52/口部物理指标与候选排序 |
| [bert-fix-and-loss-ranking-review.md](reports/bert-fix-and-loss-ranking-review.md) | BERT 修复与 loss 候选排序的独立回归、复算、边界及最终放行复核 |
| [training-expansion-readiness.md](reports/training-expansion-readiness.md) | feature/training 扩容交付到训练入口的消费链审查与受控重训建议 |
| [architecture-capacity-investigation.md](reports/architecture-capacity-investigation.md) | 冻结 VQ-VAE 动态上限、主模型可训练参数量、窗口重叠与验证分布审计 |
| [vqvae-investigation-round1.md](reports/vqvae-investigation-round1.md) | 高与中高优先级排查：历史基线与线性探针、拐点与条件过拟合、窗口/精度、媒体契约与提取复跑 |
| [vqvae-predictability-round1.md](reports/vqvae-predictability-round1.md) | 72 个配对预测器：原始/重建 Blendshape 与离散码、动态泛化、条件错配和片段区间 |
| [vqvae-audio-context-round1.md](reports/vqvae-audio-context-round1.md) | 投影前后与时间上下文对照、容量正则控制、有限动态收益及文本摘要/人物划分审计 |
| [vqvae-code-regularization-round1.md](reports/vqvae-code-regularization-round1.md) | 连续/离散目标同系数与正则对照、交叉熵收敛复核及离散码动态泛化差距 |
| [vqvae-latent-gradient-round1.md](reports/vqvae-latent-gradient-round1.md) | 潜变量/码本向量回归与最近码解码、辅助梯度强度及短片段补零影响 |
| [vqvae-manual-review-round1.md](reports/vqvae-manual-review-round1.md) | 三来源 12 段人工口型/标签复核视频、路径及记录表 |
| [cncvs-yield-timing-eval.md](reports/cncvs-yield-timing-eval.md) | CN-CVS yield / 计时冒烟（含 MediaPipe 固定开销定位与全语料 30h 目标更新） |
| [cs2-context-ab-experiment.md](reports/cs2-context-ab-experiment.md) | cs2_video 来源识别 + 剧情上下文生成：策略 A/B 对照实验 |
| [cs2-source-identify-prompts.md](reports/cs2-source-identify-prompts.md) | cs2_video 来源识别：网页端 AI（带联网搜索）提示词，供跨模型对照实验 |

### cooperate/

| 文档 | 内容 |
|------|------|
| [vqvae-code-investigation-handoff.md](cooperate/vqvae-code-investigation-handoff.md) | DeepSeek 手动调查任务：分类解码、错误物理代价、补零及辅助梯度覆盖范围 |
| [vqvae-code-investigation-findings.md](cooperate/vqvae-code-investigation-findings.md) | 首批交付：CE 三分支解码、上下文单点替换及全量补零窗口统计 |
| [vqvae-code-investigation-review.md](cooperate/vqvae-code-investigation-review.md) | Codex 复核、cs2_video 准入范围偏离与动态幅度衰减定位 |
| [vqvae-next-investigation-overview.md](cooperate/vqvae-next-investigation-overview.md) | 下一轮调查顺序：训练准入、动态损失分解、动态监督及方差/频谱约束 |
| [vqvae-next-investigation-findings.md](cooperate/vqvae-next-investigation-findings.md) | 下一轮首批交付：准入清单、两阶段消费链、诊断样本及动态分解设计 |
| [vqvae-next-investigation-review.md](cooperate/vqvae-next-investigation-review.md) | 准入清单独立复核与汇总、上下文覆盖率校正及下一步设计修订 |
| [vqvae-next-investigation-findings.md](cooperate/vqvae-next-investigation-findings.md) | 批次一交付：准入规则与独立清单、消费链入口审计与对账、② 动态损失分解设计 |

### archive/

| 文档 | 说明 |
|------|------|
| [基于长上下文的和语音的表情生成AI.md](archive/基于长上下文的和语音的表情生成AI.md) | 早期需求草稿，已被 ModelConstruction.md 取代 |
| [实现状态历史记录（2026-10-08）](archive/implementation-status-2026-10-08.md) | v0.1 分批实现、文件清单与历史测试统计；不代表当前进度或质量验收 |

## 维护约定

- **新增实现计划**放 `plans/`，命名 `<主题>-plan.md`（kebab-case）；状态用文档头部的「状态：」标注，已完成的不删除。
- **新增调研/评估**放 `reports/`，命名 `<主题>.md`。
- **跨智能体任务与交接**放 `cooperate/`；正式实验结论仍归档到 `reports/`。
- **架构决策**追加到 `architecture/ADR.md`，不新建零散文件。
- **文档内链接**统一使用相对路径（如 `../architecture/ModelConstruction.md`），不要写 `docs/xxx.md`。
- **代码/配置中的引用**统一使用仓库根相对路径（如 `docs/plans/training-scripts-plan.md`）。
- **进度与验证**记录在对应计划或报告中，测试统计注明执行日期与范围；历史计划要求更新 `AGENTS.md`、`CLAUDE.md` 或 `implementation-status.md` 状态的条款不再适用。
