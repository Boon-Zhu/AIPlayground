# 影片扩容：运行至节点 I 的隔离试跑

日期：2026-10-14。用户要求先查看宏观流程节点 I「复核与准入」的完整产物，再决定是否排查上游问题。本轮已取得 **1 个等待最终人工复核的完整候选**，完成真实媒体核验、context 初稿和现有 preprocess；尚未批准或发布训练数据。

## 复核入口

先打开[节点 I 复核导览](../../../outputs/film_expansion/to_i_20261014/lierizhuoxin_pilot/review_i/README.md)。本轮只有 `clip_000004`，角色为伊谷春，当前台词为“同性恋会强奸女孩吗？”。原片范围为 1798.764～1800.444 秒，请求长度 1.68 秒。

- [单人裁剪视频](../../../outputs/film_expansion/to_i_20261014/lierizhuoxin_pilot/review_i/clip_000004/clip_000004.mp4)
- [同范围原画面](../../../outputs/film_expansion/to_i_20261014/lierizhuoxin_pilot/review_i/clip_000004/clip_000004_original.mp4)
- [独立 WAV](../../../outputs/film_expansion/to_i_20261014/lierizhuoxin_pilot/review_i/clip_000004/clip_000004.wav)
- [context 初稿](../../../outputs/film_expansion/to_i_20261014/lierizhuoxin_pilot/review_i/clip_000004/context.json)
- [可编辑的最终复核表](../../../outputs/film_expansion/to_i_20261014/lierizhuoxin_pilot/review_i/clip_review.json)
- [Blendshape 与音频概览](../../../outputs/film_expansion/to_i_20261014/lierizhuoxin_pilot/review_i/clip_000004/clip_000004_blendshape.png)

只修改复核表中的字段值，索引由程序维护。检查实际角色、发音和切点、音画同步、当前情绪与 context 后填写 status、current_emotion、traits、notes；本轮先保存检查结果，不自动导入或发布。当前台词或角色错误时可 rejected 并在 notes 记录，暂不要求返回上游重做。

**需要重点检查：dialogue_context 为空，角色性格、当前情绪和场次情节概述是基于文本的 LLM 初稿，尚未核对实际表演。** 场次情节概述中的“仅包含这一句台词”不能当作完整场次事实；本次只提供了这一条已确认的实际台词。

## 输入与恢复方式

使用原 `lierizhuoxin_pilot` 的 4 个 14 秒区间，共 56 秒。本轮未改 ASR 窗口、未尝试 60 秒输入，也未重新调节识别、聚类和安全切片参数。

原工作目录和全部用户复核内容保持不变，新目录为 `outputs/film_expansion/to_i_20261014/lierizhuoxin_pilot/`。

1. 复制原试跑工作目录，保留来源、匿名视觉候选和缓存。恢复已有人工文本复核，直接从已复核的 B 阶段时间线继续，不重跑当前自动转写与匹配以覆盖人工内容。恢复脚本及来源记录保存在工作目录 `reports/reproduce/`、`reports/resume_input.json`。
2. 原 18 条人工决定中，4 条 approved 的必填字段完整（000001、000004、000012、000017），11 条 rejected；另外 3 条虽填 approved，但角色或场次仍缺失，本轮标记等待，不猜填。原始填写状态另存，不覆盖。
3. 用户明确确认第 1 簇为辛小丰、第 3 簇为伊谷春，第 2、4、5 簇未知。只导入这两个已确认的簇名，其余保持 pending。第 5 簇的自动“伊谷春”假设未经确认，不参与当前正常候选。
4. 实际运行 ForcedAligner、身份阶段、安全切片、context 标注，再以隔离 `trial_input/` 调用原 preprocess。没有将候选放进 `data/raw`，没有改动 `data/processed`、训练清单或权重。

因此，这次验证的是**已有人工输入后的后续真实管线能否完成**，不是全自动影片处理质量或完整场次上下文的验证。

## 各节点结果

| 节点 | 结果 |
|---|---|
| A、B | 沿用已登记素材与上述人工复核输入；4 条已确认台词完成原片坐标对齐 |
| C、D | 复用原匿名定位与单人视觉候选，不在本轮修改算法 |
| E | 5 个簇中 2 个有用户确认的名称，3 个未知 |
| F、G | 形成 1 个正常安全切片候选；另 1 个辛小丰短句候选因 too_short 等待 |
| H | 正常候选完成 context 初稿、实际媒体核验、文件契约检查与原 preprocess |
| I | 1 个完整产物 pending，等待最终人工检查；生产发布数为 0 |

进入当前正常复核的只有 `clip_000004`。编号 000001/000002 是此前临时使用未确认的自动簇名时产生的失败诊断，分别有 unsafe_end/unsafe_start、长度不足 1 秒的问题；未人工批准，也未放宽安全门当作正常候选。用户提供簇名后，这两项已移至 `review_i/diagnostic_before_user_mapping/`，不混入本轮复核表。`clip_000003` 是当前正常选择流程中的短句等待项，也不属于本轮完整产物。

## 自动检查证据

`clip_000004` 的 H 阶段结果：

- H.264 + AAC，裁剪画面 720×710；实际解码视频约 1.7083 秒、音频约 1.6953 秒，媒体时长及同步检查通过。独立 WAV 从原片精确截取，为 1.68 秒，RMS 约 0.11441。
- raw 文件契约通过，transcript.txt 与 context.current_line 一致。
- preprocess 使用默认 Demucs 人声分离，未用 skip_demucs 绕过该步。人声分离、Blendshape、时间对齐信号与文本摘要均完成，报告 1 成功、0 失败。
- 30fps 重采样得到 51 帧，Blendshape 为 `(51, 52)`；0 帧无人脸、0 帧多人脸，未触发裁黑边/分块救回；数组全部为有限数值，范围约 0.00000014～0.96473。
- 最终片段的时间对齐信号有 9 个条目。此处“成功”仅指既有自动门及产物检查，不证明每个切点、对齐位置、角色和情绪已人工确认。

原始证据在 `reports/node_i_inputs.json`、`reports/node_i_result.json`、`preprocessed/preprocess_report.json`、`preprocessed/preprocess_failures.json` 和每个复核目录的 `quality.json`。本轮未改生产源码，没有为单次素材整理另加测试；实际运行并检查上述真实模型与媒体产物。

仅 1 个经过人工上游修正的短片段到达 I，不能据此判断批量生产已可靠。先按用户要求检查这份完整产物，再汇总实际问题决定后续排查范围。
