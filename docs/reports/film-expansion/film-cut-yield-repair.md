# 切片产出率与待定预览修复

日期：2026-10-17。用户确认此前全部人脸匹配及两个最终片段无问题，本轮保持原身份映射，不再把参照标签疑似对调作为阻塞。此前这一怀疑没有足够依据，不应替代用户核查。

## 从哪里复核

- **[本轮完整复核入口](../../../outputs/film_expansion/cut_repair_20261017/work/lierizhuoxin_repaired/review/README.md)**：5 个片段，均有同编号裁剪视频、原画面、独立 WAV 和 context，另列 3 项待定原因。
- **[可填写的最终片段 JSON](../../../outputs/film_expansion/cut_repair_20261017/work/lierizhuoxin_repaired/review/clip_970b1734517430dc1ba8c41c5f16a1d1ba7ba5dbe4eed892900f92de95fd6a15.json)**：只修改字段值。此轮未导入人工批准、未发布训练数据。

原试跑目录、人工填写和上轮两个已确认片段原文件均保留。本轮只复用上游 OCR、剧本匹配、联合音频定位、轨迹和身份记录，实际重跑 select、annotate、export，不为这些已核查输入重新调用模型。

## 根因与修复

### 001：搜索范围、诊断预览与最终切点混淆，短句又缺少合理收尾

- `utterance_000001` 上游 start/end 为 **598～601.037 秒**，是字幕显示前后扩展的音频搜索窗口；实际已对齐发音只有 **598.8～599.2 秒**。因此上游看到的宽视频不是 Q4 追加的最终片段。
- 旧切片代码只给发音前后各 0.2 秒，得到 **598.6～599.4 秒**，0.8 秒不足默认 1 秒门槛，进入 too_short。
- 旧待定视频没有编码这份推荐范围，而是编码 **597.537～600.640 秒**的整个可见诊断范围，因此尾部的画面不代表推荐切点，且可能出现邻句或额外人物。旧预览也没有明确区分这些范围。
- 修复后，短句可使用紧邻发言、仍在安全视觉范围且不跨相邻已知发言的准备/收尾；每侧最多 0.5 秒，仅补足最短时长。001 现为 **598.500～599.500 秒**，没有把宽搜索窗口当成交付边界。
- 待定预览改为严格编码推荐起止；上游字幕窗口明确标注“搜索窗口，不是最终切点”。这落实了 Q4 的有界准备/停顿/收尾，没有把长沉默或听者反应自动并入。

### 005/006：同一连续轨迹的空间裁剪拆分，被误当作人脸消失

- 两个视觉候选均属于 `track_000074`，在 **1799.486 秒**相接，没有时间缺口。此前为了满足整个较长范围的固定裁剪框而拆成了子区间。
- select 独立处理子区间，把这条几何拆分边界当成实际可见边界，恰好将“会”字发音拆开，于是分别 unsafe_end、unsafe_start。`utterance_000022` 的音频定位本来就是正确的。
- 修复后只在**同一匿名轨迹、时间连续、身份无冲突**时重组；对最终台词范围重新计算固定裁剪框。最终 **1798.787～1800.467 秒**按原 25% 留白已经可行，不需要移动音频切点或缩掉完整词。

### 007/008：同样被几何拆分截断，同时固定框留白过大

- 相关子区间属于 `track_000082`，连续地覆盖发言，原本不需要在 1818.152、1819.319 秒切开。
- 重组后，若仍使用 25% 留白，最终固定框会与其他检测人脸相交；改用 **15% 留白**可保留目标脸并排除其他脸。
- 代码现在依次尝试默认 25%、15%、5% 留白，全部都必须覆盖目标脸框，并逐帧检查与其他脸没有交集；无法满足时仍待定，不放宽多人脸条件。
- 最终 **1817.367～1820.167 秒**保留当前已识别文字“那这个那这案子”。此处“完整”仅指原窗口提供的观察文字；原试跑窗口在 1820 秒结束，仍不能证明后续整句或整段表演完整。

重组仅消除几何子区间的人工边界，不跨真实缺帧、遮挡、镜头切换产生的轨迹中止或身份冲突，也不拼接不连续的视频。没有增加 LLM 切点判断。

## 新旧编号对照

| 上轮编号 | 本轮编号 | 当前台词 | 本轮范围（秒） | 结果 |
|---|---|---|---|---|
| clip_000001 | clip_000001 | 张 张所 | 598.500～599.500 | 新增可复核候选 |
| clip_000003 | clip_000010 | 还有人说是同性恋 | 1788.280～1789.880 | 原通过片段；时间、文字、裁剪框完全一致 |
| clip_000004 | clip_000004 | 但我认为完全扯蛋 | 1791.640～1793.400 | 原通过片段；时间、文字、裁剪框完全一致 |
| clip_000005 / 000006 | clip_000011 | 同性恋会强奸女孩吗 | 1798.787～1800.467 | 同轨迹重组恢复 |
| clip_000007 / 000008 | clip_000012 | 那这个那这案子 | 1817.367～1820.167 | 同轨迹重组并缩小留白恢复 |

重组产生新的视觉候选标识，因此部分片段编号改变；通过 source_candidate_ids、utterance_ids 和原片范围追溯，没有强行沿用已变化证据的旧编号。

## 产物与核查方法

| 内容 | 位置 | 查看重点 |
|---|---|---|
| 最终视频/context 与填写入口 | [review/README.md](../../../outputs/film_expansion/cut_repair_20261017/work/lierizhuoxin_repaired/review/README.md) | 优先检查新增的 001、011、012 |
| 最终规格、完整词、关联台词 | [candidates/clips.json](../../../outputs/film_expansion/cut_repair_20261017/work/lierizhuoxin_repaired/candidates/clips.json) | 起止来自音频与视觉约束 |
| 重组后的可见范围与来源 | [candidates/selection_visual.json](../../../outputs/film_expansion/cut_repair_20261017/work/lierizhuoxin_repaired/candidates/selection_visual.json) | source_candidate_ids、frames、track_id |
| 原轨迹/裁剪拆分 | [candidates/visual.json](../../../outputs/film_expansion/cut_repair_20261017/work/lierizhuoxin_repaired/candidates/visual.json) | 与上轮完全相同的几何输入 |
| 剩余待定项 | [candidates/pending.json](../../../outputs/film_expansion/cut_repair_20261017/work/lierizhuoxin_repaired/candidates/pending.json) | 头儿仍过短；另两项没有完整词 |
| 当前台词时间对齐信号 | [alignment/timeline.json](../../../outputs/film_expansion/cut_repair_20261017/work/lierizhuoxin_repaired/alignment/timeline.json) | 未修改，022 原定位仍正确 |
| 上游台词/搜索窗口 | [script/timeline.json](../../../outputs/film_expansion/cut_repair_20261017/work/lierizhuoxin_repaired/script/timeline.json) | start/end 不是发音或最终交付边界 |
| 身份来源 | [faces/identity.json](../../../outputs/film_expansion/cut_repair_20261017/work/lierizhuoxin_repaired/faces/identity.json) | 沿用已人工核查映射 |
| context 及预览路径 | [annotations/final.json](../../../outputs/film_expansion/cut_repair_20261017/work/lierizhuoxin_repaired/annotations/final.json) | 同编号 mp4、原画面、WAV、context.json |
| 逐帧裁剪检查 | [reports/geometry_checks.json](../../../outputs/film_expansion/cut_repair_20261017/work/lierizhuoxin_repaired/reports/geometry_checks.json) | 216 个相交帧，其他检测脸与最终框交集均为 0 |
| 实际音轨检查 | [reports/media_checks.json](../../../outputs/film_expansion/cut_repair_20261017/work/lierizhuoxin_repaired/reports/media_checks.json) | 10 个 MP4 均实际解码出非静音音轨 |
| 来源与本轮反馈 | [source.json](../../../outputs/film_expansion/cut_repair_20261017/work/lierizhuoxin_repaired/source.json)、[reports/user_feedback.json](../../../outputs/film_expansion/cut_repair_20261017/work/lierizhuoxin_repaired/reports/user_feedback.json) | 不把用户反馈伪装成生产发布授权 |
| 导出状态 | [reports/export.json](../../../outputs/film_expansion/cut_repair_20261017/work/lierizhuoxin_repaired/reports/export.json) | 全部 pending，发布 0 |

剩余“头儿”在可靠视觉范围内不足 1 秒，无法在每侧 0.5 秒上限及邻句限制下补足；本轮没有为凑长度延伸。另两项没有可保留的完整词。这些均保留原因，不伪造已通过结果。

## 回归、计时与限制

真实记录回放先失败：2 个旧候选，断言“utterance_000022 应有完整片段”不成立。修复后同一记录回放通过，得到 5 个候选。回放脚本在实验根目录 `replay.py`，只替代媒体编码以缩短定位循环；实际产物来自随后 `run_repair.py` 调用正式阶段，没有替代模型输出或批准状态。

新增测试覆盖：几何子区间重组、不跨缺帧/身份冲突、最终固定框缩小留白仍排除其他脸、短句只使用有界可见准备/收尾。全量 **832 passed / 1 skipped**；Ruff 全源码/测试 lint、format 与相关 Pyright 通过。测试记录为实验根目录 `tests.log`。

| 实际重跑阶段 | 墙钟秒 |
|---|---:|
| select | 3.45 |
| annotate | 23.59 |
| export | 0.01 |

复用上轮缓存后，本轮新增 LLM 调用 **5 次**，用量 {'prompt_tokens': 12902, 'completion_tokens': 231, 'total_tokens': 13133}。缓存目录还包含旧调用，不能把其中累计用量都算成本轮新增成本。

实际输出仍需听音看片复核；逐帧几何检查基于已有检测结果，不等于新的独立人脸检测验收。本轮未运行 preprocess / Blendshape 提取，不外推整片产出率。

实验根目录为 `outputs/film_expansion/cut_repair_20261017/`，保存 `config.yaml`、`run_repair.py`、`run.log`、测试记录及复核页构建脚本。重跑（会复用本轮工作目录，整理素材前请先保留人工填写）：

```bash
PYTHONPATH=. .venv/bin/python outputs/film_expansion/cut_repair_20261017/run_repair.py
```

需要现有 DeepSeek 环境变量；仅重新计算受影响的切片与标注，不重跑上游模型。使用 [diagnosing-bugs 技能](/home/boon_zhu/.codex/skills/matt/engineering/diagnosing-bugs/SKILL.md) 建立复现和回归。代码、测试及报告均留在工作区，未提交 Git。
