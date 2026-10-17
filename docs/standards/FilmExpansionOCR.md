# 影片管线 OCR 输入与产物

影片扩容入口：`python -m src.data.film_expansion pipeline=film_expansion`。独立编排与既有 preprocess 共享[原始片段契约](RawDataContract.md)。

## 输入与配置

`configs/pipeline/film_expansion.yaml` 默认 `transcription_source: ocr`；需要原有 ASR 路径时显式覆盖为 `asr`。不会自动回退或同时运行两条识别路径。

影片清单至少包含：

```json
{
  "film_id": "film_001",
  "source_version": "v1",
  "video_path": "data/film_expansion/movie.mp4",
  "script_path": "data/context/cs2_video/transcripts/movie.txt",
  "selected_characters": ["角色甲"],
  "subtitle_roi": [0.12, 0.80, 0.88, 0.96]
}
```

`subtitle_roi` 是人工确认的归一化矩形 `[left, top, right, bottom]`；示例位置不适用于所有影片。可选 `processing_ranges: [[598, 612]]` 限制试跑范围，默认整片。

默认固定每 0.5 秒采样，4 个独立 OCR 工作线程、每实例内部 2 线程；单路流式解码、有界队列、按原片顺序回收。线程数、模型检测长边、截图质量及全部清理阈值通过 `film_expansion.ocr` 配置。

```bash
.venv/bin/python -m src.data.film_expansion pipeline=film_expansion \
  pipeline.film_expansion.manifest=data/film_expansion/input.json \
  pipeline.film_expansion.action=stage pipeline.film_expansion.stage=prepare

.venv/bin/python -m src.data.film_expansion pipeline=film_expansion \
  pipeline.film_expansion.manifest=data/film_expansion/input.json \
  pipeline.film_expansion.action=stage pipeline.film_expansion.stage=transcribe
```

## 阶段衔接

`prepare → transcribe → match → align → track → identify → select → annotate → export`。OCR 复用既有 `transcribe` 阶段和下游文本记录接口，不依赖实验脚本。

1. `transcribe` 保存原片混合音轨；OCR 路径不加载 ASR 或 VAD。
2. OCR 保存逐帧文本、检测框、置信度及原片位置；根据字幕带几何清理，同一行文字先合并，再做相邻采样整句投票。
3. 单字、单次出现、并列或多个重复版本等保留为疑点；不直接删除数字和英文。排除框保留供核查。字幕带无法估计时保留原文且全部标疑点。
4. `match` 接收候选及疑点，继续剧本角色/场次匹配和既有文本复核。
5. `align` 对给定文本进行音频定位；后续仍按音频和视觉证据确定最终切分点。

### LLM 文本核对

默认启用 `film_expansion.text_llm.ocr_cleanup` 和 `script_match`，沿用
`context_generate` 的后端与环境变量密钥。可分别设为 `false` 做规则对照；
不自动回退到 ASR。`batch_size`、`max_gap` 控制连续核对窗口，`scene_count`
控制候选剧本场次数，`max_tokens` 为这两类任务的输出预算。

当前执行顺序是：`transcribe` 只做 OCR 与规则清理；`match` 先做剧本初步匹配，
再结合匹配场次原文核对 OCR 疑点，若观察文字发生改变则重新匹配，最后生成人工文本复核模板。
OCR 核对只输出疑点的处理决定，不输出整份剧本；不会清除尚未解决的语义歧义。
`script/cleaned_ocr.json` 保存这一步的最终文字及关联证据，`transcripts/merged.json`
仍是初始规则候选。

- OCR LLM 只处理规则疑点，并查看同批相邻文字。保留或清理后的文字必须逐字来自
  该目标的识别版本，清理只允许取连续子串，不允许拼造、纠错造字或改变否定词。
  明确背景文字可排除；无法确认时保留待复核。原规则文字和疑点随记录保留。
- 剧本 LLM 联合核对连续台词、候选场次解析行和带编号的原文行。允许一条剧本台词
  对应多个字幕条目，以及原文动作中的发言。返回必须覆盖每个输入编号并引用合法
  场次、角色、原句；不生成切点，不改写观察文字。引用校验通过仅表示证据合法。
  较长精确锚点会补入相邻场次，半径由 `text_llm.scene_neighbor_radius` 控制。
  重复人名、短句提供多处位置提示，要求结合连续情节判断，无法区分可返回 uncertain。
- 两类任务的输入超预算、无效返回或引用错误会记录到核对报告，相应疑点继续保留；
  缺少 API 密钥是共用配置错误，会停止阶段。人工修正仍通过文本复核模板导入。

`allow_unreviewed_drafts=true` 只用于隔离试跑：未复核的自动簇名可以生成切片和
context 草稿，但 `naming_status=pending` 的片段保持 pending，即使填写片段 approved
也不能导出。默认关闭；正式命名仍需导入簇复核或命名批次抽查决定。

### 独立人脸参照与联合音频定位

身份命名不再使用“台词说话时只有一张脸”作为投票依据。影片清单可提供
`face_references` 列表，每项包含 `character_name`、`confirmed: true`、`image_path`
及来源记录 `provenance`；图片必须能定位单张人脸。已人工确认的历史参照也可提供
同一 ArcFace 模型生成的 `embedding_path`（NPZ 内为 `embedding`），并记录原复核来源。
没有独立参照或匹配不明确时保留未知，可直接人工复核簇名。

匹配由 `reference_threshold` 和 `reference_margin` 控制。一个角色可匹配多个簇；
逐候选保存各角色余弦相似度，冲突簇不自动命名。草稿仅采用该候选自身匹配到的角色，
不把整个簇的名字盲目传播给未匹配成员。人物可见仍不等于正在开口，最终需结合音轨复核。

同场次、同处理区间的相邻字幕在配置的 `joint_alignment_gap` 和 `asr_limit`
约束下联合对齐，再按原字幕字符范围分配时间对齐信号；不凭零时长单字直接判定台词缺失。
对齐文本不符、组内时间倒退或对齐单元跨字幕边界时保留待定，不猜切点。
`alignment/groups.json` 保存联合窗口及失败原因。

切片阶段按同一匿名轨迹、连续帧及一致身份重新组合几何裁剪子区间，保存为
`candidates/selection_visual.json`；不把固定裁剪拆分点直接当作遮挡或发音边界。
最终时段重算固定框，默认 25% 留白冲突时按 `crop_padding_fallbacks` 尝试 15%、5%，
每次仍要求完整覆盖目标脸框且逐帧排除其他脸。缺帧或身份冲突不重组。
短句可在邻词、其他已知发言及可见范围约束下，以 `max_context_padding`（默认每侧
0.5 秒）保留紧邻的准备/收尾，仅补足最短长度；不足时仍待定。

文本复核的字幕搜索窗口明确标注为非最终切点。待定切片预览使用 `proposed`
起止，并以同编号命名，不再把整段可见范围编码成推荐切片；无法安全裁剪时只提供原画面及错误记录。

字幕首次/末次显示范围不是发音边界。候选取显示范围前后可配置的音频搜索余量（默认各 1 秒，末端另加一个采样间隔），并裁到当前声明处理范围；`time_scope` 明确标为 `subtitle_display_search_window`。不能将其直接用作最终交付范围。

## 持久产物与缓存

工作目录为 `{work_root}/{film_id}/`，默认在 `outputs/film_expansion/` 下。

| 相对路径 | 内容 |
|---|---|
| `transcripts/segments.json` | 所有原始 OCR 采样 |
| `transcripts/merged.json` | 下游可消费的候选、搜索范围、来源和疑点 |
| `transcripts/ocr/rule_merged.json` | LLM 介入前的规则候选，供逐项对照 |
| `transcripts/ocr/llm_review.json` | OCR 疑点的输入、建议、失败原因 |
| `transcripts/ocr/cleanup.json` | 字幕带、全部逐帧保留/排除框及候选投票 |
| `transcripts/ocr/pending.json` | 疑点候选；不表示已由 LLM 或人工解决 |
| `transcripts/ocr/{signature}/samples.jsonl` | 有序的原始识别记录 |
| `transcripts/ocr/{signature}/crops/` | 与采样编号对应的截图，配置可关闭 |
| `transcripts/ocr/{signature}/cache/` | 每个成功采样的结果及校验和，支持中断恢复 |
| `transcripts/ocr/{signature}/summary.json` | 扫描数量、解码及墙钟计时 |
| `script/rule_matches.json` | LLM 介入前的剧本匹配结果 |
| `script/semantic_review.json` | 连续台词匹配输入、返回与引用检查 |
| `script/cleaned_ocr.json` | 有剧本语境的 OCR 核对之后的文字及关联 |
| `script/timeline.json` | 文本复核之后供对齐消费的台词时间线 |
| `alignment/groups.json` | 联合对齐窗口、相关台词编号和状态 |
| `annotations/cache/*.evidence.json` | 包括 OCR/匹配在内的实际 LLM 提示词、模型、用量及版本 |
| `review/clips/{clip_id}/{signature}/` | 同编号裁剪视频、原画面、独立 WAV 与 `context.json` |

扫描内容签名包括原片、范围、字幕区域、OCR 包版本、本地权重内容和扫描配置。清理阈值变动会重算清理，但不使成功的原始识别缓存失效；模型/原片/采样方式变化隔离缓存。阶段缓存校验真实产物内容，解码提前结束或推理失败不登记为成功。

`supported` 仅为规则证据状态。实际发言、说话人、场次及最终片段仍按管线复核与准入规则处理，不由重复次数自动批准。生产模块不导入 `scripts/`，实验脚本与测试可留在工作区独立核查。
