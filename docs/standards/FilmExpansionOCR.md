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

字幕首次/末次显示范围不是发音边界。候选取显示范围前后可配置的音频搜索余量（默认各 1 秒，末端另加一个采样间隔），并裁到当前声明处理范围；`time_scope` 明确标为 `subtitle_display_search_window`。不能将其直接用作最终交付范围。

## 持久产物与缓存

工作目录为 `{work_root}/{film_id}/`，默认在 `outputs/film_expansion/` 下。

| 相对路径 | 内容 |
|---|---|
| `transcripts/segments.json` | 所有原始 OCR 采样 |
| `transcripts/merged.json` | 下游可消费的候选、搜索范围、来源和疑点 |
| `transcripts/ocr/cleanup.json` | 字幕带、全部逐帧保留/排除框及候选投票 |
| `transcripts/ocr/pending.json` | 疑点候选；不表示已由 LLM 或人工解决 |
| `transcripts/ocr/{signature}/samples.jsonl` | 有序的原始识别记录 |
| `transcripts/ocr/{signature}/crops/` | 与采样编号对应的截图，配置可关闭 |
| `transcripts/ocr/{signature}/cache/` | 每个成功采样的结果及校验和，支持中断恢复 |
| `transcripts/ocr/{signature}/summary.json` | 扫描数量、解码及墙钟计时 |

扫描内容签名包括原片、范围、字幕区域、OCR 包版本、本地权重内容和扫描配置。清理阈值变动会重算清理，但不使成功的原始识别缓存失效；模型/原片/采样方式变化隔离缓存。阶段缓存校验真实产物内容，解码提前结束或推理失败不登记为成功。

`supported` 仅为规则证据状态。实际发言、说话人、场次及最终片段仍按管线复核与准入规则处理，不由重复次数自动批准。生产模块不导入 `scripts/`，实验脚本与测试可留在工作区独立核查。
