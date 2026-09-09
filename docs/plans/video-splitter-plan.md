# video_splitter.py 实现计划

> 日期：2026-08-10 | 第二批数据管线收尾 | ✅ **Grilling 完成（13 项决议，含 Q13 三层→两层收缩）**，决议记录见 §十三

## 一、Context

`video_splitter.py` 是数据管线最上游工具，负责将长源视频按 `segments.json` 清单切成 `{clip_id}/` 片段目录，供 `preprocess.py` 消费。这是第二批数据管线唯一延后项（G-P9 决议："先完成 preprocess.py，打通链路后再追加 video_splitter.py"），当前正是补齐时机。

preprocess.py 固定接收已切好的 `{clip_id}/` 目录（G-P1 决议，preprocess 不做切分）。**消费契约**（[preprocess.py:311-386](../../src/data/preprocess.py#L311-L386) `_scan_clips()`），每个 `data/raw/{clip_id}/` 目录需含：
- `video.mp4`（**带音轨**——preprocess `_extract_audio()` 用 PyAV 从容器提取，若被丢弃则 ASR 对齐链路断裂）
- `transcript.txt`（UTF-8，非空 → `ClipInfo.transcript`）
- `context.json`（**可选**，含 `dialogue_context` + `character_overview` **嵌套 dict**，G-P5：preprocess 内部自行 `json.dumps`，这里不做）

> 2026-09-05 契约扩展（ADR-0006，见 [emotiontalk-import-plan.md](emotiontalk-import-plan.md) §三·五）：`audio.wav` 为**可选**语音源，存在时 preprocess 音频链路优先消费它，否则回退 `video.mp4` 音轨。EmotionTalk 导入采用此形态；video_splitter 产物不受影响。

## 二、设计决策（已与用户确认）

| # | 决策 | 选择 | 理由 |
|---|------|------|------|
| 1 | 输入格式 | **segments.json 清单** | 与标注数据（时间戳+台词+上下文）对接自然，context 数据内嵌 |
| 2 | 切分方式 | **全 PyAV stream copy（唯一模式，Q1）** | 视频+音频同容器切割、时间戳同源同步、零代际损失、快；OpenCV 无法写音轨且会双重重编码（见比对） |
| 3 | clip_id | **清单指定，缺省自动生成** | 模板 `clip_{:04d}` 顺序生成，兼容 B2-5 统一 ID 前缀约定 |
| 4 | 输出结构 | 与 `_scan_clips()` 契约完全对齐 | 单文件双流 `video.mp4`，preprocess.py **零改动** |

> G-P7"OpenCV 管视频"是 preprocess 帧率重采样场景的决策；切分是唯一视频+音频必须同时处理的环节，用 PyAV 是原则性偏离，已在 Grilling 中确认。

## 三、文件变更

| 文件 | 操作 |
|------|------|
| `src/data/video_splitter.py` | **新建**（本计划主体） |
| `tests/test_video_splitter.py` | **新建** |
| `configs/pipeline/default.yaml` | 追加 `video_splitter:` 节 |

preprocess.py **不改**。

## 四、Manifest 输入格式（`segments.json`）

```json
{
  "source_video": "path/to/long.mp4",        // 可选，顶层默认源
  "segments": [
    {
      "source": "override.mp4",               // 可选，段级覆盖
      "clip_id": "clip_0001",                 // 可选，缺省自动生成
      "start": 0.0, "end": 5.2,               // 秒，必需
      "transcript": "台词文本",                 // 必需非空
      "dialogue_context": "前后对话上下文",      // 可选
      "character_overview": {"name": "...", "traits": [], "current_emotion": "..."}  // 可选嵌套 dict
    }
  ]
}
```

**源路径 2 层优先级（Q2，第三层已由 Q13 移除）**：段内 `source` > manifest 顶层 `source_video`。全缺 → 报错。相对路径相对 manifest 所在目录解析。源文件存在性在 manifest 加载阶段 fail-fast 校验（Q3）。

**校验**（中文错误消息，供 `pytest.raises(match=...)` 匹配）：
- manifest 不存在 → `manifest 文件不存在: {path}`
- `segments` 缺失/空 → `manifest 缺少非空的 segments 列表`
- `start`/`end` 非数值或 `start<0` 或 `end<=start` → `时间区间非法`
- `transcript` 空 → `台词文本不能为空`
- `character_overview` 非 dict → `character_overview 必须为嵌套对象`（G-P5）
- clip_id 重复 → `重复的 clip_id: {cid}`（避免静默覆盖；含 auto 与显式冲突，Q12）
- 源视频文件不存在 → `源视频文件不存在: {path}`（Q3 fail-fast）
- 片段重叠 → **仅 warning**（附重叠区间详情，Q5），不报错
- 片段间间隙 → **不校验**（Q5）

## 五、配置节（`configs/pipeline/default.yaml`）

```yaml
video_splitter:
  output_dir: "data/raw"               # {clip_id}/ 的父目录
  clip_id_template: "clip_{:04d}"      # 缺省 clip_id 生成模板（决策3）
```

`__init__` 校验：`clip_id_template` 不含 `{` 占位符 → `ValueError`（决策3 模板校验；Q1/Q6 移除 cut_mode、Q2/Q13 移除默认源后仅剩此校验）。

## 六、模块结构（镜像 blendshape_extract.py 约定）

```python
"""视频切分器：PyAV 流拷贝 → {clip_id}/ 片段目录。  （Usage: CLI + Python API）"""
from __future__ import annotations
logger = logging.getLogger(__name__)

# ---- 异常类 ----
class VideoSplitError(Exception): """视频切分过程中不可恢复的错误。"""

# ---- 数据结构 ----
@dataclass
class SegmentInfo:
    clip_id: str; source_video: str; start: float; end: float
    transcript: str; dialogue_context: str = ""
    character_overview: dict[str, object] | None = None

# ---- 视频切分器 ----
class VideoSplitter:
    def __init__(self, cfg: DictConfig) -> None            # 存配置 + 校验 clip_id_template
    # ---- Manifest 解析 ----
    def load_manifest(self, manifest_path) -> list[SegmentInfo]
    def _validate_segment(self, raw, manifest_dir, top_source, idx) -> SegmentInfo
    def _auto_clip_id(self, n: int) -> str                 # template.format(n)
    def _check_overlaps(self, segments) -> None            # 重叠仅 warning
    # ---- 容器助手 ----
    @staticmethod _open_source(source) -> (container, video, audio)   # av.open+取流；无视频流 → VideoSplitError；惰性 import av（Q11）
    @staticmethod _duration_seconds(container) -> float | None        # 兼容 PyAV 新旧版本单位
    def _validate_range(self, segment, duration_sec) -> None         # end 超时长 → VideoSplitError
    def _verify_output(self, output_path) -> None                     # 重开校验 ≥1 视频帧
    # ---- 切割 ----
    def _cut_stream_copy(self, segment, output_path) -> None # 唯一切分方式（决策2/Q1，无分派）
    # ---- 单片段 ----
    def _write_transcript(self, clip_dir, segment) -> Path
    def _write_context(self, clip_dir, segment) -> Path | None   # 全空则不写 context.json
    def _process_one(self, segment, force) -> dict           # skip 判定 → mkdir → cut → 写文件 → report
    # ---- 主编排 ----
    def run(self, manifest_path, force=False) -> list[dict]  # B2-12 错误隔离

# ---- 便捷函数 ----
def split_video(manifest_path, cfg=None, force=False) -> list[dict]

# ---- CLI ----
def main() -> None   # G9 三层优先级模式
if __name__ == "__main__": main()
```

`_process_one` skip 逻辑（B2-13，Q4）：`(clip_dir/"video.mp4").is_file() and (clip_dir/"transcript.txt").is_file() and not force` → report `{"status": "skipped"}`。异常 `logger.exception` + report `{"status":"error"}` + **best-effort 清理部分产物**（video.mp4 / transcript.txt / context.json，Q4），不中断批量（B2-12）。

`context.json` 写入规则：`dialogue_context` 或 `character_overview` 任一非空才写；`character_overview` **原样嵌套 dict** 写出（G-P5，不做 `json.dumps`）。

## 七、PyAV 切割算法（核心）

### 7.1 stream copy（唯一模式，主线）

```python
def _cut_stream_copy(self, segment, output_path):
    in_c, video, audio = self._open_source(segment.source_video)   # av.open+取流（Q11）
    try:
        self._validate_range(segment, self._duration_seconds(in_c))
        # 向后定位到 start 前最近 keyframe（决策2：keyframe 对齐起点）
        in_c.seek(int(segment.start / video.time_base), stream=video,
                  backward=True, any_frame=False)
        out_c = av.open(str(output_path), "w", format="mp4")
        try:
            out_video = out_c.add_stream(template=video)
            out_audio = out_c.add_stream(template=audio) if audio else None
            video_done = audio_done = False
            for packet in in_c.demux():
                if packet.dts is None:
                    continue
                t = packet.dts * packet.stream.time_base     # 秒
                if packet.stream.type == "video":
                    if t > segment.end: video_done = True; continue
                    packet.stream = out_video; out_c.mux(packet)
                elif packet.stream.type == "audio" and out_audio is not None:
                    if t < segment.start: continue           # 音频帧级精确起点
                    if t > segment.end: audio_done = True; continue
                    packet.stream = out_audio; out_c.mux(packet)
                if video_done and audio_done: break           # EOF 兜底
        finally:
            out_c.close()
    finally:
        in_c.close()
    self._verify_output(output_path)
```

关键语义：
- 包时间 = `packet.dts * packet.stream.time_base`（源流 time_base）
- 视频**不做下界过滤**（保留 keyframe 前卷帧，保证输出首个包是 keyframe）；音频**做下界过滤**（精确从 `start` 起）
- 双流各自 `done` 标志，越右界即终止；无包越界时 `demux()` 自然到 EOF
- 无音轨 → `logger.warning`（下游 `_extract_audio` 会失败，属预期），仍产出视频
- 多音轨（Q7）：固定 `streams.audio[0]`，其余忽略。文档声明源视频 `audio[0]` 必须为目标对白轨，选轨是数据准备阶段职责（operator 重排轨序或抽单轨）
- 容器逐片段重开，不跨片段缓存（Q8）
- 显式 `av.open` + `try/finally close()`（镜像 preprocess，便于测试 mock；打开/取流统一在 `_open_source`，Q11 mock 打 `av.open`）

## 八、CLI（G9 三层优先级模式，逐字镜像 blendshape_extract.main）

```
python -m src.data.video_splitter segments.json -o data/raw [--force]   # 源在 manifest 内指定（顶层或段级，Q13）
```

- 位置参数 `manifest`；`--output_dir` / `--clip_id_template` / `--cfg`（默认 `configs/pipeline/default.yaml`）/ `--force`（store_true，B2-13），均 `default=None`（无 `--source`，Q13：源只在 manifest 内指定）
- `logging.basicConfig(level=INFO, ...)`；配置文件不存在 → `print(..., file=sys.stderr); sys.exit(1)`
- `OmegaConf.to_container(cfg.video_splitter, resolve=True)  # type: ignore[assignment]` → 非 None CLI 覆盖 → `cast(DictConfig, OmegaConf.create(cfg_dict))`
- 执行后打印 `完成: {ok} 成功, {err} 失败, {skip} 跳过`

## 九、测试计划（tests/test_video_splitter.py）

镜像 test_blendshape_extract.py 约定：`TestConfig` / `TestManifest` / `TestMocked` / `TestCLI`，`unittest.mock`（非 pytest-mock），fixtures `default_cfg`（OmegaConf.create）+ `splitter`，`pytest.raises(..., match="中文子串")`，`tmp_path`。

Mock 工厂：`_make_stream(type, time_base)`、`_make_packet(dts_sec, ...)`（`dts = int(dts_sec/time_base)`）、`_make_input_container(video, audios, duration_sec, packets)`（`audios` 为音轨列表，支持多音轨 Q7、空列表 = 无音轨；`duration = int(dur*1_000_000)` 走 int 分支）。`mock.patch("av.open", side_effect=[in_c, out_c])`（Q11：patch 真实 av 模块属性，`_open_source` 内惰性 `import av` 依然生效）；`_verify_output` 用 `mock.patch.object(splitter, "_verify_output")` 短路。

| # | 类 | 用例 | 一句话中文 docstring |
|---|---|---|---|
| 1 | TestConfig | `test_default_config` | 默认配置值正确（output_dir/clip_id_template，决策3）。 |
| 2 | TestConfig | `test_invalid_clip_id_template_raises` | clip_id_template 无占位符构造抛 ValueError，匹配 "clip_id_template"（决策3）。 |
| 3 | TestManifest | `test_manifest_missing_file_raises` | manifest 不存在抛 VideoSplitError，匹配 "manifest 文件不存在"。 |
| 4 | TestManifest | `test_empty_transcript_raises` | 空台词抛 VideoSplitError，匹配 "台词文本不能为空"。 |
| 5 | TestManifest | `test_invalid_timestamps_raise` | start>=end 抛 VideoSplitError，匹配 "时间区间非法"。 |
| 6 | TestManifest | `test_auto_generate_clip_id` | 缺 clip_id 按模板生成 clip_0001/clip_0002（决策3）。 |
| 7 | TestManifest | `test_overlap_warns_not_errors` | 重叠片段仅 warning 不抛错（caplog 断言）。 |
| 8 | TestMocked | `test_cut_stream_copy_keeps_both_streams` | 对 video/audio 各 add_stream(template=...) 并 mux（决策2/契约）。 |
| 9 | TestMocked | `test_cut_filters_packets_by_dts_timebase` | 越界包（视频>end、音频<start）不入 mux。 |
| 10 | TestMocked | `test_cut_seeks_backward_keyframe` | seek 偏移=int(start/time_base) 且 backward=True。 |
| 11 | TestMocked | `test_no_audio_stream_warns_still_writes` | 无音轨仅警告，仍产出视频。 |
| 12 | TestMocked | `test_write_clip_creates_contract_files` | 目录含 video.mp4+transcript.txt+context.json（嵌套 character_overview 原样写，G-P5）。 |
| 13 | TestMocked | `test_multi_audio_picks_first` | 多音轨源固定用 streams.audio[0]，其余忽略（Q7）。 |
| 14 | TestMocked | `test_verify_output_zero_frames_raises` | 输出视频帧数为 0 时 `_verify_output` 抛 VideoSplitError（Q9）。 |
| 15 | TestMocked | `test_failure_cleans_partial_outputs` | `_process_one` 失败时清理部分产物 video.mp4/transcript.txt/context.json（Q4）。 |

TestCLI 必选：`test_help`（rc==0，stdout 含 "manifest"）、`test_missing_config_file`（rc!=0，stderr 含 "配置文件不存在"）、`test_required_args`（无参数 rc!=0）。补充可选：`test_context_json_omitted_when_empty`、`test_skip_existing_without_force` / `test_overwrite_on_force`、`test_out_of_range_duration_raises`、`test_duplicate_clip_id_raises`、`test_missing_source_raises`（Q3）。

## 十、实施顺序

1. `configs/pipeline/default.yaml` 追加 `video_splitter:` 节（output_dir + clip_id_template）
2. 骨架：docstring、imports、`VideoSplitError`、`SegmentInfo`、`VideoSplitter.__init__` + clip_id_template 校验
3. Manifest 解析：`load_manifest` / `_validate_segment`（含 Q3 源文件 fail-fast）/ `_auto_clip_id` / `_check_overlaps`（Q5）
4. 容器助手：`_open_source` / `_duration_seconds` / `_validate_range` / `_verify_output`
5. `_cut_stream_copy`（唯一模式，Q1/Q6）
6. `_write_transcript` / `_write_context` / `_process_one`（Q4 失败清理）/ `run`
7. `split_video` + `main()` CLI
8. `tests/test_video_splitter.py`
9. 质量门：`ruff check` + `ruff format` + `pyright` + `pytest tests/test_video_splitter.py -v`
10. 收尾：更新 `docs/plans/preprocess-plan.md` 决策表（G-P9 ✅）、`.claude/rules/implementation-status.md`、`CLAUDE.md` 测试计数与 CLI 命令

## 十一、验证

```bash
# 代码质量
ruff check src/data/video_splitter.py tests/test_video_splitter.py
ruff format src/data/video_splitter.py tests/test_video_splitter.py
pyright src/data/video_splitter.py

# 单元测试
pytest tests/test_video_splitter.py -v

# 全量回归（85 + 新增 ≈ 100 项）
pytest tests/ -v

# 模块导入
python -c "from src.data.video_splitter import VideoSplitter, split_video; print('OK')"

# CLI 帮助
python -m src.data.video_splitter --help

# 集成冒烟（需一个带音轨的小视频 + 两段 segments.json）
python -m src.data.video_splitter segments.json -o data/tmp_split/ --force   # segments.json 需含 source_video 或段级 source（Q13）
ls data/tmp_split/clip_0001/   # 应含 video.mp4 + transcript.txt + context.json
# 端到端冒烟：切分产出喂给 preprocess
python -m src.data.preprocess data/tmp_split/ -o data/tmp_processed/ --max_workers 1
```

## 十二、风险与对策

| 风险 | 对策 |
|------|------|
| stream copy 起点非帧精确（keyframe 前卷） | 决策2 已接受；ASR 强制对齐对微小偏移鲁棒，preprocess 会重采样 30fps |
| PyAV `container.duration` 单位版本差异 | `isinstance(d, int)` 分支归一化（新版秒/Fraction，旧版 AV_TIME_BASE 微秒）；`None` 时跳过时长校验 |
| mp4 muxer 陷阱（AAC priming、B 帧负 pts） | `_verify_output` 重开校验 ≥1 视频帧兜住不可播放输出 |
| 无关键帧索引格式 seek 退化 | 时长校验兜底 + warning |
| 无音轨源 | 切分时显式 warning（下游 `_extract_audio` 失败属预期） |
| 部分包无 dts（mkv 首包） | `packet.dts is None` 跳过，避免崩溃 |
| 切分失败留下半成品 clip | `_process_one` 失败时清理部分产物（Q4），重跑不误判完成 |

---

## 十三、Grilling 决议记录

> 日期：2026-08-06（Q1–Q12）/ 2026-08-10（Q13）| ✅ **Grilling 完成** | 已决议 13 项

| # | 问题 | 决议 | 影响范围 |
|---|------|------|---------|
| Q1 | reencode 模式是否纳入 v0.1 | **砍掉 reencode**：v0.1 仅 stream_copy。无实际使用场景（preprocess 反正重编码到 30fps），且自带 AAC priming/B 帧缺陷 | §五 配置、§六 模块结构、§七 切割、§九 测试 |
| Q2 | 段级 source 与默认源优先级 | **保留段级 `source`；删 `cfg.default_source_video`**。优先级 3 层：段级 > manifest 顶层 > CLI `--source`/实参（**第三层已由 Q13 移除**） | §四 源路径、§五 配置 |
| Q3 | 源视频存在性校验位置 | **manifest 加载阶段 fail-fast**：`_validate_segment` 做 `isfile` 检查，缺失抛 `VideoSplitError("源视频文件不存在")`；`av.open` 运行时失败仍走 B2-12 | §四 校验、§六 load_manifest |
| Q4 | skip 判定与部分输出 | **skip 基准 = `video.mp4` 且 `transcript.txt` 都存在**（契约完整性）；`_process_one` 失败时 best-effort 清理 video.mp4/transcript.txt/context.json，失败 clip 不伪装完成 | §六 _process_one |
| Q5 | 重叠与间隙校验 | **重叠仅 warning**（附重叠区间详情，不报错、不加开关）；**间隙不校验**（拍摄静音常态） | §四 校验 |
| Q6 | `cut_mode` 配置键是否保留 | **移除 `cut_mode` 键及其校验/分派**，切分方式固定 stream_copy（YAGNI，将来可加回） | §五 配置、§六 模块结构、§八 CLI |
| Q7 | 多音轨源如何选择 | **固定 `streams.audio[0]`，不加配置键**。选轨是数据准备阶段职责：文档声明源视频 `audio[0]` 必须为目标对白轨，否则 operator 应重排轨序或抽单轨 | §七 关键语义 |
| Q8 | 逐片段重开 vs 容器缓存 | **逐片段重开，不缓存**。open 开销毫秒级；多源 manifest 使缓存生命周期复杂、异常易泄漏句柄；自包含可测 | §七 关键语义 |
| Q9 | `_verify_output` 必要性 | **保留，轻量实现**（只查 `streams.video[0].frames > 0`，不解码）。价值在切分时刻清晰归因坏产物，避免延迟到 preprocess 才暴露；兜底 seek 退化 | §六、§十二 |
| Q10 | `run`/`split_video` 实参命名 | **统一为 `default_source`**（`split_video(manifest_path, default_source=None, cfg=None, force=False)`）；CLI 保留 `--source` 短名映射。避免 `source_video` 误导为"覆盖一切"（**该实参与 CLI 旗标已由 Q13 整体移除**） | §六、§八 |
| Q11 | 惰性导入下 av 的 mock 路径 | **`mock.patch("av.open", ...)` patch 真实模块属性**（函数内 `import av` 返回同一 `sys.modules` 对象，调用时才查属性）；`mock.patch("src.data.video_splitter.av.open")` 会 AttributeError。`_verify_output` 用 `mock.patch.object` 短路 | §九 测试 |
| Q12 | auto clip_id 与显式冲突 | **冲突即报错**（`重复的 clip_id`），不自动跳过。混合命名是少见用法，清晰报错让 operator 补 id；跳号会掩盖命名意图 | §四 校验 |
| Q13 | 三层优先级是否保留（CN-CVS 结构考察） | **收缩为两层**：删除 CLI `--source` 与 `run`/`split_video` 的 `default_source` 实参，仅保留段级 `source` + manifest 顶层 `source_video`。理由：CN-CVS 为已预切分语料（20 万独立剪辑），多文件结构无法用单个兜底源表达；影视剧 1 集 1 manifest 由顶层覆盖 | §四 源路径、§六 模块结构、§八 CLI、§十一 冒烟 |
