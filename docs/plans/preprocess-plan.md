# preprocess.py 实现计划

> 生命周期契约更新（2026-11-22）：本文保留历史设计与运行事实。后续结果判定、续跑、指定重试及状态查询统一通过生命周期模块，旧结果仅显式导入；以[集中问题审阅接口契约](failure-review-interface.md)为准。历史 checkpoint／失败清单格式不再作为新调用方接口。

> 日期：2026-07-30 | 第二批数据管线收尾

---

## 一、Context

`preprocess.py` 是数据管线的批量编排器，被 mediapipe-plan.md 列为第二批唯一延后项。延后理由是"输入格式需进一步明确"。现在三个管线脚本（blendshape_extract、asr_align、text_summarize）已完成并经过 62 项测试验证，`preprocess.py` 是打通"原始视频 → 训练就绪数据"的最后一块拼图。

**为何现在实现**：它不依赖第三批模型代码，只需调用已完成的三管线脚本。投入产出比极高（纯编排代码，代码量 ≤500 行）。第三批模型开发期间的集成冒烟测试需要它产出真实数据（docs/architecture/ModelConstruction.md §10.5.1 明确要求）。

---

## 二、职责范围

### 核心处理
| # | 职责 | 技术方案 |
|---|------|---------|
| 1 | **音轨提取** | PyAV（已安装，内置 ffmpeg 库）从视频容器提取音频流 |
| 2 | **人声分离（demucs）** | `demucs.api.Separator` Python API，模型 `htdemucs` |
| 3 | **音频重采样 → 16kHz** | `torchaudio.transforms.Resample`（已安装） |
| 4 | **帧率重采样 → 30fps** | OpenCV VideoCapture/VideoWriter 逐帧重采样（G-P7） |
| 5 | **调用三脚本** | 遍历片段，调 `extract_blendshapes` / `align_audio` / `summarize_text` |

> **视频切分**（`src/data/video_splitter.py`）作为独立工具脚本，产出 `{clip_id}/` 目录结构供 preprocess.py 消费。preprocess.py 固定接收已切好的 `{clip_id}/` 目录。

### 批量编排
| # | 职责 | 技术方案 |
|---|------|---------|
| 7 | **并发** | `concurrent.futures.ThreadPoolExecutor`（N8 决议：text_summarize 并发） |
| 8 | **限速** | 读取 `requests_per_second` 配置，`time.sleep` 间隔控制（G14） |
| 9 | **进度条** | `tqdm`（已安装，G15：三个子脚本无 tqdm） |
| 10 | **错误恢复** | 单片段失败 → ERROR 日志 + 继续处理后续（B2-12） |
| 11 | **断点续跑** | 跳过已存在输出文件 + `--force` 覆盖（B2-13 模式） |

### 不在范围
- 时间平滑（Catmull-Rom）— 第五批
- 多视频并行 — G20 决议：当前版本不做
- 异步 LLM 调用 — N8 决议：ThreadPoolExecutor 而非 asyncio

---

## 三、模块设计

### 3.1 文件位置
- 源码：`src/data/preprocess.py`
- 测试：`tests/test_preprocess.py`
- 配置：`configs/pipeline/default.yaml` 新增 `preprocess` 节

### 3.2 模块结构（遵循现有管线脚本模式）

```
ClipPreprocessor (class)
├── __init__(cfg: DictConfig)           ← 存储配置，验证关键值
├── _extract_audio(video_path) → Path   ← PyAV 提取音频 → 16kHz WAV
├── _separate_vocals(audio_path) → Path ← demucs 人声分离
├── _resample_video(video_path, fps) → Path ← 帧率重采样
├── _process_one(clip) → dict           ← 调三脚本处理单个片段
├── _call_summarize(texts) → dict       ← 带限速的 LLM 摘要调用
├── process(input_dir, output_dir, force) → list[dict] ← 主编排方法
└── _checkpoint_{load,save}()           ← 断点续跑

preprocess_clips(input_dir, output_dir, cfg=None, force=False) → list[dict]  ← 便捷函数
main() → None                          ← CLI (argparse, G9 模式)
```

### 3.3 关键类

```python
@dataclass
class ClipInfo:
    """单个片段的元数据。"""
    clip_id: str           # 统一 ID 前缀（B2-5）
    video_path: Path       # 预处理后的视频路径（30fps）
    audio_path: Path       # 提取的人声音频（16kHz WAV）
    transcript: str        # 台词文本
    context: str           # 对话上下文
    character_overview: str  # 角色概述 JSON 字符串
```

### 3.4 CLI 接口（argparse，G9 模式）

```
python -m src.data.preprocess INPUT_DIR -o OUTPUT_DIR [options]

Required:
  input_dir                 原始数据目录

Optional:
  -o, --output_dir          输出目录（默认: data/processed/）
  --cfg                     管线配置文件（默认: configs/pipeline/default.yaml）
  --force                   覆盖已存在的输出（B2-13）
  --keep_video              保留重采样后的视频文件（默认删除，G-P6）
  --max_workers             并发线程数（默认从 YAML 读取）
```

---

## 四、输入/输出格式

### 4.1 输入目录结构（每个片段一个子目录）

```
data/raw/{clip_id}/
├── video.mp4            # 原始视频（任意分辨率/帧率）
├── transcript.txt       # 台词文本（UTF-8）
├── audio.wav            # 可选（ADR-0006）：独立语音源，存在时音频链路优先
└── context.json         # 可选（B2-5）：结构化上下文
    {
      "current_line": "角色正在说的台词",
      "dialogue_context": "前后2-3句对白，带说话人标签",
      "character_overview": {
        "name": "...",
        "traits": ["..."],
        "current_emotion": "..."
      }
    }
```

> **G-P5**: preprocess.py 内部负责将 `character_overview` 嵌套对象通过 `json.dumps()` 序列化为字符串，再传给 `summarize_text()`。

### 4.2 输出目录结构

```
data/processed/{clip_id}/
├── {clip_id}_vocals.wav         # 人声（16kHz 单声道）
├── {clip_id}_blendshape.npy     # (T, 52) float32
├── {clip_id}_alignment.json     # [{start, end, text, score}, ...]
├── {clip_id}_summary.json       # {emotion, traits, context}
└── {clip_id}_report.json        # 单片段处理报告（G-P8）
```

> **G-P6**: `video_30fps.mp4` 默认在 blendshape 提取完成后删除（训练阶段不消费视频）。`--keep_video` flag 保留调试用。

### 4.3 处理流程

```
data/raw/{clip_id}/
  │
  ├── video.mp4 ──→ [PyAV 提取音频] ──→ audio_raw.wav
  │                  [OpenCV 帧率重采样] ──→ video_30fps.mp4 (用完即删)
  │                                             │
  ├── audio_raw.wav ──→ [demucs 人声分离] ──→ vocals.wav
  │                     [torchaudio 16kHz] ──→ {id}_vocals.wav
  │                                            │
  ├── {id}_vocals.wav + transcript.txt ──→ [ASRAligner] ──→ {id}_alignment.json
  │
  ├── video_30fps.mp4 ──→ [BlendshapeExtractor] ──→ {id}_blendshape.npy
  │                         └── (G-P6: 完成后删除 video_30fps.mp4)
  │
  └── context.json ──→ [json.dumps] ──→ [LLMTextSummarizer] ──→ {id}_summary.json
```

> **G-P7**: PyAV 管音频提取，OpenCV 管视频帧率重采样。

---

## 五、配置设计

### 5.1 新增 `configs/pipeline/default.yaml` 节

```yaml
preprocess:
  # 输入/输出
  input_dir: "data/raw"
  output_dir: "data/processed"

  # 音视频处理
  demucs_model: "htdemucs"        # demucs 模型（htdemucs / htdemucs_ft）
  skip_demucs: false              # 跳过人声分离（当音频已是纯人声时，G-P2）
  keep_video: false               # 保留重采样视频（默认删除，G-P6）
  target_fps: 30                  # 帧率重采样目标
  target_sr: 16000                # 音频重采样目标

  # 批量编排
  max_workers: 4                  # ThreadPoolExecutor 线程数（N8）
  requests_per_second: 5          # DeepSeek API 限速（G14）
  checkpoint_file: "preprocess_checkpoint.json"  # 断点续跑（G-P4）
```

### 5.2 依赖新增（requirements.txt）

```
demucs>=4.0          # 人声分离
tqdm>=4.65           # 进度条（已安装，补声明）
scipy>=1.10          # 帧插值（已安装，补声明）
av                   # 音视频 I/O（已安装，补声明）
```

---

## 六、测试计划

### 6.1 测试文件结构

```python
# tests/test_preprocess.py

class TestConfig:
    def test_default_config(self, preprocessor) -> None
    def test_invalid_demucs_model_raises(self) -> None

class TestMocked:
    """Mock: demucs, 三管线脚本"""
    def test_process_one_returns_expected_keys(self)            # 输出 dict 含正确键
    def test_process_skips_existing_on_no_force(self)           # B2-13 跳过逻辑
    def test_process_overwrites_on_force(self)                  # --force 覆盖
    def test_clip_failure_does_not_stop_batch(self)             # B2-12 错误恢复
    def test_clip_failure_records_error_in_report(self)         # 报告记录失败
    def test_concurrent_summarize_respects_rate_limit(self)     # G14 限速
    def test_checkpoint_save_and_load(self)                     # 断点续跑
    def test_audio_extraction_creates_wav(self, tmp_path)
    def test_video_resample_outputs_30fps(self, tmp_path)
    def test_empty_input_dir_warns(self)
    def test_missing_transcript_raises(self)

class TestCLI:
    def test_required_args(self)
    def test_help(self)
```

### 6.2 Mock 策略
- **demucs**: Mock `demucs.api.Separator`，返回固定人声张量
- **PyAV**: Mock `av.open` 返回预设帧和音频流
- **三管线脚本**: Mock 便捷函数（`extract_blendshapes` 等），验证调用参数
- **文件系统**: `tmp_path` fixture 提供隔离文件系统

### 6.3 Fixture 模式（复用现有约定）

```python
@pytest.fixture
def default_cfg() -> DictConfig:
    return OmegaConf.create({
        "input_dir": "/tmp/raw",
        "output_dir": "/tmp/processed",
        "demucs_model": "htdemucs",
        "skip_demucs": false,
        "target_fps": 30,
        "target_sr": 16000,
        "max_workers": 2,
        "requests_per_second": 5,
        "checkpoint_file": "checkpoint.json",
    })

@pytest.fixture
def preprocessor(default_cfg) -> ClipPreprocessor:
    return ClipPreprocessor(default_cfg)
```

---

## 七、实现步骤

| 步骤 | 内容 | 预估 |
|------|------|------|
| 1 | 更新 `requirements.txt`（demucs, tqdm, scipy, av） | 小 |
| 2 | 新增 `configs/pipeline/default.yaml` 的 `preprocess` 节 | 小 |
| 3 | 实现 `ClipInfo` dataclass + `ClipPreprocessor.__init__` | 小 |
| 4 | 实现音频管线：PyAV 提取 → demucs → 16kHz 重采样 | 中 |
| 5 | 实现视频管线：OpenCV 帧率重采样 → 30fps | 中 |
| 6 | 实现主编排：`process()` — 串行逐片 + LLM 摘要线程池并发（方案A） | 中 |
| 7 | 实现限速 + 断点续跑（rate limiter + checkpoint JSON） | 小 |
| 8 | 实现 CLI（argparse G9 模式） | 小 |
| 9 | 实现便捷函数 `preprocess_clips()` | 小 |
| 10 | 编写测试（~11 项） | 中 |
| 11 | ruff + pyright 质量检查 | 小 |

### 依赖关系
```
步骤1 ──→ 步骤2 ──→ 步骤3
                      │
              ┌───────┼───────┐
              4       5       │    （并行）
              │       │       │
              └───────┼───────┘
                      6
                      │
              ┌───────┼───────┐
              7       8       9    （并行）
              │       │       │
              └───────┼───────┘
                     10 ──→ 11
```

---

## 八、设计决策汇总

| 决策 | 选择 | 依据 |
|------|------|------|
| 类名 | `ClipPreprocessor` | 与 `clip_id` 命名一致，遵循 GLOSSARY.md |
| 便捷函数名 | `preprocess_clips` | 动词+名词，对称 `extract_blendshapes` 等 |
| CLI 框架 | argparse（G9 模式） | 遵循其他管线脚本的约定 |
| 视频切分 | **独立脚本 `video_splitter.py`** | 保持 preprocess.py 单一职责：接收已切好的 `{clip_id}/` 目录 |
| 音轨提取 | PyAV（`av.open`） | 已安装，内置 ffmpeg 库，无需系统 ffmpeg |
| 人声分离 | `demucs.api.Separator` Python API | 编程调用优于 CLI subprocess |
| 帧率重采样 | OpenCV `VideoCapture`/`VideoWriter` | 团队熟悉（blendshape_extract 已有大量使用），PyAV 专注音频（G-P7） |
| 音频重采样 | `torchaudio.transforms.Resample` | 已安装，torch 生态统一 |
| 并发方案 | **方案A**：逐片段串行（GPU 安全），仅 LLM 摘要用 `ThreadPoolExecutor` 跨片段并发（G-P3） | G20 决议 + 避免多片段 GPU 争抢 |
| 限速 | `time.sleep` + 配置 `requests_per_second` | G14 决议：调用方控制 |
| 进度条 | `tqdm` | G15 决议：仅编排层有 tqdm |
| 断点续跑 | **方案A**：片段级 checkpoint（每完成一个片段追加写入 JSON 数组）（G-P4） | 简单可靠，崩溃后重跑三脚本各自跳过已完成输出（B2-13） |
| character_overview 格式 | `context.json` 中为嵌套对象，preprocess.py 内部 `json.dumps()` 序列化（G-P5） | 人工编写友好，避免转义错误 |
| 视频中间文件 | 默认删除，`--keep_video` 保留（G-P6） | 训练阶段不消费视频，节省磁盘 |
| 报告格式 | checkpoint（机器读，片段 ID 列表）+ report（人读，完整结构）分离（G-P8） | 职责分离；报告最后统一写入 |
| video_splitter.py | 已实现 ✅（G-P9 闭环） | 第二批收尾补齐（2026-08-10），见 docs/plans/video-splitter-plan.md |
| 输入结构 | `{clip_id}/` 子目录含 video.mp4 + transcript.txt + context.json | 遵循 B2-5 `{clip_id}` 约定 |
| 配置位置 | `configs/pipeline/default.yaml` 新增 `preprocess` 节 | 与现有三节平级 |

---

## 九、风险与缓解

| 风险 | 缓解 |
|------|------|
| demucs 首次下载模型 ~80MB | 文档注明模型大小，首次运行自动缓存；提供 `skip_demucs` 选项 |
| demucs 不支持视频容器格式 | PyAV 先导出 WAV 中间文件（验证结论：demucs 仅支持 wav/mp3） |
| 无系统 ffmpeg 导致某些视频格式解码失败 | PyAV 内置 ffmpeg 库覆盖常见格式（.mp4, .mkv, .mov）；不支持的格式在开头明确报错 |
| 大视频文件内存溢出 | PyAV 逐帧处理，不持有全部帧 |
| LLM API 并发超限 | `requests_per_second` 限速 + 指数退避重试（已在 text_summarize 中实现） |

---

## 十、Grilling 决议记录

> 日期：2026-07-30 | ✅ 已决议 9 项

| # | 问题 | 决议 | 影响范围 |
|---|------|------|---------|
| G-P1 | `split_mode` 导致输入语义模糊 | **去除 `split_mode`**，视频切分独立为 `video_splitter.py` | 模块结构 §3.2、CLI §3.4、配置 §5.1、决策表 §8 |
| G-P2 | demucs 中间 WAV 导出是否必要 | **保留 PyAV 导出 WAV**（验证结论：demucs 仅支持 wav/mp3）；新增 `skip_demucs: false` | 音频管线设计、配置 §5.1、决策表 §8 |
| G-P3 | 并发模型粒度 | **方案A**：逐片段串行处理音视频（避免 GPU 争抢），仅 LLM 摘要跨片段 `ThreadPoolExecutor` 并发 | `process()` 实现、决策表 §8 |
| G-P4 | 断点续跑 checkpoint 可靠性 | **方案A**：片段级 checkpoint（每完成一个片段追加 clip_id 到 JSON 数组）。崩溃后重跑，三脚本各自跳过已完成输出（B2-13） | 配置 §5.1、实现步骤 §7 |
| G-P5 | `character_overview` 格式对齐 | `context.json` 中为**嵌套 JSON 对象**，preprocess.py 内部 `json.dumps()` 序列化为字符串传给 `summarize_text()` | 输入格式 §4.1、处理流程 §4.3 |
| G-P6 | `video_30fps.mp4` 是否保留 | **默认删除**（训练阶段不消费视频），新增 `--keep_video` flag 供调试 | 输出结构 §4.2、处理流程 §4.3、CLI §3.4 |
| G-P7 | PyAV vs OpenCV 帧率重采样 | **PyAV 管音频 + OpenCV 管视频**：PyAV 提取音轨，OpenCV 做帧率重采样（团队已熟悉） | 处理流程 §4.3、决策表 §8 |
| G-P8 | 报告格式 schema | **checkpoint（机器读，clip_id 列表）+ report（人读，完整结构含 error 详情）分离**；报告最后统一写入；失败不删中间文件 | 实现步骤 §7 |
| G-P9 | `video_splitter.py` 是否纳入本批次 | **已闭环 ✅**：先完成 preprocess.py 打通链路；2026-08-10 追加 video_splitter.py | 不在本批次范围；第二批收尾项 |

---

## 十一、验证步骤

```bash
# 代码质量
ruff check src/data/preprocess.py tests/test_preprocess.py
ruff format src/data/preprocess.py tests/test_preprocess.py
pyright src/data/preprocess.py

# 单元测试
pytest tests/test_preprocess.py -v

# 全量回归（62 + 新增 ≈ 74 项）
pytest tests/ -v

# 模块导入
python -c "from src.data.preprocess import ClipPreprocessor, preprocess_clips; print('OK')"

# CLI 帮助
python -m src.data.preprocess --help

# 集成冒烟（需一个小样本目录 data/raw/test_clip/）
python -m src.data.preprocess data/raw/ -o /tmp/test_out/ --max_workers 1
```
