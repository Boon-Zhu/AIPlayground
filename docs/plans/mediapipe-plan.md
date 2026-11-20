# 第二批 数据管线 实现计划

> 日期：2026-07-17 | 对应 §10.5 Batch 2

---

## 一、Context

按 §10.5 实现优先级，第二批实现数据管线。三个脚本（`preprocess.py` 延后），产出 `.npy`、对齐 JSON、摘要 JSON，供第三批模型组装和第四批训练使用。

**第一批已完成**的 `BlendshapeDataset._load()` 定义了数据格式契约 `(T, 52)`，`blendshape_extract.py` 必须严格遵循此格式。

### 本次范围

| 文件 | 职责 | 核心依赖 |
|------|------|---------|
| `src/data/blendshape_extract.py` | MediaPipe Face Mesh → `(T, 52)` `.npy` | `mediapipe`, `opencv-python` |
| `src/data/asr_align.py` | Qwen3-ForcedAligner → 词级时间戳 JSON | `qwen-asr` |
| `src/data/text_summarize.py` | DeepSeek API → 结构化摘要 JSON | `openai` (httpx) |

### 延后项目

- **`preprocess.py`**（视频切分 + demucs 人声分离）：输入格式（字幕/时间戳来源）需进一步明确
- **时间平滑**（Catmull-Rom 插值 + 速度损失）：归入第五批（推理后处理）

---

## 二、设计决策

| 决策编号 | 决策项 | 选择 | 理由 |
|---------|--------|------|------|
| B2-1 | 脚本组织方式 | **无状态函数 + 有状态类** | 函数供 `import` 调用；类封装模型生命周期（延迟初始化），避免重复加载 |
| B2-2 | CLI 框架 | **argparse** | 标准库零依赖；三个脚本参数简单，不需要 Hydra CLI |
| B2-3 | 便捷函数默认值 | **cfg=None 时从 `configs/pipeline/default.yaml` 加载** | 遵守 CodeStandards "所有参数必须在 YAML 中"；测试始终显式传 cfg（决议 #19） |
| B2-4 | 配置存放 | **新建 `configs/pipeline/default.yaml`** | 第四配置组，与 model/data/training 平级；管线执行参数（model_path、timeout）与训练数据参数（seq_len、stride）语义解耦 |
| B2-5 | 文件关联方案 | **统一 ID 前缀** | `{clip_id}_blendshape.npy` / `{clip_id}_alignment.json` / `{clip_id}_summary.json`。preprocess.py 后续分配 ID |
| B2-6 | DeepSeek API Key | **环境变量 `DEEPSEEK_API_KEY`** | 标准安全实践；程序化调用可通过 DictConfig 覆盖 |
| B2-7 | DeepSeek 模型 | **`deepseek-v4-flash`** | `deepseek-chat` 别名将于 2026-07-24 废弃 |
| B2-8 | Qwen3 模型选择 | **ForcedAligner-0.6B（独立对齐器）** | 假设 v0.1 数据以配音为主（台词与音频高度一致），少量改词导致的对齐误差由训练自行鲁棒 |
| B2-9 | 测试策略 | **Mock 外部依赖 + OmegaConf.create()** | 遵循第一批决议 #19；冒烟测试标记 `@pytest.mark.smoke`；无 YAML 文件依赖 |
| B2-10 | 帧率重采样 | **归入 preprocess.py** | blendshape_extract 保持 `fps_target: null`，产出原始帧率；30fps 统一由 preprocess 切分时完成 |
| B2-11 | 音轨提取 | **归入 preprocess.py** | 三个脚本各自接收独立输入文件，不假设来源相同；demucs 分离 + 16kHz 重采样由 preprocess.py 负责 |
| B2-12 | 批量处理容错 | **脚本仅单文件职责** | 批量编排（遍历、错误恢复、进度条、断点续跑）是 preprocess.py 调用方的职责 |
| B2-13 | 输出文件覆盖 | **跳过已存在文件，提供 `--force` 覆盖** | 重复运行不浪费算力，不意外覆盖；INFO 日志提示跳过 |

---

## 三、数据流

```
preprocess.py（本次不实现，仅设计调用接口）
  │
  ├── 视频片段 (.mp4) ──→ blendshape_extract.py ──→ {id}_blendshape.npy  (T, 52)
  ├── 人声音频 (.wav) ──→ asr_align.py         ──→ {id}_alignment.json  [{start, end, text, score}]
  └── 文本元数据       ──→ text_summarize.py    ──→ {id}_summary.json    {emotion, traits, context}
```

三个脚本间 **无代码依赖关系**，可并行开发。

每个脚本导出无状态便捷函数，`preprocess.py`（后续批次）无需走 CLI 即可通过代码直接调用：

```python
from src.data.blendshape_extract import extract_blendshapes
from src.data.asr_align import align_audio
from src.data.text_summarize import summarize_text  # LLMTextSummarizer 便捷函数

blendshape = extract_blendshapes("clip_0001.mp4", cfg)
alignment = align_audio("clip_0001.wav", "台词文本", cfg)
summary = summarize_text("台词", "上下文", "角色概述", cfg)
```

---

## 四、脚本 1：blendshape_extract.py

### 4.1 模块结构

```
BlendshapeExtractor (class)           ← 持有模型路径，不持有 FaceLandmarker 实例
├── __init__(cfg: DictConfig)         ← 存储配置，不触发模型下载
├── _ensure_model_loaded()           ← 验证 .task 文件存在（延迟检查）
├── _create_landmarker()             ← 新建 FaceLandmarker 实例（每次 extract 调用）
├── _process_frame(landmarker, frame, ts) → np.ndarray | None  ← 单帧处理，(52,) 或 None
├── extract(video_path) → np.ndarray  ← 主函数：(T, 52) float32 [0, 1]
│                                       ↑ 每次调用新建 FaceLandmarker + close()，隔离追踪状态 (G8)
└── extract_to_file(video_path, output_path) → np.ndarray

extract_blendshapes(video_path, cfg) → np.ndarray  ← 便捷无状态函数
main() → None                         ← CLI (argparse)
```

### 4.2 MediaPipe API 细节

- **API**：`mediapipe.tasks.python.vision.FaceLandmarker`（Tasks API，非 solutions API）
- **模型文件**：`face_landmarker_v2_with_blendshapes.task`（需单独从 Google 模型库下载，路径在配置中指定）
- **运行模式**：`RunningMode.VIDEO`（视频流模式，逐帧传入递增毫秒时间戳，利用帧间追踪提升稳定性）
- **输入格式**：BGR uint8 图像 `(H, W, 3)`，MediaPipe 内部处理分辨率
- **输出提取**：
  ```python
  result = landmarker.detect(mp_image)
  blendshapes = [bs.score for bs in result.face_blendshapes[0]]  # 52 floats
  ```
- **52 维顺序**：MediaPipe 遵循 ARKit 标准顺序（`_neutral`, `browDownLeft`, `browDownRight`, ..., `noseSneerRight`），代码中保留此顺序不重排

### 4.3 缺失帧处理

`missing_frame_strategy` 配置三种策略：

| 策略 | 行为 |
|------|------|
| `"interpolate"`（默认） | 线性插值填充缺失帧 |
| `"copy_last"` | 用最近一个有效帧填充 |
| `"drop"` | 严格要求全部帧检出人脸，否则报 `ValueError` |

**连续缺失保护**（N2）：无论哪种策略，当连续缺失帧数超过 `max_interpolation_gap`（默认 15 帧 = 0.5 秒）时，抛出 `ValueError`，防止大段空洞被盲目填充。`interpolate` 和 `copy_last` 受此限制；`drop` 本就不容忍任何缺失，此参数对其无影响。

### 4.4 错误处理

| 场景 | 响应 |
|------|------|
| 视频文件不存在 | `FileNotFoundError` |
| 视频无法打开 | `ValueError("视频无法打开: {path}")` |
| 全部帧无人脸 | `ValueError("全部 {n} 帧未检出人脸")`，提示检查视频内容 |
| 单帧无人脸 | 按 `missing_frame_strategy` 处理 + WARNING 日志 |
| 单帧多人脸（≥2） | ERROR 日志 + 该帧视为缺失，走 `missing_frame_strategy`（G11） |
| 多人脸帧占比 >50% | `ValueError("多人脸帧占比 {pct}%，超过 50% 阈值")`；分母 = 至少检测到一张脸的帧数（N1） |
| 模型文件不存在 | `FileNotFoundError`，提示下载地址 |
| FaceLandmarker 创建失败 | `RuntimeError` 包装，含文件路径 + 可能原因 + 下载地址（N5） |

### 4.5 配置参数

```yaml
# configs/pipeline/default.yaml
blendshape_extract:
  model_path: "models/face_landmarker_v2_with_blendshapes.task"
  min_detection_confidence: 0.5
  min_tracking_confidence: 0.5
  missing_frame_strategy: "interpolate"
  max_interpolation_gap: 15              # N2: 连续缺失帧上限（超限→ValueError）
  fps_target: null              # null = 保持原视频帧率；30fps 重采样由 preprocess.py 负责
```

### 4.6 测试计划

```python
# tests/test_blendshape_extract.py

class TestConfig:
    def test_default_config(self)
    def test_invalid_missing_strategy_raises(self)

class TestMocked:
    """Mock MediaPipe FaceLandmarker"""
    def test_output_shape_T_52(self)           # (T, 52)
    def test_output_value_range_0_1(self)       # [0, 1]
    def test_output_dtype_float32(self)
    def test_missing_frames_interpolate(self)
    def test_missing_frames_copy_last(self)
    def test_all_frames_no_face_raises(self)  # 全帧无人脸 → ValueError
    def test_multi_face_ratio_denominator(self)         # N1: 分母 = 有脸帧数
    def test_multi_face_ratio_exceeds_threshold_raises(self)  # G11: >50% → ValueError
    def test_max_interpolation_gap_exceeded_raises(self) # N2: 连续缺失超限 → ValueError
    def test_landmarker_creation_failure_wraps_error(self) # N5: RuntimeError 包装
    def test_extract_to_file_saves_npy(self, tmp_path)
    def test_video_not_found_raises(self)

class TestCLI:
    def test_required_args(self)
    def test_optional_args(self)
```

---

## 五、脚本 2：asr_align.py

### 5.1 模块结构

```
ASRAligner (class)
├── __init__(cfg: DictConfig)
├── _ensure_model_loaded()
├── _load_audio(audio_path) → tuple[Tensor, int]
├── align(audio_path, reference_text) → list[dict]
└── align_to_file(audio_path, reference_text, output_path) → list[dict]

align_audio(audio_path, reference_text, cfg) → list[dict]  ← 便捷函数
main() → None                          ← CLI (argparse)
```

### 5.2 Qwen3-ForcedAligner API 细节

- **包**：`qwen-asr`（非 `transformers`）
- **模型**：`Qwen/Qwen3-ForcedAligner-0.6B`（600M 参数，比完整 ASR-1.7B 更轻量）
- **适用场景**：已知参考文本时的词级时间对齐（本项目 ASR 对齐步骤正是此场景）
- **用法**：
  ```python
  from qwen_asr import Qwen3ForcedAligner

  aligner = Qwen3ForcedAligner.from_pretrained(
      "Qwen/Qwen3-ForcedAligner-0.6B",
      dtype=torch.bfloat16,
      device_map="cuda:0",
  )
  results = aligner.align(
      audio="audio.wav",        # 16kHz 单声道
      text="甚至出现交易几乎停滞的情况。",
      language="Chinese",
  )
  # results[0] → [{text, start_time, end_time}, ...]
  ```
- **输入**：16kHz 单声道 WAV
- **输出**：`[{text: str, start_time: float, end_time: float}, ...]`，start/end 单位为秒
- **映射**：`ASRAligner.align()` 内部将 qwen-asr 的 `start_time`/`end_time` 映射为 GLOSSARY.md 标准格式 `start`/`end`，同时保留 `score` 字段不做过滤（G12 + N7）

### 5.3 错误处理

| 场景 | 响应 |
|------|------|
| 音频文件不存在 | `FileNotFoundError` |
| 参考文本为空 | `ValueError("参考文本不能为空")` |
| 音频非 16kHz | WARNING + torchaudio/librosa 自动重采样 |
| 模型路径无效 | HFValidationError，提示检查路径 |
| 对齐失败（低置信度） | WARNING，返回基于 ASR 的降级结果 |
| 音频超长 (>30s) | WARNING + 自动截断 |

### 5.4 配置参数

```yaml
# configs/pipeline/default.yaml
asr_align:
  model_name: "Qwen/Qwen3-ForcedAligner-0.6B"
  device: "cuda"                        # 运行时经 utils.resolve_device() 解析（G17）
  sample_rate: 16000
  language: "Chinese"
  dtype: "bfloat16"                     # 运行时经 utils.resolve_dtype() 解析（G16）
  max_audio_duration: 30.0
```

### 5.5 测试计划

```python
# tests/test_asr_align.py

class TestConfig:
    def test_default_config(self)
    def test_invalid_device_raises(self)

class TestMocked:
    """Mock Qwen3ForcedAligner"""
    def test_align_returns_list_of_dicts(self)
    def test_result_has_start_end_text_keys(self)
    def test_start_less_than_end(self)
    def test_timestamps_monotonic(self)
    def test_output_keys_use_standard_names(self)    # N12: start/end/text 而非 start_time/end_time
    def test_output_includes_score_field(self)        # N7+N12: score 字段存在且值域 [0,1]
    def test_align_to_file_writes_json(self, tmp_path)
    def test_empty_reference_text_raises(self)
    def test_audio_not_found_raises(self)

class TestCLI:
    def test_required_args(self)
    def test_optional_args(self)
```

---

## 六、脚本 3：text_summarize.py

### 6.1 模块结构

```
LLMTextSummarizer (class)              ← G10: 加 LLM 前缀对齐 GLOSSARY.md
├── __init__(cfg: DictConfig)          ← 存储配置，不建立 HTTP 连接
├── _ensure_client() → httpx.Client    ← 同步客户端（G18: 无需 asyncio）
├── _call_api(client, user_message) → dict  ← 带指数退避重试
├── summarize(current_line, dialogue_context, character_overview) → dict  ← 同步主方法（httpx.Client）
└── _validate_response(data) → dict    ← 校验 emotion/traits/context 三字段

summarize_text(...) → dict             ← 便捷同步函数
main() → None                          ← CLI (argparse)
```

> N8: 异步版本不在第二批范围内，并发需求由 preprocess.py 通过 ThreadPoolExecutor 处理。

### 6.2 DeepSeek API 细节

- **SDK**：`openai` 包（OpenAI-compatible SDK），`base_url="https://api.deepseek.com"`
- **模型**：`deepseek-v4-flash`（⚠️ `deepseek-chat` 别名 2026-07-24 废弃）
- **JSON 模式**：`response_format={"type": "json_object"}`，系统提示中必须含 "json" 字样
- **关掉思考模式**：`extra_body={"thinking": {"type": "disabled"}}`（降本提速）
- **温度**：`0.0`（确定性输出，摘要任务不需要多样性）
- **重试策略**：指数退避 `delay × 2^retry`（1s → 2s → 4s，最多 3 次）
- **extra_body 容错**：`extra_body={"thinking": {"type": "disabled"}}` 包裹在 `openai.BadRequestError` 捕获中，仅当错误消息含 "thinking" 或 "extra_body" 关键词时回退重试（N9）
- **成本估算**：~500 input + ~300 output tokens/次 → ~$0.00015/次 (deepseek-v4-flash)

### 6.3 输出 Schema

```json
{
  "emotion": "愤怒中带着无奈——语气逐渐升高但最后叹气收尾",
  "traits": ["急躁", "重情义", "不善表达"],
  "context": "角色试图说服好友放弃冒险计划，但发现自己无力改变对方决定"
}
```

校验规则：三字段缺一即报 `ValueError`，不静默降级。

### 6.4 错误处理

| 场景 | 响应 |
|------|------|
| `DEEPSEEK_API_KEY` 未设 | `ValueError`，提示 `export DEEPSEEK_API_KEY=sk-...` |
| API 返回 401/403 | `httpx.HTTPStatusError`，提示检查密钥 |
| API 返回 429（限流） | 自动重试（指数退避），WARNING 日志 |
| API 返回 5xx | 自动重试，max_retries 耗尽后 `RuntimeError` |
| 请求超时 | 自动重试，WARNING 日志 |
| 响应非 JSON | `json.JSONDecodeError` + 原始响应摘要 |
| `current_line` 为空 | `ValueError("当前台词不能为空")` |
| 输入字符数 > `max_input_chars` | `ValueError("LLM 摘要输入 {n} 字符超过上限 {m}")`（G13 修正） |

### 6.5 配置参数

```yaml
# configs/pipeline/default.yaml
text_summarize:
  api_base_url: "https://api.deepseek.com"
  api_key_env: "DEEPSEEK_API_KEY"      # 读取密钥的环境变量名
  model: "deepseek-v4-flash"
  max_input_chars: 4000                 # G13(修正): 输入字符数上限，超限→ValueError
  max_tokens: 512
  temperature: 0.0                      # 确定性输出
  timeout: 30.0                         # 单次请求超时（秒）
  max_retries: 3
  retry_delay: 1.0                      # 指数退避基数（秒）
  requests_per_second: null             # G14: 限速（null=不限速），由调用方控制
```

### 6.6 测试计划

```python
# tests/test_text_summarize.py

class TestConfig:
    def test_default_config(self)
    def test_custom_system_prompt(self)
    def test_missing_api_key_raises(self)

class TestMocked:
    """Mock httpx / openai"""
    def test_summarize_returns_dict_with_required_keys(self)
    def test_empty_current_line_raises(self)
    def test_api_401_raises(self)
    def test_api_retries_on_5xx(self)
    def test_api_retries_on_timeout(self)
    def test_retries_exhausted_raises_runtime_error(self)
    def test_response_malformed_json_raises(self)
    def test_summarize_sync_no_event_loop_issues(self)   # G18: 纯同步，无 asyncio 嵌套风险
    def test_prompt_contains_all_three_inputs(self)
    def test_input_exceeds_max_input_chars_raises(self)   # G13(修正): 超限抛 ValueError

class TestCLI:
    def test_required_args(self)
    def test_text_file_input(self)
```

---

## 七、配置完整变更

### 7.1 新建 configs/pipeline/default.yaml

与 model/data/training 平级的第四配置组。管线执行参数集中于此，与训练数据参数解耦。

```yaml
# configs/pipeline/default.yaml
# 数据管线执行参数（第二批新增）
# 以下参数供 blendshape_extract / asr_align / text_summarize 使用
# 训练脚本不读取此文件（训练时多余的 Hydra 键被忽略）

blendshape_extract:
  model_path: "models/face_landmarker_v2_with_blendshapes.task"
  min_detection_confidence: 0.5
  min_tracking_confidence: 0.5
  missing_frame_strategy: "interpolate"
  max_interpolation_gap: 15              # N2: 连续缺失帧上限
  fps_target: null              # null = 保持原帧率；30fps 重采样由 preprocess.py 负责

asr_align:
  model_name: "Qwen/Qwen3-ForcedAligner-0.6B"
  device: "cuda"
  sample_rate: 16000
  language: "Chinese"
  dtype: "bfloat16"
  max_audio_duration: 30.0

text_summarize:
  api_base_url: "https://api.deepseek.com"
  api_key_env: "DEEPSEEK_API_KEY"
  model: "deepseek-v4-flash"
  max_input_chars: 4000                 # G13(修正): 输入字符数上限
  max_tokens: 512
  temperature: 0.0
  timeout: 30.0
  max_retries: 3
  retry_delay: 1.0
  requests_per_second: null             # G14: 限速（null=不限速）
```

### 7.2 configs/config.yaml 变更

```yaml
defaults:
  - model: default
  - data: default
  - pipeline: default    # 新增：管线执行参数
  - training: default
  - _self_

seed: 42
```

### 7.3 configs/data/default.yaml

保持不变。管线执行参数（model_path、timeout 等）迁移至 pipeline/default.yaml。

### 7.4 requirements.txt 新增依赖

```
mediapipe>=0.10.14
opencv-python>=4.10
httpx>=0.27
qwen-asr>=0.0.6
openai>=1.0
torchaudio>=2.6
soundfile>=0.12
librosa>=0.10
```

### 7.5 requirements-dev.txt 新增依赖

```
pytest-asyncio
pytest-mock
```

---

## 八、实现顺序

```
步骤 1: requirements.txt + requirements-dev.txt 更新
步骤 2: 新建 configs/pipeline/default.yaml + 更新 configs/config.yaml
步骤 3: blendshape_extract.py + tests/test_blendshape_extract.py
        ↑ 最核心，定义 .npy 产出格式契约
步骤 4: asr_align.py + tests/test_asr_align.py
        ↑ 独立模块，与步骤 3/5 无依赖
步骤 5: text_summarize.py + tests/test_text_summarize.py
        ↑ 独立模块，与步骤 3/4 无依赖
步骤 6: 全量回归测试 + ruff/pyright
```

步骤 3–5 间无代码依赖，理论上可并行开发。建议优先实现 `blendshape_extract.py`，尽早验证 `(T, 52)` 格式契约可在真实视频上产出。

---

## 九、验证步骤

```bash
# 代码质量
ruff check src/data/ tests/
ruff format src/data/ tests/
pyright src/data/

# 单元测试（Mock 外部依赖，任意环境可运行）
pytest tests/test_blendshape_extract.py tests/test_asr_align.py tests/test_text_summarize.py -v

# 全量回归（含第一批 19 项 VQ-VAE 测试）
pytest tests/ -v

# 模块导入
python -c "from src.data.blendshape_extract import BlendshapeExtractor, extract_blendshapes; print('OK')"
python -c "from src.data.asr_align import ASRAligner, align_audio; print('OK')"
python -c "from src.data.text_summarize import LLMTextSummarizer, summarize_text; print('OK')"

# CLI 帮助信息
python -m src.data.blendshape_extract --help
python -m src.data.asr_align --help
python -m src.data.text_summarize --help
```

---

## 十、风险与缓解

| 风险 | 缓解 |
|------|------|
| MediaPipe `.task` 模型文件下载失败 | CLI 帮助信息注明下载 URL；配置支持自定义路径 |
| Qwen3-ForcedAligner 首次下载 ~1.2GB | 文档注明模型大小；支持本地预下载路径 |
| DeepSeek API 响应格式变更 | 强制校验 `emotion`/`traits`/`context` 三字段，缺失即报错 |
| OpenCV 无法解码某些视频格式 | `extract()` 开头检测编解码器，不支持的格式明确报错 |
| 大批量视频处理内存溢出 | 逐帧 yield 处理，不持有全部帧；FaceLandmarker 每次 extract 新建并 close（G8） |

---

## 十一、Grilling 决议记录

> 日期：2026-07-17（G1–G7）/ 2026-07-20（G8–G20）/ 2026-07-21（N1–N13） | 已决议 33 项

| # | 问题 | 决议 | 影响范围 |
|---|------|------|---------|
| G1 | 便捷函数 `cfg=None` 默认值来源 | 从 `configs/pipeline/default.yaml` 加载（B2-3） | 三个脚本的便捷函数 |
| G2 | 帧率重采样谁负责 | 归入 preprocess.py；blendshape_extract 保持 `fps_target: null`（B2-10） | blendshape_extract §4.5 |
| G3 | 视频音轨提取缺口 | 三个脚本各自接收独立输入；demucs + 16kHz 由 preprocess.py 负责（B2-11） | asr_align 输入约定 |
| G4 | Qwen3-ForcedAligner 改词风险 | 仅用 ForcedAligner-0.6B；假设数据以配音为主（B2-8） | asr_align §5.2 |
| G5 | 配置语义混淆 | 新建 `configs/pipeline/default.yaml` 第四配置组（B2-4） | §七全部配置 |
| G6 | 批量处理容错策略 | 三个脚本仅单文件职责；批量编排归 preprocess.py（B2-12） | 架构约定 |
| G7 | 输出文件覆盖行为 | 跳过已存在文件，提供 `--force` 覆盖（B2-13） | 三个 CLI 的 `-o` 行为 |
| G8 | MediaPipe 帧间追踪状态污染 | 每次 `extract()` 新建 FaceLandmarker 实例，隔离帧间追踪状态 | blendshape_extract §4.1 |
| G9 | CLI ↔ YAML 桥接 | argparse `default=None` + dict.update 三层优先级（CLI > YAML > 代码默认值） | 三个 CLI 的 argparse 定义 |
| G10 | GLOSSARY.md 命名合规 | `ASRAligner` 保留；`TextSummarizer` → `LLMTextSummarizer` | asr_align §5.1 / text_summarize §6.1 |
| G11 | 多人脸场景处理 | `max_num_faces=1`；≥2 人脸 → ERROR 日志 + 视为缺失帧；占比 >50% → `ValueError` | blendshape_extract §4.4 |
| G12 | Qwen3 API 字段命名 | 输出 JSON 使用 `start`/`end`/`text`，映射自 qwen-asr 的 `start_time`/`end_time` | asr_align §5.2 输出格式 |
| G13 | text_summarize 输入截断 | （已由 N3+N4 修正）改为 `MAX_INPUT_CHARS=4000` 上限校验 + 超限 `ValueError`，不做截断 | text_summarize §6.5 |
| G14 | DeepSeek 全局限流 | 限速归调用方（preprocess.py）；`LLMTextSummarizer` 仅负责重试；配置加 `requests_per_second: null` | text_summarize §6.5 |
| G15 | 进度条（tqdm） | 三个脚本不加 tqdm；仅用 `logging.info` 状态提示；进度条留给 preprocess.py | 三个脚本的实现 |
| G16 | dtype fallback | 自动检测 + 降级链 `bfloat16 → float16 → float32` + WARNING 日志；提取为 `src/data/utils.py` 工具函数 | asr_align §5.4 + 新建 utils.py |
| G17 | device auto-detect | CUDA 不可用直接 `RuntimeError`（不降级 CPU，因项目整体需要 GPU） | asr_align §5.4 + utils.py |
| G18 | `asyncio.run()` 嵌套风险 | `summarize_sync()` 使用同步 `httpx.Client` 实现，不依赖 `asyncio.run()` | text_summarize §6.1 |
| G19 | `extra_body` 兼容性 | 保留 `extra_body` + `openai.BadRequestError` fallback（N9 修正），不兼容时回退重试 | text_summarize §6.2 |
| G20 | 多视频文件并行 | 当前版本不做并行；三个脚本保持无状态/线程安全，并行留给 preprocess.py | 架构约定 |
| N1 | 多人脸占比分母（G11 细化） | 分母 = 至少检测到一张脸的帧数（非总帧数） | blendshape_extract §4.4 |
| N2 | G8×G11 插值级联风险 | 新增 `max_interpolation_gap: 15`，连续缺失超限 → `ValueError` | blendshape_extract §4.5 |
| N3 | G13 截断的 token 计数方法 | （已撤销）随 G13 改为字符数上限校验，无需 token 计数 | — |
| N4 | current_line 自身超限 | （已撤销）随 G13 改为字符数上限校验，超限即 ValueError | — |
| N5 | FaceLandmarker 创建失败处理 | `_create_landmarker()` 中对 RuntimeError 包装友好提示（含下载地址） | blendshape_extract §4.1 |
| N6 | `src/data/utils.py` API | 仅导出 `resolve_dtype` + `resolve_device` 两个函数，含 docstring | 新建 utils.py |
| N7 | Qwen3 `score` 字段是否保留 | 保留 `score` 字段（0-1 float），不做阈值过滤 | asr_align §5.2 输出格式 |
| N8 | `summarize_async()` 是否实现 | 第二批不实现，从模块结构移除；并发由 preprocess.py 负责 | text_summarize §6.1 |
| N9 | TypeError fallback 过于宽泛 | 改为 `openai.BadRequestError` + 错误消息关键词检查（"thinking"/"extra_body"） | text_summarize §6.2 |
| N10 | dtype 降级日志级别 | 降级时 WARNING（原因）+ INFO（最终值），成功时不打日志 | utils.py |
| N11 | FaceLandmarker 每次新建预热成本 | 不做优化，~100-500ms 创建开销可接受 | blendshape_extract §4.1 |
| N12 | G12 字段映射测试用例缺失 | 新增 `test_output_keys_use_standard_names` + `test_output_includes_score_field` | asr_align §5.5 |
| N13 | MPS 错误提示 | 区分 CUDA/MPS 两种 RuntimeError 消息，均不降级 | utils.py |

---

## 十二、不在本次范围

- ❌ `preprocess.py`（视频切分 + demucs 人声分离）— 输入格式待进一步明确
- ❌ 时间平滑（Catmull-Rom 插值 + 速度损失）— 归入第五批推理后处理
- ❌ `BlendshapeDataset` 多模态扩展（同时加载音频/对齐 JSON/摘要 JSON）— 第三批需要时扩展
- ❌ Whisper 音频特征预提取 — ADR 0001，归入第三批
