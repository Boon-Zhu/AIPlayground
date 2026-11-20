# 第五批：推理 API + 后处理实现计划

> 状态：✅ 已实现（2026-10-05，分支 `feature/inference-api`）
> 关联：[cloud-full-training-run.md](../reports/cloud-full-training-run.md)（交付权重与质量现状）、
> [fusion-model-plan.md](fusion-model-plan.md)（B3-20/B3-24 generate 契约）、
> [training-scripts-plan.md](training-scripts-plan.md)（checkpoint 导出契约）、
> [GLOSSARY.md](../../GLOSSARY.md)（术语权威）

## 一、目的与结论

第五批把训练产物变成**可被外部调用**的离线推理能力：输入语音音频 + 台词文本（含角色上下文），
输出 (T, 52) Blendshape 序列。采用「**一个核心库 + 三种入口**」：核心库保证只有一份管线实现，
CLI 与常驻 stdio 服务只是同一 schema 的薄壳。

结论：

1. 两种裸权重均可严格加载：`vqvae_final.pt`（39 张量 / 2.90M 参数，strict 0/0）、
   `generator_final.pt`（359 张量 / 132.5M 参数含冻结 BERT，物化 BERT 后 strict 0/0）。
2. 真实片段端到端打通（本地 CPU、缓存模型）：3.16s 音频 → 93×52 Blendshape，
   与真值 MSE **0.0227** / MAE 0.0668，落在云端 generate 冒烟同量级。
3. **必须按真实时长裁剪 Whisper 特征**（Whisper 恒输出 1500 帧 = 30s 补零）：
   同一片段不裁剪 MSE 0.0341 → 裁剪 0.0258（−24%），再加规范文本模板到 0.0227。
4. 质量不理想属已知限制（VQ-VAE 离散化瓶颈，见训练报告 §5.3）；本批验收是功能性的。

## 二、决议（I-1…I-13）

| 编号 | 决议 | 理由 |
|---|---|---|
| I-1 | 核心库 `src/inference/api.py`（无 argparse、无导入副作用）+ 入口 `src/inference/cli.py`（infer / batch / serve） | 三种入口共用一份管线与 schema |
| I-2 | 请求 = 音频路径 + 当前台词（必填）+ 对话上下文 + 角色概述 + 可选预装配文本摘要（优先）+ 可选预计算时间对齐信号 | 便利与复用离线产物兼顾 |
| I-3 | 结果数组默认写 `.npy` 并返回路径，`--format npy\|bin\|json`；`bin` 为裸 float32，shape 在响应 JSON | UE 侧读 bin 省事，内联 JSON 仅供调试 |
| I-4 | 音频 ≤30s，超出直接报错；特征按 `round(duration×50)` 裁剪，输出帧数 `round(duration×30)` 向下取 3 的倍数 | 与训练窗口契约一致 |
| I-5 | 人声分离默认关闭，`--separate-vocals` 可选（demucs，复用 preprocess 用法） | 游戏/配音场景通常已是干净人声 |
| I-6 | Savitzky-Golay 默认开启，`window_length=9`（奇数校验）、`polyorder=2`，平滑后 clip 到 [0,1] | 压抖动，对 MSE 中性 |
| I-7 | 最小可视化：52 维曲线 PNG（matplotlib Agg），`--plot` 可选；matplotlib 入 requirements | 当前阶段需肉眼确认质量 |
| I-8 | 推理参数落在 `configs/pipeline/default.yaml` 的 `inference:` 段，不新增 Hydra 组 | 与 asr_align/text_summarize 同处，避开训练分支改的 model 配置 |
| I-9 | `BlendshapeGenerator.load_generator_checkpoint()`：先物化冻结编码器再 `load_state_dict(strict=True)`；VQ-VAE 保持冻结 + eval | 未物化 BERT 时会报 199 个 unexpected |
| I-10 | 常驻服务：stdin/stdout 每行一个 JSON，日志走 stderr，串行；单条失败返回 `status=error` 且进程存活 | 无端口、无额外依赖，生命周期由调用方管理 |
| I-11 | 批量入口 `--requests <jsonl> --output-dir <dir>`，与 serve 共用 schema | 离线跑批无需起服务 |
| I-12 | GLOSSARY.md 补录「推理 API / 推理请求 / 推理结果 / Blendshape 平滑」标准术语 | 命名唯一权威 |
| I-13 | 不做：ONNX/TorchScript 导出、HTTP 服务、>30s 分块、多说话人、实时流式 | v0.1 范围控制 |

## 三、公开接口

### 3.1 库 API

```python
from src.inference.api import BlendshapeInference, InferenceRequest, load_config

engine = BlendshapeInference(load_config(), device="cuda", dtype="bfloat16")
result = engine.infer(InferenceRequest(
    audio="line_012.wav",
    current_line="好多人管我们叫猫狗界的百合网",
    dialogue_context="【前1】…【后1】…",
    character_overview={"current_emotion": "无奈", "traits": ["自嘲"]},
), output="results/line_012.npy", plot="results/line_012.png")
result.blendshape   # (93, 52) float32，值域 [0, 1]
result.codes        # (31,) 离散码，诊断/复现
```

`InferenceRequest` 字段：`audio` / `current_line` / `dialogue_context` /
`character_overview` / `summary`（优先）/ `alignment`（跳过 ASRAligner）。

`InferenceResult` 字段：`blendshape` / `fps` / `duration_s` / `codes` /
`output_path` / `timings_ms` / `warnings`。

### 3.2 CLI

```bash
python -m src.inference.cli infer --audio line.wav --text "台词" \
    [--dialogue-context "…"] [--character-overview '{"name":"甲"}'] \
    [--summary summary.json] [--alignment alignment.json] \
    [--out result.npy] [--format npy|bin|json] [--plot plot.png] [--separate-vocals]

python -m src.inference.cli batch --requests requests.jsonl --output-dir results/

python -m src.inference.cli serve        # stdin/stdout 每行一个 JSON
```

公共覆盖项：`--weights-dir / --device / --dtype / --output-dir / --format /
--no-smooth / --window-length / --polyorder / --separate-vocals / --inline / --quiet`。

### 3.3 请求 / 响应 schema（三种入口一致）

```json
{"audio": "line.wav", "current_line": "台词", "dialogue_context": "…",
 "character_overview": {"name": "甲"}, "summary": null, "alignment": null}

{"status": "ok", "fps": 30, "duration_s": 3.16, "shape": [93, 52],
 "output": "results/line.npy",
 "diagnostics": {"n_codes": 31, "codes_sha1": "9916ba…",
                 "timings_ms": {"generate_ms": 649.3, "total_ms": 9991.2},
                 "warnings": []}}

{"status": "error", "error_code": "audio_not_found", "message": "音频文件不存在: missing.wav"}
```

JSONL 中每个请求必须压成**单行**；错误码取值 `invalid_request` /
`audio_not_found` / `runtime_error` / `internal_error`。
退出码：`infer` / `batch` 成功 0、失败 1；`serve` 读满 stdin 结束恒 0
（错误只体现在响应行）。

## 四、实现要点

- 管线顺序：可选 demucs → ASRAligner（或预计算）→ Whisper 特征 + 按时长裁剪 →
  `DeterministicSummarizer`/预装配摘要 → `summary_to_text` → `generate_codes` →
  `decode_codes` → Savitzky-Golay → clip → 落盘。
- 模型一次性构建：`load_generator_checkpoint()` 先物化 BERT-zh 再严格加载；
  VQ-VAE 冻结 + eval；audio/text encoder 的 device/dtype 由 `inference.device/dtype` 统一覆盖。
- `BlendshapeGenerator.generate()` 拆出 `generate_codes()`（第五批 I-3）：自回归循环与解码分离，
  原方法复用新方法、行为不变，推理 API 由此拿到离散码做诊断。
- 物化实现用 `text_encoder._ensure_model_loaded()`（而非空跑一次 forward）：
  产出同样的 state_dict 键集，但不做无谓计算。
- 时间对齐信号超过 `data.max_words`（200）时截尾并 WARNING，与训练期一致。

## 五、实测记录（本地 CPU / float32）

| 项 | 数值 |
|---|---|
| 冷启动（对齐器 7.3s + Whisper 4.3s + BERT 1.0s + 主模型 2.6s） | ≈15s |
| 3.16s 片段端到端 `infer`（含首次 Whisper 加载） | 9.99s（特征 8.67s / 生成 0.65s / 平滑 0.11s） |
| 生成吞吐 | ≈21 ms/码（31 码） |
| MSE / MAE（裁剪 + 规范文本模板） | 0.0227 / 0.0668 |
| MSE（不裁剪 1500 帧特征） | 0.0341 |
| Savitzky-Golay (9,2) 对 MSE 的影响 | 中性（收益在速度/jerk，不在拟合） |
| `serve` 三请求（ok / 缺失音频 / ok） | 全部正确返回且进程存活，模型只加载一次 |

## 六、测试与验收

- 单元（默认全跑，重模型打桩）：schema 校验与往返、时长换算、>30s 报错、音频重采样/降混、
  平滑参数与确定性、三种输出格式、响应字段、可视化 PNG、CLI 三个子命令的解析/退出码/批量 JSONL、
  serve 容错循环。
- 集成（opt-in）：`RUN_INFERENCE_INTEGRATION=1 pytest tests/test_inference_integration.py`，
  用固定片段 `data/processed/B5/cncvs_s00429_001_00021` + 真实权重跑端到端，
  断言 (93, 52) / 31 码 / 值域 [0,1] / MSE < 0.06；权重或样本缺失时自动 skip。
- 回归门槛：`ruff check` / `ruff format --check` / `pyright`（新增文件 0 error）/
  `pytest tests/` 全绿（718 passed, 1 skipped）。

## 七、已知限制

- 模型质量受 VQ-VAE 离散化瓶颈限制（训练报告 §5.3）；本批只保证接口正确、链路可用，
  改进离散化属下一轮训练。
- 常驻服务串行、无并发；`generate` 为逐码自回归（O(T) 次 fusion forward），
  长音频延迟线性增长，KV cache 优化不在本批。
- 超 30s 音频直接报错，不做分块拼接。
- `bin` 输出为裸 float32、无 header，shape/fps 需从响应 JSON 读取。
