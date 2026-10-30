# 第三批前半 实现计划（Whisper 音频编码器 + BERT-zh 文本编码器 + 时间对齐嵌入层）

> 日期：2026-08-14 | 对应 [ModelConstruction.md §10.5.1](../architecture/ModelConstruction.md#1051-第三批与数据集实现次序决议) 第 1 步 | Grilling 完成（14 项决议 B3-1…B3-14，记录见 §十二）

## 一、Context

按 [§10.5](../architecture/ModelConstruction.md#105-实现优先级) 优先级，第三批（P0）实现其余模型。本批次只做**前半**：三个「编码器/嵌入层」模块，不含 Fusion Transformer、主模型组装、多模态 Dataset（这些是后半，见 [§10.5.1](../architecture/ModelConstruction.md#1051-第三批与数据集实现次序决议) 次序 2–3）。

核心结论（来自 §10.5.1）：先实现模型接口，再实现多模态 Dataset。本批次产出三个模块的**输入/输出形状契约**，供后半的 Dataset 定义 tensor shape。

三个模块的规格来源：音频编码器 [§10.2 模块2](../architecture/ModelConstruction.md#模块2音频编码器)、文本编码器 [§10.2 模块3](../architecture/ModelConstruction.md#模块3文本编码器)、时间对齐信号 [GLOSSARY.md:47](../../GLOSSARY.md)、以及 [ADR 0001](../architecture/ADR.md)（音频离线预提取）、[ADR 0002](../architecture/ADR.md)（文本 [CLS] 单向量）、[ADR 0003](../architecture/ADR.md)（逐词对齐交互）。

### 本次范围

| 文件 | 职责 | 核心依赖 |
|------|------|---------|
| `src/models/audio_encoder.py` | `WhisperAudioEncoder` — Whisper large-v3 encoder 封装 + 1280→d_model 投影 | transformers, `src/data/utils.resolve_device/resolve_dtype` |
| `src/models/text_encoder.py` | `BertTextEncoder` — bert-base-chinese encoder + [CLS] 池化 + 768→d_model 投影 | transformers, `src/data/utils` |
| `src/models/alignment.py` | `AlignmentEmbedding` — 词级时间戳 (start,end) 正弦编码 → d_model 序列 | torch（无预训练模型，无 device/dtype 依赖） |
| `configs/model/default.yaml` | 追加 `audio_encoder` / `text_encoder` / `alignment` 三节 | — |
| `requirements.txt` | 新增 `transformers>=4.50` | — |
| `tests/test_audio_encoder.py` 等 3 个 | 三模块测试 | pytest-mock |

### 延后项目（❌ 见 §十三）

`fusion.py`（Cross-Attention Decoder）、`model.py`（主模型组装）、多模态 Dataset、训练脚本。

---

## 二、设计决策

| 决策编号 | 决策项 | 选择 | 理由 |
|---------|--------|------|------|
| B3-1 | 对齐信号编码方式 | **逐词时间序列**：每个词用正弦时间编码 (start,end) → d_model，输出 `(N_words, d_model)` | 保留逐词时间定位，契合 ADR 0003「浅层关注音素边界、深层关注语义段落」；丢弃 `text`/`score` 字段，v0.1 仅用时间边界 |
| B3-2 | 文本+对齐组合方式 | **序列维度拼接**：`K/V = [文本嵌入; 对齐序列]`，长度 `1 + N_words` | 符合 GLOSSARY.md「拼接」语义；文本作为独立 token 被注意力单独加权；拼接逻辑在**后半 fusion** 实现，本批次只保证两模块输出形状可拼接 |
| B3-3 | 编码器冻结策略 | 音频、文本**均冻结**（`freeze: true`），仅投影层可训练 | 与 ADR 0001 一致（v0.1 音频离线预提取、无梯度）；可微调留待 v0.2+；保留 `freeze` 开关便于后续解冻 |
| B3-4 | 文本嵌入维度 | BERT-zh hidden_size=**768**，经 `Linear(768, d_model)` 投影到 **512** | bert-base-chinese 固定 768；K/V 维度必须等于 Q 维度 = d_model(512)，投影是架构强制 |
| B3-5 | 音频特征时序 | Whisper encoder 输出 1280 维 ~50Hz → `Linear(1280, d_model)` → 插值到 30 FPS | §10.2「每~20ms一帧，插值对齐到 30 FPS」；**30→10Hz 码率下采样属后半 fusion/Dataset 职责**，不在本批次 |
| B3-6 | 加载框架 | **transformers**（`WhisperModel` / `AutoModel`），沿用 asr_align 的 `from_pretrained` + 懒加载 + `resolve_device/resolve_dtype` 模式 | 与 [asr_align.py](../../src/data/asr_align.py) 既有惯例一致；CodeStandards §九已列 `transformers>=4.50` |
| B3-7 | 配置位置 | `configs/model/default.yaml` 追加三节，`d_model` 在各节内自包含（512），不与 VQ-VAE 平铺键冲突 | 沿用 pipeline 分组惯例；三处 `d_model` 保持一致（后续 fusion 可提取为共享键） |
| B3-8 | 长度上限 | 片段目标约 15s；音频 `max_audio_duration: 30.0`（校验上限，同 asr_align），对齐 `max_words: 200`（Dataset 契约，非本模块） | `max_words` 为后半 Dataset 提供 padding/batch 上界；`max_audio_duration` 为 `extract` 校验上限。§10.5.1 明确「音频长度、对齐张量形状由 Batch 3 模型代码定义」 |
| B3-9 | `score` 字段差异 | asr_align 实输出 `[{text,start,end,score}]` 4 字段，文档写 3 字段；对齐层**只消费 start/end**，忽略 text/score | 澄清文档与实现的字段数差异，避免下游误读 |
| B3-10 | 音频编码器模块边界 | **拆两个入口**：`extract(audio)`（离线，Whisper frozen → 1280 维 `.pt`）与 `forward(features_1280)`（训练，可训练投影 + 插值） | ADR 0001 离线预提取，训练不跑 Whisper |
| B3-11 | `.pt` 缓存内容 | **1280 维原始特征**（非投影后 512），保证投影层训练时存在梯度、可训练（呼应 B3-3） | 投影是训练期唯一可训练部分 |
| B3-12 | 对齐编码实现 | **固定正弦频率基 + 可训练 Linear**，`n_freq=64` → `Linear(256, 512)`；不用完全可学习嵌入 | 30~50h 数据量不足以训练可学习时间嵌入，固定基白送结构先验 |
| B3-13 | BERT 文本输入契约 | 模块级纯函数 `summary_to_text()`：`"情感：{emotion}。性格：{'、'.join(traits)}。语境：{context}"` | LLM 产出结构化 JSON，需固定序列化模板 |
| B3-14 | 离线批量提取脚本归属 | 本批次只交付 `extract()` 方法，批量提取脚本延后至后半 Dataset/第四批 | `.pt` 存储布局由 Dataset 定义，模型接口先行 |

---

## 三、文件变更

| 文件 | 操作 |
|------|------|
| `src/models/audio_encoder.py` | 新增 |
| `src/models/text_encoder.py` | 新增 |
| `src/models/alignment.py` | 新增 |
| `configs/model/default.yaml` | 追加三节 |
| `requirements.txt` | 追加 `transformers>=4.50` |
| `tests/test_audio_encoder.py` | 新增 |
| `tests/test_text_encoder.py` | 新增 |
| `tests/test_alignment.py` | 新增 |
| `docs/plans/model-encoders-plan.md` | 新增（本计划落盘） |
| `CLAUDE.md` / `.claude/rules/implementation-status.md` | 更新实现状态与测试计数（收尾） |

---

## 四、模块1：`src/models/audio_encoder.py`（Whisper 音频编码器）

### 4.1 模块结构

```python
class WhisperAudioEncoder(nn.Module):
    """Whisper large-v3 encoder 封装：离线提取 1280 维音频特征，训练时投影到 d_model。"""

    def __init__(self, cfg: DictConfig) -> None: ...
    def _ensure_model_loaded(self) -> None: ...          # 懒加载 whisper + freeze（仅 extract 用）
    def extract(self, audio: torch.Tensor) -> torch.Tensor: ...      # 离线：音频 → (B, T_feat, 1280)
    def forward(self, features_1280: torch.Tensor) -> torch.Tensor: ...  # 训练：投影 + 插值
```

### 4.2 API 细节

- `__init__(cfg)`：读 `cfg.model_name`（`"openai/whisper-large-v3"`）、`cfg.sample_rate`(16000)、`cfg.d_model`(512)、`cfg.freeze`(true)、`cfg.device`、`cfg.dtype`（均为配置，无默认值）。持有 `self._whisper: WhisperModel | None = None` 与 `self.proj = nn.Linear(1280, self.d_model)`。`device`/`dtype` 仅 `extract()` 加载 Whisper 时使用（B3-10）。
- `_ensure_model_loaded()`：镜像 [asr_align.py:55-78](../../src/data/asr_align.py#L55-L78) —— `from transformers import WhisperModel`；`device = resolve_device(cfg.device)`、`dtype = resolve_dtype(cfg.dtype)`；`WhisperModel.from_pretrained(name, dtype=dtype, device_map=str(device))`；`freeze=True` 时 `for p in self._whisper.encoder.parameters(): p.requires_grad = False`；加载失败抛中文 `RuntimeError`。
- `extract(audio: torch.Tensor) -> torch.Tensor`：入参 16kHz 原始波形 `(B, T_audio)`；经 `WhisperFeatureExtractor` 得 log-mel → `whisper.encoder(input_features)` → `(B, T_feat, 1280)`。**离线跑一次**，frozen、无梯度，产出 `.pt` 缓存（对应 ADR 0001）。
- `forward(features_1280: torch.Tensor) -> torch.Tensor`：入参 `.pt` 里的 1280 维特征 `(B, T_feat, 1280)` → `self.proj` → `(B, T_feat, d_model)` → 插值到 30 FPS → `(B, T_30fps, d_model)`。**训练路径**，`proj` 可训练（B3-10/B3-11）。
- 插值：`F.interpolate`（转置到 `(B, C, T)` 后 linear 插值，再转回）。**先投影再插值**（`Linear` 逐帧作用、与线性插值可交换，先在 512 维上插值更省算力）。目标帧数由实际特征帧数 `T_feat` 推导：`T_feat × (30/50)`（Whisper encoder ~50Hz → 30 FPS）；`max_audio_duration` 仅作 `extract` 阶段的时长校验上限，不参与插值。

### 4.3 配置参数（`configs/model/default.yaml` 内）

```yaml
audio_encoder:
  model_name: "openai/whisper-large-v3"
  sample_rate: 16000
  d_model: 512
  freeze: true
  device: "cuda"       # 运行时经 resolve_device() 解析
  dtype: "bfloat16"    # 运行时经 resolve_dtype() 解析
  max_audio_duration: 30.0    # 校验上限，与 asr_align 一致
```

### 4.4 测试计划（`tests/test_audio_encoder.py`）

用 `pytest-mock` mock `WhisperModel.from_pretrained` 返回一个返回固定形状 `(B, T, 1280)` 张量的假 encoder，并 mock `WhisperFeatureExtractor`（避免下载）。断言：`extract` 输出 `(B, T_feat, 1280)`、`forward(features_1280)` 输出 `(B, T_30fps, 512)`、`freeze=True` 时 whisper encoder 参数 `requires_grad=False` 而 `proj.weight.requires_grad=True`、懒加载（构造后未加载，`extract` 才触发加载，`forward` 不加载 whisper）、投影层梯度流、device/dtype 字符串经 resolve 正确传递（仅 extract 路径）。

---

## 五、模块2：`src/models/text_encoder.py`（BERT-zh 文本编码器）

### 5.1 模块结构

```python
class BertTextEncoder(nn.Module):
    """bert-base-chinese encoder：LLM 摘要文本 → [CLS] 文本嵌入 (B, 1, d_model)。"""

    def __init__(self, cfg: DictConfig) -> None: ...
    def _ensure_model_loaded(self) -> None: ...
    def forward(self, text: str | list[str]) -> torch.Tensor: ...
```

### 5.2 API 细节

- `__init__(cfg)`：读 `cfg.model_name`（`"bert-base-chinese"`）、`cfg.d_model`(512)、`cfg.max_length`(512)、`cfg.freeze`(true)、`cfg.device`、`cfg.dtype`。持有 `self.proj = nn.Linear(768, self.d_model)`（B3-4）。
- `_ensure_model_loaded()`：`AutoModel.from_pretrained`（同 asr_align 懒加载 + resolve 模式）；`freeze=True` 时冻结全部参数。
- `forward(text) -> torch.Tensor`：入参为 LLM 摘要后的文本（str 或 `list[str]`）；tokenize（`max_length` 截断）→ bert → 取 `last_hidden_state[:, 0]`（[CLS]）→ `(B, 768)` → `self.proj` → `(B, 1, d_model)`。**保留 seq 维 = 1**，供后半 fusion 与对齐序列 `cat(..., dim=1)` 拼接（B3-2）。
- 模块级纯函数 `summary_to_text(summary: dict) -> str`：把 LLM 摘要 JSON 序列化为 `"情感：{emotion}。性格：{'、'.join(traits)}。语境：{context}"`（B3-13）。`forward` 只吃序列化后的 `str`；后半 Dataset 调用此函数完成 JSON→文本转换，契约与编码器同文件。
- 注意与音频的不对称：文本**无离线预提取 ADR**，BERT（~110M，frozen）在 `forward` 内在线运行，`device`/`dtype` 于 forward 加载 BERT 时使用（与音频仅 `extract` 用不同）。
- 用 `AutoModel` 而非 `BertModel`：便于后续换模型名而无需改代码。

### 5.3 配置参数

```yaml
text_encoder:
  model_name: "bert-base-chinese"
  d_model: 512
  max_length: 512
  freeze: true
  device: "cuda"
  dtype: "bfloat16"
```

### 5.4 测试计划（`tests/test_text_encoder.py`）

mock `AutoModel.from_pretrained` 返回 `last_hidden_state` 形状 `(B, seq, 768)` 的假模型，并 mock `AutoTokenizer.from_pretrained`（避免下载）。断言：输出 `(B, 1, 512)`、[CLS] 取第 0 token、`freeze` 下 bert 参数冻结、`proj` 可训练、batch 输入 `list[str]`、`max_length` 截断传给 tokenizer。

---

## 六、模块3：`src/models/alignment.py`（时间对齐嵌入层）

### 6.1 模块结构

```python
class AlignmentEmbedding(nn.Module):
    """时间对齐信号嵌入层：词级时间戳 (start,end) → 逐词时间序列 (N_words, d_model)。"""

    def __init__(self, cfg: DictConfig) -> None: ...
    def forward(self, timestamps: torch.Tensor) -> torch.Tensor: ...
```

### 6.2 API 细节

- `__init__(cfg)`：读 `cfg.d_model`(512)。持有**固定正弦频率基**（几何间隔，覆盖 [~0.1 Hz, ~50 Hz]，`n_freq=64`）与可训练投影 `self.proj = nn.Linear(4 * n_freq, d_model)` = `Linear(256, 512)`（B3-12）。无预训练模型，无 device/dtype 懒加载；不读 `max_words`（那是 Dataset 契约，见 B3-8）。
- `forward(timestamps: torch.Tensor) -> torch.Tensor`：入参 `(B, N_words, 2)`，其中 `[..., 0]=start`、`[..., 1]=end`（秒）；对 start/end 各算 `enc(t) = [sin(t·f_0), cos(t·f_0), …, sin(t·f_63), cos(t·f_63)]`（`f_i` 几何间隔）→ 拼接 start/end（`4·64 = 256` 维）→ `self.proj` → `(B, N_words, d_model)`。
- **JSON→tensor 转换属后半 Dataset 职责**：`AlignmentEmbedding` 只收数值张量；`[{text,start,end,score}]`（asr_align 实际字段序）的解析、`max_words` 截断/补齐在后半完成（本批次定义形状契约即可）。

### 6.3 配置参数

```yaml
alignment:
  d_model: 512
```

### 6.4 测试计划（`tests/test_alignment.py`）

纯 `nn.Module`（无 mock）。断言：输出 `(B, N_words, 512)`、正弦编码确定性（相同输入相同输出）、时间值变大时嵌入变化（编码对时间敏感）、空序列 `(B, 0, 2)` 返回 `(B, 0, 512)`、投影层梯度流。

---

## 七、配置变更汇总

`configs/model/default.yaml` 保留现有 VQ-VAE 平铺键，末尾追加三节（内容见 §4.3 / §5.3 / §6.3）。`d_model` 三处均为 512，与 [GLOSSARY.md:60](../../GLOSSARY.md) Fusion 超参数一致（B3-7）。`device`/`dtype` 存字符串、运行时解析，沿用 asr_align 惯例（G16/G17）。

## 八、依赖变更

`requirements.txt` 追加一行（CodeStandards §九已预列）：

```
transformers>=4.50
```

Whisper 与 BERT 均由 transformers 提供；无需额外 `openai-whisper` / `faster-whisper`（B3-6）。

## 九、实施顺序

1. 追加 `transformers>=4.50` 到 requirements（commit `chore:`）
2. 实现 `src/models/alignment.py`（纯 nn.Module，无外部依赖，可先做）
3. 实现 `src/models/text_encoder.py` + `src/models/audio_encoder.py`（复用 asr_align 懒加载模式）
4. 追加 `configs/model/default.yaml` 三节
5. 写三个测试文件（mock 预训练模型）
6. 更新 `CLAUDE.md` 实现状态 + `.claude/rules/implementation-status.md` 文件清单/测试计数

步骤 2 与 3 无相互依赖，可并行；步骤 4 与 2/3 顺序相关（先定模块再定配置键）。

## 十、验证步骤

```bash
ruff check src/ tests/          # Lint
ruff format src/ tests/         # 格式化
pyright src/ tests/             # 类型检查（forward 全标注）
pytest tests/ -v                # 全量回归：111 项 + 新增 ~18 项 ≈ 129 项
```

- 冒烟（无需真实数据，mock 预训练模型）：构造假 whisper/bert，验证三模块 forward 端到端形状正确。
- 三模块可组合性检查：`text_encoder` 输出 `(B, 1, 512)` 与 `alignment` 输出 `(B, N, 512)` 可在 `dim=1` 上 `cat` 成 `(B, 1+N, 512)`（B3-2 契约，为后半 fusion 铺路）。

## 十一、风险与对策

| 风险 | 对策 |
|------|------|
| transformers 加载 Whisper/BERT 需下载权重，测试/CI 无网 | 测试 mock `from_pretrained`（含 tokenizer / feature extractor），不触发真实下载；懒加载保证 import 不联网 |
| Whisper mel 与编码器输入对齐易错（80 维 log-mel、30s=3000 帧） | 用 transformers `WhisperFeatureExtractor` 统一生成，不手写 mel；插值用 `F.interpolate` |
| `d_model` 三处重复，后续 fusion 可能不一致 | B3-7 注明「保持一致」，收尾时可在 model/config 顶部提取共享键 |
| `freeze` 冻结后 `proj` 梯度不流入 | 测试显式断言 `proj.weight.requires_grad=True` 且 `proj.weight.grad is not None` |
| 对齐层正弦频率基选值 | B3-12 定为几何间隔覆盖 [~0.1, ~50] Hz、`n_freq=64`；实现按 Fourier 频率基，记入注释 |

## 十二、Grilling 决议记录

> 日期：2026-08-14（B3-1…B3-14）| ✅ Grilling 完成 | 已决议 14 项

| # | 问题 | 决议 | 影响范围 |
|---|------|------|---------|
| B3-1 | 时间对齐信号如何编码（文档最大空白） | 逐词正弦时间编码 (start,end)→d_model，输出 (N_words, d_model)，丢弃 text/score | §二、§六 |
| B3-2 | 文本嵌入与对齐如何组合成 K/V | 序列维度拼接 [文本; 对齐]，长度 1+N_words，拼接逻辑在后半 fusion | §二、§五 |
| B3-3 | v0.1 文本编码器是否冻结 | 冻结（与 ADR 0001 音频冻结一致），仅投影层可训练，留 freeze 开关 | §二、§四/五 |
| B3-4 | 文本嵌入维度与投影 | bert-base-chinese=768 → Linear(768, 512) | §五 |
| B3-5 | 音频 30→10Hz 下采样归属 | 属后半 fusion/Dataset，本批次音频编码器输出 30 FPS | §四、§十三 |
| B3-6 | 预训练模型加载框架 | transformers（WhisperModel/AutoModel），沿用 asr_align 懒加载+resolve 模式 | §四/五、§八 |
| B3-7 | 新模块配置存放位置 | configs/model/default.yaml 追加三节，d_model 节内自包含 | §七 |
| B3-8 | 音频/词数长度上限 | max_audio_duration=30.0（校验上限），max_words=200（Dataset 契约） | §四 |
| B3-9 | asr_align 4 字段 vs 文档 3 字段 | 对齐层只消费 start/end，忽略 text/score | §六 |
| B3-10 | 音频编码器模块边界 | 拆两个入口：`extract(audio)`（离线，Whisper frozen → 1280 维 .pt）与 `forward(features_1280)`（训练，可训练投影+插值） | §四 |
| B3-11 | .pt 缓存内容 | 1280 维原始特征（非投影后 512），保证投影层训练时存在梯度、可训练（呼应 B3-3） | §四 |
| B3-12 | 对齐编码实现 | 固定正弦频率基 + 可训练 Linear，n_freq=64 → Linear(256, 512) | §六 |
| B3-13 | BERT 文本输入契约 | 模块级 `summary_to_text()`：`"情感：{emotion}。性格：{'、'.join(traits)}。语境：{context}"` | §五 |
| B3-14 | 离线批量提取脚本归属 | 本批次只交付 `extract()` 方法，批量提取脚本延后至后半 Dataset/第四批 | §四、§十三 |

## 十三、不在本次范围

- ❌ `fusion.py` — Cross-Attention Transformer Decoder（第三批后半）
- ❌ `model.py` — 主模型 BlendshapeGenerator 组装（第三批后半）
- ❌ 多模态 Dataset（§10.5.1 次序 3）
- ❌ 训练脚本 / 损失 / 指标（第四批）
- ❌ 推理 API / 后处理（第五批）
- ❌ 音频 30→10Hz 码率对齐（随 fusion 一并实现，B3-5）
- ❌ 音频特征离线批量提取脚本（本批次只交付 `extract()` 方法，B3-14）
