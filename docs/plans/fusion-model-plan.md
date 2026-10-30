# 第三批后半 实现计划（Fusion Transformer + 主模型组装）

> 日期：2026-08-22 | 对应 [ModelConstruction.md §10.5.1](../architecture/ModelConstruction.md#1051-第三批与数据集实现次序决议) 第 2 步 | Grilling 完成（10 项决议 B3-15…B3-24，记录见 §十）
> 修订：2026-08-22 自洽性检查后更新（B3-16/B3-17/B3-22 修订、B3-24 新增，见 §十二）

## 一、Context

按 [§10.5.1](../architecture/ModelConstruction.md#1051-第三批与数据集实现次序决议) 执行次序，第三批前半（Whisper 音频编码器 + BERT-zh 文本编码器 + 时间对齐嵌入层）已于 2026-08-15 完成，本批次实现第 2 步：**Fusion Transformer + 主模型组装**。多模态 Dataset（第 3 步）与真实样本端到端冒烟（第 4 步）不在本次范围。

规格来源：[§10.2 模块4](../architecture/ModelConstruction.md#模块4跨模态融合-transformer)（跨模态融合 Transformer）、[GLOSSARY.md:60](../../GLOSSARY.md)（Fusion Transformer 术语与超参数）、[ADR 0003](../architecture/ADR.md)（6 层 Decoder + 每层 Cross-Attention）、以及第三批前半决议 B3-2（K/V 拼接契约）、B3-5（30→10Hz 归属）、B3-8（max_words=200 Dataset 契约）。

### 本次范围

| 文件 | 职责 | 核心依赖 |
|------|------|---------|
| `src/models/fusion.py` | `FusionTransformer` — 平均池化 + 输入拼接 + Sinusoidal 位置 + 块掩码 + 6 层 Decoder | torch（无预训练模型、无外部依赖） |
| `src/models/model.py` | `BlendshapeGenerator` — 四件套组装 + start 嵌入 + code_proj + 码预测头 + VQ-VAE 冻结 + 三入口 | 三个编码器 + fusion + vqvae |
| `configs/model/default.yaml` | 提取共享 `d_model` + 新增 `fusion` 节 | — |
| `tests/test_fusion.py` | fusion 测试（14 项） | pytest |
| `tests/test_model.py` | 主模型测试（12 项） | pytest-mock |

### 延后项目（❌ 见 §十一）

多模态 Dataset、真实样本冒烟、训练脚本、推理 API 后处理。

## 二、设计决策

| 决策编号 | 决策项 | 选择 | 理由 |
|---------|--------|------|------|
| B3-15 | 生成方式与输入组成 | **自回归逐码预测**；输入序列 = [音频(10Hz, T); 右移码嵌入(T)] 拼接；Self-Attn 块掩码（音频块双向、码块因果）；Cross-Attn K/V = [文本嵌入(1); 对齐序列(N)] | 同时满足模块 4「音频时序建模在 Self-Attn」「音频 attend 文本+对齐」与既定决议「自回归 Transformer / 逐码预测」；音频双向保住唇形同步（离线无流式约束） |
| B3-16 | 音频 30→10Hz 码率对齐 | fusion 入口**无参数平均池化** `avg_pool1d(k=3, s=3)`；契约：训练路径 `T_30fps % 3 == 0` 且音频/码**等长**（由多模态 Dataset 固定 3.0s 窗口保证），推理路径码长 **≤** 音频码长 | 池化窗口 = 一个码的 3 帧语义窗口；零参数、确定性；B3-5 归属收口；长度契约修订见 §十二 |
| B3-17 | 位置编码 | 整条输入统一**固定 Sinusoidal**（0..2T-1，register_buffer 无参数）；K/V 不加位置编码；实际拼接长度超 `max_input_len` 报错 | 文档「Sinusoidal」；文本全局单向量、对齐自带时间编码，K/V 再加会重复 |
| B3-18 | 码嵌入来源 | **冻结码本向量 + 可训练 `Linear(256→512)`** | 输入嵌入与解码器同一离散语义空间；「基座冻结、投影可训练」同 B3-3 |
| B3-19 | 码预测头 | 独立 `Linear(512→512)`；训练 CE 教师强制；推理逐码 argmax | 分类边界可学，不受码本几何限制；确定性便于 MOS 复现 |
| B3-20 | 主模型 API | `forward`（教师强制）/ `generate`（逐码 argmax→blendshape）/ `decode_codes` 三入口；可学习 start 嵌入 | 训练/推理职责分离；generate 端到端返回连续 Blendshape（平滑属第五批） |
| B3-21 | VQ-VAE 冻结与 checkpoint | 依赖注入 `VQVAE` 实例 + 全冻结 + `load_vqvae_checkpoint(path)`；覆写 `train(mode)` 恒 `eval()` | 防阶段 2 训练时码本 EMA 缓冲漂移；checkpoint 路径属运行期配置 |
| B3-22 | 配置组织 | 根部共享 `d_model: 512`，四节 `${..d_model}` 相对插值；`fusion` 节独立参数；head/code_proj 维度由 `latent_dim`/`d_model`/`codebook_size` 推导 | 四处 d_model 是同一物理量（Fusion 共享隐维度）的四处引用，必须相等——共享键把不变量固化成约束；相对插值保证 Hydra 组合与单独加载都可用（§十二 #7） |
| B3-23 | 模块边界与测试 | fusion=纯表示层（返回 `(B, 2T, 512)` 隐状态 + 可选 `memory_key_padding_mask`）；model=组装层（start/code_proj/head/冻结）；测试清单见 §四/五 | 对应模块 4「输出融合隐状态」规格；fusion 可独立测试复用 |
| B3-24 | 推理长度契约与余帧处理 | `generate` 入口对非 3 整数倍的音频帧做**余帧截断 + WARNING**；`max_codes ≤ T`；**前处理不做固定长度切分**（保持台词语义单元） | 音频长度源于按台词切分的变长片段，固定长度切分会破坏 segments.json/ASR/文本摘要语义（溯源见 §十二）；整除由 Dataset 3.0s 窗口构造保证，推理路径由 generate 兜底 |

## 三、文件变更

| 文件 | 操作 |
|------|------|
| `src/models/fusion.py` | 新增 |
| `src/models/model.py` | 新增 |
| `configs/model/default.yaml` | 提取共享 `d_model` + 新增 `fusion` 节 |
| `tests/test_fusion.py` | 新增 |
| `tests/test_model.py` | 新增 |
| `docs/plans/fusion-model-plan.md` | 新增（本计划落盘） |
| `CLAUDE.md` / `AGENTS.md` / `.codex/rules/implementation-status.md` / `.claude/rules/implementation-status.md` | 实现收尾时更新状态与测试计数 |

## 四、模块1：`src/models/fusion.py`（Fusion Transformer）

### 4.1 模块结构

```python
class FusionTransformer(nn.Module):
    """Fusion Transformer：跨模态融合表示层（纯 torch，无预训练模型）。"""

    def __init__(self, cfg: DictConfig) -> None: ...
    def _build_position_encoding(self, max_len: int, d_model: int) -> torch.Tensor: ...
    def _build_block_mask(self, t_audio: int, t_code: int) -> torch.Tensor: ...
    def forward(
        self,
        audio_30fps: torch.Tensor,
        code_input: torch.Tensor,
        memory: torch.Tensor,
        memory_key_padding_mask: torch.Tensor | None = None,
    ) -> torch.Tensor: ...
```

### 4.2 API 细节

- `__init__(cfg)`：读 `cfg.d_model`(512，共享键插值)、`cfg.n_layers`(6)、`cfg.n_heads`(8)、`cfg.dim_ff`(2048)、`cfg.dropout`(0.1)、`cfg.activation`(relu)、`cfg.max_input_len`(1024)。持有：
  - `self.pos_enc`：`register_buffer`，Sinusoidal 位置编码 `(max_input_len, d_model)`，无梯度（B3-17）
  - `self.decoder`：`nn.TransformerDecoder(nn.TransformerDecoderLayer(d_model, nhead, dim_feedforward, dropout, activation, batch_first=True), num_layers=n_layers)`——每层 Self-Attn + Cross-Attn + FFN（ADR 0003）
- `forward(audio_30fps, code_input, memory, memory_key_padding_mask=None)`（`T_code = code_input.shape[1]`）：
  1. 校验 `audio_30fps.shape[1] % 3 == 0`，否则 `ValueError`（B3-16，训练路径契约；推理路径由 generate 预截断保证）
  2. `avg_pool1d`（k=3, s=3）将音频 30→10Hz：`(B, T30, d) → (B, T, d)`
  3. 校验 `T_code <= T`，否则 `ValueError`（码长度不超音频码长度；训练等长契约在 generator.forward 断言，B3-16/B3-24）
  4. 拼接输入 `seq = cat([audio_10, code_input], dim=1)` → `(B, T + T_code, d)`
  5. 校验 `T + T_code <= max_input_len`，否则 `ValueError`（B3-17）
  6. `seq = seq + self.pos_enc[:T + T_code].to(dtype=seq.dtype)`（整条输入统一位置，buffer 随输入 dtype，B3-17）
  7. 块掩码 `attn_mask`（bool，`(T + T_code, T + T_code)`）：音频块双向、码块因果、码可看全部音频（B3-15）
  8. `out = self.decoder(seq, memory, tgt_mask=attn_mask, memory_key_padding_mask=memory_key_padding_mask)` → `(B, T + T_code, d)`；`memory` 不加位置编码
  9. 返回 `out`（码块半段切片由调用方按 `[:, T:]` 完成）

### 4.3 配置参数

```yaml
d_model: 512                    # 根部共享（B3-22）
fusion:
  d_model: ${..d_model}
  n_layers: 6
  n_heads: 8
  dim_ff: 2048
  dropout: 0.1
  activation: relu
  max_input_len: 1024           # 拼接后输入长度上限（30s 音频 → 2T=600，留余量，B3-17/B3-24）
```

### 4.4 测试计划（`tests/test_fusion.py`，14 项）

- 平均池化 30→10Hz：`(B, 90, d)` → 音频段长度 30，数值 = 每 3 帧均值（构造已知值）
- `T_30fps % 3 != 0` → `ValueError`
- `T_code > T`（码长超过音频码长）→ `ValueError`；`T_code < T`（generate 语义）允许
- 输出形状 `(B, T + T_code, d)`
- 码块因果掩码：固定权重下，改最后一个码嵌入，前 T-1 个码位置的输出不变
- 音频块双向：改任意音频帧（取 t=0），所有码位置输出均变化
- 位置敏感性：`pos_enc` 形状正确、不同位置输出不同、buffer 无梯度
- memory 空对齐序列 `(B, 0, d)` 正常；`memory_key_padding_mask` 可传入
- 拼接长度 `T + T_code > max_input_len` → `ValueError`
- 确定性（eval + dropout=0）：同输入同输出；输入梯度流正常；`pos_enc` 在 bf16 输入下随输入 dtype（无类型提升）

## 五、模块2：`src/models/model.py`（主模型 BlendshapeGenerator）

### 5.1 模块结构

```python
class BlendshapeGenerator(nn.Module):
    """主模型：编码器组装 + 码预测 + VQ-VAE 冻结解码（B3-20/B3-21/B3-23）。"""

    def __init__(self, cfg: DictConfig, vqvae: VQVAE) -> None: ...
    def forward(self, audio_features_1280: torch.Tensor, text: str | list[str],
                timestamps: torch.Tensor, codes: torch.Tensor) -> dict[str, torch.Tensor]: ...
    def generate(self, audio_features_1280: torch.Tensor, text: str | list[str],
                 timestamps: torch.Tensor, max_codes: int) -> torch.Tensor: ...
    def decode_codes(self, codes: torch.Tensor) -> torch.Tensor: ...
    def load_vqvae_checkpoint(self, path: str) -> None: ...
    def train(self, mode: bool = True) -> BlendshapeGenerator: ...
```

### 5.2 API 细节

- `__init__(cfg, vqvae)`：`cfg` 为完整 model 配置（`cfg.model`），组装：
  - `self.audio_encoder = WhisperAudioEncoder(cfg.audio_encoder)`
  - `self.text_encoder = BertTextEncoder(cfg.text_encoder)`
  - `self.alignment = AlignmentEmbedding(cfg.alignment)`
  - `self.fusion = FusionTransformer(cfg.fusion)`
  - `self.code_proj = nn.Linear(vqvae.latent_dim, cfg.d_model)`（B3-18）
  - `self.code_head = nn.Linear(cfg.d_model, vqvae.quantizer.K)`（B3-19）
  - `self.start = nn.Parameter(torch.zeros(cfg.d_model))`（可学习 start 嵌入，B3-20）
  - `self.vqvae = vqvae`：全参数 `requires_grad_(False)` 并 `eval()`（B3-21）
- `forward(...)` 数据流（训练/评估，教师强制）：
  1. `audio = audio_encoder.forward(features_1280)` → `(B, T30, 512)`（30 FPS）
  2. `text_emb = text_encoder.forward(text)` → `(B, 1, 512)`
  3. `align_emb = alignment.forward(timestamps)` → `(B, N, 512)`
  4. `memory = cat([text_emb, align_emb], dim=1)` → `(B, 1+N, 512)`（B3-2）
  5. `code_emb = code_proj(vqvae.quantizer.decode_from_codes(codes))` → `(B, T, 512)`（码本冻结，B3-18）
  6. 等长断言：`codes.shape[1] == audio.shape[1] // 3`，否则 `ValueError`（训练等长契约，B3-16/B3-24）
  7. 右移：`code_input = cat([self.start[None, None].expand(B, 1, self.d_model), code_emb[:, :-1]], dim=1)` → `(B, T, 512)`（B3-20）
  8. `hidden = fusion(audio, code_input, memory)` → `(B, 2T, 512)`
  9. `logits = code_head(hidden[:, T:, :])` → `(B, T, 512)`
  10. 返回 `{"logits": logits}`（velocity 辅助损失在第四批 losses.py 定义）
- `generate(...)`（推理，`torch.inference_mode()`）：
  1. 音频/文本/对齐各算一次，`memory` 固定
  2. 余帧处理：`audio` 的 `T30` 非 3 整数倍时截断尾部余帧（≤2 帧）并 `logger.warning`（B3-24）；校验 `max_codes <= T30 // 3`，否则 `ValueError`
  3. 循环 `k = 0..max_codes-1`：`code_input = [start; 已生成码嵌入]`（码块恒在拼接尾部，`hidden[:, -1]` 即最新码位置）→ fusion → `code_head` → `argmax(-1)` 得下一码，追加
  4. 结束调 `decode_codes(codes)` → `(B, 3*max_codes, 52)`，值域 [0,1]（Sigmoid）
  5. 平滑（Savitzky-Golay）属第五批，不在 generate 内
- `decode_codes(codes)`：`self.vqvae.decode_from_codes(codes)`（离散码 → blendshape，供损失/评估复用）
- `load_vqvae_checkpoint(path)`：`torch.load(path, weights_only=True)` → `vqvae.load_state_dict(...)`，加载后保持冻结 + `eval()`。契约：checkpoint 为 VQVAE 的裸 state_dict（无前缀）
- `train(mode)`：`super().train(mode)` 后强制 `self.vqvae.eval()`——防止量化器 EMA 在阶段 2 训练时继续更新冻结码本缓冲（B3-21）

### 5.3 配置参数

无新增独立节；全部维度由 `model.d_model`、`model.latent_dim`、`model.codebook_size` 与 `model.fusion` 推导。`vqvae_checkpoint` 路径为运行期配置，放第四批 training 组（B3-21）。

### 5.4 测试计划（`tests/test_model.py`，12 项）

- `forward` 返回 `{"logits": (B, T, 512)}`
- 教师强制右移语义：改最后一个输入码，前 T-1 位置 logits 不变（端到端掩码验证）
- VQ-VAE 冻结：全部参数 `requires_grad=False`；`generator.train()` 后 `vqvae.training == False`
- `load_vqvae_checkpoint`：临时 checkpoint（随机 VQVAE）加载后权重一致且仍冻结
- `generate`：`max_codes=3` → `(B, 9, 52)`，值域 [0,1]，两次调用确定性一致
- `generate` 余帧处理：`T30 % 3 != 0` 时截断 + WARNING；`max_codes > T` → `ValueError`
- `decode_codes` 形状 `(B, 3T, 52)`
- 四节 `d_model` 插值一致：经 `hydra.initialize(config_path="configs")` + `compose(config_name="config")` 组合后断言四节均等于 `model.d_model`（相对插值 `${..d_model}` 单独加载亦正常）
- mock 预训练模型（沿用既有 pytest-mock 模式），不触发真实下载

## 六、配置变更汇总

`configs/model/default.yaml` 最终形态（model 组）：

```yaml
d_model: 512
n_blendshape: 52
latent_dim: 256
codebook_size: 512
commitment_cost: 0.25
ema_decay: 0.99
ema_epsilon: 1e-5
activation: gelu

audio_encoder:
  d_model: ${..d_model}
  model_name: "openai/whisper-large-v3"
  # ...（其余键不变）
text_encoder:
  d_model: ${..d_model}
  # ...（其余键不变）
alignment:
  d_model: ${..d_model}
fusion:
  d_model: ${..d_model}
  n_layers: 6
  n_heads: 8
  dim_ff: 2048
  dropout: 0.1
  activation: relu
  max_input_len: 1024
```

采用相对插值 `${..d_model}`（B3-22）：Hydra 组合与单独加载 `configs/model/default.yaml` 均能解析（§十二 #7）；现有模块测试全部用 `OmegaConf.create()` 手写配置，不受影响。

## 七、实施顺序

1. `configs/model/default.yaml`：提取共享 `d_model` + 新增 `fusion` 节
2. `src/models/fusion.py`（纯 torch，无外部依赖，先做）
3. `src/models/model.py`（依赖 fusion 接口 + 三个编码器 + VQVAE）
4. `tests/test_fusion.py` + `tests/test_model.py`
5. 全量验证：`ruff check` / `ruff format` / `pyright` / `pytest`
6. 收尾：更新 `AGENTS.md`/`CLAUDE.md` 与 `.codex/rules/implementation-status.md`/`.claude/rules/implementation-status.md`；按 domain-modeling 流程将「码嵌入 / 码预测头 / 起始嵌入 / 码块」等新术语补入 `GLOSSARY.md`（§十二 #9）

## 八、验证步骤

```bash
ruff check src/ tests/          # Lint
ruff format src/ tests/         # 格式化
pyright src/ tests/             # 类型检查（forward 全标注）
pytest tests/ -v                # 全量回归：139 + 新增 26 = 165 项
```

- 冒烟（无需真实数据）：随机初始化 VQVAE + mock whisper/bert，验证 `BlendshapeGenerator.forward` 与 `generate` 端到端形状正确
- §10.5.1 第 4 步「管线工具产 3–5 个真实样本端到端冒烟」需多模态 Dataset + VQ-VAE checkpoint，属下一步骤

## 九、风险与对策

| 风险 | 对策 |
|------|------|
| 块掩码实现错误（注意力泄漏） | 两个专项测试：后码不影响前码输出、任意音频帧影响全部码输出 |
| 位置编码长度泛化 | `max_input_len: 1024`（覆盖 30s → 2T=600）+ 超限报错；v0.1 窗口 T=30 码，15s 片段 T≤150 |
| 推理任意长度音频余帧（`T30 % 3 != 0`） | generate 入口截断 + WARNING；训练路径由 Dataset 固定 3.0s 窗口保证（B3-24） |
| 教师强制与推理分布不一致（exposure bias） | v0.1 接受（argmax 推理），v0.2 引入 scheduled sampling（不在范围） |
| `generate` 无 KV cache（总 O(T³)） | v0.1 离线可接受（T≤150），v0.2 优化（不在范围） |
| 阶段 2 训练时 VQ-VAE EMA 缓冲漂移 | `train(mode)` 覆写恒 `eval()` + 测试断言 |
| 四节 d_model 不一致 | 共享键相对插值 + 测试断言（B3-22） |
| 预训练模型下载无网 | 沿用既有 pytest-mock 模式，懒加载保证 import 不联网 |
| device/dtype 不一致 | `pos_enc` 相加前转输入 dtype（§四.2 步骤6）；其余纯 torch 模块自动跟随输入张量；batch 4 训练脚本统一校验 |

## 十、Grilling 决议记录

> 日期：2026-08-22（B3-15…B3-24）| ✅ Grilling 完成 | 已决议 10 项

| # | 问题 | 决议 | 影响范围 |
|---|------|------|---------|
| B3-15 | 生成方式与输入组成 | 自回归逐码预测；输入=[音频(10Hz,T); 右移码嵌入(T)]；音频块双向、码块因果；K/V=[文本嵌入; 对齐序列] | §二、§四/五 |
| B3-16 | 音频 30→10Hz 码率对齐 | fusion 入口无参数平均池化（k=3,s=3）；训练等长由 Dataset 3.0s 窗口保证，推理码长 ≤ 音频码长 | §四 |
| B3-17 | 位置编码 | 整条输入统一固定 Sinusoidal（0..2T-1）；K/V 不加；拼接长度超 max_input_len 报错 | §四 |
| B3-18 | 码嵌入来源 | 冻结码本向量 + 可训练 Linear(256→512) | §五 |
| B3-19 | 码预测头 | 独立 Linear(512→512)；CE 教师强制；推理 argmax | §五 |
| B3-20 | 主模型 API | forward/generate/decode_codes 三入口；可学习 start 嵌入；generate 返回 (B,3T,52) | §五 |
| B3-21 | VQ-VAE 冻结与 checkpoint | 依赖注入实例+全冻结+load_vqvae_checkpoint(path)+train(mode) 恒 eval | §五 |
| B3-22 | 配置组织 | 根部共享 d_model=512，四节 ${..d_model} 相对插值；fusion 节参数；head/code_proj 维度推导 | §六 |
| B3-23 | 模块边界与测试 | fusion=纯表示层（B,2T,512）+可选 memory_key_padding_mask；model=组装层；测试清单 | §四/五、§八 |
| B3-24 | 推理长度契约与余帧处理 | generate 余帧截断+WARNING；max_codes ≤ T；前处理不做固定长度切分 | §五、§十二 |

## 十一、不在本次范围

- ❌ 多模态 Dataset（§10.5.1 次序 3）——memory padding 契约已通过 `memory_key_padding_mask` 预留
- ❌ 真实样本端到端冒烟（§10.5.1 次序 4，需多模态 Dataset + VQ-VAE checkpoint）
- ❌ 训练脚本 / 损失 / 指标（第四批）——velocity 辅助损失公式在第四批 losses.py 定义
- ❌ 推理 API / 后处理（第五批）——Savitzky-Golay 平滑不在 generate 内
- ❌ KV cache / scheduled sampling / 温度采样（v0.2）
- ❌ 前处理固定长度音频切分（2026-08-22 评估后否决：会破坏按台词切分的语义单元与 segments.json/ASR/文本摘要对齐契约，见 §十二）

## 十二、自洽性检查修订记录（2026-08-22）

对计划文档与既有代码接口、配置契约、PyTorch 实际行为逐项核对（插值/池化/dtype 提升均实测），修订如下：

1. **等长校验与 generate 矛盾**：fusion 校验由 `== T` 改为 `<= T`；训练等长断言移至 `BlendshapeGenerator.forward`。
2. **长度校验写法**：由「2T ≤ max_seq_len」改为「实际拼接长度 `T + T_code` ≤ max_input_len」。
3. **max_input_len 取值**：由 512 提升至 1024（30s 音频 → Whisper 1500 帧 → 30FPS 900 帧 → 池化 300 码 → 拼接 600；512 只支持 ≤25.6s，与 `max_audio_duration=30` 冲突）。
4. **音频长度溯源与整除契约**：
   - 来源：`video_splitter` 按 `segments.json`（台词/标注时间戳，任意起止）切出变长片段（约 15s），`preprocess` 保持该长度做 16kHz 重采样与 30fps 视频重采样；Whisper 特征 `.pt` 同为变长（批量提取脚本属下一批 Dataset 职责，B3-14）。
   - 前处理固定长度切分评估：改为固定长度会切断台词/标注时间戳的语义单元，破坏 ASR 词级对齐与文本摘要的「当前台词+上下文」契约，与第二批 video_splitter 已确认的 Q 决议冲突；**否决**。
   - 结论：训练路径由多模态 Dataset 用固定 3.0s 窗口（seq_len=90 帧 = 150 Whisper 帧 = 30 码）构造保证 `T30 % 3 == 0`；推理路径由 `generate` 入口余帧截断 + WARNING 兜底（B3-24）。
5. **max_codes 契约**：`generate` 校验 `max_codes ≤ T`（训练分布恒等长，超长未见过的输入直接报错）。
6. **位置编码 dtype**：`pos_enc` 相加前 `.to(dtype=seq.dtype)`（实测 bf16 + fp32 会提升为 fp32，与「跟随输入」不符）。
7. **插值路径**：`${model.d_model}` 改为 `${..d_model}`（实测：绝对路径单独加载 YAML 抛 `InterpolationKeyError`，相对路径组合/单独均正常）。
8. **插值一致性测试**：明确用 `hydra.initialize` + `compose` 组合 `config.yaml` 后断言（现有测试均手写 `OmegaConf.create`，不走 YAML）。
9. **术语登记**：收尾时按 domain-modeling 流程将「码嵌入 / 码预测头 / 起始嵌入 / 码块」补入 `GLOSSARY.md`（AGENTS.md：GLOSSARY.md 为命名唯一权威）。
10. **代码片段修正**：`start.expand(B,1,512)` → `self.start[None, None].expand(B, 1, self.d_model)`（一维参数不能直接 expand 到三维）；`hidden[:, -1]` 显式注明依赖「码块在拼接尾部」。
11. **测试计数**：实现后按实际数量收尾 → 139 + 新增 26 = 165 项（fusion 14 + model 12）。
12. **配置命名**：`max_seq_len` → `max_input_len`（语义为拼接后输入长度上限，避免误读为单侧长度）。
