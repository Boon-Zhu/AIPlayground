# 多模态 Dataset 实现计划（第三批收尾）

> 日期：2026-08-26 | 对应 [ModelConstruction.md §10.5.1](../architecture/ModelConstruction.md#1051-第三批与数据集实现次序决议) 第 3 步 | 决策完成（12 项决议 B3-25…B3-36，记录见 §十）
> 修订：2026-08-26 审查修订（窗口对齐与码级掩码、LRU 缓存、原子写入续跑、Whisper 30s 补零事实，见 §十二）

## 一、Context

按 [§10.5.1](../architecture/ModelConstruction.md#1051-第三批与数据集实现次序决议) 执行次序，第三批前半（Whisper 音频编码器 + BERT-zh 文本编码器 + 时间对齐嵌入层）与后半（Fusion Transformer + 主模型组装）已完成，本批次实现第 3 步：**多模态 Dataset**。此时模型接口已明确，Dataset 实现是机械的（§10.5.1）。

管线已产出每片段 `{clip_id}_vocals.wav / _blendshape.npy / _alignment.json / _summary.json`；本批补齐 Whisper 特征 `.pt` 与离散码 `.npy` 两个离线产物（B3-14 延后项）。

规格来源：主模型 forward 契约（`src/models/model.py`）、B3-8（max_words=200 Dataset 契约）、B3-9（alignment JSON 四字段）、B3-13（`summary_to_text()` 序列化）、B3-16（训练等长契约：固定 3.0s 窗口）、B3-23/B3-24（memory mask 预留与余帧截断语义）、ADR 0001（音频特征离线预提取）、决议 #13（短序列 zero-pad）、决议 #21（`.npy` 形状 `(T, 52)`）。

### 本次范围

| 文件 | 职责 | 核心依赖 |
|------|------|---------|
| `src/data/feature_extract.py` | 离线特征提取器：Whisper 音频特征 `.pt` + VQ-VAE 离散码 `.npy`（B3-14 收口） | `WhisperAudioEncoder.extract` + `VQVAE.encode` + torchaudio |
| `src/data/dataset.py` | `MultimodalDataset` + `SyntheticMultimodalDataset` + `multimodal_collate` | 现有 `BlendshapeDataset` 窗口逻辑 |
| `src/models/model.py` | `forward` / `generate` 增加可选 `memory_mask` 透传 | fusion 已有 `memory_key_padding_mask`（B3-23） |
| `configs/data/default.yaml` | 新增 `max_words / audio_feature_dim / audio_feature_fps` | — |
| `tests/test_dataset.py` | 数据集测试（新增） | pytest + tmp_path fixture |
| `tests/test_feature_extract.py` | 提取脚本测试（新增） | pytest-mock（仿 test_preprocess） |
| `tests/test_model.py` | memory_mask 透传测试（更新） | pytest |

### 延后项目（❌ 见 §十一）

真实样本端到端冒烟、训练脚本、推理 API。

## 二、设计决策

| 决策编号 | 决策项 | 选择 | 理由 |
|---------|--------|------|------|
| B3-25 | 离散码来源 | **离线预计算**：feature_extract 用 VQ-VAE checkpoint 编码整片段，存 `{clip_id}_codes.npy`；训练零编码开销 | 对齐 ADR 0001 离线预提取哲学；整片段编码保证重叠窗口取到同一批码；VQ-VAE 重训后需重跑脚本 |
| B3-26 | 时间对齐信号窗口选取 | **仅保留与窗口 [start, end) 重叠的词**，超 `max_words` 截尾，允许 0 词 | 避免训练时未来词泄漏、memory 更短；空窗口合法（memory 退化为仅文本嵌入） |
| B3-27 | 数据划分归属 | Dataset 只接受显式 `clip_ids` 列表；80/10/10 与「同角色/场景不跨 split」由训练脚本/manifest 负责 | Dataset 保持纯加载、可测试；划分涉及源数据元数据，不与加载逻辑耦合 |
| B3-28 | 音频特征产物格式 | `{clip_id}_audio_features.pt` 存 `(1500, 1280)`（Whisper 特征提取器默认补零到 30s，输出恒 1500 帧），dtype 用配置 resolved dtype，保存前 `.cpu()` | ADR 0001 缓存原始特征；补零行为来自 `WhisperFeatureExtractor`（`padding="max_length"`、`n_samples=480000`），窗口切片语义不受影响；dtype 决定存储精度与磁盘占用（修订见 §十二） |
| B3-29 | 音频特征窗口切片 | 按窗口时间切片 `round(start·feature_fps)` 起固定 150 帧（3.0s @50Hz），不足补零 | 与 `WhisperAudioEncoder.FEATURE_FPS = 50.0` 契约一致；窗口 90 帧 @30FPS = 3.0s |
| B3-30 | 离散码窗口切片 | **窗口起点强制为 3 的倍数**（滑动窗 stride=45 天然满足；尾部补窗起点向下取整到 3 的倍数，与已有窗口重复则跳过）；整片段编码后按 `codes[start//3 : start//3 + seq_len//3]` 切片 30 个，不足补零；片段 `T % 3 != 0` 时编码前截尾 | 码 i 严格对应帧 [3i, 3i+3)；起点对齐后切片公式与帧窗口一一对应，避免相位错位；截尾沿用 B3-24 余帧语义（修订见 §十二） |
| B3-31 | 短片段处理 | 沿用决议 #13 zero-pad；返回 `valid_frames`（帧级）与 `valid_codes`（`min(len(codes) - start//3, seq_len//3)`）两个掩码 | 填充区产生无意义码/特征；阶段 2 损失为码级 CE 需 `valid_codes`，blendshape 指标用 `valid_frames`（修订见 §十二） |
| B3-32 | memory padding 掩码 | collate 按批内最大 N 补零 timestamps 并产出 `memory_mask (B, 1+N)`（位置 0=文本不掩，补零词位=True）；`generator.forward/generate` 增加可选 `memory_mask` 透传 | fusion 已预留 `memory_key_padding_mask`（B3-23）；默认 None 完全向后兼容 |
| B3-33 | Dataset 返回结构 | `__getitem__` 返回 dict：`audio_features / text / timestamps / codes / blendshape / valid_frames / valid_codes / clip_id / start_frame`；`multimodal_collate` 聚合 | 键与模型 forward 参数一一对应，训练脚本（第四批）零适配；元数据供按片段聚合指标与定位异常样本（修订见 §十二） |
| B3-34 | 合成多模态数据集 | `SyntheticMultimodalDataset`（正弦波 blendshape + 随机音频特征/codes/时间戳 + 固定文本，`codebook_size` 可配置默认 512，seed 确定性） | 沿用决议 #5/#12 模式；供测试与无真实数据时的训练冒烟 |
| B3-35 | 文件缓存策略 | **有界 LRU 缓存**，`max_cached_clips` 可配置（默认 32），按 clip_id 淘汰最久未用 | `.pt` 恒 3.8MB/片段（bf16），全量缓存会在每个 DataLoader worker 吃掉数 GB 内存；LRU 行为与训练结果无关，只影响 I/O 与内存 |
| B3-36 | 原子写入与断点续跑 | 每个产物先写 `*.tmp` 再 `os.replace()` 原子改名；片段完成 = 全部产物存在；不完整片段按**最长完整前缀**续跑（保留前缀产物，从首个缺失产物重算并覆盖其后）；`--force` 整片段重算 | 「文件创建但未完成」的残留会被误判为有效产物；原子写入使「存在 = 完整」成立；无需 checkpoint 清单文件 |

## 三、文件变更

| 文件 | 操作 |
|------|------|
| `src/data/feature_extract.py` | 新增 |
| `src/data/dataset.py` | 新增 MultimodalDataset / SyntheticMultimodalDataset / multimodal_collate |
| `src/models/model.py` | forward/generate 增加 memory_mask 透传参数 |
| `configs/data/default.yaml` | 新增 max_words / audio_feature_dim / audio_feature_fps |
| `tests/test_dataset.py` | 新增 |
| `tests/test_feature_extract.py` | 新增 |
| `tests/test_model.py` | 新增 memory_mask 透传测试 |
| `docs/plans/multimodal-dataset-plan.md` | 新增（本计划落盘） |
| `CLAUDE.md` / `AGENTS.md` / `.codex/rules/implementation-status.md` / `.claude/rules/implementation-status.md` | 实现收尾时更新状态与测试计数 |

## 四、模块1：`src/data/feature_extract.py`（离线特征提取器）

### 4.1 模块结构

```python
class FeatureExtractor:
    """离线特征提取器：Whisper 音频特征 + VQ-VAE 离散码（B3-14 收口，B3-25）。"""

    def __init__(self, model_cfg: DictConfig, vqvae_checkpoint: str) -> None: ...
    def _extract_audio_features(self, wav_path: Path) -> torch.Tensor: ...
    def _encode_codes(self, blendshape_path: Path) -> np.ndarray: ...
    def process_clip(self, clip_dir: Path, force: bool) -> dict[str, Path]: ...
    def process(self, input_dir: Path, output_dir: Path, force: bool) -> list[dict[str, Path]]: ...
```

### 4.2 API 细节

- `__init__(model_cfg, vqvae_checkpoint)`：持有 `WhisperAudioEncoder`（懒加载，extract 路径）与 `VQVAE`（构造 + `load_state_dict(checkpoint)`，`eval()` + `no_grad`）。cfg 来自 `configs/model/default.yaml`（镜像 `_get_pipeline_cfg` 模式），`vqvae_checkpoint` 为 CLI 必填。
- `_extract_audio_features(wav_path)`：torchaudio 加载 `{clip_id}_vocals.wav`（16kHz 单声道）→ `whisper.extract(waveform[None])` → `(1, 1500, 1280)`（恒 1500 帧：`WhisperFeatureExtractor` 默认补零到 30s，B3-28）→ `.cpu()` → squeeze 为 `(1500, 1280)`。
- `_encode_codes(blendshape_path)`：加载 `(T, 52)`；`T % 3 != 0` 时截尾 `T - T % 3`（B3-30）→ `vqvae.encode(x[None])` → int64 numpy `(T//3,)`。
- `process_clip(clip_dir, force)`：校验 `_vocals.wav` 与 `_blendshape.npy` 存在（缺一抛错）；产物写临时文件后 `os.replace()` 原子改名（B3-36）。续跑规则：片段完成 = `.pt` 与 `.npy` 都存在；不完整片段按最长完整前缀续跑（N=2 时：`.pt` 存在 → 只重算 `.npy`；`.pt` 缺失 → 两个产物全部重算并覆盖陈旧 `.npy`）；`--force` 时两个产物全部重算。
- `process(input_dir, output_dir, force)`：串行遍历 `data_dir/*/`（GPU 安全，同 preprocess），单片段失败 → ERROR 日志 + 继续（B2-12），返回报告列表。
- CLI：`python -m src.data.feature_extract data/processed/ -o data/processed/ --vqvae-checkpoint models/vqvae.pt [--force] [--device cuda] [--dtype bfloat16]`，CLI 覆盖 YAML（G9 模式）。

## 五、模块2：`src/data/dataset.py`（多模态 Dataset + collate）

### 5.1 模块结构

```python
class MultimodalDataset(Dataset[dict[str, object]]):
    """多模态数据集：滑动窗口 → 音频特征/文本/时间戳/离散码/Blendshape。"""

    def __init__(
        self,
        data_dir: str,
        clip_ids: list[str],
        seq_len: int = 90,
        stride: int = 45,
        fps: int = 30,
        max_words: int = 200,
        audio_feature_dim: int = 1280,
        audio_feature_fps: float = 50.0,
        max_cached_clips: int = 32,
    ) -> None: ...
    def _load_clip(self, clip_id: str) -> dict[str, Any]: ...
    def _window_timestamps(self, words: list[dict], start: float, end: float) -> np.ndarray: ...
    def _window_audio(self, features: np.ndarray, start: float) -> np.ndarray: ...
    def _window_codes(self, codes: np.ndarray, start: int) -> np.ndarray: ...
    def __len__(self) -> int: ...
    def __getitem__(self, idx: int) -> dict[str, object]: ...

class SyntheticMultimodalDataset(Dataset[dict[str, object]]): ...

def multimodal_collate(batch: list[dict[str, object]]) -> dict[str, object]: ...
```

### 5.2 API 细节（MultimodalDataset）

- 构造：`clip_ids` 显式列表（B3-27），重复 id 抛 `ValueError`；校验 `seq_len % 3 == 0`（B3-16 契约）；`max_cached_clips` 控制有界 LRU 容量（B3-35）。
- 窗口索引：按 `clip_ids` 顺序 + 帧起始位置构建 `(clip_idx, start_frame)` 列表，复用 BlendshapeDataset 的滑动 / 尾部补窗 / 短片段单窗逻辑（决议 #13）；**所有窗口起点为 3 的倍数**——尾部补窗起点 `T - seq_len` 向下取整到 3 的倍数，若与已有窗口重复则跳过（B3-30）。`__len__` 返回窗口总数。
- 辅助方法（与 §5.1 结构一一对应）：`_window_timestamps(words, start, end)` 负责重叠词过滤与 `max_words` 截断（B3-26）、`_window_audio(features, start)` 负责按时间切片与补零（B3-29）、`_window_codes(codes, start)` 负责码切片与补零（B3-30），三者均被 `__getitem__` 复用。
- `__getitem__` 返回（B3-33）：
  - `audio_features`：`(150, 1280)`，切片 `[round(start·audio_feature_fps), round(start·audio_feature_fps) + round(seq_len / fps · audio_feature_fps))`（默认 150 帧），不足补零（B3-29）
  - `text`：`summary_to_text({emotion, traits, context})`（B3-13），片段级同一文本
  - `timestamps`：`(N, 2)` float32，仅与窗口重叠的词（B3-26），N ≤ max_words（超限截尾）
  - `codes`：`(seq_len//3,)` int64（默认 30），`codes[start//3 : start//3 + seq_len//3]`，不足补零（B3-30，起点已对齐）
  - `blendshape`：`(seq_len, 52)`（默认 90），窗口切片 + zero-pad（决议 #21）
  - `valid_frames`：int，`min(seq_len, clip_T - start)`（B3-31）
  - `valid_codes`：int，`min(len(codes) - start//3, seq_len//3)`，供第四批 CE 损失掩码（B3-31）
  - `clip_id` / `start_frame`：样本元数据，供按片段聚合指标与定位异常（B3-33）
- 加载与缓存：每个 clip 一次性加载四个文件，按 clip_id 存入**有界 LRU 缓存**（超 `max_cached_clips` 淘汰最久未用，B3-35）；缺失 / 形状非法（blendshape 非 `(T,52)`、特征非 `audio_feature_dim` 维、codes 非 1 维）抛明确错误。
- 空词窗口：`timestamps` 为 `(0, 2)`，`AlignmentEmbedding.forward` 已支持（B3-9）。

### 5.3 API 细节（SyntheticMultimodalDataset / multimodal_collate）

- `SyntheticMultimodalDataset(num_samples, seq_len=90, max_words=200, codebook_size=512, noise_std=0.02, seed=42)`：blendshape 用正弦波叠加 + 噪声（决议 #5/#12）；音频特征 `(150, 1280)` 随机；codes 随机 int `[0, codebook_size)`；timestamps 为窗口内 2–6 个词的确定性序列；text 固定模板；元数据 `clip_id="synthetic_{idx}"`、`start_frame=0`；与真实 Dataset 返回同结构（B3-34）。
- `multimodal_collate(batch)`：stack `audio_features / codes / blendshape / valid_frames / valid_codes`；text → `list[str]`；`clip_id` / `start_frame` 聚合为列表字段（不进模型）；timestamps 按批内最大 N 补零 → `(B, N_max, 2)`；产出 `memory_mask`：`(B, 1+N_max)` bool，位置 0（文本）恒 False，补零词位 True（B3-32）；N=0 样本不掩文本位置。

## 六、模块3：`src/models/model.py`（memory_mask 透传）

### 6.1 API 细节

- `forward(..., memory_mask: torch.Tensor | None = None)`：透传给 `self.fusion(audio, code_input, memory, memory_key_padding_mask=memory_mask)`（B3-32）。
- `generate(..., memory_mask: torch.Tensor | None = None)`：同样透传（推理批处理对称）。
- 默认 `None` 时行为与现有一致，现有 12 项测试不破坏；这是对 B3-23 预留 mask 参数的收口。

## 七、配置

```yaml
# configs/data/default.yaml 新增键（B3-26/B3-29/B3-35 契约）
max_words: 200            # 时间戳批处理/padding 上界（B3-8）
audio_feature_dim: 1280   # Whisper large-v3 特征维度（ADR 0001）
audio_feature_fps: 50.0   # Whisper 特征帧率，与 WhisperAudioEncoder.FEATURE_FPS 一致
max_cached_clips: 32      # Dataset 有界 LRU 缓存容量（B3-35）
```

`feature_extract` 复用 `configs/model/default.yaml`（`audio_encoder` 节 + VQ-VAE 根键），不新增配置节；`--vqvae-checkpoint / --device / --dtype` 由 CLI 覆盖。

## 八、实施顺序

1. `configs/data/default.yaml`：新增四个键（§七）
2. `src/models/model.py`：memory_mask 透传（最小改动，先固化接口）
3. `src/data/feature_extract.py`（依赖 `WhisperAudioEncoder.extract` + `VQVAE`）
4. `src/data/dataset.py`（MultimodalDataset → multimodal_collate → SyntheticMultimodalDataset）
5. `tests/test_feature_extract.py` + `tests/test_dataset.py` + `tests/test_model.py` 更新
6. 全量验证：`ruff check` / `ruff format` / `pyright` / `pytest`
7. 收尾：更新 `AGENTS.md` / `CLAUDE.md` 与 `.codex/rules/implementation-status.md` / `.claude/rules/implementation-status.md` 状态与测试计数

## 九、验证步骤

```bash
ruff check src/ tests/          # Lint
ruff format src/ tests/         # 格式化
pyright src/ tests/             # 类型检查（forward 全标注）
pytest tests/ -v                # 全量回归：165 + 新增 ≈ 200 项
```

- 冒烟（无需真实数据）：临时 fixture 目录造 2 个片段 → `MultimodalDataset` → `multimodal_collate` → `BlendshapeGenerator.forward`（mock whisper/bert）全链路形状正确（B3-33/B3-32/B3-16）
- 测试矩阵（每条对应已声明的功能点）：
  - `tests/test_feature_extract.py`：`.pt`/`.npy` 产物形状与 dtype（B3-28）、T%3 截尾编码（B3-30）、原子写入与最长完整前缀续跑（模拟残留 `.npy` → 覆盖重算）（B3-36）、`--force` 整片段重算（B3-36）、缺输入报错（B3-28/B3-36）、CLI 参数覆盖（B3-36）
  - `tests/test_dataset.py`：窗口计数/stride 与窗口起点 %3 对齐、尾部取整 + 去重（B3-30）、短片段 zero-pad + `valid_frames`（B3-31/#13）、`valid_codes`（B3-31）、时间戳重叠过滤与 `max_words` 截断（B3-26）、音频切片与补零（B3-29）、codes 切片与补零（B3-30）、`clip_ids` 过滤与缺失/非法文件报错（B3-27）、有界 LRU 淘汰（B3-35）、元数据字段（B3-33）、collate 形状与 `memory_mask`（B3-32）、Synthetic 确定性与形状（B3-34）
  - `tests/test_model.py`：`forward`/`generate` `memory_mask` 透传、默认 None 兼容（B3-32）
- 真实样本端到端冒烟（§10.5.1 第 4 步）需真实数据 + GPU + 外部模型，留待数据就绪后单独执行

## 十、决策记录

> 日期：2026-08-26（B3-25…B3-36）| ✅ 决策完成 | 已决议 12 项

| # | 问题 | 决议 | 影响范围 |
|---|------|------|---------|
| B3-25 | 离散码来源 | 离线预计算（feature_extract 编码整片段存 codes.npy），VQ-VAE 重训后需重跑 | §二、§四 |
| B3-26 | 时间戳窗口选取 | 仅窗口内重叠词，max_words 截尾，允许 0 词 | §二、§五 |
| B3-27 | 数据划分归属 | Dataset 收显式 clip_ids；划分由训练脚本/manifest 负责 | §二、§五 |
| B3-28 | 音频特征产物格式 | `{clip_id}_audio_features.pt` (1500, 1280)（提取器补零到 30s），resolved dtype，保存前 .cpu() | §二、§四 |
| B3-29 | 音频特征窗口切片 | round(start·50) 起 150 帧，不足补零 | §二、§五 |
| B3-30 | 离散码窗口切片 | 窗口起点强制 %3==0（尾部窗取整 + 去重）；codes[start//3 : start//3+30] 不足补零；T%3 编码前截尾 | §二、§五 |
| B3-31 | 短片段处理 | 沿用 #13 zero-pad；valid_frames + valid_codes 双掩码 | §二、§五 |
| B3-32 | memory padding | collate 批内最大 N 补零 + memory_mask (B,1+N)；generator 透传 | §二、§五/六 |
| B3-33 | Dataset 返回结构 | dict {audio_features, text, timestamps, codes, blendshape, valid_frames, valid_codes, clip_id, start_frame} | §二、§五 |
| B3-34 | 合成多模态数据集 | SyntheticMultimodalDataset（正弦波+seed，codebook_size 可配置），与真实结构一致 | §二、§五 |
| B3-35 | 文件缓存策略 | 有界 LRU（max_cached_clips 默认 32） | §二、§五 |
| B3-36 | 原子写入与断点续跑 | tmp + os.replace()；最长完整前缀续跑；--force 整片段重算 | §二、§四 |

## 十一、不在本次范围

- ❌ 真实样本端到端冒烟（§10.5.1 次序 4，需真实数据 + GPU + 外部模型）
- ❌ 训练脚本 / 损失 / 指标（第四批）——valid_frames / memory_mask 为其预留接口
- ❌ 推理 API / 后处理（第五批）——Savitzky-Golay 平滑
- ❌ 80/10/10 划分与「同角色/场景不跨 split」（由训练脚本/manifest 消费 clip_ids）
- ❌ 在线可微调音频特征（v0.2，ADR 0001 反转）

## 十二、自洽性检查修订记录（2026-08-26 审查）

对计划文档与已安装库行为、码网格对齐、内存与断点恢复逐项核对，修订如下：

1. **Whisper 特征补零事实**：`WhisperFeatureExtractor` 默认 `padding="max_length"`、`n_samples=480000`，任意 ≤30s 输入输出恒 1500 帧 → B3-28 修订：`.pt` 固定 `(1500, 1280)`（约 3.8MB/片段 bf16），窗口切片语义不变。
2. **码网格与窗口相位**：原 `codes[start//3]` 在尾部窗 `start % 3 != 0` 时错位一格 → B3-30 修订：所有窗口起点强制为 3 的倍数（尾部窗向下取整 + 去重）。
3. **码级损失掩码缺口**：仅 `valid_frames` 无法掩码码级 CE 损失 → B3-31 修订：新增 `valid_codes`。
4. **全量缓存内存失控**：3.8MB/片段 × 数据集规模在每 DataLoader worker 达数 GB → 新增 B3-35：有界 LRU。
5. **断点残留产物**：进程中断可能留下「创建但未完成」的文件 → 新增 B3-36：tmp + `os.replace()` 原子写入 + 最长完整前缀续跑。
6. **样本可追溯性**：损失异常难以定位到具体片段/窗口 → B3-33 修订：返回 `clip_id` / `start_frame` 元数据。
