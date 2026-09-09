# ADR 0001: v0.1 音频特征采用离线预提取

Whisper large-v3 encoder（~600M 参数）在训练前对所有音频全量提取特征并缓存为 `.pt` 文件，训练时直接加载，不计算梯度。相较在线推理方案，以少量磁盘空间（~几十 GB）换取训练速度最大化。后续版本（v0.2+）切换到在线可微调模式，允许音频特征适配表情任务。

**Considered Options**: 在线 frozen（每 epoch 重算浪费 GPU）、在线可微调（显存压力大）。

**延伸（2026-08-26）**：离散码同样在训练前由冻结 VQ-VAE 对整片段 Blendshape 编码并缓存（B3-25，见 [multimodal-dataset-plan.md](../plans/multimodal-dataset-plan.md)），与音频特征同一离线预提取哲学；VQ-VAE 重训后需重跑 feature_extract。

---

# ADR 0002: 文本嵌入采用单向量 [CLS] Pooling

BERT-zh 对 LLM 摘要后的文本取 `[CLS]` token 得到单个语义向量（1 × D_text），作为 Cross-Attention 的 Key/Value 被所有音频帧共享。不保留逐 token 序列。

原因：输入文本已经过 LLM 摘要压缩为结构化摘要（≤512 tokens），单向量足够承载情感、关键词、语境信息。保留 token 序列会增加 Cross-Attention 的 K/V 长度（N × D），提升显存和计算开销，收益有限。

**Considered Options**: 保留完整 token 序列（更细粒度注意力，但显存和复杂度更高）。

---

# ADR 0003: Fusion Transformer 采用标准 6 层 Decoder + 每层 Cross-Attention

Fusion Transformer 选用 6 层 Decoder（d_model=512, n_heads=8, dim_ff=2048），每层都包含 Cross-Attention（音频 attend 文本嵌入+对齐信号），而非只在顶层做一次融合。

原因：(1) 文本嵌入是全局信息（单个向量），每层注入有助于持续的语义引导；(2) 对齐信号需要与音频特征在多个抽象层级上交互——浅层关注音素边界、深层关注语义段落；(3) 6 层对 ~150 码/15s 的序列长度足够，更深会过拟合 30~50h 数据量。

**Considered Options**: 仅顶层 Cross-Attention（信息传递弱）、更深/更宽的层数（数据量不足容易过拟合）。

---

# ADR 0004: 阶段 2 velocity 一致性损失采用直通估计（STE）

ModelConstruction §10.3 要求阶段 2 附带 velocity 一致性损失（权重 1.0），但直接对 logits 做 `softmax(logits/t) @ 冻结码本 → 冻结 VQ-VAE 解码` 时，温度 1.0 的 softmax 平均化使解码输出接近常数（实测输出标准差 ~0.007、回传梯度 ~1e-10），辅助损失不提供学习信号。因此采用与 VQ-VAE 量化器同款的**直通估计**：前向用 `argmax` 离散码经冻结 VQ-VAE 解码得到真实重建（velocity 数值有意义），反向用 softmax 权重路径回传梯度到 logits。

**Considered Options**: Gumbel-softmax + 温度退火（梯度更平滑但需额外调度、复杂度高，否决）；仅 CE 主损失（违反已确认的损失目标，否决）。

---

# ADR 0005: data/raw clip_id 采用「数据集前缀 + 来源 ID」溯源命名

多个数据集将陆续汇入同一 `data/raw/` 根目录（CH-SIMS v2.0 首批 4403 条，后续 CN-CVS 等），而 clip_id 是贯穿 raw → processed 产物文件名 → 数据划分的主键。因此导入生成的 clip_id 采用 `{数据集前缀}_{video_id}_{clip_id}`（如 `cs2_video_0001_0001`），全局唯一、来源可反推，裸顺序编号不再使用。情绪标注与官方划分（mode）保持单一来源 `meta.csv`，需要时按 clip_id 反查 join；raw 目录只保留管线消费的最小文件（video.mp4 + transcript.txt）。

**Considered Options**: 裸 4 位顺序编号（风格与既有冒烟数据一致，但无溯源、多数据集必然冲突）；顺序编号 + manifest 映射（需长期维护额外映射产物，且 ID 本身不表达来源，否决）。

---

# ADR 0006: raw clip 可携带可选 audio.wav，preprocess 优先作为语音源

data/raw 的消费契约原为「每 clip 目录含 `video.mp4`（带音轨，供 ASR 对齐）+ `transcript.txt`」（video_splitter G-P1 / CH-SIMS C 系列）。EmotionTalk 的 mp4 视频音轨为**静音占位**（实测 mean ≈ −38.7dB），真实语音仅存在于配套独立 WAV（44.1kHz 双声道、PCM s16le）；若为维持单一文件契约而 mux wav 进 mp4，需对 19,250 个视频重编码（数小时 + ~20G 额外磁盘），违背导入「硬链接、零拷贝、源媒体无损」的整理哲学。因此扩展契约：**`audio.wav` 为可选的语音源文件**，preprocess 音频链路在 clip 目录存在 `audio.wav` 时以它为源，否则回退 `video.mp4` 音轨（既有 CH-SIMS clip 行为不变）。`video.mp4` 仍为画面强制件（blendshape 源），`transcript.txt` 契约不变。

**Considered Options**: ffmpeg mux wav 入 mp4 保持单一文件契约（下游零改动，但需批量重编码、占额外磁盘、引入转码失败面）；接受静音轨 + ASR 直接改用 Audio 模态 wav（产物名义混乱、video.mp4 带音轨语义失真，否决）；扩展为可选 `audio.wav`（实测 `video.mp4` 音轨全库仅 `_extract_audio` 一处消费，改动集中在音频源解析，回归面小）。
