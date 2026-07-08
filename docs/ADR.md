# ADR 0001: v0.1 音频特征采用离线预提取

Whisper large-v3 encoder（~600M 参数）在训练前对所有音频全量提取特征并缓存为 `.pt` 文件，训练时直接加载，不计算梯度。相较在线推理方案，以少量磁盘空间（~几十 GB）换取训练速度最大化。后续版本（v0.2+）切换到在线可微调模式，允许音频特征适配表情任务。

**Considered Options**: 在线 frozen（每 epoch 重算浪费 GPU）、在线可微调（显存压力大）。

---

# ADR 0002: 文本嵌入采用单向量 [CLS] Pooling

BERT-zh 对 LLM 摘要后的文本取 `[CLS]` token 得到单个语义向量（1 × D_text），作为 Cross-Attention 的 Key/Value 被所有音频帧共享。不保留逐 token 序列。

原因：输入文本已经过 LLM 摘要压缩为结构化摘要（≤512 tokens），单向量足够承载情感、关键词、语境信息。保留 token 序列会增加 Cross-Attention 的 K/V 长度（N × D），提升显存和计算开销，收益有限。

**Considered Options**: 保留完整 token 序列（更细粒度注意力，但显存和复杂度更高）。
