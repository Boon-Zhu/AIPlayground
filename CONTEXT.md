# 表情生成AI

基于长上下文文本和语音，通过 Transformer 模型生成 Apple ARKit 52维 Blendshape 面部表情参数。

## Language

**Blendshape**:
模型输出的 52 个 Apple ARKit 标准面部参数权重（值域 0.0~1.0），是模型唯一的数据产出物。
_Avoid_: 表情、面部控件参数、面部动作

**面部动画**:
Blendshape 值被外部渲染引擎（如 Unreal Engine、Unity、Blender）驱动后呈现在虚拟角色面部的可见结果。不在本模型职责范围内。
_Avoid_: 表情展示、表情渲染

## 输入

**当前台词**:
角色正在说的那句对白文本，由 ASR 对齐后从剧本/字幕中精确提取。
_Avoid_: 对白、念白、说话内容

**对话上下文**:
当前台词前后各 2~3 句相邻对白，附说话人标签，提供场景内的即时语境。
_Avoid_: 前后文、场景对白

**角色概述**:
描述角色身份与当前状态的结构化 JSON，字段包括 `name`、`traits`（性格标签）、`current_emotion`、`background`、`notes`（备注，补充结构化标签未覆盖的自由文本）。
_Avoid_: 人设、角色设定、人物小传

## 模型

**离散码**:
VQ-VAE 将 Blendshape 序列压缩为的离散索引序列。每个码覆盖 3 帧（~100ms at 30 FPS），码本大小 K=512。Transformer 逐码预测，解码后恢复为连续 Blendshape。
_Avoid_: token、量化向量、code

**码本**:
512 个可学习的嵌入向量，每个对应一种面部表情的"元状态"。通过最近邻查找将连续潜变量映射到离散码。
_Avoid_: codebook（代码中可用英文）、词典

**时间对齐信号**:
ASR 生成的词级时间戳（`[{start, end, text}]`），编码后与文本嵌入拼接，共同作为 Cross-Attention 的 Key/Value。使模型在生成每帧 Blendshape 时能同时关注语义内容和时间定位。
_Avoid_: 时间戳、音文对齐信息

**音频特征**:
Whisper large-v3 encoder 对 16kHz 音频提取的帧级特征向量（~50Hz，1280维 → 投影到 d_model）。v0.1 采用离线预提取（训练前全量计算并缓存为 `.pt` 文件），后续版本切换为在线可微调。
_Avoid_: 音频嵌入、audio embedding

**文本嵌入**:
BERT-zh 对 LLM 摘要文本取 `[CLS]` token 得到的单个语义向量（1 × D_text），作为 Cross-Attention 的全局 Key/Value 被所有音频帧共享。
_Avoid_: text embedding、文本特征

---

## 待决议事项

> 以下事项尚未在 grilling 中覆盖，留待下次 `/grill-with-docs` 继续。

1. **远程 LLM API 选型**：通义千问 / DeepSeek / 其他？摘要 prompt 模板待定。
2. **数据源获取**：30~50h 中文影视剧的具体来源、版权处理、下载方式。
3. **角色概述标注规范**：由谁编写？标注流程和工具？
4. **ASR 模型确认**：Qwen3-ASR-1.7B 是否最终选定？词级对齐精度要求？
5. **Fusion Transformer 超参数**：层数 N、注意力头数、d_model 维度、是否每层都有 Cross-Attention。
6. **损失函数权重**：L1 重建、Velocity loss、Codebook commitment loss 的具体权重分配。
7. **训练集划分**：30~50h 数据中 train/val/test 的比例。
8. **评估细节**：人工评分的量表设计、数值指标的阈值标准。
