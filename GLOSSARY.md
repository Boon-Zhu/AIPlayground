# 表情生成AI

基于长上下文文本和语音，通过 Transformer 模型生成 Apple ARKit 52维 Blendshape 面部表情参数。

## Language

**Blendshape**:
模型输出的 52 个 Apple ARKit 标准面部参数权重（值域 0.0~1.0），是模型唯一的数据产出物。
_Avoid_: 表情、面部控件参数、面部动作

**面部动画**:
Blendshape 值被外部渲染引擎（如 Unreal Engine、Unity、Blender）驱动后呈现在虚拟角色面部的可见结果。不在本模型职责范围内。
_Avoid_: 表情展示、表情渲染

**眨眼事件**:
面部序列中的一次眨眼动作，是逐事件匹配的基本单位；左右眼时间上配对的闭眼按一个事件处理，单眼事件同样成立，并分别检查各眼的闭合幅度和持续时间。代表时刻取最大闭合时刻（闭合平台取中点），持续时间从开始闭合计至恢复睁开。
_Avoid_: 眨眼帧、眨眼动作样本

**单眼闭合段**:
在连续可靠的单眼曲线中，闭合幅度始终达到或超过闭合阈值的最大连续区间。相邻区间只要被至少一帧严格低于同一阈值的可靠观测分隔，就属于不同闭合段；闭合段不等同于已完成闭合与恢复的眨眼事件。
_Avoid_: 完整眨眼（指单眼闭合段时）

**结构判定待复核**:
在约定的小幅度扰动范围内，眨眼事件结构结论可能变化、尚不能确定通过或失败的状态。它保留原始检测结果并阻止自动放行，但不改变观测证据的可靠性，也不否定其他已明确的结构错误。
_Avoid_: 证据未知（指结构判定待复核时）、自动通过

**恢复睁眼（单阈值检测）**:
闭合后在可靠观测中下穿同一闭合阈值的状态，不等同于幅度已经准确恢复至 GT 的睁眼水平。该含义依赖单阈值检测，检测定义改变时须一同复核。
_Avoid_: 幅度完全恢复（指单阈值恢复睁眼时）

**眨眼匹配窗口**:
围绕单个眨眼事件、按相邻事件代表时刻中点划定的匹配时间区间；首尾延至片段起止，单事件时覆盖整个片段，动作依代表时刻归属窗口并可跨边界。
_Avoid_: 眨眼容差区间、眨眼采样窗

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

**潜变量**:
VQ-VAE Encoder 输出的连续中间表示向量（VQ-VAE 来源）。未经量化的原始编码结果，通过最近邻查找映射到码本中的离散码。维度 = 256，时间分辨率 = 30 FPS / 3 = 10 Hz。
_Avoid_: 隐变量、encoding、latent code

**重建**:
VQ-VAE 的自编码过程——Encoder 将 Blendshape 序列压缩为潜变量，Quantizer 量化为离散码，Decoder 恢复为 Blendshape 序列。阶段 1 的训练任务，目标是重建 MSE < 0.01（VQ-VAE 来源）。
_Avoid_: 复原、重构、autoencoding

**时间对齐信号**:
ASR 生成的词级时间戳（`[{start, end, text}]`），编码后与文本嵌入拼接，共同作为 Cross-Attention 的 Key/Value。使模型在生成每帧 Blendshape 时能同时关注语义内容和时间定位。
_Avoid_: 时间戳、音文对齐信息

**音频特征**:
Whisper large-v3 encoder 对 16kHz 音频提取的帧级特征向量（~50Hz，1280维 → 投影到 d_model）。v0.1 采用离线预提取（训练前全量计算并缓存为 `.pt` 文件），后续版本切换为在线可微调。
_Avoid_: 音频嵌入、audio embedding

**文本嵌入**:
BERT-zh 对 LLM 摘要文本取 `[CLS]` token 得到的单个语义向量（1 × D_text），作为 Cross-Attention 的全局 Key/Value 被所有音频帧共享。
_Avoid_: text embedding、文本特征

**Fusion Transformer**:
多层 Transformer Decoder（d_model=512, n_heads=8, n_layers=6, dim_ff=2048, dropout=0.1）。每层包含 Self-Attention + Cross-Attention（音频 attend 文本嵌入+对齐信号），使用 Sinusoidal 位置编码。
_Avoid_: 融合层、跨模态模块

**码嵌入**:
离散码经码本查表并投影到 d_model 的向量表示，构成 Fusion Transformer 输入序列的码块部分。
_Avoid_: token embedding、code embedding

**码预测头**:
将 Fusion Transformer 码块隐状态映射为离散码 logits 的分类层，输出维度 = 码本大小。
_Avoid_: 分类头、输出层

**起始嵌入**:
右移离散码序列首位置的可学习占位向量，使模型从零开始逐码预测。
_Avoid_: BOS、起始 token

**码块**:
Fusion Transformer 输入序列中由码嵌入组成的后半段（块内因果掩码），与音频块在序列维度拼接。
_Avoid_: token 段、code segment

**velocity 一致性损失**:
阶段 2 Transformer 训练的辅助损失：将预测离散码解码为 Blendshape 后，与目标 Blendshape 的帧间差分保持一致（配合离散码交叉熵主损失，权重 1.0）。
_Avoid_: 速度损失、velocity loss

## 数据处理

**文本摘要**:
片段的结构化文本表示（`{clip_id}_summary.json`），包含 `emotion`（当前情感描述）、`traits`（角色性格关键词）、`context`（语境），总长度 ≤512 tokens；经 BERT-zh 编码为文本嵌入。v0.1 默认由**确定性装配**生成（当前台词 + 对话上下文 + 角色概述，含场次情节概述），不调用 API；长上下文数据源可用 **LLM 文本摘要**。
_Avoid_: 摘要、文本预处理

**LLM 文本摘要**:
文本摘要的一种实现：调用 DeepSeek API 将（可能很长的）台词 + 上下文 + 角色概述压缩为结构化 JSON（emotion/traits/context）。`summary_mode=llm` 时启用，v0.1 非默认。
_Avoid_: 语义摘要、AI 摘要

**场次情节概述（scene_summary）**:
剧本路线产出的场次级剧情梗概（3–5 句），存于 `context.json` 的 `character_overview.scene_summary`（可选字段）；确定性文本摘要按预算把它拼入 `context`，为模型提供故事梗概。
_Avoid_: 剧情概括、故事梗概（指代该字段时）

**多模态 Dataset**:
同时提供音频特征、文本摘要、时间对齐信号与离散码目标的训练数据组织单元；按 3 秒滑动窗口切分片段，供阶段 2 训练逐码预测。
_Avoid_: 数据集、dataset、多模态数据加载器

**离线特征提取器**:
训练前将片段音频批量编码为音频特征、将 Blendshape 批量编码为离散码并落盘缓存的处理工具，是 ADR 0001 离线预提取的落地形式。
_Avoid_: 特征提取脚本、特征抽取器

## 推理与后处理

**推理 API**:
将语音音频 + 台词文本（含角色上下文）转换为 Blendshape 序列的对外接口，分三种入口：Python 库调用、CLI（单次/批量）、常驻 stdio 服务；三者共用同一请求/响应 schema，核心实现在 `src/inference/api.py`。
_Avoid_: 生成服务、模型接口、inference endpoint

**推理请求**:
一次推理调用的输入结构（`InferenceRequest`）：音频路径 + 当前台词（必填）+ 对话上下文 + 角色概述 + 可选预装配文本摘要（优先）+ 可选预计算时间对齐信号。
_Avoid_: 输入参数、payload、query

**推理结果**:
一次推理调用的输出结构（`InferenceResult`）：Blendshape 序列（(T, 52)，30 FPS，值域 0~1）+ 离散码 + 音频时长 + 各阶段耗时。
_Avoid_: 输出、response、结果张量

**Blendshape 平滑**:
推理后处理：对每一维 Blendshape 曲线做 Savitzky-Golay 滤波（默认 window_length=9、polyorder=2）以抑制帧间抖动，随后 clip 到 [0, 1]；位置在 VQ-VAE 解码之后、落盘之前。
_Avoid_: 滤波、降噪、时间平滑

**推理验收**:
对推理 API 产出做可复核的证据链：按来源分层抽样真实片段，跑「模型隔离」（注入真值时间对齐信号与真值文本摘要）与「端到端」两种模式，计算四级基线阶梯（全零 / 逐通道均值 / copy-last / VQ-VAE 往返）并做硬事实门禁；实现在 `src/inference/evaluation.py` 与 `scripts/verify_inference.py`。
_Avoid_: 评估脚本、跑分、benchmark

**复核视频**:
把原视频、真值/预测 Blendshape 热力图、关键通道曲线与音轨合成到同一画面的验收素材（1920×1080@30fps，H.264 + AAC），供人工判断口型与表情是否合理；实现在 `src/inference/visualize.py`。
_Avoid_: 演示视频、demo 视频、可视化视频

---

## 待决议事项

> 以下事项尚未在 grilling 中覆盖，留待下次 `/grill-with-docs` 继续。

1. ~~远程 LLM API 选型~~ → ✅ DeepSeek API，JSON 输出 emotion + traits + context
2. ~~数据源获取~~ → ✅ A+B 混合：CN-CVS 公开数据集 + 自爬中文影视剧补充
3. ~~角色概述标注规范~~ → ✅ LLM(DeepSeek)初稿 + 人工全量审查（重点关注 emotion 字段）
4. ~~ASR 模型确认~~ → ✅ Qwen3-ASR-1.7B，原生词级对齐，与 Whisper encoder 职责分离
5. ~~Fusion Transformer 超参数~~ → ✅ d_model=512, n_heads=8, n_layers=6, dim_ff=2048, 每层 Cross-Attn
6. ~~损失函数权重~~ → ✅ VQ-VAE: L1=1.0, Velocity=10.0, Commitment=0.25 / Transformer: CE=1.0, Velocity=1.0
7. ~~训练集划分~~ → ✅ 80/10/10，同一角色/场景的片段不跨 split
8. ~~评估细节~~ → ✅ 数值: MSE<0.01, MAE<0.05, Velocity MAE<0.02 / 人工: MOS 1-5 三维度(嘴型/自然度/情感) ≥3.5
