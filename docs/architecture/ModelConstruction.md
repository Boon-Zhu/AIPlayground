# 基于长上下文和语音的表情生成AI — 需求文档 v0.1

> 整理时间：2026-06-16 | 架构确认：2026-06-18 | Grilling完成：2026-07-09 | 全部关键决策已确认

---

## 一、项目概述

训练一个 Transformer 模型，通过**角色配音音频 + 剧情文本**（含上下文+角色概述），生成 **Apple ARKit 52维 Blendshape** 面部表情参数。

- **应用场景**：辅助游戏/动画制作，离线生成基础面部动画
- **当前阶段**：v0.1 MVP，中文、单人、写实风格

---

## 二、输入/输出定义

### 输入

| 模态 | 内容 | 格式说明 |
|------|------|---------|
| **音频** | 角色配音语音 | 经 **Whisper large-v3 encoder** 提取特征后输入 Transformer |
| **文本** | 当前台词 + 对话上下文 + 角色概述 | 长文本，包含剧情背景和角色性格描述 |
| **对齐信息** | 词级时间戳 | 由 **Qwen3-ASR-1.7B** 预处理，输出 JSON：`[{start, end, text}, ...]` |

### 输出

- **Apple ARKit 52维 Blendshape 权重**（逐帧序列）
- 模型只输出 Blendshape 参数，渲染由外部软件完成（与展示解耦）

---

## 三、模型架构（已确认 ✅）

### 架构决策

| 决策项 | 选择 |
|--------|------|
| 基础模型 | **Fork CodeTalker**（VQ-VAE + 自回归Transformer，原生ARKit输出） |
| 数据管线 | **MediaPipe Face Mesh**（直接输出ARKit 52 blendshape，零转换） |
| 音频编码器 | **Whisper large-v3 encoder**（替换CodeTalker原始Wav2Vec 2.0，中文ASR最优） |
| 文本编码器 | **bert-base-chinese** |
| 序列生成 | **保留VQ-VAE**离散化方案 |
| 长文本处理 | **LLM摘要预处理**（DeepSeek API → 结构化JSON：emotion + traits + context） |
| 帧率 | 30 FPS（训练），可插值到60 FPS |
| 融合方式 | **Cross-Attention**（每层都有，音频attend文本嵌入+对齐信号） |
| 唇音同步 | v0.1 不加额外约束，靠数据和基础损失自行学习 |

### 调研任务（已全部完成）
- [x] 评估 Wav2Vec 2.0 / HuBERT / Whisper encoder → **选定 Whisper large-v3**
- [x] 评估文本编码器 → **选定 bert-base-chinese**
- [x] 确定多模态融合策略 → **Cross-Attention（音频attend文本）**
- [x] 确定序列生成方式 → **VQ-VAE离散化 + 自回归Transformer**

---

## 四、数据需求

### 训练数据
- **总量**：30~50 小时中文影视剧视频
- **来源**：A+B 混合策略 —— CN-CVS 公开数据集（~100h 中文视听，先做初始验证）+ 自爬中文影视剧补充
- **风格**：写实（真人电影/电视剧），非橡皮管风格
- **内容**：包含人物面部、台词配音、剧情上下文

### 数据标注
- **角色概述**：LLM (DeepSeek) 初稿 + 人工全量审查。LLM 批量生成 JSON（name, traits, current_emotion, background, notes），标注员看视频对每个样本确认/修正，重点关注 emotion 字段准确性
- **划分**：80/10/10（train/val/test），同一角色/场景的片段不跨 split

### 数据处理管线
```
原始视频
  → 1. 按台词切分（约15s片段），附带剧情+人物概述
  → 2. 分离人声轨道（demucs）
  → 3. ASR 对齐：Qwen3-ASR-1.7B → 词级时间戳 JSON [{start, end, text}]
  → 4. 面部表情提取：MediaPipe Face Mesh → 52维 ARKit Blendshape (逐帧)
  → 5. 文本摘要：远程 LLM API → 结构化摘要（情感+角色关键词+语境，≤512 tokens）
  → 6. 时间平滑（Catmull-Rom插值 + 速度损失平滑）
  → 7. 构建训练样本：(音频, 文本摘要, 对齐JSON, Blendshape序列)
```

### 待解决问题
- [x] 数据源具体获取方式 → ✅ CN-CVS 公开集 + 自爬影视剧
- [x] ~~EMOCA → ARKit Blendshape 的转换映射~~ → ✅ 改用 MediaPipe，零转换
- [x] 角色概述文本的编写规范 → ✅ LLM (DeepSeek) 初稿 + 人工全量审查

---

## 五、模型评估

| 阶段 | 评估方式 |
|------|---------|
| **v0.1 训练期** | **数值**: MSE<0.01, MAE<0.05, Velocity MAE<0.02 / **人工**: MOS 1~5 三维度（嘴型同步/表情自然度/情感匹配），目标≥3.5 |
| **v0.2+** | 引入观看者面部捕捉采集表情 + 人工标注情绪作为反馈指标 |

### 评估流程
1. 每轮训练后随机抽 10~20 个样本
2. 2~3 人独立打分取平均（MOS 三个维度各 1~5 分）
3. 配合数值指标确认模型收敛方向

---

## 六、交付形态

- **v0.1**：Python 推理 API（接收音频+文本，返回 Blendshape 序列）
- **非实时**：离线推理，侧重生成质量

---

## 七、版本边界

| 项目 | v0.1 | v0.2+ |
|------|------|-------|
| 语言 | 仅中文 | +英语、日语 |
| 人数 | 单人对话 | 多人对话、打断 |
| 风格 | 写实（真人影视） | +橡皮管风格 |
| 上下文 | 场景对话+角色概述 | 更深层的故事背景、隐藏情绪 |
| 实时性 | 离线 | 视需求优化 |
| 平台 | CUDA | +高通、联发科、英特尔、华为 |
| 模型约束 | — | 人脸肌肉固定运动轨迹、遮挡Dropout |

---

## 八、关键待确认事项（全部已确认 ✅）

1. ~~数据源~~ → ✅ CN-CVS 公开集 + 自爬影视剧
2. ~~角色描述文本~~ → ✅ LLM (DeepSeek) 初稿 + 人工全量审查
3. ~~EMOCA→ARKit映射~~ → ✅ 改用 MediaPipe，零转换
4. ~~ASR模型~~ → ✅ Qwen3-ASR-1.7B，原生词级对齐
5. ~~项目目录结构~~ → ✅ 已规划（见 §10.4）
6. ~~远程 LLM API~~ → ✅ DeepSeek API

---

## 九、建议的下一步

1. **架构调研** → ✅ 全部完成（模型架构、数据管线、超参数、损失权重均已确认）
2. **数据管线搭建** → 选定数据源，搭建视频→Blendshape 的提取管线
3. **原型开发** → 最小可训练原型，验证端到端流程
4. **正式训练** → 全量数据训练 v0.1 模型

---

## 十、v0.1 详细架构设计

> 确定日期：2026-06-18

### 10.1 整体架构图

```
                        输入层
           ┌──────────────┼──────────────┐
           ▼              ▼              ▼
   ┌──────────────┐ ┌──────────┐ ┌──────────────┐
   │ 语音音频      │ │ 完整文本  │ │ 词级时间戳    │
   │ (角色配音)    │ │ (台词+   │ │ (ASR对齐JSON) │
   │              │ │  上下文+ │ │              │
   │              │ │  角色概述)│ │              │
   └──────┬───────┘ └────┬─────┘ └──────┬───────┘
          ▼              ▼              ▼
   ┌──────────────┐ ┌──────────┐ ┌──────────────┐
   │ LLM摘要       │ │ LLM摘要   │ │ 对齐嵌入层    │
   │ (远程API)     │ │ ← 同一API │ │              │
   └──────┬───────┘ └────┬─────┘ └──────┬───────┘
          ▼              ▼              ▼
   ┌──────────────┐ ┌──────────┐        │
   │Whisper       │ │BERT-zh   │        │
   │large-v3      │ │编码器     │        │
   │Encoder       │ │          │        │
   └──────┬───────┘ └────┬─────┘        │
          │ 音频特征序列   │ 文本嵌入      │ 时间对齐信号
          │ (T_audio×D)  │ (1×D_text)   │
          └───────┬──────┴───────┬──────┘
                  ▼              │
          ┌──────────────────┐   │
          │  跨模态融合        │◄──┘
          │  Transformer      │
          │  (Cross-Attention)│
          │  音频 Attend 文本  │
          └────────┬─────────┘
                   ▼
          ┌──────────────────┐
          │  VQ-VAE Decoder  │
          │  (离散Codebook    │
          │   → 连续blendshape)│
          └────────┬─────────┘
                   ▼
          ┌──────────────────┐
          │  输出后处理       │
          │  Savitzky-Golay  │
          │  平滑滤波器       │
          └────────┬─────────┘
                   ▼
          Apple ARKit 52维
          Blendshape序列
          (T_out × 52, 值域 0~1)
```

### 10.2 各模块详述

#### 模块1：文本预处理（LLM摘要）【必须】
- **目的**：将长上下文压缩到可处理的长度
- **方案**：DeepSeek API，输出结构化 JSON（完整论述 emotion + traits + context，≤512 tokens）
- **输入**：原始长文本（台词 + 对话上下文 + 角色概述，可能几千tokens）
- **输出**：结构化摘要 JSON（当前情感状态 + 角色性格关键词 + 对话语境摘要，≤512 tokens）
- **文件**：`src/data/text_summarize.py`

> **2026-09-23 更新**：v0.1 实测现有三源（etk / cs2_video / CN-CVS）的上下文全部在 512
> token 以内（确定性装配 28,185 条 **0 条超限**），LLM 压缩的原始动机（长上下文压缩）不成立
> → 默认改用**确定性装配**（`summary_mode=deterministic`：当前台词 + 对话上下文 + 角色概述 +
> 场次情节概述，缺失字段以「未知」占位，按优先级预算裁剪）；DeepSeek 摘要保留为
> `summary_mode=llm`，供未来长上下文数据源使用。

#### 模块2：音频编码器
- **模型**：Whisper large-v3 encoder（~600M参数）
- **输入**：16kHz 单声道音频
- **输出**：帧级特征序列（每~20ms一帧，通过插值对齐到30 FPS）
- **适配**：encoder后加线性投影层，映射到Transformer隐藏维度
- **训练策略**：初始frozen，阶段2可微调最后几层

#### 模块3：文本编码器
- **模型**：bert-base-chinese
- **输入**：LLM摘要后的文本（≤512 tokens）
- **输出**：固定维度文本嵌入向量（取[CLS] token或mean pooling）
- **注入方式**：文本嵌入作为cross-attention的Key/Value，音频特征作为Query

#### 模块4：跨模态融合 Transformer
- **架构**：多层 Transformer Decoder
- **超参数**：d_model=512, n_heads=8, n_layers=6, dim_ff=2048, dropout=0.1, Sinusoidal 位置编码
- **每层组成**（每层都有 Cross-Attention）：
  - Self-Attention（音频特征时序建模）
  - Cross-Attention（音频 attend 文本嵌入 + 时间对齐信号）
  - Feed-Forward Network
- **输入**：音频特征序列 + 文本嵌入 + 时间对齐信号
- **输出**：融合后的隐状态序列（与音频帧对齐）

#### 模块5：VQ-VAE 解码器
- **Codebook大小**：K=512（每个码对应一种面部表情状态）
- **编码器**：时序Conv1D编码器，将blendshape序列压缩为潜变量
- **量化**：最近邻查找，将连续潜变量映射到离散码
- **解码器**：时序Conv1D解码器，从离散码恢复blendshape序列
- **训练**：阶段1单独预训练（重建任务），阶段2冻结
- **推理**：Transformer预测离散码索引 → 查表 → 解码为52维blendshape

#### 模块6：输出后处理
- Savitzky-Golay滤波器（窗口大小5，多项式阶数3）
- 数值裁剪到 [0.0, 1.0]
- 可选：Catmull-Rom插值到目标帧率

### 10.3 训练策略

#### 阶段1：VQ-VAE预训练
- **数据**：仅blendshape序列（无音频/文本），自监督
- **任务**：重建（encode → codebook → decode）
- **损失函数**（权重为起点值，按训练曲线调整）：
  - L1 重建损失（权重 1.0）
  - Velocity loss（权重 10.0，高权重压制帧间抖动）
  - Codebook commitment loss（权重 0.25，VQ-VAE 经典值）
- **目标**：重建 MSE < 0.01

#### 阶段2：Transformer训练
- **状态**：VQ-VAE decoder frozen
- **输入**：音频特征 + 文本嵌入 + 对齐信号
- **目标**：预测下一帧的VQ码索引（交叉熵损失，权重 1.0）
- **辅助损失**：Velocity consistency loss（权重 1.0）
- **微调**：音频/文本编码器最后几层可微调

#### 阶段3（可选）：端到端微调
- 解冻所有组件
- 低学习率联合微调
- 加入对抗损失或感知损失提升自然度

### 10.4 项目目录结构

```
transformer_demo/
├── src/
│   ├── data/                    # 数据处理管线
│   │   ├── preprocess.py        # 视频切分、音频分离 (demucs)
│   │   ├── asr_align.py         # Qwen3-ASR-1.7B 词级对齐
│   │   ├── blendshape_extract.py # MediaPipe Face Mesh 提取
│   │   ├── text_summarize.py    # 远程 LLM API 文本摘要
│   │   └── dataset.py           # PyTorch Dataset + collate
│   ├── models/
│   │   ├── audio_encoder.py     # Whisper large-v3 encoder + 投影
│   │   ├── text_encoder.py      # bert-base-chinese encoder
│   │   ├── alignment.py         # 时间对齐嵌入层
│   │   ├── fusion.py            # Cross-Attention Transformer Decoder
│   │   ├── vq_vae.py            # VQ-VAE (encoder + codebook + decoder)
│   │   └── model.py             # 主模型 BlendshapeGenerator 组装
│   ├── training/
│   │   ├── train_vqvae.py       # 阶段1：VQ-VAE 预训练
│   │   ├── train_transformer.py # 阶段2：Transformer 训练
│   │   ├── losses.py            # 损失函数集合
│   │   └── metrics.py           # 评估指标 (MSE, MAE, Velocity)
│   └── inference/
│       └── api.py               # Python 推理 API
├── configs/                     # Hydra 配置 (model / data / training 三组)
│   ├── config.yaml              # Hydra 入口
│   ├── model/
│   │   └── default.yaml         # 模型架构超参数
│   ├── data/
│   │   └── default.yaml         # 数据管线参数
│   └── training/
│       └── default.yaml         # 训练超参数 (epochs, lr, batch_size, optimizer)
├── tests/                       # pytest 测试 (镜像 src/ 结构)
│   ├── test_audio_encoder.py
│   ├── test_text_encoder.py
│   ├── test_fusion.py
│   ├── test_vq_vae.py
│   └── test_dataset.py
├── scripts/                     # 工具脚本
├── docs/                        # 项目文档
│   ├── README.md                # 文档索引
│   ├── architecture/            # 需求、架构设计、ADR
│   │   ├── ModelConstruction.md # 需求 + 架构设计
│   │   └── ADR.md               # 架构决策记录
│   ├── standards/
│   │   └── CodeStandards.md     # 代码规范
│   ├── plans/                   # 各模块实现计划
│   ├── reports/                 # 调研与评估
│   └── archive/                 # 历史草稿
├── requirements.txt
├── requirements-dev.txt
└── README.md
```

### 10.5 实现优先级

| 批次 | 模块 | 优先级 | 依赖关系 |
|------|------|--------|---------|
| **第一批** | VQ-VAE + Dataset（blendshape 重建最小闭环） | P0 | 无外部依赖，仅需 blendshape 序列 |
| **第二批** | 数据管线（MediaPipe 提取、ASR 对齐、LLM 摘要、preprocess） | P0 | 依赖第一批 Dataset 接口定义 |
| **第三批** | 其余模型（Whisper 封装、BERT-zh、Fusion、主模型组装） | P0 | 依赖第二批管线工具就绪；模型接口定义后再实现多模态 Dataset |
| **第四批** | 训练脚本（损失函数、评估指标、train_vqvae、train_transformer） | P1 | 依赖第一+三批模型就绪 + 多模态 Dataset 完成 |
| **第五批** | 推理 API + 后处理（Savitzky-Golay 平滑、可视化导出） | P1 | 依赖第四批产出 checkpoint |

> **排序逻辑**：先跑通"数据 → VQ-VAE 重建"最小闭环，验证码本质量和重建精度（MSE < 0.01），再堆其余模态模块。

#### 10.5.1 第三批与数据集实现次序（决议）

**决议日期**：2026-07-29

**结论**：先实现第三批模型，再实现多模态 Dataset，中间穿插少量真实数据验证。

**理由**：

多模态 Dataset 需要知道各模型期望的输入格式（音频采样率/长度、文本 token 数上限、对齐张量形状），这些由 Batch 3 模型代码定义。若先写 Dataset 再适配模型，会导致返工。依赖链为：

```
模型接口（Batch 3）──定义 tensor shape──→ 多模态 Dataset ──喂数据──→ 训练脚本（Batch 4）
        ↑
数据管线工具已就绪（Batch 2）
```

**执行次序**：

1. 第三批前半：Whisper encoder + BERT-zh encoder + 对齐嵌入层
2. Fusion Transformer + 主模型组装
3. 多模态 Dataset（此时模型接口已明确，实现是机械的）
4. 用管线工具产 3–5 个真实样本 → 端到端冒烟验证
5. 第四批：训练脚本

**关键点**：不要等到第三批全部写完才碰数据。Fusion 模型完成后立刻用管线工具产少量真实样本做集成冒烟，避免管线→模型的集成问题在训练阶段才暴露。

### 10.6 验证方案

1. **VQ-VAE验证**：在blendshape数据上检查重建质量（MSE < 0.01）
2. **端到端验证**：给定音频+文本，观察生成blendshape序列：
   - 嘴型与音频同步
   - 表情与文本情感一致
   - 时序平滑无抖动
3. **人工评估**：对比生成blendshape vs 原始视频MediaPipe提取的blendshape
