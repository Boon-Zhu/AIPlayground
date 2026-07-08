# 基于长上下文和语音的表情生成AI — 需求文档 v0.1

> 整理时间：2026-06-16 | 架构确认：2026-06-18 | 基于计划书及沟通确认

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
| **对齐信息** | 词级时间戳 | 由外部 ASR 模型（如 Qwen3-ASR-1.7B）预处理，输出 JSON：`[{start, end, text}, ...]` |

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
| 长文本处理 | **LLM摘要预处理**（用LLM对角色概述+剧情做摘要再输入） |
| 帧率 | 30 FPS（训练），可插值到60 FPS |
| 融合方式 | **Cross-Attention**（音频attend文本） |

### 调研任务（已全部完成）
- [x] 评估 Wav2Vec 2.0 / HuBERT / Whisper encoder → **选定 Whisper large-v3**
- [x] 评估文本编码器 → **选定 bert-base-chinese**
- [x] 确定多模态融合策略 → **Cross-Attention（音频attend文本）**
- [x] 确定序列生成方式 → **VQ-VAE离散化 + 自回归Transformer**

---

## 四、数据需求

### 训练数据
- **总量**：30~50 小时中文影视剧视频
- **风格**：写实（真人电影/电视剧），非橡皮管风格
- **内容**：包含人物面部、台词配音、剧情上下文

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
- [ ] 数据源具体获取方式（版权、下载、处理）
- [x] ~~EMOCA → ARKit Blendshape 的转换映射~~ → 改用MediaPipe，零转换
- [ ] 角色概述文本的编写规范（人工标注 or 自动生成）

---

## 五、模型评估

| 阶段 | 评估方式 |
|------|---------|
| **v0.1 训练期** | 数值指标（MSE/MAE）+ 人工主观评分 |
| **v0.2+** | 引入观看者面部捕捉采集表情 + 人工标注情绪作为反馈指标 |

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

## 八、关键待确认事项

1. **数据源**：30~50小时中文影视剧的具体来源和获取方式？
2. **角色描述文本**：由谁编写？格式规范？
3. ~~EMOCA→ARKit映射~~ → ✅ 已解决：改用 MediaPipe，零转换
4. **ASR模型**：Qwen3-ASR-1.7B 是否已确认？对齐精度要求？
5. ~~项目目录结构~~ → ✅ 已规划（见 §10.4）
6. **远程 LLM API**：具体用哪个服务？（通义千问 / DeepSeek / 其他）

---

## 九、建议的下一步

1. **架构调研** → 确定 v0.1 的具体模型架构方案 ✅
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
- **方案**：远程 LLM API（如通义千问 / DeepSeek）
- **输入**：原始长文本（台词 + 对话上下文 + 角色概述，可能几千tokens）
- **输出**：结构化摘要 JSON（当前情感状态 + 角色性格关键词 + 对话语境摘要，≤512 tokens）
- **文件**：`src/data/text_summarize.py`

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
- **架构**：多层Transformer Decoder
- **每层组成**：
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
- **损失函数**：
  - L1 重建损失
  - Velocity loss（相邻帧blendshape差异的L2惩罚，减少抖动）
  - Codebook commitment loss（鼓励encoder输出接近codebook）
- **目标**：重建 MSE < 0.01

#### 阶段2：Transformer训练
- **状态**：VQ-VAE decoder frozen
- **输入**：音频特征 + 文本嵌入 + 对齐信号
- **目标**：预测下一帧的VQ码索引（交叉熵损失）
- **辅助损失**：Velocity consistency loss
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
├── Faceissue/                   # 项目文档
│   ├── ModelConstruction.md     # 需求 + 架构设计
│   ├── CodeStandards.md         # 代码规范
│   └── 基于长上下文的和语音的表情生成AI.md
├── requirements.txt
├── requirements-dev.txt
└── README.md
```

### 10.5 实现优先级

| 批次 | 模块 | 优先级 |
|------|------|--------|
| **第一批** | 核心模型（Whisper封装、BERT-zh、Fusion、VQ-VAE、主模型组装） | P0 |
| **第二批** | 数据处理管线（MediaPipe提取、ASR对齐、LLM摘要、Dataset） | P0 |
| **第三批** | 训练脚本（VQ-VAE预训练、Transformer训练、损失函数、评估指标） | P1 |
| **第四批** | 推理API（Python API、后处理、可视化导出） | P1 |

### 10.6 验证方案

1. **VQ-VAE验证**：在blendshape数据上检查重建质量（MSE < 0.01）
2. **端到端验证**：给定音频+文本，观察生成blendshape序列：
   - 嘴型与音频同步
   - 表情与文本情感一致
   - 时序平滑无抖动
3. **人工评估**：对比生成blendshape vs 原始视频MediaPipe提取的blendshape
