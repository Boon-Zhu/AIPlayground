# 项目代码规范 v1.0

> 确定日期：2026-06-18

---

## 一、Python 版本

- **最低版本**：Python 3.13.2
- 使用新版本特性（PEP 695 泛型语法等），注意部分库兼容性验证

---

## 二、项目目录结构

```
transformer_demo/
├── src/
│   ├── data/                    # 数据处理管线
│   │   ├── preprocess.py
│   │   ├── asr_align.py
│   │   ├── blendshape_extract.py
│   │   ├── text_summarize.py
│   │   └── dataset.py
│   ├── models/
│   │   ├── audio_encoder.py
│   │   ├── text_encoder.py
│   │   ├── alignment.py
│   │   ├── fusion.py
│   │   ├── vq_vae.py
│   │   └── model.py
│   ├── training/
│   │   ├── train_vqvae.py
│   │   ├── train_transformer.py
│   │   ├── losses.py
│   │   └── metrics.py
│   └── inference/
│       └── api.py
├── configs/                     # Hydra YAML 配置
│   ├── config.yaml              # 主配置
│   ├── model/                   # 模型配置
│   │   └── default.yaml
│   └── data/                    # 数据配置
│       └── default.yaml
├── tests/                       # 测试
├── scripts/                     # 工具脚本
├── docs/                        # 项目文档
│   ├── README.md                # 文档索引
│   ├── architecture/            # 需求、架构设计、ADR
│   ├── standards/
│   │   └── CodeStandards.md     # 本文件
│   ├── plans/                   # 各模块实现计划
│   ├── reports/                 # 调研与评估
│   └── archive/                 # 历史草稿
├── requirements.txt
├── requirements-dev.txt
└── README.md
```

---

## 三、配置管理

### 工具：Hydra（保持 1~2 个简单配置层级）

```
configs/
├── config.yaml              # Hydra 入口，引用 model、data、training 组
├── model/
│   └── default.yaml         # 模型超参数
├── data/
│   └── default.yaml         # 数据管线参数
└── training/
    └── default.yaml         # 训练超参数 (epochs, lr, batch_size, optimizer)
```

### 使用规范
- 所有可调参数必须在 YAML 中，禁止硬编码
- Hydra 使用 `@hydra.main` 装饰器，不嵌套过深
- 配置组不超过 2 层（model、data），v0.1 阶段保持简单
- 命令行覆盖示例：`python train.py model.lr=0.001 data.batch_size=16`

### config.yaml 示例
```yaml
defaults:
  - model: default
  - data: default
  - training: default
  - _self_

seed: 42
device: cuda
output_dir: ./outputs/
```

---

## 四、代码格式化

| 工具 | 用途 | 配置 |
|------|------|------|
| **Ruff** | Lint + Format | 零配置，默认规则 |

- 提交前必须通过 `ruff check` 和 `ruff format`
- 可在 `.git/hooks/pre-commit` 中配置自动检查

---

## 五、类型注解

### 必须标注的情况
- 所有公开函数/方法的参数和返回值
- `nn.Module` 子类的 `forward` 方法
- 类属性（使用 `dataclass` 或在 `__init__` 中标注）

### 示例
```python
import torch
from torch import nn

class WhisperAudioEncoder(nn.Module):
    """Whisper large-v3 encoder 封装，输出帧级音频特征。"""

    def __init__(self, d_model: int = 512, freeze: bool = True) -> None:
        super().__init__()
        self.encoder = ...
        self.proj = nn.Linear(1280, d_model)

    def forward(self, audio: torch.Tensor) -> torch.Tensor:
        """
        Args:
            audio: 原始音频波形 (B, T_audio) at 16kHz
        Returns:
            音频特征序列 (B, T_feat, d_model)
        """
        ...
        return features
```

---

## 六、代码组织规范

| 原则 | 说明 |
|------|------|
| **一文件一类** | 每个 `nn.Module` 子类独占一个 `.py` 文件 |
| **配置分离** | 模型参数在 YAML 中，代码只读配置不写默认值 |
| **Dataset 单一职责** | Dataset 仅负责单样本加载，批处理和 collate 在 DataLoader 层 |
| **训练脚本模板化** | 所有训练脚本遵循统一结构（见第十二节） |
| **禁止循环import** | 公共工具放 `src/utils.py`，模型间依赖单向 |

---

## 七、命名规范

| 类型 | 规范 | 示例 |
|------|------|------|
| 文件名 | `snake_case` | `audio_encoder.py` |
| 类名 | `PascalCase` | `WhisperAudioEncoder` |
| 函数/方法 | `snake_case` | `extract_features()` |
| 私有方法 | `_snake_case` | `_build_encoder()` |
| 变量 | `snake_case` | `audio_features` |
| 常量 | `UPPER_SNAKE` | `N_BLENDSHAPE = 52` |
| 配置键 | `snake_case` | `learning_rate` |

---

## 八、日志与实验追踪

- **实验结果可视化**：TensorBoard（PyTorch 原生，本地离线）
- **运行日志**：Python `logging` 模块，输出到 stdout + 文件
- **checkpoint**：按 epoch 保存，命名格式 `checkpoint_epoch_{N}.pt`

### 日志级别规范
| 级别 | 用途 |
|------|------|
| `INFO` | 训练进度、超参数、指标报告 |
| `DEBUG` | 张量形状、设备信息、详细时序 |
| `WARNING` | 数据缺失、降级处理 |

---

## 九、依赖管理

> `requirements.txt` / `requirements-dev.txt` 是依赖的**唯一权威来源**，本节仅作速查索引；改动依赖时必须同步本节。

### requirements.txt（核心依赖）
```
torch==2.13.0
hydra-core>=1.3
omegaconf
numpy
transformers>=4.50
mediapipe==1.0.1
opencv-python>=4.10
httpx>=0.27
qwen-asr>=0.0.6
openai==2.46.0
torchaudio>=2.6
soundfile>=0.12
librosa>=0.10
demucs>=4.0
tqdm>=4.65
scipy>=1.10
av
torchcodec==0.16.0
onnxruntime>=1.20
jieba==0.42.1
silero-vad>=6.2,<7
rapidocr-onnxruntime==1.4.4
tensorboard
matplotlib>=3.8
```

### requirements-dev.txt（开发依赖）
```
ruff==0.15.21
pyright[nodejs]
pytest
pytest-cov
pytest-mock
```

### 系统依赖（非 pip，Linux 环境）
```
ffmpeg                                        # torchcodec / av / demucs 的音视频编解码后端
libegl1 libgl1 libgles2 libglib2.0-0 libsm6 libxext6 libxrender1   # mediapipe / opencv 运行所需
fonts-noto-cjk                                # 复核视频的中文台词/分组标签（src/inference/visualize.py）
```
安装：`apt-get install -y ffmpeg libegl1 libgl1 libgles2 libglib2.0-0 libsm6 libxext6 libxrender1`
（精简容器镜像常缺 `libEGL.so.1`，表现为 mediapipe 初始化直接 `OSError`。）

---

## 十、Git 工作流

### 分支策略

```
main ──────────────────────────────► (稳定发布)
  │
  └── develop ────────────────────► (开发主线，与main内容相同)
        │
        ├── feature/audio-encoder  ► (功能分支)
        ├── feature/vq-vae
        └── feature/...
```

- **main**：稳定版本，仅从 develop 合并
- **develop**：开发主线，初始化时从 main 创建，内容相同。所有 feature 从 develop fork
- **feature/xxx**：功能分支，从 develop fork，完成后 PR 回 develop

### Commit 规范

格式：`<类型>: <简述>`

| 类型 | 用途 |
|------|------|
| `feat` | 新功能 |
| `fix` | 修复 bug |
| `refactor` | 重构（无功能变化） |
| `docs` | 文档变更 |
| `chore` | 杂项（依赖更新、配置） |
| `style` | 格式调整（不影响逻辑） |

示例：
```
feat: 添加Whisper large-v3音频编码器封装
fix: 修复VQ-VAE codebook梯度截断问题
docs: 更新ModelConstruction架构设计章节
```

---

## 十一、测试规范

- 测试框架：**pytest**
- 测试目录：`tests/`，镜像 `src/` 结构
- 每个模型模块必须包含：前向测试 + 输出形状测试
- 数据处理模块必须包含：加载测试 + 形状/值域验证

### 测试文件命名
```
tests/
├── test_audio_encoder.py
├── test_text_encoder.py
├── test_fusion.py
├── test_vq_vae.py
└── test_dataset.py
```

---

## 十二、训练脚本模板

所有训练脚本遵循统一结构：

```python
import hydra
from omegaconf import DictConfig

@hydra.main(config_path="../configs", config_name="config", version_base="1.3")
def main(cfg: DictConfig) -> None:
    # 1. 设置随机种子
    # 2. 初始化模型
    # 3. 初始化数据
    # 4. 初始化优化器 & 调度器
    # 5. 训练循环 (含 TensorBoard logging)
    # 6. 保存 checkpoint

if __name__ == "__main__":
    main()
```

阶段 2 的 `train_transformer` 在设置随机种子后，先调用 `prepare_stage2(cfg)`，成功后依次创建训练模型和优化器。正式数据的冻结 VQ 准入重算会先实例化 VQ-VAE 再加载权重，这一顺序保留了训练模型初始化前既有的随机数消耗。统一准备也能在模型创建前汇总 Context、VQ 与其他独立检查的结果，使调用者能同时定位多个资产问题。见[阶段 2 准备与准入重构记录](../reports/stage2-preparation-refactor.md)。

### 训练脚本检查清单
- [ ] Hydra 装饰器正确引用 configs 目录
- [ ] 随机种子确定性设置（torch、numpy、random）
- [ ] TensorBoard `SummaryWriter` 记录 loss 和 metrics
- [ ] 每 N 步打印一次训练指标
- [ ] checkpoint 按 epoch 保存
- [ ] 训练结束后关闭 writer
