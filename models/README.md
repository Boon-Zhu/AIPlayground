# models/ 目录说明

本目录存放**运行时模型权重**。整个目录被 `.gitignore` 忽略（体积大、可从公开源重新获取），
因此**每个模型都必须在本文件登记来源、用途与许可**，否则换机器后无法复现。

## 模型清单

| 文件 | 用途 | 来源 | 许可/备注 |
|---|---|---|---|
| `face_landmarker_v2_with_blendshapes.task` | 52 维 Blendshape 提取（`blendshape_extract.py`，ADR 0003） | Google MediaPipe 官方模型库<br>https://developers.google.com/mediapipe/solutions/vision/face_landmarker#models | Apache-2.0 |
| `vqvae.pt` | 阶段 2 训练所需的 VQ-VAE 权重（本仓库训练产出） | 自行训练（`python -m src.training.train_vqvae`） | 本项目所有 |
| `w600k_mbf.onnx` | **人脸身份嵌入**（ArcFace/MobileFaceNet，512 维），用于 cs2_video 家族内人脸聚类 | insightface `buffalo_sc` 包内：<br>https://github.com/deepinsight/insightface/releases/download/v0.7/buffalo_sc.zip | ⚠️ **insightface 预训练模型仅限非商业研究用途**（见下） |
| `qwen3_asr_0.6b/` | 影片原音轨转写对照的小模型；不代替强制对齐 | [Qwen/Qwen3-ASR-0.6B](https://huggingface.co/Qwen/Qwen3-ASR-0.6B) | Apache-2.0；2026-10-13 实验准备 |
| `qwen3_asr_1.7b/` | 影片原音轨转写对照的大模型；不代替强制对齐 | [Qwen/Qwen3-ASR-1.7B](https://huggingface.co/Qwen/Qwen3-ASR-1.7B) | Apache-2.0；2026-10-13 实验准备 |

## 下载与放置

```bash
# 1) 人脸关键点 + blendshape
mkdir -p models
# 从上面 MediaPipe 链接下载 face_landmarker_v2_with_blendshapes.task 放入 models/

# 2) ArcFace 人脸嵌入（本目录需要的是识别模型 w600k_mbf.onnx，检测模型 det_500m.onnx 用不到）
cd /tmp && curl -L -o buffalo_sc.zip \
  https://github.com/deepinsight/insightface/releases/download/v0.7/buffalo_sc.zip
python -c "import zipfile;zipfile.ZipFile('buffalo_sc.zip').extractall('.')"
cp w600k_mbf.onnx models/     # 13.6 MB
```

模型输入/输出（已实测）：输入 `input.1` = `(N, 3, 112, 112)` BGR、按 `(x-127.5)/128` 归一化；
输出 `516` = `(N, 512)`，需 L2 归一化后按余弦相似度比较。

影片 ASR 对照权重下载：

```bash
.venv/bin/hf download Qwen/Qwen3-ASR-0.6B --local-dir models/qwen3_asr_0.6b --include '*.json' '*.safetensors' '*.txt' '*.model'
.venv/bin/hf download Qwen/Qwen3-ASR-1.7B --local-dir models/qwen3_asr_1.7b --include '*.json' '*.safetensors' '*.txt' '*.model'
```

2026-10-13 使用 hf-mirror 时 SDK 元数据校验失败，改用官方源。运行时通过本地目录离线加载，模型权重和下载缓存不入 Git。`scripts/experiments/film_expansion/probe_film_asr.py` 使用已安装的 `qwen-asr` SDK，实验不升级依赖。

## ⚠️ 许可提示（待决策）

insightface 的预训练权重（含 `w600k_mbf.onnx`）声明为**非商业研究用途**。
如果本项目后续要商用或对外发布产物，需要：

1. 换用许可更宽松的人脸识别模型（如只用自训练模型、或采用 Apache/MIT 许可的替代权重），或
2. 取得 insightface 方面的授权。

在此之前，`w600k_mbf.onnx` **仅限本仓库内部研究实验使用**。
