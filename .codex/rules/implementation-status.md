# 实现状态（详细）

## 第一批（VQ-VAE + Dataset）✅ | 2026-07-17

设计决议见 [docs/vq-vae-plan.md](../../docs/vq-vae-plan.md)。

## 第二批（数据管线）✅ | 2026-07-28（video_splitter 收尾 2026-08-10）

设计决议见 [docs/MediaPipe-plan.md](../../docs/MediaPipe-plan.md)；video_splitter 见 [docs/video-splitter-plan.md](../../docs/video-splitter-plan.md)。

## 已完成文件

| 文件 | 内容 |
|------|------|
| `src/models/vq_vae.py` | `_VQVAEEncoder` / `_VQVAEQuantizer` / `_VQVAEDecoder` / `VQVAE`，5层残差，K=512，EMA 码本 |
| `src/data/dataset.py` | `BlendshapeDataset`（滑动窗口） + `SyntheticBlendshapeDataset`（正弦波+噪声，seed 可配置） |
| `src/data/utils.py` | `resolve_dtype`（bfloat16→float16→float32 降级链）+ `resolve_device`（CUDA 缺失时 RuntimeError） |
| `src/data/blendshape_extract.py` | `BlendshapeExtractor` — MediaPipe FaceLandmarker → (T, 52) .npy，支持插值/copy_last/drop |
| `src/data/asr_align.py` | `ASRAligner` — Qwen3-ForcedAligner-0.6B → 词级时间戳 [{start, end, text, score}] |
| `src/data/text_summarize.py` | `LLMTextSummarizer` — DeepSeek API → {emotion, traits, context}，同步 httpx + 指数退避重试 |
| `src/data/preprocess.py` | `ClipPreprocessor` — 批量编排器，PyAV 音轨提取 + demucs 人声分离 + OpenCV 帧率重采样 + 三脚本串联 + 断点续跑 + LLM 线程池并发 |
| `src/data/video_splitter.py` | `VideoSplitter` — PyAV stream copy → {clip_id}/（video.mp4 + transcript.txt + context.json），2 层源优先级（Q13），B2-12 错误隔离 + Q4 失败清理 |
| `configs/config.yaml` | Hydra 入口，引用 model/data/pipeline/training |
| `configs/model/default.yaml` | VQ-VAE 超参数（52 / 256 / 512 / EMA 0.99 / GELU） |
| `configs/data/default.yaml` | 数据参数（30 FPS, seq_len=90, stride=45, 合成数据配置） |
| `configs/pipeline/default.yaml` | 管线参数（blendshape_extract / asr_align / text_summarize / preprocess / video_splitter 五节） |
| `configs/training/default.yaml` | 训练参数（epochs=100, lr=1e-4, AdamW, cosine scheduler）— 桥接代码留待第四批 |
| `tests/test_vq_vae.py` | 19 项测试（形状 / 量化 / EMA / 码本使用率 / 梯度流 / 合成数据） |
| `tests/test_blendshape_extract.py` | 18 项测试（输出形状 / 值域 / 缺失帧 / 多人脸 / N2 间隙 / 文件 I/O / CLI） |
| `tests/test_asr_align.py` | 12 项测试（输出格式 / N12 命名 / N7 score / 时间单调 / 文件 I/O / CLI） |
| `tests/test_text_summarize.py` | 13 项测试（三字段 / G13 超长 / 401/5xx 重试 / JSON 解析 / G18 同步 / CLI） |
| `tests/test_preprocess.py` | 23 项测试（配置 / 片段扫描 / 处理管线 / B2-13 skip-force / B2-12 错误恢复 / checkpoint / 报告 / 限速 / keep_video / CLI） |
| `tests/test_video_splitter.py` | 26 项测试（配置校验 / manifest 解析 / PyAV mock 切分 / 契约文件 / Q4 失败清理 / CLI） |
| `requirements.txt` | 新增 mediapipe, opencv-python, httpx, qwen-asr, openai, torchaudio, soundfile, librosa, demucs, tqdm, scipy, av |
| `requirements-dev.txt` | 新增 pytest-mock |

## 待实现

1. ~~VQ-VAE + Dataset~~ ✅
2. ~~数据管线（MediaPipe 提取、ASR 对齐、LLM 摘要）~~ ✅
3. **其余模型**（Whisper、BERT-zh、Fusion、主模型组装）— 下一批
4. **训练脚本**（损失函数、评估指标、训练循环）
5. **推理 API + 后处理**

### 测试总计：111 项（19 VQ-VAE + 43 数据管线 + 23 preprocess + 26 video_splitter）

