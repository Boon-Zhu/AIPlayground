# CN-CVS yield / 计时冒烟评估

> 日期：2026-09-22 ｜ 范围：data/raw 的 `cncvs_*`（7,476 clip / 10.02h）｜ 关联：[preprocess-production-run-plan.md](../plans/preprocess-production-run-plan.md)、[real-data-training-eval.md](real-data-training-eval.md)、[cn-cvs-import-plan.md](../plans/cn-cvs-import-plan.md)
> 结论：CN-CVS 质量可用（clip 96.7% / 时长加权 92.8%），加上后全语料可用 ≈33.8h，**30h 目标下限已满足**；但发现 MediaPipe 每 clip 存在 ~10s 的固定关闭开销，是当前墙钟的主要瓶颈，建议修复后再排生产批次。

## 一、样本与执行

| 项 | 值 |
|---|---|
| 抽样 | `cncvs_speech_v1_manifest.json` 驱动：按 split 配额 + 跨说话人轮转 |
| 样本量 | 60 clip / 60 说话人（split：train 49 / val 6 / test 5） |
| 源时长 | 合计 325.3s，均值 5.42s、中位 4.18s |
| 执行 | `scripts/gpu_batch_smoke.py --dataset cncvs`，GPU（RTX 5070 Ti Laptop，沙箱外），LLM 文本摘要用 mock（不调 API） |
| 产物 | yield：`/tmp/cncvs_smoke/`（60 条 N=1）；计时：`/tmp/cncvs_timing/`（24 条 N=1/2） |

> 过程说明：首轮冒烟曾全体报错，根因是评估脚本的旧 monkeypatch 与 2026-09-15 blendshape 重构（`_process_frame` 改为 4 元组）不兼容；已改为读取公开的 `BlendshapeExtractor.last_frame_stats`，属评估脚本问题，与管线无关。

## 二、Yield 结果（60 clip）

| 指标 | 结果 |
|---|---|
| clip 可用率 | **58/60 = 96.7%** |
| 时长加权可用率 | **92.8%**（两条失败 clip 分别 5.28s / 18.0s） |
| 失败明细 | 均为 blendshape「连续缺失帧超限」（28 帧 / 123 帧）；无人脸全帧类失败；`preprocess_failures.json` 分类正确 |
| 时间对齐信号 | 空值 0；词数 均值 21.9 / 中位 17 / min 1 / max 73 |
| 时长一致性 | vocals 与 manifest `t` 相对偏差 ≤1e-05（audio.wav 直读，符合预期） |
| Blendshape 帧数 | 均值 155.8 / 中位 117 / min 18 / max 476（30fps 重采样后） |
| 人脸统计（58 条成功 / 9,034 帧） | 无脸 1.26%、多人脸 0%、有效帧 98.7%；裁黑边命中 19.3% 帧、分块回退仅救回 6 帧 |

外推全量：7,476 → 可用 **≈7,227 clip / ≈9.30h**。

## 三、计时结果（24 clip）

| 并发 | 单 clip | 峰值显存 | 备注 |
|---|---|---|---|
| N=1 | 13.36s（wall 320.5s） | 6.1GB | 基线 |
| N=2 | 7.13s（wall 171.2s） | 9.6GB | 扩展效率 ≈1.87× |

逐阶段中位耗时（N=1）：音频提取 0.00s、demucs 0.31s、音频重采样 0.02s、视频重采样 0.05s、**blendshape 11.08s**、ASR 1.05s。

### 瓶颈定位：MediaPipe landmarker 固定关闭开销

- 实测分解（沙箱外）：`create VIDEO` 0.56s + `create IMAGE` 0.02s + 推理约 1–2s + **`close()` 2×5.00s**。
- 同一操作在沙箱内 `close()` 为 0.00s——解释了此前「沙箱内 MediaPipe ≈1s、普通终端 ≈6–7s」的环境差异：差异来自关闭开销，而非逐帧推理。
- 2026-09-15 新增「IMAGE 模式分块回退」后，每次 `extract()` 会创建并关闭 **两个** landmarker（VIDEO + IMAGE），固定开销翻倍至 ~10s/clip。CN-CVS 224×224、~117 帧的小视频因此被该开销主导。
- 影响面：不限于 CN-CVS——etk / cs2 同样每 clip 支付该开销；重构后所有数据源的 per-clip 墙钟均需重测。

### 建议动作

1. **IMAGE landmarker 惰性创建**（最小改动 + 测试）：仅在整帧/裁黑边检测失败、真正需要分块回退时才创建；CN-CVS 仅 6/4,566 帧触发回退，可省 ~5s/clip。
2. 调查 `close()` 固定 5s 是否可避免（G8「每次 extract 新建实例隔离追踪状态」是设计约束，需与维护者讨论替代方案，如复用实例 + 追踪状态重置）。
3. 修复后重测 etk / cs2 的 per-clip 计时，再定生产批次划分。

### 修复落地（2026-09-23）

两项改动已实施并通过全量测试（586 passed，含新增 10 项）：

1. **IMAGE landmarker 惰性创建**：`extract()` 仅在分块回退首次真正使用时创建 IMAGE 实例，未创建则关闭为空操作。
2. **后台异步关闭**：新增配置 `blendshape_extract.async_close_workers`（默认 **8**，0 = 同步）。原生 `close()` 固定 ~5s，提交到有界线程池后可与下一 clip 的推理重叠；**仍保持「每 clip 新建实例隔离追踪状态」的 G8 语义**，只延后销毁，不改变任何输出（已用同 clip 逐帧对比确认）。未创建的惰性代理不占用并发额度，池满时在主线程背压，避免原生 graph 无界堆积。

实测效果（同一沙箱外环境）：

| 指标 | 修复前 | 修复后 |
|---|---|---|
| CN-CVS 单 clip blendshape 中位 | 11.08s | **0.3–1.1s** |
| CN-CVS 24 条端到端 N=1 | 13.36 s/clip | **3.08 s/clip** |
| CN-CVS 24 条端到端 N=2 | 7.13 s/clip | **2.42 s/clip** |
| 峰值显存（N=2） | 9.6GB | 9.6GB（不变） |

按分辨率实测逐帧基线（新代码）：CN-CVS ≈7ms/帧、cs2_video ≈16–62ms/帧、etk ≈58–92ms/帧。剩余瓶颈为 ASR 每 clip 重建 0.6B 模型（≈0.8s/clip）与 MediaPipe 逐帧推理（随分辨率增长）；ASR 实例复用为下一步优化候选。

### AC 电源复测（2026-09-23，`ac_online=1` 已记录进资源 CSV）

首轮计时在电池态（`AC1/online=0`）进行，CPU 侧被显著限制；接通电源后复测：

| 数据集（样本） | N=1 | N=2 | 峰值显存（N=2） |
|---|---|---|---|
| CN-CVS（24 条） | 3.13 s/clip | 2.17 s/clip | 9.5GB |
| cs2_video（12 条，12 家族） | 5.21 s/clip | 3.72 s/clip | 9.4GB |
| mix（36 条：30 etk + 6 cs2） | 11.70 s/clip | 6.71 s/clip | 9.4GB |

- 电池 → AC 的差异主要集中在 CPU 侧：etk 单 clip 逐阶段合计 **19.5s → 11.5s（≈1.7×）**，其中 MediaPipe 逐帧由 73ms → **57ms/帧**；CN-CVS 基本不变（3.08 → 3.13 s/clip，受模型加载/GPU 限制）。
- **全语料（29,082 clip）生产墙钟估算（AC、当前代码、N=2）**：etk ≈32.2h + cs2_video ≈2.4h + CN-CVS ≈4.5h ≈ **39h**；N=1 ≈ 66h（N=3 受 12GB 显存限制，不建议）。确定性摘要后不再有 LLM 网络阶段。

### 优化项实测（AC，同一环境）

| 优化 | 单 clip 收益 | 全量墙钟收益（N=2） | 质量风险 |
|---|---|---|---|
| ASR 实例复用（进程内复用 ASRAligner）✅ **已实施 2026-09-23** | 微基准 1.23 → 0.10 s/clip；同 24 条 clip 端到端 A/B **68.6s → 48.4s（省 0.84 s/clip）**，ASR 阶段中位 0.83 → 0.05s | ≈**−4h**（39h → ≈35h） | 无（同模型同输出） |
| 阶段级并行（`--mode split`：V 视频 worker + 1 音频 worker）✅ **已实施 2026-09-24** | AC 标定 V=6：CN-CVS **0.88**、cs2_video **1.59**、mix **2.92** s/clip（串行 N=2 基线 2.17 / 3.72 / 6.71，提速 2.3–2.5×） | 全语料 **39h → ≈13–19h** | 无标签语义变化（blendshape/summary/报告逐项一致；vocals/alignment 的微小差异源自 demucs/ASR 既有 GPU 非确定性） |
| MediaPipe 检测输入 0.5× | etk 55.2→17.3 ms/帧（省 5.4s/clip）；cs2 26.4→10.5（省 1.65s/clip）；CN-CVS 6.2→5.3（几乎无收益） | ≈**−15h** | **有**：mean&#124;Δ&#124; 0.02–0.10、部分帧最大 0.19–0.26（CN-CVS 最大）；需先做质量验证，或改用「低分辨率检测 + 全分辨率 ROI 精修」两阶段方案 |

ASR 复用与阶段级并行均已落地（全量测试 624 passed）；若再叠加 MediaPipe 降采样（需质量验证），全量可进一步降至 ~10–14h。

## 四、全语料更新（含 CN-CVS）

| 数据集 | clip | 可用率 | 可用 clip | 可用时长 |
|---|---|---|---|---|
| EmotionTalk | 19,250 | 96.7% | ≈18,608 | ≈22.75h |
| CH-SIMS video 家族 | 2,356 | 72.2% | ≈1,701 | ≈1.72h |
| **CN-CVS** | 7,476 | 96.7% / 92.8%（时长） | ≈7,227 | ≈9.30h |
| **合计** | 29,082 | — | **≈27,536** | **≈33.8h** |

对照 v0.1 目标 30–50h：**30h 下限已满足**（33.8h 处于区间下缘）；如需向 50h 靠拢，需继续补源或放宽可用率假设。

## 五、结论

- CN-CVS 契约与背景上下文 100% 就位，yield 与时长一致性良好，可作为 v0.1 补量主体之一。
- MediaPipe 固定开销已修复（惰性 IMAGE + 异步关闭，见 §三），CN-CVS 端到端墙钟降至 N=1 3.08 / N=2 2.42 s/clip；全量测试 586 passed。
- 后续：① etk/cs2 在新代码下的端到端计时重测 → ② 生产方案按「etk + cs2 video + CN-CVS」重新分批（29,082 clip）→ ③（可选）ASR 实例复用降低每 clip ~0.8s 重建开销。
