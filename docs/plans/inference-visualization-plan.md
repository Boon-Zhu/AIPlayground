# 第六批：推理验收可视化（验收报告 + 复核视频内核）

> 状态：✅ 已实现（2026-10-08）
> 关联：[cloud-full-training-run.md](../reports/cloud-full-training-run.md)（质量现状与瓶颈诊断）、
> [inference-api-plan.md](inference-api-plan.md)（第五批 I-1…I-13，推理契约）、
> [GLOSSARY.md](../../GLOSSARY.md)（术语权威）

## 一、目的与结论

第五批只实现了「52 维曲线 PNG」这种最小可视化（52 条线叠画，无法阅读）。本批把它升级为
**可验收**的证据链：分层抽样真实片段 → 跑「模型隔离」与「端到端」两种模式 → 出指标阶梯、
聚合图与带音轨的复核视频，并对硬事实做门禁判定。

结论：

1. 复核视频做到「原视频 + 真值/预测热力图 + 关键通道曲线 + 波形与时间对齐信号 + 当前台词」
   同屏，PyAV 一路写 H.264 + AAC，无需额外编码工具。
2. 指标不再是单点数字，而是四级基线阶梯（全零 / 逐通道均值 / copy-last / VQ-VAE 往返），
   可直接回答「模型有没有赢平凡基线」与「误差在 Transformer 还是在 VQ-VAE」。
3. 验收**不含展示层包装**：片头、字幕包装、剪辑、3D 渲染与引擎对接都在别的仓库做
   （架构 §29 明确「渲染由外部软件完成（与展示解耦）」）；复核视频是展示素材的毛坯。

## 二、决议（V-1…V-13）

| 编号 | 决议 | 理由 |
|---|---|---|
| V-1 | 52 通道名常量 `BLENDSHAPE_NAMES` 取自 `.task` 模型内 `category_name` 顺序（`_neutral` 起、`noseSneerRight` 止，无 `tongueOut`），单测断言 | mediapipe-plan 已定「保留 ARKit 顺序不重排」，图表/报告/逐通道指标共用一份常量 |
| V-2 | 可视化内核独立成 `src/inference/visualize.py`，**不改** `plot_blendshape` 的签名与行为 | 向后兼容第五批 CLI `--plot`；新能力可单测、可被未来展示复用 |
| V-3 | 指标与基线放 `src/inference/evaluation.py`（纯 numpy/torch，不碰文件系统与模型构建） | 验收口径可单测，避免与绘图/编排耦合 |
| V-4 | 双模式：`isolated`（注入真值时间对齐信号 + 真值文本摘要，**主指标**）与 `end2end`（走 ASRAligner + 确定性摘要，次指标），两者共用同一音频 | 主指标必须只反映模型本身；A→B 差值用于判断误差来自模型还是上游 |
| V-5 | 复核视频的源画面按**时间戳**取样（`CAP_PROP_FPS` 推导帧下标），不按帧下标对齐 | 源帧率混合：CN-CVS 224×224@25fps、etk 1080×1920@30fps，而 Blendshape 恒为 30fps |
| V-6 | 抽样按来源（etk / cncvs / cs2_video）分层，固定 seed 保证可复现 | 三个来源的时长分布、画面尺度、上下文覆盖差异大，混抽会掩盖分层差异 |
| V-7 | 每来源 15 条（共 45）；排除 alignment 越界清单、preprocess 失败清单、六件套缺失、时长 >30s 或 <0.5s；**时长分层与边界场景专项留 v0.2** | 45 条在 CPU 上约 10 分钟可跑完，先验证形态；复杂抽样待产物稳定后再加 |
| V-8 | 指标 = MSE / MAE / velocity_MAE + 逐通道 MAE 排名；基线阶梯 = 全零 → 逐通道均值 → copy-last → VQ-VAE 往返 → 主模型 | 训练报告 §5.3 的结论是「瓶颈在离散化」；只有摆上解码器天花板才能把 Transformer 与 VQ-VAE 的误差分开 |
| V-9 | 门禁（硬事实）：契约违规 / 推理失败 / 主模型整体 MAE 未赢 copy-last → 退出码 1；绝对阈值本轮只报告分布 | 当前模型质量已知不理想，拍脑袋设 MAE 阈值会让验收永远不通过；先积累分布 |
| V-10 | 复核视频 1920×1080@30fps：左半原视频（等比缩放居中），右半双热力图 + 8 条关键通道双色曲线 + 波形/词边界/当前台词；静态层只渲染一次，逐帧仅叠加游标与读数 | 逐帧 matplotlib 重绘在 900 帧视频上不可接受；cv2 的 `avc1` 不可用且带不了音轨，故走 PyAV |
| V-11 | 产物落 `outputs/verification/{YYYYMMDD-HHMM}/`（已在 .gitignore），入库报告落 `docs/reports/inference-acceptance-{date}.md` 且只放文本表 | 视频/图体积大且含演员肖像，不入库；报告不嵌 `outputs/` 图避免失效引用 |
| V-12 | 帧数偏差 >2 帧记为契约违规；未违规时只比较重叠前 `min(T_gt, T_pred)` 帧 | 第五批集成测试是 `n = min(...)` 静默截断，验收必须先把帧数契约讲清楚 |
| V-13 | 不做：展示层包装、3D 头模、引擎侧对接、HTTP 服务、两阶段抽样（先算分布再挑最差） | v0.1 收口；展示与渲染在其他仓库，验收只负责「可复核的证据」 |

## 三、公开接口

```python
from src.inference.visualize import (
    BLENDSHAPE_NAMES,      # 52 项 ARKit 顺序常量
    KEY_CHANNELS,          # 复核视频重点展示的 8 个通道
    plot_comparison,       # 真值 vs 预测：分组曲线 + 双热力图 + 差值热力图 PNG
    render_comparison_video,  # 复核视频（H.264 + AAC）
    plot_metric_distribution,  # 聚合图：各基线 MAE 分布
    plot_error_vs_duration,    # 聚合图：误差-时长散点
    plot_channel_ranking,      # 聚合图：最差通道条形图
)
from src.inference.evaluation import (
    compute_metrics, per_channel_mae, check_contract,
    constant_baseline, copy_last_baseline, vqvae_roundtrip,
)
```

编排入口（不进 CLI 子命令，避免扩大公开接口面）：

```bash
python scripts/verify_inference.py --dry-run            # 只看抽样清单（不加载模型）
python scripts/verify_inference.py --device cuda --dtype bfloat16
python scripts/verify_inference.py --sources cs2_video --per-source 1 --no-videos   # 冒烟
```

参数：`--out --processed-root --raw-root --quality --per-source --seed --sources
--device --dtype --video-source isolated|end2end|none --no-videos --dry-run
--report-only --report --no-report`。其中 `--report-only` 从既有 `metrics.json`
重建报告（不加载模型，秒级返回），用于调整报告文案时避免重跑推理。

## 四、产物

| 路径 | 内容 |
|---|---|
| `outputs/verification/{时间戳}/metrics.json` | 逐片段指标、基线阶梯、逐通道排名、门禁结论、环境与权重指纹（git commit / SHA1 / device / dtype / seed） |
| `outputs/verification/{时间戳}/sampling.json` | 抽样清单、候选数、逐类排除计数 |
| `outputs/verification/{时间戳}/videos/{clip_id}.mp4` | 复核视频（真值 vs 预测 + 原视频 + 音轨） |
| `outputs/verification/{时间戳}/figures/` | `mae_distribution.png`、`error_vs_duration.png`、`channel_ranking.png`、`clips/{clip_id}.png` |
| `docs/reports/inference-acceptance-{date}.md` | 入库验收报告（结论、指标阶梯、分层结果、最差通道、违规清单、复核指引、已知限制） |

## 五、测试与验收

- `tests/test_inference_visualize.py`（9 项）：通道常量契约、分组完整性、PNG/聚合图落盘、
  复核视频 PyAV 回读（1920×1080 / 30fps / 帧数 / 含 AAC 音轨）、长度不等与坏形状容错。
- `tests/test_inference_evaluation.py`（11 项）：指标手算对照、重叠帧口径、逐通道排名、
  契约违规逐项、三个基线函数、桩 VQ-VAE 往返与截尾。
- `tests/test_verify_inference.py`（7 项）：来源判定、排除规则、抽样确定性、`--dry-run` 不加载模型、门禁三条件。
- 端到端：`python scripts/verify_inference.py --dry-run` 先核抽样，再本地实跑 45 条 × 2 模式
  （CPU 约 10–20 分钟，GPU 秒级），人工复核 45 段视频。

## 六、实测记录（2026-10-08，本机 CPU / float32，45 条 × 2 模式，墙钟 415s）

抽样：候选 28,539（etk 19,082 / cncvs 7,221 / cs2_video 2,236），排除 543
（已登记失败 406、时长越界 111、alignment 越界清单 26），入选 45 条（每来源 15）。

| 序列 | MAE 均值 | MAE 中位 | MSE 均值 | velocity MAE |
|---|---|---|---|---|
| zero（全零） | 0.0851 | 0.0851 | 0.0360 | 0.0114 |
| mean（逐通道均值常数） | 0.0352 | 0.0348 | 0.0062 | 0.0114 |
| copy_last（持首帧） | 0.0566 | 0.0546 | 0.0171 | 0.0114 |
| **vqvae_roundtrip（解码器天花板）** | **0.0226** | 0.0230 | 0.0025 | 0.0096 |
| **isolated（主指标）** | **0.0771** | 0.0744 | 0.0291 | 0.0116 |
| end2end（完整管线） | 0.0777 | 0.0744 | 0.0296 | 0.0116 |

**门禁不通过**（主模型 MAE 0.0771 未优于 copy-last 0.0566）。分层结果：cncvs 0.0735 /
etk 0.0763 / cs2_video 0.0817。契约违规 0 条、推理失败 0 条。最差通道集中在眼部与眉部
（`eyeBlinkRight` 0.286 / `eyeLookDownRight` 0.286 / `eyeLookDownLeft` 0.273）。

三个解读：

1. **主模型同时劣于两个平凡基线**（copy-last 0.0566、逐通道均值常数 0.0352），距离解码器
   天花板（0.0226）差 3.4×——与训练报告 §5.3「瓶颈在 VQ-VAE 离散化、音频与文本增量信息
   很小」的结论一致，但这里给出了端到端（Blendshape 级）的证据。
2. **`end2end` 与 `isolated` 几乎相同**（0.0777 vs 0.0771）：预处理与推理用的是同一套
   ASRAligner 与确定性摘要，只有 ASR 认错词时才会出现差异；当前误差几乎全部来自模型本身。
3. **指标管线与第五批集成测试一致**：同一片段 `cncvs_s00429_001_00021` 复算得
   MSE 0.0227 / MAE 0.0668，与 `test_inference_integration.py` 记录完全相同，说明验收口径可信。

> 本轮为 CPU 实跑（沙箱内无 GPU）；报告 §七 已记录 device/dtype 与权重 SHA1。
> 后续拿到更满意的 checkpoint 后，直接重跑本脚本即可对比同一套指标与门禁。

## 七、已知限制

- 复核视频仅内部研究使用，含演员肖像，不对外发布。
- `end2end` 与 `isolated` 在 etk 片段上数值几乎相同：预处理与该模式用的是同一套
  ASRAligner 与确定性摘要，只有「ASR 认错词」时才会出现差异。
- 逐片段指标只比较重叠帧；帧数差异本身由契约项报告，不进入 MAE。
