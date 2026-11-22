# cs2_video_0043_0056 口部快速波动诊断

> ACK-CS2-EXTRACT-1025 / ACK-CS2-CAUSAL-REVIEW-1025｜2026-10-25｜范围：目标片段 `1.5–2.7 s`，按全片重提取做对照

## 结论

当前证据**不支持“提取后的预处理把连续口部动作变成一个单帧跳变”这一解释**，也**尚未确认 MediaPipe 识别 bug**。

- 旧保存数组与独立 CPU replay 两次均逐元素完全相同，`max_abs=0`；99/99 帧都是原始有效检测，没有缺失插值、copy-last、drop、平滑或 clamp 改写。
- `jawOpen`、`mouthSmileLeft/Right`、`mouthPucker` 的变化出现在多个连续帧上。画面也明确显示约 `2.1 s` 起形成微笑并张口，`2.2–2.5 s` 保持张嘴，随后回收，不是单帧闪现。
- 25→30 FPS 重采样会产生重复源帧，但完整事件跨多个不同的原始 25 FPS 帧存在；原生 25 FPS VIDEO 模式也复现了同一形状趋势。在本地重建的 30 FPS 中间视频中，重复源帧不保证 decoded RGB 相同：帧 66/67 有约 9.84% 像素不同。
- 检测模式确实会改变幅度：同帧 IMAGE 模式的 `jawOpen` 峰值约 0.33，生产 VIDEO 模式为 0.497；口部各通道的最大模式差异为 0.587。该结果确认的是运行模式效应，不能单独证明某个权重在语义上“正确”。
- 追加的完全相同 RGB 控制显示，VIDEO 的有状态/时序路径仍会改变权重，而 IMAGE 对相同输入逐元素不变。该控制未继续分离 tracking、内部平滑、插值、姿态维护与时间戳处理等子机制。
- 旧复核视频左栏的取帧规则与生产不一致。生产使用 `floor(t * 25)`，复核视频左栏使用 `round(t * 25)`；目标窗口 37 帧中有 15 帧相差一个源帧。它可能造成肉眼比对时的时间错位，但不解释整段持续动作。

因此，当前最准确的结论是：**保存链没有新增跳变；波动来自提取阶段 MediaPipe VIDEO 模式的逐帧输出，运行模式与帧间时序路径会影响幅度。tracking 等具体子机制尚未隔离。是否为需要修正的识别问题，仍需独立面部动作参照，不能仅凭数值阈值认定。**

## 输入与现场

| 项目 | 值 |
|---|---|
| 原始视频 | `data/raw/cs2_video_0043_0056/video.mp4` |
| 原始视频 | 1280×720，25 FPS，83 帧，PTS `0.00–3.28 s` |
| 原始视频 SHA-256 | `fe47e85c8d5b730fc5df88d6a4e6ddd80337e5373ef3eb0fe6cc66c3e189daff` |
| 旧复核视频 | `outputs/verification/20261008-full/videos/cs2_video_0043_0056.mp4` |
| 旧复核视频 | 1920×1080，30 FPS，99 帧的合成画面 |
| 旧复核视频 SHA-256 | `3ccc0826d16b1800cfd5303325493b05f281de859533d111f385bbaa1056ace4` |
| 保存 Blendshape | `data/processed/B4/cs2_video_0043_0056/cs2_video_0043_0056_blendshape.npy` |
| 保存数组 | `(99, 52)`，`float32`，有限值，范围 `1.279e-9–0.989599` |
| 保存数组 SHA-256 | `b1c61fb418671ca8b9b758f649abcdd8092edc94b53c86b2ce3f09c26a46933e` |
| MediaPipe 模型 SHA-256 | `64184e229b263107bc2b804c6625db1341ff2bb731874b0bcc2fe6544e0bc9ff` |
| 本地检测环境 | MediaPipe 1.0.1，CPU/XNNPACK；OpenCV 5.0.0；NumPy 2.5.2 |

`source_chain.json` 将这 99 帧真值与上述原始视频关联；`video_status.json` 记录 99/99 帧有效、无无脸帧、无多人脸帧。

## 目标窗口逐帧数值

目标窗口按 30 FPS 帧索引 `45–81`（含端点）定义为 `1.500–2.700 s`，共 37 帧。完整的 24 个口部通道 × 37 帧逐帧值见
[`target_frame_values.csv`](../../outputs/blendshape_extraction_cs2_0043_0056_20261025/target_frame_values.csv)
和
[`target_mouth_series.csv`](../../outputs/blendshape_extraction_cs2_0043_0056_20261025/target_mouth_series.csv)。

关键帧如下。表中值为保存数组，已由 replay 证明等于未补帧原始检测值。

| 30 FPS 帧 | 时间 s | jawOpen | mouthPucker | mouthSmileLeft | mouthSmileRight |
|---:|---:|---:|---:|---:|---:|
| 62 | 2.066667 | 0.013303 | 0.019134 | 0.083946 | 0.013391 |
| 63 | 2.100000 | 0.014266 | 0.027240 | 0.377484 | 0.072109 |
| 64 | 2.133333 | 0.037402 | 0.007393 | 0.753488 | 0.291295 |
| 65 | 2.166667 | 0.130458 | 0.004728 | 0.886183 | 0.583066 |
| 66 | 2.200000 | 0.407472 | 0.003230 | 0.935505 | 0.769786 |
| 67 | 2.233333 | 0.462837 | 0.002969 | 0.941671 | 0.770800 |
| 68 | 2.266667 | 0.496930 | 0.003233 | 0.936320 | 0.760659 |
| 69 | 2.300000 | 0.493490 | 0.004949 | 0.920875 | 0.751106 |
| 70 | 2.333333 | 0.381790 | 0.001969 | 0.926598 | 0.785118 |
| 71 | 2.366667 | 0.214117 | 0.001337 | 0.911975 | 0.687168 |
| 72 | 2.400000 | 0.163817 | 0.001152 | 0.873565 | 0.537719 |
| 73 | 2.433333 | 0.150079 | 0.001538 | 0.853251 | 0.486188 |
| 74 | 2.466667 | 0.089830 | 0.001563 | 0.822805 | 0.402580 |
| 75 | 2.500000 | 0.034803 | 0.002603 | 0.754967 | 0.327042 |

`jawOpen` 最大相邻变化是帧 `65→66` 的 `0.130458→0.407472`，绝对变化 `0.277014`，但上升从 `63–68` 连续展开，并在 `68–69` 附近形成短平台。`mouthSmileLeft/Right` 也在 `62–66` 连续上升。

目标窗口内 `mouthPucker` 的最大值为帧 47 的 `0.319212`。本片 `mouthPucker` 全片最大值在帧 22，为 `0.989599`。前轮统计中的 `0.8847` 来自 `cncvs_s01689_001_00031`，不属于本片段。`cheekSquintRight` 的帧 `64→65` 只是 `1.533532e-6→3.220934e-6`，变化 `1.687402e-6`，与口部动作无关。

可复查图条：

- [`1.5–2.1 s`](../../outputs/evidence/blendshape/blendshape_extraction_cs2_0043_0056_20261025/target_contact_sheet_1p5_2p1.png)
- [`2.1–2.7 s`](../../outputs/evidence/blendshape/blendshape_extraction_cs2_0043_0056_20261025/target_contact_sheet_2p1_2p7.png)
- [旧 2026-10-08 复核视频关键帧](../../outputs/evidence/blendshape/blendshape_extraction_cs2_0043_0056_20261025/review_video_keyframes.png)
- [完整与目标窗口曲线](../../outputs/evidence/blendshape/blendshape_extraction_cs2_0043_0056_20261025/mouth_curves_full_and_target.png)
- [24 个口部通道热图](../../outputs/evidence/blendshape/blendshape_extraction_cs2_0043_0056_20261025/mouth_channel_heatmap_1p5_2p7.png)

## 原始 PTS 与重采样映射

实际消费链先由
[`ClipPreprocessor._resample_video()`](../../src/data/preprocess.py:361)
把 25 FPS 源视频写成 30 FPS 中间视频，再交给
[`BlendshapeExtractor.extract_to_file()`](../../src/data/blendshape_extract.py:579)。

实现的选帧公式是：

```text
target_frames = int(83 / 25 * 30) = 99
source_index = floor(target_frame / 30 * 25)
```

注意代码注释写“最接近的帧”，实际公式是 floor。目标窗口产生 6 个重复源帧对：

```text
30 FPS 帧 48→49: 源帧 40→40
30 FPS 帧 54→55: 源帧 45→45
30 FPS 帧 60→61: 源帧 50→50
30 FPS 帧 66→67: 源帧 55→55
30 FPS 帧 72→73: 源帧 60→60
30 FPS 帧 78→79: 源帧 65→65
```

完整逐帧映射见
[`frame_mapping.csv`](../../outputs/blendshape_extraction_cs2_0043_0056_20261025/frame_mapping.csv)，
原始 25 FPS 时间线见
[`native25_source_timeline.csv`](../../outputs/blendshape_extraction_cs2_0043_0056_20261025/native25_source_timeline.csv)。

旧复核视频不是直接对齐保存数组的原始帧索引。其左栏通过
[`_SourceVideoReader.frame_at()`](../../src/inference/visualize.py:482)
使用 `round(t * 25)`，而生产提取使用 `floor(t * 25)`。目标窗口 37 帧中有 15 帧选择了不同原始帧。例如 30 FPS 帧 67 的对应数组来自源帧 55、PTS `2.20 s`；旧复核视频左栏在约 `2.233 s` 取源帧 56、PTS `2.24 s`。因此，旧复核视频适合看整体动作，不适合做逐帧口型与 Blendshape 的精确配准。

## 实际消费链核查

本次读取代码并在运行时截获真实结果，不只读取 YAML：

| 环节 | 实际行为 | 本片段证据 |
|---|---|---|
| MediaPipe 运行模式 | 主路径 `RunningMode.VIDEO`，带 `min_tracking_confidence` | 99/99 帧有效 |
| 回退运行模式 | 仅整帧失败后用 IMAGE 分块重试 | 分块救回 0，未触发 |
| 输入颜色/内存 | BGR 转 RGB，`ascontiguousarray` | 全部成功检测 |
| 黑边裁剪 | `crop_letterbox` | 裁剪命中 0 |
| 通道顺序 | 直接读取 `face_blendshapes[0]` 的 `score`，不重排 | 运行时 `category_name` 与项目 52 维常量逐项一致 |
| 时间戳 | `int(frame_idx / fps * 1000)` | 30 FPS 为 0、33、66、100 ms … |
| 多人脸 | `num_faces=1`，多人脸视为缺失 | 0 帧 |
| 缺失处理 | 默认 interpolate | 99/99 有效，输入与输出逐元素一致，填充为 no-op |
| 数值 clamp | 提取器没有 clip；直接保存 detector score | 旧数组与 raw score `max_abs=0` |
| 平滑 | 提取器没有 Savitzky–Golay；该类后处理属于推理 API，不进入真值 `.npy` | filled 与 raw 完全相同 |

## Replay 与反事实对照

闭环入口为
[`audit_replay.py`](../../outputs/blendshape_extraction_cs2_0043_0056_20261025/audit_replay.py)，按生产公式重建 30 FPS 中间视频，再调用未修改的 `BlendshapeExtractor.extract()`。运行时只包装 `_process_frame()` 和 `_read_blendshape()` 截获输入输出，不改生产代码。

| 对照 | 目标窗口结果 |
|---|---|
| 旧保存数组 vs 30 FPS VIDEO 原始检测 | 99/99 有效；逐元素完全一致，`max_abs=0`；保存数组、`raw_unfilled.npy` 与 replay filled 的 SHA-256 也同为 `b1c61fb4…46933e` |
| 两次独立 VIDEO replay | raw 与 filled 都完全一致，`max_abs=0`；filled 文件 SHA-256 相同 |
| 原生 25 FPS VIDEO 映射到 30 FPS | 83/83 有效；目标窗口全通道平均绝对差 `0.006824`，最大 `0.172721` |
| 30 FPS 同帧 IMAGE 模式 | 99/99 有效；目标窗口全通道平均绝对差 `0.039139`，最大 `0.587463` |

VIDEO、IMAGE 和原生 25 FPS VIDEO 的 `jawOpen` 都在约 `2.13–2.37 s` 上升，`mouthSmileLeft/Right` 也都在约 `2.1–2.5 s` 维持高值。IMAGE 模式保留同一趋势，但压低 `jawOpen` 峰值；其 `mouthLowerDownLeft/Right` 又显著高于 VIDEO，说明不同运行模式对这些权重不是等价观测。

历史 30 FPS 中间视频已被生产流程清理。本审计按生产算法重建了
`resampled_30fps.mp4`，其 replay 能逐元素复现旧数组。以下像素比较对应这个重建件，而不是已删除的历史中间文件。

重建中间视频中的帧 `66→67` 对应同一原始帧 55，但经有损编码后再解码，不能把这两帧视为相同输入。decoded RGB 哈希分别为
`24143085a42f668245d01c67a3d7e15bc1b4e28c2f0d2a4ed7619ec2410a5ccb`
和
`b4a0e43bb586ed5a24f141bebc699cf3c914a88a706a7ab4591680dd33ef98f6`。
两帧有 90,651/921,600 个像素不同（9.836%），平均绝对通道差 `0.125103/255`，最大差 `21/255`。因此该重建输入对中 VIDEO 的 `0.407472→0.462837` 与 IMAGE 的 `0.255060→0.269111` 都混入了 RGB 差异。

为了隔离这一混入项，进行了最小控制：在该重建视频上保留 decoded resampled 帧 `0–66` 的相同 VIDEO 前缀，把帧 67 的输入替换为帧 66 的逐字节相同 RGB，在递增时间戳 `2233 ms` 再送一次；IMAGE 模式对同一 RGB 做无状态重复。

| 控制结果 | VIDEO | IMAGE |
|---|---:|---:|
| 帧 66 `jawOpen` | 0.407472 | 0.255060 |
| 帧 67 原始 RGB `jawOpen` | 0.462837 | 0.269111 |
| 帧 67 完全相同 RGB `jawOpen` | 0.457517 | 0.255060 |
| 相同 RGB 重复的全通道最大绝对变化 | 0.071798 | 0 |

这说明 VIDEO 的变化不能完全归因于帧 66/67 的 RGB 差异：在输入 RGB 完全相同且时间戳正常递增时，其有状态/时序路径仍改变了 Blendshape。IMAGE 的重复结果逐元素相同，支持其单帧评分的确定性。该控制支持“VIDEO 时序路径有影响”，但 tracking、内部平滑、插值、姿态维护与时间戳处理仍未拆分。

控制实现与完整结果见
[`duplicate_rgb_control.py`](../../outputs/blendshape_extraction_cs2_0043_0056_20261025/duplicate_rgb_control.py)、
[`duplicate_rgb_control.json`](../../outputs/blendshape_extraction_cs2_0043_0056_20261025/duplicate_rgb_control.json)、
[`duplicate_rgb_control.csv`](../../outputs/blendshape_extraction_cs2_0043_0056_20261025/duplicate_rgb_control.csv)
和[像素差图](../../outputs/evidence/blendshape/blendshape_extraction_cs2_0043_0056_20261025/duplicate_rgb_66_67_diff.png)。

逐通道模式差异见
[`mode_channel_summary_target.csv`](../../outputs/blendshape_extraction_cs2_0043_0056_20261025/mode_channel_summary_target.csv)，
四路逐帧值见
[`mode_comparison_target.csv`](../../outputs/blendshape_extraction_cs2_0043_0056_20261025/mode_comparison_target.csv)。

## 已证实、推断与限制

已证实：

1. 目标窗口不是缺失帧插值造成的。
2. 没有提取后的 clamp 或 Savitzky–Golay 平滑；保存值就是 detector score。
3. 52 维顺序和运行时 `category_name` 一致。
4. 画面支持一段多帧的“微笑并张嘴，再回收”动作。
5. 保存数组可由当前本地资源确定性 replay 到逐元素完全一致。
6. 旧复核视频左栏与生产提取存在 25→30 FPS 取整规则差异。

推断：

1. 生产 VIDEO 模式的帧间状态会放大或改写部分口部权重幅度，尤其是 `jawOpen`；这比“预处理生成了单帧跳变”更符合现有证据。
2. 30 FPS 重复源帧经有损中间视频解码后仍有 RGB 差异，这些差异会进入检测结果；VIDEO 的有状态/时序路径又会在此之外改变输出。
3. 由于相同 decoded RGB 在 VIDEO 下仍使 `jawOpen` 从 `0.407472` 变为 `0.457517`，tracking、内部平滑或其他时间相关处理至少有一项参与，但本控制无法继续区分是哪一个。

证据限制：

1. 没有人工逐帧标注的 52 维 Blendshape 真值，也没有第二个独立面部动作模型；无法判定 MediaPipe 每个权重在语义与幅度上是否准确。
2. IMAGE 模式是反事实，不是正确性真值。它与 VIDEO 的差异只能证明运行模式和帧间状态有影响。
3. 历史运行没有保存当时完整环境与配置快照；不过当前两次数值 replay 与旧数组完全一致，降低了当前依赖与历史依赖漂移的疑虑。
4. 图片与复核视频可支持人工复看，但不能单独建立数值 ground truth。
5. 相同 RGB 控制仍保留 MediaPipe VIDEO API 与递增时间戳；它不能拆开 tracking、内部平滑、姿态插值或时间戳依赖。
6. 历史 30 FPS 中间视频已删除；RGB 哈希和像素差来自按当前生产算法重建、且能复现旧数组的中间视频。

机器可读结论、所有源和产物哈希及重复帧细节见
[`replay_summary.json`](../../outputs/blendshape_extraction_cs2_0043_0056_20261025/replay_summary.json)。

## 复现与范围

```bash
MPLCONFIGDIR=/tmp/matplotlib-cs2-0043 \
  .venv/bin/python outputs/blendshape_extraction_cs2_0043_0056_20261025/audit_replay.py

MPLCONFIGDIR=/tmp/matplotlib-cs2-0043 \
  .venv/bin/python outputs/blendshape_extraction_cs2_0043_0056_20261025/duplicate_rgb_control.py
```

本次没有修改源视频、保存数组、模型或生产代码；没有训练、下载外网资源或 commit。诊断脚本和产物只写入
`outputs/blendshape_extraction_cs2_0043_0056_20261025/`，本报告只写入
`docs/reports/blendshape-extraction-cs2-0043-0056-investigation.md`。
