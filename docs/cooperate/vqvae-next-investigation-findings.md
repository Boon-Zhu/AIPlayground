# VQ-VAE 下一轮调查（第一批）：① 准入范围审计与 ② 实验设计

2026-10-11。执行：DeepSeek（按 [调查概述](vqvae-next-investigation-overview.md)"建议首批"与
[首批复核](vqvae-code-investigation-review.md)的范围，全程 CPU 只读审计）。
复核：用户与 Codex。修复方案未定，本文件不构成生产修改方案。

## 0. 执行范围、边界与工作区状态

**已执行**

- ① 范围审计：以用户要求（排除综艺/短剧）为依据列出准入规则，以全部 14 个
  `deferred=true` 家族为第一版隔离集合，逐项记录 category 与 defer_reason；缺分类或
  状态冲突的家族单列待核实（结果为空）。
- 生成独立准入/排除清单（保留原 split 归属，不改动 `data/full/splits.json`）：
  片段级排除清单 699 条、准入清单、家族汇总、计数与 sha256 指纹。
- 消费链入口审计：核实生产批次、训练划分、阶段 1、阶段 2 与诊断采样分别消费哪份清单，
  附文件/函数/行号定位与运行日志证据（`entry_audit.json`）。
- 对账：来源/家族/片段/时长/窗口数逐项与首批复核数字核对；补做生产漏斗、
  跨划分共享与元数据覆盖率统计。
- 诊断采样：复现固定 900/45 抽样规则，输出过滤配对清单 815/41 与来源平衡新样本组
  900/45（补入 85/4，标注 origin）。
- ② 实验设计：完成"动态损失分层分解"的完整设计（对象、三分支、指标口径、统计、
  人工复核更新与验收标准），未执行任何模型解码。

**未执行（按概述边界保留）**

- ② 的实际运行（阶段 2 教师强制/自由生成解码、分层指标）。
- 干净诊断预测器重拟合（PCA/归一化/先验/基线/CE 权重重拟合）。
- 阶段 1/2 全量干净重训；任何训练、微调、权重或缓存写入。
- 人工口型复核（原 12 段仍为"待复核"；05/06 的准入来源替代候选只列不选）。
- 温度网格、C.3/C.4 遗留受控实验（首轮未执行项，见下述排序）。

**保留与新增**

- `git status` 前后一致（附录 B），既有未提交实验文件、`src/**`、`checkpoints/**`、
  `data/**`、原 `outputs/**` 均未修改；未执行清理、提交或推送。
- 新增文件（sha256 前缀见附录 A）：
  `scripts/audit_vqvae_admission_scope.py`、`configs/training/vqvae_admission_scope.yaml`、
  `outputs/vqvae_admission_scope_round1/**`、本文件。
- 首次调试运行自动生成的 5 个 Hydra 时间戳日志目录（本批新建）已清理；
  最终运行日志统一落在 `outputs/runs/vqvae/vqvae_admission_scope_round1/hydra/`。
- 关键输入指纹：`data/full/splits.json` `a235ae2e…`、
  `family_classification.json` `d6c3eaa1…`、`dataset_manifest.json` `a6a29b27…`、
  `outputs/vqvae_round1/diagnostic_sample.json`、`outputs/vqvae_investigation_round1/B0/linear_probes.json`。
- 复现命令：

```bash
.venv/bin/python scripts/audit_vqvae_admission_scope.py training=vqvae_admission_scope \
  hydra.run.dir=outputs/runs/vqvae/vqvae_admission_scope_round1/hydra
```

运行日志落在产物目录 `hydra/`（不加 `hydra.run.dir` 时会落到仓库默认时间戳目录）。
重复运行 7 个核心清单产物 sha256 完全一致（确定性）。

---

## 1. ①A 准入规则与独立隔离集合

### 1.1 第一版准入规则（清单口径）

1. **范围依据**：用户要求排除综艺/短剧；粒度 = `data/context/cs2_video/family_classification.json`
   的家族级 `category` 与 `deferred`。
2. **隔离集合**：全部 14 个 `deferred=true` 家族整体隔离（综艺 10 + 短剧 3 +
   人工判定的不可标注影视家族 1）；不使用 `category` 单独判、也不逐片段判断。
3. **准入**：其余 47 个 cs2_video 家族 + etk / cncvs 全量；本批**只生成清单，不改划分**。
4. **待核实**：无法解析家族 id、家族缺分类、`deferred`/`category`/`review_status`
   状态冲突——本次审计结果为空（`review_pending.json`）。
5. 测试划分只审计 ID、时长与窗口等范围元数据，不读标签。

### 1.2 隔离家族逐项（含在划分中的片段数）

| 家族 | category | defer_reason | train/val/test | 来源 |
|---|---|---|---|---|
| cs2_video_0004 | short_drama | brand_multi_story | 2/0/1 | 陈翔六点半 |
| cs2_video_0041 | variety | variety | 16/8/7 | 德云社相声专场 |
| cs2_video_0042 | variety | variety | 12/5/3 | unknown |
| cs2_video_0043 | variety | variety | 42/7/14 | 《演技派》第一季 |
| cs2_video_0044 | variety | variety | 7/1/2 | 演员的品格 第一季 |
| cs2_video_0045 | variety | variety | 55/19/23 | 《超级演说家》 |
| cs2_video_0046 | variety | variety | 34/18/11 | 《超级演说家》 |
| cs2_video_0051 | variety | variety | 43/13/13 | 《我就是演员》系列 |
| cs2_video_0052 | variety | variety | 20/5/4 | 《我就是演员之巅峰对决》 |
| cs2_video_0053 | variety | variety | 35/11/14 | 《演技派》2019 |
| cs2_video_0054 | variety | variety | 116/26/42 | 综艺《演技派》2019 |
| cs2_video_0055 | film_or_tv | annotation_infeasible | 16/9/9 | 电视剧《匆匆那年》（人工判定不可标注） |
| cs2_video_0057 | short_drama | brand_multi_story | 12/4/5 | 陈翔六点半 |
| cs2_video_0059 | short_drama | brand_multi_story | 11/3/1 | 陈翔六点半 |

合计 421/129/149 个片段被隔离（与首批复核完全一致）。0055 保持隔离且**不**按
"综艺/短剧"归因，其排除原因是人工判定的标注不可行。

### 1.3 清单产物（`outputs/vqvae_admission_scope_round1/`）

| 文件 | 内容 |
|---|---|
| `admission_rules.json` | 规则与 14 家族隔离集合 |
| `admitted_clips.json` | train 22,146 / val 2,902 / test 2,884 的准入 ID 清单 |
| `excluded_clips.json` | 699 条排除明细（clip_id、family、category、defer_reason、时长、窗口） |
| `families.json` | 61 家族汇总（category/deferred/reason/各划分片段数） |
| `review_pending.json` | 待核实项（本次为空） |
| `fingerprints.json` | 输入/输出 sha256、git status 前后快照 |

---

## 2. ①B 消费链入口审计：三个阶段各自消费哪份清单

### 2.1 链路总览（静态定位 + 运行证据）

| 环节 | 入口（文件:行） | 实际消费的清单 | 是否消费分类产物 |
|---|---|---|---|
| 生产批次 | `scripts/make_preprocess_batches.py:66 collect_ids` | `data/raw` 全部 `cs2_video_*`（B4 共 2,356） | 否 |
| 训练划分 | `scripts/make_dataset_splits.py:111 scan_clips` / `:201 partition_excluded` / `:232 assign_splits` | 产物齐备性 + 时长上限 + 追加排除清单 | 否 |
| 阶段 1（VQ-VAE） | `src/training/vqvae_experiment.py:42 load_experiment_splits`、`:177 train_experiment`、`:208-209 ExperimentBlendshapeDataset(cfg, splits[...])` | `data/full/splits.json` 的 train/val | 否 |
| 阶段 2（Fusion） | `src/training/train_transformer.py:69 load_splits`、`:129 build_data`；`scripts/run_vqvae_round1.py:256 stage2_config` | `data/full/splits.json` 的 train/val（test 未读） | 否 |
| 诊断训练采样 | `scripts/investigate_vqvae.py:272 train_probe_per_source` | `splits['train']` 每来源 300（seed 42） | 否 |
| 诊断验证采样 | `src/training/vqvae_diagnostics.py:48 select_validation_clips`、`:118 diagnose` | `splits['val']` 分层抽样（round1 100/来源），评估取每来源前 15 | 否 |

### 2.2 运行证据（与清单逐数一致）

- 阶段 1（B0）：`outputs/vqvae_round1/B0/config.yaml` 记录
  `splits_file=data/full/splits.json`、`action=train`；
  `outputs/vqvae_round1/B0/train.log` 首行 `train=58499 val=7788`——按
  **BlendshapeDataset** 窗口契约复算 train/val = 58,499/7,788，逐数一致。
  隔离片段的窗口 842/58,499（1.44%）、256/7,788（3.29%）。
- 阶段 2（B0）：`outputs/vqvae_round1/B0/stage2/train_transformer.log` 首行
  `train=57822 val=7686 test=0`——按 **MultimodalDataset** 窗口契约复算
  train/val = 57,822/7,686，隔离窗口 831（1.44%）/252（3.28%），与首批复核一致。
  阶段 2 数据根 `data/vqvae_round1_codes/B0` 只有 25,598 个 clip 目录 = train+val，
  测试未进缓存；`build_test_dataset=False`。
- 诊断样本：`outputs/vqvae_investigation_round1/B0/linear_probes.json`
  （`train_clip_ids` 900、`val_clip_ids` 45）；B0/R1 两份清单逐项相同。
  本次用 seed 42 程序（`np.random.default_rng` 洗牌 + `select_validation_clips`
  分层规则）**完整复现**了两份清单，复现为清单生成脚本内置断言。

### 2.3 结论：门禁缺失的确切位置

1. 分类产物**没有任何下游消费者**：`make_preprocess_batches.py` 与
   `make_dataset_splits.py` 均不含 `family_classification` 引用（脚本内静态断言）；
   `deferred` 只停留在第 2 层上下文生成计划（哪些家族产 `context.json`）。
2. 两个训练阶段消费的是**同一份** `data/full/splits.json` 的 train/val；两阶段都
   没有家族准入步骤。整个链路上唯一的过滤是划分脚本的"时长上限 + 追加排除清单"。
3. 因此"综艺/短剧排除"要落地，必须在**划分阶段**（`make_dataset_splits.py`）
   或训练入口消费一份过滤清单；只改诊断评分范围不足以改变训练混入。
4. 阶段 1/2 的入口均允许"子集"清单（`load_splits` 只对未知 id 抛错），干净重训
   可以用**新 splits 文件 + 新产物目录**接入，无需改训练代码。

---

## 3. ①C 对账结果

### 3.1 与原始划分逐项对账（全部与首批复核一致）

| 划分 | 片段 | 排除 | 隔离占比 | 阶段 1 窗口 | 阶段 2 窗口 | 排除窗口(阶段 2) |
|---|---:|---:|---:|---:|---:|---:|
| train | 22,567 | 421 | 1.87% | 58,499 | 57,822 | 831（1.44%） |
| val | 3,031 | 129 | 4.26% | 7,788 | 7,686 | 252（3.28%） |
| test | 3,033 | 149 | 4.91% | 8,057 | 7,967 | 301 |

排除原因计数：train = variety 380 / brand_multi_story 25 / annotation_infeasible 16；
val = 113 / 7 / 9；test = 133 / 7 / 9。排除片段时长：train 25.7 min、val 7.9 min、
test 9.3 min（按 30 FPS 帧数计；其余准入）。

### 3.2 生产漏斗（新增对账）

- cs2_video：生产输入 2,356 = 进入划分 2,236 + 划分阶段显式排除 13 +
  预处理失败 107（≠ 时长排除，cs2 无超时长片段）。即概述中"2,356 条全量进入
  生产"属实，其中 725 条属于 14 个隔离家族，按计划使用空上下文生产；
  其余 1,631 条有 `context.json`。
- B4 批次 `clip_ids.json` 共 6,193 条（etk 3,837 + cs2 2,356），与
  `batches_manifest.json` 一致；证明分类产物未介入批次收集。

### 3.3 重复、遗漏与已知人物/场景跨划分

- 划分内/跨划分无重复 ID；`data/full` 目录集合与 splits ID 集合逐项相等
  （28,631），无遗漏。
- **cs2_video：61/61 家族跨划分**（沿用官方 `meta.csv mode`，按片段划分）。
  train∩val 共享家族 58 个：1,331/1,348 个训练片段（98.7%）与
  437/437 个验证片段（100%）属于两边都出现的家族；
  train∩test 59 个家族、val∩test 56 个。与 [音频上下文报告](../reports/vqvae-audio-context-round1.md)
  的"58 个共享"一致，这里是按片段补齐量化。
- etk 按录制组、cncvs 按说话人划分：0 个跨组/跨说话人共享。
- 说明：GLOSSARY.md 决议 7"同一角色/场景不跨 split"在当前 cs2_video 实现中体现为
  **逐片段 mode**；本次仍只记录，不重划、不据此挑验证样本。

### 3.4 元数据覆盖率

- 家族分类：61/61 家族有 category/deferred；2,236/2,236 个 cs2_video 片段
  都能解析到家族（含非数字家族 id `cs2_video_xjzw`）——覆盖 100%。
  etk/cncvs 不适用（第 1 层分类产物只覆盖 cs2_video）。
- 上下文覆盖：725 条隔离家族片段为已知空上下文；其余覆盖率约七成，
  与音频上下文报告口径一致，本批不重算。

### 3.5 三种证据级别的当前状态

| 级别 | 状态 |
|---|---|
| 仅过滤评分 | 已有（首批复核的 4 片段过滤敏感性 + 本次落地的 815/41 过滤配对清单） |
| 干净诊断预测器重拟合 | **未执行**；清单与设计已就绪（见 §6.1），码本/Decoder 仍含隔离片段 |
| 阶段 1/2 全量干净重训 | **未执行**；留待复核后决定（接入方式见 §2.3 第 4 条） |

---

## 4. ①D 诊断样本：固定抽样规则与两组清单

### 4.1 固定抽样规则（已复现）

- 训练探针 900 = `splits['train']` 按来源（cncvs / cs2_video / etk）排序后
  `np.random.default_rng(42)` 洗牌，各取前 300；有效码 22,583。
  代码入口 `scripts/investigate_vqvae.py:267-272`。
- 验证 45 = `outputs/vqvae_round1/diagnostic_sample.json`（`splits['val']` 按
  来源×时长分层、seed 42、100/来源）中每来源前 15；有效码 1,181。
  入口 `src/training/vqvae_diagnostics.py:48` 与
  `scripts/run_vqvae_round1.py:276 evaluate_stage2`。
- B0/R1 共享同一对清单；本次逐步复现与原清单逐项相等。

### 4.2 过滤配对清单（旧样本 ∩ 准入）

- train 815/900、val 41/45；剔除 train 85（variety 78、short_drama 4、
  film_or_tv/0055 3）与 val 4（`cs2_video_0054_0079`、`cs2_video_0045_0066`、
  `cs2_video_0054_0064`、`cs2_video_0041_0016`，全部 variety）。
- 被剔除族的训练片段数前几名：0054 26、0045 13、0051 10、0053 8、0043 8。
- 用途：与原 900/45 结果做**同批配对检查**（同一预测器、同一指标），
  属于"仅过滤评分"级别，不代表干净训练。

### 4.3 新样本组（来源平衡，另列）

- 规则：沿同一洗牌顺序**补足到每来源 300/15 的准入片段**（origin 标注
  `old_sample` / `backfill`），训练补入 85、验证补入 4（cs2_video 侧）。
- 明确约束：新样本组的任何结果**不得与旧样本结果混同**；两组报告分列。
- 位置：`diagnostic_samples.json → new_balanced`。

---

## 5. ② 实验设计：动态损失分层分解

### 5.1 问题与判读框架

先回答"真实口型变化能否被重建"，再回答"能否由输入条件预测"：
若真值码整片段解码的幅度已不足（首批：口部幅度 0.0334 → 0.0170 往返），
主要损失在**重建路径**；若往返保留幅度而阶段 2 预测/自由生成继续下降，
主要损失在**预测路径**。两层都严重时分别定位、分别给可推翻解释的最小实验。

### 5.2 对照对象（同一准入片段、同一时间范围）

主评分样本 = 41 个准入验证片段（§4.2）；新样本组（§4.3）另列。时间范围 =
每片段首窗口有效码区间 `[0, 3*valid_codes)`（与既有缓存/口径可比）。

1. `truth`：原始 Blendshape 真值。
2. `roundtrip_full`：该片段**全部缓存真值离散码**整片段解码后，裁取同一范围；
   另保留 `roundtrip_window`（只解码首窗口码）用于对齐既有数字。
3. `tf`：实际阶段 2 模型（B0/R1 `generator_best.pt`，冻结）教师强制 logits
   （`BlendshapeGenerator.forward`，真值码历史）。
4. `free`：同模型自由生成路径。冻结**原 argmax 反馈历史**（与生产
   `generate_codes` 一致；`vqvae_controls.controlled_generate` 已有公开生成
   等价性证据），逐步记录 logits，供三分支复用。

### 5.3 三分支（同一批 logits，温度固定 1）

| 分支 | 定义 | 复用函数 |
|---|---|---|
| A argmax | 码 = argmax(p) → 查码本 → 解码 | `decode_blocks`（`compare_vqvae_predictability.py:39`） |
| B soft_direct | v = p @ 码本 → Decoder 直接解码 | `decode_vectors`（`audit_vqvae_ce_decoding.py:76`） |
| C soft_nearest | 码 = 最近码(p @ 码本) → 解码 | `nearest_codes`（`vqvae_predictability.py:64`）+ `decode_blocks` |

- 教师强制与自由生成**分别**报告三分支；自由生成的三分支只改最终解码，
  不改反馈路径（软解码反馈属另一实验）。
- 温度敏感性 {1, 2, 4, 8} 作为预登记附加网格完整报告；主对照只用温度 1，
  **不按验证集挑选**。
- 边界声明：分支 B 越出 Decoder 训练分布；STE 的 Decoder 梯度在**硬码向量**处
  求值，本分解只回答前向解码质量，不能替代 §6.2 的梯度证据。

### 5.4 指标（逐片段计算，不跨片段拼接）

- MAE（口部通道与全 52 维）；中心化 MSE（逐通道去时间均值；10 Hz 3 帧池化
  版本保留以对齐既有表）。
- 时间标准差（逐通道时间 std → 通道平均）；平均绝对帧差分
  `mean(|x_t − x_{t−1}|)`——若换算"每秒导数"须 ×30 并注明，不与逐帧差分混用。
- 严格 Pearson：逐通道用一致的样本协方差/标准差口径（修正首批
  `shape_diagnostics` 中总体/样本混用导致的 (n−1)/n 偏差），再对通道取平均。
- 分频段能量：Hann 窗、逐片段整段周期图；频段固定
  `[0,2.5) / [2.5,5) / [5,10) / [10,15] Hz`；报告绝对能量与占比；短片段
  注明频率分辨率，不与长片段混排箱线。
- 分层：来源、长度桶（<1s、1–3s、3–6s、6–10s、≥10s）、口部 vs 全 52 维；
  每片段等权。主评分路径不平滑；Savitzky-Golay 只作独立附加行。

### 5.5 统计与区间

- 三分支配对差、对象间配对差：按来源分层 bootstrap 2,000 次（沿用既有口径）；
  注明未按人物/场景聚类、未校正多重比较、B0/R1 共享验证片段。
- 严格 Pearson 与频段能量为新增口径，只报逐片段均值与配对差，不外推显著性。
- 保留全部预设分支（4 对象 × 3 分支 × {tf, free}），不按验证结果选择。

### 5.6 独立诊断（不改主口径）

- 轻度去噪：固定实现（按生产平滑同参：Savitzky-Golay window 9 / polyorder 2，
  逐通道）作为**独立诊断目标**，比较其与画面一致性、频谱、重建变化；
  **不覆盖原标签**、不计入主评分。
- 量化前真实潜变量：可用于表示分析（Decoder 绕过量化的解码不是等价重建上限）。

### 5.7 人工复核更新（与 ② 同批）

- 01–04、07–12 保留；05、06 属被隔离综艺范围，替换候选（只列候选，规则与
  数值见 `review_candidates.json`）：
  - 05 角色（短片段/尾帧与长度检查）→ 首选 `cs2_video_0056_0073`（2.0s，准入），
    备选 `cs2_video_0013_0005`（4.1s）；
  - 06 角色（类别预测与连续预测差距大）→ 首选 `cs2_video_0038_0005`
    （category_gap 0.00446，最大，2.5s），备选 `cs2_video_0031_0003`（12.4s）。
- 另从每来源补 2–3 个短片段检查末尾口型与标签（候选见同文件 `extra_short`）。
- 用户仅大致检查过的视频仍按实际记录标注；未确认项保持"待复核"。
- 复核重点固定为：快速开闭口与闭唇是否与声音同步；真值尖峰是否对应可见动作；
  追踪跳变、遮挡、镜头切换、音画错配——异常写"时间 + 可见/可听证据"。

### 5.8 产物、运行环境与验收

- 新脚本 `scripts/audit_vqvae_dynamic_decomposition.py` + Hydra 配置
  `configs/training/vqvae_dynamic_decomposition.yaml` + 新目录
  `outputs/vqvae_dynamic_decomposition_round1/`；记录输入/权重指纹、命令、种子。
- 运行环境：本地 GPU、非沙箱（前向解码与自由生成），离线权重；复用冻结
  `checkpoints/vqvae_round1/{B0,R1}/vqvae_best.pt` 与
  `checkpoints/vqvae_round1/{B0,R1}/stage2/transformer/generator_best.pt`。
- 验收：每层动态变化表（截断来源/长度）；片段级证据列表；明确哪些变化像真实口型、
  哪些疑似噪声；证据不足时列出需人工补看的时间段；给出可推翻当前解释的最小实验。

### 5.9 反证与已知限制

- Decoder/码本训练仍含 421/129 个隔离片段 → 往返路径**不是**干净上限
  （必须与 §6.1 的重拟合结果联合解读）。
- 自由生成退化包含累积误差与反馈路径效应，不能全部归因于解码器或标签。
- 统计口径的改动（严格 Pearson）会让新表与首批 `shape` 字段数值不同，需并列注明。

---

## 6. 未执行项与下一步最小实验（按顺序）

### 6.1 干净诊断预测器重拟合（① 的"小规模复验"；未执行）

- 数据：815/41 过滤配对清单（或 §4.3 新样本组，另列）。
- 步骤：仅用准入训练行重拟合输入 PCA → 归一化 → 类别先验 → 训练基线 →
  float64 LBFGS 交叉熵权重（保持原容量与 α 预设）；在 41 个准入验证片段上
  重放三分支与错配对照。
- 必须注明：码本与 Decoder 仍训练于含隔离片段的数据；结果属于
  "干净诊断预测器 + 非干净解码器"，不得表述为干净模型。

### 6.2 ② 的实际运行与梯度证据

1. 运行 §5 设计，产出分层动态表与片段证据。
2. 用真实阶段 2 logits 的教师强制/自由生成三分支复核首批岭探针结论。
3. STE 梯度隔离（温度/掩码/通道平均/码本尺度探针/软向量归一化）：
   按首轮 C.4 口径只做单因素回放，不换算 AdamW 贡献。

### 6.3 其余承接项

- C.3 补零/截短/尾码替换对照；诊断预测器重放需直接使用真实模型 logits
  区分"预测无效位置"与"真值码补 0"两条路径。
- 人工复核（含 §5.7 替换与补充片段）完成后回填 `review.csv`。
- 阶段 1/2 全量干净重训：仅在 §6.1–6.2 结果复核后决定；接入方式为
  新 splits 文件 + 新产物目录，不改训练代码。

---

## 7. 复核点

1. 第一版隔离集合（14 个 deferred 家族整体隔离）是否符合用户范围口径。
2. cs2_video 跨划分沿用官方 mode 是否维持现状（本次未重划）。
3. §5.4 新指标口径（严格 Pearson、频段划分、短片段处理）是否按此固定。
4. §5.7 的替换/补充候选是否采纳（05/06 之外的短片段候选）。
5. §6.1 是否按"干净预测器 + 非干净解码器"的标注推进。

---

## 附录 A：关键文件指纹（完整见 `fingerprints.json`）

| 文件 | sha256（前 16 位） |
|---|---|
| data/full/splits.json | a235ae2e0f4b7490 |
| data/context/cs2_video/family_classification.json | d6c3eaa1a93927e0 |
| data/full/dataset_manifest.json | a6a29b275416c2f1 |
| data/raw_shards/batches_manifest.json | 62b20534c7c2a1b1 |
| data/raw_shards/B4/clip_ids.json | cf58ef59e60153ec |
| outputs/vqvae_round1/diagnostic_sample.json | 094483dff777ea7e |
| outputs/vqvae_investigation_round1/B0/linear_probes.json | 87bb84278c713e0c |
| scripts/audit_vqvae_admission_scope.py | 8743f425ab63fd4c |
| configs/training/vqvae_admission_scope.yaml | 0b6233fde5e8d03d |

核心清单产物 sha256（两次运行一致，前 16 位）：

| 产物 | sha256（前 16 位） |
|---|---|
| admitted_clips.json | 5cc217944fb699d4 |
| excluded_clips.json | 86d953ffa1bb7d94 |
| families.json | 781257cb690a90ae |
| reconciliation.json | 19a111eda53d8754 |
| diagnostic_samples.json | 71e54e6ce89a2c03 |
| exclusion_reasons.json | 70c84c8e360197bf |

## 附录 B：git status 快照（审计前后一致，仅新增本批文件）

```
## feature/training...github/feature/cloud_training
 M docs/README.md
 M docs/reports/vqvae-round1-summary.md
?? configs/training/vqvae_admission_scope.yaml   （本批新增）
?? scripts/audit_vqvae_admission_scope.py        （本批新增）
?? docs/cooperate/                               （目录整体未跟踪，含本文件）
（其余为既有未提交实验文件，未触碰）
```

未对既有文件执行清理、提交或推送；`checkpoints/`、`data/`、原有 `outputs/` 未写入。
