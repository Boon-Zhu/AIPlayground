# CH-SIMS v2 导入（data/raw 整理）实现计划

> 日期：2026-09-03 ｜ 对应 [datasets-survey.md](../reports/datasets-survey.md) §三 建议组合 与 [ModelConstruction.md](../architecture/ModelConstruction.md) §四 训练数据 ｜ 决策：C-1…C-9 ✅ ｜ 状态：✅ 实现完成（2026-09-03），真实运行 4403 创建 / 0 损坏，processed 清理 7 项，重跑全 skip

## 一、Context

v0.1 真实训练目标 30~50h（T-7）；当前 `data/processed` 仅有 3 个冒烟片段（~9.5s）。用户已下载 **CH-SIMS v2.0** 至 `data/ch-simsv2s/`（12GB，145 个源目录，`meta.csv` 4403 行带标注片段，实测约 5.1h），作为真实语料第一批量。CH-SIMS 片段已按句切好，无需视频切分；整理 = 将 `Raw/<video_id>/<clip_id>.mp4` + `meta.csv` 的 `text` 落为 `data/raw/<clip_id>/{video.mp4, transcript.txt}`，供既有 `ClipPreprocessor._scan_clips()` 契约直接消费。

已核实事实：

- `meta.csv` 4403 行全部有对应 mp4；无空文本/换行；另有 76 个无 meta 行的 mp4 与 1766 个 `._*` macOS 垃圾文件。
- `data/raw` 与 `data/ch-simsv2s` 同文件系统（device 2096），硬链接可行。
- `data/raw` 当前已空（用户已手动清理旧 0001~0007 与 video_0001）；`data/processed` 仍残留旧冒烟产物（0001/0002/0003/0005/0007 + `preprocess_checkpoint.json` + `preprocess_report.json`，22 文件 ~12MB）。
- `data/` 整目录被 `.gitignore` 忽略（`:36 /data/`）。

## 二、设计决策

| 编号 | 决策项 | 状态 | 选择 |
|------|--------|------|------|
| C-1 | clip_id 命名 | ✅ | **溯源复合 ID**：`cs2_{video_id}_{clip_id}`（如 `cs2_video_0001_0001`），校验仅含 `[A-Za-z0-9_]` 且全局唯一；来源可反推，`meta.csv` 保留 mode 供日后 splits_file |
| C-2 | 导入范围 | ✅ | 仅 `meta.csv` 的 4403 条；76 个无文本 mp4 跳过（管线要求 transcript 非空）；`._*` 垃圾忽略（报告计数） |
| C-3 | 落盘方式 | ✅ | **硬链接**（`os.link`）：同文件系统、秒级完成、不占额外磁盘、源保留 |
| C-4 | 旧冒烟产物 | ✅ | 脚本 allowlist 直接删除（**无备份代码**，用户已自行备份并清空 raw）；processed 的 0001~0007 目录与两个 json 由脚本清理 |
| C-5 | 实现形态 | ✅ | `src/data/ch_sims_import.py` 管线工具 + `configs/pipeline/default.yaml` 新节 + pytest，风格对齐 video_splitter（G9） |
| C-6 | 清理安全语义 | ✅ | 仅当目标根目录内容 ⊆ 该目录 allowlist 时才执行删除；否则跳过清理并 WARNING，绝不触碰未知条目（做法 B，用户 2026-09-03 确认） |
| C-7 | mp4 完整性 | ✅ | 预检阶段对**本次待处理行**并行 ffprobe：校验源 mp4 可解码、时长>0、含音轨；不合格源文件不进 `data/raw`，计入报告（用户 2026-09-03 确认） |
| C-8 | 报告与退出码 | ✅ | 报告 JSON 于 `meta_csv` 同目录（含全量 errors 明细），CLI 打印摘要 + 前 10 条错误；corrupt/failed > 0 时退出码 1，`--dry-run` 恒为 0（用户 2026-09-03 确认） |
| C-9 | 标注/附加文件 | ✅ | 不生成 context.json、meta.json 或 manifest；raw 目录仅含 video.mp4 + transcript.txt，标注唯一来源为 `meta.csv`（用户 2026-09-03 确认） |

## 三、范围

### 本次

- 新增 `src/data/ch_sims_import.py`（`ChSimsImporter` + CLI）。
- `configs/pipeline/default.yaml` 新增 `ch_sims:` 节（`meta_csv` / `raw_root` / `output_dir` / `processed_dir` / `id_prefix` / `cleanup_legacy` / `force` / `ffprobe_workers` / `ffprobe_timeout`），CLI 参数非 None 覆盖 YAML。
- 新增 `tests/test_ch_sims_import.py`。
- 真实运行一次：4403 个 clip 目录落盘，processed 旧产物清空。

### 本次不做

- 不下载/补齐无监督部分与 76 个无文本 mp4。
- 不做人脸/音轨质量过滤（preprocess 的错误隔离与报告负责）。
- 不生成 manifest 或 context.json。
- CN-CVS 等其他数据集导入（后续同类工具，`id_prefix` 参数化已预留）。
- 训练划分（沿用 meta.mode 或 T-1 随机划分，后续单独决议）。

## 四、模块设计

### 4.1 配置与 CLI

```yaml
ch_sims:
  meta_csv: "data/ch-simsv2s/meta.csv"
  raw_root: "data/ch-simsv2s/Raw"
  output_dir: "data/raw"
  processed_dir: "data/processed"
  id_prefix: "cs2"
  cleanup_legacy: true
  force: false
  ffprobe_workers: 8        # 预检并行 ffprobe 线程数
  ffprobe_timeout: 10.0     # 单条 ffprobe 超时（秒）
```

```text
python -m src.data.ch_sims_import [--cfg configs/pipeline/default.yaml]
                                  [--meta_csv ...] [--raw_root ...]
                                  [--output_dir ...] [--processed_dir ...]
                                  [--id_prefix ...]
                                  [--no-cleanup-legacy] [--force] [--dry-run]
```

### 4.2 行为

1. **预检（fail-fast）**：meta 必需列齐全且 text 非空；`(video_id, clip_id)` 无重复；源 mp4 存在且非空（缺文件报错并列出前 20 条 + 总数）；生成 ID 通过 `[A-Za-z0-9_]+` 校验；ID 无重复。ffprobe 预检只覆盖**待创建（video.mp4 缺失）或 `--force` 重建**的行；已完整且 transcript 一致的行直接 skip，重跑不再触发 ffprobe；不一致/部分产物且未 `--force` 的行直接记 error，不触发 ffprobe。
2. **清理（allowlist）**：
   - raw allowlist：`{0001…0007, video_0001}`；processed allowlist：`{0001…0007}` 目录 + `preprocess_checkpoint.json`、`preprocess_report.json`。
   - 对每个目标根目录：若存在 allowlist 之外的条目 → 跳过该根目录清理并 WARNING（不删除任何内容）；否则删除 allowlist 中实际存在的条目（C-6）。
3. **导入**：逐条 `os.link(源 mp4, {output_dir}/{clip_id}/video.mp4)` + 写 `transcript.txt`（`text.strip()`，UTF-8 无 BOM、不追加换行，与 video_splitter 产物一致）；`._*` 与无 meta mp4 仅计数不处理。
   - 单条导入失败（mkdir/写文件/link 任一异常）时清理该条新建的部分产物并记入 errors（对齐 video_splitter Q4 失败清理）；不中断整批。
   - ffprobe 不合格（不可解码/时长=0/无声轨）的源文件：不建目录、不 link，计入 `corrupt_skipped` 与明细；重跑会重查仍缺失的源。
4. **幂等**：目标 video.mp4 存在且 transcript 内容一致 → skip；不一致/部分产物且未 `--force` → 记入 errors 继续；`--force` 重建。
5. **dry-run**：预检（含 ffprobe，只读）+ 清理/导入为“将执行”清单打印到终端；不写任何文件、不改任何目录，退出码 0。
6. **报告**：`<meta_csv 同目录>/import_report.json`（如 `data/ch-simsv2s/import_report.json`），字段含 `total_rows / created / skipped / failed / corrupt_skipped / junk_ignored / unannotated_ignored / cleaned / errors`。`errors` 为 corrupt 与 failed 的合并明细，每条 `{clip_id, source, reason}`（reason 以 `corrupt:` 或异常消息区分）；CLI 打印摘要 + 最多前 10 条明细；退出码 0（无 corrupt/failed）或 1。

## 五、测试计划

`tests/test_ch_sims_import.py`（tmp_path 构造迷你 Raw + meta.csv）：

- 产物：目录/video.mp4/transcript.txt 内容正确；inode 与源一致。
- `._*` 与无 meta mp4 被跳过并计数。
- 二次运行全 skip；`--force` 重建；transcript 不一致未 force → error 记录。
- 预检：meta 行源文件缺失 fail-fast；ID 冲突检测；ffprobe 失败（mock 不可解码/无声轨）→ 该行 `corrupt_skipped`、不建目录；已完成行重跑不再触发 ffprobe。
- 清理：根目录仅含 allowlist 条目 → 删除；含未知条目 → 跳过清理且零删除。
- `--dry-run` 零变更；报告计数与退出码。

代码走 `ruff check` + `ruff format` + `pyright`；全量 `pytest tests/ -v` 无回归。

## 六、验收标准

- 真实运行后 `data/raw` 下 clip 目录数 = 4403 − corrupt_skipped（报告 corrupt=0 时恰好 4403），抽查 `cs2_video_0001_0001/{video.mp4, transcript.txt}` 与 meta 一致、inode 相同。
- `data/processed` 中旧 0001~0007 目录与两个 json 已清空。
- CLI 打印汇总且退出码 0；重跑全 skip。

## 七、决议记录（grilling）

| 日期 | 决议 | 记录 |
|------|------|------|
| 2026-09-03 | C-1…C-9 确认 | C-9 定稿：raw 仅含最小文件，标注唯一来源 meta.csv；见 §二 |
| 2026-09-03 | 实现 | `src/data/ch_sims_import.py` + `configs/pipeline` 的 `ch_sims` 节 + 13 项测试（总计 250）；真实运行见 §六 |

> 2026-09-03：C-1 已记为 ADR 0005（见 [docs/architecture/ADR.md](../architecture/ADR.md)）。

## 八、收尾文档同步

实现完成后更新 `.codex/rules/implementation-status.md` 与 `.claude/rules/implementation-status.md`（新文件与测试计数）。
