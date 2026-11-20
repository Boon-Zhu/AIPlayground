# 影片扩容首版实现验证

日期：2026-10-13，2026-10-14 补充人工验收结论。依据[实现计划](../../plans/film-expansion-implementation-plan.md)。A～D 有代码入口；**首批 18 条人工验收未通过，实际台词时间线存在重复、错误和未经定位的拆句，当前管线不具备生产条件。** 下文测试通过只说明所覆盖的软件行为，不能证明台词、角色或片段边界正确。

当前排查、修正范围与后续验证见[质量复核报告](film-expansion-quality-audit.md)。已保留用户填写的全部 18 条复核表；[同编号的视频和 WAV 导览](../../../outputs/film_expansion/quality_audit_20261014/README.md)仅用于重现这批问题。**暂停执行本文后半部分的旧复核导入与恢复步骤，不要求用户逐条补救管线缺陷。** 原始历史记录仍保留以供核对。

## 实现范围

- 独立 `src/data/film_expansion/`、Hydra 配置和来源模板生成；阶段运行、总编排、状态查询、复核导入、交付及显式中间清理。
- 共享 `contracts.py` 与[原始片段契约](../../standards/RawDataContract.md)，已有 context 生成及 preprocess 入口接入；历史 context 可选/字符串兼容不变，新契约允许 background/notes。
- Silero VAD ONNX、Qwen3-ASR 0.6B/可选 1.7B、VAD 未覆盖补扫、剧本局部匹配与角色名规范化、给定文本对齐；按需字幕 OCR/扩大取音/可选人声分离证据。
- 全脸检测修复、匿名几何关联、有界裁剪拆分、单人候选 ArcFace 嵌入、平均链接聚类与独立发言投票；相同角色碎片簇共用角色归属。
- 完整词/专名保护、停顿证据、超长安全拆分、人工切点校验，最终区间重算裁剪范围；context 装配、角色/场次缓存、情绪初稿与人工覆盖。
- 稳定编号、局部失效、半成品与失败隔离；实际媒体解码核验、影片前缀交付编号、修订/历史目录、发布日志及恢复。发布未完成时 preprocess 拒绝扫描。

生产依赖增加 jieba 0.42.1、silero-vad 6.x、rapidocr-onnxruntime 1.4.4，本次安装 Silero 6.2.3；未升级 Python、Torch 或已有训练环境。

## 代码与合成媒体验证

全量 pytest：796 passed、1 skipped（真实权重 opt-in 测试），46.73 秒；新增影片/契约测试 18 项。后续标注配置错误处置与复核 Markdown 导出改动再跑相关测试。

覆盖旧数据兼容、严格 context、稳定编号、缓存损坏/失效、旧复核模板拒绝、人工文本修正与自动证据隔离、重叠转写冲突、VAD 阴性覆盖、几何歧义/检测丢失/切镜断轨、裁剪冲突有界拆分、平均链接语义对照与内存预算、同发言不重复投票、短句多解、词中遮挡与停顿检查、超长安全拆分。

合成视频闭环使用真实 ffmpeg/PyAV 与替代模型，验证等待复核 → 导入 → 恢复 → 交付；重跑不新增修订，context 改变生成新修订且旧目录不在 raw 中。故意中断 raw 发布，验证 preprocess 暂停扫描、日志恢复后清单正确；损坏 context 文件后重建，未误复用坏交付。

Ruff 检查与格式通过，新模块及修改消费入口的定向 Pyright 通过。全仓 Pyright 仍有 9 项错误，位于未改动的 `blendshape_extract.py`、`preprocess_split.py` 及相关测试和 `test_text_summarize.py`；不把定向通过写成全仓类型检查通过。

## 真实代表区间

来源：`data/film_expansion/烈日灼心.mp4` 与对应拉片剧本。清单为 `data/film_expansion/manifests/lierizhuoxin_pilot.json`，区间 598～612、1198～1212、1798～1812、2398～2412 秒，共 56 秒。工作目录为 `outputs/film_expansion/lierizhuoxin_pilot/`。语音范围外扩后，视觉处理约 44.28 秒；最后一段没有确认的发言，不生成训练候选。

| 项目 | 本次记录 |
|---|---|
| VAD 优先识别 / 未覆盖补扫 | 9 / 7 个计算段 |
| 整理后的台词条目 | 18 条，3 条自动就绪、15 条待核对 |
| 视觉候选 | 91 个；22 个几何可用且获得单人嵌入 |
| ArcFace 簇 | 5 个，阈值 0.3；自动命名 0 个 |
| 真实交付 | 0 个，保留人工等待，未把待定素材写入训练 raw |
| 首次实际转写阶段 | 约 13.55 秒；另一次实际识别约 9.97 秒，均含模型加载等开销 |
| 给定文本对齐 / 匿名定位 / 首次身份嵌入聚类 | 约 6.23 / 69.04 / 22.77 秒 |
| 工作目录 | 约 139 MB，主要为整片单声道 PCM；不保存全部解码帧 |

再次恢复中，转写缓存重组约 0.44 秒，身份缓存与预览约 6.18 秒。首次模型进程峰值 RSS 约 2.8～2.9 GiB；这些旧运行记录未测 GPU 峰值。当前实现已增加阶段 GPU 分配/保留峰值、进程 RSS 峰值与工作目录大小记录；无 GPU 时明确为 null，不宣称零显存。

没有对整片吞吐、角色准确率、转写 CER/WER 或切点正确率做结论。自动命名没有足够证据：一条单人连续轨迹覆盖不同角色的发言，另一段清晰台词处于多人画面；首版未以身份或单张脸循环证明发言者。这是待人工命名/核对的结果，不是命名失败后强行分配角色。

## 实测发现与处置

1. 原片格式长度 4162.53 秒，直接整片取音的 WAV 长度约 4162.64125 秒。模型输入改为按时间轴重采样，并按请求样本数截取；14 秒区间实际输出为 14.0 秒。原片最终音轨仍经精确切片重编码，另做实际解码检查。
2. 历史实现把短补扫的重叠结果以“待定位”标记后，仍放进了实际台词列表；这不足以阻止重复和残句进入复核。2026-10-14 已修正为关联证据并补回归测试，但逐句定位与识别质量尚未解决，见质量复核报告。
3. 剧本标签“伊谷春走进来”已用既有规则规范化为“伊谷春”。短句“好”缺少可靠近邻锚点，保持待定，避免孤立高匹配分把它分到错误场次。
4. 按需 OCR 在 605.956～607.004 秒读到“伊谷春”（606.456/606.956 秒帧），原 ASR 为“李武春”。已留存 OCR 证据，未将字幕直接当作发音或安全切点真值。

## 人工复核操作（2026-10-14 补充）

**现在先编辑 text 台词复核 JSON。** 当前工作目录为 `outputs/film_expansion/lierizhuoxin_pilot/review/`。`.md` 是观看素材的导览，普通 `.json` 是填写表，`.index.json` 是程序维护的证据与版本索引。

### 1. 打开哪些文件

以下路径已于 2026-10-14 与实际产物核对。点击“填写表”后在编辑器中修改、保存 JSON；点击“观看导览”可逐条打开对应原片或人脸素材。

| 复核内容 | 观看素材 | 人工编辑的文件 | 当前内容 |
|---|---|---|---|
| 台词、说话人和场次 | [text 观看导览](../../../outputs/film_expansion/lierizhuoxin_pilot/review/text_5388cb4bfd4dbe3b1e5091a62d75bcdb7b3e4cc054ba0b4a2842ee34433e27bd.md) | [text 填写表](../../../outputs/film_expansion/lierizhuoxin_pilot/review/text_5388cb4bfd4dbe3b1e5091a62d75bcdb7b3e4cc054ba0b4a2842ee34433e27bd.json) | 18 条，其中 15 条待核对 |
| 人脸簇对应哪个角色 | [cluster 观看导览](../../../outputs/film_expansion/lierizhuoxin_pilot/review/cluster_3ec0af31fced8c91764f18b7ca0cd0c5eb482de2760fa31849e907da08578d24.md) | [cluster 填写表](../../../outputs/film_expansion/lierizhuoxin_pilot/review/cluster_3ec0af31fced8c91764f18b7ca0cd0c5eb482de2760fa31849e907da08578d24.json) | 5 个簇，均未自动命名；台词修正并恢复后再填写最新版本 |

这一轮可先从 text 导览的 `utterance_000001` 开始，听原片后在填写表中找到同名键。导览中的预填内容仅供查看，实际决定写入 JSON。保留其他条目和所有字段名，只填写字段值；JSON 中不能写注释。

目前 `cut_…json`、`clip_…json` 都是空对象，尚无切点和最终片段可复核。`naming_batch_…json`、`clip_batch_…json` 是批次抽查表；本次没有自动簇名，不需要靠批准 naming_batch 给空角色名放行。

### 2. text 填写表如何修改

例如当前填写表中的这一项为：

```json
"utterance_000002": {
  "status": "",
  "current_line": "张张所，没见人啊。",
  "character_name": "辛小丰",
  "scene_id": "12",
  "start": 598.5,
  "end": 601.6279999999999
}
```

**假设你听音、看片和对照剧本后，确认以上所有预填值都正确**，只把 `status` 改为 `"approved"` 即可；不用重填角色名或重新计算时间。这是填写方法示例，不代表该项已由程序或本报告人工确认。

| 字段 | 应如何填写 |
|---|---|
| `status` | `approved` 表示已确认该条内容；`pending` 表示暂时无法确认；`rejected` 用于确认是重复识别、没有实际发言等应排除的条目。空字符串不算人工确认 |
| `current_line` | 听到的实际台词；预填有错就修改，包括人名、漏词等。字幕/剧本可帮助核对，但不能仅为匹配剧本而改字 |
| `character_name` | 实际说这句话的角色；不一定是当前画面中的人。预填正确就保留；pending 时允许为空 |
| `scene_id` | 剧本场次编号，保留字符串形式，如 `"12"`。本次常见场次为 `12. 山城小区 白天`、`28. 警长办 白天`、`34. 山道 白天`；不确定时标 pending，不猜填 |
| `start` / `end` | 原片中的取音范围，单位秒，**不是导览小视频从零开始的播放时间**。通常保留预填值；只有漏掉句首/句尾、需重新取音等情况才调整。这里还不是最终训练片段的安全切点 |

补扫和主识别可能覆盖同一段声音。若确认某项只是另一项已完整保留台词的重复记录，可将重复项设为 rejected，保留完整的那项；不要把两份重复记录都批准。真实台词即使是配角或画外音，也可用于对话上下文，不能仅因画面不适合作训练片段就把台词整条 rejected。

这一批样本较少，可以顺手检查全部 18 条；已有 3 条“自动就绪”表示算法没有挂起该项，并不表示已有人听音确认。无法确认的条目继续 pending 即可，不必为了推进处理而猜值。

### 3. 保存 text 表，然后导入

只保存编辑器中的 JSON **不会自动生效**。从仓库根目录执行以下命令，将填写内容导入人工决定记录：

```bash
.venv/bin/python -m src.data.film_expansion pipeline=film_expansion \
  pipeline.film_expansion.action=review-import \
  pipeline.film_expansion.review_kind=text \
  pipeline.film_expansion.review_file=outputs/film_expansion/lierizhuoxin_pilot/review/text_5388cb4bfd4dbe3b1e5091a62d75bcdb7b3e4cc054ba0b4a2842ee34433e27bd.json \
  pipeline.film_expansion.manifest=data/film_expansion/manifests/lierizhuoxin_pilot.json
```

成功导入会更新程序维护的 `review/decisions.json`。后面还有待定项时，命令可能返回退出码 2；结合终端错误信息判断：没有导入异常且决定已写入，表示导入完成，只是整条管线仍在等待其他复核。

随后恢复总编排，让修正文本重新对齐并更新相关候选和人脸簇证据：

```bash
.venv/bin/python -m src.data.film_expansion pipeline=film_expansion \
  pipeline.film_expansion.manifest=data/film_expansion/manifests/lierizhuoxin_pilot.json
```

恢复包含 GPU 步骤，应在本机正常 WSL 终端运行。也可以在填完并保存后交由智能体执行导入与恢复，不需要自己操作命令。

### 4. 再处理人脸簇命名

文本修正可能使相关产物和复核版本变化，因此在上一步恢复之后，查询当前文件，使用输出中 `review_files.cluster` 对应的填写表以及同名 `.md` 导览：

```bash
.venv/bin/python -m src.data.film_expansion pipeline=film_expansion \
  pipeline.film_expansion.action=status \
  pipeline.film_expansion.manifest=data/film_expansion/manifests/lierizhuoxin_pilot.json
```

在 cluster 导览中查看同簇的候选人脸照片、原片和裁剪视频，确认这些脸是否为同一人，再填写角色名。例如，**仅假设你确认 `cluster_000003` 是伊谷春**，可将这项改为：

```json
"cluster_000003": {"status": "approved", "character_name": "伊谷春"}
```

这不是本报告对实际第三簇身份的判定。认不出时填写 `"status": "pending"`，`character_name` 可留空；发现同簇混入不同人时不要用一个名字批准整个簇，保留 pending 并记录簇编号供排查。相同人物分在两个簇中、且你已分别确认时，可以为两簇填写同一个角色名。

导入方式与 text 相同，将 `review_kind=text` 改成 `review_kind=cluster`，并将 `review_file` 换成状态输出的**最新 cluster JSON 完整路径**。导入后再次恢复总编排。

### 5. 后续还会出现哪些复核

| 文件种类 | 何时处理 | 主要填写内容 |
|---|---|---|
| `cut_<版本>.json` | 已生成具体切点疑问时 | 观看原片并听音，确认或调整原片起止秒数；程序仍会检查完整词、视觉范围和时长 |
| `clip_<版本>.json` | 已生成最终片段和 context 初稿时 | 对照原片/裁剪预览，检查发音、可见角色、插话、切点与当前情绪等，再确认、修正或舍弃 |
| `clip_batch_<版本>.json` | 后续明确采用最终片段抽查模式时 | 首轮默认全量复核，不需要填写这个表来替代逐片段确认 |

每一步都遵循“查看导览 → 填写同版本 JSON → 导入 → 恢复”。`.index.json`、`decisions.json`、阶段时间线等由程序维护。程序重新生成模板后，以状态查询中的 `review_files` 为准；旧文件仍可能留在目录中，但不能继续当作当前模板导入。

本次补充只完善复核说明，没有替用户填写决定或批准任何真实片段。整片试跑仍须在代表区间复核与修正完成后继续。
