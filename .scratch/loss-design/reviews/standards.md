# Standards 审查：loss-design 01–10

- 固定基线：`42c71530c548c4bdb5d06da99988ab582c07a692`；固定 target：`2e90b4238823b85ed8b83361bab57aa13407ab61`。
- 比较：`git diff 42c71530c548c4bdb5d06da99988ab582c07a692...2e90b42`，提交范围为同基线 `..2e90b42`。01–10 为本次实现范围；11 等待增量，12–19 不作为缺失。
- 来源：`AGENTS.md`、`GLOSSARY.md`、`docs/standards/CodeStandards.md`、`.codex/rules/development-commands.md`、`project-structure.md`、`implementation-status.md`、`docs/plans/loss-design-spec.md` 和 01–10 issue；仓库搜索未发现额外 CONTRIBUTING/CODING_STANDARDS。按要求不读取其他审查报告、不运行子代理。
- 结论：未确认非工具覆盖的硬性规范违规；以下 3 项是 Fowler baseline 的判断建议，不是现有功能失败或阻塞项。当前模型准入状态及尚未标定的生产参数不作为问题。

## 判断建议

1. **可能的 Duplicated Code：训练与验证的 loss 调用同步风险。** `src/training/train_vqvae.py:502` 和 `src/training/train_vqvae.py:689` 都直接展开 `vqvae_loss` 的证据掩码、跨度配置、活动权重和锚点参数；后者额外传入 `activity_statistics_out`。复现方式：并排查看两个调用，均包含 `change_objective=change_supervision.objective` 到 `anchor_start_frames=batch["start_frame"]` 的同一组绑定。触发场景是以后新增或修改某个监督参数时只更新一个调用，训练与验证就可能消费不同配置，影响 loss 比较；目前未证明存在这种不一致。建议抽取共同参数构造，仅保留验证统计这一差异。依据是审查 skill 中的启发式“Duplicated Code: the same logic shape appears in more than one hunk or file”，并非仓库硬性规则。

2. **可能的 Duplicated Code：两阶段眨眼参照映射重复。** `src/data/dataset.py:372` 和 `src/data/dataset.py:849` 都以 `source is None` 返回 `unknown_blink_window_reference(...)`，否则向 `build_blink_window_reference` 传源参照、相应 evidence statuses 和窗口坐标；`src/data/dataset.py:351` 与 `:669` 也分别处理同样的 sidecar 缺失和 required 分支。复现方式：对照两类 Dataset 的这四个方法；当缺失参照处理或窗口证据契约调整时需同步修改两处，遗漏会让阶段 1 和阶段 2 处理不同。现有分支未证实行为不同。可在不合并不同数据加载职责的前提下，把共同的参照加载和映射策略集中为小函数；这是同一 Duplicated Code 启发式，不是硬性违规。

3. **可能的 Duplicated Code：冻结指纹的相同实现多点维护。** `src/data/text_provenance.py:14`、`src/training/context_admission.py:79` 和 `src/training/loss_scale_calibration.py:808` 分别使用 `ensure_ascii=False, sort_keys=True, separators=(",", ":")` 计算 canonical JSON SHA256；三个文件在 `:34`、`:71`、`:800` 还分别实现相同的分块文件 SHA256，`scripts/verify_inference.py:370` 也有同形文件 SHA256。复现方式：比较这些函数源码；将来修订共享摘要编码或文件读取策略时若只修改部分实现，资产生成与验证可能发生不兼容。当前计算一致，不是已发生的指纹错误。建议将相同字节契约集中，明确版本语义并保留现有摘要兼容；这是同一 Duplicated Code 启发式。

## 检查边界

对用户给出的 12 项 Fowler baseline 均作启发式筛查；除上述重复点外，未形成满足具体位置、触发与影响要求的其他可报告发现。未将行数或复杂度本身当作问题；未报告 Ruff/格式或其他工具已覆盖的事项。`git diff --check` 通过；本次未运行真实训练、标定或模型验收，也未为上述静态建议执行额外测试。审查结果限于固定 target，待用户提供 11 的固定 target 后继续增量审查。

## 修复候选定向复核（01–10）

复核对象是 `/tmp/loss-design-worktrees/review-fixes` 的未提交改动，worktree HEAD 为 `58f8d5b1afcb66644aa9be201e10d815bb84e0f1`，相对初审 target 仅多一个文档提交。复核时已包括未跟踪的 `src/data/fingerprints.py`；已跟踪 diff 的 SHA256 为 `bc4867294f1f63bcf1915d89c918ffc9adad1fd5f7e56e155ad3cf679ccc8398`，该新文件 SHA256 为 `1b758cc61352f8a53cca8a7469d50ead2f626a3d137a94d80ab98a75f94c9753`。以下行号指该候选 worktree，而非主 repo 当前代码。原审发现保留在上文。

1. **训练/验证参数重复：已解决。** `src/training/train_vqvae.py:482` 将原有绑定集中在 `_stage1_batch_loss`；训练 `:568` 和验证 `:738` 调用相同 helper，验证通过 `activity_batch` 保留原有统计输出。静态对照原两处参数，未发现抽取时漏传项。
2. **眨眼参照加载和映射重复：已解决。** `src/data/dataset.py:56`、`:78` 分别集中可选加载与窗口映射；阶段 1 的 `:401`、`:419` 和阶段 2 的 `:703`、`:884` 都调用对应 helper，保留各自 clip ID 与证据来源。
3. **原列出的文件和 canonical JSON 指纹重复：已解决，但新增一处同类建议。** `src/data/fingerprints.py:11`、`:20` 提供共享实现，原列出的文本 provenance、Context 准入、标定和验收入口已接入；canonical JSON 的排序、非 ASCII、紧凑分隔和 UTF-8 设置保持原字节形式。该文件目前仍为未跟踪文件，交付时需确保与其引用一起纳入版本控制，否则相关模块无法导入。

**新增判断建议，非硬性违规：可能的 Duplicated Code。** `src/data/blink_references.py:434`、`:437` 在写 sidecar 时以 `hashlib.sha256(path.read_bytes()).hexdigest()` 计算文件摘要，`:481`、`:487` 在读取时重复同样的文件摘要；`src/data/fingerprints.py:11` 已提供同结果的分块文件摘要。复现方式是比较上述四处和共享 helper：新增眨眼资产读写时会走这四处。将来若统一修改文件指纹计算或 I/O 策略，此处仍需同步，而且 `read_bytes()` 会暂存完整文件；未证明当前摘要不一致或发生内存故障。可复用共享 `file_sha256`，不应把序列内容指纹与文件字节指纹混为一谈。依据仍是审查 skill 的 Duplicated Code 启发式，并非阻塞。

**硬性规范风险：**就本次候选变更及上述抽取，未确认新增非工具覆盖的硬性规范违规；未对其他轴的规格正确性给结论。自行执行的只读检查包括候选 diff 和 `git diff --check`；候选证据记录报告 213 项 CPU fixture 测试通过以及作用范围内 Ruff、format --check、Pyright 通过，均为报告转述，本审查未自行复跑。未进行真实训练、标定或真实质量验收；11 仍等待单独增量复核。

## 最终固定 target 增量审查（01–11）

最终 target：`61f6918d3b55a1649e6c32e28fa9771896abcbac`。以 `git diff 173ab58...61f6918d3b55a1649e6c32e28fa9771896abcbac` 审查 11 增量及其对 `scripts/verify_inference.py`、`src/inference/quality_evaluation.py` 的公共影响，并对照 `2e90b42...61f6918` 核对前述修复落地。此节引用的行号均为最终 target。未读取其他轴报告。

前次候选的四处眨眼 sidecar 文件 SHA256 重复已解决：`src/data/blink_references.py:434`、`:437`、`:479`、`:482` 均调用 `src/data/fingerprints.py:11` 的 `file_sha256`；该共享模块已纳入最终提交。最初三项建议的共享训练/验证 loss、两阶段眨眼参照加载与映射、既有 canonical JSON 和文件指纹函数均仍在最终 target 中。

### 新增判断建议：准入模块再次实现文件 SHA256

**可能的 Duplicated Code，非硬性违规。** `src/inference/vqvae_admission.py:38` 的 `_sha` 用 `hashlib.sha256(path.read_bytes()).hexdigest()` 计算文件摘要，与 `src/data/fingerprints.py:11` 的共享 `file_sha256` 计算相同文件字节 SHA256，却未复用。复现方式：检查 `run_admission` 中对 `:378` checkpoint、`:428` GT 等资产的 `_asset` 检查以及 `:388`、`:564`–`:582` 的指纹记录，均走该新函数；同一准入 CLI 的根清单检查 `scripts/verify_inference.py:1257` 则通过共享 helper。今后若统一调整文件指纹 I/O 策略，这里仍需单独修改；此外 `read_bytes()` 将整个 checkpoint 或 GT 文件载入内存，而共享 helper 逐块读取。当前没有证据表明摘要结果错误或已经出现内存故障。

**具体建议：**在 `src/inference/vqvae_admission.py` 导入 `file_sha256`，用它替换 `_sha` 的调用并删除 `_sha` 及不再使用的 `hashlib`；保留原始文件字节摘要语义，必要时用现有高层资产绑定 fixture 验证摘要一致。Fowler Duplicated Code 属启发式建议，不要求为此扩大重构范围。

### 最终 Standards 结论

本轴未确认非工具覆盖的硬性规范违规；最终 target 尚有上述 1 项非阻塞维护建议。针对 11 的公开入口、配置与共享调用、领域命名及 12 项 Fowler baseline 进行了定向检查，未形成其他达到具体触发和影响要求的发现。`git diff --check` 对两段比较均通过。11 交付证据报告 124 项合成 CPU 测试及 scoped Ruff、format、Pyright 通过；这是交付记录转述，本轮未自行复跑测试。生产协议未标定、真实模型未准入均不作为代码失败；不涉及 12–19 是否实施。

## 最后一轮修复候选复核（Standards）

复核对象为 `/tmp/loss-design-worktrees/review-fixes` 中以 `61f6918d3b55a1649e6c32e28fa9771896abcbac` 为 HEAD 的未提交 diff；复核时 `git diff --binary` 的 SHA256 为 `84c5d69de64097e58f6d76af9996aaed4681548227a0c01342bb93701c2657c7`，无未跟踪文件。本节行号对应该候选快照；以上各节保留历史快照和原判断。

- **11 的文件摘要重复建议已解决。** `src/inference/vqvae_admission.py:26` 导入共享 `file_sha256`，`:44`、`:430`、`:475`–`:483`、`:611`–`:629` 等资产检查和报告指纹均使用该函数；原 `_sha` 与 `hashlib` 导入已删除。共享函数仍按原始文件字节计算 SHA256，且分块读取。
- **三处类型收窄未发现新增硬性规范风险。** `src/data/blendshape_extract.py:79` 将延迟创建的 landmarker 取局部变量并检查非空后调用 `detect`；若工厂异常返回 `None` 则明确报错。`tests/test_blendshape_extract.py:757`、`:799` 在测试配置解包前检查 `OmegaConf.to_container` 返回字典。上述检查不引入新的可调生产参数。
- 对同一候选 diff 中其余 11 相关改动作了 Standards 范围的定向核查，未确认新增非工具覆盖硬性规范违规，也未形成新的可操作异味发现。11-S1/S2 的规格正确性不属于本轴的复核结论。

**Standards 最新结论：**针对候选快照，之前记录的重复代码建议均已处理，未确认遗留硬性规范违规或新的非阻塞建议；候选尚未提交，结论不自动适用于其他快照。`git diff --check` 自行只读检查通过。候选证据报告 177 项合成 CPU 测试通过，以及 54 个文件 Ruff、format --check、Pyright 通过；本次未自行复跑这些检查。未运行真实训练、标定或质量验收。
