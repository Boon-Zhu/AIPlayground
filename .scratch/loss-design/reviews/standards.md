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
