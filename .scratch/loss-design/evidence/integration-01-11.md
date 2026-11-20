# 01–11 集成检查证据

日期：2026-11-01。最终代码 checkpoint `3f6e67aaacabb7071c233dd4fe883c91d1654726`，比较基线 `42c71530c548c4bdb5d06da99988ab582c07a692`。01–11 双轴独立审查及修复复核完成；测试均为本地 CPU fixture，未启用真实权重 opt-in，也未执行真实模型质量验收。

## 最终代码 checkpoint 验证

```bash
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 .venv/bin/pytest -q tests/
```

结果：**1020 passed、1 skipped、1 warning，46.86 秒**。warning 为下方同一 PyTorch 弃用提示。按下方相同的 54 文件 scoped 命令重跑：Ruff check 通过、format check 54 files already formatted、Pyright **0 errors、0 warnings**。

01–10 独立审查记录 `58f8d5b`，统一修复 `1c51441` 由 `173ab58` 合入；11 集成 `61f6918` 后，独立 Spec 复核最终候选 177 passed，Standards 无未解决建议。11-S1/S2、Standards 建议及下方三处类型错误由 `9817071` 修复，`3f6e67a` 合入。第 6 项长音频按现有 API 适用范围处理，超限明确失败；不扩展为任意长音频。

## 历史 checkpoint 61f6918（修复前，保留原结果）

## 默认离线 CPU 套件

```bash
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 .venv/bin/pytest -q tests/
```

结果：**1012 passed、1 skipped、1 warning，48.07 秒**。warning 出自 `tests/test_vq_vae.py::TestQuantizer::test_ema_update_keeps_live_tensors_stable`，为 PyTorch `torch.distributed.reduce_op` 弃用提示。

## 基线以来变更 Python 文件的静态检查

范围：`git diff --name-only --diff-filter=ACMR -z 42c71530c548c4bdb5d06da99988ab582c07a692 -- '*.py'` 列出的 54 个文件，包括测试；均使用主仓库 `.venv`。

```bash
git diff --name-only --diff-filter=ACMR -z 42c71530c548c4bdb5d06da99988ab582c07a692 -- '*.py' | xargs -0 -r .venv/bin/ruff check
git diff --name-only --diff-filter=ACMR -z 42c71530c548c4bdb5d06da99988ab582c07a692 -- '*.py' | xargs -0 -r .venv/bin/ruff format --check
git diff --name-only --diff-filter=ACMR -z 42c71530c548c4bdb5d06da99988ab582c07a692 -- '*.py' | xargs -0 -r .venv/bin/pyright
```

Ruff check 通过，format check 54 files already formatted；**Pyright 未通过：3 errors、0 warnings**。错误位于本批变更文件，但对应代码行在基线中已存在，`git diff` 未修改这些行：

- `src/data/blendshape_extract.py:79`：可选值的 `detect` 属性（基线第 73 行）。
- `tests/test_blendshape_extract.py:759`、`:799`：`OmegaConf.to_container` 返回值的字典解包类型（基线第 719、759 行）。

这是代码行来源的对照，未在独立基线 checkout 重跑 Pyright；因此不宣称已验证整个基线静态检查结果。上述历史 scoped Pyright 失败已在 `9817071` 修复，最终 checkpoint 重跑为 0 errors。

## 解释边界

本批 01–11 的实现和 fixture 检查不等于完整 loss 设计、生产配置冻结或模型准入。生产参数仍为 null；旧眨眼参照 schema 不兼容新来源指纹契约，须在后续获授权执行阶段按新 schema 重建，不能将旧资产当作已验证。12–16 仍包含候选原型、监督接入、准入与验证代码；12–19、磁盘评估、真实标定及训练均未执行。后续变更或补审发现修复后须重新执行适用检查。
