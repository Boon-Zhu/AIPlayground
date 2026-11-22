# ASR 单块长度与 Windows 共享 GPU 内存对照

日期：2026-10-14。承接[整片 ASR 实验](film-asr-full-probe.md)，按用户要求测试 10 分钟及更短单块，并读取 Windows 共享 GPU 内存；不改 LLM、剧本用法或生产配置。

**结论：重复生成在未观察到明显新增共享占用时仍能复现。** 10 分钟块出现重复；降到 3 分钟后，有的区间正常结束，有的区间仍持续循环。不能把此前整片失败简单归因于共享 GPU 内存增长，也不能仅用时长保证识别正常。

## 测量口径

- 同一个本地 Qwen3-ASR 0.6B，CUDA/bf16/SDPA、batch=1、Chinese、seed=42；仍读取同一份 16kHz 单声道原音轨，没有字幕/剧本/LLM 提示，也没有人声分离。
- 每个窗口单独启动进程；原音轨按采样点取窗口，未经过生产 VAD 或台词切分。3 分钟与 10 分钟都以单个计算块送入模型，没有再拆成 30 秒。
- Windows 通过 `Win32_PerfFormattedData_GPUPerformanceCounters_GPUAdapterMemory` 读取每个适配器的 DedicatedUsage、SharedUsage；保留所有适配器原始值，按 CUDA 加载前后专用占用的增量识别本轮活动适配器 `luid_0x00000000_0x000141CA_phys_0`，没有把其他适配器的共享占用加进来。
- 本文专用峰值为 **Windows 适配器系统级计数**，不是 PyTorch 的 allocated/reserved。共享增量以**模型加载及 14 秒短预热后、正式推理前**为基线；共享绝对值本来就非零。Windows 的共享 GPU 内存来自系统内存，不能用是否 CUDA OOM 代替这个指标。[Microsoft 的计数说明](https://devblogs.microsoft.com/directx/gpus-in-the-task-manager/)
- 后台采样目标间隔 1 秒，每次 CIM 查询本身约 0.3～0.7 秒，实际采样间隔更长；生成返回时额外同步采样。保留查询耗时和时间坐标。本结论是未观察到持续/明显新增共享占用，不声称排除所有瞬时分页或其他程序影响。

模型加载和短预热阶段通常会增加约 82 MiB 共享占用；最终无保护复测该阶段约增加 100 MiB。表中“共享增量 0”仅表示较长输入正式推理时没有继续超过预热基线，不表示模型使用的共享内存绝对为零。首次 20 分钟实验没有 Windows 侧历史计数，无法事后定量比较用户当时观察到的上涨。

## 实测结果

完整数据与原始记录：[实验导览](../../../outputs/film_asr_memory_probe/README.md)、[summary.json](../../../outputs/film_asr_memory_probe/summary.json)、[内存对照图](../../../outputs/evidence/film_expansion/film_asr_memory_probe/memory_comparison.png)。

| 原片窗口（秒） | 块长 | Windows 专用峰值 GiB | 推理新增共享 MiB | 结果 |
|---|---|---:|---:|---|
| 0～600 | 10 分钟 | 9.65 | 0.00 | 连续“啊”，触发重复保护，没有 EOS |
| 0～300 | 5 分钟 | 6.65 | 37.82 | 循环“父、”，生成到 16384 上限，没有 EOS |
| 0～180 | 3 分钟 | 5.10 | 0.00 | 自然 EOS，输出 59 字 |
| 575～1175 | 10 分钟 | 9.66 | 0.00 | 循环“啊！”，触发重复保护，没有 EOS |
| 575～755 | 3 分钟 | 5.07 | 0.00 | 自然 EOS，输出 251 字 |
| 1175～1355 | 3 分钟 | 5.07 | 0.00 | 循环“快点！”，触发重复保护，没有 EOS |
| 1775～1955 | 3 分钟 | 5.07 | 0.00 | 自然 EOS，输出 186 字 |
| 1175～1355，关闭保护复测 | 3 分钟 | 5.07 | 0.00 | 生成到 2048 上限，664 次“快点！”，没有 EOS |

以第一个 10 分钟实验为例，共享占用从正式推理前约 344.21 MiB 到推理峰值仍约 344.21 MiB。无保护的关键 3 分钟复测中，正式推理前和推理峰值均约 332.00 MiB，采到 29 个推理/生成结束阶段样本；其专用占用距离 12 GiB 容量仍有明显余量，没有 CUDA OOM。

这轮没有找到“10 分钟以内必定稳定”的统一长度。3 分钟在多个区间可以自然结束，但同长度不同位置仍能失败；自然 EOS 只说明生成正常结束，并不证明没有漏句或错字。575～755 秒的输出中，人名仍为“李武春”，未解决用户已确认的“伊谷春”识别错误。

## 重复保护与关键无保护复测

诊断保护只截停已发生的重复，不添加 repetition_penalty，不改模型预测分布。除无保护复测外，输出上限仍为 16384。先使用连续单个生成单位保护，再扩展到多单位周期，以避免再次空转几分钟。

5 分钟片头块的“父、”属于多单位周期，最初单单位保护没有捕获，因此保留了完整生成到上限的证据，耗时约 359.88 秒；SDK 清理后只剩 47 字。被提前截停的 10 分钟块耗时约 3～5 秒，并不是完成有效转写，不能拿来与完整输出比较吞吐。

首个多单位保护版本在 575～1175 秒实验中保存了 52 次连续“啊！”（104 个新生成单位），周期跨度取整导致早于配置的 128 最短跨度停止。随后已修正为仅查看新生成内容、重复跨度至少 128，再运行三个有对话的 3 分钟窗口；用直接检查验证不足跨度不停止、单单位与含标点周期能被识别。上述修正不改变已保存原始字符串确实重复的事实，但不将早期停止时间当性能结论。

为排除保护本身导致 1175～1355 秒窗口未完成，又单独关闭保护、把输出上限设为 2048 复测：

- 原始输出长 2067 字符，包含 **664 次“快点！”**；没有 EOS，达到 2048 输出上限。
- 原始字符串与带保护版本的输出前缀完全一致，循环在保护介入之前已经出现。
- 耗时约 **38.30 秒**；Windows 专用峰值约 5.07 GiB，推理共享增量为 0。

因此，至少这个明确失败样本无需明显新增共享占用即可复现。这里仍未确定循环的内部原因，没有把结论扩展为显存完全无关、所有长音频失败，或所有模型均有相同问题。

## 复现与产物

新增配置 `configs/pipeline/film_asr_memory_probe.yaml`；只读监测脚本为 `scripts/experiments/film_expansion/probe_windows_gpu_memory.py`，转写仍复用整片实验脚本。每个结果目录保存实际 config.yaml、原始/SDK 处理后文本、EOS/生成停止证据、PyTorch 峰值、Windows 原始采样和适配器汇总。保存原始输出很重要，因为 SDK 去重会隐藏失控循环。

```bash
# 均需在沙箱外访问 GPU 和 Windows 计数器；每条命令独立进程。
.venv/bin/python -m scripts.experiments.film_expansion.probe_film_asr_full \
  --config-name film_asr_memory_probe window_duration=600

.venv/bin/python -m scripts.experiments.film_expansion.probe_film_asr_full \
  --config-name film_asr_memory_probe window_start=575 window_duration=180 \
  +repeat_pattern_max_units=32

# 不使用重复保护的关键复测。
.venv/bin/python -m scripts.experiments.film_expansion.probe_film_asr_full \
  --config-name film_asr_memory_probe window_start=1175 window_duration=180 \
  repeat_stop_count=0 max_new_tokens=2048 \
  output_dir=outputs/film_asr_memory_probe/small/window_1175_180_no_guard
```

实验中的保护迭代只影响停止和记录时机；已保存的各目录 config.yaml 和 progress.json 表示当次实际设置与结果，不将缓存重放当作新推理。Ruff lint/format 和定向 Pyright 通过；实际运行 8 次窗口实验，Windows 采样均无查询错误。未升级依赖、修改权重、切换 ASR 模型或变更生产算法。

按照用户“在不明显触发共享内存的长度下仍出现问题，再考虑其他方案”的顺序，本轮已取得该条件下的失败证据；后续应据此讨论下一种 ASR 处理方案，不继续仅靠时长尝试推定可靠性。
