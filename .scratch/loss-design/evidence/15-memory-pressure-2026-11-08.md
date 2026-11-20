# ticket 15：内存压力与磁盘满负载排查

观测时间：2026-11-08 15:31–15:35 CST。用户已在外部暂停系统进程，明确要求只排查、不开始训练。本轮未恢复训练、未删除文件、未修改运行参数或 swap。主 agent 此前 SIGSTOP 调用因自动审批超时未执行；此处暂停状态来自用户外部操作并经只读核验。

## 已确认的状态

- ticket15 主 PID 17753 与四个 worker（62203–62206）均为 `T (stopped)`。
- 最新日志 13:41:35，step 10490，total loss 0.2279；第 6 轮未完成验证。完整 checkpoint 为 epoch4/5，best 为 epoch5；该轮验证 loss 0.2375、加权 commitment 0.0180。没有据此宣称整个新训练已经排除后期数值失稳。
- 主机内存总量 16073376 KiB（15.33 GiB），可用约 807460 KiB（0.77 GiB）。
- 现有 swap 总量已增为 8 GiB：原 `/dev/sdc` 4 GiB 中约 3.99 GiB 已用；外部新增 `/var/tmp/wsl-recovery-20261108.swap` 4 GiB 中约 0.61 GiB 已用。本轮没有创建或调整它。
- 暂停后 PSI full avg10=0，avg60 从 0.69% 降至 0.15%；3 秒 `/proc/vmstat` 差分：pswpin/pswpout/pgmajfault/pgscan_kswapd/pgscan_direct 均为 0。这只证明采样窗口平静，不代表恢复训练安全。

## 占用归属

| 项目 | 已观测规模 | 说明 |
|---|---:|---|
| `/tmp/pytest-of-boon_zhu/pytest-4` | 约 3.6 GiB | `.pt` 逻辑大小 3705289742 字节；大文件时间集中在 12:01:53–12:01:56 |
| `/tmp/pytest-of-boon_zhu/pytest-5` | 约 2.7 GiB | `.pt` 逻辑大小 2779618002 字节；大文件时间集中在 12:05:09–12:05:12 |
| `/tmp` 合计 | 约 6.2 GiB | tmpfs 内存盘，最大 7.7 GiB；不是普通磁盘临时目录 |
| 训练主进程及 4 workers | PSS 约 4.78 GiB + SwapPss 约 1.35 GiB | 按共享比例分摊，不相加 RSS/VmSwap，避免重复计算 fork 共享页 |
| VS Code extension host、fileWatcher、Pylance | PSS 约 3.71 GiB + SwapPss 约 0.73 GiB | 附加常驻负载；本轮未操作这些进程 |
| `/dev/shm` | 0 已用 | 不是所见 4.42 GiB Shmem 的主要文件挂载来源 |

`/tmp` 大文件是 `test_compact_transformer_run_*`、`test_compact_resume_*`、`test_synthetic_run_produces_*` 等测试产生的 checkpoint/best 文件，单个约 84 MiB。不是 ticket15 的正式 checkpoint 目录。不能将 tmpfs 总占用和 Shmem/Cached 再相加：它们有重叠。

## 时间关联与结论边界

- 11:59:54 完成 epoch5；此前约 9 分钟/轮，swap 约 716 MiB。
- 12:02 左右第一组大型 pytest 临时文件形成，12:03:34 swap 已涨到 3.1 GiB；12:05 左右第二组文件形成，12:05:09 原 4 GiB swap 全满。
- 12:11:26 memory PSI full avg60 达 54.11%，训练 10 step 间隔从约 3 秒变为数分钟。随后持续严重阻塞。
- 结合文件占用、时间戳、资源告警，**大型测试检查点写入 tmpfs 是目前证据最强的资源压力触发因素**。训练与编辑器已有较大常驻占用，使系统余量不足；最终发生持续回收/换页，与用户观察的磁盘活动接近 100% 一致。
- 未取得事发期间完整 Windows 磁盘 I/O 轨迹，不能声称逐字节归属。没有足够证据把问题归因于新 loss、GPU 显存或训练内存泄漏，也不能仅凭该次快照完全排除缓慢增长。
- `BlendshapeDataset._get_file` 使用无界 `_file_cache`，四 workers 有约 0.56–0.58 GiB 私有脏页/worker；这是值得后续评估的内存优化点，不应凭静态代码断言它是本次唯一根因。

## 防护缺口与建议（尚未实施）

之前因 `/tmp` 满而补跑时，只对那次命令指定 `--basetemp=outputs/...`，并清掉当次临时目录；没有将项目测试的默认临时目录固定到磁盘。后续测试仍可重新写满 tmpfs。当前仓库未找到 pytest 的 basetemp/临时保留配置；开发命令仍是直接 `pytest tests/ -v`。

建议先统一测试临时目录到磁盘上的独立忽略路径，并为并发测试分配不同目录；确认不被进程使用后再处理现有约 6.2 GiB pytest 临时材料。随后评估训练 workers/cache 的内存预算和编辑器额外占用，再考虑恢复。不能仅靠新增 swap 或暂时暂停宣称根因已经修好。

监控子代理此前持续落盘告警，但宿主查询的自动审批多次超时，最终子代理因 workspace routing discovery timeout 退出；不声称它仍在运行，也不能保证消息唤醒结束的主 agent 回合。

## 用户授权的迁移与默认目录修复

后续用户明确要求先迁移 pytest 临时文件以降低内存压力，再统一测试临时目录，训练不恢复。现已完成：

- `/tmp/pytest-of-boon_zhu` 迁至 `outputs/pytest-temp-migration-20261108/tmp-archive/`；工作区根遗留 `pytest-of-boon_zhu` 迁至同处 `workspace-archive/`。
- 共 8601 个普通文件、6562381542 字节；逐文件流式复制、落盘、SHA-256 复核后才移除原件，耗时约 70 秒。内部绝对符号链接同步指向归档，清单 `manifest.jsonl`。归档与日后 pytest 的自动清理目录分离。
- `/tmp` 从约 6.2 GiB 降至约 1.8 MiB；迁移后可用内存一度回升至约 4.5 GiB，swap 占用降至约 2.4 GiB。详细最终采样见归档目录 `after.json`；未主动 swapoff，也未修改外部恢复 swap。
- 新根级 `conftest.py` 默认令 pytest fixture 使用 `outputs/pytest-tmp/`；通过 pytest 的既有临时根环境入口保留编号目录、并发锁、默认保留策略。显式 `--basetemp` 仍优先，但必须使用独立磁盘测试目录。
- 两个并行的真实 pytest 最小探针均通过，分配不同磁盘子目录；显式 basetemp 探针也通过。每个探针验证目录与项目同一文件系统且不同于 `/tmp`，不导入模型、不运行训练。Ruff、格式和 Pyright 通过；未重跑会生成大检查点的全量测试。
- 开发命令文档已更新；训练进程保持暂停，未提交 Git。
