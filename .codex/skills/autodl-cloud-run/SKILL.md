---
name: autodl-cloud-run
description: 在 AutoDL 实例上执行实际操作时使用——验环境、准备并上传数据、跑训练或推理、看资源与进度、收尾（取回产物 / 保存镜像 / 关机或释放）。当用户给出 `ssh -p 端口 root@connect.区域.seetacloud.com` 形式的地址，或说要"在云端 / 服务器上跑"时适用；只在本地讨论云端方案、不碰实例时不必使用。
metadata:
  verified-env: AutoDL RTX 4090 24G / 驱动 580.76.05 / 本地 WSL2 Ubuntu
  verified-date: 2026-10-03（四阶段全量训练）
---

# AutoDL 云端跑批

云端跑批的代价集中在两处：**实例生命周期**（计费、镜像、关机还是释放）与**不在 git 里的内容**（数据盘产物、模型权重、缓存）。
本 skill 只记这两处的稳定做法；版本、速度、费用、包名等实测事实见
[.codex/rules/development-environment.md](../../rules/development-environment.md) 的「AutoDL 云端实例」一节。

## 0. 开工前问清三件事

1. **ssh 命令**（端口 + host），以及是否已配免密（控制台「容器实例 → 设置密钥登录」里粘本机公钥）；
2. **容量与计费**：数据盘多大、这次预计需要多少空间（数据盘要在租用时选可扩容主机，且**关机也计费**）；
3. **这次的交付**：跑什么、哪些产物要带回本地、跑完是关机保留还是直接释放。

## 1. 连接与验环境

```bash
ssh -o BatchMode=yes -o StrictHostKeyChecking=accept-new -p 端口 root@<host> "<命令>"
```

首连要接受 host key；VS Code Remote-SSH 走 Windows 侧 known_hosts，首次会弹指纹确认框，**取消即报"已取消连接"**。

四条必查（决定这台机器能做什么）：

| 查什么 | 为什么 |
|---|---|
| `nvidia-smi` | 驱动版本要满足 torch 的 CUDA 版本要求（cu130 需 ≥580） |
| `cat /sys/fs/cgroup/memory.max` | 无卡模式只有 2 GiB，多连接下载或大模型会直接 OOM |
| `cat /sys/fs/cgroup/cpu.max` | 真实 CPU 配额；`nproc` 显示的是宿主机核数 |
| `df -h /root/autodl-tmp` | 数据盘余量（特征缓存动辄几十到上百 GB） |

镜像里可能已经带了 venv、环境变量文件（如 `/root/aip-env.sh`）与系统库，先看清楚再装东西。

## 2. 补齐不在 git 里的内容

`/data/*` 与 `/models/*` 被 `.gitignore` 排除，克隆仓库带不过来。**统一用 tar 流**（小文件多时比 `scp -r` 快一个量级）：

| 内容 | 通道 |
|---|---|
| 仓库 | 本地 `git bundle create --all` → scp（约 1 MB）→ 远端 `git clone`，再把 origin 指回 GitHub |
| 数据集产物（嵌套批次目录） | `tar cf - data/processed \| ssh -p 端口 root@<host> "cd <repo> && tar xf -"` |
| 模型权重资产（`models/`） | scp（几十 MB） |
| HuggingFace 缓存 | 本机 `find` 出文件列表后打包上传；**不要在云端拉** |

落盘后先在云端生成下游需要的目录结构与划分文件（同盘硬链接即可，零额外数据占用），再开始跑批。

## 3. 跑批

- **`HF_HUB_OFFLINE=1`**：transformers 即使命中缓存也会先请求 huggingface.co，无代理时逐步超时退避，
  表现为"训练莫名卡住"；加上离线标志后同样的步骤从十几分钟降到几十秒。
- 长任务一律 `nohup ... > logs/<stage>.log 2>&1 &`，用轮询日志推进，不要占着交互式连接。
- 装依赖前先测 pip 镜像速度；同一个包在不同源上能差一个数量级。
- 先小规模冒烟（几十条数据 + 1 epoch）确认链路，再放全量。

## 4. 监控判读

三条曲线决定"要不要动手调"：

1. **利用率低于预期时**：先把"纯计算步"（预置张量、绕开 DataLoader）测出来当分母。
   若实际步时已接近该上限，说明瓶颈在模型自身的算子与启动开销，再加 workers、开 pin_memory、加大 batch 都不会有收益。
2. **周期性 CPU 尖峰 + GPU 谷值**：多为 epoch 边界的验证循环在主进程串行加载（不走 DataLoader worker），
   外加 checkpoint 落盘；这是可量化的一块墙钟开销，能接受就不必优化。
3. **显存趋势**：单调增长即泄漏，用"跳过某个模块"或"切换开关"的对照实验定位；稳定值才是常态。

## 5. 收尾

- 先算清产物清单与体积，**只下载部署/推理真正需要的文件**；训练用的大体积特征缓存通常不必带走。
- 保存镜像：关机 → 更多 → 保存镜像。**镜像会把 `/root/.codex`（可能含 API key）与 `/root/.ssh` 私钥一起打包**，
  共享镜像前先清理。
- 关机 vs 释放：关机保留系统盘与数据盘（数据盘继续计费，连续关机 15 天自动释放），释放即清空；
  当所需产物都已回到本地且重建成本可接受时，释放更省钱。

## 6. 常见故障速查

| 现象 | 先查 |
|---|---|
| 训练/提取卡住十几分钟 | 是否漏了 `HF_HUB_OFFLINE=1` |
| 建模型报 checkpoint 不存在 | `models/` 资产没传（不在 git） |
| mediapipe 初始化 `OSError: libEGL.so.1` | 缺系统库，见 rules 文件里的 apt 清单 |
| 下载进程被 kill（无卡模式） | 2 GiB 内存上限；关掉多连接下载，改本机 tar 流上传 |
| `torchaudio.save` 报缺 torchcodec | 装 `torchcodec`（requirements 已声明） |
| VS Code 连不上、日志显示"已取消连接" | 首次 host key 确认框被取消 |
