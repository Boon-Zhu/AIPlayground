# 开发环境

> 记录会影响 Codex 执行行为的环境事实与网络策略。环境可变，条目需标注确认日期。

## WSL2（Ubuntu）

当前开发环境为 WSL2 下的 Ubuntu，项目位于 Linux 文件系统（2026-09-05 确认）。

- **路径**：项目、`.venv`、数据产物均放 Linux 文件系统；不要以 `/mnt/c`（Windows 挂载）下的路径运行训练或大批量 I/O。需要跨系统访问时先复制到 Linux 侧，或用 `wslpath` 转换路径。
- **GPU**：WSL2 内 `nvidia-smi` 可用即代表 GPU 驱动可用；NVIDIA 驱动安装在 Windows 侧，不要在 WSL 内安装 NVIDIA 驱动。
- **GPU（本机实测快照，2026-09-06）**：RTX 5070 Ti Mobile 12GB，Driver 596.36，CUDA 13.2；venv 内 torch 2.13.0+cu130（cu130 需 driver ≥ 570，满足）。更换 venv / 升级驱动后需复核此条目。
- **沙箱与 GPU**：沙箱内看不到 GPU，`nvidia-smi` 或 torch 报 "GPU access blocked by the operating system" 属沙箱限制，不是环境故障；沙箱外直接运行无问题。**需要 GPU 的管线/模型步骤不要在沙箱内执行，直接用升级权限运行。**
- **端口/服务**：WSL2 默认 localhost 转发，Windows 侧可访问 WSL 内服务；反向访问（WSL → Windows 侧服务，如 Windows 上运行的代理）**不能直接使用 `127.0.0.1`**，需用宿主 IP（`ip route` 默认网关或实测地址）。
- 此处按需补充后续会话验证过的其他 WSL2 经验，每条注明日期。

## onnxruntime 遥测副作用（2026-09-15 确认）

- **现象**：只要创建 `onnxruntime.InferenceSession`，**进程当前工作目录**就会被写入一个
  51 字节的文件 `:memory:.ses`（内容为毫秒时间戳 + UUID），同时 stderr 出现
  `Failed to persist telemetry device ID; using an in-memory identifier`
  （`onnxruntime/core/platform/posix/telemetry.cc`）。
  在仓库根目录运行脚本/测试时，它会以未跟踪文件的形式污染 `git status`。
- **实测复现**：在空目录 `/tmp/ort_probe` 内创建 `w600k_mbf.onnx` 的会话 → 立即生成该文件；
  加 `ORT_DISABLE_TELEMETRY=1` → 既不生成文件，也不再打印告警。
- **处置**：新代码在 `import onnxruntime` **之前** `os.environ.setdefault("ORT_DISABLE_TELEMETRY", "1")`
  （见 `src/data/face_cluster.py`）；`.gitignore` 已加 `/:memory:.ses` 兜底。
- **git 注意**：文件名以 `:` 开头会被解析为 pathspec magic，`git add -A -- :memory:.ses`
  必然报 `pathspec did not match`；要操作它必须写成 `./:memory:.ses`（或用 `:(literal)` 前缀）。

## AutoDL 云端实例（2026-10-03 确认）

操作流程与判读方法见 skill `autodl-cloud-run`；本节省略流程，只记会影响判断的实测事实。

- **实例语义**：容器实例；关机保留系统盘与数据盘，**重置系统/更换镜像只清系统盘**，释放则全部清空；
  连续关机 15 天自动释放。保存镜像=系统盘快照，会把 `/root/.codex`（可能含 API key）与 `/root/.ssh` 私钥一起打包，共享镜像前必须先清。
- **计费**：数据盘按 **0.0066 元/GB/日** 计费且**关机期间仍计费**（180 GB ≈ 1.2 元/天）；数据盘默认 50 GB，
  需要更大容量必须在**租用时选择可扩容主机**。
- **配额**：无卡模式内存上限 **2 GiB**（`/sys/fs/cgroup/memory.max`），`HF_HUB_ENABLE_HF_TRANSFER=1` 会被 OOM kill；
  GPU 实例实测 4090 为 120 GiB。CPU 看 `cpu.max`（实测 16 核；`nproc` 显示 128 是宿主机核数）。
- **GPU 快照**：RTX 4090 24 GB / 驱动 580.76.05（CUDA 13.0），与 venv 内 torch 2.13.0+cu130 匹配；
  也验证过 vGPU 32 GB（驱动 595.71.05）可用。
- **网络加速**：`source /etc/network_turbo` 覆盖 github.com / huggingface.co；pip 镜像速度实测差异极大，
  装大依赖前先测速再选源（见下表）。
- **HuggingFace**：缓存命中时 transformers 仍会请求 huggingface.co，离线环境必须 `HF_HUB_OFFLINE=1`，
  否则表现为"卡住十几分钟"；云端单线程拉 HF CDN 实测仅 0.15–0.35 MB/s，
  大权重优先从本机 tar 流上传（本地出口实测约 13 MB/s）。
- **系统库缺口**：精简镜像缺 `libEGL.so.1` 等会让 mediapipe 初始化直接 `OSError`，
  需 `apt-get install -y libegl1 libgl1 libgles2 libglib2.0-0 libsm6 libxext6 libxrender1`；
  `torchaudio.save` 在 TorchAudio ≥2.9 需要 `torchcodec`（已进 `requirements.txt`）。
- **不在 git 的资产**：`/data/*` 与 `/models/*` 被 `.gitignore` 排除（见 `.gitignore` 注释），
  新实例必须重新上传：数据集产物 5.4 GB（tar 流约 8 分钟）、`models/` 三个权重资产 29 MB、HF 缓存 3.5 GB。

## 网络默认与代理策略

- 当前默认：中国大陆网络直连，**未配置**代理环境变量、pip 镜像、git insteadOf（2026-09-05 确认）。官方源（GitHub / HuggingFace / PyPI 等）可能慢或不可达，属预期，不要无限重试。
- **默认不启用代理**，也不要自行写入全局镜像/代理配置（如 `~/.pip/pip.conf`、`~/.gitconfig`、`export http_proxy` 等均需用户确认）。
- 涉及下载/联网时按以下顺序：
  1. 命中下方「已验证下载源」→ 使用对应镜像（优先命令级参数，如 `pip install -i`、`HF_ENDPOINT`，避免改全局配置）；
  2. 清单未覆盖或镜像失败 → 尝试官方源（可设合理超时，不反复重试）；
  3. 仍不可行且**需要代理**才能继续 → **停下并通知用户**，由用户决定是否开启代理及如何开启，不得自行代理。
- 与 [execpolicy.rules](../execpolicy.rules) 一致：`curl` / `wget` 默认 forbid，网络访问走沙箱/审批机制。

## 已验证下载源

> 登记规范：仅收录**在本环境实测成功**的来源；每条必须含用途、地址、验证日期、验证方式；失效时更新状态并记录原因与日期，不要静默删除。

| 用途 | 地址/命令 | 验证日期 | 验证方式与备注 |
|------|-----------|---------|----------------|
| HuggingFace 模型/数据集下载镜像 | `https://hf-mirror.com`（通过 `HF_ENDPOINT` 使用） | 2026-09-04 | 下载 EmotionTalk 数据集实测成功 |
| PyPI 镜像（AutoDL 实例内） | `https://mirrors.bfsu.edu.cn/pypi/web/simple` | 2026-10-03 | 实例内实测 16.9 MB/s（大包）；清华 3.66 / 中科大 2.02 / 阿里云 0.85 MB/s，阿里云在实例上明显限速 |

候选池（**未验证**，实测成功后才移入上表）：常见候选如 PyPI 清华镜像、GitHub 加速类服务，均需实测后登记。
