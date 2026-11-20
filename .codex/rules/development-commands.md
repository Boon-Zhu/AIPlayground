# 开发命令

## 代码质量

```bash
ruff check src/ tests/                   # Lint 检查
ruff format src/ tests/                  # 自动格式化
pyright src/ tests/                      # 类型检查
```

## 测试

```bash
pytest tests/ -v                         # 全量测试
```

项目根 `conftest.py` 将 pytest 的 `tmp_path` / `tmpdir` 默认放在磁盘目录
`outputs/pytest-tmp/pytest-of-<user>/pytest-<编号>/`，统一覆盖默认临时根目录，
避免大检查点写入 WSL 的 `/tmp` 内存盘。pytest 自行分配带锁的编号目录，
支持并发运行，并保留默认的最近 3 次会话清理策略；`outputs/` 已被 Git 忽略。

需要独立指定位置时可以使用 `--basetemp=outputs/<独立运行目录>/pytest-tmp`。
**该参数会清空目标目录**，只能指向专用测试目录，不能指向训练产物、归档或
其他测试进程正在使用的目录。不要为模型检查点测试指定 `/tmp`。
此设置仅管理 pytest 临时 fixture，不修改系统 TMPDIR 或训练输出目录。

冒烟测试（VQ-VAE 端到端，无需真实数据）见 [smoke-test.md](smoke-test.md)。

## 数据管线 CLI

```bash
python -m src.data.blendshape_extract video.mp4 -o blendshape.npy
python -m src.data.asr_align audio.wav -t "台词文本" -o alignment.json
python -m src.data.text_summarize -l "台词" -c "上下文" -r "角色概述"
python -m src.data.preprocess data/raw/ -o data/processed/  # 批量预处理编排器
python -m src.data.feature_extract data/processed/ --vqvae-checkpoint models/vqvae.pt  # 离线特征提取（音频特征 + 离散码）
python -m src.data.video_splitter segments.json -o data/raw/  # 视频切分（源在 manifest 内指定，Q13）
```

## 推理 API CLI（第五批）

```bash
# 单次推理（库核心 + CLI；--format npy|bin|json，bin 为裸 float32 供 UE 侧读取）
python -m src.inference.cli infer --audio line.wav --text "台词" \
  --dialogue-context "前后文" --character-overview '{"name":"甲"}' \
  --out results/line.npy [--plot results/line.png] [--device cuda] [--no-smooth]

# 批量（JSONL 请求清单，每行一个请求，与 serve 共用 schema）
python -m src.inference.cli batch --requests requests.jsonl --output-dir results/

# 常驻服务（模型只加载一次；stdout 仅响应 JSON，日志走 stderr）
python -m src.inference.cli serve --weights-dir checkpoints/full

# 真实权重端到端集成测试（opt-in，默认 skip）
RUN_INFERENCE_INTEGRATION=1 pytest tests/test_inference_integration.py -v
```

请求/响应 schema 与三种入口的关系见
[docs/plans/inference-api-plan.md](../../docs/plans/inference-api-plan.md)。

## 训练（Hydra 驱动）

```bash
python -m src.training.train_vqvae       # 阶段1：全帧原时间监督（仍默认合成数据）
python -m src.training.train_transformer # 阶段2：Transformer 训练（需 models/vqvae.pt）

# 常用覆盖（Hydra 组合后键位于 training 组下）
python -m src.training.train_vqvae training.epochs=1 training.batch_size=8 \
  training.device=cpu training.num_workers=0   # 冒烟（合成数据）
python -m src.training.train_vqvae training.resume=checkpoints/vqvae/checkpoint_epoch_10.pt
```

训练默认配置与 GPU 选型建议见 [docs/plans/training-scripts-plan.md](../../docs/plans/training-scripts-plan.md)（T-13：推荐 RTX 4090/24GB）。

2026-11-11 起，阶段 1 CLI 默认通过 `stage1_v3.yaml` 选择 `training=dense_v3`；
当前真实数据新 recipe 为 `training=loss_dense_v3 data=loss_round1`，独立目录且不续跑旧 loss。
可先加 `--cfg job` 只检查解析结果。历史实验仍可显式选择 `training=default/loss_round1/loss_round2`。
范围、证据与恢复契约见 [全帧原时间监督实施记录](../../docs/reports/dense-original-time-integration.md)。
