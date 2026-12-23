"""三臂配对短跑。只写独立权重和运行记录，不恢复或覆盖历史训练。"""

import hashlib
import json
import random
import time
from pathlib import Path

import hydra
import torch
from omegaconf import DictConfig, OmegaConf

from scripts.experiments.vqvae.loss_candidates import candidates
from src.blendshape import BLENDSHAPE_NAMES
from src.data.dataset import blendshape_collate
from src.data.fingerprints import file_sha256
from src.training.compact_checkpoint import _data_assets
from src.training.dense_original_time import (
    configured_dense_supervision,
    dense_original_time_loss,
    reliable_masks,
)
from src.training.train_vqvae import (
    _move_blendshape_batch,
    build_data,
    build_model,
    build_optimizer,
)


def initial(opt):
    cfg = OmegaConf.load(
        Path("outputs/runs/vqvae") / opt.run_id / "control/attempt_1/resolved.yaml"
    )
    path = Path("checkpoints") / opt.run_id / "vqvae/vqvae_final.pt"
    if file_sha256(path) != opt.initial_sha or cfg.data.synthetic.enabled:
        raise ValueError("初始权重或数据配置不符")
    return cfg, path


def run(opt, cfg, train, plan, weights, key, variant, root):
    torch.manual_seed(opt.seed)
    model = build_model(cfg)
    model.load_state_dict(weights)
    model.cuda().train()
    optimizer = build_optimizer(cfg, model)
    settings = configured_dense_supervision(cfg)
    j = BLENDSHAPE_NAMES.index(opt.channel)
    torch.cuda.reset_peak_memory_stats()
    start = time.monotonic()
    with (root / f"{key}.jsonl").open("x", buffering=1) as log:
        for step, ids in enumerate(plan, 1):
            if (root / "STOP").exists():
                raise RuntimeError("收到停止请求")
            b = _move_blendshape_batch(
                blendshape_collate([train[i] for i in ids]), torch.device("cuda")
            )
            args = (
                b["blendshape"],
                b["valid_frames"],
                b["direct_frame_mask"],
                b["evidence_status"],
            )
            optimizer.zero_grad(set_to_none=True)
            out = model(args[0], valid_frames=args[1])
            base = dense_original_time_loss(out, *args, settings)
            mask, _ = reliable_masks(*args)
            variants, _ = candidates(
                base["total"], out["reconstructed"], args[0], mask, j, settings, opt
            )
            loss = variants[variant]
            numbers = torch.stack(
                [
                    loss,
                    base["total"],
                    base["dense_position"],
                    base["dense_change"],
                    base["commitment"],
                ]
            ).detach()
            if (
                not numbers.isfinite().all()
                or numbers[0] >= opt.max_total
                or numbers[-1] >= opt.max_commit
            ):
                raise FloatingPointError((key, step, numbers.tolist()))
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(
                model.parameters(), cfg.training.grad_clip_norm, error_if_nonfinite=True
            )
            optimizer.step()
            values = dict(
                zip(
                    ["total", "base", "position", "change", "commitment"],
                    numbers.tolist(),
                    strict=True,
                )
            )
            row = dict(
                step=step, **values, grad=float(norm), seconds=time.monotonic() - start
            )
            log.write(json.dumps(row) + "\n")
            if step % opt.log_every == 0:
                print(key, step, values["total"], row["seconds"], flush=True)
    state = model.state_dict()
    if not all(t.isfinite().all() for t in state.values()):
        raise FloatingPointError(key)
    path = Path(opt.checkpoint) / f"{key}.pt"
    torch.save(state, path)
    restored = torch.load(path, map_location="cpu", weights_only=True)
    assert all(torch.equal(t.cpu(), restored[k]) for k, t in state.items())
    return dict(
        path=str(path),
        sha=file_sha256(path),
        seconds=time.monotonic() - start,
        peak=torch.cuda.max_memory_allocated(),
        steps=len(plan),
    )


@hydra.main(
    version_base=None,
    config_path="../../../configs/training",
    config_name="vqvae_control",
)
def main(opt: DictConfig):
    cfg, path = initial(opt)
    cfg.training.lr = opt.lr
    root = Path(opt.output)
    root.mkdir(parents=True, exist_ok=True)
    Path(opt.checkpoint).mkdir(parents=True, exist_ok=False)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    print("checking inputs", torch.cuda.get_device_name(), flush=True)
    digest = hashlib.sha256(
        json.dumps(
            _data_assets(cfg, "vqvae"), sort_keys=True, separators=(",", ":")
        ).encode()
    ).hexdigest()
    if digest != opt.data_sha:
        raise ValueError(digest)
    train, val = build_data(cfg)
    bs = cfg.training.batch_size
    ids = random.Random(opt.seed).sample(range(len(train)), opt.steps * bs)
    plan = [ids[i : i + bs] for i in range(0, len(ids), bs)]
    print("datasets", len(train), len(val), digest, flush=True)
    files = [
        Path(__file__),
        Path(__file__).with_name("loss_candidates.py"),
        Path("src/training/dense_original_time.py"),
        Path("src/models/vq_vae.py"),
    ]
    with (root / "plan.json").open("x") as f:
        json.dump(
            dict(
                config=OmegaConf.to_container(opt, resolve=True),
                plan=plan,
                sha={str(p): file_sha256(p) for p in files},
                torch=torch.__version__,
                gpu=torch.cuda.get_device_name(),
            ),
            f,
        )
    weights = torch.load(path, map_location="cpu", weights_only=True)
    for key, variant in opt.arms.items():
        result = run(opt, cfg, train, plan, weights, key, variant, root)
        (root / f"{key}.json").write_text(json.dumps(result))
        print(key, result, flush=True)


if __name__ == "__main__":
    main()
