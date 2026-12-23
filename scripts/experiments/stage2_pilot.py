"""阶段 2 隔离试跑。实验输入和权重不得用于正式准入。"""

from src.training.compact_checkpoint import atomic_save, capture_rng, restore_rng
from src.training.train_transformer import build_optimizer, build_scheduler, _move_batch
from src.training.dense_original_time import DenseOriginalTimeSettings, reliable_masks
from src.data.dataset import multimodal_collate
from scripts.experiments.stage2_probe import components, gram, predict
import json
import random
import time
import shutil
from pathlib import Path
import hydra
import psutil
import torch
from omegaconf import OmegaConf
from src.training.train_transformer import build_model
from src.data.fingerprints import file_sha256
from scripts.experiments.stage2_probe import ProbeDataset, save
import hashlib
import numpy as np


def read_codes(path, digest, frames):
    codes = np.load(path, allow_pickle=False)
    if (
        codes.dtype != np.dtype("<i8")
        or codes.shape != (frames // 3,)
        or frames % 3
        or hashlib.sha256(codes.tobytes()).hexdigest() != digest
    ):
        raise ValueError(f"缓存不一致 {path}")
    return codes


def guard(s, consecutive, elapsed, memory, disk):
    if (
        consecutive >= s.consecutive_clips
        or elapsed >= 60 * s.wall_minutes_max
        or memory < s.available_memory_gib_min
        or disk < s.host_e_free_gib_min
    ):
        raise RuntimeError(f"暂停试跑 {consecutive=} {elapsed=} {memory=} {disk=}")


def schedule(lengths, size, seed):
    rng = random.Random(seed)
    groups = {}
    for i, n in enumerate(lengths):
        groups.setdefault(n, []).append(i)
    batches = []
    for group in groups.values():
        rng.shuffle(group)
        batches.extend(group[i : i + size] for i in range(0, len(group), size))
    rng.shuffle(batches)
    return batches


def resources(cfg, start, consecutive=0):
    guard(
        cfg.proposal.safety,
        consecutive,
        time.monotonic() - start,
        psutil.virtual_memory().available / 2**30,
        shutil.disk_usage(cfg.host_disk).free / 2**30,
    )


def checked(path, sha):
    if file_sha256(path) != sha:
        raise ValueError(f"指纹变化 {path}")
    return json.loads(path.read_text())


def inputs(cfg):
    p = cfg.proposal
    splits = checked(Path(p.root) / "splits.json", p.split_sha256)
    seen = set()
    for name in ("train", "val"):
        ids = random.Random(cfg.seed).sample(splits[name], p.sample[name])
        digest = hashlib.sha256(json.dumps(ids, indent=2).encode()).hexdigest()
        rows = checked(
            Path(cfg.manifest) / f"inputs_{name}.json", p[name + "_inputs_sha256"]
        )
        if (
            digest != p[name + "_ids_sha256"]
            or set(ids) != set(rows)
            or seen.intersection(ids)
        ):
            raise ValueError("片段范围漂移")
        seen.update(ids)
        yield name, ids, rows


def prepare(cfg, model, start):
    root = Path(cfg.cache)
    root.mkdir(parents=True, exist_ok=False)
    meta = {}
    for name, ids, rows in inputs(cfg):
        ds = ProbeDataset(cfg, ids, model.vqvae)
        for j, i in enumerate(ids):
            if j % 100 == 0:
                resources(cfg, start)
            raw = ds._load_clip(i)
            if ds.fingerprints[i] != rows[i]:
                raise ValueError(f"{i} 输入或编码漂移")
            path = root / f"{i}_codes.npy"
            np.save(path, raw["codes"].astype("<i8"))
            read_codes(path, rows[i]["codes_int64_le"], ds._clip_T[i])
        meta[name] = dict(
            count=len(ids), tails=ds.tails, inputs=cfg.proposal[name + "_inputs_sha256"]
        )
        print(name, meta[name])
    save(
        root / "manifest.json",
        dict(checkpoint=cfg.proposal.checkpoint_sha256, splits=meta),
    )


@hydra.main(
    version_base=None, config_path="../../configs", config_name="training/stage2_pilot"
)
def main(cfg):
    validate(cfg)
    start = time.monotonic()
    resources(cfg, start)
    p = cfg.proposal
    if (
        p.status != "exploratory_only"
        or file_sha256(Path(p.vqvae_checkpoint)) != p.checkpoint_sha256
    ):
        raise ValueError("试跑配方或权重错误")
    cfg = OmegaConf.merge(
        OmegaConf.to_container(cfg, resolve=True),
        dict(
            root=p.root,
            context=p.context,
            features=p.features,
            device=p.device,
            training=dict(transformer=p),
        ),
    )
    torch.manual_seed(cfg.seed)
    random.seed(cfg.seed)
    np.random.seed(cfg.seed)
    model = build_model(cfg).to(p.device)
    if cfg.mode == "prepare":
        prepare(cfg, model, start)
    elif cfg.mode == "train":
        train(cfg, model, start)
    else:
        raise ValueError(cfg.mode)


def snapshot(path, model, opt, sch, step, contract):
    atomic_save(
        path,
        dict(
            exploratory=True,
            contract=contract,
            step=step,
            model=model.state_dict(),
            optimizer=opt.state_dict(),
            scheduler=sch.state_dict(),
            rng_state=capture_rng(),
        ),
    )


def restore(path, model, opt, sch, contract):
    state = torch.load(path, weights_only=True, map_location="cpu")
    if state["contract"] != contract or not state["exploratory"]:
        raise ValueError("恢复配方不匹配")
    for k, v in model.state_dict().items():
        if k.startswith("vqvae.") and not torch.equal(v.cpu(), state["model"][k]):
            raise ValueError("冻结权重变化")
    model.load_state_dict(state["model"])
    opt.load_state_dict(state["optimizer"])
    sch.load_state_dict(state["scheduler"])
    restore_rng(state)
    return state["step"]


def aggregate(rows):
    p, d, c, n, m, k, a = np.sum(rows, axis=0).tolist()
    return dict(position=p / n, change=d / m, ce=c / k, accuracy=a / k)


def validate(cfg):
    p = cfg.proposal
    if not (
        p.freeze_vqvae
        and not p.loss.independent_blink
        and p.loss.channels == 51
        and p.loss.objective == "dense_original_time_v3"
        and p.history == "teacher_forcing"
        and p.tail == "truncate_to_complete_codes"
        and p.num_workers == 0
        and not p.drop_last
        and p.precision == "float32"
        and not cfg.data.synthetic.enabled
        and not cfg.data.blink_reference.enabled
        and p.evaluation.interval_epochs == 1
        and list(p.evaluation.save_epochs) == list(range(1, p.epochs + 1))
        and p.evaluation.generation == "argmax"
    ):
        raise ValueError("试跑监督配置不一致")


class CachedDataset(ProbeDataset):
    """复核实际读取的整片输入，消费独立缓存。"""

    def __init__(self, cfg, ids, rows):
        self.expected = rows
        super().__init__(cfg, ids, None)

    def _load_clip(self, i):
        if i in self._cache:
            return self._cache[i]
        row = self.expected[i]
        ctx = Path(self.cfg.context) / i
        root = self.data_dir / i
        x = root / f"{i}_blendshape.npy"
        ev = root / f"{i}_blendshape_evidence.json"
        audio = Path(self.cfg.features) / f"{i}_audio_features.pt"
        for path in (x, ev, audio, ctx / x.name):
            if file_sha256(path) != row[path.name]:
                raise ValueError(f"输入漂移 {path}")
        n = self._clip_T[i]
        data = dict(
            blendshape=np.load(x)[:n],
            evidence=self.clip_evidence(i),
            audio_features=torch.load(audio, weights_only=True, map_location="cpu"),
            codes=read_codes(
                Path(self.cfg.cache) / f"{i}_codes.npy", row["codes_int64_le"], n
            ),
            summary=checked(ctx / f"{i}_summary.json", row[f"{i}_summary.json"]),
            words=checked(ctx / f"{i}_alignment.json", row[f"{i}_alignment.json"]),
        )
        self._cache.clear()
        self._cache[i] = data
        return data


def samples(cfg, start):
    meta = json.loads((Path(cfg.cache) / "manifest.json").read_text())
    p = cfg.proposal
    if meta["checkpoint"] != p.checkpoint_sha256:
        raise ValueError("权重不一致")
    result = {}
    for name, ids, rows in inputs(cfg):
        if meta["splits"][name]["inputs"] != p[name + "_inputs_sha256"]:
            raise ValueError("缓存范围错误")
        ds = CachedDataset(cfg, ids, rows)
        samples = []
        for j, (i, _) in enumerate(ds.windows):
            if j % 100 == 0:
                resources(cfg, start)
            ds.seq_len = min(cfg.data.seq_len, ds._clip_T[ids[i]])
            sample = ds[j]
            sample["audio_features"] = sample["audio_features"].clone()
            samples.append(sample)
        result[name] = samples
        print(name, len(samples), flush=True)
    selected = []
    for source, n in p.evaluation.whole_clips.items():
        selected.extend([i for i in ds.clip_ids if i.startswith(source + "_")][:n])
    if len(set(selected)) != p.evaluation.free_clips:
        raise ValueError("整片评价范围错误")
    ds.windows = [(ds.clip_ids.index(i), 0) for i in selected]
    result["whole"] = []
    for j, i in enumerate(selected):
        ds.seq_len = ds._clip_T[i]
        result["whole"].append(ds[j])
    return result


def batch(samples, device):
    return _move_batch(multimodal_collate(samples), torch.device(device))


def metrics(b, logits, terms):
    frames, pairs = reliable_masks(
        b["blendshape"], b["valid_frames"], b["direct_frame_mask"], b["evidence_status"]
    )
    n, m, k = frames.sum().item(), pairs.sum().item(), b["codes"].numel()
    return [
        terms[0].item() * n,
        terms[1].item() * m,
        terms[2].item() * k,
        n,
        m,
        k,
        (logits.argmax(-1) == b["codes"]).sum().item(),
    ]


@torch.no_grad()
def whole(model, samples, device, path):
    model.eval()
    path.mkdir()
    for sample in samples:
        b = batch([sample], device)
        ids = b["codes"]
        teacher = predict(model, b).argmax(-1)
        free = model.generate_codes(
            b["audio_features"],
            b["text"],
            b["timestamps"],
            ids.size(1),
            b["memory_mask"],
        )
        data = dict(
            gt=b["blendshape"][0].cpu().numpy(),
            mask=b["direct_frame_mask"][0].cpu().numpy(),
        )
        for mode, codes in [("target", ids), ("teacher", teacher), ("free", free)]:
            y = model.decode_codes(codes.clone())
            if y.shape != b["blendshape"].shape or not torch.isfinite(y).all():
                raise ValueError(sample["clip_id"])
            data[mode] = y[0].cpu().numpy()
            data[mode + "_codes"] = codes[0].cpu().numpy()
        np.savez(path / (sample["clip_id"] + ".npz"), **data)


def train(cfg, model, start):
    p = cfg.proposal
    ev = p.evaluation
    out = Path(cfg.output)
    out.mkdir(exist_ok=True, parents=True)
    ck = Path(cfg.checkpoints)
    curves = Path(cfg.curves)
    curves.mkdir(parents=True, exist_ok=False)
    ck.mkdir(exist_ok=False, parents=True)
    contract = hashlib.sha256(
        json.dumps(OmegaConf.to_container(cfg, resolve=True), sort_keys=True).encode()
    ).hexdigest()
    save(out / "config.json", OmegaConf.to_container(cfg, resolve=True))
    sets = samples(cfg, start)
    model._materialize_frozen_encoders()
    params = [v for v in model.parameters() if v.requires_grad]
    frozen = {k: v.clone() for k, v in model.vqvae.state_dict().items()}

    def check_frozen():
        if (
            model.vqvae.training
            or any(v.requires_grad for v in model.vqvae.parameters())
            or any(
                not torch.equal(v, frozen[k])
                for k, v in model.vqvae.state_dict().items()
            )
        ):
            raise RuntimeError("VQ 漂移")

    opt = build_optimizer(cfg, model)
    sch = build_scheduler(cfg, opt, p.steps_per_epoch)
    loss = p.loss
    settings = DenseOriginalTimeSettings(
        loss.residual_epsilon,
        loss.amplitude_scale,
        loss.position_weight,
        loss.change_weight,
        0,
    )

    def forward(b):
        logits = predict(model, b)
        terms = components(model, b, logits, loss.softmax_temperature, settings)
        total = terms[0] + terms[1] + loss.ce_weight * terms[2]
        if not torch.isfinite(total):
            raise ValueError("非有限损失")
        return logits, terms, total

    def log(title, **kw):
        record = dict(
            event=title, step=step, elapsed=round(time.monotonic() - start, 3), **kw
        )
        line = json.dumps(record, allow_nan=False)
        with (out / "events.jsonl").open("a") as f:
            print(line, file=f)
        if title != "update" or step % ev.gradient_interval_steps == 0:
            print(line, flush=True)

    def batches(name, epoch):
        samples = sets[name]
        return schedule(
            [b["valid_frames"] for b in samples], p.batch_size, cfg.seed + epoch
        )

    def get(name, indices):
        return batch([sets[name][i] for i in indices], p.device)

    fixed = [
        idx
        for idx in batches("train", 0)
        if sets["train"][idx[0]]["valid_frames"] == cfg.data.seq_len
    ][: ev.gradient_batches]

    def monitor():
        model.eval()
        rows = []
        for indices in fixed:
            b = get("train", indices)
            logits, terms, _ = forward(b)
            g = gram(terms, params)
            rows.append(
                dict(
                    gram=g,
                    accuracy=(logits.argmax(-1) == b["codes"]).float().mean().item(),
                    used=logits.argmax(-1).unique().numel(),
                )
            )
        log("gradient", rows=rows)

    step = 0
    consecutive = 0
    if len(batches("train", 0)) != p.steps_per_epoch:
        raise ValueError("步数不一致")

    def roundtrip(path):
        check_frozen()
        snapshot(path, model, opt, sch, step, contract)
        model.eval()
        b = get("train", fixed[0])
        with torch.no_grad():
            before = predict(model, b)
            if restore(path, model, opt, sch, contract) != step or not torch.equal(
                before, predict(model, b)
            ):
                raise RuntimeError("恢复后预测变化")
        check_frozen()
        log("checkpoint", path=str(path), sha256=file_sha256(path))

    if p.resume is not None:
        raise ValueError("本次试跑从头开始")
    model.eval()
    short = min(sets["train"], key=lambda s: s["valid_frames"])
    b = batch([short], p.device)
    forward(b)[2].backward()
    torch.nn.utils.clip_grad_norm_(params, float("inf"), error_if_nonfinite=True)
    opt.zero_grad(set_to_none=True)
    roundtrip(ck / "initial.pt")
    monitor()
    whole(model, sets["whole"], p.device, curves / "whole_0")
    log(
        "ready",
        short=short["valid_frames"],
        windows=len(sets["train"]),
        lr=opt.param_groups[0]["lr"],
    )
    for epoch in range(1, p.epochs + 1):
        epoch_start = time.monotonic()
        rows = []
        for indices in batches("train", epoch):
            resources(cfg, start, consecutive)
            model.train()
            opt.zero_grad(set_to_none=True)
            b = get("train", indices)
            logits, terms, total = forward(b)
            total.backward()
            norm = torch.nn.utils.clip_grad_norm_(
                params, p.grad_clip_norm, error_if_nonfinite=True
            ).item()
            consecutive = consecutive + 1 if norm > p.grad_clip_norm else 0
            resources(cfg, start, consecutive)
            lr = opt.param_groups[0]["lr"]
            opt.step()
            sch.step()
            step += 1
            rows.append(metrics(b, logits, terms))
            log(
                "update",
                epoch=epoch,
                lr=lr,
                norm=norm,
                loss=total.item(),
                stats=rows[-1],
            )
            if step == p.safety.initial_check_steps:
                roundtrip(ck / "step50.pt")
            if step % ev.gradient_interval_steps == 0:
                monitor()
                check_frozen()
        train_stats = aggregate(rows)
        model.eval()
        rows = []
        with torch.no_grad():
            for indices in batches("val", 0):
                b = get("val", indices)
                logits, terms, _ = forward(b)
                rows.append(metrics(b, logits, terms))
        resources(cfg, start, consecutive)
        whole(model, sets["whole"], p.device, curves / f"whole_{epoch}")
        roundtrip(ck / f"epoch_{epoch}.pt")
        log(
            "epoch",
            epoch=epoch,
            train=train_stats,
            val=aggregate(rows),
            seconds=time.monotonic() - epoch_start,
            peak_mib=torch.cuda.max_memory_allocated() / 2**20,
        )
    log("finished")


if __name__ == "__main__":
    main()
