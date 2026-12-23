"""离线实测阶段 2 试跑候选的损失排序、梯度和资源。无优化器、无训练交付。"""

from collections import Counter
import hashlib
import json
from pathlib import Path
import random
import time

import hydra
import numpy as np
from omegaconf import DictConfig, OmegaConf
import torch
from torch.nn import functional as F

from src.blendshape import ACTION_CHANNEL_INDICES, ACTION_CHANNEL_NAMES
from src.data.dataset import MultimodalDataset, multimodal_collate
from src.data.fingerprints import file_sha256
from src.data.missing_evidence import (
    MissingEvidenceSettings,
    load_blendshape_evidence,
    long_gap_record,
)
from src.training.dense_original_time import (
    DenseOriginalTimeSettings,
    dense_original_time_loss,
)
from src.training.train_transformer import build_model, _move_batch


def save(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False))


class ProbeDataset(MultimodalDataset):
    """只读原始资产，按整片编码，沿用多模态窗口切片。"""

    def __init__(self, cfg, ids, vq):
        self.cfg = cfg
        self.vq = vq
        self.tails = Counter()
        self.fingerprints = {}
        d = cfg.data
        super().__init__(
            cfg.root,
            ids,
            seq_len=d.seq_len,
            stride=d.stride,
            fps=d.fps,
            max_words=d.max_words,
            audio_feature_dim=d.audio_feature_dim,
            audio_feature_fps=d.audio_feature_fps,
            missing_evidence=MissingEvidenceSettings.from_config(d),
        )

    def _index_clip(self, index, clip_id):
        path = self.data_dir / clip_id / f"{clip_id}_blendshape.npy"
        n = len(np.load(path, mmap_mode="r"))
        ev = load_blendshape_evidence(
            path, frame_count=n, settings=self.missing_evidence, clip_id=clip_id
        )
        if n < 3 or long_gap_record(
            ev, clip_id=clip_id, threshold_frames=self.missing_evidence.long_gap_frames
        ):
            raise ValueError(clip_id)
        self.tails[n % 3] += 1
        self._clip_T[clip_id] = n - n % 3
        self._clip_evidence[clip_id] = ev
        self._add_clip_windows(index, n - n % 3)

    @torch.no_grad()
    def _load_clip(self, clip_id):
        if clip_id in self._cache:
            return self._cache[clip_id]
        path = self.data_dir / clip_id / f"{clip_id}_blendshape.npy"
        ctx = Path(self.cfg.context) / clip_id
        if file_sha256(path) != file_sha256(ctx / path.name):
            raise ValueError(clip_id)
        x = np.load(path)[: self._clip_T[clip_id]]
        codes = (
            self.vq.encode(
                torch.tensor(x, device=self.cfg.device, dtype=torch.float32)[None]
            )[0]
            .cpu()
            .numpy()
        )
        features = torch.load(
            Path(self.cfg.features) / f"{clip_id}_audio_features.pt",
            map_location="cpu",
            weights_only=True,
        )
        if (
            len(codes) * 3 != len(x)
            or features.ndim != 2
            or features.shape[1] != self.audio_feature_dim
            or not torch.isfinite(features).all()
        ):
            raise ValueError(clip_id)
        files = [
            path,
            path.with_name(f"{clip_id}_blendshape_evidence.json"),
            ctx / f"{clip_id}_summary.json",
            ctx / f"{clip_id}_alignment.json",
            Path(self.cfg.features) / f"{clip_id}_audio_features.pt",
        ]
        entry = {f.name: file_sha256(f) for f in files}
        entry["codes_int64_le"] = hashlib.sha256(
            codes.astype("<i8").tobytes()
        ).hexdigest()
        if self.fingerprints.setdefault(clip_id, entry) != entry:
            raise ValueError(f"{clip_id} 重读不一致")
        self._cache.clear()
        self._cache[clip_id] = dict(
            blendshape=x,
            audio_features=features,
            codes=codes,
            summary=json.loads((ctx / f"{clip_id}_summary.json").read_text()),
            words=json.loads((ctx / f"{clip_id}_alignment.json").read_text()),
            evidence=self.clip_evidence(clip_id),
        )
        return self._cache[clip_id]


def components(model, batch, logits, temp, settings):
    """仅使用无填充的等长 batch。前向硬码，反向 softmax。"""
    if not torch.all(batch["valid_frames"] == logits.shape[1] * 3) or not torch.all(
        batch["valid_codes"] == logits.shape[1]
    ):
        raise ValueError("拒绝混入填充")
    book = model.vqvae.quantizer.codebook.detach()
    soft = (logits / temp).softmax(-1) @ book
    hard = book[logits.argmax(-1)]
    y = model.vqvae.decoder(hard + (soft - soft.detach()))
    terms = dense_original_time_loss(
        dict(reconstructed=y, commitment_loss=y.new_zeros(())),
        batch["blendshape"],
        batch["valid_frames"],
        batch["direct_frame_mask"],
        batch["evidence_status"],
        settings,
    )
    return (
        terms["dense_position"],
        terms["dense_change"],
        F.cross_entropy(logits.transpose(1, 2), batch["codes"]),
    )


def controls(batch, cfg):
    x = (
        batch["blendshape"][:, :, ACTION_CHANNEL_INDICES]
        .cpu()
        .numpy()
        .astype(float)
        .transpose(0, 2, 1)
    )
    ok = batch["direct_frame_mask"].all(1).cpu().numpy()
    c = cfg.controls
    half = c.smooth_window // 2
    smooth = np.lib.stride_tricks.sliding_window_view(
        np.pad(x, ((0, 0), (0, 0), (half, half)), mode="edge"), c.smooth_window, axis=-1
    ).mean(-1)
    avg = x.mean(-1, keepdims=True)
    local = x.copy()
    start = (x.shape[-1] - c.local_window) // 2
    local[:, :, start : start + c.local_window] = avg
    variations = dict(
        offset=x + np.where(avg < 0.5, c.offset, -c.offset),
        flat=avg + np.zeros_like(x),
        smooth=smooth,
        jitter=x + c.jitter * (-1.0) ** np.arange(x.shape[-1]),
        local=local,
        delay=np.concatenate([x[..., :1], x[..., :-1]], axis=-1),
        attenuation=avg + c.retained_amplitude * (x - avg),
        small_jitter=x + c.small_jitter * (-1.0) ** np.arange(x.shape[-1]),
    )
    costs = {}
    for key, y in variations.items():
        e = y.clip(0, 1) - x
        costs[key] = [
            np.square(np.maximum(abs(v) - cfg.epsilon, 0)).mean(-1) / cfg.scale**2
            for v in [e, np.diff(e, axis=-1)]
        ]
    for i, j in zip(
        *np.where(ok[:, None] & (np.ptp(x, axis=-1) >= c.min_range)), strict=True
    ):
        yield dict(
            clip=batch["clip_id"][i],
            channel=ACTION_CHANNEL_NAMES[j],
            **{k: [v[i, j] for v in pair] for k, pair in costs.items()},
        )


def summarize(curves, rows, cfg):
    """误差排序比例与全体可训练参数的梯度范数比。"""
    summary = {
        "curves": len(curves),
        "clips": len({c["clip"] for c in curves}),
        "rank": {},
        "gradient": {},
    }
    for weight in cfg.changes:
        costs = {
            k: np.array([row[k] for row in curves]) @ [1, weight]
            for k in curves[0]
            if k not in ("clip", "channel")
        }
        summary["rank"][weight] = {
            f"{a}_before_{b}": np.mean(costs[a] < costs[b])
            for a, b in [
                ("offset", "flat"),
                ("offset", "smooth"),
                ("offset", "jitter"),
                ("offset", "local"),
                ("delay", "flat"),
                ("attenuation", "flat"),
                ("small_jitter", "flat"),
            ]
        }
    for temp in cfg.temperatures:
        selected = [r for r in rows if r["temperature"] == temp]
        g = np.array([r["gram"] for r in selected])
        w = cfg.benchmark.change
        act = np.array([1, w, 0])
        norm = np.sqrt(act @ g @ act)
        ratios = {
            "change_position": w * np.sqrt(g[:, 1, 1] / g[:, 0, 0]),
            "ce_action": cfg.benchmark.ce * np.sqrt(g[:, 2, 2]) / norm,
            "cosine": (act @ g)[:, 2] / norm / np.sqrt(g[:, 2, 2]),
            "action_norm": norm,
        }
        summary["gradient"][temp] = {
            k: np.quantile(v, [0.1, 0.5, 0.9]).tolist() for k, v in ratios.items()
        }
    return summary


def gram(terms, params):
    grads = [torch.autograd.grad(x, params, retain_graph=True) for x in terms]
    matrix = torch.stack(
        [
            torch.stack(
                [sum((u * v).sum() for u, v in zip(a, b, strict=True)) for b in grads]
            )
            for a in grads
        ]
    )
    if not torch.isfinite(matrix).all():
        raise ValueError("梯度非有限")
    return matrix.tolist()


def predict(model, b):
    return model(
        b["audio_features"], b["text"], b["timestamps"], b["codes"], b["memory_mask"]
    )["logits"]


def replay(cfg, model, ds, settings, training):
    """逐片装载一次，按实际有效长度合批，不补序列。"""
    model.train(training)
    torch.cuda.reset_peak_memory_stats()
    torch.cuda.synchronize()
    start = time.perf_counter()
    groups = {}
    seq = ds.seq_len
    rows = []
    examples = []
    params = [p for p in model.parameters() if p.requires_grad]
    bm = cfg.benchmark

    def measure(samples):
        b = _move_batch(multimodal_collate(samples), torch.device(cfg.device))
        model.zero_grad(set_to_none=True)
        with torch.set_grad_enabled(training):
            logits = predict(model, b)
            p, v, c = components(model, b, logits, bm.temperature, settings)
            total = p + bm.change * v + bm.ce * c
            if not torch.isfinite(total):
                raise ValueError(b["clip_id"])
            norm = None
            if training:
                total.backward()
                norm = torch.nn.utils.clip_grad_norm_(
                    params, float("inf"), error_if_nonfinite=True
                ).item()
            elif len(examples) < cfg.free_batches and logits.shape[1] * 3 == seq:
                examples.append(b)
        rows.append(
            dict(
                size=len(samples),
                frames=logits.shape[1] * 3,
                position=p.item(),
                change=v.item(),
                ce=c.item(),
                norm=norm,
            )
        )

    for idx, (i, _) in enumerate(ds.windows):
        clip = ds.clip_ids[i]
        ds.seq_len = min(seq, ds._clip_T[clip])
        chunk = groups.setdefault(ds.seq_len, [])
        sample = ds[idx]
        sample["audio_features"] = sample["audio_features"].clone()
        if not sample["text"] or not torch.isfinite(sample["timestamps"]).all():
            raise ValueError(clip)
        chunk.append(sample)
        if len(chunk) == cfg.batch:
            measure(chunk)
            chunk.clear()
    for chunk in groups.values():
        if chunk:
            measure(chunk)
    ds.seq_len = seq
    ds._cache.clear()
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - start
    ids = []
    for b in examples:
        codes = model.generate_codes(
            b["audio_features"], b["text"], b["timestamps"], seq // 3, b["memory_mask"]
        )
        pred = model.decode_codes(codes.clone())
        if not torch.isfinite(pred).all():
            raise ValueError("自主生成非有限")
        ids.extend(b["clip_id"])
    torch.cuda.synchronize()
    return dict(
        seconds=elapsed,
        free_seconds=time.perf_counter() - start - elapsed,
        free_windows=ids,
        allocated=torch.cuda.max_memory_allocated(),
        reserved=torch.cuda.max_memory_reserved(),
        rows=rows,
    )


@torch.inference_mode()
def whole_clips(cfg, model, val, settings):
    """分来源固定验证源，四路共享整片时间轴与有效证据。"""
    model.eval()
    selected = []
    for source, n in cfg.whole_clips.items():
        ids = [i for i in val.clip_ids if i.startswith(f"{source}_")][:n]
        if len(ids) != n:
            raise ValueError(source)
        selected.extend(ids)
    torch.cuda.synchronize()
    start = time.perf_counter()
    ds = ProbeDataset(cfg, selected, model.vqvae)
    ds.windows = [(i, 0) for i in range(len(selected))]
    rows = []
    for idx, clip in enumerate(selected):
        ds.seq_len = ds._clip_T[clip]
        b = _move_batch(multimodal_collate([ds[idx]]), torch.device(cfg.device))
        truth = b["codes"]
        teacher = predict(model, b).argmax(-1)
        free = model.generate_codes(
            b["audio_features"],
            b["text"],
            b["timestamps"],
            truth.shape[1],
            b["memory_mask"],
        )
        item = dict(clip=clip, frames=ds.seq_len)
        for name, codes in [("target", truth), ("teacher", teacher), ("free", free)]:
            y = model.decode_codes(codes)
            if y.shape != b["blendshape"].shape or not torch.isfinite(y).all():
                raise ValueError(clip)
            terms = dense_original_time_loss(
                dict(reconstructed=y, commitment_loss=y.new_zeros(())),
                b["blendshape"],
                b["valid_frames"],
                b["direct_frame_mask"],
                b["evidence_status"],
                settings,
            )
            item[name] = dict(
                position=terms["dense_position"].item(),
                change=terms["dense_change"].item(),
                accuracy=(codes == truth).float().mean().item(),
                codes=codes[0].tolist(),
            )
        rows.append(item)
    torch.cuda.synchronize()
    return dict(seconds=time.perf_counter() - start, rows=rows, inputs=ds.fingerprints)


@hydra.main(
    version_base=None, config_path="../../configs", config_name="training/stage2_probe"
)
def main(cfg: DictConfig):
    out = Path(cfg.output)
    out.mkdir(parents=True, exist_ok=False)
    split = Path(cfg.root) / "splits.json"
    if (
        file_sha256(split) != cfg.split_sha256
        or file_sha256(Path(cfg.training.transformer.vqvae_checkpoint))
        != cfg.checkpoint_sha256
    ):
        raise ValueError("数据划分或权重变化")
    if (
        file_sha256(Path(cfg.context) / "splits.json")
        != json.loads((Path(cfg.features) / "metadata.json").read_text())[
            "splits_sha256"
        ]
    ):
        raise ValueError("音频特征划分不匹配")
    torch.manual_seed(cfg.seed)
    model = build_model(cfg).to(cfg.device).train()
    params = [p for p in model.parameters() if p.requires_grad]
    trainable_versions = [p._version for p in params]
    frozen = {k: v.clone() for k, v in model.vqvae.state_dict().items()}
    settings = DenseOriginalTimeSettings(cfg.epsilon, cfg.scale, 1, 1, 0)
    info = dict(
        config=OmegaConf.to_container(cfg, resolve=True),
        gpu=torch.cuda.get_device_name(),
        torch=torch.__version__,
        parameters=sum(p.numel() for p in params),
    )
    for name in ("train", "val"):
        count = cfg.sample[name]
        ids = random.Random(cfg.seed).sample(json.loads(split.read_text())[name], count)
        if not set(ids) <= set(
            json.loads((Path(cfg.context) / "splits.json").read_text())[name]
        ):
            raise ValueError("跨划分")
        ds = ProbeDataset(cfg, ids, model.vqvae)
        lengths = Counter(min(ds.seq_len, ds._clip_T[i]) for i in ids)
        info[name] = dict(
            clips=len(ids), windows=len(ds), lengths=lengths, tails=ds.tails
        )
        lengths[ds.seq_len] += len(ds) - len(ids)
        info[name]["steps"] = sum(
            (n + cfg.batch - 1) // cfg.batch for n in lengths.values()
        )
        save(out / f"{name}.json", ids)
        if name == "train":
            train = ds
    save(out / "scope.json", info)
    indices = {}
    for k, (i, start) in enumerate(train.windows):
        if train._clip_T[train.clip_ids[i]] >= train.seq_len:
            indices.setdefault(i, []).append(k)
    rng = random.Random(cfg.seed)
    selected = [rng.choice(v) for v in indices.values()][: cfg.batch * cfg.batches]
    if len(selected) != cfg.batch * cfg.batches:
        raise ValueError("候选不足")
    rows = []
    curves = []
    batches = []
    for j in range(cfg.batches):
        start = time.perf_counter()
        b = _move_batch(
            multimodal_collate(
                [train[k] for k in selected[j * cfg.batch : (j + 1) * cfg.batch]]
            ),
            torch.device(cfg.device),
        )
        torch.cuda.synchronize()
        load = time.perf_counter() - start
        batches.append(b)
        curves.extend(controls(b, cfg))
        logits = predict(model, b)
        for temp in cfg.temperatures:
            terms = components(model, b, logits, temp, settings)
            rows.append(
                dict(
                    batch=j,
                    seconds=load,
                    ids=b["clip_id"],
                    starts=b["start_frame"].tolist(),
                    temperature=temp,
                    loss=[t.item() for t in terms],
                    gram=gram(terms, params),
                )
            )
        del logits, terms
        print(j, rows[-1]["loss"], flush=True)
    save(out / "gradients.json", rows)
    save(out / "controls.json", curves)
    save(out / "summary.json", summarize(curves, rows, cfg))
    bm = cfg.benchmark
    torch.cuda.reset_peak_memory_stats()
    times = []
    for i in range(bm.warmup + bm.repeats):
        b = batches[i % len(batches)]
        model.zero_grad(set_to_none=True)
        torch.cuda.synchronize()
        start = time.perf_counter()
        p, v, ce = components(model, b, predict(model, b), bm.temperature, settings)
        (p + bm.change * v + bm.ce * ce).backward()
        torch.cuda.synchronize()
        if i >= bm.warmup:
            times.append(time.perf_counter() - start)
    if cfg.replay:
        for name, dataset in [("train", train), ("val", ds)]:
            results = replay(cfg, model, dataset, settings, name == "train")
            assert len(results["rows"]) == info[name]["steps"]
            save(out / f"replay_{name}.json", results)
            if len(dataset.fingerprints) != len(dataset.clip_ids):
                raise ValueError("未完成逐片校验")
            save(out / f"inputs_{name}.json", dataset.fingerprints)
            print(name, results["seconds"], flush=True)
    save(out / "whole.json", whole_clips(cfg, model, ds, settings))
    if any(p._version != v for p, v in zip(params, trainable_versions, strict=True)):
        raise ValueError("权重变化")
    if any(not torch.equal(v, frozen[k]) for k, v in model.vqvae.state_dict().items()):
        raise ValueError("E100 漂移")
    save(
        out / "benchmark.json",
        dict(
            seconds=times,
            allocated=torch.cuda.max_memory_allocated(),
            reserved=torch.cuda.max_memory_reserved(),
        ),
    )
    print(out)


if __name__ == "__main__":
    main()
