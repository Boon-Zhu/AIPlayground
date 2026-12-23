"""Issue #11，冻结试跑检查点，整片解码、概率与历史干预。"""

import hashlib
import json
from pathlib import Path

import hydra
import numpy as np
import torch
from omegaconf import OmegaConf
from scripts.experiments.stage2_pilot import CachedDataset, batch, inputs, predict
from src.data.fingerprints import file_sha256
from src.training.train_transformer import build_model


def runs(x):
    edges = np.r_[0, np.flatnonzero(np.diff(x)) + 1, len(x)]
    return list(zip(edges[:-1], np.diff(edges)))


def onset(x, n):
    return next((int(i) for i, k in runs(x) if k >= n), -1)


def variants(c, free):
    plans = [("free", 0, 0, 0)]
    for mode in ("full", "top_k", "top_p", "ras"):
        plans.extend((mode, s, 0, 0) for s in c.seeds)
    plans.extend((f"prefix_{p}", 0, 0, p) for p in c.prefixes if p < len(free))
    start = onset(free, c.sustained)
    after = start + c.sustained
    if start >= 0 and after + c.inject < len(free):
        plans.append(("inject", 0, after, after + c.inject))
    return plans


def choose(logits, history, mode, rng, c):
    p = torch.softmax(logits, -1)
    if mode == "full":
        return torch.multinomial(p, 1, generator=rng)
    values, indices = p.sort(descending=True)
    if mode == "top_k":
        values = values[:, : c.top_k]
    else:
        values = values.masked_fill(values.cumsum(1) - values >= c.top_p, 0)
    candidate = indices.gather(1, torch.multinomial(values, 1, generator=rng))
    if mode == "ras" and history.shape[1]:
        ratio = (history[:, -c.window :] == candidate).float().mean(1, keepdim=True)
        candidate = torch.where(
            ratio > c.threshold, torch.multinomial(p, 1, generator=rng), candidate
        )
    return candidate


def generate(m, b, c, plans, clip):
    device = b["codes"].device
    count = len(plans)
    audio = m.audio_encoder(b["audio_features"])
    memory = torch.cat(
        [
            m.text_encoder(b["text"]).to(audio.dtype),
            m.alignment(b["timestamps"]).to(audio.dtype),
        ],
        1,
    )
    mask = b["memory_mask"]
    code = m.start[None, None].expand(count, 1, -1)
    history = b["codes"].new_empty(count, 0)
    forced = torch.zeros((count, b["codes"].size(1)), device=device, dtype=torch.bool)
    for j, (_, _, lo, hi) in enumerate(plans):
        forced[j, lo:hi] = True
    generators = [
        torch.Generator(device=device).manual_seed(
            int.from_bytes(
                hashlib.sha256(f"{clip}/{s}".encode()).digest()[:8], "little"
            )
        )
        for s in c.seeds
    ]
    # 各策略在同一片段使用相同的种子集合。
    groups = {}
    for mode in ("full", "top_k", "top_p", "ras"):
        groups[mode] = [g.clone_state() for g in generators]
    scores = []
    for t in range(b["codes"].size(1)):
        h = m.fusion(
            audio.expand(count, -1, -1),
            code,
            memory.expand(count, -1, -1),
            memory_key_padding_mask=mask.expand(count, -1)
            if mask is not None
            else None,
        )
        logits = m.code_head(h[:, -1])
        scores.append(logits)
        ids = logits.argmax(-1, keepdim=True)
        for j, (mode, seed, _, _) in enumerate(plans):
            if mode in groups:
                ids[j : j + 1] = choose(
                    logits[j : j + 1],
                    history[j : j + 1],
                    mode,
                    groups[mode][c.seeds.index(seed)],
                    c,
                )
        ids = torch.where(forced[:, t : t + 1], b["codes"][:, t : t + 1], ids)
        history = torch.cat([history, ids], 1)
        code = torch.cat(
            [code, m.code_proj(m.vqvae.quantizer.decode_from_codes(ids))], 1
        )
    return history, torch.stack(scores, 1)


@hydra.main(
    version_base=None, config_path="../../configs", config_name="training/stage2_abc"
)
@torch.inference_mode()
def main(conf):
    c = conf.abc
    cfg = OmegaConf.load(Path(conf.output) / "config.json")
    digest = hashlib.sha256(
        json.dumps(OmegaConf.to_container(cfg), sort_keys=True).encode()
    ).hexdigest()
    events = [
        json.loads(x)
        for x in (Path(conf.output) / "events.jsonl").read_text().splitlines()
    ]
    hashes = {r["path"]: r["sha256"] for r in events if r["event"] == "checkpoint"}
    if (
        file_sha256(Path(cfg.proposal.vqvae_checkpoint))
        != cfg.proposal.checkpoint_sha256
    ):
        raise ValueError("E100 指纹漂移")
    _, ids, rows = next(x for x in inputs(cfg) if x[0] == "val")
    ds = CachedDataset(cfg, ids, rows)
    clips = []
    for source, n in cfg.proposal.evaluation.whole_clips.items():
        clips.extend([i for i in ids if i.startswith(source + "_")][:n])
    ds.windows = [(ids.index(i), 0) for i in clips]
    root = Path(c.raw)
    root.mkdir(parents=True, exist_ok=False)
    OmegaConf.save(conf, root / "settings.yaml", resolve=True)
    m = build_model(cfg).to(cfg.device)
    m._materialize_frozen_encoders()
    for epoch in c.epochs:
        ck = Path(cfg.checkpoints) / f"epoch_{epoch}.pt"
        if file_sha256(ck) != hashes[str(ck)]:
            raise ValueError(ck)
        state = torch.load(ck, map_location="cpu", weights_only=True)
        if state["contract"] != digest or not state["exploratory"]:
            raise ValueError("试跑配置不符")
        m.load_state_dict(state["model"])
        m.eval()
        old = Path(cfg.curves) / f"whole_{epoch}"
        if set(clips) != {f.stem for f in old.glob("*.npz")}:
            raise ValueError("范围变化")
        out = root / str(epoch)
        out.mkdir()
        for j, i in enumerate(clips):
            ds.seq_len = ds._clip_T[i]
            b = batch([ds[j]], cfg.device)
            with np.load(old / f"{i}.npz") as base:
                teacher = predict(m, b)[0]
                for x, key in [
                    (b["codes"][0], "target_codes"),
                    (teacher.argmax(-1), "teacher_codes"),
                    (b["blendshape"][0], "gt"),
                ]:
                    np.testing.assert_array_equal(x.cpu().numpy(), base[key])
                if not base["mask"].all():
                    raise ValueError(i)
                plans = variants(c, base["free_codes"])
                codes, logits = generate(m, b, c, plans, i)
                np.testing.assert_array_equal(
                    codes[0].cpu().numpy(), base["free_codes"]
                )
                y = torch.cat([m.decode_codes(row[None]) for row in codes])
                np.testing.assert_allclose(y[0].cpu().numpy(), base["free"], atol=1e-5)
                if not all(torch.isfinite(x).all() for x in (teacher, logits, y)):
                    raise ValueError(i)
                np.savez(
                    out / f"{i}.npz",
                    plans=json.dumps(plans),
                    codes=codes.cpu().numpy(),
                    y=y.cpu().numpy(),
                    teacher=teacher.cpu().numpy(),
                    logits=logits.cpu().numpy(),
                )
            print(epoch, j, i, flush=True)


if __name__ == "__main__":
    main()
