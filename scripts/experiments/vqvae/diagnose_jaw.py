"""冻结权重的单通道干预、连续解码及损失对照。"""

import csv
import json
from pathlib import Path

import hydra
import numpy as np
import torch
from omegaconf import DictConfig, OmegaConf

from scripts.experiments.vqvae.dimensions import corr
from scripts.experiments.vqvae.screen import screen
from src.blendshape import BLENDSHAPE_NAMES
from src.data.fingerprints import file_sha256
from src.data.missing_evidence import EvidenceStatusCode
from src.models.vq_vae import VQVAE
from src.training.dense_original_time import (
    configured_dense_supervision,
    dense_original_time_loss,
)


def probe(model, x, ch, settings):
    j = BLENDSHAPE_NAMES.index(ch)
    gt = x[0, :, j].numpy()
    flat = x.clone()
    flat[:, :, j] = x[:, :, j].mean()
    base = model(x)
    alt = model(flat)
    z = base["latent"]
    cont = model.decoder(z)[0, :, j].numpy()
    pred = base["reconstructed"][0, :, j].numpy()
    torch.testing.assert_close(
        model.decode_from_codes(base["code_indices"]),
        base["reconstructed"],
        atol=1e-5,
        rtol=1e-5,
    )

    def loss(y):
        terms = dense_original_time_loss(
            dict(base, reconstructed=y),
            x,
            torch.tensor([len(gt)]),
            torch.ones((1, len(gt)), dtype=torch.bool),
            torch.full((1, len(gt)), int(EvidenceStatusCode.RELIABLE)),
            settings,
        )
        return float(terms["dense_position"] + terms["dense_change"])

    fixed = base["reconstructed"].clone()
    fixed[:, :, j] = x[:, :, j]
    full = loss(base["reconstructed"])
    return dict(
        channel=ch,
        gt_range=np.ptp(gt),
        r=corr(gt, pred),
        continuous_r=corr(gt, cont),
        mae=np.abs(gt - pred).mean(),
        continuous_mae=np.abs(gt - cont).mean(),
        codes=base["code_indices"].numel(),
        changed=int((base["code_indices"] != alt["code_indices"]).sum()),
        latent_shift=float((z - alt["latent"]).square().mean().sqrt()),
        continuous_shift=float(
            np.abs(model.decoder(alt["latent"])[0, :, j].numpy() - cont).mean()
        ),
        discrete_shift=float(
            np.abs(alt["reconstructed"][0, :, j].numpy() - pred).mean()
        ),
        loss_share=(full - loss(fixed)) / full,
    )


@hydra.main(
    version_base=None,
    config_path="../../../configs/training",
    config_name="vqvae_jaw_diagnosis",
)
@torch.inference_mode()
def main(cfg: DictConfig):
    root = Path(cfg.evidence)
    m = json.loads((root / "manifest.json").read_text())
    assert (
        file_sha256(root / "predictions.csv")
        == m["sha256"][str(root / "predictions.csv")]
    )
    for files in m["sources"].values():
        assert all(file_sha256(Path(p)) == h for p, h in files.items())
    run = OmegaConf.load(
        Path("outputs/runs/vqvae") / cfg.run_id / "control/attempt_1/resolved.yaml"
    )
    settings = configured_dense_supervision(run)
    model = VQVAE(run.model).eval()
    old = {
        (r["clip"], r["channel"], int(r["epoch"])): r
        for r in csv.DictReader((root / "predictions.csv").open())
    }
    human = list(csv.DictReader((root / "human_20261220.csv").open()))
    results = []
    replay = []
    for epoch, name in [(91, "best.pt"), (100, "vqvae_final.pt")]:
        state = torch.load(
            Path("checkpoints") / cfg.run_id / "vqvae" / name,
            map_location="cpu",
            weights_only=True,
        )
        model.load_state_dict(state.get("model_state_dict", state))
        for n, (clip, channels) in enumerate(m["cases"].items(), 1):
            path = Path(cfg.root) / clip
            x = torch.from_numpy(
                np.load(path / f"{clip}_blendshape.npy").astype("float32")
            )[None]
            assert (
                json.loads((path / f"{clip}_blendshape_evidence.json").read_text())[
                    "frame_status"
                ]
                == ["reliable"] * x.shape[1]
            )
            for ch in cfg.channels:
                result = probe(model, x, ch, settings)
                assert np.isclose(result["mae"], float(old[clip, ch, epoch]["mae"]))
                results.append(dict(sample=n, clip=clip, epoch=epoch, **result))
            y = model(x)["reconstructed"]
            for i, ch in enumerate(channels, 1):
                j = BLENDSHAPE_NAMES.index(ch)
                r = screen(
                    x[0, :, j].numpy().astype(float),
                    y[0, :, j].numpy().astype(float),
                    cfg.window_frames,
                    cfg.rules,
                )
                h = next(row for row in human if row["id"] == f"{n}.{i}")
                assert h["channel"] == ch and np.isclose(
                    r["mae"], float(old[clip, ch, epoch]["mae"])
                )
                ref = {
                    "可接受": "常规",
                    "勉强通过": "低优先",
                    "优先复核": "优先",
                    "需关注": "关注",
                }[h[f"E{epoch}"]]
                replay.append(
                    dict(
                        id=h["id"],
                        epoch=epoch,
                        channel=ch,
                        reference=ref,
                        v1=old[clip, ch, epoch]["level"],
                        **r,
                    )
                )
    dest = Path(cfg.output)
    dest.mkdir(parents=True, exist_ok=False)
    for file, rows in [("diagnosis", results), ("replay", replay)]:
        with (dest / f"{file}.csv").open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)


if __name__ == "__main__":
    main()
