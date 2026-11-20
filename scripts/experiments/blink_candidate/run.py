"""冻结单候选协议后并行运行合成CPU反例，保留独立硬事件结果。"""

from __future__ import annotations

import concurrent.futures
import hashlib
import json
import multiprocessing
import os
from pathlib import Path
import resource
import sys
import time
from typing import Any

import hydra
import numpy as np
from omegaconf import DictConfig, OmegaConf
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from scripts.experiments.blink_candidate.candidate import BlinkTemplateCandidate
from src.blendshape import BLENDSHAPE_NAMES
from src.data.blink_references import (
    BlinkDetectionSettings,
    build_blink_source_reference,
)
from src.inference.blink_evaluation import (
    BlinkEvaluationProtocol,
    evaluate_blink_source,
)


def fixture(
    name: str, config: dict[str, Any]
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """预注册有限反例；参数仅由冻结YAML读取。"""
    c = config["fixtures"]
    n = c["frame_count"]
    gt = np.zeros((n, len(BLENDSHAPE_NAMES)), dtype=np.float32)
    eyes = [BLENDSHAPE_NAMES.index(x) for x in ("eyeBlinkLeft", "eyeBlinkRight")]
    gt[:, eyes] = c["baseline"]

    def blink(
        array: np.ndarray,
        center: float,
        *,
        amp: float | None = None,
        width: float | None = None,
        hold: float | None = None,
        close_scale: float = 1.0,
        recover_scale: float = 1.0,
    ) -> None:
        w = c["half_width"] if width is None else width
        h = c["plateau_frames"] if hold is None else hold
        a = c["amplitude"] if amp is None else amp
        points = [
            center - h / 2 - w * close_scale,
            center - h / 2,
            center + h / 2,
            center + h / 2 + w * recover_scale,
        ]
        values = np.interp(np.arange(n), points, [c["baseline"], a, a, c["baseline"]])
        for eye in eyes:
            array[:, eye] = np.maximum(array[:, eye], values)

    blink(gt, c["centers"][0])
    pred = gt.copy()
    statuses = ["reliable"] * n
    if name == "shifted":
        pred[:, eyes] = c["baseline"]
        blink(pred, c["centers"][0] + c["shift_frames"])
    elif name == "low_amplitude":
        pred[:, eyes] *= c["amplitude_scale"]
    elif name == "missing":
        pred[:, eyes] = c["baseline"]
    elif name in ("extra_one", "extra_two"):
        blink(pred, c["centers"][1])
        if name == "extra_two":
            blink(pred, n - c["half_width"] - 1, width=c["half_width"] / 2, hold=0)
    elif name == "missing_eye":
        pred[:, eyes[1]] = c["baseline"]
    elif name == "long_closure":
        pred[:, eyes] = c["baseline"]
        blink(pred, c["centers"][0], width=c["long_half_width"])
    elif name == "no_recovery":
        pred[c["centers"][0] :, eyes] = c["amplitude"]
    elif name == "merged_events":
        blink(gt, c["centers"][1])
        pred = gt.copy()
        pred[c["centers"][0] : c["centers"][1] + 1, eyes] = c["amplitude"]
    elif name == "explicit_none":
        gt[:, eyes] = c["baseline"]
        pred = gt.copy()
    elif name == "unknown_boundary":
        statuses[: c["centers"][0]] = ["unknown"] * c["centers"][0]
        pred[: c["centers"][0], eyes] = c["amplitude"]
    elif name == "all_closed":
        pred[:, eyes] = c["amplitude"]
    elif name == "outside_window":
        blink(gt, c["centers"][1])
        pred[:, eyes] = c["baseline"]
        blink(pred, c["centers"][1])
    elif name in ("closing_short", "holding_short", "recovery_short"):
        pred[:, eyes] = c["baseline"]
        blink(
            pred,
            c["centers"][0],
            close_scale=0.5 if name == "closing_short" else 1.0,
            recover_scale=0.5 if name == "recovery_short" else 1.0,
            hold=0.0 if name == "holding_short" else c["plateau_frames"],
        )
    elif name == "swapped_events":
        blink(gt, c["centers"][1], amp=c["amplitude"] * 0.7)
        pred[:, eyes] = c["baseline"]
        blink(pred, c["centers"][0], amp=c["amplitude"] * 0.7)
        blink(pred, c["centers"][1])
    elif name == "wavy":
        for eye in eyes:
            gt[c["centers"][0] - 1 : c["centers"][0] + 2, eye] -= c["wavy_amplitude"]
        pred = gt.copy()
    return gt, pred, statuses


def evaluate_one(task: tuple[str, dict[str, Any]]) -> dict[str, Any]:
    name, config = task
    torch.set_num_threads(int(config["threads_per_worker"]))
    torch.manual_seed(int(config["optimization"]["seed"]))
    started = time.monotonic()
    gt, pred, statuses = fixture(name, config)
    source = build_blink_source_reference(
        clip_id=name,
        sequence=gt,
        evidence_statuses=statuses,
        fps=config["fixtures"]["fps"],
        settings=BlinkDetectionSettings(**config["detection"]),
        rule_version=config["version"],
    )
    candidate = BlinkTemplateCandidate(gt, source, statuses, config["candidate"])
    protocol = BlinkEvaluationProtocol(**config["evaluation"])
    initial_hard = evaluate_blink_source(
        gt, pred, source=source, evidence_statuses=statuses, protocol=protocol
    )
    value = torch.tensor(pred, requires_grad=True)
    initial = candidate(value)
    initial["total"].backward()
    assert value.grad is not None
    gradient = value.grad.detach().clone()
    finite = bool(torch.isfinite(gradient).all())
    unknown = torch.tensor([s != "reliable" for s in statuses])
    unknown_gradient = float(gradient[unknown].abs().max()) if unknown.any() else 0.0
    other = [
        i
        for i, n in enumerate(BLENDSHAPE_NAMES)
        if n not in ("eyeBlinkLeft", "eyeBlinkRight")
    ]
    other_gradient = float(gradient[:, other].abs().max())
    optimizer = torch.optim.Adam(
        [value], lr=float(config["optimization"]["learning_rate"])
    )
    history = []
    for step in range(int(config["optimization"]["steps"])):
        optimizer.zero_grad()
        losses = candidate(value)
        losses["total"].backward()
        if not torch.isfinite(value.grad).all():
            raise ValueError("nonfinite gradient")
        optimizer.step()
        with torch.no_grad():
            value.clamp_(0.0, 1.0)
        history.append(float(losses["total"].detach()))
    final = candidate(value)
    final_hard = evaluate_blink_source(
        gt,
        value.detach().numpy(),
        source=source,
        evidence_statuses=statuses,
        protocol=protocol,
    )
    return {
        "name": name,
        "pid": os.getpid(),
        "elapsed_seconds": time.monotonic() - started,
        "peak_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        "initial_soft": {k: float(v.detach()) for k, v in initial.items()},
        "final_soft": {k: float(v.detach()) for k, v in final.items()},
        "gradient_finite": finite,
        "gradient_norm": float(gradient.norm()),
        "unknown_gradient_max": unknown_gradient,
        "other_channel_gradient_max": other_gradient,
        "initial_hard": initial_hard,
        "final_hard": final_hard,
        "soft_history": history,
    }


@hydra.main(config_path="../../../configs", config_name="config", version_base="1.3")
def main(cfg: DictConfig) -> None:
    """先冻结，随后运行，拒绝覆盖和事后更改规则。"""
    config = OmegaConf.to_container(cfg.training.blink_candidate, resolve=True)
    assert isinstance(config, dict)
    config = {str(k): v for k, v in config.items()}
    output = Path(str(config["output_dir"]))
    output.mkdir(parents=True, exist_ok=False)
    files = [
        Path(__file__),
        Path(__file__).with_name("candidate.py"),
        Path(".scratch/loss-design/PROTOCOL-12-2026-11-07.md"),
        Path("configs/training/blink_candidate.yaml"),
    ]
    frozen = {
        "config": config,
        "source_sha256": {
            str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in files
        },
        "started_unix": time.time(),
        "pid": os.getpid(),
        "cpu_affinity": sorted(os.sched_getaffinity(0)),
    }
    (output / "frozen.json").write_text(
        json.dumps(frozen, ensure_ascii=False, indent=2)
    )
    print(
        json.dumps(
            {
                "started": True,
                "pid": os.getpid(),
                "workers": config["workers"],
                "cpu_affinity": frozen["cpu_affinity"],
            }
        ),
        flush=True,
    )
    results = []
    ctx = multiprocessing.get_context("spawn")
    with concurrent.futures.ProcessPoolExecutor(
        max_workers=int(config["workers"]), mp_context=ctx
    ) as pool:
        tasks = {
            pool.submit(evaluate_one, (name, config)): name
            for name in config["fixtures"]["variants"]
        }
        for future in concurrent.futures.as_completed(tasks):
            row = future.result()
            results.append(row)
            (output / (row["name"] + ".json")).write_text(
                json.dumps(row, ensure_ascii=False, indent=2)
            )
            print(
                json.dumps(
                    {
                        "fixture": row["name"],
                        "pid": row["pid"],
                        "initial_hard": row["initial_hard"]
                        .get("stage2", {})
                        .get("penalty"),
                        "final_hard": row["final_hard"]
                        .get("stage2", {})
                        .get("penalty"),
                        "seconds": row["elapsed_seconds"],
                        "rss_kib": row["peak_rss_kib"],
                    }
                ),
                flush=True,
            )
    by_name = {r["name"]: r for r in results}
    tol = float(config["acceptance"]["numerical_tolerance"])
    failures = []
    for r in results:
        if (
            not r["gradient_finite"]
            or r["unknown_gradient_max"] > tol
            or r["other_channel_gradient_max"] > tol
        ):
            failures.append(r["name"] + ": gradient contract")
        a = r["initial_hard"].get("stage2", {}).get("penalty")
        b = r["final_hard"].get("stage2", {}).get("penalty")
        if a is None or b is None:
            failures.append(r["name"] + ": unavailable hard evaluation")
        elif b > a + tol:
            failures.append(r["name"] + ": hard regression")
        elif r["name"] in config["fixtures"]["impaired"] and (a <= tol or b >= a - tol):
            failures.append(r["name"] + ": impaired hard not improved")
    ranking = [
        by_name[n]["initial_soft"]["total"]
        for n in ("extra_one", "missing", "extra_two")
    ]
    if not ranking[0] < ranking[1] < ranking[2]:
        failures.append("count ordering violated")
    # 整段持续闭眼不可逐GT窗口被解释成两个独立预测；观察硬匹配不得豁免。
    decision = {
        "candidate": config["version"],
        "status": "no_adoptable_candidate"
        if failures
        else "fixture_pass_requires_semantic_review",
        "failures": failures,
        "count_ordering_values": ranking,
        "scope": "synthetic_direct_prediction_optimization_not_real_model_training",
        "frozen_sha256": hashlib.sha256(
            (output / "frozen.json").read_bytes()
        ).hexdigest(),
    }
    (output / "decision.json").write_text(
        json.dumps(decision, ensure_ascii=False, indent=2)
    )
    print(json.dumps(decision, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
