"""阶段 2 启动门：重算冻结 VQ 准入，并绑定实际权重和离散码缓存。"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from omegaconf import DictConfig
from src.models.vq_vae import VQVAE

from src.data.fingerprints import file_sha256
from src.inference.vqvae_admission import run_admission


def require_vq_admission(
    cfg: DictConfig, *, coverage: dict[str, Any] | None = None
) -> dict[str, Any]:
    """正式数据启动前验证资产并重算三态结果；不消费自报通过布尔值。"""
    gate = cfg.training.transformer.get("vq_gate")
    if gate is None or not gate.get("manifest") or not gate.get("sha256"):
        raise ValueError("阶段 2 缺少冻结 VQ 准入清单及指纹")
    path = Path(str(gate.manifest))
    if file_sha256(path) != str(gate.sha256):
        raise ValueError("VQ 准入清单指纹漂移")
    manifest = json.loads(path.read_text())
    checkpoint = Path(str(cfg.training.transformer.vqvae_checkpoint))
    if file_sha256(checkpoint) != manifest["checkpoint"]["sha256"]:
        raise ValueError("阶段 2 实际权重与 VQ 准入权重不一致")
    if any(cfg.model.get(k) != v for k, v in manifest["model"].items()):
        raise ValueError("阶段 2 模型配置与 VQ 准入不一致")
    out = Path(str(cfg.training.output_dir)) / "stage2_vq_preflight"
    result = run_admission(path, out)
    report = json.loads((out / "vqvae_admission.json").read_text())
    if coverage is not None:
        coverage.update(
            report=str(out / "vqvae_admission.json"),
            status=report["status"],
            checks=report["coverage"],
            manifest_sha256=report["manifest_sha256"],
            checkpoint_sha256=report["checkpoint_sha256"],
            cache_manifest=manifest["cache_manifest"]["path"],
        )
    if result != 0 or report["status"] != "pass":
        raise ValueError(
            f"VQ 未准入: {report['status']}；记录见 {out / 'vqvae_admission.json'}"
        )
    cache_path = Path(manifest["cache_manifest"]["path"])
    # run_admission 已校验缓存清单指纹；训练实际消费的文件还须逐项核对。
    return json.loads(cache_path.read_text())


def require_cache_binding(
    cache: dict[str, Any],
    data_root: Path,
    clip_ids: list[str],
    *,
    coverage: dict[str, Any] | None = None,
) -> None:
    """核对全部纳入 Dataset 的片段；记录实际比对及独立的文件错误。"""
    rows = cache["clips"]
    passed: list[str] = []
    errors: list[str] = []
    compared = {"blendshape": 0, "codes": 0}
    if coverage is not None:
        coverage.update(
            requested_clip_ids=clip_ids,
            passed_clip_ids=passed,
            compared_files=compared,
            issues=errors,
        )
    for clip_id in clip_ids:
        row = rows.get(clip_id)
        if row is None:
            errors.append(f"{clip_id}: VQ 缓存清单缺少训练消费片段")
            continue
        previous_errors = len(errors)
        for suffix, key in (
            ("blendshape", "ground_truth_sha256"),
            ("codes", "codes_sha256"),
        ):
            path = data_root / clip_id / f"{clip_id}_{suffix}.npy"
            try:
                expected = row[key]
                actual = file_sha256(path)
            except (OSError, KeyError, TypeError) as exc:
                errors.append(f"{path}: {type(exc).__name__}: {exc}")
                continue
            compared[suffix] += 1
            if actual != expected:
                errors.append(f"{clip_id}: 实际 {suffix} 缓存指纹不匹配 ({path})")
        if len(errors) == previous_errors:
            passed.append(clip_id)
    if errors:
        raise ValueError("\n".join(errors))


def require_resume_vq_binding(vqvae: VQVAE, state: dict[str, Any]) -> None:
    """恢复模型不能用另一份 VQ 参数或 EMA buffer 覆盖已准入权重。"""
    import torch

    expected = vqvae.state_dict()
    actual = {
        k.removeprefix("vqvae."): v for k, v in state.items() if k.startswith("vqvae.")
    }
    if set(actual) != set(expected) or any(
        not isinstance(actual[k], torch.Tensor)
        or actual[k].dtype != value.dtype
        or actual[k].shape != value.shape
        or not torch.equal(actual[k].cpu(), value.cpu())
        for k, value in expected.items()
    ):
        raise ValueError("resume 的 VQ 权重或 buffer 与当前准入不一致")
