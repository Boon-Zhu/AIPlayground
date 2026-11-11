"""将阶段 1 固定数据准入与数值 loss 标定资产分离。"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from omegaconf import DictConfig


def configured_stage1_files(cfg: DictConfig) -> tuple[list[str], list[str]]:
    """消费哈希绑定的 split 和 admitted 清单；绝不退回随机划分。"""
    raw = cfg.training.get("data_scope")
    if raw is None:
        raise ValueError("真实原时间监督必须提供 training.data_scope")
    loaded = {}
    for name in ("splits", "scope"):
        path = Path(str(raw.get(f"{name}_file", "")))
        expected = raw.get(f"{name}_sha256")
        if not isinstance(expected, str) or len(expected) != 64 or not path.is_file():
            raise ValueError(f"{name} 缺少有效文件或 SHA256")
        data = path.read_bytes()
        if hashlib.sha256(data).hexdigest() != expected:
            raise ValueError(f"{name} SHA256 不匹配")
        loaded[name] = json.loads(data)
    splits = loaded["splits"]
    if not isinstance(splits, dict) or set(splits) != {"train", "val", "test"}:
        raise ValueError("splits 必须完整包含 train/val/test")
    seen: set[str] = set()
    for key, ids in splits.items():
        if not isinstance(ids, list) or any(
            not isinstance(clip, str)
            or not clip
            or clip in {".", ".."}
            or Path(clip).name != clip
            or "\\" in clip
            for clip in ids
        ):
            raise ValueError(f"{key} 片段 ID 无效")
        if len(ids) != len(set(ids)) or seen.intersection(ids):
            raise ValueError("split 包含重复或跨划分片段")
        seen.update(ids)
    scope = loaded["scope"]
    if (
        not isinstance(scope, dict)
        or scope.get("schema_version") != "loss-calibration-scope/v1"
        or scope.get("split") != "train"
        or scope.get("admission_version") != raw.get("admission_version")
    ):
        raise ValueError("scope 版本或准入身份不匹配")
    clips = scope.get("clips")
    if not isinstance(clips, dict) or any(
        not isinstance(value, dict) for value in clips.values()
    ):
        raise ValueError("scope clips 必须是状态映射")
    admitted = {
        name for name, item in clips.items() if item.get("status") == "admitted"
    }
    if not admitted or admitted != set(splits["train"]):
        raise ValueError("scope admitted IDs 与 train split 不一致")
    root = Path(str(cfg.training.data_dir))
    result = []
    for key in ("train", "val"):
        paths = [root / clip / f"{clip}_blendshape.npy" for clip in splits[key]]
        if any(not path.is_file() for path in paths):
            raise ValueError(f"{key} split 中存在缺失 Blendshape 文件")
        result.append([str(path) for path in paths])
    return result[0], result[1]
