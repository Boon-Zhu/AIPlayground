"""生成并校验训练尺度标定资产。

该入口只读取显式 train split 中获准标定的片段。验证/测试 split 不加载；
真实路径、跨度和下限必须通过 Hydra 显式覆盖。
"""

from __future__ import annotations

import sys
from pathlib import Path

import hydra
from omegaconf import DictConfig

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.training.loss_scale_calibration import (
    build_loss_scale_calibration,
    load_loss_scale_calibration,
    write_loss_scale_calibration,
)


def _required_path(value: object, *, name: str) -> Path:
    if value is None or not str(value).strip():
        raise ValueError(f"calibration.{name} 必须显式提供")
    path = Path(str(value))
    if not path.is_file() and name != "data_root":
        raise FileNotFoundError(f"calibration.{name} 不存在: {path}")
    if name == "data_root" and not path.is_dir():
        raise FileNotFoundError(f"calibration.data_root 不存在: {path}")
    return path


@hydra.main(
    config_path="../configs/training",
    config_name="loss_calibration",
    version_base="1.3",
)
def main(cfg: DictConfig) -> None:
    """Hydra CLI：构建资产、原子落盘、立即回读结构校验。"""
    options = cfg.calibration
    data_root = _required_path(options.data_root, name="data_root")
    splits_path = _required_path(options.splits_file, name="splits_file")
    scope_path = _required_path(options.scope_file, name="scope_file")
    output_path = Path(str(options.output_file))
    if not options.spans:
        raise ValueError("calibration.spans 不能为空")

    asset = build_loss_scale_calibration(
        data_root=data_root,
        splits_path=splits_path,
        scope_path=scope_path,
        spans=options.spans,
        quantiles=options.quantiles,
        endpoint_scale_floor=options.endpoint_scale_floor,
        activity_reference_floor=options.activity_reference_floor,
        provisional_quantile=options.provisional_quantile,
    )
    written = write_loss_scale_calibration(output_path, asset)
    loaded = load_loss_scale_calibration(written)
    print(
        f"标定资产: {written} "
        f"(status={loaded.payload['coverage']['scope_status']}, "
        f"admitted={loaded.payload['coverage']['admitted_clip_count']}, "
        f"pending={loaded.payload['coverage']['pending_clip_count']})"
    )


if __name__ == "__main__":
    main()
