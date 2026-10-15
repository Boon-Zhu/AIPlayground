"""Hydra 影片扩容命令入口。"""

from __future__ import annotations

import json
import logging
import shutil
from pathlib import Path

import hydra
from omegaconf import DictConfig

from .export import Publisher
from .records import write_json
from .runner import STAGES, FilmRunner


def execute(cfg: DictConfig) -> int:
    """返回 0 完成、2 人工等待、3 部分失败、1 共用失败。"""
    if cfg.pipeline.film_expansion.action == "init":
        path = Path(str(cfg.pipeline.film_expansion.manifest))
        if cfg.pipeline.film_expansion.manifest is None or path.exists():
            raise ValueError("init 需要指定尚不存在的 manifest 路径")
        write_json(
            path,
            {
                "film_id": "film_001",
                "source_version": "",
                "video_path": "",
                "script_path": "",
                "selected_characters": [],
                "subtitle_roi": None,
            },
        )
        print(f"已生成输入模板: {path}")
        return 0
    runner = FilmRunner(cfg)
    action = str(runner.cfg.action)
    if action == "review-import":
        if runner.cfg.review_kind is None or runner.cfg.review_file is None:
            raise ValueError("请指定 review_kind 与 review_file")
        runner.reviews.import_file(
            str(runner.cfg.review_kind), Path(str(runner.cfg.review_file))
        )
    elif action == "status":
        pass
    elif action == "clean":
        files = [
            p
            for folder in ("audio", "staging")
            for p in (runner.root / folder).rglob("*")
            if p.is_file()
        ]
        print(json.dumps({"clean_files": [str(p) for p in files]}, ensure_ascii=False))
        if runner.cfg.clean_confirm:
            for folder in ("audio", "staging"):
                path = runner.root / folder
                if path.exists():
                    shutil.rmtree(path)
    elif action == "export":
        runner.run_stage("export")
    elif action == "review-export":
        stages = {
            "text": "match",
            "cluster": "identify",
            "naming_batch": "identify",
            "cut": "select",
            "clip": "annotate",
            "clip_batch": "annotate",
        }
        kind = str(runner.cfg.review_kind)
        if kind not in stages:
            raise ValueError(f"请指定有效 review_kind: {list(stages)}")
        runner.run_stage(stages[kind])
    elif action == "stage":
        runner.run_stage(str(runner.cfg.stage))
    elif action == "run":
        # 发布日志优先恢复，即使阶段缓存之前已写好。
        Publisher(Path(str(runner.cfg.export_root)) / runner.film_id).recover()
        for stage in STAGES:
            runner.run_stage(stage)
    else:
        raise ValueError(f"未知动作: {action}")
    status = runner.status()
    print(json.dumps(status, ensure_ascii=False, indent=2))
    if (
        any(r.get("status") == "failed" for r in runner.state.rows.values())
        or any(status.get(k, {}).get("errors", 0) for k in ("timeline", "clips"))
        or status.get("export", {}).get("failures")
    ):
        return 3
    if any(status.get(k, {}).get("pending", 0) for k in ("timeline", "clips")):
        return 2
    if status.get("cuts_pending"):
        return 2
    if status.get("identity", {}).get("pending_candidates"):
        return 2
    identity = runner.root / "faces" / "identity.json"
    if identity.exists() and any(
        r.get("naming_status") == "pending"
        for r in runner.load("faces/identity.json")["candidates"]
        if r["status"] == "usable"
    ):
        return 2
    return 0


@hydra.main(
    config_path=str(Path(__file__).resolve().parents[3] / "configs"),
    config_name="config",
    version_base="1.3",
)
def main(cfg: DictConfig) -> None:
    """配置组合沿用项目四个 Hydra 组，不自动执行 preprocess。"""
    try:
        code = execute(cfg)
    except Exception:
        logging.getLogger(__name__).exception("影片扩容共用失败")
        code = 1
    raise SystemExit(code)
