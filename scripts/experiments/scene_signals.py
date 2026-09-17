"""场景聚合「信号法」基线：不依赖剧本，仅用画面/人脸簇推断场景边界。

对照目的：`scripts/experiments/script_match.py` 用剧本（有真值 `0015`）测出
边界精确率 94% / 召回 80%。本脚本用**同样的真值、同样的评测口径**测信号法的上限，
回答「在没有剧本时，信号法能做到多少」以及「是否值得为它投入」。

信号（全部按**窗口**聚合，不用相邻帧，避免把「换镜头」当成「换场」）：

- `setting_break`：左右各 5 片段「首末帧颜色分布均值」的 1−余弦（布景/光调是否变了）；
- `participant_break`：左右各 5 片段「出场人脸簇集合」的 Jaccard 距离（人是否换了一批）；
- `shot_continuity`：相邻两片段「末帧 vs 首帧」相似度，仅作**负向**证据
  （同镜头倾向同场，但换镜头不代表换场）。

用法：
    python scripts/experiments/scene_signals.py prep --family cs2_video_0015
    python scripts/experiments/scene_signals.py features --family cs2_video_0015
    python scripts/experiments/scene_signals.py eval --family cs2_video_0015
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

RAW = Path("data/raw")
OUT = Path("data/context/cs2_video/experiments")
TRUTH = Path("data/context/cs2_video/human_scene_grouping.json")
CLUSTERS = Path("data/context/cs2_video/character_clusters.json")


# ---------------------------------------------------------------------------
# 抽帧
# ---------------------------------------------------------------------------


def clip_ids(family: str) -> list[str]:
    def key(path: Path) -> int:
        return int(path.name.rsplit("_", 1)[-1])

    return sorted(
        (p.name for p in RAW.glob(f"{family}_*") if p.is_dir()),
        key=lambda name: key(RAW / name),
    )


def prep(family: str) -> None:
    frame_dir = OUT / "frames" / family
    frame_dir.mkdir(parents=True, exist_ok=True)
    for clip in clip_ids(family):
        video = RAW / clip / "video.mp4"
        first, last = frame_dir / f"{clip}_first.jpg", frame_dir / f"{clip}_last.jpg"
        if not first.is_file():
            subprocess.run(
                [
                    "ffmpeg",
                    "-v",
                    "error",
                    "-y",
                    "-i",
                    str(video),
                    "-frames:v",
                    "1",
                    "-q:v",
                    "2",
                    str(first),
                ],
                check=True,
            )
        if not last.is_file():
            subprocess.run(
                [
                    "ffmpeg",
                    "-v",
                    "error",
                    "-y",
                    "-sseof",
                    "-0.08",
                    "-i",
                    str(video),
                    "-frames:v",
                    "1",
                    "-q:v",
                    "2",
                    str(last),
                ],
                check=True,
            )
    print(f"[prep] {family}: {len(clip_ids(family))} 片段首末帧就绪 → {frame_dir}")


# ---------------------------------------------------------------------------
# 特征
# ---------------------------------------------------------------------------


def frame_histogram(path: Path) -> np.ndarray:
    """裁黑边后的 HSV 直方图（L2 归一化）。"""
    import cv2

    from src.data.blendshape_extract import crop_letterbox

    image = cv2.imread(str(path))
    if image is None:
        raise RuntimeError(f"读取失败: {path}")
    content, _ = crop_letterbox(image)
    hsv = cv2.cvtColor(content, cv2.COLOR_BGR2HSV)
    hist = cv2.calcHist([hsv], [0, 1], None, [18, 16], [0, 180, 0, 256])
    cv2.normalize(hist, hist)
    return hist.flatten().astype(np.float32)


def _cosine(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-9))


def as_float(value: object) -> float:
    """把 JSON/字典里的数值取成 float（pyright 友好的窄化）。"""
    return float(value) if isinstance(value, (int, float)) else 0.0


def zscore(values: np.ndarray) -> np.ndarray:
    std = float(values.std())
    return (values - values.mean()) / (std if std > 1e-9 else 1.0)


def load_face_mapping(family: str) -> dict[str, int]:
    if not CLUSTERS.is_file():
        return {}
    entry = json.loads(CLUSTERS.read_text(encoding="utf-8")).get(family)
    if not entry:
        return {}
    return {
        clip: int(cluster["cluster_id"])
        for cluster in entry["clusters"]
        for clip in cluster["clips"]
    }


def features(family: str, half: int = 5) -> dict[str, object]:
    clips = clip_ids(family)
    frame_dir = OUT / "frames" / family
    hists = {
        clip: (
            frame_histogram(frame_dir / f"{clip}_first.jpg"),
            frame_histogram(frame_dir / f"{clip}_last.jpg"),
        )
        for clip in clips
    }
    mapping = load_face_mapping(family)

    rows: list[dict[str, object]] = []
    for index in range(len(clips) - 1):
        left, right = clips[index], clips[index + 1]

        left_window = clips[max(0, index - half + 1) : index + 1]
        right_window = clips[index + 1 : min(len(clips), index + 1 + half)]
        left_hist = np.stack(
            [hist for clip in left_window for hist in hists[clip]]
        ).mean(0)
        right_hist = np.stack(
            [hist for clip in right_window for hist in hists[clip]]
        ).mean(0)
        setting_break = 1.0 - max(0.0, _cosine(left_hist, right_hist))

        left_faces = {mapping[clip] for clip in left_window if clip in mapping}
        right_faces = {mapping[clip] for clip in right_window if clip in mapping}
        union = left_faces | right_faces
        participant_break = (
            1.0 - len(left_faces & right_faces) / len(union) if union else 0.0
        )

        shot_continuity = 0.5 * _cosine(hists[left][1], hists[right][0]) + 0.5 * (
            1.0
            - float(
                np.abs(
                    hists[left][1] / (np.linalg.norm(hists[left][1]) + 1e-9)
                    - hists[right][0] / (np.linalg.norm(hists[right][0]) + 1e-9)
                ).mean()
            )
        )
        rows.append(
            {
                "index": index,
                "left": left,
                "right": right,
                "setting_break": setting_break,
                "participant_break": participant_break,
                "shot_continuity": shot_continuity,
            }
        )

    for key in ("setting_break", "participant_break"):
        scores = zscore(np.array([as_float(row[key]) for row in rows]))
        for row, value in zip(rows, scores, strict=True):
            row[f"{key}_z"] = float(value)
    shot_z = zscore(np.array([as_float(row["shot_continuity"]) for row in rows]))
    for row, value in zip(rows, shot_z, strict=True):
        row["shot_continuity_z"] = float(value)
    for row in rows:
        row["boundary_score"] = (
            as_float(row["setting_break_z"])
            + as_float(row["participant_break_z"])
            - 0.5 * as_float(row["shot_continuity_z"])
        )
    payload = {"family": family, "half": half, "rows": rows}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"signals_{family}.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return payload


# ---------------------------------------------------------------------------
# 评测
# ---------------------------------------------------------------------------


def truth_boundaries(family: str, clips: list[str]) -> set[int]:
    payload = json.loads(TRUTH.read_text(encoding="utf-8"))
    assert payload["family"] == family, "真值文件与家族不匹配"
    groups = [[str(item).zfill(4) for item in group] for group in payload["groups"]]
    owner = {clip: index for index, group in enumerate(groups) for clip in group}
    order = [str(clip).rsplit("_", 1)[-1] for clip in clips]
    return {
        index
        for index in range(len(order) - 1)
        if owner.get(order[index]) != owner.get(order[index + 1])
    }


def evaluate(family: str, sweep: list[int]) -> None:
    payload = json.loads((OUT / f"signals_{family}.json").read_text(encoding="utf-8"))
    rows = payload["rows"]
    clips = clip_ids(family)
    truth = truth_boundaries(family, clips)
    print(f"=== {family}：{len(rows)} 个相邻对，真值边界 {len(truth)} 个 ===")
    for key in (
        "setting_break",
        "participant_break",
        "shot_continuity",
        "boundary_score",
    ):
        values = np.array([as_float(row[key]) for row in rows])
        print(
            f"{key:<18} min {values.min():.3f} 中位 {np.median(values):.3f} max {values.max():.3f}"
        )
    for key in ("setting_break", "participant_break", "boundary_score"):
        ranked = sorted(rows, key=lambda row: -as_float(row[key]))
        print(f"\n--- 单信号 {key} 的 top-K 精确率/召回 ---")
        for k in sweep:
            picked = {int(as_float(row["index"])) for row in ranked[:k]}
            hit = len(picked & truth)
            print(
                f"K={k:>3}  精确率 {hit / max(k, 1):.0%}  召回 {hit / max(len(truth), 1):.0%}"
            )
    print("\n--- 强负向证据检验：镜头连续（同一镜头）是否真倾向同场 ---")
    same = [
        int(as_float(row["index"]))
        for row in rows
        if as_float(row["shot_continuity"]) > 0.9
    ]
    print(
        f"镜头连续 >0.9 的 {len(same)} 个相邻对里，只有 "
        f"{len(set(same) & truth)} 个是真边界"
        f"（{len(same) - len(set(same) & truth)} 个是同场内的镜头延续）"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="场景聚合信号法基线")
    parser.add_argument("command", choices=["prep", "features", "eval"])
    parser.add_argument("--family", default="cs2_video_0015")
    parser.add_argument("--half", type=int, default=5)
    parser.add_argument("--sweep", default="5,10,15,20,25,30")
    args = parser.parse_args()

    if args.command == "prep":
        prep(args.family)
    elif args.command == "features":
        features(args.family, args.half)
        print(f"[features] {args.family}: 已落盘")
    else:
        evaluate(args.family, [int(item) for item in args.sweep.split(",")])


if __name__ == "__main__":
    main()
