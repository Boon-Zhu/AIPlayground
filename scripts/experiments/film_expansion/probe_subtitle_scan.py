"""固定间隔与区域像素变化触发 OCR 的同样本对照。"""

from __future__ import annotations

import importlib
import json
import os
import sys
import time
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any

import cv2
import hydra
import numpy as np
from omegaconf import DictConfig, OmegaConf


def normalize(text: str) -> str:
    """仅保留汉字与字母数字用于文本匹配，不改写台词。"""
    return "".join(c for c in text if c.isalnum())


def events(samples: list[dict[str, Any]], cfg: DictConfig) -> list[dict[str, Any]]:
    """相邻识别文本合并，空识别结束当前事件，相同台词再次出现保留。"""
    result = []
    previous = None
    for sample in samples:
        if not sample["text"]:
            previous = None
            continue
        if (
            previous is not None
            and sample["time"] - previous["last_seen"] <= float(cfg.event_gap)
            and SequenceMatcher(
                None, normalize(previous["text"]), normalize(sample["text"])
            ).ratio()
            >= float(cfg.event_match_ratio)
        ):
            previous["last_seen"] = sample["time"]
            previous["samples"] += 1
        else:
            result.append(
                dict(
                    text=sample["text"],
                    first_seen=sample["time"],
                    last_seen=sample["time"],
                    samples=1,
                )
            )
            previous = result[-1]
    return result


def recompute(cfg: DictConfig) -> None:
    """复用已识别帧，重新核算字幕事件合并，不重复模型推理。"""
    output = Path(str(cfg.output_dir))
    results = json.loads((output / "results.json").read_text())
    summary = json.loads((output / "summary.json").read_text())
    expected = {float(window.start): list(window.expected) for window in cfg.windows}
    for result, row in zip(results, summary, strict=True):
        merged = events(result["samples"], cfg)
        result["events"] = merged
        truth = expected[row["start"]]
        matching = [
            e
            for e in merged
            if any(
                SequenceMatcher(None, normalize(t), normalize(e["text"])).ratio()
                >= float(cfg.text_match_ratio)
                for t in truth
            )
        ]
        row["output_events"] = len(merged)
        row["unexplained_events"] = len(merged) - len(matching)
        row["duplicate_candidates"] = max(0, len(matching) - row["matched"])
    (output / "results.json").write_text(
        json.dumps(results, ensure_ascii=False, indent=2)
    )
    (output / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2)
    )
    OmegaConf.save(cfg, output / "config.yaml")
    for strategy in sorted({r["strategy"] for r in summary}):
        rows = [r for r in summary if r["strategy"] == strategy]
        print(
            strategy,
            {
                key: sum(r[key] for r in rows)
                for key in [
                    "calls",
                    "expected",
                    "matched",
                    "output_events",
                    "unexplained_events",
                    "duplicate_candidates",
                    "ocr_seconds",
                ]
            },
            flush=True,
        )


@hydra.main(
    config_path="../../../configs/pipeline",
    config_name="subtitle_scan_probe",
    version_base="1.3",
)
def main(cfg: DictConfig) -> None:
    """统一 OCR 缓存只用于节约对照计算；各策略耗时按实际调用计量。"""
    if cfg.analysis_only:
        recompute(cfg)
        return
    os.environ.setdefault("ORT_DISABLE_TELEMETRY", "1")
    sys.path.insert(0, str(cfg.dependency_dir))
    RapidOCR = importlib.import_module("rapidocr_onnxruntime").RapidOCR

    output = Path(str(cfg.output_dir))
    output.mkdir(parents=True, exist_ok=True)
    ocr = RapidOCR(
        intra_op_num_threads=int(cfg.ocr_threads),
        inter_op_num_threads=1,
        det_limit_type="max",
        det_limit_side_len=int(cfg.ocr_limit_side_len),
    )
    # 预热不计入策略调用耗时。
    ocr(np.zeros((128, int(cfg.ocr_limit_side_len), 3), np.uint8))
    capture = cv2.VideoCapture(str(cfg.source))
    fps = capture.get(cv2.CAP_PROP_FPS)
    summary = []
    all_results = []
    for window in cfg.windows:
        began = time.perf_counter()
        capture.set(cv2.CAP_PROP_POS_FRAMES, round(float(window.start) * fps))
        crops = []
        grays = []
        for _ in range(round(float(window.duration) * fps)):
            ok, frame = capture.read()
            if not ok:
                raise RuntimeError("样本解码失败")
            h, w = frame.shape[:2]
            x1, y1, x2, y2 = [
                int(v * s) for v, s in zip(cfg.roi, [w, h, w, h], strict=True)
            ]
            crop = np.ascontiguousarray(frame[y1:y2, x1:x2])
            crops.append(crop)
            grays.append(
                cv2.resize(
                    cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY), tuple(cfg.change_size)
                ).astype(np.float32)
                / 255
            )
        decode_seconds = time.perf_counter() - began
        fixed = list(
            range(0, len(crops), max(1, round(float(cfg.fixed_interval) * fps)))
        )
        strategies: dict[str, list[int]] = {"fixed": fixed}
        overheads = {"fixed": 0.0}
        for threshold in cfg.change_thresholds:
            began = time.perf_counter()
            selected = [0]
            last = 0
            for i in range(1, len(crops)):
                difference = float(np.mean(np.abs(grays[i] - grays[last])))
                if difference >= float(threshold) or (i - last) / fps >= float(
                    cfg.change_max_interval
                ):
                    selected.append(i)
                    last = i
            key = f"change_{threshold}"
            strategies[key] = selected
            overheads[key] = time.perf_counter() - began
        cache = {}
        for index in sorted({i for values in strategies.values() for i in values}):
            began = time.perf_counter()
            result, _ = ocr(crops[index])
            elapsed = time.perf_counter() - began
            text = "".join(
                row[1]
                for row in sorted(result or [], key=lambda x: (x[0][0][1], x[0][0][0]))
            )
            cache[index] = dict(
                frame=index,
                time=float(window.start) + index / fps,
                text=text,
                ocr_seconds=elapsed,
            )
            if len(cache) % 25 == 0:
                print(f"{window.start}s: OCR {len(cache)}帧", flush=True)
        for key, selected in strategies.items():
            samples = [cache[i] for i in selected]
            merged = events(samples, cfg)
            expected = list(window.expected)
            matched = {
                truth
                for truth in expected
                if any(
                    SequenceMatcher(
                        None, normalize(truth), normalize(s["text"])
                    ).ratio()
                    >= float(cfg.text_match_ratio)
                    for s in samples
                )
            }
            unexplained = [
                e
                for e in merged
                if not any(
                    SequenceMatcher(
                        None, normalize(truth), normalize(e["text"])
                    ).ratio()
                    >= float(cfg.text_match_ratio)
                    for truth in expected
                )
            ]
            summary.append(
                dict(
                    start=float(window.start),
                    strategy=key,
                    calls=len(selected),
                    expected=len(expected),
                    matched=len(matched),
                    missing=[t for t in expected if t not in matched],
                    unexplained_events=len(unexplained),
                    output_events=len(merged),
                    ocr_seconds=sum(s["ocr_seconds"] for s in samples),
                    change_seconds=overheads[key],
                    decode_seconds=decode_seconds,
                )
            )
            all_results.append(
                dict(
                    start=float(window.start),
                    strategy=key,
                    samples=samples,
                    events=merged,
                )
            )
        # 所有策略调用帧的画面证据，按时间排列，独立于识别文本。
        tiles = []
        for index in sorted(cache):
            tile = cv2.resize(
                crops[index], (int(cfg.review_width), int(cfg.review_height))
            )
            cv2.putText(
                tile,
                f"{float(window.start) + index / fps:.3f}",
                (2, 14),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.4,
                (0, 255, 0),
                1,
            )
            tiles.append(tile)
        columns = int(cfg.review_columns)
        width = int(cfg.review_width)
        height = int(cfg.review_height)
        canvas = np.zeros(
            (((len(tiles) + columns - 1) // columns) * height, columns * width, 3),
            np.uint8,
        )
        for i, tile in enumerate(tiles):
            r, c = divmod(i, columns)
            canvas[r * height : (r + 1) * height, c * width : (c + 1) * width] = tile
        cv2.imwrite(str(output / f"calls_{window.start}.jpg"), canvas)
        print([r for r in summary if r["start"] == float(window.start)], flush=True)
        (output / "summary.json").write_text(
            json.dumps(summary, ensure_ascii=False, indent=2)
        )
        (output / "results.json").write_text(
            json.dumps(all_results, ensure_ascii=False, indent=2)
        )
    capture.release()
    OmegaConf.save(cfg, output / "config.yaml")
    recompute(cfg)


if __name__ == "__main__":
    main()
