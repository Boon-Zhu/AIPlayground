"""字幕清理误删边界与并行结果顺序的离线回归检查。"""

from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
from threading import Event
from typing import Any

import numpy as np
from omegaconf import OmegaConf

from src.data.film_expansion import subtitle_ocr as parallel
from src.data.film_expansion.subtitle_cleanup import clean_frame, consensus


def cleanup_config() -> Any:
    return OmegaConf.load(
        Path(__file__).resolve().parents[1]
        / "configs/pipeline/subtitle_cleanup_probe.yaml"
    )


def frame(index: int, text: str) -> dict[str, Any]:
    return {
        "id": f"sample_{index:05d}",
        "time": index * 0.5,
        "text": text,
        "raw_text": text,
    }


def test_vote_uses_observed_sentence_and_preserves_variants() -> None:
    rows = [
        frame(1, "拣点废铜烂铁"),
        frame(2, "抹点废铜烂铁"),
        frame(3, "拣点废铜烂铁"),
    ]
    result = consensus(rows, cleanup_config())
    assert len(result) == 1
    assert result[0]["text"] == "拣点废铜烂铁"
    assert result[0]["exact_support"] == 2
    assert result[0]["variants"] == {"拣点废铜烂铁": 2, "抹点废铜烂铁": 1}


def test_empty_frame_separates_repeated_utterances() -> None:
    result = consensus([frame(1, "好"), frame(2, ""), frame(3, "好")], cleanup_config())
    assert len(result) == 2
    assert all(r["status"] == "pending" and r["text"] == "好" for r in result)


def test_short_negation_and_affirmation_are_not_merged() -> None:
    result = consensus([frame(1, "我不去"), frame(2, "我去")], cleanup_config())
    assert [r["text"] for r in result] == ["我不去", "我去"]


def test_long_negation_change_is_not_treated_as_ocr_spelling_variant() -> None:
    result = consensus(
        [frame(1, "我今天不想去那里"), frame(2, "我今天想去那里")], cleanup_config()
    )
    assert len(result) == 2


def test_singleton_and_repeated_letters_are_pending_not_deleted() -> None:
    result = consensus(
        [frame(1, "哦"), frame(2, "GR"), frame(3, "GR")], cleanup_config()
    )
    assert [r["text"] for r in result] == ["哦", "GR"]
    assert all(r["status"] == "pending" for r in result)


def test_vote_tie_is_pending() -> None:
    result = consensus(
        [frame(1, "拣点废铜烂铁"), frame(2, "抹点废铜烂铁")], cleanup_config()
    )
    assert result[0]["status"] == "pending"
    assert "text_variant_conflict" in result[0]["reasons"]


def test_two_repeated_sentence_variants_need_review_even_with_majority() -> None:
    rows = [frame(i, "赶紧把车开回去") for i in range(1, 4)] + [
        frame(i, "赶紧把车开过去") for i in range(4, 6)
    ]
    result = consensus(rows, cleanup_config())
    assert result[0]["status"] == "pending"
    assert "multiple_repeated_variants" in result[0]["reasons"]


def test_geometry_removes_separate_plate_but_preserves_numeric_speech() -> None:
    numeric = "1454加440等于1894"
    boxes = [
        {
            "text": numeric,
            "score": 0.99,
            "box": [[526, 50], [935, 50], [935, 94], [526, 94]],
        },
        {
            "text": "XJ0087",
            "score": 0.99,
            "box": [[1036, 76], [1097, 0], [1142, 20], [1081, 109]],
        },
    ]
    sample = {**frame(1, numeric + "XJ0087"), "boxes": boxes}
    band = {"x": 728.5, "y": 72.5, "height": 47.5, "crop_width": 1459}
    result = clean_frame(sample, band, cleanup_config())
    assert result["text"] == numeric
    assert result["excluded_boxes"][0]["text"] == "XJ0087"
    assert "tilted_box" in result["excluded_boxes"][0]["reasons"]


def test_split_subtitle_end_is_kept_as_part_of_centered_line() -> None:
    boxes = [
        {
            "text": "对不对",
            "score": 0.99,
            "box": [[948, 48], [1097, 51], [1097, 97], [947, 95]],
        },
        {
            "text": "白色的长在溪水边叫绿笋",
            "score": 0.99,
            "box": [[365, 51], [972, 51], [972, 95], [365, 95]],
        },
    ]
    result = clean_frame(
        {**frame(1, "对不对白色的长在溪水边叫绿笋"), "boxes": boxes},
        {"x": 728.5, "y": 72.5, "height": 47.5, "crop_width": 1459},
        cleanup_config(),
    )
    assert result["text"] == "白色的长在溪水边叫绿笋对不对"
    assert not result["excluded_boxes"]


def test_parallel_recovery_keeps_input_order_when_later_job_finishes_first(
    monkeypatch: Any,
) -> None:
    second_finished = Event()

    def fake_recognize(job: parallel.Job) -> dict[str, Any]:
        metadata, _ = job
        if metadata["index"] == 0:
            assert second_finished.wait(timeout=5)
        else:
            second_finished.set()
        return metadata

    monkeypatch.setattr(parallel, "recognize", fake_recognize)
    jobs = [({"index": i}, np.zeros((1, 1, 3), np.uint8)) for i in range(4)]
    with ThreadPoolExecutor(max_workers=2) as pool:
        result = list(parallel.ordered_results(pool, jobs, capacity=2))
    assert [r["index"] for r in result] == [0, 1, 2, 3]


def test_ocr_frame_cache_recovers_success_and_recomputes_corruption(
    tmp_path: Path, monkeypatch: Any
) -> None:
    calls = []

    def fake_ocr(image: Any) -> Any:
        calls.append(True)
        return None, None

    monkeypatch.setattr(parallel._LOCAL, "ocr", fake_ocr, raising=False)
    cache = tmp_path / "cache.json"
    job = (
        {"id": "s1", "time": 1.0, "cache_path": str(cache)},
        np.zeros((2, 2, 3), np.uint8),
    )
    first = parallel.recognize(job)
    assert parallel.recognize(job) == first and len(calls) == 1
    data = json.loads(cache.read_text())
    data["result"]["text"] = "corrupted"
    cache.write_text(json.dumps(data))
    assert parallel.recognize(job)["text"] == ""
    assert len(calls) == 2
