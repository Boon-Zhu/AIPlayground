"""连续轨迹的裁剪子区间不能成为发音截断点；短句保留有界收尾。"""

from pathlib import Path
import numpy as np
import soundfile as sf
from omegaconf import OmegaConf
from src.data.film_expansion.cutting import safe_clips
from src.data.film_expansion.tracking import crop_for_interval


def test_final_interval_can_reduce_crop_margin_without_including_other_face() -> None:
    frame = {
        "time": 0.0,
        "end": 1.0,
        "bbox": [0.3, 0.2, 0.5, 0.6],
        "detection_index": 0,
        "frame": {
            "faces": [{"bbox": [0.3, 0.2, 0.5, 0.6]}, {"bbox": [0.54, 0.2, 0.7, 0.6]}]
        },
    }
    candidate = {"start": 0.0, "end": 1.0, "frames": [frame]}
    cfg = OmegaConf.create(
        {"crop_padding": 0.25, "crop_padding_fallbacks": [0.15, 0.05]}
    )
    box = crop_for_interval(candidate, 0.0, 1.0, cfg)
    assert box[2] < 0.54


def test_short_complete_line_uses_bounded_visible_context(tmp_path: Path) -> None:
    wav = tmp_path / "audio.wav"
    sf.write(wav, np.zeros(64000), 16000)
    words = [{"text": "张所", "start": 1.0, "end": 1.4, "left": 0, "right": 2}]
    cfg = OmegaConf.create(
        {
            "clip_padding": 0.2,
            "max_context_padding": 0.5,
            "min_duration": 1.0,
            "max_duration": 30.0,
            "min_pause": 0.06,
            "pause_rms": 0.02,
        }
    )
    clips, reasons = safe_clips(
        "张所", words, visible_start=0.0, visible_end=2.0, audio=wav, cfg=cfg
    )
    assert not reasons and len(clips) == 1
    assert clips[0]["end"] - clips[0]["start"] >= 1.0
    assert clips[0]["start"] >= 0.5 and clips[0]["end"] <= 1.9


def test_geometry_children_rejoin_but_missing_frames_and_identity_conflicts_do_not() -> (
    None
):
    from src.data.film_expansion.tracking import selection_candidates

    cfg = OmegaConf.create(
        {"visual_join_tolerance": 0.001, "allow_unreviewed_drafts": True}
    )

    def row(key: str, start: float, end: float, name: str) -> dict:
        return {
            "id": key,
            "track_id": "t",
            "start": start,
            "end": end,
            "reference_name": name,
            "naming_status": "pending",
            "frames": [{"time": start, "end": end}],
        }

    pieces = [row("a", 0.0, 1.0, "甲"), row("b", 1.0, 2.0, "甲")]
    combined = selection_candidates(pieces, cfg)
    assert len(combined) == 1 and combined[0]["source_candidate_ids"] == ["a", "b"]
    assert combined[0]["start"] == 0.0 and combined[0]["end"] == 2.0
    assert len(selection_candidates([pieces[0], row("c", 1.1, 2.0, "甲")], cfg)) == 2
    assert len(selection_candidates([pieces[0], row("d", 1.0, 2.0, "乙")], cfg)) == 2
