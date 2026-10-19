"""训练/验证历史配对的确定性、唯一性与首窗口边界。"""

import hashlib

import pytest

from scripts.diagnose_train_val_history import (
    FrameMetadata,
    first_window_indices,
    match_pairs,
    metadata_from_shapes,
    select_pairs,
    validate_split_partition,
    validate_window_contract,
)


def _row(
    clip_id: str,
    split: str,
    source: str,
    frames: int,
    admitted: bool = True,
) -> FrameMetadata:
    return FrameMetadata(
        clip_id=clip_id,
        split=split,
        source=source,
        frames=frames,
        code_length=frames // 3,
        valid_codes=min(30, frames // 3),
        admitted=admitted,
    )


def test_pairing_is_deterministic_unique_and_constrained() -> None:
    """同来源/有效码约束优先，未用候选唯一，并列按固定 SHA256。"""
    val = [
        _row("cncvs_val_a", "val", "cncvs", 91),
        _row("cncvs_val_b", "val", "cncvs", 60),
        _row("cncvs_val_c", "val", "cncvs", 90),
        _row("etk_val", "val", "etk", 80),
    ]
    train = [
        _row("cncvs_train_tie_x", "train", "cncvs", 92),
        _row("cncvs_train_tie_y", "train", "cncvs", 90),
        _row("cncvs_train_x", "train", "cncvs", 120),
        _row("cncvs_train_b", "train", "cncvs", 60),
        _row("cncvs_wrong_valid", "train", "cncvs", 87),
        _row("cncvs_wrong_source", "train", "etk", 90),
        _row("etk_train", "train", "etk", 80),
    ]
    # 同有效码但不同来源的候选不能进入 cncvs bucket。
    train.append(_row("etk_same_valid", "train", "etk", 92))

    first = match_pairs(val, train, 42)
    second = match_pairs(val, train, 42)
    assert [pair.pair_id for pair in first] == [pair.pair_id for pair in second]
    chosen = [pair.train.clip_id for pair in first]
    assert len(chosen) == len(set(chosen))
    assert all(pair.train.split == "train" and pair.train.admitted for pair in first)
    assert all(
        pair.val.source == pair.train.source
        and pair.val.valid_codes == pair.train.valid_codes
        for pair in first
    )
    assert "cncvs_wrong_valid" not in chosen
    assert first[0].bucket_candidate_count == 3
    assert first[0].unused_candidate_count == 3
    assert first[0].minimum_frame_distance_tie_count == 2
    assert first[0].train.clip_id == min(
        ("cncvs_train_tie_x", "cncvs_train_tie_y"),
        key=lambda clip_id: hashlib.sha256(f"42:{clip_id}".encode()).hexdigest(),
    )


def test_smoke_selection_is_prefix_of_full_pairing_per_source() -> None:
    """smoke 只截取每组前 N 条，不能触发新的配对选择。"""
    rows = [
        _row("cncvs_val_1", "val", "cncvs", 90),
        _row("cncvs_val_2", "val", "cncvs", 90),
        _row("etk_val_1", "val", "etk", 90),
        _row("etk_val_2", "val", "etk", 90),
    ]
    train = [
        _row(f"cncvs_train_{index}", "train", "cncvs", 90) for index in range(2)
    ] + [_row(f"etk_train_{index}", "train", "etk", 90) for index in range(2)]
    pairs = match_pairs(rows, train, 7)
    assert [pair.pair_id for pair in select_pairs(pairs, 1)] == [
        pairs[0].pair_id,
        pairs[2].pair_id,
    ]


def test_code_length_contract_split_disjointness_and_first_window() -> None:
    """码长不能静默假定；split 必须互斥，首窗口必须是 start=0。"""
    metadata = metadata_from_shapes(
        "cncvs_a",
        "train",
        90,
        (90, 52),
        (30,),
        True,
        30,
    )
    assert metadata.valid_codes == 30
    with pytest.raises(ValueError, match="码长"):
        metadata_from_shapes(
            "cncvs_b",
            "train",
            90,
            (90, 52),
            (29,),
            True,
            30,
        )
    with pytest.raises(ValueError, match="相交"):
        validate_split_partition({"train": ["same"], "val": ["same"], "test": []})
    assert first_window_indices(["a", "b"], [(0, 0), (0, 45), (1, 0)]) == {
        "a": 0,
        "b": 2,
    }
    with pytest.raises(ValueError, match="首窗口"):
        first_window_indices(["a"], [(0, 45)])
    with pytest.raises(ValueError, match="窗口契约"):
        validate_window_contract(90, 29)
