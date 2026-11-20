"""完整词与停顿共同确定音频安全边界。"""

from __future__ import annotations

import math
import re
from pathlib import Path
from typing import Any

from omegaconf import DictConfig

from .audio import quiet_gap


def normalized(text: str) -> str:
    """只移除不发音标点/空白，不改写实际台词。"""
    return "".join(c for c in text if c.isalnum())


def aligned_words(
    text: str, alignment: list[dict[str, Any]], names: list[str]
) -> list[dict[str, Any]]:
    """字符级对齐映射到完整词，专名词典隔离于当前影片。"""
    import jieba

    tokenizer = jieba.Tokenizer()
    for name in names:
        tokenizer.add_word(name)
    character_times: list[tuple[float, float]] = []
    recognized = ""
    previous_end = -math.inf
    for item in alignment:
        part = normalized(str(item["text"]))
        start, end = float(item["start"]), float(item["end"])
        if not math.isfinite(start + end) or end < start or start < previous_end:
            raise ValueError("对齐范围异常或重叠")
        previous_end = end
        recognized += part
        character_times.extend([(start, end)] * len(part))
    if recognized != normalized(text):
        raise ValueError("对齐文字与当前台词不一致")
    offsets = [len(normalized(text[:i])) for i in range(len(text) + 1)]
    result = []
    for word, left, right in tokenizer.tokenize(text):
        a, b = offsets[left], offsets[right]
        if a == b:
            continue
        result.append(
            {
                "text": word,
                "left": left,
                "right": right,
                "start": character_times[a][0],
                "end": character_times[b - 1][1],
            }
        )
    return result


def safe_clips(
    text: str,
    words: list[dict[str, Any]],
    *,
    visible_start: float,
    visible_end: float,
    audio: Path,
    cfg: DictConfig,
) -> tuple[list[dict[str, Any]], list[str]]:
    """视觉范围内取完整词，切分超长发言；边界不确定则待复核。"""
    usable = [
        i
        for i, w in enumerate(words)
        if w["start"] >= visible_start and w["end"] <= visible_end
    ]
    if not usable:
        return [], ["no_complete_word"]
    first, last = usable[0], usable[-1]
    if first > 0 and not quiet_gap(
        audio, words[first - 1]["end"], words[first]["start"], cfg
    ):
        return [], ["unsafe_start"]
    if last < len(words) - 1 and not quiet_gap(
        audio, words[last]["end"], words[last + 1]["start"], cfg
    ):
        return [], ["unsafe_end"]
    result = []
    while first <= last:
        begin = max(visible_start, words[first]["start"] - float(cfg.clip_padding))
        if first:
            begin = max(begin, words[first - 1]["end"])
        finish = last
        while finish >= first and min(
            visible_end, words[finish]["end"] + float(cfg.clip_padding)
        ) - begin > float(cfg.max_duration):
            finish -= 1
        if finish < first:
            return result, ["word_exceeds_max_duration"]
        if finish < last:
            while finish >= first and not quiet_gap(
                audio, words[finish]["end"], words[finish + 1]["start"], cfg
            ):
                finish -= 1
            if finish < first:
                return result, ["no_safe_long_split"]
        end = min(visible_end, words[finish]["end"] + float(cfg.clip_padding))
        if finish + 1 < len(words):
            end = min(end, words[finish + 1]["start"])
        if end - begin < float(cfg.min_duration):
            # 只扩展紧邻当前发言的有界可见范围，不跨邻词或其他已知发言。
            padding = float(cfg.get("max_context_padding", cfg.clip_padding))
            earliest = max(visible_start, words[first]["start"] - padding)
            latest = min(visible_end, words[finish]["end"] + padding)
            if first:
                earliest = max(earliest, words[first - 1]["end"])
            if finish + 1 < len(words):
                latest = min(latest, words[finish + 1]["start"])
            required = float(cfg.min_duration) - (end - begin)
            left = min(max(0.0, begin - earliest), required / 2)
            right = min(max(0.0, latest - end), required - left)
            left = min(max(0.0, begin - earliest), required - right)
            begin, end = begin - left, end + right
            if end - begin < float(cfg.min_duration) - 1e-6:
                return result, ["too_short"]
        line = text[words[first]["left"] : words[finish]["right"]].strip()
        # 末尾邻接标点保留，但不引入被舍弃词。
        match = re.match(r"[，。！？；、,.!?;]+", text[words[finish]["right"] :])
        if match:
            line += match.group()
        result.append(
            {
                "start": begin,
                "end": end,
                "text": line,
                "word_start": first,
                "word_end": finish,
            }
        )
        first = finish + 1
    return result, []


def manual_clip(
    text: str,
    words: list[dict[str, Any]],
    *,
    start: float,
    end: float,
    visible_start: float,
    visible_end: float,
    cfg: DictConfig,
) -> dict[str, Any]:
    """听音确认后的范围仍核验完整词、视觉范围与时长。"""
    if (
        not math.isfinite(start + end)
        or not visible_start <= start < end <= visible_end
        or not float(cfg.min_duration) <= end - start <= float(cfg.max_duration)
    ):
        raise ValueError("人工切点范围/长度无效")
    if any(w["start"] < point < w["end"] for w in words for point in (start, end)):
        raise ValueError("人工切点仍位于发音词内")
    selected = [
        i
        for i, word in enumerate(words)
        if word["start"] >= start and word["end"] <= end
    ]
    if not selected:
        raise ValueError("人工区间没有完整当前台词")
    first, last = selected[0], selected[-1]
    line = text[words[first]["left"] : words[last]["right"]].strip()
    punctuation = re.match(r"[，。！？；、,.!?;]+", text[words[last]["right"] :])
    if punctuation:
        line += punctuation.group()
    return {
        "start": start,
        "end": end,
        "text": line,
        "word_start": first,
        "word_end": last,
        "cut_status": "human_approved",
    }
