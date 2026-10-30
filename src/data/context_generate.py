"""cs2_video 背景上下文生成：家族来源识别 + 逐片段 context.json。

分两层执行（详见 docs/plans/cs2-context-generation-plan.md）：

- 第 1 层（`classify`）：按家族抽 4 帧，用 ``deepseek-flash`` 视觉能力识别来源，
  产出 ``family_classification.json`` 与 ``source_provenance/{family}.md``。
  综艺 / 短剧品牌多桥段 / unknown / 低置信家族标记 ``deferred``，不进入第 2 层。
- 第 2 层（`generate`）：对未 deferred 的 ``film_or_tv`` 家族，按家族摊销（策略 A），
  仅用「来源档案 + 当前台词 + 相邻对白」生成 ``context.json``。

落盘契约：
- ``context.json`` 写入 ``data/raw/{clip_id}/context.json``（preprocess 可选输入）；
- 家族级产物与审计侧车写入 ``data/context/cs2_video/``；
- 实验/试运行用 ``--dry-run``，不调用 API、不写文件。

本模块不改动 ``preprocess.py`` / ``text_summarize.py``：``context.json`` 已是既有输入契约。

Usage:
    python -m src.data.context_generate scan
    python -m src.data.context_generate classify --dry-run
    python -m src.data.context_generate classify
    python -m src.data.context_generate generate --dry-run
    python -m src.data.context_generate generate
    python -m src.data.context_generate validate
"""

from __future__ import annotations

import argparse
import base64
import json
import logging
import os
import re
import subprocess
import sys
import time
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

import httpx
from omegaconf import DictConfig, OmegaConf

from src.data.web_search import (
    WebSearchError,
    render_text,
    resolve_api_key,
    tavily_search,
)

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# 常量与契约
# ---------------------------------------------------------------------------

CONTEXT_FILENAME = "context.json"
TRANSCRIPT_FILENAME = "transcript.txt"
VIDEO_FILENAME = "video.mp4"
CLASSIFICATION_FILENAME = "family_classification.json"
CLASSIFICATION_ERRORS_FILENAME = "classification_errors.json"
QA_REPORT_FILENAME = "qa_report.json"
USAGE_LAYER1_FILENAME = "usage_layer1.json"
USAGE_LAYER2_FILENAME = "usage_layer2.json"
USAGE_REVIEW_FILENAME = "usage_review.json"
REVIEW_QUEUE_FILENAME = "review_queue.json"
RETRIEVAL_REPORT_FILENAME = "retrieval_report.json"
USAGE_VERIFY_FILENAME = "usage_verify.json"

# GLOSSARY.md 术语：当前台词 / 对话上下文 / 角色概述
CONTEXT_FIELDS = ("current_line", "dialogue_context", "character_overview")
CHARACTER_OVERVIEW_FIELDS = ("name", "traits", "current_emotion")
#: 可选字段（2026-09-23）：场次情节概述，供确定性摘要拼入语境字段。
CHARACTER_OVERVIEW_OPTIONAL_FIELDS = ("scene_summary",)

CATEGORY_FILM_OR_TV = "film_or_tv"
CATEGORY_VARIETY = "variety"
CATEGORY_SHORT_DRAMA = "short_drama"
CATEGORY_UNKNOWN = "unknown"
VALID_CATEGORIES = (
    CATEGORY_FILM_OR_TV,
    CATEGORY_VARIETY,
    CATEGORY_SHORT_DRAMA,
    CATEGORY_UNKNOWN,
)
CONFIDENCE_LEVELS = ("high", "medium", "low")

DEFER_VARIETY = "variety"
DEFER_BRAND_MULTI_STORY = "brand_multi_story"
DEFER_SOURCE_UNIDENTIFIED = "source_unidentified"
# 人工判定「来源虽已确认，但片段级身份标注不可行」——如长剧角色换装频繁、
# 外部资料稀少，视觉聚类也无法给出可信说话人。**不由 resolve_deferral 返回**，
# 只由人工决策写入记录（首个案例：cs2_video_0055 电视剧《匆匆那年》，2026-09-15）。
DEFER_ANNOTATION_INFEASIBLE = "annotation_infeasible"

# 图片计费上限（deepseek-flash / V4.1-Flash），用于 dry-run 估算
MAX_IMAGE_TOKENS = 1024
CHARS_PER_TOKEN_ZH = 0.6

IMAGE_MIME_BY_SUFFIX = {
    "jpg": "image/jpeg",
    "jpeg": "image/jpeg",
    "png": "image/png",
    "webp": "image/webp",
    "gif": "image/gif",
}

# ---------------------------------------------------------------------------
# 提示词
# ---------------------------------------------------------------------------

SYSTEM_PROMPT_LAYER1 = """你是影视内容来源识别专家。你会看到某个视频家族（同一来源被切成多个片段）的若干画面帧与台词。
请综合画面元素（台标、字幕、服装、场景、演员脸）、台词文本与影视知识，判断该家族的来源，并以 JSON 输出。

输出格式（严格 JSON，不要 markdown 代码块）：
{
  "category": "film_or_tv | variety | short_drama | unknown",
  "source": "具体来源名（电影/电视剧/综艺/短剧品牌，尽量带年份/版本），无法确定填 unknown",
  "confidence": "high | medium | low",
  "multi_story": false,
  "cast": ["角色名或演员名"],
  "cast_on_screen": [{"name": "演员名", "frame": 1, "cue": "画面上可辨认的特征"}],
  "candidates": [{"source": "备选来源", "why_not": "排除或无法排除的原因"}],
  "evidence": {"visual": ["画面证据"], "text": ["台词证据"]}
}

判定规则：
- film_or_tv：单一影视剧叙事，角色与剧情跨片段连续；
- variety：综艺/演讲/选秀/访谈等节目；
- short_drama：网络短剧品牌，每集自包含、角色随桥段更换（如陈翔六点半）；
- unknown：无法从画面与台词确认来源；
- multi_story：品牌级多桥段（同一品牌下各段剧情与角色都不同）时为 true；

识别纪律（重要）：
- **以画面上实际出现的演员为准**。同一故事常有多个影视改编版本（小说/电影/电视剧），
  不要仅凭剧情相似度、题材或作品名气下结论，也不要把「更知名」当理由；
- `cast_on_screen` 必须填写：点名你在画面上认出的演员，写清是第几帧、依据什么特征
  （脸型/发型/年龄感/造型）。认不出就不要编造，宁可留空；
- confidence=high 需同时满足：① 至少 2 名卡司能在画面上被人脸对上；② 至少 2 帧相互印证；
  ③ 能写出排除主要备选的依据；
- 任一条件不满足就给 medium 或 low，并把仍未排除的备选写进 `candidates`；
- 拿不准时宁可给 low，也不要给出一个自信但无画面支撑的结论。"""

SYSTEM_PROMPT_REVIEW = """你是影视来源复核员。前两轮独立判定对同一个视频家族给出了不同结论，
现在给你**候选来源清单**和该家族新抽取的画面帧。请只在候选清单里选出最可能的一个。

输出格式（严格 JSON，不要 markdown 代码块）：
{
  "chosen": "候选清单中的某一项（必须与清单里的字符串完全一致）",
  "matched_cast": [{"name": "演员名", "frame": 1, "cue": "画面上可辨认的特征"}],
  "reason": "为什么选它而不是其它候选",
  "confidence": "high | medium | low"
}

要求：
- **只能从候选清单中选择**，不要新增清单外的来源；选项原样复制；
- 判断依据是画面中实际出现的演员与场景，不要凭剧情相似度或作品名气；
- 若所有候选都与画面明显不符，`chosen` 填 "none"，并在 reason 里说明原因；
- `matched_cast` 写出你在画面上认出的人（认不出就留空数组），不要编造。"""


SYSTEM_PROMPT_VERIFY = """你是影视来源复核员。下面是某个视频家族的**当前判定**、**候选清单**、
以及从公开网页检索到的**外部证据**（卡司表/剧情/剧照描述）。
请判断当前判定是否成立，并以 JSON 输出。

输出格式（严格 JSON，不要 markdown 代码块）：
{
  "verdict": "confirm | revise | inconclusive",
  "source": "你认定的来源（revise 时填新来源；其余填当前判定）",
  "cast": ["该作品的「角色名（演员名）」", "..."],
  "reason": "判断依据，必须引用检索证据里可核验的信息（如某演员饰某角色）",
  "evidence_used": ["你用到的检索证据要点"]
}

判定要求：
- `cast`：从检索到的卡司表里提取该作品的**角色与演员**，统一写成「角色名（演员名）」，
  例如 `何冰（8号陪审员）→ 8号陪审员（何冰）`。括号外是角色名/人物称谓，括号内是演员名——
  下游要直接用角色名标注说话人，**卡司里没有的角色就点不出名字**，所以：
  · **尽量列全**（主要角色 + 重要配角，不要只列前几位，目标 8–15 条，证据允许的话更多）；
  · 每条都写清角色名，不要只写演员名；
  · **只填这部作品的**，不要混入候选里其他作品的演员；
  · 证据里确实没有卡司信息就留空数组，不要编造；
- confirm：外部证据与当前判定一致（例如画面上的演员确实出现在该作品卡司表里）；
- revise：外部证据指向候选清单中的**另一个**作品，或指向一个明确的新作品；
- inconclusive：检索证据不足、与画面矛盾、或无法核验，**不要勉强下结论**；
- 只依据证据说话：不要因为某个作品更知名就改判，也不要在证据没到时"都行"。"""


SYSTEM_PROMPT_LAYER2 = """你是影视剧角色分析助手。给定一部影视剧的来源档案（剧名与卡司）与某个片段的对话序列，
请判断当前说话人并生成结构化角色概述，以 JSON 输出。

输出格式（严格 JSON，不要 markdown 代码块）：
{
  "dialogue_context": "前后各 2 句对白；每行写成一个『说话人 + 冒号 + 该句台词』",
  "character_overview": {
    "name": "角色名",
    "traits": ["性格标签"],
    "current_emotion": "完整当前情感描述"
  },
  "confidence": 0.85,
  "needs_frame": false
}

要求：
- dialogue_context 每行的冒号前面必须是**真实的说话人**：从台词里的称呼、人物关系或
  档案卡司推断。**禁止**把本说明里的格式词（如"说话人""角色名"）原样写进结果，
  也禁止用序号（[1]）或片段编号（cs2_video_0027_0001）冒充说话人；
  确实叫不出名字时，用一个具体的身份描述（如「赌场赌客」「柔然士兵」）。
- 档案卡司每一条可能写成「演员（角色）」或「角色（演员）」，两个名字都给你了，
  标说话人时用其中的**角色名/人物称谓**。
- character_overview.name 取值优先级：
  ① 档案卡司里的角色名；② 台词中被称呼或自报的角色名（如「福贵少爷」「门图」）；
  ③ 无法定名时用简短身份描述（如「老单于的部下」）。**不要编造专名**，确实无从判断才写 "unknown"。
- current_emotion 描述当前说话人此刻的情绪，可含语气变化；
- traits 给 2~4 个性格关键词；
- needs_frame=true 表示仅凭文本无法判断说话人身份、需要看画面确认；
- confidence 为 0~1 的小数，表示对说话人判断的把握。"""

# ---------------------------------------------------------------------------
# 数据结构
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ClipEntry:
    """家族内的一个片段目录。"""

    clip_id: str
    path: Path


@dataclass(frozen=True)
class FamilyScan:
    """一个 cs2_video 家族（按时间顺序排列的片段集合）。"""

    family_id: str
    clips: tuple[ClipEntry, ...]

    @property
    def n_clips(self) -> int:
        return len(self.clips)


@dataclass(frozen=True)
class CompletionResult:
    """一次对话补全的结果（content + 计费用量）。"""

    content: str
    usage: dict[str, Any] | None = None


class ChatBackend(Protocol):
    """对话补全后端抽象（便于测试注入假实现）。"""

    def complete(
        self,
        messages: list[dict[str, Any]],
        *,
        max_tokens: int,
        temperature: float | None,
        thinking: bool,
        reasoning_effort: str | None,
    ) -> CompletionResult:
        """返回模型补全结果（含 usage）。"""
        ...


# ---------------------------------------------------------------------------
# 家族扫描与抽帧
# ---------------------------------------------------------------------------


def family_id_of(clip_id: str) -> str:
    """由片段目录名推出家族 id（去掉尾部 ``_数字``）。"""
    match = re.match(r"^(.*)_\d+$", clip_id)
    return match.group(1) if match else clip_id


def _clip_sort_key(clip_id: str) -> tuple[int, int, str]:
    match = re.search(r"(\d+)$", clip_id)
    if match:
        return (0, int(match.group(1)), clip_id)
    return (1, 0, clip_id)


def scan_families(raw_root: Path, family_prefix: str = "cs2_video") -> list[FamilyScan]:
    """扫描 ``raw_root`` 下以 ``family_prefix`` 开头的片段目录，按家族分组。

    Args:
        raw_root: 片段目录父目录（如 ``data/raw``）。
        family_prefix: 家族目录前缀（默认 ``cs2_video``）。

    Returns:
        按 family_id 排序的家族列表，家族内片段按序号升序。
    """
    groups: dict[str, list[ClipEntry]] = {}
    for entry in sorted(raw_root.iterdir()):
        if not entry.is_dir() or not entry.name.startswith(family_prefix):
            continue
        groups.setdefault(family_id_of(entry.name), []).append(
            ClipEntry(clip_id=entry.name, path=entry)
        )

    scans: list[FamilyScan] = []
    for family_id in sorted(groups):
        clips = sorted(groups[family_id], key=lambda c: _clip_sort_key(c.clip_id))
        scans.append(FamilyScan(family_id=family_id, clips=tuple(clips)))
    return scans


def select_frame_positions(n_clips: int, n_frames: int) -> list[int]:
    """在 ``[0, n_clips)`` 上均匀取 ``n_frames`` 个片段下标（含首末，确定性）。"""
    if n_clips <= 0 or n_frames <= 0:
        return []
    if n_frames >= n_clips:
        return list(range(n_clips))
    if n_frames == 1:
        return [0]
    step = (n_clips - 1) / (n_frames - 1)
    positions = [int(i * step) for i in range(n_frames)]
    positions[-1] = n_clips - 1
    # 去重并保持顺序（n_clips 极小时可能重复）
    seen: list[int] = []
    for pos in positions:
        if not seen or seen[-1] != pos:
            seen.append(pos)
    return seen


def select_frame_positions_alt(n_clips: int, n_frames: int) -> list[int]:
    """第二通道抽帧：取各等分区间的中点，尽量与主方案不重叠。

    Returns:
        帧下标列表；家族过小、无法给出独立第二组时返回空列表。
    """
    if n_clips <= 0 or n_frames <= 0 or n_frames >= n_clips:
        return []
    positions: list[int] = []
    for index in range(n_frames):
        pos = min(n_clips - 1, int((index + 0.5) * n_clips / n_frames))
        if pos not in positions:
            positions.append(pos)
    if positions == select_frame_positions(n_clips, n_frames):
        return []
    return positions


def select_frame_positions_vote(
    n_clips: int, n_frames: int, *, used: list[list[int]]
) -> list[int]:
    """第三组帧（家族级复核投票用）：偏移取样，尽量不与已用过的两组重合。

    Args:
        used: 已使用过的帧下标组合（主通道、第二通道、此前投票轮次）。

    Returns:
        帧下标列表；找不到与 ``used`` 都不同的组合时返回空列表。
    """
    if n_clips <= 0 or n_frames <= 0:
        return []
    for offset in (0.25, 0.75, 0.1, 0.9, 0.4, 0.6):
        positions: list[int] = []
        for index in range(min(n_frames, n_clips)):
            pos = min(n_clips - 1, int((index + offset) * n_clips / n_frames))
            if pos not in positions:
                positions.append(pos)
        if positions and all(positions != group for group in used):
            return positions
    return []


def read_transcript(clip_dir: Path) -> str:
    """读取片段台词文本，缺失时返回空字符串。"""
    path = clip_dir / TRANSCRIPT_FILENAME
    if not path.is_file():
        return ""
    return path.read_text(encoding="utf-8").strip()


def probe_duration_seconds(
    video_path: Path, *, ffprobe: str = "ffprobe", timeout: float = 10.0
) -> float:
    """用 ffprobe 读取视频时长（秒）。"""
    cmd = [
        ffprobe,
        "-v",
        "error",
        "-show_entries",
        "format=duration",
        "-of",
        "default=nw=1:nk=1",
        str(video_path),
    ]
    result = subprocess.run(
        cmd, capture_output=True, text=True, timeout=timeout, check=True
    )
    return float(result.stdout.strip())


def extract_frame(
    video_path: Path,
    out_path: Path,
    *,
    at_ratio: float = 0.5,
    ffmpeg: str = "ffmpeg",
    timeout: float = 30.0,
) -> Path:
    """在视频时长的 ``at_ratio`` 处抽 1 帧（默认片段中点）。"""
    duration = probe_duration_seconds(video_path)
    timestamp = max(0.0, duration * at_ratio)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        ffmpeg,
        "-nostdin",
        "-v",
        "error",
        "-ss",
        f"{timestamp:.3f}",
        "-i",
        str(video_path),
        "-frames:v",
        "1",
        "-q:v",
        "2",
        "-y",
        str(out_path),
    ]
    subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, check=True)
    return out_path


def encode_image_data_url(image_path: Path) -> str:
    """将图片编码为 ``data:`` URL（base64 内联）。"""
    suffix = image_path.suffix.lower().lstrip(".")
    mime = IMAGE_MIME_BY_SUFFIX.get(suffix, "image/jpeg")
    encoded = base64.b64encode(image_path.read_bytes()).decode("ascii")
    return f"data:{mime};base64,{encoded}"


# ---------------------------------------------------------------------------
# 暂缓策略（D6）
# ---------------------------------------------------------------------------


def resolve_deferral(
    category: str, multi_story: bool, source_known: bool
) -> tuple[bool, str | None]:
    """判定家族是否止步第 1 层（D6 + D8b）。

    止步只取决于「类别/品牌属性/来源是否可辨」；`medium`/`low` 不再直接丢弃，
    而是进入 P3 家族级复核（见 §3.3）。

    Returns:
        ``(deferred, defer_reason)``；不暂缓时原因为 ``None``。
    """
    if category == CATEGORY_VARIETY:
        return True, DEFER_VARIETY
    if category == CATEGORY_SHORT_DRAMA or multi_story:
        return True, DEFER_BRAND_MULTI_STORY
    if category == CATEGORY_UNKNOWN or not source_known:
        return True, DEFER_SOURCE_UNIDENTIFIED
    return False, None


def _normalize_source(text: str) -> str:
    """归一化来源名以便比较（去空白与常见标点）。"""
    return re.sub(
        r"""[\s《》〈〉「」『』“”"'（）()\[\]【】·、,，.。:：\-—_/]+""", "", text
    ).lower()


def sources_agree(source_a: str, source_b: str) -> bool:
    """两次独立判定是否指向同一作品（按作品名归一化，或归一化后互相包含）。"""
    key_a, key_b = _work_key(source_a), _work_key(source_b)
    if key_a and key_a == key_b:
        return True
    left, right = _normalize_source(source_a), _normalize_source(source_b)
    if not left or not right:
        return False
    return left == right or left in right or right in left


# 作品名之外的修饰词（媒介/版本/季数），判断"是否同一作品"时应忽略
_WORK_NOISE_TOKENS = (
    "电影",
    "电视剧",
    "剧版",
    "影版",
    "综艺",
    "纪录片",
    "网络剧",
    "网剧",
    "动画",
    "短片",
    "系列",
    "第一部",
    "第二部",
    "第一季",
    "第二季",
    "第三季",
    "高清版",
    "完整版",
    "中国大陆",
)


def _work_key(text: str) -> str:
    """把来源名归一化到「作品名」粒度。

    去掉括号内容（年份、播出平台、版本说明）、媒介/季数等修饰词、标点与数字，使
    「电视剧《甄嬛传》2011（高清版）」与「电视剧《甄嬛传》（2011，东方卫视播出）」
    归一到同一个 key；而《活着》/《福贵》、《致青春》剧版/影版仍可区分。
    """
    value = str(text or "")
    value = re.sub(r"[（(【\[].*?[)）】\]]", "", value)
    value = re.sub(r"[\s《》〈〉「」『』“”\"'·、,，.。:：\-—_/]+", "", value)
    for token in _WORK_NOISE_TOKENS:
        value = value.replace(token, "")
    value = re.sub(r"\d+", "", value)
    return value.lower()


def compute_verified_confidence(
    *,
    category: str,
    cast_on_screen: list[dict[str, Any]],
    candidates: list[dict[str, Any]],
    agreement: bool | None,
) -> tuple[str, list[str]]:
    """脚本判定置信度（D8）：不采信模型自评，只看结构化证据。

    Args:
        agreement: 双通道是否一致；``None`` 表示未做第二通道。

    Returns:
        ``(level, reasons)``，level ∈ {high, medium, low}。
    """
    on_screen = [
        item
        for item in cast_on_screen
        if isinstance(item, dict) and str(item.get("name", "")).strip()
    ]
    frames = {item.get("frame") for item in on_screen if item.get("frame") is not None}
    unresolved = [
        item
        for item in candidates
        if isinstance(item, dict) and not str(item.get("why_not", "")).strip()
    ]

    if category == CATEGORY_UNKNOWN or not on_screen:
        return "low", ["category=unknown 或画面上未对上任何卡司"]
    if agreement is False:
        # D8b：不一致不再直接丢弃，降为 medium 并进入家族级复核
        return "medium", ["两次独立判定给出的来源不一致，需家族级复核"]
    if len(on_screen) < 2:
        return "low", [f"画面上只对上 {len(on_screen)} 名卡司（需 ≥2）"]

    reasons = [f"{len(on_screen)} 名卡司在画面上被对上"]
    if unresolved:
        return "medium", reasons + [f"{len(unresolved)} 个备选未给出排除依据"]
    if len(frames) < 2:
        return "medium", reasons + [f"仅 {len(frames)} 帧可互证（需 ≥2）"]
    if agreement is None:
        return "medium", reasons + ["未做双通道一致性校验"]
    return "high", reasons + [f"{len(frames)} 帧互证，且备选均已排除"]


def apply_verification(
    record: dict[str, Any], second_pass: dict[str, Any] | None
) -> dict[str, Any]:
    """用双通道证据改写置信度与生产决策（D8）。"""
    agreement: bool | None
    if second_pass is None:
        agreement = None
    else:
        agreement = record["category"] == second_pass["category"] and sources_agree(
            record["source"], second_pass["source"]
        )

    level, reasons = compute_verified_confidence(
        category=record["category"],
        cast_on_screen=record.get("cast_on_screen") or [],
        candidates=record.get("candidates") or [],
        agreement=agreement,
    )
    review_candidates = _merge_review_candidates(record, second_pass)
    deferred, defer_reason = resolve_deferral(
        record["category"],
        bool(record.get("multi_story")),
        bool(str(record.get("source", "")).strip())
        and record.get("source") != CATEGORY_UNKNOWN,
    )
    # 来源未辨但候选清单里有具体来源 → 交给 P3 复核，而不是直接丢弃
    if deferred and defer_reason == DEFER_SOURCE_UNIDENTIFIED and review_candidates:
        deferred, defer_reason = False, None
    # 需要复核的家族（medium/low）不得直接进入第 2 层，先走 P3
    review_status = "not_required" if (deferred or level == "high") else "pending"

    passes = [{"source": record["source"], "category": record["category"]}]
    if second_pass is not None:
        passes.append(
            {"source": second_pass["source"], "category": second_pass["category"]}
        )

    updated = dict(record)
    updated["verified_confidence"] = level
    updated["confidence_reasons"] = reasons
    updated["agreement"] = agreement
    updated["passes"] = passes
    updated["review_candidates"] = review_candidates
    updated["review_status"] = review_status
    updated["deferred"] = deferred
    updated["defer_reason"] = defer_reason
    return updated


def _merge_review_candidates(
    record: dict[str, Any], second_pass: dict[str, Any] | None
) -> list[str]:
    """合并两个通道的来源与备选，供 P3 家族级复核做投票/二选一。"""
    merged: list[str] = []

    def add(name: Any) -> None:
        text = str(name or "").strip()
        if text and text != CATEGORY_UNKNOWN and text not in merged:
            merged.append(text)

    add(record.get("source"))
    if second_pass is not None:
        add(second_pass.get("source"))
    for container in (record, second_pass):
        if not isinstance(container, dict):
            continue
        for item in container.get("candidates") or []:
            if isinstance(item, dict):
                add(item.get("source"))
    return merged


def effective_review_status(record: dict[str, Any]) -> str:
    """读取复核状态；旧记录缺该字段时按 ``verified_confidence`` 推断（D8b 迁移）。

    推断方向偏保守：非 ``high`` 一律视为 ``pending``，避免未经复核就进入第 2 层。
    """
    status = record.get("review_status")
    if isinstance(status, str) and status:
        return status
    return "not_required" if record.get("verified_confidence") == "high" else "pending"


def set_source(
    record: dict[str, Any], new_source: str, *, cast: list[str] | None = None
) -> None:
    """更新家族来源，并维护 ``cast`` 的一致性（不变量）。

    旧的 ``cast`` 属于旧作品：来源一旦改变，若调用方没提供新卡司，就必须**清空**并标记
    ``cast_stale``——否则第 2 层会拿着旧作品的角色名去给新作品命名
    （2026-09-13 真实事故：`0031` 定为《花木兰》却仍用《芈月传》的「芈月/义渠王」）。
    """
    if new_source != record.get("source"):
        record["source"] = new_source
        if cast:
            record["cast"] = list(cast)
            record["cast_stale"] = False
        else:
            record["cast"] = []
            record["cast_stale"] = True
    elif cast:
        record["cast"] = list(cast)
        record["cast_stale"] = False


def normalize_classification(
    family_id: str, raw: dict[str, Any], *, n_clips: int
) -> dict[str, Any]:
    """把 LLM 原始输出规范化为家族分类记录（deferred 由脚本判定）。"""
    category = str(raw.get("category", CATEGORY_UNKNOWN))
    if category not in VALID_CATEGORIES:
        category = CATEGORY_UNKNOWN

    confidence = str(raw.get("confidence", "low"))
    if confidence not in CONFIDENCE_LEVELS:
        confidence = "low"

    multi_story = bool(raw.get("multi_story", False))
    source = str(raw.get("source") or CATEGORY_UNKNOWN)
    deferred, defer_reason = resolve_deferral(
        category, multi_story, bool(source.strip()) and source != CATEGORY_UNKNOWN
    )
    raw_cast = raw.get("cast") or []
    cast = [str(item) for item in raw_cast] if isinstance(raw_cast, list) else []
    evidence = raw.get("evidence") or {}
    raw_on_screen = raw.get("cast_on_screen") or []
    cast_on_screen = (
        [item for item in raw_on_screen if isinstance(item, dict)]
        if isinstance(raw_on_screen, list)
        else []
    )
    raw_candidates = raw.get("candidates") or []
    candidates = (
        [item for item in raw_candidates if isinstance(item, dict)]
        if isinstance(raw_candidates, list)
        else []
    )

    return {
        "family_id": family_id,
        "category": category,
        "source": source,
        "confidence": confidence,
        "multi_story": multi_story,
        "deferred": deferred,
        "defer_reason": defer_reason,
        "cast": cast,
        "cast_on_screen": cast_on_screen,
        "candidates": candidates,
        # 待 apply_verification 决定：high→not_required，其余→pending（P3 复核）
        "review_status": "not_required" if deferred else "pending",
        "evidence": evidence,
        "n_clips": n_clips,
    }


def render_provenance_markdown(record: dict[str, Any]) -> str:
    """渲染人读的来源证据链（source_provenance/{family}.md）。"""
    evidence = record.get("evidence") or {}
    visual = evidence.get("visual") or [] if isinstance(evidence, dict) else []
    text = evidence.get("text") or [] if isinstance(evidence, dict) else []
    cast = record.get("cast") or []

    lines = [
        f"# {record['family_id']} 来源档案",
        "",
        f"- 类别：`{record['category']}`",
        f"- 来源：{record['source']}",
        f"- 模型自评置信度：`{record['confidence']}`",
        f"- **脚本判定置信度：`{record.get('verified_confidence', 'n/a')}`**"
        f"（双通道一致：{record.get('agreement')}）",
        f"- 品牌级多桥段：{record['multi_story']}",
        f"- 生产决策：{'止步第 1 层' if record['deferred'] else '进入第 2 层'}"
        f"（{record['defer_reason'] or 'ok'}）",
        f"- 片段数：{record['n_clips']}",
        "",
        "## 置信度判定依据",
        "",
    ]
    lines += [f"- {item}" for item in (record.get("confidence_reasons") or [])] or [
        "- （无）"
    ]
    lines += ["", "## 两次独立判定", ""]
    lines += [
        f"- pass {index}：{item.get('source')}（{item.get('category')}）"
        for index, item in enumerate(record.get("passes") or [], start=1)
    ] or ["- （无）"]
    lines += [
        "",
        "## 画面证据",
        "",
    ]
    lines += [f"- {item}" for item in visual] or ["- （无）"]
    lines += ["", "## 台词证据", ""]
    lines += [f"- {item}" for item in text] or ["- （无）"]
    lines += ["", "## 卡司", ""]
    lines += [f"- {item}" for item in cast] or ["- （无）"]
    lines += ["", "## 画面可辨认演员（cast_on_screen）", ""]
    on_screen = record.get("cast_on_screen") or []
    lines += [
        f"- {item.get('name', '?')}（帧 {item.get('frame', '?')}）：{item.get('cue', '')}"
        for item in on_screen
    ] or ["- （无）"]
    lines += ["", "## 备选与排除依据（candidates）", ""]
    candidates = record.get("candidates") or []
    lines += [
        f"- {item.get('source', '?')}：{item.get('why_not', '')}" for item in candidates
    ] or ["- （无）"]
    lines += [""]
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# context.json 校验
# ---------------------------------------------------------------------------


def validate_context(payload: Any, *, expected_line: str | None = None) -> list[str]:
    """校验 context.json 是否符合 preprocess-plan §4.1 契约。

    Returns:
        错误信息列表；空列表表示通过。
    """
    errors: list[str] = []
    if not isinstance(payload, dict):
        return ["顶层必须是 JSON 对象"]

    for field in CONTEXT_FIELDS:
        if field not in payload:
            errors.append(f"缺少字段: {field}")
    if errors:
        return errors

    current_line = payload["current_line"]
    if not isinstance(current_line, str) or not current_line.strip():
        errors.append("current_line 必须是非空字符串")
    elif expected_line is not None and current_line != expected_line:
        errors.append("current_line 与 transcript.txt 不一致")

    dialogue_context = payload["dialogue_context"]
    if not isinstance(dialogue_context, str):
        errors.append("dialogue_context 必须是字符串")
    elif not dialogue_context.strip():
        errors.append("dialogue_context 不能为空")

    overview = payload["character_overview"]
    if not isinstance(overview, dict):
        errors.append("character_overview 必须是嵌套对象（不是 JSON 字符串）")
        return errors

    extra = (
        set(overview)
        - set(CHARACTER_OVERVIEW_FIELDS)
        - set(CHARACTER_OVERVIEW_OPTIONAL_FIELDS)
    )
    if extra:
        errors.append(f"character_overview 含多余字段: {sorted(extra)}")
    for field in CHARACTER_OVERVIEW_FIELDS:
        if field not in overview:
            errors.append(f"character_overview 缺少字段: {field}")

    if "scene_summary" in overview:
        scene_summary = overview["scene_summary"]
        if not isinstance(scene_summary, str) or not scene_summary.strip():
            errors.append("character_overview.scene_summary 若存在必须是非空字符串")

    name = overview.get("name")
    if not isinstance(name, str) or not name.strip():
        errors.append("character_overview.name 必须是非空字符串")

    traits = overview.get("traits")
    if not isinstance(traits, list) or not traits:
        errors.append("character_overview.traits 必须是非空字符串列表")
    elif not all(isinstance(item, str) and item.strip() for item in traits):
        errors.append("character_overview.traits 元素必须是非空字符串")

    emotion = overview.get("current_emotion")
    if not isinstance(emotion, str) or not emotion.strip():
        errors.append("character_overview.current_emotion 必须是非空字符串")

    return errors


def assemble_context(llm_output: dict[str, Any], current_line: str) -> dict[str, Any]:
    """把 LLM 输出装配成 context.json（current_line 由脚本注入，不由 LLM 改写）。"""
    return {
        "current_line": current_line,
        "dialogue_context": str(llm_output.get("dialogue_context", "")),
        "character_overview": llm_output.get("character_overview", {}),
    }


# ---------------------------------------------------------------------------
# 消息构建
# ---------------------------------------------------------------------------


def _image_block(image_path: Path, *, detail: str) -> dict[str, Any]:
    return {
        "type": "image_url",
        "image_url": {"url": encode_image_data_url(image_path), "detail": detail},
    }


def build_layer1_messages(
    family: FamilyScan,
    frame_entries: list[tuple[ClipEntry, Path]],
    *,
    detail: str,
) -> list[dict[str, Any]]:
    """构建第 1 层消息：家族元信息 + 各帧画面。"""
    header = (
        f"家族：{family.family_id}\n"
        f"片段数：{family.n_clips}\n"
        f"片段范围：{family.clips[0].clip_id} ~ {family.clips[-1].clip_id}\n"
        "以下是该家族的若干画面帧（含字幕）与对应片段台词。\n"
    )
    content: list[dict[str, Any]] = [{"type": "text", "text": header}]
    for index, (clip, image_path) in enumerate(frame_entries, start=1):
        transcript = read_transcript(clip.path) or "（无台词）"
        content.append(
            {
                "type": "text",
                "text": f"帧 {index}｜片段 {clip.clip_id}｜台词：{transcript}",
            }
        )
        content.append(_image_block(image_path, detail=detail))
    content.append({"type": "text", "text": "请按要求输出该家族来源识别的 JSON。"})
    return [
        {"role": "system", "content": SYSTEM_PROMPT_LAYER1},
        {"role": "user", "content": content},
    ]


def build_dialogue_lines(
    family: FamilyScan, index: int, span: int
) -> list[tuple[str, str, bool]]:
    """取当前片段 ±span 的台词窗口。

    Returns:
        ``(clip_id, text, is_current)`` 列表，按时间顺序。
    """
    lo = max(0, index - span)
    hi = min(family.n_clips, index + span + 1)
    window: list[tuple[str, str, bool]] = []
    for pos in range(lo, hi):
        clip = family.clips[pos]
        window.append((clip.clip_id, read_transcript(clip.path), pos == index))
    return window


def build_layer2_messages(
    family: FamilyScan,
    index: int,
    record: dict[str, Any],
    *,
    span: int,
) -> list[dict[str, Any]]:
    """构建第 2 层消息：家族来源档案 + 对话窗口（当前台词以 >>> 标记）。"""
    cast = render_cast(record.get("cast") or [])
    header = (
        f"来源：{record.get('source')}\n类别：{record.get('category')}\n卡司：{cast}\n"
    )
    lines = [
        "对话序列（按时间顺序；>>> 标记当前台词；行首 [i] 只是序号，**不是**说话人）："
    ]
    for offset, (_, text, is_current) in enumerate(
        build_dialogue_lines(family, index, span), start=1
    ):
        marker = ">>> " if is_current else "    "
        lines.append(f"{marker}[{offset}] {text or '（无台词）'}")
    lines.append(
        "\n请判断当前台词（>>> 行）的说话人，并输出 JSON。"
        "dialogue_context 每行的冒号前写实际说话人；不要照抄说明里的格式词，"
        "也不要用 [i] 或片段编号当说话人。"
    )
    user_text = header + "\n" + "\n".join(lines)
    return [
        {"role": "system", "content": SYSTEM_PROMPT_LAYER2},
        {"role": "user", "content": user_text},
    ]


def _strip_brackets(text: str) -> str:
    """去掉括号内容（年份/平台/版本说明），只留作品名主干。"""
    return re.sub(r"[（(【\[].*?[)）】\]]", "", str(text or "")).strip()


def render_cast(cast: list[str]) -> str:
    """把卡司渲染成「两个名字都给」的形式，供第 2 层标说话人。

    卡司里既有「演员（角色）」也有「角色（演员）」，顺序不统一；这里把括号内外都用
    ``·`` 连起来（如 ``葛优·徐福贵``），模型就能自己挑出角色名，不必猜顺序。
    """
    rendered: list[str] = []
    for item in cast:
        text = str(item).strip()
        if not text:
            continue
        match = re.match(r"^(.*?)[（(](.*?)[)）]$", text)
        if match:
            left, right = match.group(1).strip(), match.group(2).strip()
            rendered.append(f"{left}·{right}" if left and right else (left or right))
        else:
            rendered.append(text)
    return "、".join(rendered) or "（未知）"


def build_search_queries(record: dict[str, Any], *, max_queries: int = 4) -> list[str]:
    """为检索验证构造检索词：候选卡司表优先，其次画面演员反查。"""
    queries: list[str] = []

    def add(text: str) -> None:
        query = " ".join(str(text).split())
        if query and query not in queries:
            queries.append(query)

    for item in (record.get("review_candidates") or [])[:3]:
        core = _strip_brackets(item)
        if core:
            add(f"{core} 演员表 角色")

    for item in (record.get("cast_on_screen") or [])[:2]:
        if not isinstance(item, dict):
            continue
        name = str(item.get("name", "")).strip()
        if name and name not in ("未知", CATEGORY_UNKNOWN):
            add(f"{name} 演员 饰演 作品")

    source = _strip_brackets(record.get("source", ""))
    if source and source != CATEGORY_UNKNOWN:
        add(f"{source} 剧情 角色 简介")

    return queries[:max_queries]


def build_verify_messages(
    record: dict[str, Any], evidence_blocks: list[str]
) -> list[dict[str, Any]]:
    """构建检索验证消息：当前判定 + 候选清单 + 画面演员 + 检索证据。"""
    candidates = "、".join(str(x) for x in (record.get("review_candidates") or []))
    on_screen = (
        "、".join(
            f"{item.get('name')}（帧{item.get('frame')}）"
            for item in (record.get("cast_on_screen") or [])
            if isinstance(item, dict)
        )
        or "（无）"
    )
    header = (
        f"家族：{record.get('family_id')}\n"
        f"当前判定：{record.get('source')}（类别 {record.get('category')}）\n"
        f"候选清单：{candidates or '（无）'}\n"
        f"画面上可辨认的演员：{on_screen}\n\n"
        "外部检索证据：\n"
    )
    body = "\n\n".join(evidence_blocks) or "（检索无结果）"
    return [
        {"role": "system", "content": SYSTEM_PROMPT_VERIFY},
        {"role": "user", "content": f"{header}{body}\n\n请输出 JSON 判定。"},
    ]


def build_review_messages(
    family: FamilyScan,
    candidates: list[str],
    frame_entries: list[tuple[ClipEntry, Path]],
    *,
    detail: str,
) -> list[dict[str, Any]]:
    """构建家族级复核消息：候选清单 + 新一组画面帧。"""
    listing = "\n".join(
        f"{index}. {name}" for index, name in enumerate(candidates, start=1)
    )
    header = (
        f"家族：{family.family_id}\n"
        f"片段数：{family.n_clips}\n"
        "候选来源（只能从中选择）：\n"
        f"{listing}\n\n"
        "以下是该家族新抽取的画面帧与对应台词。\n"
    )
    content: list[dict[str, Any]] = [{"type": "text", "text": header}]
    for index, (clip, image_path) in enumerate(frame_entries, start=1):
        transcript = read_transcript(clip.path) or "（无台词）"
        content.append(
            {
                "type": "text",
                "text": f"帧 {index}｜片段 {clip.clip_id}｜台词：{transcript}",
            }
        )
        content.append(_image_block(image_path, detail=detail))
    content.append({"type": "text", "text": "请只从候选清单中选择一个，并输出 JSON。"})
    return [
        {"role": "system", "content": SYSTEM_PROMPT_REVIEW},
        {"role": "user", "content": content},
    ]


def aggregate_votes(
    votes: list[str], *, candidates: list[str], pass_sources: list[str]
) -> tuple[str | None, list[str]]:
    """汇总复核投票（D8b）。

    同一作品的不同写法（如「电视剧《甄嬛传》2011（高清版）」与
    「电视剧《甄嬛传》（2011，东方卫视高清版播出）」）按同一票计，
    避免为表述差异白白转人工。

    Returns:
        ``(chosen, reasons)``；``chosen=None`` 表示必须转人工（§3.3）。
    """
    reasons: list[str] = []
    if not candidates:
        return None, ["候选清单为空"]
    if not votes:
        return None, ["没有可用的投票"]

    candidate_keys = {_work_key(item) for item in candidates}
    candidate_keys.discard("")
    valid = [vote for vote in votes if _work_key(vote) in candidate_keys]
    if len(valid) != len(votes):
        reasons.append(f"{len(votes) - len(valid)} 票不在候选清单中（按无效处理）")
    if not valid:
        return None, reasons + ["没有有效票"]

    # 按作品名聚类，同一作品的多种写法合并计票
    clusters: list[list[str]] = []
    for vote in valid:
        key = _work_key(vote)
        for cluster in clusters:
            if _work_key(cluster[0]) == key:
                cluster.append(vote)
                break
        else:
            clusters.append([vote])

    top = max(clusters, key=len)
    if len(top) * 2 <= len(votes):
        counts = {cluster[0]: len(cluster) for cluster in clusters}
        return None, reasons + [f"投票无多数：{counts}"]

    chosen = max(top, key=len)  # 取信息最完整的写法
    pass_keys = {_work_key(item) for item in pass_sources}
    pass_keys.discard("")
    if _work_key(chosen) not in pass_keys:
        return None, reasons + [f"投票结果「{chosen}」与两个通道都不同，需人工确认"]
    reasons.append(f"{len(top)}/{len(votes)} 票选中「{chosen}」，且与既有通道一致")
    return chosen, reasons


# ---------------------------------------------------------------------------
# JSON 解析
# ---------------------------------------------------------------------------


def parse_json_content(content: str) -> dict[str, Any]:
    """解析模型返回的 JSON，容忍 ```json 代码块包裹。"""
    text = content.strip()
    if text.startswith("```"):
        text = re.sub(r"^```[a-zA-Z]*\s*", "", text)
        text = re.sub(r"\s*```$", "", text)
    try:
        payload = json.loads(text)
    except json.JSONDecodeError as exc:
        preview = text[:300] if text else "(空)"
        raise ValueError(f"模型返回内容不是合法 JSON: {preview!r}") from exc
    if not isinstance(payload, dict):
        raise ValueError(f"模型返回的 JSON 顶层不是对象: {type(payload)}")
    return payload


# ---------------------------------------------------------------------------
# 后端实现
# ---------------------------------------------------------------------------


class RateLimiter:
    """简单匀速限流器（requests_per_second 为 None 或 <=0 时不限速）。"""

    def __init__(self, requests_per_second: float | None) -> None:
        self._min_interval = (
            1.0 / requests_per_second
            if requests_per_second and requests_per_second > 0
            else 0.0
        )
        self._last = 0.0

    def acquire(self) -> None:
        if self._min_interval <= 0:
            return
        elapsed = time.monotonic() - self._last
        wait = self._min_interval - elapsed
        if wait > 0:
            time.sleep(wait)
        self._last = time.monotonic()


def _content_or_none(response: Any) -> str | None:
    """提取 ``message.content``；为空或缺失时返回 ``None``。"""
    content = response.choices[0].message.content
    if content is None or not str(content).strip():
        return None
    return str(content)


def _finish_reason(response: Any) -> str | None:
    """提取 ``finish_reason``（``length`` 表示被 max_tokens 截断）。"""
    choice = response.choices[0]
    reason = getattr(choice, "finish_reason", None)
    return str(reason) if reason is not None else None


def _usage_dict(response: Any) -> dict[str, Any] | None:
    """提取计费用量（DeepSeek 另含 prompt_cache_hit/miss_tokens）。"""
    usage = getattr(response, "usage", None)
    if usage is None:
        return None
    keys = (
        "prompt_tokens",
        "completion_tokens",
        "total_tokens",
        "prompt_cache_hit_tokens",
        "prompt_cache_miss_tokens",
    )
    data = {key: getattr(usage, key, None) for key in keys}
    return {key: value for key, value in data.items() if value is not None}


class DeepSeekBackend:
    """DeepSeek（OpenAI 兼容）对话后端，支持图片块与 thinking 开关。"""

    def __init__(self, cfg: DictConfig) -> None:
        self._api_base_url: str = cfg.api_base_url
        self._api_key_env: str = cfg.api_key_env
        self._model: str = cfg.model
        self._timeout: float = cfg.timeout
        self._max_retries: int = cfg.max_retries
        self._retry_delay: float = cfg.retry_delay
        self._max_tokens_ceiling: int = int(cfg.get("max_output_tokens_ceiling", 32768))
        self._limiter = RateLimiter(cfg.get("requests_per_second"))

    @property
    def max_tokens_ceiling(self) -> int:
        """输出 token 上限（供调用方在 JSON 解析失败时提升重试）。"""
        return self._max_tokens_ceiling

    def complete(
        self,
        messages: list[dict[str, Any]],
        *,
        max_tokens: int,
        temperature: float | None,
        thinking: bool,
        reasoning_effort: str | None,
    ) -> CompletionResult:
        import openai

        api_key = os.getenv(self._api_key_env)
        if not api_key:
            raise ValueError(
                f"环境变量 {self._api_key_env} 未设置。请运行: export {self._api_key_env}=sk-..."
            )

        client = openai.OpenAI(
            api_key=api_key,
            base_url=self._api_base_url,
            timeout=httpx.Timeout(self._timeout),
        )
        kwargs: dict[str, Any] = {
            "model": self._model,
            "messages": messages,
            "max_tokens": max_tokens,
            "response_format": {"type": "json_object"},
            "extra_body": {"thinking": {"type": "enabled" if thinking else "disabled"}},
        }
        # thinking 模式不支持 temperature（官方文档），仅在非思考模式传
        if not thinking and temperature is not None:
            kwargs["temperature"] = temperature
        if thinking and reasoning_effort:
            kwargs["reasoning_effort"] = reasoning_effort

        response = self._call_with_retry(client, kwargs)
        content = _content_or_none(response)
        finish_reason = _finish_reason(response)
        # content 为空、或被 max_tokens 截断（如 JSON 写一半）→ 逐步提升额度重试
        escalated = 0
        while (
            (content is None or finish_reason == "length")
            and kwargs["max_tokens"] < self._max_tokens_ceiling
            and escalated < 3
        ):
            raised = min(kwargs["max_tokens"] * 2, self._max_tokens_ceiling)
            if raised == kwargs["max_tokens"]:
                break
            escalated += 1
            logger.warning(
                "输出未完成（content_empty=%s, finish_reason=%s，上限 %d tokens），"
                "提升到 %d 重试",
                content is None,
                finish_reason,
                kwargs["max_tokens"],
                raised,
            )
            kwargs["max_tokens"] = raised
            response = self._call_with_retry(client, kwargs)
            content = _content_or_none(response)
            finish_reason = _finish_reason(response)

        if content is None:
            choice = response.choices[0]
            reasoning = getattr(choice.message, "reasoning_content", None) or ""
            raise RuntimeError(
                "模型返回空 content"
                f"（finish_reason={getattr(choice, 'finish_reason', None)}, "
                f"reasoning_chars={len(str(reasoning))}）"
                "；thinking 模式下思维链可能占满了 max_tokens"
            )
        return CompletionResult(content=content, usage=_usage_dict(response))

    def _call_with_retry(self, client: Any, kwargs: dict[str, Any]) -> Any:
        import openai

        last_error: Exception | None = None
        for attempt in range(self._max_retries + 1):
            self._limiter.acquire()
            try:
                return client.chat.completions.create(**kwargs)
            except openai.BadRequestError as exc:
                message = str(exc).lower()
                if ("thinking" in message or "reasoning" in message) and "thinking" in (
                    kwargs.get("extra_body") or {}
                ):
                    logger.warning("API 不支持 thinking 参数，回退后重试")
                    kwargs = {
                        k: v for k, v in kwargs.items() if k != "reasoning_effort"
                    }
                    kwargs["extra_body"] = {}
                    continue
                raise
            except (
                openai.RateLimitError,
                openai.APITimeoutError,
                openai.APIConnectionError,
                httpx.TimeoutException,
                httpx.ConnectError,
            ) as exc:
                last_error = exc
                delay = self._retry_delay * (2**attempt)
                logger.warning(
                    "调用失败(%s)，%.0fs 后重试 (%d/%d)",
                    type(exc).__name__,
                    delay,
                    attempt + 1,
                    self._max_retries,
                )
                time.sleep(delay)
        raise RuntimeError(
            f"API 调用失败（已重试 {self._max_retries} 次）: {last_error}"
        )


# ---------------------------------------------------------------------------
# 编排
# ---------------------------------------------------------------------------


def _load_json(path: Path) -> dict[str, Any]:
    if not path.is_file():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        logger.warning("%s 解析失败，忽略", path)
        return {}
    return data if isinstance(data, dict) else {}


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )


def persist_classification(
    out_root: Path, records: dict[str, dict[str, Any]], *, touched: Iterable[str]
) -> dict[str, dict[str, Any]]:
    """把 ``touched`` 家族的记录**合并**写回 ``family_classification.json``。

    为什么不用 ``_write_json(records)``：调用方可能只拿到**过滤后**的子集
    （如 ``--families`` 抽检），直接整文件覆盖会抹掉未涉及的家族
    （2026-09-13 真实事故：`verify` 把 61 条冲成 8 条）。

    Returns:
        合并后的完整记录。
    """
    path = out_root / CLASSIFICATION_FILENAME
    merged = _load_json(path)
    for family_id in touched:
        if family_id in records:
            merged[family_id] = records[family_id]
    _write_json(path, merged)
    return merged


def estimate_layer1_tokens(n_frames: int) -> int:
    """dry-run 估算：按单图上限计。"""
    return n_frames * MAX_IMAGE_TOKENS


def _accumulate_usage(
    log: list[dict[str, Any]],
    *,
    family_id: str,
    pass_index: int,
    usage: dict[str, Any] | None,
) -> None:
    if usage:
        log.append({"family_id": family_id, "pass": pass_index, **usage})


def _sum_usage(log: list[dict[str, Any]]) -> dict[str, int]:
    keys = (
        "prompt_tokens",
        "completion_tokens",
        "total_tokens",
        "prompt_cache_hit_tokens",
        "prompt_cache_miss_tokens",
    )
    totals: dict[str, int] = {}
    for entry in log:
        for key in keys:
            value = entry.get(key)
            if isinstance(value, int):
                totals[key] = totals.get(key, 0) + value
    return totals


def _complete_json(
    backend: ChatBackend,
    messages: list[dict[str, Any]],
    *,
    max_tokens: int,
    temperature: float | None,
    thinking: bool,
    reasoning_effort: str | None,
    max_attempts: int = 2,
) -> tuple[dict[str, Any], dict[str, Any] | None]:
    """调用后端并解析 JSON；解析失败时提升 max_tokens 重试（截断兜底）。

    Returns:
        ``(payload, usage)``。

    Raises:
        ValueError: 重试后仍无法解析为 JSON。
    """
    ceiling = int(getattr(backend, "max_tokens_ceiling", 32768))
    tokens = max_tokens
    last_error: Exception | None = None
    for attempt in range(max_attempts):
        result = backend.complete(
            messages,
            max_tokens=tokens,
            temperature=temperature,
            thinking=thinking,
            reasoning_effort=reasoning_effort,
        )
        try:
            return parse_json_content(result.content), result.usage
        except ValueError as exc:
            last_error = exc
            raised = min(tokens * 2, ceiling)
            if attempt + 1 >= max_attempts or raised == tokens:
                break
            logger.warning(
                "JSON 解析失败（第 %d 次，max_tokens=%d），提升到 %d 重试",
                attempt + 1,
                tokens,
                raised,
            )
            tokens = raised
    raise ValueError(f"模型返回内容无法解析为 JSON（已重试）: {last_error}")


def classify_family_once(
    family: FamilyScan,
    frame_entries: list[tuple[ClipEntry, Path]],
    *,
    backend: ChatBackend,
    detail: str,
    max_tokens: int,
    thinking: bool,
    reasoning_effort: str | None,
    force: bool,
) -> tuple[dict[str, Any], dict[str, Any] | None]:
    """抽帧 + 一次家族来源识别。

    Returns:
        ``(分类记录, usage)``。
    """
    for clip, image_path in frame_entries:
        if force or not image_path.is_file():
            extract_frame(clip.path / VIDEO_FILENAME, image_path)

    messages = build_layer1_messages(family, frame_entries, detail=detail)
    raw, usage = _complete_json(
        backend,
        messages,
        max_tokens=max_tokens,
        temperature=None,
        thinking=thinking,
        reasoning_effort=reasoning_effort,
    )
    record = normalize_classification(family.family_id, raw, n_clips=family.n_clips)
    return record, usage


def run_layer1(
    families: list[FamilyScan],
    cfg: DictConfig,
    *,
    backend: ChatBackend | None,
    out_root: Path,
    dry_run: bool,
    force: bool,
) -> dict[str, dict[str, Any]]:
    """第 1 层：家族来源识别。"""
    layer1_cfg = cfg.layer1
    n_frames = int(layer1_cfg.n_frames)
    detail = str(layer1_cfg.detail)
    thinking = str(layer1_cfg.thinking) == "enabled"
    reasoning_effort = layer1_cfg.get("reasoning_effort")
    max_tokens = int(layer1_cfg.max_tokens)
    dual_pass = bool(layer1_cfg.get("dual_pass", True))

    classification_path = out_root / CLASSIFICATION_FILENAME
    errors_path = out_root / CLASSIFICATION_ERRORS_FILENAME
    usage_path = out_root / USAGE_LAYER1_FILENAME
    # 始终加载既有结果：--force 只重跑选中的家族，不清空其它家族
    records: dict[str, dict[str, Any]] = _load_json(classification_path)
    errors: dict[str, str] = _load_json(errors_path)
    usage_log: list[dict[str, Any]] = []

    for family in families:
        if family.family_id in records and not force:
            logger.info("[skip] 已分类: %s", family.family_id)
            continue

        positions = select_frame_positions(family.n_clips, n_frames)
        frame_dir = out_root / "frames" / family.family_id
        frame_entries: list[tuple[ClipEntry, Path]] = [
            (
                family.clips[pos],
                frame_dir / f"{family.clips[pos].clip_id}.jpg",
            )
            for pos in positions
        ]
        alt_positions = (
            select_frame_positions_alt(family.n_clips, n_frames) if dual_pass else []
        )
        alt_dir = frame_dir / "pass2"
        alt_entries: list[tuple[ClipEntry, Path]] = [
            (family.clips[pos], alt_dir / f"{family.clips[pos].clip_id}.jpg")
            for pos in alt_positions
        ]

        estimate = estimate_layer1_tokens(len(frame_entries) + len(alt_entries))
        if dry_run:
            logger.info(
                "[dry-run] %s: %d 片段 → 抽 %d 帧 ×2 通道（≤%d vision tokens）",
                family.family_id,
                family.n_clips,
                len(frame_entries) + len(alt_entries),
                estimate,
            )
            continue

        if backend is None:
            raise RuntimeError("非 dry-run 模式必须提供 backend")

        # 单个家族失败不中断整批；错误单独记录，便于重跑时补做
        try:
            record, usage = classify_family_once(
                family,
                frame_entries,
                backend=backend,
                detail=detail,
                max_tokens=max_tokens,
                thinking=thinking,
                reasoning_effort=reasoning_effort,
                force=force,
            )
            _accumulate_usage(
                usage_log, family_id=family.family_id, pass_index=1, usage=usage
            )
            second_pass: dict[str, Any] | None = None
            if alt_entries:
                # 第二通道：换一组帧独立再判，用于一致性校验（D8）
                second_pass, usage2 = classify_family_once(
                    family,
                    alt_entries,
                    backend=backend,
                    detail=detail,
                    max_tokens=max_tokens,
                    thinking=thinking,
                    reasoning_effort=reasoning_effort,
                    force=force,
                )
                _accumulate_usage(
                    usage_log,
                    family_id=family.family_id,
                    pass_index=2,
                    usage=usage2,
                )
            record = apply_verification(record, second_pass)
        except Exception as exc:
            logger.error(
                "[layer1] %s 识别失败: %s", family.family_id, exc, exc_info=True
            )
            errors[family.family_id] = f"{type(exc).__name__}: {exc}"
            _write_json(errors_path, errors)
            continue

        records[family.family_id] = record
        errors.pop(family.family_id, None)
        provenance_path = out_root / "source_provenance" / f"{family.family_id}.md"
        provenance_path.parent.mkdir(parents=True, exist_ok=True)
        provenance_path.write_text(render_provenance_markdown(record), encoding="utf-8")
        # 增量落盘：中途失败不丢已完成家族
        _write_json(classification_path, records)
        _write_json(errors_path, errors)
        logger.info(
            "[layer1] %s → %s（%s，自评=%s → 判定=%s，deferred=%s）",
            family.family_id,
            record["source"],
            record["category"],
            record["confidence"],
            record.get("verified_confidence"),
            record["deferred"],
        )

    if not dry_run:
        _write_json(classification_path, records)
        _write_json(errors_path, errors)
        _write_json(usage_path, {"calls": usage_log, "totals": _sum_usage(usage_log)})
        if errors:
            logger.warning("第 1 层有 %d 个家族失败: %s", len(errors), list(errors))
    return records


def review_family_once(
    family: FamilyScan,
    frame_entries: list[tuple[ClipEntry, Path]],
    candidates: list[str],
    *,
    backend: ChatBackend,
    detail: str,
    max_tokens: int,
    thinking: bool,
    reasoning_effort: str | None,
    force: bool,
) -> tuple[str, dict[str, Any] | None]:
    """抽帧 + 一次候选约束式复核投票。

    Returns:
        ``(chosen, usage)``；``chosen`` 为模型选中的候选原文（可能是 ``none``）。
    """
    for clip, image_path in frame_entries:
        if force or not image_path.is_file():
            extract_frame(clip.path / VIDEO_FILENAME, image_path)

    messages = build_review_messages(family, candidates, frame_entries, detail=detail)
    raw, usage = _complete_json(
        backend,
        messages,
        max_tokens=max_tokens,
        temperature=None,
        thinking=thinking,
        reasoning_effort=reasoning_effort,
    )
    return str(raw.get("chosen", "")).strip(), usage


def run_review(
    families: list[FamilyScan],
    records: dict[str, dict[str, Any]],
    cfg: DictConfig,
    *,
    backend: ChatBackend | None,
    out_root: Path,
    dry_run: bool,
    force: bool,
) -> dict[str, Any]:
    """P3：家族级复核（候选投票 + 二选一 + 人工介入兜底）。"""
    review_cfg = cfg.review
    rounds = int(review_cfg.vote_rounds)
    n_frames = int(review_cfg.n_frames)
    detail = str(review_cfg.detail)
    thinking = str(review_cfg.thinking) == "enabled"
    reasoning_effort = review_cfg.get("reasoning_effort")
    max_tokens = int(review_cfg.max_tokens)

    classification_path = out_root / CLASSIFICATION_FILENAME
    queue_path = out_root / REVIEW_QUEUE_FILENAME
    usage_path = out_root / USAGE_REVIEW_FILENAME
    queue: dict[str, Any] = {"resolved": {}, "needs_human": {}}
    usage_log: list[dict[str, Any]] = []

    for family in families:
        record = records.get(family.family_id)
        if record is None or record.get("deferred"):
            continue
        status = effective_review_status(record)
        # not_required：无需复核；resolved_by_human：人工已定案，不得被再次覆盖
        if status in ("not_required", "resolved_by_human"):
            continue
        if status in ("resolved_by_vote", "needs_human") and not force:
            logger.info("[skip] 已复核(%s): %s", status, family.family_id)
            continue

        candidates = [str(item) for item in (record.get("review_candidates") or [])]
        if dry_run:
            logger.info(
                "[dry-run] %s: 候选 %s → 投票 %d 轮",
                family.family_id,
                candidates,
                rounds,
            )
            continue
        if backend is None:
            raise RuntimeError("非 dry-run 模式必须提供 backend")

        pass_sources = [str(item.get("source")) for item in record.get("passes") or []]
        used: list[list[int]] = [
            group
            for group in (
                select_frame_positions(family.n_clips, n_frames),
                select_frame_positions_alt(family.n_clips, n_frames),
            )
            if group
        ]
        votes: list[str] = []
        vote_frame_groups: list[list[int]] = []
        vote_dir = out_root / "frames" / family.family_id / "review"
        try:
            for round_index in range(rounds):
                positions = select_frame_positions_vote(
                    family.n_clips, n_frames, used=used
                )
                if not positions:
                    break
                used.append(positions)
                vote_frame_groups.append(positions)
                entries = [
                    (
                        family.clips[pos],
                        vote_dir
                        / f"r{round_index + 1}_{family.clips[pos].clip_id}.jpg",
                    )
                    for pos in positions
                ]
                chosen, usage = review_family_once(
                    family,
                    entries,
                    candidates,
                    backend=backend,
                    detail=detail,
                    max_tokens=max_tokens,
                    thinking=thinking,
                    reasoning_effort=reasoning_effort,
                    force=force,
                )
                _accumulate_usage(
                    usage_log,
                    family_id=family.family_id,
                    pass_index=round_index + 1,
                    usage=usage,
                )
                votes.append(chosen)
        except Exception as exc:
            logger.error(
                "[review] %s 复核失败: %s", family.family_id, exc, exc_info=True
            )
            record["review_status"] = "needs_human"
            record["review_evidence"] = {
                "votes": votes,
                "reasons": [f"复核异常: {type(exc).__name__}: {exc}"],
            }
            queue["needs_human"][family.family_id] = record["review_evidence"]
            _write_json(classification_path, records)
            _write_json(queue_path, queue)
            continue

        chosen, reasons = aggregate_votes(
            votes, candidates=candidates, pass_sources=pass_sources
        )
        record["review_evidence"] = {
            "votes": votes,
            "reasons": reasons,
            "vote_frames": vote_frame_groups,
        }
        if chosen is None:
            record["review_status"] = "needs_human"
            queue["needs_human"][family.family_id] = {
                "candidates": candidates,
                "votes": votes,
                "reasons": reasons,
            }
            logger.warning(
                "[review] %s → 转人工：%s", family.family_id, "; ".join(reasons)
            )
        else:
            record["review_status"] = "resolved_by_vote"
            # 来源改判 → 旧 cast 失效，由 cast_stale 标出（见 set_source）
            set_source(record, chosen)
            queue["resolved"][family.family_id] = {
                "source": chosen,
                "votes": votes,
                "reasons": reasons,
            }
            logger.info(
                "[review] %s → 定为 %s（票：%s）", family.family_id, chosen, votes
            )

        _write_json(classification_path, records)
        _write_json(queue_path, queue)

    if not dry_run:
        _write_json(queue_path, queue)
        _write_json(usage_path, {"calls": usage_log, "totals": _sum_usage(usage_log)})
        logger.info(
            "P3 复核完成：投票定案 %d，转人工 %d",
            len(queue["resolved"]),
            len(queue["needs_human"]),
        )
    return queue


def verify_sources_with_retrieval(
    records: dict[str, dict[str, Any]],
    cfg: DictConfig,
    *,
    backend: ChatBackend | None,
    out_root: Path,
    dry_run: bool,
    force: bool,
    family_ids: set[str] | None = None,
    include_human_verified: bool = False,
    limit: int | None = None,
) -> dict[str, Any]:
    """检索验证（D9/A′）：对**未经人工核对**的家族用外部检索证据抽检。

    - 目标集合：未 deferred 且 `review_status != resolved_by_human` 的家族；
      ``include_human_verified=True`` 时也处理人工定案家族，但**只回填 cast，绝不改来源**
      （人工结论优先；若检索结论与之冲突，只记进报告）；
    - 每家族先跑若干次检索（候选卡司表 / 画面演员反查），再让模型据证据判定；
    - `verdict=revise` 时**不直接改判**，而是置为 `needs_human`，避免以检索结论静默覆盖。

    Returns:
        逐家族报告（含 verdict / 双方来源 / 是否一致 / 用过的检索词）。
    """
    vcfg = cfg.verify
    max_queries = int(vcfg.searches_per_family)
    max_results = int(vcfg.max_results)
    thinking = str(vcfg.thinking) == "enabled"
    reasoning_effort = vcfg.get("reasoning_effort")
    max_tokens = int(vcfg.max_tokens)
    timeout = float(vcfg.timeout)
    key_file = vcfg.get("key_file")
    env_var = str(vcfg.get("api_key_env", "TAVILY_API_KEY"))

    report_path = out_root / RETRIEVAL_REPORT_FILENAME
    usage_path = out_root / USAGE_VERIFY_FILENAME
    report: dict[str, Any] = {}
    usage_log: list[dict[str, Any]] = []
    touched: list[str] = []

    targets: list[tuple[str, dict[str, Any]]] = []
    for family_id, record in records.items():
        if family_ids is not None and family_id not in family_ids:
            continue
        if record.get("deferred"):
            continue
        human_verified = effective_review_status(record) == "resolved_by_human"
        if human_verified and not include_human_verified:
            continue
        if record.get("retrieval_verification") and not force:
            continue
        targets.append((family_id, record))
    targets.sort(key=lambda item: item[0])
    if limit is not None:
        targets = targets[:limit]

    logger.info("检索验证目标：%d 个家族", len(targets))

    for family_id, record in targets:
        queries = build_search_queries(record, max_queries=max_queries)
        if dry_run:
            logger.info("[dry-run] %s: %s", family_id, queries)
            continue
        if backend is None:
            raise RuntimeError("非 dry-run 模式必须提供 backend")

        evidence_blocks: list[str] = []
        try:
            api_key = resolve_api_key(key_file, env_var)
            for query in queries:
                data = tavily_search(
                    query, api_key=api_key, max_results=max_results, timeout=timeout
                )
                evidence_blocks.append(render_text(query, data))
        except WebSearchError as exc:
            logger.error("[verify] %s 检索失败: %s", family_id, exc)
            report[family_id] = {"status": "search_error", "error": str(exc)}
            continue

        try:
            payload, usage = _complete_json(
                backend,
                build_verify_messages(record, evidence_blocks),
                max_tokens=max_tokens,
                temperature=None,
                thinking=thinking,
                reasoning_effort=reasoning_effort,
            )
            _accumulate_usage(usage_log, family_id=family_id, pass_index=1, usage=usage)
        except Exception as exc:
            logger.error("[verify] %s 判定失败: %s", family_id, exc, exc_info=True)
            report[family_id] = {"status": "judge_error", "error": str(exc)}
            continue

        verdict = str(payload.get("verdict", "inconclusive")).strip().lower()
        if verdict not in ("confirm", "revise", "inconclusive"):
            verdict = "inconclusive"
        judged_source = str(payload.get("source", record.get("source", "")))
        # agree 只看「是否同一作品」；verdict 另表证据强度（inconclusive 也可能是同一作品）
        agree = sources_agree(record.get("source", ""), judged_source)
        entry = {
            "status": "ok",
            "verdict": verdict,
            "agree": agree,
            "pipeline_source": record.get("source"),
            "judged_source": judged_source,
            "reason": payload.get("reason"),
            "queries": queries,
        }
        judged_cast = [
            str(item) for item in (payload.get("cast") or []) if str(item).strip()
        ]
        if judged_cast:
            entry["cast"] = judged_cast
        # 检索判定与流水线指向同一作品时才回填卡司；并顺带修掉「来源改判但 cast 陈旧」的问题
        if agree and judged_cast:
            set_source(record, record.get("source", judged_source), cast=judged_cast)
        report[family_id] = entry
        record["retrieval_verification"] = entry
        if verdict == "revise":
            # 检索结论与流水线冲突：只标记，不静默改判；人工已定案的家族不推翻
            if effective_review_status(record) != "resolved_by_human":
                record["review_status"] = "needs_human"
            else:
                entry["human_override"] = True
        logger.info(
            "[verify] %s → %s（一致=%s，判定=%s）",
            family_id,
            verdict,
            agree,
            judged_source,
        )
        touched.append(family_id)
        # 合并写回：绝不能把过滤后的子集整文件覆盖（见 persist_classification 注释）
        persist_classification(out_root, records, touched=touched)
        _write_json(report_path, report)

    if not dry_run:
        _write_json(report_path, report)
        _write_json(usage_path, {"calls": usage_log, "totals": _sum_usage(usage_log)})
        n_confirm = sum(
            1 for item in report.values() if item.get("verdict") == "confirm"
        )
        n_revise = sum(1 for item in report.values() if item.get("verdict") == "revise")
        n_incon = sum(
            1 for item in report.values() if item.get("verdict") == "inconclusive"
        )
        logger.info(
            "检索验证完成：confirm %d，revise %d，inconclusive %d",
            n_confirm,
            n_revise,
            n_incon,
        )
    return report


def run_layer2(
    families: list[FamilyScan],
    records: dict[str, dict[str, Any]],
    cfg: DictConfig,
    *,
    backend: ChatBackend | None,
    out_root: Path,
    dry_run: bool,
    force: bool,
    max_clips_per_family: int | None = None,
) -> dict[str, Any]:
    """第 2 层：逐片段生成 context.json（策略 A，按家族摊销）。"""
    layer2_cfg = cfg.layer2
    span = int(layer2_cfg.neighbor_span)
    thinking = str(layer2_cfg.thinking) == "enabled"
    max_tokens = int(layer2_cfg.max_tokens)
    temperature = layer2_cfg.get("temperature")

    qa_report: dict[str, Any] = {}
    usage_log: list[dict[str, Any]] = []
    n_written = 0
    n_skipped = 0
    n_failed = 0

    for family in families:
        record = records.get(family.family_id)
        if record is None:
            logger.warning("[skip] 无分类记录: %s", family.family_id)
            continue
        if record.get("deferred"):
            logger.info(
                "[skip] 家族已暂缓（%s）: %s",
                record.get("defer_reason"),
                family.family_id,
            )
            continue
        if effective_review_status(record) in ("pending", "needs_human"):
            logger.info(
                "[skip] 家族待 P3 复核（%s）: %s",
                effective_review_status(record),
                family.family_id,
            )
            continue

        clip_indices = list(range(family.n_clips))
        if max_clips_per_family is not None:
            clip_indices = clip_indices[:max_clips_per_family]
        for index in clip_indices:
            clip = family.clips[index]
            context_path = clip.path / CONTEXT_FILENAME
            current_line = read_transcript(clip.path)
            if not current_line:
                n_failed += 1
                qa_report[clip.clip_id] = {"status": "error", "reason": "空台词"}
                continue

            if context_path.is_file() and not force:
                existing = _load_json(context_path)
                if not validate_context(existing, expected_line=current_line):
                    n_skipped += 1
                    qa_report[clip.clip_id] = {"status": "skipped"}
                    continue

            if dry_run:
                logger.info("[dry-run] %s: 将生成 context.json", clip.clip_id)
                continue

            if backend is None:
                raise RuntimeError("非 dry-run 模式必须提供 backend")

            # 单个片段失败不中断家族/整批
            try:
                messages = build_layer2_messages(family, index, record, span=span)
                result = backend.complete(
                    messages,
                    max_tokens=max_tokens,
                    temperature=temperature,
                    thinking=thinking,
                    reasoning_effort=None,
                )
                _accumulate_usage(
                    usage_log,
                    family_id=family.family_id,
                    pass_index=1,
                    usage=result.usage,
                )
                raw = parse_json_content(result.content)
            except Exception as exc:
                n_failed += 1
                qa_report[clip.clip_id] = {
                    "status": "error",
                    "family_id": family.family_id,
                    "error": f"{type(exc).__name__}: {exc}",
                }
                logger.error("[layer2] %s 生成失败: %s", clip.clip_id, exc)
                continue

            payload = assemble_context(raw, current_line)
            errors = validate_context(payload, expected_line=current_line)
            if errors:
                n_failed += 1
                qa_report[clip.clip_id] = {"status": "error", "errors": errors}
                logger.warning("[layer2] %s 校验失败: %s", clip.clip_id, errors)
                continue

            _write_json(context_path, payload)
            n_written += 1
            qa_report[clip.clip_id] = {
                "status": "ok",
                "family_id": family.family_id,
                "confidence": raw.get("confidence"),
                "needs_frame": raw.get("needs_frame"),
            }
            logger.info("[layer2] %s 已写入", clip.clip_id)

        if not dry_run:
            _write_json(out_root / QA_REPORT_FILENAME, qa_report)

    if not dry_run:
        _write_json(out_root / QA_REPORT_FILENAME, qa_report)
        _write_json(
            out_root / USAGE_LAYER2_FILENAME,
            {"calls": usage_log, "totals": _sum_usage(usage_log)},
        )
    logger.info(
        "第 2 层完成: 写入 %d, 跳过 %d, 失败 %d", n_written, n_skipped, n_failed
    )
    return qa_report


def run_validate(families: list[FamilyScan]) -> dict[str, Any]:
    """校验已存在的 context.json，返回逐片段结果。"""
    report: dict[str, Any] = {}
    for family in families:
        for clip in family.clips:
            context_path = clip.path / CONTEXT_FILENAME
            if not context_path.is_file():
                continue
            payload = _load_json(context_path)
            errors = validate_context(
                payload, expected_line=read_transcript(clip.path) or None
            )
            report[clip.clip_id] = {"ok": not errors, "errors": errors}
    n_ok = sum(1 for item in report.values() if item["ok"])
    logger.info("校验完成: %d 个 context.json，%d 通过", len(report), n_ok)
    return report


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def _build_parser() -> argparse.ArgumentParser:
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument(
        "--cfg", default="configs/pipeline/default.yaml", help="管线配置文件路径"
    )
    common.add_argument("--raw-root", default=None, help="片段根目录（默认取配置）")
    common.add_argument("--out-root", default=None, help="家族产物目录（默认取配置）")
    common.add_argument(
        "--families", default=None, help="逗号分隔的家族 id 过滤（默认全部）"
    )
    common.add_argument("--limit", type=int, default=None, help="最多处理多少个家族")
    common.add_argument(
        "--clips-per-family",
        type=int,
        default=None,
        help="第 2 层每个家族最多处理多少个片段（pilot 用；默认全部）",
    )
    common.add_argument(
        "--include-human-verified",
        action="store_true",
        help="verify：也处理人工定案家族（只回填 cast，不改来源）",
    )
    common.add_argument("--force", action="store_true", help="覆盖已有产物")
    common.add_argument(
        "--dry-run", action="store_true", help="只输出计划，不调用 API、不写文件"
    )

    parser = argparse.ArgumentParser(
        description="cs2_video 背景上下文生成（家族来源识别 + context.json）",
    )
    sub = parser.add_subparsers(dest="command", required=True)
    for name, help_text in (
        ("scan", "扫描家族与片段，输出计划"),
        ("classify", "第 1 层：家族来源识别"),
        ("review", "P3：家族级复核（候选投票 + 人工介入）"),
        ("verify", "检索验证：用外部检索证据抽检未人工核对的家族"),
        ("generate", "第 2 层：逐片段生成 context.json"),
        ("validate", "校验已生成的 context.json"),
    ):
        sub.add_parser(name, parents=[common], help=help_text)
    return parser


def _select_families(
    families: list[FamilyScan], names: str | None, limit: int | None
) -> list[FamilyScan]:
    selected = families
    if names:
        wanted = {item.strip() for item in names.split(",") if item.strip()}
        selected = [f for f in selected if f.family_id in wanted]
    if limit is not None:
        selected = selected[:limit]
    return selected


def main() -> None:
    """CLI 入口。"""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    args = _build_parser().parse_args()

    if not os.path.isfile(args.cfg):
        print(f"错误: 配置文件不存在: {args.cfg}", file=sys.stderr)
        sys.exit(1)

    cfg = OmegaConf.load(args.cfg).context_generate
    raw_root = Path(args.raw_root or cfg.raw_root)
    out_root = Path(args.out_root or cfg.output_root)

    families = _select_families(
        scan_families(raw_root, str(cfg.family_prefix)), args.families, args.limit
    )
    logger.info("扫描到 %d 个家族", len(families))

    if args.command == "scan":
        for family in families:
            positions = select_frame_positions(family.n_clips, int(cfg.layer1.n_frames))
            logger.info(
                "%s: %d 片段，抽帧下标 %s", family.family_id, family.n_clips, positions
            )
        print(
            json.dumps(
                {family.family_id: family.n_clips for family in families},
                ensure_ascii=False,
                indent=2,
            )
        )
        return

    backend: ChatBackend | None = None
    if not args.dry_run:
        backend = DeepSeekBackend(cfg)

    if args.command == "classify":
        run_layer1(
            families,
            cfg,
            backend=backend,
            out_root=out_root,
            dry_run=args.dry_run,
            force=args.force,
        )
    elif args.command == "review":
        records = _load_json(out_root / CLASSIFICATION_FILENAME)
        run_review(
            families,
            records,
            cfg,
            backend=backend,
            out_root=out_root,
            dry_run=args.dry_run,
            force=args.force,
        )
    elif args.command == "verify":
        records = _load_json(out_root / CLASSIFICATION_FILENAME)
        wanted = (
            {item.strip() for item in args.families.split(",") if item.strip()}
            if args.families
            else None
        )
        verify_sources_with_retrieval(
            records,
            cfg,
            backend=backend,
            out_root=out_root,
            dry_run=args.dry_run,
            force=args.force,
            family_ids=wanted,
            include_human_verified=args.include_human_verified,
            limit=args.limit,
        )
    elif args.command == "generate":
        records = _load_json(out_root / CLASSIFICATION_FILENAME)
        run_layer2(
            families,
            records,
            cfg,
            backend=backend,
            out_root=out_root,
            dry_run=args.dry_run,
            force=args.force,
            max_clips_per_family=args.clips_per_family,
        )
    elif args.command == "validate":
        run_validate(families)


if __name__ == "__main__":
    main()
