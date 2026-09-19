"""剧本驱动的「背景上下文」生成：§12.19 四步架构的产品化实现。

四步（详见 docs/plans/cs2-context-generation-plan.md §12.19/§12.26/§12.27）：

1. **剧本资料**：:mod:`src.data.script_parse` 解析 `data/context/cs2_video/transcripts/*.txt`。
2. **视觉锁角色**：人脸聚类（:mod:`src.data.face_cluster` 产出 ``character_clusters.json``）
   → **用剧本说话人给簇投票命名** → 同名簇合并；冲突时**簇名优先**（聚合证据 > 单次观测）。
3. **剧本 + 当前台词定位情节**：台词↔剧本行**单调 DP 对齐** → 场次（地点/日夜）+
   带说话人标签的**对话上下文**。
4. **情节 + 台词定情绪**：
   - ④⁰ 场次情节概述：整场剧本原文 → 3–5 句概述 + 关键情节点（否则模型看不到情节；
     实测修补前只有 40% 的场内对白进入情绪 prompt）；
   - ④ 情绪：场次标签 + 情节概述 + 局部对白 + 本场各片段台词 → 每片段 ``current_emotion``；
   - ④′ 角色 traits：每角色一次调用 → 3–6 个**角色级**标签（放进场次级调用会随场次漂移）。

产出（默认 ``data/context/cs2_video/script_context/``，**不写 ``data/raw``**）：

```
coverage.json                     家族 ↔ 剧本 覆盖清单
plan_{family}.json                每片段：角色 / 场次 / 对话上下文（步骤 ②③）
summary_{family}.json             场次情节概述（④⁰）
traits_{family}.json              角色级 traits（④′）
emotion_{family}.json             场次级情绪标注（④，原始返回）
contexts/{family}/{clip_id}.json  最终 context.json（当前台词/对话上下文/角色概述）
usage_*.json                      计费用量
```

Usage:
    python -m src.data.script_context coverage
    python -m src.data.script_context plan --families cs2_video_0015
    python -m src.data.script_context summary --families cs2_video_0015
    python -m src.data.script_context traits --families cs2_video_0015
    python -m src.data.script_context emotion --families cs2_video_0015 [--reuse]
    python -m src.data.script_context validate
    python -m src.data.script_context evaluate --families cs2_video_0015
"""

from __future__ import annotations

import argparse
import json
import logging
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from omegaconf import DictConfig, OmegaConf

from src.data.script_parse import (
    ScriptLine,
    assign_scripts,
    ScriptParseError,
    cast_names_from_record,
    normalize_speaker,
    parse_script,
    scene_blocks,
    script_title_of,
    similarity,
    speaker_roster,
)

logger = logging.getLogger(__name__)

COVERAGE_FILENAME = "coverage.json"
CLASSIFICATION_FILENAME = "family_classification.json"
CLUSTERS_FILENAME = "character_clusters.json"
ROLE_TRUTH_FILENAME = "human_role_grouping.json"
SCRIPT_OVERRIDES_FILENAME = "script_overrides.json"
SCENE_TRUTH_FILENAME = "human_scene_grouping.json"
CONTEXTS_DIRNAME = "contexts"
TRANSCRIPT_FILENAME = "transcript.txt"
VIDEO_FILENAME = "video.mp4"


class ScriptContextError(Exception):
    """剧本侧上下文生成的可预期错误（缺剧本、缺聚类产物等）。"""


# ---------------------------------------------------------------------------
# 数据结构
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Alignment:
    """一个片段与剧本行的对齐结果。"""

    clip_id: str
    matched: bool
    score: float = 0.0
    script_index: int | None = None
    scene_id: int | None = None
    scene_header: str | None = None
    speaker: str | None = None
    script_text: str | None = None


@dataclass(frozen=True)
class Clip:
    """一个待处理的片段。"""

    clip_id: str
    line: str
    path: Path


def scan_clips(raw_root: Path, family_id: str) -> list[Clip]:
    """扫描家族下按序号升序的片段（读入当前台词）。"""

    def sort_key(path: Path) -> tuple[int, str]:
        suffix = path.name.rsplit("_", 1)[-1]
        return (int(suffix), path.name) if suffix.isdigit() else (10**9, path.name)

    clips: list[Clip] = []
    for path in sorted(
        (entry for entry in raw_root.glob(f"{family_id}_*") if entry.is_dir()),
        key=sort_key,
    ):
        transcript = path / TRANSCRIPT_FILENAME
        line = (
            transcript.read_text(encoding="utf-8").strip()
            if transcript.is_file()
            else ""
        )
        clips.append(Clip(clip_id=path.name, line=line, path=path))
    return clips


# ---------------------------------------------------------------------------
# 步骤 ③：单调 DP 对齐
# ---------------------------------------------------------------------------


def align_clips(
    clips: list[Clip],
    script_lines: list[ScriptLine],
    *,
    threshold: float = 0.45,
    skip_clip_penalty: float = 0.0,
) -> list[Alignment]:
    """把片段台词单调对齐到剧本行（片段顺序 = 剧本顺序）。

    状态 ``dp[i][j]`` = 前 i 个片段用前 j 行剧本的最优得分；转移三种：
    跳过剧本行、把片段 i 对到剧本行 j（**仅当相似度 ≥ 阈值**）、放弃片段 i（罚分）。
    目标 = 最大化匹配证据总量，因此不会为了「凑数」接受低分匹配
    （早期版本用 ``gain = score − threshold`` + 较大罚分，把 0.16–0.34 的低分对也接受，
    等于把「相似度低」伪装成「匹配上了」）。
    """
    n, m = len(clips), len(script_lines)
    if n == 0 or m == 0:
        return [Alignment(clip_id=clip.clip_id, matched=False) for clip in clips]

    scores = [[0.0] * m for _ in range(n)]
    for i, clip in enumerate(clips):
        for j, line in enumerate(script_lines):
            scores[i][j] = similarity(clip.line, line.text)

    negative = -1e9
    dp = [[negative] * (m + 1) for _ in range(n + 1)]
    back: list[list[tuple[str, int, int] | None]] = [
        [None] * (m + 1) for _ in range(n + 1)
    ]
    for j in range(m + 1):
        dp[0][j] = 0.0
    for i in range(1, n + 1):
        for j in range(m + 1):
            best, move = negative, None
            if j > 0 and dp[i][j - 1] > best:
                best, move = dp[i][j - 1], ("skip_script", i, j - 1)
            if dp[i - 1][j] - skip_clip_penalty > best:
                best, move = dp[i - 1][j] - skip_clip_penalty, ("skip_clip", i - 1, j)
            if j > 0 and scores[i - 1][j - 1] >= threshold:
                gain = scores[i - 1][j - 1]
                if dp[i - 1][j - 1] + gain > best:
                    best, move = dp[i - 1][j - 1] + gain, ("match", i - 1, j - 1)
            dp[i][j], back[i][j] = best, move

    alignments = [Alignment(clip_id=clip.clip_id, matched=False) for clip in clips]
    i, j = n, m
    while i > 0 and j >= 0:
        move = back[i][j]
        if move is None:
            break
        kind, prev_i, prev_j = move
        if kind == "match":
            line = script_lines[prev_j]
            alignments[prev_i] = Alignment(
                clip_id=clips[prev_i].clip_id,
                matched=True,
                score=scores[prev_i][prev_j],
                script_index=line.index,
                scene_id=line.scene_id,
                scene_header=line.scene_header,
                speaker=line.speaker,
                script_text=line.text,
            )
        i, j = prev_i, prev_j
    return alignments


# ---------------------------------------------------------------------------
# 步骤 ②：人脸簇命名与角色归属
# ---------------------------------------------------------------------------


def load_face_clusters(path: Path, family_id: str) -> dict[str, int]:
    """读 ``character_clusters.json``，返回「片段 → 人脸簇号」。"""
    if not path.is_file():
        return {}
    entry = json.loads(path.read_text(encoding="utf-8")).get(family_id)
    if not entry:
        return {}
    return {
        clip: int(cluster["cluster_id"])
        for cluster in entry["clusters"]
        for clip in cluster["clips"]
    }


def name_clusters(
    clip_to_cluster: dict[str, int],
    clip_to_speaker: dict[str, str],
    clip_to_score: dict[str, float],
    *,
    threshold: float = 0.45,
    consistency: float = 0.6,
    roster: list[str] | None = None,
) -> tuple[dict[int, str], dict[str, dict[str, Any]]]:
    """用剧本说话人给**人脸簇**命名（多数决），返回 ``(簇名, 诊断)``。

    只有相似度 ≥ ``threshold`` 的对齐结果才有投票权（低分对齐容易指错人）；
    簇内多数名占比需 ≥ ``consistency`` 才认定，否则该簇保持未命名。
    ``roster`` 给定时只接受名册内的角色名（筛掉「这是主治医生出来告知」这类
    被误当成说话人的动作行）。
    """
    votes: dict[int, Counter[str]] = defaultdict(Counter)
    for clip, cluster in clip_to_cluster.items():
        speaker = clip_to_speaker.get(clip)
        if not speaker or clip_to_score.get(clip, 0.0) < threshold:
            continue
        if roster is not None and speaker not in roster:
            continue
        votes[cluster][speaker] += 1

    names: dict[int, str] = {}
    diagnostics: dict[str, dict[str, Any]] = {}
    for cluster, counter in votes.items():
        top, count = counter.most_common(1)[0]
        total = sum(counter.values())
        if count / total >= consistency:
            names[cluster] = top
            diagnostics[str(cluster)] = {"name": top, "votes": dict(counter)}
        else:
            diagnostics[str(cluster)] = {"name": None, "votes": dict(counter)}
    return names, diagnostics


def resolve_identity(
    clip_id: str,
    cluster_name: str | None,
    script_name: str | None,
    *,
    prefer: str = "cluster",
) -> tuple[str, str]:
    """决定片段的角色名及其来源，返回 ``(角色名, 来源)``。

    冲突时默认听**人脸簇名**（由多片段投票得出，是聚合证据），
    剧本直配只是单次观测；实测 `0015` 上两处冲突真值都站在人脸簇一边。
    """
    if prefer == "cluster" and cluster_name:
        return cluster_name, "cluster"
    if script_name:
        return script_name, "script"
    if cluster_name:
        return cluster_name, "cluster"
    return "unknown", "none"


# ---------------------------------------------------------------------------
# 编排：构建每片段的计划（步骤 ②③）
# ---------------------------------------------------------------------------


def read_classification(out_root: Path) -> dict[str, dict[str, Any]]:
    """读 ``family_classification.json``。"""
    path = out_root / CLASSIFICATION_FILENAME
    if not path.is_file():
        raise ScriptContextError(f"缺少家族分类文件: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def is_role_line(line: ScriptLine, roster_set: set[str], roster: list[str]) -> bool:
    """该剧本行是否为「带角色名的对白行」。

    动作行即使误用了冒号（`坤泰拍着桌子，大声：是`）也不算——归一后仍在名册内
    才算对白；`roster_set` 由调用方预算好，避免在窗口扫描里反复构造集合。
    """
    name = normalize_speaker(line.speaker, roster)
    return bool(name) and name in roster_set


def build_coverage(
    records: dict[str, dict[str, Any]], script_dir: Path
) -> list[dict[str, Any]]:
    """把「可进第 2 层的家族」与剧本目录对齐，返回覆盖清单（含剧本体检指标）。

    体检指标用于**避免静默降级**：场次/对白行太少、或剧本说话人与家族卡司**零重合**时，
    说明剧本格式没被解析器支持、或这份剧本其实是**另一部作品**
    （真实例子：`白鸟朝凤.txt` 被 1 字差异规则匹配到 0030《百鸟朝凤》，
    但内容是「百鸟村/啾啾/柳绸」，与陶泽如/焦三爷毫无关系）。
    """
    eligible = {
        family_id: str(record.get("source") or "")
        for family_id, record in sorted(records.items())
        if not record.get("deferred")
    }
    overrides = read_json(script_dir.parent / SCRIPT_OVERRIDES_FILENAME)
    assignment = assign_scripts(
        eligible,
        script_dir,
        overrides=overrides if isinstance(overrides, dict) else None,
    )
    rows: list[dict[str, Any]] = []
    for family_id, record in sorted(records.items()):
        if record.get("deferred"):
            continue
        source = str(record.get("source") or "")
        path, how = assignment.get(family_id, (None, "none"))
        health: dict[str, Any] = {}
        if path is not None:
            try:
                lines = parse_script(path)
                _, headers = scene_blocks(path)
                roster = set(speaker_roster(lines))
                cast = set(cast_names_from_record(record))
                health = {
                    "n_scenes": len(headers),
                    "n_dialogues": len(lines),
                    "n_speakers": len(roster),
                    "cast_overlap": sorted(cast & roster),
                }
            except ScriptParseError as exc:  # 剧本不可解析：明确记下来
                health = {"error": str(exc)}
        rows.append(
            {
                "family": family_id,
                "source": source,
                "title": script_title_of(source),
                "clips": record.get("n_clips"),
                "script_file": path.name if path else None,
                "match": how,
                **health,
            }
        )
    return rows


def build_plan(
    family_id: str,
    *,
    record: dict[str, Any],
    clips: list[Clip],
    script_path: Path,
    clip_to_cluster: dict[str, int],
    script_lines: list[ScriptLine],
    threshold: float = 0.45,
    naming_threshold: float = 0.45,
    naming_consistency: float = 0.6,
    prefer: str = "cluster",
) -> dict[str, Any]:
    """产出该家族「每片段：角色 / 场次 / 对话上下文」的计划（不调用 LLM）。"""
    alignments = align_clips(clips, script_lines, threshold=threshold)
    roster = cast_names_from_record(record) + speaker_roster(script_lines)

    clip_to_speaker: dict[str, str] = {}
    clip_to_score: dict[str, float] = {}
    clip_to_scene: dict[str, int] = {}
    clip_to_alignment: dict[str, Alignment] = {}
    n_matched = 0
    for alignment in alignments:
        if not alignment.matched:
            continue
        n_matched += 1
        clip_to_score[alignment.clip_id] = alignment.score
        if alignment.scene_id is not None:
            clip_to_scene[alignment.clip_id] = alignment.scene_id
        clip_to_alignment[alignment.clip_id] = alignment
        # 只接受名册内的角色名：`唐仁对着秦风说` 会归一成 `唐仁`（正确），
        # 而「这是主治医生出来告知」这类动作行归一后不在名册里 → 视为无说话人，
        # 不参与簇命名、也不会写成角色名（但仍算对齐成功，场次与上下文照用）。
        speaker = normalize_speaker(str(alignment.speaker), roster)
        if speaker and speaker in roster:
            clip_to_speaker[alignment.clip_id] = speaker

    cluster_names, diagnostics = name_clusters(
        clip_to_cluster,
        clip_to_speaker,
        clip_to_score,
        threshold=naming_threshold,
        consistency=naming_consistency,
        roster=roster,
    )

    # 场次回填：未匹配片段继承最近一个已匹配片段的场次（片段与场景都按时间连续）
    scenes: dict[str, int | None] = {}
    last: int | None = None
    for clip in clips:
        last = clip_to_scene.get(clip.clip_id, last)
        scenes[clip.clip_id] = last
    following: int | None = None
    for clip in reversed(clips):
        if clip.clip_id in clip_to_scene:
            following = clip_to_scene[clip.clip_id]
        elif scenes[clip.clip_id] is None:
            scenes[clip.clip_id] = following

    scene_lines: dict[int, list[ScriptLine]] = defaultdict(list)
    scene_headers: dict[int, str] = {}
    for line in script_lines:
        if line.scene_id is not None:
            scene_lines[line.scene_id].append(line)
            scene_headers[line.scene_id] = line.scene_header

    roster_set = set(roster)
    plan: dict[str, Any] = {}
    conflicts = 0
    for index, clip in enumerate(clips):
        cluster = clip_to_cluster.get(clip.clip_id)
        cluster_name = cluster_names.get(cluster) if cluster is not None else None
        script_name = clip_to_speaker.get(clip.clip_id)
        if cluster_name and script_name and cluster_name != script_name:
            conflicts += 1
        speaker, source = resolve_identity(
            clip.clip_id, cluster_name, script_name, prefer=prefer
        )

        scene_id = scenes[clip.clip_id]
        alignment = clip_to_alignment.get(clip.clip_id)
        if alignment is not None:
            script_index = int(alignment.script_index or 0)
            # 对话上下文 = 匹配行 + 前后各至多 2 句**对白**。契约要求「带说话人标签」，
            # 因此跳过动作行；早期版本按「±2 个剧本条目」取，窗口里会混入动作行，
            # 真正的对白反而更少（实测 12 个文件的标签数 73 → 60）。
            before = [
                line
                for line in reversed(script_lines[:script_index])
                if is_role_line(line, roster_set, roster)
            ][:2]
            after = [
                line
                for line in script_lines[script_index + 1 :]
                if is_role_line(line, roster_set, roster)
            ][:2]
            window = [*reversed(before), script_lines[script_index], *after]
            context_source = "script±2"
        else:
            window = (
                (scene_lines.get(scene_id) or [])[:3] if scene_id is not None else []
            )
            context_source = "scene_excerpt"
        plan[clip.clip_id] = {
            "clip_id": clip.clip_id,
            "index": index,
            "current_line": clip.line,
            "speaker": speaker,
            "speaker_source": source,
            "cluster": cluster,
            "scene_id": scene_id,
            "scene_header": (
                scene_headers.get(scene_id) if scene_id is not None else None
            ),
            "dialogue_context": "；".join(
                f"{normalize_speaker(line.speaker, roster)}：{line.text}"
                for line in window
            ),
            "context_source": context_source,
            "match_score": clip_to_score.get(clip.clip_id),
        }

    return {
        "family_id": family_id,
        "source": record.get("source"),
        "script_file": script_path.name,
        "threshold": threshold,
        "naming_threshold": naming_threshold,
        "naming_consistency": naming_consistency,
        "prefer": prefer,
        "n_clips": len(clips),
        "n_matched": n_matched,
        "n_unknown": sum(1 for item in plan.values() if item["speaker"] == "unknown"),
        "conflicts": conflicts,
        "cluster_names": {
            str(key): value for key, value in sorted(cluster_names.items())
        },
        "naming_diagnostics": diagnostics,
        "plan": plan,
    }


# ---------------------------------------------------------------------------
# 步骤 ④⁰/④′/④：LLM 调用
# ---------------------------------------------------------------------------


def _complete_json(
    backend: Any,
    prompt: str,
    *,
    max_tokens: int,
    temperature: float,
    usage_log: list[dict[str, Any]],
) -> dict[str, Any]:
    """调用后端并解析 JSON（失败返回空字典，由调用方决定降级）。"""
    result = backend.complete(
        [{"role": "user", "content": prompt}],
        max_tokens=max_tokens,
        temperature=temperature,
        thinking=False,
        reasoning_effort=None,
    )
    if result.usage:
        usage_log.append(result.usage)
    return parse_json_object(result.content)


def parse_json_object(text: str) -> dict[str, Any]:
    """从模型输出里抽取第一个 JSON 对象（容忍 markdown 代码块与前后缀）。"""
    cleaned = text.strip()
    if cleaned.startswith("```"):
        cleaned = cleaned.strip("`")
        cleaned = cleaned.split("\n", 1)[-1] if "\n" in cleaned else cleaned
    start, end = cleaned.find("{"), cleaned.rfind("}")
    if start < 0 or end <= start:
        return {}
    try:
        payload = json.loads(cleaned[start : end + 1])
    except json.JSONDecodeError:
        return {}
    return payload if isinstance(payload, dict) else {}


def normalize_clip_keys(labels: dict[str, Any]) -> dict[str, Any]:
    """把模型返回的键归一成四位片段号（模型常照抄提示词里的 `[0002]`）。"""
    normalized: dict[str, Any] = {}
    for key, value in labels.items():
        digits = "".join(character for character in str(key) if character.isdigit())
        if digits:
            normalized[digits[-4:].zfill(4)] = value
    return normalized


def summarize_scenes(
    plan: dict[str, Any],
    blocks: dict[int, str],
    headers: dict[int, str],
    *,
    backend: Any,
    max_script_chars: int = 3000,
    max_tokens: int = 1024,
    temperature: float = 0.0,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """④⁰ 场次情节概述：每场一次调用，喂该场**剧本原文**（含动作描述）。

    情绪调用若只带「场次标签 + ±2 行对白」，模型其实看不到情节
    （实测只有 40% 的场内对白进入 prompt），故先压成「高度概括的情节」。
    """
    items = list(plan["plan"].values())
    needed = sorted(
        {int(item["scene_id"]) for item in items if item["scene_id"] is not None}
    )
    results: dict[str, Any] = {}
    usage_log: list[dict[str, Any]] = []
    for scene_id in needed:
        text = blocks.get(scene_id, "").strip()
        if not text:
            continue
        header = headers.get(scene_id) or f"场次 {scene_id}"
        n_clips = sum(1 for item in items if item["scene_id"] == scene_id)
        prompt = (
            "下面是某部影视作品里**一场戏**的剧本原文（可能包含动作描述与对白）。"
            "请概述这场戏发生了什么，供后续判断人物情绪使用。\n\n"
            f"场次：{header}\n"
            f"剧本原文：\n{text[:max_script_chars]}\n\n"
            "要求：\n"
            "1. `summary` 用 3–5 句说清：谁和谁、在什么地方、发生了什么事、关键转折是什么；\n"
            "2. `beats` 按时间顺序给 2–5 条关键情节点（每条一句话）；\n"
            "3. `characters` 列出本场实际出现/被提及的角色名；\n"
            "4. 只依据原文，不要补充剧本以外的剧情；\n"
            '5. 只输出 JSON：{"summary": "...", "beats": ["..."], "characters": ["..."]}'
        )
        parsed = _complete_json(
            backend,
            prompt,
            max_tokens=max_tokens,
            temperature=temperature,
            usage_log=usage_log,
        )
        results[str(scene_id)] = {
            "scene_header": header,
            "n_clips": n_clips,
            "script_chars": len(text),
            "summary": str(parsed.get("summary") or ""),
            "beats": [str(beat) for beat in (parsed.get("beats") or [])],
            "characters": [str(name) for name in (parsed.get("characters") or [])],
        }
        logger.info("场次 %s（%s）：概述 %d 字", scene_id, header, len(text))
    return results, usage_log


def build_role_traits(
    plan: dict[str, Any],
    *,
    backend: Any,
    max_tokens: int = 512,
    temperature: float = 0.0,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """④′ 角色级 traits：每角色一次调用（汇总其全部场次与台词样本）。

    `traits` 是**角色**属性；若在每场次的情绪调用里顺带产出，同一角色会随场次漂移
    （首轮实测：唐仁在 17 个场次里攒出 38 个各不相同的标签）。
    """
    by_role: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for item in plan["plan"].values():
        if item["speaker"] != "unknown":
            by_role[item["speaker"]].append(item)

    results: dict[str, Any] = {}
    usage_log: list[dict[str, Any]] = []
    for role, items in sorted(by_role.items()):
        scenes = sorted({str(item["scene_header"]) for item in items})
        samples = "\n".join(f"- {item['current_line']}" for item in items[:12])
        prompt = (
            "下面是同一部影视作品里某个角色的信息，请给出这个**角色**的性格标签。\n\n"
            f"角色名：{role}\n"
            f"出场场次：{'；'.join(scenes)}\n"
            f"该角色的台词样本：\n{samples}\n\n"
            "要求：给 3–6 个短标签（每个 2–6 字），描写这个角色一贯的性格与身份特征，"
            "不要写某一句话的临时情绪，不要编造剧情。\n"
            '只输出 JSON：{"traits": ["标签1", "标签2"]}'
        )
        parsed = _complete_json(
            backend,
            prompt,
            max_tokens=max_tokens,
            temperature=temperature,
            usage_log=usage_log,
        )
        results[role] = {
            "traits": [str(tag) for tag in (parsed.get("traits") or [])],
            "n_clips": len(items),
            "n_scenes": len(scenes),
        }
        logger.info("角色 %s：%d 片段 / %d 场次", role, len(items), len(scenes))
    return results, usage_log


def label_emotions(
    plan: dict[str, Any],
    summaries: dict[str, Any],
    *,
    backend: Any,
    max_tokens: int = 2048,
    temperature: float = 0.0,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """④ 情绪：每场次一次调用，为该场每个片段产出 ``current_emotion``。

    提示词里硬性锁定叙述视角：情绪的主语永远是**本片段的说话人**
    （给更多上下文会引入「视角漂移」，实测黄兰登的台词曾被写成唐仁的情绪）。
    """
    by_scene: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for item in plan["plan"].values():
        by_scene[str(item["scene_id"])].append(item)

    results: dict[str, Any] = {}
    usage_log: list[dict[str, Any]] = []
    for scene_id, items in sorted(by_scene.items(), key=lambda pair: str(pair[0])):
        header = items[0]["scene_header"] or f"场次 {scene_id}"
        lines = "\n".join(
            f"- [{item['clip_id'][-4:]}] {item['speaker']}：{item['current_line']}"
            for item in items
        )
        summary = summaries.get(scene_id) or {}
        plot_block = ""
        if summary.get("summary"):
            plot_block = (
                f"\n本场剧情概述：{summary['summary']}\n"
                f"关键情节点：{'；'.join(summary.get('beats') or [])}\n"
            )
        prompt = (
            "你在为影视片段补「角色概述」。下面给出**同一场戏**的剧本信息与若干片段，"
            "请为每个片段给出说话人**在说这句话时**的情绪。\n\n"
            f"场次：{header}\n"
            f"{plot_block}"
            f"本场局部对白（仅供参考，可能不完整）：\n{items[0]['dialogue_context']}\n\n"
            f"需要你标注的片段（同一场戏，按时间顺序）：\n{lines}\n\n"
            "要求：\n"
            "1. `current_emotion` 必须写**该片段「说话人」本人**在说这句话时的情绪"
            "（主语永远是说话人，不要写成对话对方的情绪，也不要复述事件经过）；\n"
            "2. 情绪要落到这一句话的具体处境上（结合场次剧情），"
            "不要用「平静」「中性」这类无信息量的词；\n"
            "3. `traits` 只在说话人显示为 `unknown` 时才给；说话人有名字时**不要**给 "
            "traits（角色级 traits 由另一步统一产出）；\n"
            "4. 判断依据只来自上面给出的场次信息与台词，不要编造剧情；\n"
            '5. 只输出 JSON：{"片段号": {"current_emotion": "...", "traits": ["仅未知名时给"]}}，'
            "键直接用四位片段号（如 0002），**不要带方括号或其他符号**。"
        )
        parsed = _complete_json(
            backend,
            prompt,
            max_tokens=max_tokens,
            temperature=temperature,
            usage_log=usage_log,
        )

        # 缺口重试：模型偶尔漏键（只返回该场部分片段）或整场返回不可解析；
        # 缺失的片段单独再要一次，避免整段产出报废（实测 22 家族里有 4 个家族命中）。
        def needs_retry(item: dict[str, Any]) -> bool:
            """该片段是否缺字段：缺情绪，或（说话人未知名时）缺 traits。

            `unknown` 角色的 traits 走片段级兜底（角色级 traits 只覆盖具名角色），
            因此要一起判缺失，否则会写出过不了 QA 门的 `context.json`
            （实测 `0040_0037` 就是这种情况）。
            """
            label = parsed.get(item["clip_id"][-4:]) or {}
            if not label.get("current_emotion"):
                return True
            return item["speaker"] == "unknown" and not label.get("traits")

        missing = [item for item in items if needs_retry(item)]
        if missing:
            retry_lines = "\n".join(
                f"- [{item['clip_id'][-4:]}] {item['speaker']}：{item['current_line']}"
                for item in missing
            )
            retry_prompt = (
                "下面是同一场戏里**需要补标**的片段。请只针对这些片段输出 JSON。\n\n"
                f"场次：{header}\n"
                f"{plot_block}"
                f"需要补标的片段：\n{retry_lines}\n\n"
                "要求：\n"
                "1. 每个片段都要有 `current_emotion`（写**说话人本人**说这句话时的情绪，"
                "不要复述事件、不要写对方的情绪）；\n"
                "2. 说话人显示为 `unknown` 的片段，**必须**额外给 2–4 个 `traits`；\n"
                '3. 只输出 JSON：{"片段号": {"current_emotion": "...", "traits": ["仅未知名时给"]}}'
            )
            extra = _complete_json(
                backend,
                retry_prompt,
                max_tokens=max_tokens,
                temperature=temperature,
                usage_log=usage_log,
            )
            for key, value in extra.items():
                current = parsed.get(key)
                if not isinstance(current, dict):
                    parsed[key] = value
                    continue
                # 逐字段补齐：已有情绪但缺 traits 的片段也要吃到重试结果
                for field, field_value in (value or {}).items():
                    if not current.get(field):
                        current[field] = field_value
            logger.info(
                "场次 %s：%d 个片段补标重试 → 新增 %d 条",
                scene_id,
                len(missing),
                len(extra),
            )
        results[scene_id] = {
            "scene_header": header,
            "n_clips": len(items),
            "labels": parsed,
        }
        logger.info(
            "场次 %s（%s）：%d 片段 → %d 条标注",
            scene_id,
            header,
            len(items),
            len(parsed),
        )
    return results, usage_log


# ---------------------------------------------------------------------------
# 组装与校验
# ---------------------------------------------------------------------------


def assemble_contexts(
    plan: dict[str, Any],
    emotions: dict[str, Any],
    traits: dict[str, Any],
) -> dict[str, dict[str, Any]]:
    """组装最终 ``context.json``：当前台词 / 对话上下文 / 角色概述。

    ``traits`` 取**角色级**结果；说话人未命名时退回片段级 traits（沿用既有约定：
    未知名角色也按台词给特征标签，否则过不了 QA 门）。
    """
    payloads: dict[str, dict[str, Any]] = {}
    for clip_id, item in plan["plan"].items():
        labels = normalize_clip_keys(
            (emotions.get(str(item["scene_id"])) or {}).get("labels") or {}
        )
        label = labels.get(clip_id[-4:]) or {}
        role = str(item["speaker"])
        role_traits = [
            str(tag) for tag in ((traits.get(role) or {}).get("traits") or [])
        ]
        payloads[clip_id] = {
            "current_line": item["current_line"],
            "dialogue_context": item["dialogue_context"],
            "character_overview": {
                "name": role,
                "traits": role_traits
                or [str(tag) for tag in (label.get("traits") or [])],
                "current_emotion": str(label.get("current_emotion") or ""),
            },
        }
    return payloads


def plan_health_warning(plan: dict[str, Any], *, min_match_ratio: float) -> str | None:
    """生成前的预检：计划是否健康；不健康时返回原因（健康返回 ``None``）。

    为什么必须闸门：剧本可能**根本不是这部作品**（真实案例：`0022` 的剧本是日版
    《解忧杂货店》——人物敦也/翔太/幸平，而数据集是 2017 中国版——533 行对白
    与 22 个片段**一条都对不上**）。这类家族若照跑，会产出 22 个「unknown + 空情绪」
    的 `context.json`，属于**静默降级**，必须在生成前拦住。
    """
    n_clips = int(plan.get("n_clips") or 0)
    n_matched = int(plan.get("n_matched") or 0)
    if n_clips == 0:
        return "片段数为 0"
    ratio = n_matched / n_clips
    if ratio < min_match_ratio:
        return (
            f"对齐率过低（{n_matched}/{n_clips} = {ratio:.0%} < {min_match_ratio:.0%}）："
            f"剧本可能不是这部作品，或该版本台词与成片差异过大"
        )
    return None


def write_contexts(payloads: dict[str, dict[str, Any]], out_dir: Path) -> int:
    """把每个片段的 ``context.json`` 写到 ``out_dir``（按片段名分文件）。"""
    out_dir.mkdir(parents=True, exist_ok=True)
    for clip_id, payload in payloads.items():
        path = out_dir / f"{clip_id}.json"
        path.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
    return len(payloads)


def validate_contexts(
    payloads: dict[str, dict[str, Any]], raw_root: Path
) -> dict[str, list[str]]:
    """用既有的 ``validate_context`` 校验每个片段（当前台词须与转写一致）。"""
    from src.data.context_generate import validate_context

    report: dict[str, list[str]] = {}
    for clip_id, payload in payloads.items():
        transcript = raw_root / clip_id / TRANSCRIPT_FILENAME
        expected = (
            transcript.read_text(encoding="utf-8").strip()
            if transcript.is_file()
            else None
        )
        report[clip_id] = validate_context(payload, expected_line=expected)
    return report


def evaluate_plan(
    plan: dict[str, Any],
    *,
    role_truth_path: Path,
    scene_truth_path: Path | None = None,
) -> dict[str, Any]:
    """用人工真值评估角色归属（并可选评估场次边界）。"""
    if not role_truth_path.is_file():
        raise ScriptContextError(f"缺少角色真值文件: {role_truth_path}")
    truth = json.loads(role_truth_path.read_text(encoding="utf-8"))
    family = str(plan["family_id"])
    # 真值文件支持多家族（`families`），也兼容单家族旧格式（`roles`）
    per_family = truth.get("families") or {family: truth.get("roles") or {}}
    roles = per_family.get(family) or {}
    predicted = {clip: str(item["speaker"]) for clip, item in plan["plan"].items()}
    role_of = {
        f"{family}_{clip}": role for role, clips in roles.items() for clip in clips
    }
    # `未知N` = 用户未能确认身份 → 按「未指定」处理，不计入准确率分母
    # （否则我们诚实的 `unknown` 会被算成错误，反而鼓励模型瞎猜）
    unspecified = {
        clip for clip, role in role_of.items() if str(role).startswith("未知")
    }
    labeled = [
        clip for clip in predicted if clip in role_of and clip not in unspecified
    ]
    correct = [clip for clip in labeled if predicted[clip] == role_of[clip]]
    result: dict[str, Any] = {
        "n_clips": len(predicted),
        "n_named": sum(1 for name in predicted.values() if name != "unknown"),
        "n_labeled": len(labeled),
        "n_unspecified": len(unspecified & set(predicted)),
        "n_correct": len(correct),
        "accuracy": len(correct) / max(len(labeled), 1),
        "by_source": {},
    }
    for source in ("script", "cluster", "none"):
        subset = [
            clip for clip in labeled if plan["plan"][clip]["speaker_source"] == source
        ]
        ok = [clip for clip in subset if predicted[clip] == role_of[clip]]
        if subset:
            result["by_source"][source] = {
                "n": len(subset),
                "correct": len(ok),
                "accuracy": len(ok) / len(subset),
            }

    if scene_truth_path is not None and scene_truth_path.is_file():
        scene_truth = json.loads(scene_truth_path.read_text(encoding="utf-8"))
        owner = {
            f"{family}_{clip}": index
            for index, group in enumerate(scene_truth["groups"])
            for clip in group
        }
        order = sorted(plan["plan"], key=lambda clip: int(clip.rsplit("_", 1)[-1]))
        predicted_boundaries = [
            index
            for index in range(len(order) - 1)
            if plan["plan"][order[index]]["scene_id"]
            != plan["plan"][order[index + 1]]["scene_id"]
        ]
        truth_boundaries = [
            index
            for index in range(len(order) - 1)
            if owner.get(order[index]) != owner.get(order[index + 1])
        ]
        hit = set(predicted_boundaries) & set(truth_boundaries)
        result["scene_boundary"] = {
            "truth": len(truth_boundaries),
            "predicted": len(predicted_boundaries),
            "hit": len(hit),
            "precision": len(hit) / max(len(predicted_boundaries), 1),
            "recall": len(hit) / max(len(truth_boundaries), 1),
        }
    return result


# ---------------------------------------------------------------------------
# 文件读写
# ---------------------------------------------------------------------------


def write_json(path: Path, payload: Any) -> None:
    """写 JSON（统一缩进与末尾换行）。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )


def read_json(path: Path) -> Any:
    """读 JSON；不存在返回 ``{}``。"""
    if not path.is_file():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def _families_with_scripts(coverage: list[dict[str, Any]]) -> list[str]:
    return [str(row["family"]) for row in coverage if row["script_file"]]


def _build_backend() -> Any:
    from src.data.context_generate import DeepSeekBackend

    api_cfg = OmegaConf.load("configs/pipeline/default.yaml").context_generate
    return DeepSeekBackend(api_cfg)


def _build_parser() -> argparse.ArgumentParser:
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument(
        "--cfg", default="configs/pipeline/default.yaml", help="管线配置文件路径"
    )
    common.add_argument(
        "--families", default=None, help="逗号分隔的家族 id（默认全部有剧本的）"
    )
    common.add_argument("--raw-root", default=None, help="片段根目录（默认取配置）")
    common.add_argument(
        "--context-root", default=None, help="共享产物目录（家族分类/人脸簇/人工真值）"
    )
    common.add_argument("--out-root", default=None, help="产物根目录（默认取配置）")
    common.add_argument("--script-dir", default=None, help="剧本目录（默认取配置）")
    common.add_argument("--limit", type=int, default=None, help="最多处理多少个家族")
    common.add_argument(
        "--align-threshold", type=float, default=None, help="对齐阈值（默认取配置）"
    )
    common.add_argument(
        "--naming-threshold", type=float, default=None, help="簇命名阈值（默认取配置）"
    )
    common.add_argument(
        "--prefer",
        choices=["cluster", "script"],
        default=None,
        help="冲突时听谁的（默认取配置）",
    )
    common.add_argument(
        "--min-match-ratio",
        type=float,
        default=None,
        help="生成前预检：对齐率低于该比例则跳过该家族（默认取配置）",
    )
    common.add_argument("--force", action="store_true", help="重算已存在的产物")
    common.add_argument("--dry-run", action="store_true", help="不调用 API")
    common.add_argument(
        "--reuse",
        action="store_true",
        help="emotion：复用已保存的 LLM 返回，不调用 API",
    )

    parser = argparse.ArgumentParser(
        description="剧本驱动的背景上下文生成（§12.19 四步）",
    )
    sub = parser.add_subparsers(dest="command", required=True)
    for name, help_text in (
        ("coverage", "家族 ↔ 剧本 覆盖清单"),
        ("plan", "步骤 ②③：簇命名 + 剧本对齐 → 逐片段计划"),
        ("summary", "步骤 ④⁰：场次情节概述"),
        ("traits", "步骤 ④′：角色级 traits"),
        ("emotion", "步骤 ④：场次情绪标注 + 组装 context.json"),
        ("validate", "校验已组装（或已写出）的 context.json"),
        ("evaluate", "用人工真值评估计划"),
    ):
        sub.add_parser(name, parents=[common], help=help_text)
    return parser


def _selected_families(
    args: argparse.Namespace, coverage: list[dict[str, Any]]
) -> list[str]:
    names = (
        [item.strip() for item in args.families.split(",") if item.strip()]
        if args.families
        else _families_with_scripts(coverage)
    )
    if args.limit is not None:
        names = names[: args.limit]
    return names


def main() -> None:
    """CLI 入口。"""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    args = _build_parser().parse_args()
    cfg = OmegaConf.load(args.cfg)
    node: DictConfig = cfg.script_context
    raw_root = Path(args.raw_root or node.raw_root)
    context_root = Path(args.context_root or node.context_root)
    out_root = Path(args.out_root or node.output_root)
    script_dir = Path(args.script_dir or node.script_dir)
    align_threshold = float(
        args.align_threshold
        if args.align_threshold is not None
        else node.align_threshold
    )
    naming_threshold = float(
        args.naming_threshold
        if args.naming_threshold is not None
        else node.naming_threshold
    )
    prefer = str(args.prefer or node.prefer)
    min_match_ratio = float(
        args.min_match_ratio
        if args.min_match_ratio is not None
        else node.get("min_match_ratio", 0.3)
    )

    records = read_classification(context_root)
    coverage = build_coverage(records, script_dir)
    script_by_family = {
        str(row["family"]): script_dir / str(row["script_file"])
        for row in coverage
        if row["script_file"]
    }
    write_json(out_root / COVERAGE_FILENAME, coverage)

    if args.command == "coverage":
        covered = [row for row in coverage if row["script_file"]]
        missing = [row for row in coverage if not row["script_file"]]
        print(
            f"可进第 2 层家族 {len(coverage)}；有剧本 {len(covered)}；缺剧本 {len(missing)}"
        )
        print(
            f"{'家族':<20}{'剧本':<34}{'场次':>5}{'对白':>6}{'说话人':>6}  卡司重合 / 警示"
        )
        for row in covered:
            overlap = row.get("cast_overlap") or []
            if row.get("error"):
                flag = f"⚠️ 解析失败：{row['error']}"
            elif row.get("n_speakers", 0) == 0 or row.get("n_dialogues", 0) < 50:
                flag = (
                    "⛔ 对白过少/无说话人：该剧本格式未被支持或内容不符，**不要使用**"
                )
            elif row.get("n_scenes", 0) == 0:
                flag = "⚠️ 未识别到场次标记（场次上下文/情节概述不可用）"
            elif row.get("match") == "fuzzy":
                flag = "⚠️ 标题为 1 字差异匹配（如「药→Y」规避写法），建议人工确认"
            else:
                flag = ""
            print(
                f"  {row['family']:<20}{str(row['script_file'])[:32]:<34}"
                f"{row.get('n_scenes', 0):>5}{row.get('n_dialogues', 0):>6}"
                f"{row.get('n_speakers', 0):>6}  {', '.join(overlap[:3])} {flag}"
            )
        for row in missing:
            print(f"  ❌ {row['family']:<20}{row['title']:<16}clips {row['clips']}")
        return

    families = _selected_families(args, coverage)
    skipped: list[dict[str, str]] = []
    logger.info("处理 %d 个家族", len(families))
    cluster_path = context_root / CLUSTERS_FILENAME
    backend = None if args.dry_run or args.reuse else _build_backend()

    for family_id in families:
        record = records.get(family_id)
        if record is None:
            logger.warning("%s: 不在分类清单里，跳过", family_id)
            continue
        plan_path = out_root / f"plan_{family_id}.json"
        script_path = script_by_family.get(family_id)
        if script_path is None:
            logger.error("%s: 没有可用剧本（全局分配未命中），跳过", family_id)
            skipped.append({"family": family_id, "reason": "没有可用剧本"})
            continue
        if args.command in ("plan",) or not plan_path.is_file() or args.force:
            clips = scan_clips(raw_root, family_id)
            script_lines = parse_script(script_path)
            plan = build_plan(
                family_id,
                record=record,
                clips=clips,
                script_path=script_path,
                clip_to_cluster=load_face_clusters(cluster_path, family_id),
                script_lines=script_lines,
                threshold=align_threshold,
                naming_threshold=naming_threshold,
                prefer=prefer,
            )
            write_json(plan_path, plan)
            logger.info(
                "%s: 片段 %d，剧本直配 %d，未知 %d，冲突 %d，簇名 %s",
                family_id,
                plan["n_clips"],
                plan["n_matched"],
                plan["n_unknown"],
                plan["conflicts"],
                plan["cluster_names"],
            )
        plan = read_json(plan_path)
        if args.command == "plan":
            continue
        if args.command in ("summary", "traits", "emotion"):
            unhealthy = plan_health_warning(plan, min_match_ratio=min_match_ratio)
            if unhealthy:
                logger.error("%s: 预检未通过，跳过生成 —— %s", family_id, unhealthy)
                skipped.append({"family": family_id, "reason": unhealthy})
                continue

        if args.command == "validate":
            payloads = {
                clip_id: read_json(
                    out_root / CONTEXTS_DIRNAME / family_id / f"{clip_id}.json"
                )
                for clip_id in plan.get("plan", {})
            }
            payloads = {key: value for key, value in payloads.items() if value}
            report = validate_contexts(payloads, raw_root)
            bad = {clip: errors for clip, errors in report.items() if errors}
            print(f"{family_id}: 校验 {len(report)} 个，失败 {len(bad)}")
            for clip, errors in list(bad.items())[:5]:
                print(f"  {clip}: {errors}")
            continue

        if args.command == "evaluate":
            result = evaluate_plan(
                plan,
                role_truth_path=context_root / ROLE_TRUTH_FILENAME,
                scene_truth_path=context_root / SCENE_TRUTH_FILENAME,
            )
            write_json(out_root / f"evaluation_{family_id}.json", result)
            print(
                f"{family_id}: 有名字 {result['n_named']}/{result['n_clips']}，"
                f"正确 {result['n_correct']}/{result['n_labeled']} "
                f"= {result['accuracy']:.0%}；按来源 {result['by_source']}"
            )
            if "scene_boundary" in result:
                boundary = result["scene_boundary"]
                print(
                    f"  场次边界：真值 {boundary['truth']} / 预测 {boundary['predicted']} "
                    f"→ 精确率 {boundary['precision']:.0%} / 召回 {boundary['recall']:.0%}"
                )
            continue

        if args.command == "summary":
            blocks, headers = scene_blocks(script_path)
            if args.force or not (out_root / f"summary_{family_id}.json").is_file():
                summaries, usage = summarize_scenes(
                    plan,
                    blocks,
                    headers,
                    backend=backend,
                    max_script_chars=int(node.summary.max_script_chars),
                    max_tokens=int(node.summary.max_tokens),
                )
                write_json(out_root / f"summary_{family_id}.json", summaries)
                write_json(out_root / f"usage_summary_{family_id}.json", usage)
                print(f"{family_id}: {len(summaries)} 个场次情节概述")
            continue

        if args.command == "traits":
            if args.force or not (out_root / f"traits_{family_id}.json").is_file():
                traits, usage = build_role_traits(
                    plan, backend=backend, max_tokens=int(node.traits.max_tokens)
                )
                write_json(out_root / f"traits_{family_id}.json", traits)
                write_json(out_root / f"usage_traits_{family_id}.json", usage)
                print(f"{family_id}: {len(traits)} 个角色 traits")
            continue

        # emotion：标注 + 组装 + 校验
        emotion_path = out_root / f"emotion_{family_id}.json"
        emotions = read_json(emotion_path) if args.reuse else {}
        if not args.reuse:
            emotions, usage = label_emotions(
                plan,
                read_json(out_root / f"summary_{family_id}.json"),
                backend=backend,
                max_tokens=int(node.emotion.max_tokens),
            )
            write_json(emotion_path, emotions)
            write_json(out_root / f"usage_emotion_{family_id}.json", usage)
        payloads = assemble_contexts(
            plan, emotions, read_json(out_root / f"traits_{family_id}.json")
        )
        written = write_contexts(payloads, out_root / CONTEXTS_DIRNAME / family_id)
        report = validate_contexts(payloads, raw_root)
        bad = {clip: errors for clip, errors in report.items() if errors}
        logger.info(
            "%s: 写出 %d 个 context.json，校验失败 %d %s",
            family_id,
            written,
            len(bad),
            list(bad)[:3] if bad else "",
        )
    if skipped:
        write_json(out_root / "generation_skipped.json", skipped)
        logger.warning(
            "预检跳过 %d 个家族（详见 generation_skipped.json）：%s",
            len(skipped),
            [item["family"] for item in skipped],
        )


if __name__ == "__main__":
    main()
