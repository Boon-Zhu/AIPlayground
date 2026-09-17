"""按 §12.19 四步走通「剧本 → 视觉锁角色 → 情节定位 → 情绪」并评估可行性。

四步与实现对应：

1. **剧本资料**：`data/context/cs2_video/transcripts/`（第三方整理；可得性见 §12.25）。
2. **视觉锁角色**：人脸聚类（`src/data/face_cluster.py`，无人脸簇混合）+ **用剧本说话人给簇命名**
   （同名簇再合并，顺带消解碎片化）。产物：`identity`（每片段一个角色名）。
3. **剧本 + 当前台词定位情节**：把片段台词对到剧本行（单调 DP，见 `script_match.py`），
   得到所在场次（地点/日夜）、在场人物、以及**带说话人标签**的前后对白。
4. **情节 + 台词定情绪**：按**场次**聚合做一次 LLM 调用，为该场每个片段给出
   `current_emotion` 与 `traits`（场次上下文完整，避免「只看 ±2 句」的老毛病）。

产物一律写 `data/context/cs2_video/experiments/script_pipeline/{family}/`，
**不触碰 `data/raw`**（那是生产契约，留着 P5 的旧结果用于对照）。

用法：
    python scripts/experiments/script_pipeline.py build --family cs2_video_0015
    python scripts/experiments/script_pipeline.py emotion --family cs2_video_0015 [--dry-run]
    python scripts/experiments/script_pipeline.py evaluate --family cs2_video_0015
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from omegaconf import OmegaConf  # noqa: E402

from scripts.experiments.script_match import (  # noqa: E402
    align,
    cast_character_names,
    clip_transcripts,
    normalize_speaker,
    parse_script,
    speaker_roster,
)
from scripts.experiments.script_inventory import is_noise, scene_marker  # noqa: E402

RAW = Path("data/raw")
CONTEXT_DIR = Path("data/context/cs2_video")
SCRIPTS = CONTEXT_DIR / "transcripts"
OUT = CONTEXT_DIR / "experiments" / "script_pipeline"
CLUSTERS = CONTEXT_DIR / "character_clusters.json"
ROLE_TRUTH = CONTEXT_DIR / "human_role_grouping.json"
SCENE_TRUTH = CONTEXT_DIR / "human_scene_grouping.json"
PIPELINE_CFG = Path("configs/pipeline/default.yaml")

# 给簇命名时要求的最低匹配分（命名错一个人会污染整个簇，故比对齐阈值更严）
DEFAULT_NAMING_THRESHOLD = 0.60
# 同一簇内多数名的占比下限
NAMING_CONSISTENCY = 0.6
# 冲突消解：片段既有人脸簇名、又有剧本直配且二者不同时，听谁的
DEFAULT_PREFER = "cluster"


def as_int(value: object) -> int:
    """字典取整数（JSON/`dict[str, object]` 里的值需要窄化）。"""
    return int(value) if isinstance(value, (int, float, str)) else 0


def as_float(value: object) -> float:
    """字典取浮点（同上）。"""
    return float(value) if isinstance(value, (int, float, str)) else 0.0


def scene_blocks(script_path: Path) -> tuple[dict[int, str], dict[int, str]]:
    """按场次切出**剧本原文块**（含动作描述），返回 ``(原文, 场次标题)``。

    为什么要原文而不是解析后的对白行：情节概述需要动作/场景描述
    （「谁走进来、拿了什么、谁倒下」），只看对白行会丢掉一半剧情。
    场次标记复用 `script_inventory.scene_marker` 的多套模式。
    """
    blocks: dict[int, list[str]] = defaultdict(list)
    headers: dict[int, str] = {}
    current: int | None = None
    for raw_line in script_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or is_noise(line):
            continue
        if scene_marker(line) is not None:
            found = re.match(r"^\s*(\d+)", line)
            if found:
                current = int(found.group(1))
                headers[current] = line
            continue
        if current is not None:
            blocks[current].append(line)
    return {key: "\n".join(value) for key, value in blocks.items()}, headers


def script_for(family: str) -> Path | None:
    """按 coverage 的匹配口径找该家族的剧本文件（精确优先、其次最长包含）。"""
    coverage_path = CONTEXT_DIR / "experiments" / "script_coverage.json"
    if not coverage_path.is_file():
        return None
    rows = json.loads(coverage_path.read_text(encoding="utf-8"))
    for row in rows:
        if row["family"] == family and row["script_file"]:
            return SCRIPTS / str(row["script_file"])
    return None


def load_cluster_mapping(family: str) -> dict[str, int]:
    """`片段 → 人脸簇号`。"""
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


def name_clusters(
    clip_to_cluster: dict[str, int],
    clip_to_speaker: dict[str, str],
    *,
    min_score: dict[str, float] | None = None,
    threshold: float = DEFAULT_NAMING_THRESHOLD,
) -> tuple[dict[int, str], dict[str, Any]]:
    """用剧本说话人给**人脸簇**命名（多数决），返回 ``(簇名, 诊断信息)``。"""
    votes: dict[int, Counter[str]] = defaultdict(Counter)
    for clip, cluster in clip_to_cluster.items():
        speaker = clip_to_speaker.get(clip)
        if not speaker:
            continue
        if min_score is not None and min_score.get(clip, 0.0) < threshold:
            continue
        votes[cluster][speaker] += 1

    names: dict[int, str] = {}
    diagnostics: dict[str, Any] = {}
    for cluster, counter in votes.items():
        top, count = counter.most_common(1)[0]
        total = sum(counter.values())
        if count / total >= NAMING_CONSISTENCY:
            names[cluster] = top
            diagnostics[str(cluster)] = {"name": top, "votes": dict(counter)}
        else:
            diagnostics[str(cluster)] = {"name": None, "votes": dict(counter)}
    return names, diagnostics


def build(
    family: str,
    threshold: float,
    *,
    naming_threshold: float = DEFAULT_NAMING_THRESHOLD,
    prefer: str = DEFAULT_PREFER,
) -> dict[str, Any]:
    """第 2、3 步（无 API）：簇命名 → 每片段的角色 + 场次 + 剧本上下文。

    ``prefer`` 决定冲突时听谁的：``cluster`` 表示「人脸簇名优先于剧本直配」。
    依据：簇名是**多片段投票的聚合证据**，而剧本直配是单次观测；实测
    `0015` 上两处冲突（`0017`、`0023`）真值都站在人脸簇一边。
    """
    script_path = script_for(family)
    if script_path is None:
        raise SystemExit(f"{family}: 没有可用剧本，无法走剧本路线")
    script_lines = parse_script(script_path)
    clips, texts = clip_transcripts(family)
    aligned = align(texts, script_lines, threshold=threshold)
    cast = cast_character_names(family) + speaker_roster(script_lines)

    clip_to_speaker: dict[str, str] = {}
    min_score: dict[str, float] = {}
    clip_to_scene: dict[str, int] = {}
    clip_to_match: dict[str, dict[str, Any]] = {}
    for clip, item in zip(clips, aligned, strict=True):
        if not item.get("matched"):
            continue
        speaker = normalize_speaker(str(item["speaker"]), cast)
        clip_to_speaker[clip] = speaker
        min_score[clip] = as_float(item["score"])
        clip_to_scene[clip] = as_int(item["scene_id"])
        clip_to_match[clip] = item

    clip_to_cluster = load_cluster_mapping(family)
    cluster_names, naming_diagnostics = name_clusters(
        clip_to_cluster,
        clip_to_speaker,
        min_score=min_score,
        threshold=naming_threshold,
    )

    # 角色名来源：默认「人脸簇命名 > 剧本直配 > unknown」
    identity: dict[str, str] = {}
    identity_source: dict[str, str] = {}
    conflicts = 0
    for clip in clips:
        cluster = clip_to_cluster.get(clip)
        cluster_name = cluster_names.get(cluster) if cluster is not None else None
        script_name = clip_to_speaker.get(clip)
        if cluster_name and script_name and cluster_name != script_name:
            conflicts += 1
        if prefer == "cluster" and cluster_name:
            identity[clip] = cluster_name
            identity_source[clip] = "cluster"
        elif script_name:
            identity[clip] = clip_to_speaker[clip]
            identity_source[clip] = "script"
        elif cluster_name and cluster is not None:
            identity[clip] = cluster_names[cluster]
            identity_source[clip] = "cluster"
        else:
            identity[clip] = "unknown"
            identity_source[clip] = "none"

    # 场次回填：未匹配片段继承最近一个已匹配片段的场次
    scenes: dict[str, int | None] = {}
    last: int | None = None
    for clip in clips:
        last = clip_to_scene.get(clip, last)
        scenes[clip] = last
    following: int | None = None
    for clip in reversed(clips):
        if clip in clip_to_scene:
            following = clip_to_scene[clip]
        elif scenes[clip] is None:
            scenes[clip] = following

    # 场次 → 该场在剧本里的对白（含说话人），供上下文与情绪推理使用
    scene_lines: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for entry in script_lines:
        if entry["scene_id"] is not None:
            scene_lines[as_int(entry["scene_id"])].append(entry)
    scene_headers = {
        as_int(entry["scene_id"]): str(entry["scene_header"])
        for entry in script_lines
        if entry["scene_id"] is not None
    }

    plan: dict[str, Any] = {}
    for index, clip in enumerate(clips):
        scene_id = scenes[clip]
        match = clip_to_match.get(clip)
        if match is not None:
            script_index = as_int(match["script_index"])
            window = [
                entry
                for entry in script_lines
                if abs(as_int(entry["index"]) - script_index) <= 2
            ]
            context_source = "script±2"
        else:
            window = (
                (scene_lines.get(as_int(scene_id)) or [])[:3]
                if scene_id is not None
                else []
            )
            context_source = "scene_excerpt"
        dialogue_context = "；".join(
            f"{normalize_speaker(str(entry['speaker']), cast)}：{entry['text']}"
            for entry in window
        )
        plan[clip] = {
            "clip_id": clip,
            "index": index,
            "current_line": texts[index],
            "speaker": identity[clip],
            "speaker_source": identity_source[clip],
            "cluster": clip_to_cluster.get(clip),
            "scene_id": scene_id,
            "scene_header": scene_headers.get(scene_id)
            if scene_id is not None
            else None,
            "dialogue_context": dialogue_context,
            "context_source": context_source,
            "match_score": min_score.get(clip),
        }

    payload = {
        "family": family,
        "script": str(script_path),
        "threshold": threshold,
        "naming_threshold": naming_threshold,
        "prefer": prefer,
        "conflicts": conflicts,
        "n_clips": len(clips),
        "n_script_matched": len(clip_to_speaker),
        "n_named_by_cluster": sum(
            1 for v in identity_source.values() if v == "cluster"
        ),
        "n_unknown": sum(1 for v in identity.values() if v == "unknown"),
        "cluster_names": {str(k): v for k, v in sorted(cluster_names.items())},
        "naming_diagnostics": naming_diagnostics,
        "plan": plan,
    }
    OUT.joinpath(family).mkdir(parents=True, exist_ok=True)
    (OUT / f"plan_{family}.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return payload


def emotion(family: str, *, dry_run: bool, reuse: bool = False) -> dict[str, Any]:
    """第 4 步：按场次做一次 LLM 调用，为该场每个片段给出情绪与特点。

    ``reuse``：复用已保存的 ``emotion_{family}.json``（不调 API），只重新拼装
    ``context.json``——用于修拼装逻辑时不重复花钱。
    """
    plan_payload = json.loads((OUT / f"plan_{family}.json").read_text(encoding="utf-8"))
    plan: dict[str, dict[str, Any]] = plan_payload["plan"]
    by_scene: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for item in plan.values():
        by_scene[str(item["scene_id"])].append(item)

    cfg = OmegaConf.load(PIPELINE_CFG).context_generate
    backend = None
    emotion_path = OUT / f"emotion_{family}.json"
    summary_path = OUT / f"summary_{family}.json"
    summaries: dict[str, dict[str, Any]] = (
        json.loads(summary_path.read_text(encoding="utf-8"))
        if summary_path.is_file()
        else {}
    )
    results: dict[str, Any] = (
        json.loads(emotion_path.read_text(encoding="utf-8"))
        if reuse and emotion_path.is_file()
        else {}
    )
    usage_log: list[dict[str, Any]] = []
    if not dry_run and not reuse:
        from src.data.context_generate import DeepSeekBackend

        backend = DeepSeekBackend(cfg)
    elif dry_run:
        from src.data.context_generate import DeepSeekBackend  # noqa: F401

    for scene_id, items in sorted(by_scene.items()):
        if reuse and results.get(scene_id, {}).get("labels"):
            continue
        header = items[0]["scene_header"] or f"场次 {scene_id}"
        lines = "\n".join(
            f"- [{item['clip_id'][-4:]}] {item['speaker']}：{item['current_line']}"
            for item in items
        )
        context = items[0]["dialogue_context"]
        scene_summary = summaries.get(scene_id) or {}
        plot_block = ""
        if scene_summary.get("summary"):
            beats = "；".join(scene_summary.get("beats") or [])
            plot_block = (
                f"\n本场剧情概述：{scene_summary['summary']}\n关键情节点：{beats}\n"
            )
        prompt = (
            "你在为影视片段补「角色概述」。下面给出**同一场戏**的剧本信息与若干片段，"
            "请为每个片段给出说话人的性格标签与**这一句话时的具体情绪**。\n\n"
            f"场次：{header}\n"
            f"{plot_block}"
            f"本场局部对白（仅供参考，可能不完整）：\n{context}\n\n"
            f"需要你标注的片段（同一场戏，按时间顺序）：\n{lines}\n\n"
            "要求：\n"
            "1. `current_emotion` 必须写**该片段「说话人」本人**在说这句话时的情绪"
            "（主语永远是说话人，不要写成对话对方的情绪，也不要复述事件经过）；\n"
            "2. 情绪要落到这一句话的具体处境上（结合场次剧情），"
            "不要用「平静」「中性」这类无信息量的词；\n"
            "3. `traits` 只在说话人显示为 `unknown` 时才给（描写这句话透露出的说话人特征）；"
            "说话人有名字时**不要**给 traits（角色级 traits 由另一步统一产出）；\n"
            "4. 判断依据只来自上面给出的场次信息与台词，不要编造剧情；\n"
            '5. 只输出 JSON：{"片段号": {"current_emotion": "...", "traits": ["仅未知名时给"]}}，'
            "键直接用四位片段号（如 0002），**不要带方括号或其他符号**。"
        )
        if dry_run or backend is None:
            results[scene_id] = {
                "dry_run": True,
                "scene_header": header,
                "n_clips": len(items),
                "prompt_chars": len(prompt),
            }
            continue
        result = backend.complete(
            [{"role": "user", "content": prompt}],
            max_tokens=int(cfg.layer2.max_tokens) * 4,
            temperature=0.0,
            thinking=False,
            reasoning_effort=None,
        )
        usage_log.append(result.usage or {})
        parsed = _parse_json(result.content)
        results[scene_id] = {
            "scene_header": header,
            "n_clips": len(items),
            "labels": parsed,
        }
        print(
            f"  场次 {scene_id}（{header}）：{len(items)} 片段 → {len(parsed)} 条标注"
        )

    if not dry_run:
        canonical_traits: dict[str, list[str]] = {}
        traits_path = OUT / f"traits_{family}.json"
        if traits_path.is_file():
            canonical_traits = {
                role: [str(tag) for tag in info.get("traits") or []]
                for role, info in json.loads(
                    traits_path.read_text(encoding="utf-8")
                ).items()
            }
        written = 0
        for item in plan.values():
            labels = normalize_labels(
                results.get(str(item["scene_id"]), {}).get("labels") or {}
            )
            label = labels.get(item["clip_id"][-4:]) or {}
            payload = {
                "current_line": item["current_line"],
                "dialogue_context": item["dialogue_context"],
                "character_overview": {
                    "name": item["speaker"],
                    "traits": canonical_traits.get(
                        str(item["speaker"]),
                        [str(tag) for tag in (label.get("traits") or [])],
                    ),
                    "current_emotion": str(label.get("current_emotion") or ""),
                },
            }
            target = OUT / family / f"{item['clip_id']}.json"
            target.write_text(
                json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
                encoding="utf-8",
            )
            written += 1
        (OUT / f"usage_{family}.json").write_text(
            json.dumps(usage_log, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        print(f"[emotion] 写出 {written} 个 context.json")
    if not reuse:
        emotion_path.write_text(
            json.dumps(results, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
    return results


def normalize_labels(labels: dict[str, Any]) -> dict[str, Any]:
    """把模型返回的键归一成四位片段号（模型常照抄提示词里的 `[0002]`）。"""
    normalized: dict[str, Any] = {}
    for key, value in labels.items():
        digits = "".join(character for character in str(key) if character.isdigit())
        if digits:
            normalized[digits[-4:].zfill(4)] = value
    return normalized


def summarize_scenes(family: str, *, dry_run: bool = False) -> dict[str, Any]:
    """④⁰ 场次情节概述：每场一次调用，喂**该场剧本原文**（含动作描述）。

    为什么需要这一步：情绪调用若只带「场次标签 + ±2 行对白 + 各片段台词」，
    模型其实看不到情节（实测 0015 只有 **40%** 的场内剧本对白进入了情绪 prompt，
    场次 43 是 47 行进 10 行）。本步把整场戏压成「高度概括的情节」，
    再交给情绪调用使用，才真正满足「让模型看到故事情节」。
    """
    plan_payload = json.loads((OUT / f"plan_{family}.json").read_text(encoding="utf-8"))
    plan: dict[str, dict[str, Any]] = plan_payload["plan"]
    needed = {
        as_int(item["scene_id"])
        for item in plan.values()
        if item["scene_id"] is not None
    }
    blocks, headers = scene_blocks(Path(str(plan_payload["script"])))

    cfg = OmegaConf.load(PIPELINE_CFG).context_generate
    backend = None
    if not dry_run:
        from src.data.context_generate import DeepSeekBackend

        backend = DeepSeekBackend(cfg)

    results: dict[str, Any] = {}
    usage_log: list[dict[str, Any]] = []
    for scene_id in sorted(needed):
        text = blocks.get(scene_id, "").strip()
        if not text:
            continue
        header = headers.get(scene_id) or f"场次 {scene_id}"
        n_clips = sum(1 for item in plan.values() if item["scene_id"] == scene_id)
        prompt = (
            "下面是某部影视作品里**一场戏**的剧本原文（可能包含动作描述与对白）。"
            "请概述这场戏发生了什么，供后续判断人物情绪使用。\n\n"
            f"场次：{header}\n"
            f"剧本原文：\n{text[:3000]}\n\n"
            "要求：\n"
            "1. `summary` 用 3–5 句说清：谁和谁、在什么地方、发生了什么事、关键转折是什么；\n"
            "2. `beats` 按时间顺序给 2–5 条关键情节点（每条一句话）；\n"
            "3. `characters` 列出本场实际出现/被提及的角色名；\n"
            "4. 只依据原文，不要补充剧本以外的剧情；\n"
            '5. 只输出 JSON：{"summary": "...", "beats": ["..."], "characters": ["..."]}'
        )
        if dry_run or backend is None:
            results[str(scene_id)] = {
                "dry_run": True,
                "prompt_chars": len(prompt),
                "n_clips": n_clips,
            }
            continue
        result = backend.complete(
            [{"role": "user", "content": prompt}],
            max_tokens=1024,
            temperature=0.0,
            thinking=False,
            reasoning_effort=None,
        )
        usage_log.append(result.usage or {})
        parsed = _parse_json(result.content)
        results[str(scene_id)] = {
            "scene_header": header,
            "n_clips": n_clips,
            "script_chars": len(text),
            "summary": str(parsed.get("summary") or ""),
            "beats": [str(beat) for beat in (parsed.get("beats") or [])],
            "characters": [str(name) for name in (parsed.get("characters") or [])],
        }
        print(
            f"  场次 {scene_id}（{header}，原文 {len(text)} 字）→ {results[str(scene_id)]['summary'][:40]}…"
        )

    (OUT / f"summary_{family}.json").write_text(
        json.dumps(results, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    if usage_log:
        (OUT / f"usage_summary_{family}.json").write_text(
            json.dumps(usage_log, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
    return results


def traits(family: str, *, dry_run: bool = False) -> dict[str, Any]:
    """角色级 traits：**每个角色一次调用**，汇总其全部场次后再给标签。

    为什么单独一步：`traits` 是**角色**属性，若在「每场次一次」的情绪调用里顺带产出，
    同一角色会随场次漂移（首轮实测：唐仁在 17 个场次里攒出 38 个各不相同的标签）。
    因此把「角色级」与「片段级」拆开：本步产出的标签写入所有该角色的片段。
    """
    plan_payload = json.loads((OUT / f"plan_{family}.json").read_text(encoding="utf-8"))
    plan: dict[str, dict[str, Any]] = plan_payload["plan"]
    by_role: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for item in plan.values():
        if item["speaker"] != "unknown":
            by_role[item["speaker"]].append(item)

    cfg = OmegaConf.load(PIPELINE_CFG).context_generate
    results: dict[str, Any] = {}
    usage_log: list[dict[str, Any]] = []
    backend = None
    if not dry_run:
        from src.data.context_generate import DeepSeekBackend

        backend = DeepSeekBackend(cfg)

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
        if dry_run or backend is None:
            results[role] = {
                "dry_run": True,
                "n_clips": len(items),
                "prompt_chars": len(prompt),
            }
            continue
        result = backend.complete(
            [{"role": "user", "content": prompt}],
            max_tokens=512,
            temperature=0.0,
            thinking=False,
            reasoning_effort=None,
        )
        usage_log.append(result.usage or {})
        parsed = _parse_json(result.content)
        results[role] = {
            "traits": [str(tag) for tag in (parsed.get("traits") or [])],
            "n_clips": len(items),
            "n_scenes": len(scenes),
        }
        print(
            f"  角色 {role}（{len(items)} 片段 / {len(scenes)} 场次）→ {results[role]['traits']}"
        )

    (OUT / f"traits_{family}.json").write_text(
        json.dumps(results, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    if usage_log:
        (OUT / f"usage_traits_{family}.json").write_text(
            json.dumps(usage_log, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
    return results


def _parse_json(text: str) -> dict[str, Any]:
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


def evaluate(family: str) -> dict[str, Any]:
    """用人工真值评估：角色准确率（新旧流水线对照）+ 场次边界 P/R。"""
    plan_payload = json.loads((OUT / f"plan_{family}.json").read_text(encoding="utf-8"))
    plan: dict[str, dict[str, Any]] = plan_payload["plan"]
    truth = json.loads(ROLE_TRUTH.read_text(encoding="utf-8"))
    role_of = {
        f"{family}_{clip}": role
        for role, clips in truth["roles"].items()
        for clip in clips
    }

    predicted = {clip: str(item["speaker"]) for clip, item in plan.items()}
    labeled = [clip for clip in predicted if clip in role_of]
    correct = [clip for clip in labeled if predicted[clip] == role_of[clip]]
    named = [clip for clip in predicted if predicted[clip] != "unknown"]
    print(f"=== {family} 角色评估（人工真值 {len(role_of)} 片段）===")
    print(
        f"剧本路线：有名字 {len(named)}/{len(predicted)}；"
        f"可比对 {len(labeled)}；正确 {len(correct)} "
        f"= {len(correct) / max(len(labeled), 1):.0%}"
    )
    for source in ("script", "cluster", "none"):
        subset = [c for c in labeled if plan[c]["speaker_source"] == source]
        ok = [c for c in subset if predicted[c] == role_of[c]]
        if subset:
            print(
                f"  来源={source:<8} {len(ok)}/{len(subset)} = {len(ok) / len(subset):.0%}"
            )

    wrong = [
        (clip, predicted[clip], role_of[clip])
        for clip in labeled
        if predicted[clip] != role_of[clip]
    ]
    if wrong:
        print("  错例（前 10）：", [(c[-4:], p, t) for c, p, t in wrong[:10]])

    # 与 P5 旧结果对照（data/raw 下仍留着旧 context.json）
    old_correct = old_labeled = 0
    for clip in labeled:
        path = RAW / clip / "context.json"
        if not path.is_file():
            continue
        old = json.loads(path.read_text(encoding="utf-8"))
        name = str(old.get("character_overview", {}).get("name", ""))
        old_labeled += 1
        old_correct += int(name == role_of[clip])
    print(
        f"\n对照 P5（文本推断说话人）：正确 {old_correct}/{old_labeled} "
        f"= {old_correct / max(old_labeled, 1):.0%}"
    )

    # 场次边界（复用 human_scene_grouping.json）
    scene_truth = json.loads(SCENE_TRUTH.read_text(encoding="utf-8"))
    owner = {
        f"{family}_{clip}": index
        for index, group in enumerate(scene_truth["groups"])
        for clip in group
    }
    order = sorted(plan, key=lambda clip: int(clip.rsplit("_", 1)[-1]))
    predicted_boundaries = [
        index
        for index in range(len(order) - 1)
        if plan[order[index]]["scene_id"] != plan[order[index + 1]]["scene_id"]
    ]
    truth_boundaries = [
        index
        for index in range(len(order) - 1)
        if owner.get(order[index]) != owner.get(order[index + 1])
    ]
    hit = set(predicted_boundaries) & set(truth_boundaries)
    print(
        f"场次边界：真值 {len(truth_boundaries)} / 预测 {len(predicted_boundaries)} / "
        f"命中 {len(hit)} → 精确率 {len(hit) / max(len(predicted_boundaries), 1):.0%} / "
        f"召回 {len(hit) / max(len(truth_boundaries), 1):.0%}"
    )
    result = {
        "n_clips": len(predicted),
        "named": len(named),
        "labeled": len(labeled),
        "correct": len(correct),
        "accuracy": len(correct) / max(len(labeled), 1),
        "p5_correct": old_correct,
        "p5_labeled": old_labeled,
        "scene_precision": len(hit) / max(len(predicted_boundaries), 1),
        "scene_recall": len(hit) / max(len(truth_boundaries), 1),
    }
    (OUT / f"evaluation_{family}.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="§12.19 四步流水线实验")
    parser.add_argument(
        "command", choices=["build", "summary", "traits", "emotion", "evaluate"]
    )
    parser.add_argument("--family", default="cs2_video_0015")
    parser.add_argument("--threshold", type=float, default=0.45)
    parser.add_argument(
        "--naming-threshold",
        type=float,
        default=DEFAULT_NAMING_THRESHOLD,
        help="build：给簇命名时允许的最低匹配分",
    )
    parser.add_argument(
        "--prefer",
        choices=["cluster", "script"],
        default=DEFAULT_PREFER,
        help="build：剧本直配与人脸簇名冲突时听谁的",
    )
    parser.add_argument("--dry-run", action="store_true", help="emotion：不调 API")
    parser.add_argument(
        "--reuse", action="store_true", help="emotion：复用已保存的情绪结果，不调 API"
    )
    args = parser.parse_args()

    if args.command == "build":
        payload = build(
            args.family,
            args.threshold,
            naming_threshold=args.naming_threshold,
            prefer=args.prefer,
        )
        print(
            f"[build] {args.family}: 片段 {payload['n_clips']}，"
            f"剧本直配 {payload['n_script_matched']}，簇回填 {payload['n_named_by_cluster']}，"
            f"仍未知 {payload['n_unknown']}，冲突 {payload['conflicts']}"
            f"（naming≥{payload['naming_threshold']}，prefer={payload['prefer']}）"
        )
        print("  簇命名：", payload["cluster_names"])
    elif args.command == "emotion":
        results = emotion(args.family, dry_run=args.dry_run, reuse=args.reuse)
        print(
            f"[emotion] {args.family}: {len(results)} 个场次"
            f"{'（dry-run）' if args.dry_run else ''}"
        )
    elif args.command == "traits":
        results = traits(args.family, dry_run=args.dry_run)
        print(f"[traits] {args.family}: {len(results)} 个角色")
    elif args.command == "summary":
        results = summarize_scenes(args.family, dry_run=args.dry_run)
        print(f"[summary] {args.family}: {len(results)} 个场次情节概述")
    else:
        evaluate(args.family)


if __name__ == "__main__":
    main()
