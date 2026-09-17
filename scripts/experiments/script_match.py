"""用剧本给 cs2 片段做「查表式」定位：台词匹配 → 说话人 + 场次 + 上下文。

思路（计划 §12.19 四 Step 1/3 的可行版）：剧本天然带
①场次结构（`N 地点 内/外 日/夜`）②每句台词的说话人。只要把片段台词对到剧本行，
就能**一次拿到**：说话人、所在场次、前后对白上下文——不再需要从 ±2 句「推断」。

关键约束：**片段顺序 = 剧本顺序**（cs2 同源片段按时间排列），因此这是一个
单调对齐问题（可跳过剧本行，也可放弃某个片段），比逐句独立检索稳得多。

用法：
    python exp.py parse                       # 打印剧本结构统计
    python exp.py match --family cs2_video_0015
    python exp.py eval --family cs2_video_0015 --truth truth.json
"""

from __future__ import annotations

import argparse
import glob
import json
import re
from collections import Counter
from pathlib import Path

RAW = Path("data/raw")
WORK = Path("data/context/cs2_video/experiments")
CLEAN = re.compile(r"[\s，。？！、,.?!;；:：“”\"'（）()~—\-【】…《》]+")


def as_int(value: object) -> int:
    """字典取整数（JSON 读取后是 object，需要窄化）。"""
    return int(value) if isinstance(value, (int, float, str)) else 0


def as_float(value: object) -> float:
    """字典取浮点（JSON 读取后是 object，需要窄化）。"""
    return float(value) if isinstance(value, (int, float, str)) else 0.0


def normalize(text: str) -> str:
    """去掉标点与空白，便于跨 ASR/剧本比对。"""
    return CLEAN.sub("", text)


def bigrams(text: str) -> set[str]:
    if len(text) < 2:
        return {text} if text else set()
    return {text[i : i + 2] for i in range(len(text) - 1)}


def dice(a: str, b: str) -> float:
    """字符二元组 Dice 系数（对 ASR 少量错字比编辑距离更宽容）。"""
    ga, gb = bigrams(a), bigrams(b)
    if not ga or not gb:
        return 0.0
    return 2 * len(ga & gb) / (len(ga) + len(gb))


def containment(a: str, b: str) -> float:
    """子串包含度：短句被长句包含时给高分（剧本常把两句并成一行）。"""
    if not a or not b:
        return 0.0
    short, long = (a, b) if len(a) <= len(b) else (b, a)
    if len(short) < 4:
        return 1.0 if short == long else 0.0
    return 1.0 if short in long else 0.0


def similarity(transcript: str, script_line: str) -> float:
    """综合相似度：Dice 为主，短句包含关系作为补充。"""
    a, b = normalize(transcript), normalize(script_line)
    return max(dice(a, b), 0.92 * containment(a, b))


# ---------------------------------------------------------------------------
# 剧本解析
# ---------------------------------------------------------------------------


SCENE_HEADER = re.compile(r"^(\d+)\s+(\S+)\s+(内|外)\s*(日|夜|晨|黄昏|凌晨)?\s*$")


def cast_character_names(family: str) -> list[str]:
    """取家族卡司里的全部人名（括号两侧都要），用于说话人归一化。

    注意：卡司表的顺序**不统一**——0015 是 `演员（角色）`（如 `王宝强（唐仁）`），
    其它家族多为 `角色（演员）`（如 `黄沧海（黄才伦）`），还有的只写了演员。
    因此两侧都收，交给前缀匹配去命中剧本里的角色名
    （剧本说话人标签是角色名，如 `秦风好奇的问`）。
    """
    path = Path("data/context/cs2_video/family_classification.json")
    if not path.is_file():
        return []
    record = json.loads(path.read_text(encoding="utf-8")).get(family)
    if not record:
        return []
    names: list[str] = []
    for item in record.get("cast") or []:
        text = str(item)
        match = re.match(r"^\s*([^（(]+)[（(]([^）)]+)[）)]\s*$", text)
        if match:
            names.extend([match.group(1).strip(), match.group(2).strip()])
        else:
            names.append(text.strip())
    return sorted({name for name in names if len(name) >= 2}, key=len, reverse=True)


def normalize_speaker(label: str, cast: list[str]) -> str:
    """把剧本里的说话人标签归一成角色名。

    剧本常把动作写在标签里（`秦风好奇的问`、`思诺笑着`、`北哥托着蛋糕`），
    直接用会让同一个人的标注变成多个身份；因此做**前缀匹配**归一。
    候选名册 = 家族卡司表 + **剧本自身出现过的干净说话人标签**
    （卡司表常不全：0015 就缺北哥/思诺，而剧本里两者都有干净写法）。
    """
    cleaned = CLEAN.sub("", label)
    for name in cast:
        if cleaned != name and cleaned.startswith(name):
            return name
    return label.strip()


def speaker_roster(script_lines: list[dict[str, object]]) -> list[str]:
    """剧本里出现过的说话人标签（按长度降序，长的优先匹配）。"""
    labels = {str(entry["speaker"]).strip() for entry in script_lines}
    return sorted(
        {label for label in labels if 2 <= len(label) <= 4}, key=len, reverse=True
    )


def parse_script(path: Path, *, join_wrapped: bool = True) -> list[dict[str, object]]:
    """把剧本解析成按顺序排列的对白行，每行带说话人与场次。

    ``join_wrapped``：「剧本中心」那批剧本会把一句台词**按屏宽折行**，
    只取首行会让台词被截断、直接拉低与 ASR 台词的相似度；因此当
    下一行既不是场次、也不是新对白、且当前台词未以句末标点收尾时，判为续行拼接。
    """
    lines: list[dict[str, object]] = []
    scene_id: int | None = None
    header = ""
    pending: dict[str, object] | None = None

    def flush() -> None:
        nonlocal pending
        if pending is not None:
            pending["normalized"] = normalize(str(pending["text"]))
            lines.append(pending)
            pending = None

    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line in ("【完】", "倒带", "出片名"):
            continue
        match = SCENE_HEADER.match(line)
        if match:
            flush()
            scene_id = int(match.group(1))
            header = line
            continue
        speaker, sep, text = line.partition("：")
        if sep and len(speaker) <= 8 and not speaker.startswith(("（", "(")):
            flush()
            pending = {
                "index": len(lines),
                "scene_id": scene_id,
                "scene_header": header,
                "speaker": speaker.strip(),
                "text": text.strip(),
                "normalized": normalize(text),
            }
            continue
        if join_wrapped and pending is not None:
            current = str(pending["text"])
            if not current.endswith(("。", "！", "？", "…", "，", "；", "：", "!")):
                pending["text"] = f"{current}{line}"
    flush()
    return lines


# ---------------------------------------------------------------------------
# 单调对齐（可跳过剧本行；也可放弃某个片段）
# ---------------------------------------------------------------------------


def align(
    transcripts: list[str],
    script_lines: list[dict[str, object]],
    *,
    threshold: float = 0.45,
    skip_clip_penalty: float = 0.0,
) -> list[dict[str, object]]:
    """动态规划对齐：最大化「匹配得分 − 放弃片段的罚分」。

    状态 ``dp[i][j]`` = 前 i 个片段用前 j 行剧本的最优得分。转移三种：
    跳过剧本行、把片段 i 对到剧本行 j、放弃片段 i（罚 ``skip_clip_penalty``）。

    **只有 ``score >= threshold`` 才允许匹配**：早期版本用
    「gain = score − threshold」并给放弃帧较大罚分，结果低分对（0.16–0.34）
    被强行接受（因为 −0.25 比 −0.30 好），把「相似度低」伪装成「匹配上了」。
    现在改为「门槛内才允许匹配、放弃无罚分」，DP 的目标就是最大化匹配证据总量。
    """
    n, m = len(transcripts), len(script_lines)
    if n == 0 or m == 0:
        return [{"matched": False} for _ in transcripts]

    scores = [[0.0] * m for _ in range(n)]
    for i, transcript in enumerate(transcripts):
        for j, entry in enumerate(script_lines):
            scores[i][j] = similarity(transcript, str(entry["text"]))

    negative = -1e9
    dp = [[negative] * (m + 1) for _ in range(n + 1)]
    back: list[list[tuple[str, int, int] | None]] = [
        [None] * (m + 1) for _ in range(n + 1)
    ]
    for j in range(m + 1):
        dp[0][j] = 0.0
    for i in range(1, n + 1):
        for j in range(0, m + 1):
            best, move = negative, None
            if j > 0 and dp[i][j - 1] > best:  # 跳过剧本行
                best, move = dp[i][j - 1], ("skip_script", i, j - 1)
            if dp[i - 1][j] - skip_clip_penalty > best:  # 放弃该片段
                best, move = dp[i - 1][j] - skip_clip_penalty, ("skip_clip", i - 1, j)
            if j > 0 and scores[i - 1][j - 1] >= threshold:  # 门槛内才允许匹配
                gain = scores[i - 1][j - 1]
                if dp[i - 1][j - 1] + gain > best:
                    best, move = dp[i - 1][j - 1] + gain, ("match", i - 1, j - 1)
            dp[i][j], back[i][j] = best, move

    # 回溯
    result: list[dict[str, object]] = [{"matched": False} for _ in transcripts]
    i, j = n, m
    while i > 0 and j >= 0:
        move = back[i][j]
        if move is None:
            break
        kind, pi, pj = move
        if kind == "match":
            entry = script_lines[pj]
            result[pi] = {
                "matched": True,
                "score": scores[pi][pj],
                "script_index": as_int(entry["index"]),
                "scene_id": entry["scene_id"],
                "scene_header": entry["scene_header"],
                "speaker": entry["speaker"],
                "script_text": entry["text"],
            }
        i, j = pi, pj
    return result


# ---------------------------------------------------------------------------
# 命令
# ---------------------------------------------------------------------------


def clip_transcripts(family: str) -> tuple[list[str], list[str]]:
    def key(path: str) -> int:
        match = re.search(r"_(\d+)/", path)
        return int(match.group(1)) if match else 0

    paths = sorted(glob.glob(f"{RAW}/{family}_*/transcript.txt"), key=key)
    clips = []
    for path in paths:
        match = re.search(r"/([^/]+)/transcript", path)
        clips.append(match.group(1) if match else path)
    texts = [Path(path).read_text(encoding="utf-8").strip() for path in paths]
    return clips, texts


def run_match(
    family: str,
    script_path: Path,
    threshold: float,
    *,
    join_wrapped: bool = True,
) -> dict[str, object]:
    script_lines = parse_script(script_path, join_wrapped=join_wrapped)
    clips, texts = clip_transcripts(family)
    aligned = align(texts, script_lines, threshold=threshold)
    cast = cast_character_names(family) + speaker_roster(script_lines)
    for item in aligned:
        if item.get("matched"):
            item["speaker"] = normalize_speaker(str(item["speaker"]), cast)
    scenes: dict[int, list[str]] = {}
    for clip, text, item in zip(clips, texts, aligned, strict=True):
        item["clip_id"] = clip
        item["transcript"] = text
        if item.get("matched"):
            scenes.setdefault(as_int(item["scene_id"]), []).append(clip)

    matched = [item for item in aligned if item.get("matched")]
    payload = {
        "family": family,
        "script": str(script_path),
        "n_script_lines": len(script_lines),
        "n_scenes_in_script": len({entry["scene_id"] for entry in script_lines}),
        "threshold": threshold,
        "join_wrapped": join_wrapped,
        "n_clips": len(clips),
        "n_matched": len(matched),
        "match_rate": len(matched) / max(len(clips), 1),
        "mean_score": (
            sum(as_float(item["score"]) for item in matched) / len(matched)
            if matched
            else 0.0
        ),
        "scenes_seen": sorted(scenes),
        "cast_characters": cast,
        "speakers_seen": sorted(
            {str(item["speaker"]) for item in matched if item.get("speaker")}
        ),
        "alignments": aligned,
    }
    WORK.mkdir(parents=True, exist_ok=True)
    (WORK / f"match_{family}.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return payload


def print_match(payload: dict[str, object]) -> None:
    alignments = payload["alignments"]
    assert isinstance(alignments, list)
    print(
        f"=== {payload['family']} ==="
        f" 剧本 {payload['n_script_lines']} 行对白 / {payload['n_scenes_in_script']} 场；"
        f"匹配 {payload['n_matched']}/{payload['n_clips']} "
        f"({payload['match_rate']:.0%})，平均分 {payload['mean_score']:.3f}"
    )
    for item in alignments:
        clip = str(item["clip_id"])[-4:]
        if item.get("matched"):
            print(
                f"{clip} ✅ {item['score']:.2f} 场{str(item['scene_id']):>3} "
                f"{item['speaker']}：{item['script_text']}"
            )
            print(f"       片段：{item['transcript']}")
        else:
            print(f"{clip} ❌ 未匹配  片段：{item['transcript']}")
    print("\n匹配到的场次：", payload["scenes_seen"])


def run_eval(payload: dict[str, object], truth_path: Path) -> None:
    """与人工场景分组比对：场次划分的边界 P/R 与「组内是否被合并」。"""
    truth = json.loads(truth_path.read_text(encoding="utf-8"))
    groups = [[str(item).zfill(4) for item in group] for group in truth["groups"]]
    clip_to_truth = {
        clip: index for index, group in enumerate(groups) for clip in group
    }

    alignments = payload["alignments"]
    assert isinstance(alignments, list)
    raw: list[str | None] = [
        str(item["scene_id"]) if item.get("matched") else None for item in alignments
    ]
    # 生产口径：未匹配片段回填「最近一个已匹配片段的场次」（片段按时间连续，
    # 场景也连续，所以回填比把它当成独立场次要合理；首部未匹配则用后一个）。
    filled: list[str | None] = []
    last: str | None = None
    for value in raw:
        last = value if value is not None else last
        filled.append(last)
    following: str | None = None
    for index in range(len(filled) - 1, -1, -1):
        if raw[index] is not None:
            following = raw[index]
        elif filled[index] is None:
            filled[index] = following

    truth_of_clip = [
        clip_to_truth.get(str(item["clip_id"])[-4:]) for item in alignments
    ]

    truth_boundaries = [
        index
        for index in range(len(truth_of_clip) - 1)
        if truth_of_clip[index] != truth_of_clip[index + 1]
    ]
    for label, predicted in (
        ("原始（未匹配算独立场次）", raw),
        ("回填（未匹配继承邻场）", filled),
    ):
        predicted_boundaries = [
            index
            for index in range(len(predicted) - 1)
            if predicted[index] != predicted[index + 1]
        ]
        hit = set(predicted_boundaries) & set(truth_boundaries)
        print(
            f"[{label}] 真值 {len(truth_boundaries)} 边界 / 预测 {len(predicted_boundaries)} "
            f"→ 精确率 {len(hit) / max(len(predicted_boundaries), 1):.0%} / "
            f"召回 {len(hit) / max(len(truth_boundaries), 1):.0%}"
        )
        missed = sorted(set(truth_boundaries) - set(predicted_boundaries))
        extra = sorted(set(predicted_boundaries) - set(truth_boundaries))
        print("   漏检：", [f"{i + 1}→{i + 2}" for i in missed])
        print("   多余：", [f"{i + 1}→{i + 2}" for i in extra])

    # 组级：真值同组的片段，预测是否也同场
    same_group_ok = same_group_total = 0
    for index in range(len(alignments)):
        for other in range(index + 1, len(alignments)):
            if truth_of_clip[index] is None or truth_of_clip[other] is None:
                continue
            if truth_of_clip[index] == truth_of_clip[other]:
                same_group_total += 1
                if filled[index] == filled[other]:
                    same_group_ok += 1
    print(
        f"真值同组的片段对 {same_group_total} 对，其中预测也同场 {same_group_ok} 对 "
        f"({same_group_ok / max(same_group_total, 1):.0%})"
    )
    print("预测场次分布（回填后）：", Counter(filled).most_common())


def main() -> None:
    parser = argparse.ArgumentParser(description="剧本驱动的片段定位实验")
    parser.add_argument("command", choices=["parse", "match", "eval"])
    parser.add_argument("--family", default="cs2_video_0015")
    parser.add_argument(
        "--script",
        default="/home/boon_zhu/.codex/attachments/eb349791-97c8-4aed-a5ce-06e02d1f0395/pasted-text.txt",
    )
    parser.add_argument(
        "--truth",
        default="data/context/cs2_video/human_scene_grouping.json",
    )
    parser.add_argument("--threshold", type=float, default=0.45)
    parser.add_argument(
        "--no-join", action="store_true", help="不拼接折行台词（剧本中心那批需要拼接）"
    )
    args = parser.parse_args()

    if args.command == "parse":
        lines = parse_script(Path(args.script))
        speakers = Counter(str(entry["speaker"]) for entry in lines)
        print(
            f"对白行 {len(lines)}，场次 {len({entry['scene_id'] for entry in lines})}"
        )
        print("说话人 top20：", speakers.most_common(20))
        return

    payload = run_match(
        args.family,
        Path(args.script),
        args.threshold,
        join_wrapped=not args.no_join,
    )
    if args.command == "match":
        print_match(payload)
    else:
        run_eval(payload, Path(args.truth))


if __name__ == "__main__":
    main()
