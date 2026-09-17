"""剧本清单与可读性体检（计划 §12.24 后续）。

两个子命令：

- ``coverage``：把 ``data/context/cs2_video/transcripts/*.txt`` 与「可进第 2 层的家族」对齐，
  输出「谁有剧本 / 谁没有（并标注电影 or 电视剧）」。匹配规则按**精确 → 最长包含**排序，
  并识别第三方站点的**标题变体**（如把「药」写成「Y」规避审核）。
- ``readability``：逐份剧本做**最佳努力解析**（多套场次标记 + 对白清理），
  报告：能否解码、对白行数、识别出的场次数、说话人数、需要清理的噪声行。

用法：
    python scripts/experiments/script_inventory.py coverage
    python scripts/experiments/script_inventory.py readability
"""

from __future__ import annotations

import argparse
import json
import re
from collections import Counter
from pathlib import Path

RAW = Path("data/raw")
CLS = Path("data/context/cs2_video/family_classification.json")
SCRIPTS = Path("data/context/cs2_video/transcripts")
OUT = Path("data/context/cs2_video/experiments")

# 第三方站点的样板噪声
NOISE_PATTERNS = (
    r"扫码关注",
    r"免费完整剧本",
    r"公众号",
    r"微信号",
    r"剧本君",
    r"^https?://",
    r"@qq\.com",
    r"^\*本号",
    r"^■",
    r"^【完】$",
    r"^\d{1,3}$",  # 单独成行的页码
)

SCENE_PATTERNS = (
    # 1 警校 内 日
    re.compile(r"^\s*(\d+)\s+(\S{1,12})\s+(内|外)\s*(日|夜|晨|黄昏|凌晨)?\s*$"),
    # 2、内景 高档餐厅 日 / 1. 案发别墅 白天 / 2、居民区，夜，外 / 1.重庆大厦 内
    re.compile(
        r"^\s*(\d+)[\.、]\s*(?:内景|外景)?\s*([^，,]{1,14}?)\s*[，,]?\s*"
        r"(内景|外景|内|外|日|夜|白天|凌晨|黄昏|傍晚|晨)\s*[，,]?\s*"
        r"(内景|外景|内|外|日|夜|白天)?\s*$"
    ),
    # 1-1. 电梯门口 内（子场次）
    re.compile(r"^\s*\d+-\d+[\.、]\s*(\S{1,14})\s*(内|外|日|夜)?\s*$"),
    # 1 序 / 3 尾声
    re.compile(r"^\s*\d+\s+(序|尾声|片头|片尾|字幕)\s*$"),
)

DIALOGUE = re.compile(r"^\s*([^\s：:]{1,10})[：:]\s*(.+)$")
# 说话人里不该出现的动作词（避免把「金先生看了看桌上的菜：…」当成对白）
SPEAKER_VERB_HINT = re.compile(r"[的了着过看说走把在问道喊笑哭站坐想起]")


def read_text(path: Path) -> tuple[str, str]:
    raw = path.read_bytes()
    try:
        return raw.decode("utf-8"), "utf-8"
    except UnicodeDecodeError:
        return raw.decode("gbk", errors="replace"), "gbk"


def is_noise(line: str) -> bool:
    return any(re.search(pattern, line) for pattern in NOISE_PATTERNS)


def scene_marker(line: str) -> str | None:
    for pattern in SCENE_PATTERNS:
        if pattern.match(line):
            return line
    return None


def is_dialogue(line: str) -> re.Match[str] | None:
    match = DIALOGUE.match(line)
    if not match:
        return None
    speaker = match.group(1)
    if SPEAKER_VERB_HINT.search(speaker):
        return None
    return match


def parse_script(path: Path) -> dict[str, object]:
    """最佳努力解析：返回对白行（说话人 + 文本）、场次标记与噪声统计。"""
    text, encoding = read_text(path)
    dialogues: list[dict[str, str]] = []
    scenes: list[str] = []
    noise = 0
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        if is_noise(line):
            noise += 1
            continue
        marker = scene_marker(line)
        if marker is not None:
            scenes.append(marker)
            continue
        match = is_dialogue(line)
        if match:
            speaker = re.sub(r"[（(][^）)]*[）)]", "", match.group(1)).strip()
            dialogues.append({"speaker": speaker, "text": match.group(2).strip()})
    return {
        "file": path.name,
        "encoding": encoding,
        "dialogues": dialogues,
        "scenes": scenes,
        "noise_lines": noise,
        "n_dialogues": len(dialogues),
        "n_scenes": len(scenes),
        "speakers": Counter(item["speaker"] for item in dialogues),
    }


def normalize_title(text: str) -> str:
    """标题归一化：去书名号/空格/年份，并把站点规避写法还原（Y→药 等）。"""
    text = re.sub(r"^片名[：:]", "", text)
    text = text.replace("《", "").replace("》", "")
    text = re.sub(r"完整剧本丨剧本中心|免费完整剧本|中文剧本|剧本$", "", text)
    text = re.sub(r"[（(][^）)]*[）)]", "", text)
    text = re.sub(r"[\s\.]", "", text)
    return text


def source_title(source: str) -> str:
    found = re.findall(r"《([^》]+)》", source)
    if found:
        return max(found, key=len)
    return re.sub(r"（[^）]*）|\([^)]*\)", "", source).strip()


def guess_kind(source: str) -> tuple[str, bool]:
    """返回 (电影/电视剧, 是否来自记录文本)。"""
    if "电视剧" in source:
        return "电视剧", True
    if "电影" in source:
        return "电影", True
    # 记录里没写媒介的，按已知事实补齐（2026-09-17 人工确认口径）
    known_tv = ("美人心计", "家有儿女", "中国式关系")
    if any(name in source for name in known_tv):
        return "电视剧", False
    return "电影", False


def coverage() -> None:
    records = json.loads(CLS.read_text(encoding="utf-8"))
    eligible = {
        key: value for key, value in records.items() if not value.get("deferred")
    }
    inventory = []
    for path in sorted(SCRIPTS.glob("*.txt")):
        name = normalize_title(path.name.removesuffix(".txt"))
        inventory.append({"file": path.name, "title": name})

    rows = []
    for family, record in sorted(eligible.items()):
        source = str(record.get("source") or "")
        title = normalize_title(source_title(source))
        exact = [item for item in inventory if item["title"] == title]
        containment = [
            item
            for item in inventory
            if not exact
            and item["title"]
            and (item["title"] in title or title in item["title"])
        ]
        containment.sort(key=lambda item: -len(item["title"]))
        hit = exact or containment
        # 站点规避写法（药→Y）等：允许 1 字差异的近似匹配
        if not hit:
            for item in inventory:
                if (
                    len(item["title"]) == len(title)
                    and sum(a != b for a, b in zip(item["title"], title)) <= 1
                ):
                    hit = [item]
                    break
        kind, from_record = guess_kind(source)
        rows.append(
            {
                "family": family,
                "source": source,
                "title": title,
                "kind": kind,
                "kind_from_record": from_record,
                "clips": record.get("n_clips"),
                "script_file": hit[0]["file"] if hit else None,
                "match": "exact" if exact else ("partial" if hit else None),
            }
        )

    with_script = [row for row in rows if row["script_file"]]
    missing = [row for row in rows if not row["script_file"]]
    print(
        f"可进第 2 层家族 {len(rows)}；有剧本 {len(with_script)}；缺剧本 {len(missing)}"
    )
    print(
        f"片段覆盖：有剧本 {sum(int(r['clips']) for r in with_script)} / "
        f"缺剧本 {sum(int(r['clips']) for r in missing)}"
    )
    print("\n=== 有剧本 ===")
    for row in sorted(with_script, key=lambda item: -int(item["clips"])):
        flag = "" if row["kind_from_record"] else "（媒介为人工补齐）"
        print(
            f"{row['family']:<20}{row['kind']:<5}{row['title']:<16}"
            f"clips {row['clips']:>3}  ← {row['script_file']}{flag}"
        )
    print("\n=== 缺剧本 ===")
    for row in sorted(missing, key=lambda item: -int(item["clips"])):
        flag = "" if row["kind_from_record"] else "（媒介为人工补齐）"
        print(
            f"{row['family']:<20}{row['kind']:<5}{row['title']:<16}clips {row['clips']:>3}{flag}"
        )
    unused = [
        item["file"]
        for item in inventory
        if item["file"] not in {row["script_file"] for row in rows}
    ]
    print("\n未被使用的剧本：", unused or "无")
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "script_coverage.json").write_text(
        json.dumps(rows, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )


def readability() -> None:
    print(
        f"{'剧本':<40}{'编码':<6}{'场次':>5}{'对白':>6}{'说话人':>6}{'噪声行':>6}  首要说话人"
    )
    for path in sorted(SCRIPTS.glob("*.txt")):
        result = parse_script(path)
        speakers: Counter[str] = result["speakers"]  # type: ignore[assignment]
        top = ", ".join(f"{name}×{count}" for name, count in speakers.most_common(3))
        print(
            f"{str(result['file'])[:38]:<40}{str(result['encoding']):<6}"
            f"{result['n_scenes']:>5}{result['n_dialogues']:>6}"
            f"{len(speakers):>6}{result['noise_lines']:>6}  {top}"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="剧本清单与可读性体检")
    parser.add_argument("command", choices=["coverage", "readability"])
    args = parser.parse_args()
    if args.command == "coverage":
        coverage()
    else:
        readability()


if __name__ == "__main__":
    main()
