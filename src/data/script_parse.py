"""剧本解析：把第三方整理的中文影视剧本切成「场次 + 对白行」。

为什么单独成模块（计划 §12.26/§12.27）：`scripts/experiments/` 下曾有**三份**各自实现的
剧本解析（`script_inventory` / `script_match` / `script_pipeline`），格式处理互不一致——
场次标记只认一种写法、折行台词只在一处拼接。本模块把它们合并为**唯一权威实现**，
供剧本对齐、情节概述与（后续）字幕类资料复用。

第三方剧本的三类现实问题（都已处理）：

1. **场次标记写法不统一**：`1 警校 内 日` / `2、内景 高档餐厅 日` / `1. 案发别墅 白天` /
   `1-1. 电梯门口 内` / `1 序` —— 见 :data:`SCENE_PATTERNS`。
2. **台词按屏宽折行**（「剧本中心」那批）：只取首行会截断台词，
   实测拼接续行后匹配率 67% → 76%（计划 §12.25）。见 :func:`parse_script` 的 ``join_wrapped``。
3. **站点样板噪声**：公众号广告、页码、`■`/`△` 标记 —— 见 :data:`NOISE_PATTERNS`。

术语（GLOSSARY.md）：**当前台词**、**对话上下文**、**角色概述**；本模块只处理剧本侧文本，
不涉及 LLM 调用。

Usage:
    from src.data.script_parse import parse_script, find_script
"""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

# ---------------------------------------------------------------------------
# 常量
# ---------------------------------------------------------------------------

#: 第三方站点的样板噪声行（公众号广告、页码、分隔标记、联系方式）
NOISE_PATTERNS: tuple[str, ...] = (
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

#: 场次标记的多种写法（按优先级尝试）
SCENE_PATTERNS: tuple[re.Pattern[str], ...] = (
    # 1 警校 内 日
    re.compile(r"^\s*(\d+)\s+(\S{1,12})\s+(内|外)\s*(日|夜|晨|黄昏|凌晨)?\s*$"),
    # 2、内景 高档餐厅 日 / 1. 案发别墅 白天 / 2、居民区，夜，外 / 1.重庆大厦 内
    re.compile(
        r"^\s*(\d+)[\.、]\s*(?:内景|外景)?\s*([^，,]{1,14}?)\s*[，,]?\s*"
        r"(内景|外景|内|外|日|夜|白天|晚上|黎明|凌晨|黄昏|傍晚|晨)\s*[，,]?\s*"
        r"(内景|外景|内|外|日|夜|白天)?\s*$"
    ),
    # 1 海边外，日 / 1. 百鸟村 午 外景 / 4.饭厅 夜 内景
    # （地点紧邻「内/外景」，时间在中间或末尾；`午`/`晨` 等也要认）
    re.compile(
        r"^\s*(\d+)[\.、]?\s*(\S{1,14}?)\s*(?:内景|外景)\s*$|"
        r"^\s*(\d+)[\.、]?\s*(\S{1,14})(?:内|外)[，,]?\s*"
        r"(日|夜|午|晨|凌晨|白天|傍晚|黄昏)\s*$|"
        r"^\s*(\d+)[\.、]?\s*(\S{1,14}?)\s+"
        r"(日|夜|午|晨|凌晨|白天|傍晚|黄昏)\s+(内景|外景)\s*$"
    ),
    # 1-1. 电梯门口 内（子场次）
    re.compile(r"^\s*\d+-\d+[\.、]\s*(\S{1,14})\s*(内|外|日|夜)?\s*$"),
    # 1 序 / 3 尾声
    re.compile(r"^\s*\d+\s+(序|尾声|片头|片尾|字幕)\s*$"),
    # 通用兜底（拍摄定稿常见）：`编号[.．、] 地点 内/外 日/夜`
    # 地点可能很长、含空格/括号/斜杠；内外与日夜可能是复合标记（`内/外`、`日/夜`）
    # 或未翻译的 `INT./EXT.`。放在最后，只在前面几套模式都不匹配时才生效。
    re.compile(
        r"^\s*(\d+[A-Za-z]?)[\.．、]?\s*(.+?)\s+"
        r"(内/外|外/内|内|外|INT\./EXT\.|EXT\./INT\.|INT\.|EXT\.)\s*"
        r"(日/夜|日夜|日|夜|日出|黄昏|清晨|傍晚|凌晨|白天|晨|午|昏)?\s*$"
    ),
)

SCENE_INDEX = re.compile(r"^\s*(\d+)")
#: 「左半 + 冒号 + 右半」的行。左半允许含空格（`牌友 A：…` 这类合法说话人）。
DIALOGUE = re.compile(r"^\s*([^：:]{1,10})[：:]\s*(.+)$")
#: 说话人里不该出现的动作词（避免把「金先生看了看桌上的菜：…」当成对白）
SPEAKER_VERB_HINT = re.compile(r"[的了着过看说走把在问道喊笑哭站坐想起]")
#: 剧本站头/片尾的署名标签（它们形如对白但不是角色，出现在首场之前）
CREDIT_LABELS = (
    "编剧",
    "导演",
    "主演",
    "出品",
    "翻译",
    "片名",
    "剧本",
    "校对",
    "责编",
    "制作",
)
#: 「说话人独占一行」格式里的角色名行（如《流浪地球》定稿：`刘培强` 单独一行）
NAME_LINE = re.compile(r"^[\u4e00-\u9fa5·]{2,4}$")
#: 同一格式里的**非角色**短行（舞台提示），不能当成说话人
SPEAKER_LINE_STOPWORDS = frozenset(
    {
        "乐起",
        "倒带",
        "出片名",
        "片名",
        "字幕",
        "闪回",
        "切至",
        "淡入",
        "淡出",
        "画外音",
        "旁白",
        "结尾",
        "开场",
        "定格",
        "闪白",
        "画面切回",
        "切回",
        "镜头",
        "特写",
        "远景",
    }
)
CLEAN_FOR_MATCH = re.compile(r"[\s，。？！、,.?!;；:：“”\"'（）()~—\-【】…《》]+")
PARENTHETICAL = re.compile(r"[（(][^）)]*[）)]")
PARENTHETICAL_LEADING = re.compile(r"^[（(][^）)]*[）)]\s*")


class ScriptParseError(Exception):
    """剧本文件不可用（缺失、空、无可解析场次/对白）。"""


@dataclass(frozen=True)
class ScriptLine:
    """剧本里的一行对白（已带说话人与所属场次）。"""

    index: int
    scene_id: int | None
    scene_header: str
    speaker: str
    text: str

    @property
    def normalized(self) -> str:
        """去掉标点与空白的文本，用于跨 ASR/剧本比对。"""
        return normalize_text(self.text)


# ---------------------------------------------------------------------------
# 文本工具
# ---------------------------------------------------------------------------


def normalize_text(text: str) -> str:
    """去掉标点与空白，便于跨 ASR/剧本比对。"""
    return CLEAN_FOR_MATCH.sub("", text)


def char_bigrams(text: str) -> set[str]:
    """字符二元组集合（单字文本退化为单字）。"""
    if len(text) < 2:
        return {text} if text else set()
    return {text[index : index + 2] for index in range(len(text) - 1)}


def similarity(transcript: str, script_text: str) -> float:
    """台词相似度：字符二元组 Dice 为主，短句包含关系作为补充。

    Dice 对 ASR 少量错字比编辑距离宽容；包含关系用于处理「剧本把两句并成一行」
    或「台词被折行截断」的情况。
    """
    left, right = normalize_text(transcript), normalize_text(script_text)
    grams_left, grams_right = char_bigrams(left), char_bigrams(right)
    if not grams_left or not grams_right:
        return 0.0
    dice = 2 * len(grams_left & grams_right) / (len(grams_left) + len(grams_right))
    short, long = (left, right) if len(left) <= len(right) else (right, left)
    contained = 1.0 if len(short) >= 4 and short in long else 0.0
    return max(dice, 0.92 * contained)


def is_noise(line: str) -> bool:
    """是否为站点样板噪声行。"""
    return any(re.search(pattern, line) for pattern in NOISE_PATTERNS)


def detect_speaker_line_labels(text: str, *, min_count: int = 3) -> set[str]:
    """识别「说话人独占一行」格式（如《流浪地球》剧本定稿）里的角色名集合。

    这种格式（业内常见的拍摄稿）把说话人单独写一行，台词在下一行，
    中间还可能夹 `（动作提示）`。它与 `角色：台词` 同行格式**互斥**，
    因此先做整体探测、再决定用哪套解析规则：

    - 候选 = 2–4 个汉字、独占一行、且不是舞台提示词（乐起/倒带/淡入…）；
    - 需**重复出现 ≥ ``min_count`` 次**（角色名会反复出现，孤立的短行多半是提示）；
    - 且至少 2 个候选、候选行合计 ≥ 20 行，才认定整篇是这种格式
      （避免在 `角色：台词` 剧本里误判，那些剧本的短行多为「乐起」类提示）；
    - **且 `角色：台词` 行数不占优**：同行的对白行若已明显多于「名字独占行」，
      说明这篇是同行格式（真实事故：`《西虹市首富》` 里有 109 行「画面切回」类提示，
      曾让探测器误判、把 475 行对白解析成 231 行）。
    """
    counts: Counter[str] = Counter()
    colon_dialogues = 0
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line or is_noise(line) or scene_marker(line) is not None:
            continue
        if is_dialogue(line) is not None:
            colon_dialogues += 1
            continue
        if NAME_LINE.match(line) and line not in SPEAKER_LINE_STOPWORDS:
            counts[line] += 1
    labels = {name for name, count in counts.items() if count >= min_count}
    name_lines = sum(counts[name] for name in labels)
    if len(labels) >= 2 and name_lines >= 20 and colon_dialogues * 2 < name_lines:
        return labels
    return set()


def scene_marker(line: str) -> str | None:
    """若该行是场次标记则返回原行，否则 ``None``。"""
    for pattern in SCENE_PATTERNS:
        if pattern.match(line):
            return line
    return None


def is_dialogue(line: str) -> re.Match[str] | None:
    """若该行是带说话人的对白则返回匹配对象。

    注意：左半含动作词的行（如「唐仁对着秦风说：…」）**仍然算一行台词**，
    只是说话人置空——把整行丢掉会让它被折行逻辑粘到上一句，稀释上一句的文本，
    实测会显著降低与 ASR 台词的相似度（`0015` 匹配数 29 → 26）。
    """
    match = DIALOGUE.match(line)
    if not match:
        return None
    if dialogue_speaker(match) in CREDIT_LABELS:
        return None  # 「编剧：陈思诚」这类署名不是对白
    return match


def dialogue_speaker(match: re.Match[str]) -> str:
    """从对白匹配里取说话人标签（先剥行首括号，再去括号补充说明）。

    刻意**不**在这里按动作词丢弃：`思诺笑着`、`唐仁对着秦风说` 这类标签的动作部分
    由 :func:`normalize_speaker` 按名册做前缀归一来处理；提前丢弃会连合法标签
    （`思诺笑着` → 思诺）一起丢掉，实测会让簇命名少一票、整簇丢名。

    三种左半要分清（真实剧本里都出现过）：

    - `唐仁：…` → 说话人 `唐仁`；
    - `（回到病房）唐仁：…` → **剥掉行首括号**后仍是 `唐仁`（不能整行丢掉，会丢真台词）；
    - `（OS）：…` / `（整理者/来源：…）` → 行首括号内就是注释，剥完为空 →
      返回空串（该行**仍保留**为「无说话人」的对白，供对齐使用，但不参与角色命名）。
    """
    left = match.group(1).strip()
    if left.startswith(("（", "(")):
        if "）" not in left and ")" not in left:
            return ""  # 括号没闭合：整段左半都是注释
        left = PARENTHETICAL_LEADING.sub("", left).strip()
    return PARENTHETICAL.sub("", left).strip()


# ---------------------------------------------------------------------------
# 剧本解析
# ---------------------------------------------------------------------------


def parse_script(path: Path, *, join_wrapped: bool = True) -> list[ScriptLine]:
    """把剧本解析成按顺序排列的对白行，每行带说话人与场次。

    Args:
        path: 剧本文件（UTF-8）。
        join_wrapped: 是否把折行的台词续行拼接回上一句。判定条件是「下一行既不是场次、
            也不是新对白，且当前台词未以句末标点收尾」。

    Raises:
        ScriptParseError: 文件不存在或未解析出任何对白行。
    """
    if not path.is_file():
        raise ScriptParseError(f"剧本文件不存在: {path}")
    text = path.read_text(encoding="utf-8")
    speaker_labels = detect_speaker_line_labels(text)
    if speaker_labels:
        lines = _parse_speaker_line_script(
            text, speaker_labels, join_wrapped=join_wrapped
        )
        if lines:
            return lines
    return _parse_colon_script(text, join_wrapped=join_wrapped)


def _parse_colon_script(text: str, *, join_wrapped: bool) -> list[ScriptLine]:
    """解析 ``角色：台词`` 同行格式（绝大多数第三方整理剧本）。"""
    lines: list[ScriptLine] = []
    scene_id: int | None = None
    header = ""
    pending: dict[str, object] | None = None

    def flush() -> None:
        nonlocal pending
        if pending is not None:
            lines.append(
                ScriptLine(
                    index=len(lines),
                    scene_id=pending["scene_id"]
                    if isinstance(pending["scene_id"], int)
                    else None,
                    scene_header=str(pending["scene_header"]),
                    speaker=str(pending["speaker"]),
                    text=str(pending["text"]),
                )
            )
            pending = None

    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line or is_noise(line):
            continue
        if scene_marker(line) is not None:
            flush()
            found = SCENE_INDEX.match(line)
            if found:
                scene_id = int(found.group(1))
                header = line
            continue
        match = is_dialogue(line)
        if match:
            flush()
            # 台词里的**行内动作前缀**（`（翻看病历）等护士通知`）剥掉：
            # ASR 台词里不会有这些括号内容，留着会拉低相似度。
            body = re.sub(r"^[（(][^）)]*[）)]\s*", "", match.group(2).strip())
            # 剥完可能残留一个冒号（`同学 D：（东北口音）：冲动。` / 剧本手误 `女粉丝：：…`）
            body = re.sub(r"^[：:]\s*", "", body)
            if not body:
                continue
            pending = {
                "scene_id": scene_id,
                "scene_header": header,
                "speaker": dialogue_speaker(match),
                "text": body,
            }
            continue
        if join_wrapped and pending is not None:
            current = str(pending["text"])
            if not current.endswith(("。", "！", "？", "…", "，", "；", "：", "!")):
                pending["text"] = f"{current}{line}"
    flush()

    if not lines:
        raise ScriptParseError("未解析出任何对白行（格式不支持？）")
    return lines


def _parse_speaker_line_script(
    text: str, labels: set[str], *, join_wrapped: bool
) -> list[ScriptLine]:
    """解析「说话人独占一行」格式（如《流浪地球》剧本定稿）。

    规则：角色名行开新的一句；纯括号行（`（有些兴奋的）`）与以括号开头的注释行跳过；
    其余行作为台词，并按与同行格式相同的折行规则拼接续行；上一句已收尾时另起一句
    （仍归当前说话人），以保留粒度便于与单句台词对齐。
    """
    lines: list[ScriptLine] = []
    scene_id: int | None = None
    header = ""
    pending: dict[str, object] | None = None
    current_speaker = ""

    def flush() -> None:
        nonlocal pending
        if pending is not None:
            lines.append(
                ScriptLine(
                    index=len(lines),
                    scene_id=(
                        pending["scene_id"]
                        if isinstance(pending["scene_id"], int)
                        else None
                    ),
                    scene_header=str(pending["scene_header"]),
                    speaker=str(pending["speaker"]),
                    text=str(pending["text"]),
                )
            )
            pending = None

    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line or is_noise(line):
            continue
        if scene_marker(line) is not None:
            flush()
            found = SCENE_INDEX.match(line)
            if found:
                scene_id = int(found.group(1))
                header = line
            continue
        if line in labels:
            flush()
            current_speaker = line
            pending = {
                "scene_id": scene_id,
                "scene_header": header,
                "speaker": line,
                "text": "",
            }
            continue
        # 行内动作前缀（`（走出帐篷）早点睡。`）只剥前缀、保留台词；
        # 整行都是提示（`（有些兴奋的）`）才跳过——否则会连台词一起丢掉。
        stripped = re.sub(r"^[（(][^）)]*[）)]\s*", "", line)
        if not stripped or stripped.startswith(("：", ":")):
            continue
        line = stripped
        if pending is None:
            continue  # 首个角色名之前的内容（引子、场景描述）
        current = str(pending["text"])
        if not current:
            pending["text"] = line
        elif join_wrapped and not current.endswith(
            ("。", "！", "？", "…", "，", "；", "：", "!")
        ):
            pending["text"] = f"{current}{line}"
        else:
            flush()
            pending = {
                "scene_id": scene_id,
                "scene_header": header,
                "speaker": current_speaker,
                "text": line,
            }
    flush()
    return lines


def scene_blocks(path: Path) -> tuple[dict[int, str], dict[int, str]]:
    """按场次切出**剧本原文块**（含动作/场景描述），返回 ``(原文, 场次标题)``。

    情节概述需要动作描述（「谁走进来、拿了什么、谁倒下」），只看对白行会丢掉一半剧情，
    因此这里保留原始行（只过滤站点噪声）。
    """
    blocks: dict[int, list[str]] = {}
    headers: dict[int, str] = {}
    current: int | None = None
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or is_noise(line):
            continue
        if scene_marker(line) is not None:
            found = SCENE_INDEX.match(line)
            if found:
                current = int(found.group(1))
                headers[current] = line
                blocks.setdefault(current, [])
            continue
        if current is not None:
            blocks[current].append(line)
    return {key: "\n".join(value) for key, value in blocks.items()}, headers


# ---------------------------------------------------------------------------
# 说话人与标题
# ---------------------------------------------------------------------------


def speaker_roster(
    lines: list[ScriptLine], *, min_count_for_single_char: int = 2
) -> list[str]:
    """剧本里出现过的干净说话人标签（按长度降序，长的优先匹配）。

    卡司表常不全（如 `0015` 缺北哥/思诺），剧本自身的说话人名册是必要的补充。
    单字标签只在**重复出现 ≥ ``min_count_for_single_char`` 次**时才算名字
    （`李` 是角色名，而孤立的单字左半多半是排版噪声）。
    名册里的标签一律**归一化**（去空格/标点）：中文剧本为排版对齐常把名字拆开写
    （`郑 微`），归一后才能与卡司表的 `郑微` 对上。
    """
    counts = Counter(
        normalize_text(line.speaker) for line in lines if normalize_text(line.speaker)
    )
    names = {
        label
        for label, count in counts.items()
        if 2 <= len(label) <= 4
        or (len(label) == 1 and count >= min_count_for_single_char)
    }
    return sorted(names, key=lambda name: (-len(name), name))


def cast_names_from_record(record: Mapping[str, object]) -> list[str]:
    """取家族分类记录里卡司条的**全部人名**（括号两侧都要）。

    卡司顺序不统一：`0015` 是 `演员（角色）`（`王宝强（唐仁）`），
    其它家族多为 `角色（演员）`（`黄沧海（黄才伦）`），所以两侧都收。
    """
    names: list[str] = []
    cast = record.get("cast")
    for item in cast if isinstance(cast, (list, tuple)) else []:
        text = str(item)
        match = re.match(r"^\s*([^（(]+)[（(]([^）)]+)[）)]\s*$", text)
        if match:
            names.extend(
                [normalize_text(match.group(1)), normalize_text(match.group(2))]
            )
        else:
            names.append(normalize_text(text))
    return sorted({name for name in names if len(name) >= 2}, key=len, reverse=True)


def normalize_speaker(label: str, roster: list[str]) -> str:
    """把剧本说话人标签归一成角色名。

    剧本常把动作写进标签（`秦风好奇的问`、`思诺笑着`、`北哥托着蛋糕`），
    不归一的话同一个人的标注会碎成多个身份。做**最长前缀匹配**（排除自身）。
    ``roster`` 中的名字应已归一化（见 :func:`speaker_roster`）。
    """
    cleaned = normalize_text(label)
    # 先做**真前缀**匹配（roster 已按长度降序）：`思诺笑着` → 思诺。
    # 注意顺序：不能先做「精确匹配」短路，否则 `思诺笑着` 会原样返回、同级标签
    # 碎成多个身份（2026-09-18 实测：`0015` 角色准确率 95% → 88%）。
    for name in roster:
        if len(name) >= 2 and cleaned != name and cleaned.startswith(name):
            return name
    if cleaned in roster:
        return cleaned
    return label.strip()


def script_title_of(source: str) -> str:
    """从家族来源字符串里取作品名（优先书名号内最长项）。"""
    found = re.findall(r"《([^》]+)》", source)
    if found:
        return max(found, key=len)
    return PARENTHETICAL.sub("", source).strip()


def normalize_title(name: str) -> str:
    """剧本标题归一化：去书名号/站点后缀/空格，并去括号补充说明。"""
    text = re.sub(r"^片名[：:]", "", name)
    text = re.sub(r"\.txt$", "", text)
    text = text.replace("《", "").replace("》", "")
    text = re.sub(r"完整剧本丨剧本中心|免费完整剧本|中文剧本|剧本$", "", text)
    text = PARENTHETICAL.sub("", text)
    return re.sub(r"[\s\.]", "", text).removesuffix("txt")


def find_script(script_dir: Path, source: str) -> tuple[Path | None, str]:
    """在 ``script_dir`` 里按作品名找剧本，返回 ``(路径, 匹配方式)``。

    匹配顺序：精确 → 最长包含 → **等长且仅 1 字差异**（第三方站点会用
    「Y」替换「药」这类字规避审核，如 `《我不是Y神》`）。
    """
    target = normalize_title(script_title_of(source))
    candidates: list[tuple[str, Path]] = []
    for path in sorted(script_dir.glob("*.txt")):
        candidates.append((normalize_title(path.name.removesuffix(".txt")), path))

    for title, path in candidates:
        if title == target:
            return path, "exact"
    partial = [
        (title, path)
        for title, path in candidates
        if title and (title in target or target in title)
    ]
    if partial:
        partial.sort(key=lambda item: -len(item[0]))
        return partial[0][1], "partial"
    for title, path in candidates:
        if (
            len(title) == len(target)
            and sum(left != right for left, right in zip(title, target, strict=False))
            <= 1
        ):
            return path, "fuzzy"
    return None, "none"


def assign_scripts(
    families: dict[str, str],
    script_dir: Path,
    *,
    overrides: dict[str, str] | None = None,
) -> dict[str, tuple[Path, str]]:
    """把剧本**全局**分配给家族，返回 ``{family: (路径, 匹配方式)}``。

    为什么不能逐个家族贪心：`电视剧《致青春》`（2016）与
    `电影《致我们终将逝去的青春》`（2013）共用同一个原著名，
    `致青春.txt`（其实是**电影**剧本，导演赵薇）会被「包含匹配」先分给电视剧家族，
    导致电影家族反而拿不到剧本（实测电视剧对齐率 11%、电影 95%）。

    规则：候选按 **精确 > 最长包含 > 1 字差异** 排序，贪心分配；
    **一个剧本只给一个家族、一个家族只要一个剧本**。

    ``overrides``（``{family: 剧本文件名}``）优先于自动匹配
    —— 用于修正「同名不同版本」这类靠标题无法判断的情况
    （真实案例：`致青春.txt` 其实是**电影**版剧本，而家族里同时有
    电视剧《致青春》（0013）与电影《致我们终将逝去的青春》（0060））。
    """
    inventory: list[tuple[str, Path]] = []
    for path in sorted(script_dir.glob("*.txt")):
        inventory.append((normalize_title(path.name.removesuffix(".txt")), path))

    candidates: list[tuple[int, int, str, Path, str]] = []
    for family, source in sorted(families.items()):
        target = normalize_title(script_title_of(source))
        for title, path in inventory:
            if not title or not target:
                continue
            if title == target:
                candidates.append((2, len(title), family, path, "exact"))
            elif title in target or target in title:
                candidates.append(
                    (1, min(len(title), len(target)), family, path, "partial")
                )
            elif (
                len(title) == len(target)
                and sum(
                    left != right for left, right in zip(title, target, strict=False)
                )
                <= 1
            ):
                candidates.append((0, len(title), family, path, "fuzzy"))

    assigned: dict[str, tuple[Path, str]] = {}
    used_paths: set[Path] = set()
    for family, file_name in (overrides or {}).items():
        path = script_dir / file_name
        if path.is_file():
            assigned[family] = (path, "override")
            used_paths.add(path)
    for tier, score, family, path, how in sorted(
        candidates, key=lambda item: (-item[0], -item[1], item[2], str(item[3]))
    ):
        if family in assigned or path in used_paths:
            continue
        assigned[family] = (path, how)
        used_paths.add(path)
    return assigned


def dialogue_counter(lines: list[ScriptLine]) -> Counter[str]:
    """每行对白按说话人计数（用于剧本体检）。"""
    return Counter(line.speaker for line in lines)
