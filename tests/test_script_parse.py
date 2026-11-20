"""剧本解析测试（合并自 experiments 的三份解析器，见计划 §12.28）。

全部为纯文本/纯函数测试，不依赖真实剧本文件与网络。
"""

from __future__ import annotations

from pathlib import Path

import pytest

from src.data.script_parse import (
    ScriptParseError,
    assign_scripts,
    cast_names_from_record,
    char_bigrams,
    dialogue_counter,
    detect_speaker_line_labels,
    dialogue_speaker,
    find_script,
    is_dialogue,
    is_noise,
    normalize_speaker,
    normalize_text,
    normalize_title,
    parse_script,
    scene_blocks,
    scene_marker,
    script_title_of,
    similarity,
    speaker_roster,
)


def _write(tmp_path: Path, text: str, name: str = "script.txt") -> Path:
    path = tmp_path / name
    path.write_text(text, encoding="utf-8")
    return path


# ---------------------------------------------------------------------------
# 场次标记与噪声
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "line",
    [
        "1 警校 内 日",
        "2、内景 高档餐厅 日",
        "1. 案发别墅 白天",
        "19. 协警宿舍 晚上",
        "33. 街道 黎明",
        "2、居民区，夜，外",
        "1.重庆大厦 内",
        "1-1. 电梯门口 内",
        "1 序",
        "1 海边外，日",
        "1. 百鸟村 午 外景",
        "4.饭厅 夜 内景",
        # 拍摄定稿类：复合内外/日夜标记、未翻译的 INT./EXT.、含空格或超长的地点名
        "1 一组蒙太奇 内/外 日/夜",
        "2 太空/(北京三号地下城)中学教室/中学走廊 内 日出",
        "4 (北京三号地下城)狭窄胡同 A 内 日",
        "18 行星发动机 外 日",
    ],
)
def test_场次标记支持多种写法(line: str):
    assert scene_marker(line) != None  # noqa: E711  （显式强调「非 None」）


def test_场次标记_不吞含句末标点的台词():
    """兜底的场次模式必须只吃「像场次的短行」，不能把台词行当场次行吞掉。"""
    assert (
        scene_marker("64.EXT.上海冰墙/裂谷 1号运载车驾驶室 日 内王磊看了一眼后视镜。")
        is None
    )
    assert scene_marker("1 他说完之后就走了。") is None


def test_普通台词不算场次标记():
    assert scene_marker("唐仁：你想得美") is None
    assert scene_marker("秦风正面对警校考官的提问") is None


@pytest.mark.parametrize(
    "line",
    [
        "扫码关注公众号",
        "《影》免费完整剧本",
        "微信号：jbjddysj",
        "■经典从文字开始-剧本中心",
        "12",
        "【完】",
    ],
)
def test_噪声行被识别(line: str):
    assert is_noise(line)


def test_正常内容不算噪声():
    assert not is_noise("唐仁：你想得美")
    assert not is_noise("1984 年，北京")


def test_对白行识别与动作行区分():
    assert is_dialogue("唐仁：你想得美") is not None
    # 动作行误用冒号：仍算「一行」，但左半不是人名（由 normalize_speaker 决定）
    assert is_dialogue("坤泰拍着桌子，大声：是") is not None
    assert is_dialogue("秦风正面对警校考官的提问") is None


def test_说话人标签去掉括号补充():
    match = is_dialogue("金先生（从容）：你球龄二十年")
    assert match is not None
    assert dialogue_speaker(match) == "金先生"


# ---------------------------------------------------------------------------
# 解析
# ---------------------------------------------------------------------------


SCRIPT = """唐人街探案

编剧：陈思诚

1 警校 内 日

秦风正面对警校考官的提问

男考官：秦风同学，你为什么要报考刑警学院

女考官：这个问题很难回答吗？

2 秦风卧室 内 日

奶奶：一次考不上就考两次，没什么大不了，给你买了机票，去泰国玩一周

说着奶奶把一张照片往秦风身前放

秦风：我去
"""


SPEAKER_LINE_SCRIPT = """电影《测试星球》剧本定稿
[第 1 稿]

1. INT. 帐篷-夜
淡入：
(注释：蒙太奇混剪。)
星空浩瀚，银河璀璨。
刘培强
(有些兴奋的)
快快快……看，是木星……
刘启
爸爸，木星上有只眼睛。
刘培强
那不是眼睛，是木星表面的一个大风暴。
刘启
为什么啊……
刘培强
氢气就是爸爸开的大火箭的燃料。
韩子昂
（走出帐篷）早点睡。
"""


def _speaker_line_text() -> str:
    """把示例扩到「名字独占行占优」的规模（探测器要求 ≥20 行候选）。"""
    block = "刘培强\n台词甲。\n刘启\n台词乙。\n韩子昂\n台词丙。\n"
    return SPEAKER_LINE_SCRIPT + block * 8


def test_探测_说话人独占一行格式():
    labels = detect_speaker_line_labels(_speaker_line_text())
    assert {"刘培强", "刘启", "韩子昂"} <= labels


def test_探测_同行格式剧本不误判():
    text = "1 客厅 内 日\n\n乐起\n\n甲：一句台词\n\n乙：又一句\n\n倒带\n"
    assert detect_speaker_line_labels(text) == set()


def test_探测_同行格式占优时不切换():
    """⛔ 回归：`《西虹市首富》` 有 109 行「画面切回」类短行，曾让探测器误判、
    把 475 行对白解析成 231 行。同行对白行明显占优时不得切换格式。"""
    colon = "".join(f"甲：第{i}句台词\n" for i in range(60))
    cues = "画面切回\n" * 30
    assert detect_speaker_line_labels(colon + cues) == set()


def test_解析_说话人独占一行(tmp_path: Path):
    lines = parse_script(_write(tmp_path, _speaker_line_text()))
    speakers = [line.speaker for line in lines]
    assert speakers[0] == "刘培强"
    # 括号行（动作提示）被跳过，不污染台词
    assert all("有些兴奋的" not in line.text for line in lines)
    assert any(
        line.speaker == "刘启" and "木星上有只眼睛" in line.text for line in lines
    )
    assert any(line.speaker == "韩子昂" and "早点睡" in line.text for line in lines)
    # 场次与会出现在结果里
    assert {line.scene_id for line in lines} <= {1, None}


def test_解析_说话人独占行_句末标点后另起一句(tmp_path: Path):
    lines = parse_script(
        _write(
            tmp_path,
            _speaker_line_text().replace(
                "刘启\n爸爸，木星上有只眼睛。\n",
                "刘启\n爸爸，木星上有只眼睛。\n下一句新的台词。\n",
            ),
        )
    )
    texts = [line.text for line in lines if line.speaker == "刘启"]
    assert "爸爸，木星上有只眼睛。" in texts
    assert "下一句新的台词。" in texts  # 未与上一句粘连


def test_解析_同行格式仍走原路径(tmp_path: Path):
    lines = parse_script(_write(tmp_path, SCRIPT))
    assert [line.speaker for line in lines] == ["男考官", "女考官", "奶奶", "秦风"]


def test_解析_行首动作前缀不丢台词(tmp_path: Path):
    """⛔ 回归：`（回到病房）唐仁：台词` 曾因「左半以括号开头」被整行丢弃（丢 8 行真台词）。"""
    text = "1 病房 内 日\n\n（回到病房）唐仁：我知道凶手是谁了。\n"
    lines = parse_script(_write(tmp_path, text))
    assert len(lines) == 1
    assert lines[0].speaker == "唐仁"
    assert lines[0].text == "我知道凶手是谁了。"


def test_解析_台词内动作前缀与残留冒号(tmp_path: Path):
    text = "1 教室 内 日\n\n同学 D：（东北口音）：冲动。\n\n女粉丝：：我该回家了。\n"
    lines = parse_script(_write(tmp_path, text))
    assert [line.text for line in lines] == ["冲动。", "我该回家了。"]


def test_解析_无说话人的注释行保留为对白(tmp_path: Path):
    """`（OS）：注意，车内还有人质` —— 行首括号内是注释，说话人未知，但**文本仍要保留**供对齐。"""
    text = "1 车内 内 夜\n\n（OS）：注意，车内还有两名人质。\n"
    lines = parse_script(_write(tmp_path, text))
    assert len(lines) == 1
    assert lines[0].speaker == ""
    assert "人质" in lines[0].text
    assert speaker_roster(lines) == []  # 空说话人不进名册


def test_解析_整行括号的舞台提示被丢弃(tmp_path: Path):
    text = "1 卧室 内 夜\n\n夏洛OS：（吉他弹唱《星晴》）\n\n夏洛：你好。\n"
    lines = parse_script(_write(tmp_path, text))
    assert [line.text for line in lines] == ["你好。"]


def test_解析出场次说话人与序号(tmp_path: Path):
    lines = parse_script(_write(tmp_path, SCRIPT))
    assert [line.speaker for line in lines] == ["男考官", "女考官", "奶奶", "秦风"]
    assert [line.scene_id for line in lines] == [1, 1, 2, 2]
    assert [line.index for line in lines] == [0, 1, 2, 3]
    assert lines[0].scene_header == "1 警校 内 日"
    assert lines[3].text == "我去"


def test_折行拼接开关(tmp_path: Path):
    wrapped = "1 客厅 内 日\n\n甲：这是一句被折行的台词\n它还有下半句\n\n乙：好的\n"
    joined = parse_script(_write(tmp_path, wrapped))
    assert joined[0].text == "这是一句被折行的台词它还有下半句"
    raw = parse_script(_write(tmp_path, wrapped), join_wrapped=False)
    assert raw[0].text == "这是一句被折行的台词"


def test_句末标点后不再拼接后续动作行(tmp_path: Path):
    text = "1 客厅 内 日\n\n甲：我明白了。\n他转身走开\n"
    lines = parse_script(_write(tmp_path, text))
    assert lines[0].text == "我明白了。"


def test_场次之前的对白场次为空(tmp_path: Path):
    lines = parse_script(
        _write(tmp_path, "甲：无场次的台词\n\n1 客厅 内 日\n\n乙：有场次\n")
    )
    assert lines[0].scene_id is None
    assert lines[1].scene_id == 1


def test_噪声行被过滤(tmp_path: Path):
    text = "扫码关注公众号\n1 客厅 内 日\n■经典从文字开始\n12\n甲：台词\n"
    lines = parse_script(_write(tmp_path, text))
    assert len(lines) == 1 and lines[0].text == "台词"


def test_文件缺失报错(tmp_path: Path):
    with pytest.raises(ScriptParseError, match="不存在"):
        parse_script(tmp_path / "nope.txt")


def test_无可解析对白报错(tmp_path: Path):
    with pytest.raises(ScriptParseError, match="未解析出"):
        parse_script(_write(tmp_path, "1 客厅 内 日\n\n只有动作描述\n"))


def test_场景原文块保留动作描述(tmp_path: Path):
    blocks, headers = scene_blocks(_write(tmp_path, SCRIPT))
    assert headers[1] == "1 警校 内 日"
    assert "秦风正面对警校考官的提问" in blocks[1]
    assert "奶奶" in blocks[2]


# ---------------------------------------------------------------------------
# 相似度与归一化
# ---------------------------------------------------------------------------


def test_相似度完全一致与包含():
    assert similarity("我最恨骗子。", "我最恨骗子") == pytest.approx(1.0)
    assert similarity("两个人的对白", "两个人的对白后面还有一句") >= 0.9
    assert similarity("我最恨骗子", "今天天气不错") < 0.2


def test_相似度对少量错字宽容():
    assert similarity("你实在是太low了", "你实在是太 low 了") > 0.9


def test_二元组与文本归一化():
    assert char_bigrams("abc") == {"ab", "bc"}
    assert char_bigrams("a") == {"a"}
    assert normalize_text("你好，世界！") == "你好世界"


def test_说话人归一化():
    roster = ["秦风", "思诺", "北哥"]
    assert normalize_speaker("秦风好奇的问", roster) == "秦风"
    assert normalize_speaker("思诺笑着", roster) == "思诺"
    assert normalize_speaker("秦风", roster) == "秦风"
    # 不在名册里 → 原样返回（由调用方决定是否丢弃）
    assert normalize_speaker("主治医生", roster) == "主治医生"


def test_说话人归一化_动作后缀标签仍归一():
    """⛔ 回归：名册里同时存在 `思诺` 与 `思诺笑着` 时，必须归到 `思诺`。

    2026-09-18 因「先做精确匹配短路」导致 `思诺笑着` 原样返回，
    `0015` 角色准确率 95% → 88%。
    """
    roster = ["思诺笑着", "秦风好奇的问", "思诺", "秦风"]
    assert normalize_speaker("思诺笑着", roster) == "思诺"
    assert normalize_speaker("秦风好奇的问", roster) == "秦风"


def test_说话人归一化_去除名字内部空格():
    """中文剧本为排版对齐会把名字拆开写（`郑 微`），需与卡司表的 `郑微` 对上。"""
    roster = ["郑微", "刘云", "三哥"]
    assert normalize_speaker("郑 微", roster) == "郑微"
    assert normalize_speaker("三 哥", roster) == "三哥"


def test_名册_名字内部空格被归一(tmp_path: Path):
    text = "1 客厅 内 日\n\n郑 微：一\n\n郑 微：二\n"
    lines = parse_script(_write(tmp_path, text))
    assert speaker_roster(lines) == ["郑微"]


def test_名册规则(tmp_path: Path):
    text = (
        "1 客厅 内 日\n\n"
        "李：一\n\n李：二\n\n张：三\n\n"
        "某：孤立的单字\n\n"
        "非常非常长的说话人标签：四\n"
    )
    lines = parse_script(_write(tmp_path, text))
    roster = speaker_roster(lines)
    assert "李" in roster  # 出现 2 次以上
    assert "张" not in roster  # 只出现 1 次
    assert "某" not in roster


def test_对白计数(tmp_path: Path):
    text = "1 客厅 内 日\n\n甲：一\n\n乙：二\n\n甲：三\n"
    lines = parse_script(_write(tmp_path, text))
    assert dialogue_counter(lines) == {"甲": 2, "乙": 1}


# ---------------------------------------------------------------------------
# 卡司与标题匹配
# ---------------------------------------------------------------------------


def test_卡司两种顺序都取():
    record = {"cast": ["黄沧海（黄才伦）", "王宝强（唐仁）", "佟丽娅", "李"]}
    names = cast_names_from_record(record)
    assert {"黄沧海", "黄才伦", "王宝强", "唐仁", "佟丽娅"} <= set(names)
    assert "李" not in names  # 单字被长度门槛过滤


def test_作品名提取():
    assert script_title_of("电影《唐人街探案》（2015）") == "唐人街探案"
    assert script_title_of("西虹市首富 (2018)") == "西虹市首富"


def test_标题归一化():
    assert normalize_title("《西虹市首富》完整剧本丨剧本中心.txt") == "西虹市首富"
    assert normalize_title("片名：《重庆森林》.txt") == "重庆森林"


def test_剧本匹配_精确优先于包含(tmp_path: Path):
    for name in ("唐人街探案.txt", "《唐人街探案2》完整剧本丨剧本中心.txt"):
        _write(tmp_path, "1 客厅 内 日\n\n甲：台词\n", name)
    path, how = find_script(tmp_path, "电影《唐人街探案》（2015）")
    assert path is not None and path.name == "唐人街探案.txt" and how == "exact"
    path2, how2 = find_script(tmp_path, "电影《唐人街探案2》（2018）")
    assert path2 is not None and how2 == "exact" and "2" in path2.name


def test_剧本匹配_规避字写法(tmp_path: Path):
    _write(
        tmp_path, "1 客厅 内 日\n\n甲：台词\n", "《我不是Y神》完整剧本丨剧本中心.txt"
    )
    path, how = find_script(tmp_path, "电影《我不是药神》（2018）")
    assert path is not None and how == "fuzzy"


def test_剧本匹配_找不到(tmp_path: Path):
    _write(tmp_path, "1 客厅 内 日\n\n甲：台词\n", "别的片子.txt")
    path, how = find_script(tmp_path, "电影《银河补习班》(2019)")
    assert path is None and how == "none"


def test_全局分配_精确优先于同名短名(tmp_path: Path):
    """⛔ 回归：`致青春.txt`（其实是电影版）曾被「包含匹配」分给电视剧家族。

    家族里同时有 电视剧《致青春》 与 电影《致我们终将逝去的青春》，
    剧本文件名是短名 `致青春.txt` → 按标题会精确命中电视剧家族。
    全局分配 + 人工覆盖表（`script_overrides.json`）修正这类同名不同版本。
    """
    _write(
        tmp_path,
        "1 室外 郊外 夜晚\n\n郑微：台词一\n\n陈孝正：台词二\n",
        "致我们终将逝去的青春.txt",
    )
    families = {
        "tv": "电视剧《致青春》（2016年剧版）",
        "film": "电影《致我们终将逝去的青春》（2013，赵薇）",
    }
    assigned = assign_scripts(families, tmp_path)
    assert assigned["film"][1] == "exact"
    assert "tv" not in assigned  # 同一个剧本不能既给电视剧又给电影


def test_全局分配_人工覆盖优先(tmp_path: Path):
    _write(tmp_path, "1 室外 郊外 夜晚\n\n郑微：台词一\n", "致青春.txt")
    families = {
        "tv": "电视剧《致青春》（2016年剧版）",
        "film": "电影《致我们终将逝去的青春》（2013，赵薇）",
    }
    assigned = assign_scripts(families, tmp_path, overrides={"film": "致青春.txt"})
    assert assigned["film"][1] == "override"
    assert assigned["film"][0].name == "致青春.txt"
    assert "tv" not in assigned


def test_全局分配_一个剧本只给一个家族(tmp_path: Path):
    _write(tmp_path, "1 客厅 内 日\n\n甲：台词\n", "同名片.txt")
    families = {"f1": "电影《同名片》(2000)", "f2": "电影《同名片》(2001)"}
    assigned = assign_scripts(families, tmp_path)
    assert len(assigned) == 1
