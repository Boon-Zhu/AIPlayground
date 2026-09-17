"""剧本解析测试（合并自 experiments 的三份解析器，见计划 §12.28）。

全部为纯文本/纯函数测试，不依赖真实剧本文件与网络。
"""

from __future__ import annotations

from pathlib import Path

import pytest

from src.data.script_parse import (
    ScriptParseError,
    cast_names_from_record,
    char_bigrams,
    dialogue_counter,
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
        "2、居民区，夜，外",
        "1.重庆大厦 内",
        "1-1. 电梯门口 内",
        "1 序",
    ],
)
def test_场次标记支持多种写法(line: str):
    assert scene_marker(line) != None  # noqa: E711  （显式强调「非 None」）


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
