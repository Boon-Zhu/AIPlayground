"""网页端 AI 产物回收测试（纯离线：临时目录造片段与产物 JSON）。"""

from __future__ import annotations

import json
from pathlib import Path
from unittest import mock

import pytest

from src.data import web_ai_ingest as wi


def _make_clip(raw_root: Path, clip_id: str, line: str) -> None:
    folder = raw_root / clip_id
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "transcript.txt").write_text(line, encoding="utf-8")


def _write_record(
    web_dir: Path,
    family: str,
    clip_id: str,
    *,
    name: str,
    emotion: str = "平静而坚定",
    traits: list[str] | None = None,
    status: str = "ok",
    current_line: str | None = None,
) -> None:
    folder = web_dir / family
    folder.mkdir(parents=True, exist_ok=True)
    overview: dict[str, object] = {"name": name, "current_emotion": emotion}
    if traits is not None:
        overview["traits"] = traits
    payload = {
        "clip_id": clip_id,
        "family": family,
        "status": status,
        "conversation_url": "https://example.invalid/chat/1",
        "answer": {
            "source": {"title": "测试片"},
            "context_json": {
                "current_line": current_line
                if current_line is not None
                else "模型改写的台词",
                "dialogue_context": "",
                "character_overview": overview,
            },
        },
        "raw_body": "页面原文（不应进入 context.json）",
    }
    (folder / f"{clip_id}.json").write_text(
        json.dumps(payload, ensure_ascii=False), encoding="utf-8"
    )


def _write_clusters(
    context_root: Path, family: str, clusters: dict[int, list[str]]
) -> None:
    (context_root / wi.CLUSTERS_FILENAME).write_text(
        json.dumps(
            {
                family: {
                    "clusters": [
                        {"cluster_id": cid, "clips": clips}
                        for cid, clips in clusters.items()
                    ]
                }
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )


def _write_classification(context_root: Path, family: str, cast: list[str]) -> None:
    (context_root / "family_classification.json").write_text(
        json.dumps(
            {family: {"source": "电影《测试片》(2000)", "cast": cast}},
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )


# ---------------------------------------------------------------------------
# 归一化与辅助函数
# ---------------------------------------------------------------------------


def test_角色名归一化():
    assert wi.normalize_name("  甄嬛（莞贵人） ") == "甄嬛"
    assert wi.normalize_name("吉米・托马斯") == "吉米托马斯"
    assert wi.normalize_name("张 三") == "张三"
    assert wi.normalize_name("福贵", aliases={"福贵": "徐福贵"}) == "徐福贵"


def test_别名表读取(tmp_path: Path):
    assert wi.load_aliases(tmp_path / "nope.json") == {}
    path = tmp_path / "name_aliases.json"
    path.write_text(
        '{"*": {"老胡": "胡主任"}, "f": {"小兴": "马小兴"}}', encoding="utf-8"
    )
    aliases = wi.load_aliases(path)
    assert aliases["*"]["老胡"] == "胡主任" and aliases["f"]["小兴"] == "马小兴"
    path.write_text("[]", encoding="utf-8")
    assert wi.load_aliases(path) == {}


def test_逐片段覆盖表读取(tmp_path: Path):
    """人工复核的「这个片段标错人」用它；`_` 开头的说明行与空值不算条目。"""
    assert wi.load_clip_overrides(tmp_path / "nope.json") == {}
    path = tmp_path / "clip_overrides.json"
    path.write_text(
        '{"_note": "说明", "f_0001": "黄沧海", "f_0002": "", "f_0003": "莫妮卡"}',
        encoding="utf-8",
    )
    assert wi.load_clip_overrides(path) == {"f_0001": "黄沧海", "f_0003": "莫妮卡"}


def test_片段排序(tmp_path: Path):
    for suffix in ("0010", "0002", "0007"):
        (tmp_path / f"f_{suffix}").mkdir()
    assert wi.family_clip_ids(tmp_path, "f") == ["f_0002", "f_0007", "f_0010"]


def test_对话上下文用邻居且标说话人(tmp_path: Path):
    for suffix, line in (("0001", "甲句"), ("0002", "乙句"), ("0003", "丙句")):
        _make_clip(tmp_path, f"f_{suffix}", line)
    clips = wi.family_clip_ids(tmp_path, "f")
    names = {"f_0001": "甲", "f_0002": "unknown", "f_0003": ""}
    context = wi.build_dialogue_context(
        "f_0002", clips, names, raw_root=tmp_path, span=1
    )
    assert context == "甲：甲句；未知：乙句；未知：丙句"


def test_对话上下文_缺转写的片段被跳过(tmp_path: Path):
    _make_clip(tmp_path, "f_0001", "甲句")
    (tmp_path / "f_0002").mkdir()  # 无 transcript.txt
    _make_clip(tmp_path, "f_0003", "丙句")
    clips = wi.family_clip_ids(tmp_path, "f")
    context = wi.build_dialogue_context("f_0002", clips, {}, raw_root=tmp_path, span=1)
    assert context == "未知：甲句；未知：丙句"


def test_角色traits聚合取众数():
    traits = wi.aggregate_role_traits(
        [
            {"name": "甲", "traits": ["冷静", "理性"]},
            {"name": "甲", "traits": ["冷静", "理性"]},
            {"name": "甲", "traits": ["急躁"]},
            {"name": "unknown", "traits": ["不该被聚合"]},
            {"name": "乙", "traits": None},
        ]
    )
    assert traits == {"甲": ["冷静", "理性"]}


def test_角色traits并列取更长():
    traits = wi.aggregate_role_traits(
        [
            {"name": "甲", "traits": ["冷静"]},
            {"name": "甲", "traits": ["冷静", "理性", "敏锐"]},
        ]
    )
    assert traits["甲"] == ["冷静", "理性", "敏锐"]


def test_读产物_跳过异常并提取字段(tmp_path: Path):
    web = tmp_path / "web"
    _write_record(web, "f", "f_0001", name="甲", traits=["冷静"])
    _write_record(web, "f", "f_0002", name="乙", status="timeout")
    payload = json.loads((web / "f" / "f_0002.json").read_text(encoding="utf-8"))
    payload["answer"].pop("context_json")
    (web / "f" / "f_0002.json").write_text(
        json.dumps(payload, ensure_ascii=False), encoding="utf-8"
    )
    records, skipped = wi.read_web_ai_records(web, "f")
    assert set(records) == {"f_0001"}
    assert records["f_0001"]["traits"] == ["冷静"]
    assert skipped == {"f_0002": "no_context_json(status=timeout)"}


def test_读产物_目录不存在报错(tmp_path: Path):
    with pytest.raises(FileNotFoundError):
        wi.read_web_ai_records(tmp_path, "nope")


# ---------------------------------------------------------------------------
# 家族回收
# ---------------------------------------------------------------------------


def _fixture(tmp_path: Path) -> tuple[Path, Path, Path]:
    raw, web, context_root = tmp_path / "raw", tmp_path / "web", tmp_path / "ctx"
    context_root.mkdir()
    _make_clip(raw, "f_0001", "第一句台词")
    _make_clip(raw, "f_0002", "第二句台词")
    _make_clip(raw, "f_0003", "第三句台词")
    _write_record(
        web,
        "f",
        "f_0001",
        name="马皓文（男主）",
        traits=["开明", "睿智"],
        current_line="第一句台词。",  # 模型多写了句号
    )
    _write_record(web, "f", "f_0002", name="马皓文", traits=None)
    _write_record(web, "f", "f_0003", name="马飞", traits=["少年气"])
    _write_clusters(context_root, "f", {0: ["f_0001", "f_0002"], 1: ["f_0003"]})
    _write_classification(context_root, "f", ["马皓文（邓超）", "马飞（孙浠伦）"])
    return raw, web, context_root


def test_回收_台词用转写且上下文与traits补齐(tmp_path: Path):
    raw, web, context_root = _fixture(tmp_path)
    payloads, stats, conflicts = wi.ingest_family(
        "f",
        web_dir=web,
        raw_root=raw,
        cast=wi.cast_names(
            json.loads(
                (context_root / "family_classification.json").read_text(
                    encoding="utf-8"
                )
            )["f"]
        ),
        cluster_path=context_root / wi.CLUSTERS_FILENAME,
    )
    assert set(payloads) == {"f_0001", "f_0002", "f_0003"}
    first = payloads["f_0001"]
    assert (
        first["current_line"] == "第一句台词"
    )  # 用 transcript，而非模型的“第一句台词。”
    assert first["dialogue_context"].startswith("马皓文：第一句台词")
    # traits 走角色级聚合：f_0002 本地为空但同角色有 → 取「开明/睿智」
    assert payloads["f_0002"]["character_overview"]["traits"] == ["开明", "睿智"]
    # 单片段角色（马飞）也会进入角色级聚合 → 3 条都来自角色级
    assert stats["traits_from_role"] == 3 and stats["traits_fallback"] == 0
    assert stats["names_normalized"] == 1  # 马皓文（男主）→ 马皓文
    assert conflicts == []  # 同簇名字一致


def test_回收_名冲突与人名规范化(tmp_path: Path):
    raw, web, context_root = _fixture(tmp_path)
    _write_record(web, "f", "f_0002", name="马飞")
    payloads, stats, conflicts = wi.ingest_family(
        "f",
        web_dir=web,
        raw_root=raw,
        cluster_path=context_root / wi.CLUSTERS_FILENAME,
    )
    assert len(conflicts) == 1
    assert conflicts[0]["composition"] == {"马皓文": 1, "马飞": 1}
    assert conflicts[0]["clips"]["马飞"] == ["f_0002"]
    assert stats["unknown"] == 0


def test_回收_未知名用兜底traits(tmp_path: Path):
    raw, web, context_root = _fixture(tmp_path)
    _write_record(web, "f", "f_0003", name="unknown", traits=None)
    payloads, stats, _ = wi.ingest_family("f", web_dir=web, raw_root=raw)
    assert payloads["f_0003"]["character_overview"]["name"] == "unknown"
    assert payloads["f_0003"]["character_overview"]["traits"] == list(wi.UNKNOWN_TRAITS)
    assert stats["traits_fallback"] == 1


def test_别名表生效(tmp_path: Path):
    raw, web, context_root = _fixture(tmp_path)
    _write_record(web, "f", "f_0002", name="小兴")
    payloads, _, _ = wi.ingest_family(
        "f", web_dir=web, raw_root=raw, aliases={"小兴": "马小兴"}
    )
    assert payloads["f_0002"]["character_overview"]["name"] == "马小兴"


def test_逐片段覆盖优先于别名(tmp_path: Path):
    """⛔ 回归：人工确认「这个片段标错人」时，覆盖表必须压过别名表。"""
    raw, web, context_root = _fixture(tmp_path)
    _write_record(web, "f", "f_0002", name="小兴")
    payloads, stats, _ = wi.ingest_family(
        "f",
        web_dir=web,
        raw_root=raw,
        aliases={"小兴": "马小兴"},
        clip_overrides={"f_0002": "马飞"},
    )
    assert payloads["f_0002"]["character_overview"]["name"] == "马飞"
    assert stats["name_overridden"] == 1
    # 覆盖后名字变化要反映到对话上下文的说话人标签里
    assert payloads["f_0001"]["dialogue_context"].count("马飞：") >= 0
    assert "马飞：第二句台词" in payloads["f_0001"]["dialogue_context"]


def test_缺transcript的片段被跳过(tmp_path: Path):
    raw, web, context_root = _fixture(tmp_path)
    (raw / "f_0002" / "transcript.txt").unlink()
    payloads, stats, _ = wi.ingest_family("f", web_dir=web, raw_root=raw)
    assert "f_0002" not in payloads
    assert stats["skipped"]["f_0002"] == "missing_transcript"


def test_别名建议():
    conflicts = [
        {
            "family": "f",
            "cluster_id": 0,
            "composition": {"福贵": 8, "徐福贵": 3},
            "clips": {},
        },
        {
            "family": "f",
            "cluster_id": 1,
            "composition": {"黄沧海": 4, "梁杰瑞": 1},  # 不是子串 → 不给建议
            "clips": {},
        },
    ]
    assert wi.suggest_aliases(conflicts) == {"f": {"徐福贵": "福贵"}}


# ---------------------------------------------------------------------------
# 编排与 CLI
# ---------------------------------------------------------------------------


def test_编排_写出产物与报告(tmp_path: Path, mocker: mock.MagicMock):
    raw, web, context_root = _fixture(tmp_path)
    deliver = tmp_path / "deliver"
    result = wi.run_ingest(
        ["f"],
        web_dir=web,
        raw_root=raw,
        context_root=context_root,
        deliver_root=deliver,
        alias_path=context_root / wi.ALIASES_FILENAME,
    )
    assert result["totals"]["payloads"] == 3
    written = sorted(p.name for p in (deliver / "contexts" / "f").glob("*.json"))
    assert written == ["f_0001.json", "f_0002.json", "f_0003.json"]
    report = json.loads((deliver / wi.REPORT_FILENAME).read_text(encoding="utf-8"))
    assert report["families"]["f"]["validate_failures"] == {}
    assert (deliver / wi.CONFLICTS_FILENAME).is_file()
    # 产出只保留三字段，不带网页端元数据
    payload = json.loads(
        (deliver / "contexts" / "f" / "f_0001.json").read_text(encoding="utf-8")
    )
    assert set(payload) == {"current_line", "dialogue_context", "character_overview"}


def test_编排_dry_run不落盘(tmp_path: Path):
    raw, web, context_root = _fixture(tmp_path)
    deliver = tmp_path / "deliver"
    result = wi.run_ingest(
        ["f"],
        web_dir=web,
        raw_root=raw,
        context_root=context_root,
        deliver_root=deliver,
        alias_path=context_root / wi.ALIASES_FILENAME,
        dry_run=True,
    )
    assert result["totals"]["payloads"] == 3
    assert not deliver.exists()


def test_编排_没有产物的家族被跳过(tmp_path: Path):
    raw, web, context_root = _fixture(tmp_path)
    result = wi.run_ingest(
        ["f", "nope"],
        web_dir=web,
        raw_root=raw,
        context_root=context_root,
        deliver_root=tmp_path / "deliver",
        alias_path=context_root / wi.ALIASES_FILENAME,
        dry_run=True,
    )
    assert result["totals"]["families"] == 1
