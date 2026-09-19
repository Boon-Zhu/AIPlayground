"""剧本驱动上下文生成测试（对齐 / 簇命名 / 计划 / LLM 步骤 / 组装 / 评估）。

LLM 步骤一律注入假后端（记录提示词并返回预设 JSON），不联网、不花钱。
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from src.data.context_generate import CompletionResult
from src.data.script_context import (
    Clip,
    ScriptContextError,
    align_clips,
    assemble_contexts,
    build_coverage,
    build_plan,
    build_role_traits,
    evaluate_plan,
    label_emotions,
    load_face_clusters,
    name_clusters,
    normalize_clip_keys,
    parse_json_object,
    plan_health_warning,
    resolve_identity,
    scan_clips,
    summarize_scenes,
    validate_contexts,
    write_contexts,
)
from src.data.script_parse import parse_script


class FakeBackend:
    """假后端：按调用次序返回预设 JSON，并记录提示词与参数。"""

    def __init__(self, contents: list[dict[str, object] | str]) -> None:
        self._contents = contents
        self.prompts: list[str] = []
        self.max_tokens: list[int] = []

    def complete(
        self,
        messages: list[dict[str, object]],
        *,
        max_tokens: int,
        temperature: float | None,
        thinking: bool,
        reasoning_effort: str | None,
    ) -> CompletionResult:
        self.prompts.append(str(messages[-1]["content"]))
        self.max_tokens.append(max_tokens)
        item = self._contents[min(len(self.prompts) - 1, len(self._contents) - 1)]
        content = (
            item if isinstance(item, str) else json.dumps(item, ensure_ascii=False)
        )
        return CompletionResult(
            content=content, usage={"prompt_tokens": 10, "completion_tokens": 5}
        )


SCRIPT = """1 警校 内 日

男考官：秦风同学，你为什么要报考刑警学院

女考官：这个问题很难回答吗？

2 卧室 内 日

奶奶：一次考不上就考两次，给你买了机票

秦风：我去
"""


def _clip(clip_id: str, line: str, root: Path | None = None) -> Clip:
    return Clip(clip_id=clip_id, line=line, path=(root or Path(".")) / clip_id)


def _write_script(tmp_path: Path) -> Path:
    path = tmp_path / "script.txt"
    path.write_text(SCRIPT, encoding="utf-8")
    return path


def _merge_into_one_scene(plan: dict[str, Any]) -> None:
    """把计划里的所有片段并到一个场次（便于按「每场一次调用」断言调用次数）。"""
    header = plan["plan"]["f_0001"]["scene_header"]
    for item in plan["plan"].values():
        item["scene_id"] = 1
        item["scene_header"] = header


def _plan(tmp_path: Path, **kwargs: object) -> dict[str, Any]:
    script_path = _write_script(tmp_path)
    clips = [
        _clip("f_0001", "秦风同学，你为什么要报考刑警学院"),
        _clip("f_0002", "我去"),
    ]
    return build_plan(
        "f",
        record={"source": "电影《测试片》(2000)", "cast": ["刘昊然（秦风）"]},
        clips=clips,
        script_path=script_path,
        clip_to_cluster={},
        script_lines=parse_script(script_path),
        **kwargs,  # type: ignore[arg-type]
    )


# ---------------------------------------------------------------------------
# 扫描与对齐
# ---------------------------------------------------------------------------


def test_扫描片段按序号升序并读台词(tmp_path: Path):
    for suffix in ("0010", "0002"):
        folder = tmp_path / f"f_{suffix}"
        folder.mkdir()
        (folder / "transcript.txt").write_text(f"台词{suffix}", encoding="utf-8")
    clips = scan_clips(tmp_path, "f")
    assert [clip.clip_id for clip in clips] == ["f_0002", "f_0010"]
    assert clips[0].line == "台词0002"


def test_对齐_单调且带场次说话人(tmp_path: Path):
    lines = parse_script(_write_script(tmp_path))
    clips = [
        _clip("f_0001", "秦风同学，你为什么要报考刑警学院"),
        _clip("f_0002", "我去"),
    ]
    alignments = align_clips(clips, lines, threshold=0.45)
    assert [item.matched for item in alignments] == [True, True]
    # 单调递增
    indices = [int(item.script_index or 0) for item in alignments]
    assert indices == sorted(indices) and len(set(indices)) == 2
    assert alignments[0].scene_id == 1 and alignments[0].speaker == "男考官"
    assert alignments[1].scene_id == 2 and alignments[1].speaker == "秦风"


def test_对齐_低于阈值不匹配(tmp_path: Path):
    lines = parse_script(_write_script(tmp_path))
    alignments = align_clips(
        [_clip("f_0001", "完全不相关的另一句话")], lines, threshold=0.45
    )
    assert alignments[0].matched is False


def test_对齐_空输入():
    assert align_clips([], []) == []
    assert align_clips([_clip("f_0001", "x")], [])[0].matched is False


# ---------------------------------------------------------------------------
# 簇命名与角色归属
# ---------------------------------------------------------------------------


def test_簇命名多数决():
    names, diagnostics = name_clusters(
        {"a": 0, "b": 0, "c": 0},
        {"a": "唐仁", "b": "唐仁", "c": "秦风"},
        {"a": 0.9, "b": 0.9, "c": 0.9},
        threshold=0.45,
        consistency=0.6,
    )
    assert names == {0: "唐仁"}
    assert diagnostics["0"]["votes"] == {"唐仁": 2, "秦风": 1}


def test_簇命名_低分票被剔除():
    names, diagnostics = name_clusters(
        {"a": 0, "b": 0},
        {"a": "唐仁", "b": "秦风"},
        {"a": 0.9, "b": 0.30},
        threshold=0.45,
    )
    assert names == {0: "唐仁"}
    assert diagnostics["0"]["votes"] == {"唐仁": 1}


def test_簇命名_平票不命名():
    names, diagnostics = name_clusters(
        {"a": 0, "b": 0},
        {"a": "唐仁", "b": "秦风"},
        {"a": 0.9, "b": 0.9},
    )
    assert names == {}
    assert diagnostics["0"]["name"] is None


def test_簇命名_名册外标签不投票():
    names, _ = name_clusters(
        {"a": 0},
        {"a": "主治医生"},
        {"a": 0.9},
        roster=["唐仁", "秦风"],
    )
    assert names == {}


@pytest.mark.parametrize(
    ("cluster_name", "script_name", "prefer", "expected"),
    [
        ("唐仁", "秦风", "cluster", ("唐仁", "cluster")),
        ("唐仁", "秦风", "script", ("秦风", "script")),
        (None, "秦风", "cluster", ("秦风", "script")),
        ("唐仁", None, "script", ("唐仁", "cluster")),
        (None, None, "cluster", ("unknown", "none")),
    ],
)
def test_角色归属冲突消解(
    cluster_name: str | None,
    script_name: str | None,
    prefer: str,
    expected: tuple[str, str],
):
    assert (
        resolve_identity("f_0001", cluster_name, script_name, prefer=prefer) == expected
    )


# ---------------------------------------------------------------------------
# 计划
# ---------------------------------------------------------------------------


def test_计划_场次与对话上下文(tmp_path: Path):
    plan = _plan(tmp_path)
    first = plan["plan"]["f_0001"]
    assert first["scene_id"] == 1
    assert first["scene_header"] == "1 警校 内 日"
    assert first["speaker"] == "男考官"
    assert first["context_source"] == "script±2"
    # 对话上下文带说话人标签，且包含当前台词
    assert "男考官：" in first["dialogue_context"]
    assert "秦风同学" in first["dialogue_context"]


def test_计划_未匹配片段回填场次并给场景摘录(tmp_path: Path):
    script_path = _write_script(tmp_path)
    clips = [
        _clip("f_0001", "秦风同学，你为什么要报考刑警学院"),
        _clip("f_0002", "完全不相关的一句"),
        _clip("f_0003", "我去"),
    ]
    plan = build_plan(
        "f",
        record={"source": "电影《测试片》(2000)", "cast": []},
        clips=clips,
        script_path=script_path,
        clip_to_cluster={},
        script_lines=parse_script(script_path),
    )
    middle = plan["plan"]["f_0002"]
    assert middle["speaker"] == "unknown"
    assert middle["scene_id"] is not None  # 继承邻场
    assert middle["context_source"] == "scene_excerpt"
    assert plan["n_unknown"] == 1


def test_计划_人脸簇名优先于剧本直配(tmp_path: Path):
    script_path = _write_script(tmp_path)
    # 台词与剧本不完全一致（相似度约 0.8）：能过对齐阈值，但被更高的命名阈值拒绝
    clips = [_clip("f_0001", "秦风同学，你为什么要报考警校")]
    plan = build_plan(
        "f",
        record={"source": "电影《测试片》(2000)", "cast": []},
        clips=clips,
        script_path=script_path,
        clip_to_cluster={"f_0001": 7},
        script_lines=parse_script(script_path),
        naming_threshold=0.99,  # 该票被拒 → 簇无命名，退回剧本直配
    )
    assert plan["plan"]["f_0001"]["speaker"] == "男考官"
    assert plan["plan"]["f_0001"]["speaker_source"] == "script"
    assert plan["plan"]["f_0001"]["cluster"] == 7


def test_人脸簇读取(tmp_path: Path):
    path = tmp_path / "clusters.json"
    path.write_text(
        json.dumps({"f": {"clusters": [{"cluster_id": 0, "clips": ["f_0001"]}]}}),
        encoding="utf-8",
    )
    assert load_face_clusters(path, "f") == {"f_0001": 0}
    assert load_face_clusters(path, "nope") == {}
    assert load_face_clusters(tmp_path / "missing.json", "f") == {}


# ---------------------------------------------------------------------------
# LLM 步骤（假后端）
# ---------------------------------------------------------------------------


def test_场次情节概述_喂整场原文(tmp_path: Path):
    plan = _plan(tmp_path)
    blocks = {1: "男考官提问\n女考官追问", 2: "奶奶劝解\n秦风答应"}
    headers = {1: "1 警校 内 日", 2: "2 卧室 内 日"}
    backend = FakeBackend(
        [{"summary": "考核现场", "beats": ["提问", "追问"], "characters": ["秦风"]}]
    )
    summaries, usage = summarize_scenes(plan, blocks, headers, backend=backend)
    assert set(summaries) == {"1", "2"}
    assert "男考官提问" in backend.prompts[0]  # 整场原文进入提示词
    assert summaries["1"]["summary"] == "考核现场"
    assert len(usage) == 2


def test_角色traits_每角色一次调用(tmp_path: Path):
    plan = _plan(tmp_path)
    backend = FakeBackend([{"traits": ["聪慧", "冷静"]}, {"traits": ["唠叨"]}])
    traits, usage = build_role_traits(plan, backend=backend)
    assert set(traits) == {"男考官", "秦风"}
    assert len(backend.prompts) == 2
    assert len(usage) == 2


def test_情绪标注_带剧情概述与视角约束(tmp_path: Path):
    plan = _plan(tmp_path)
    summaries = {
        "1": {"summary": "警校面试", "beats": ["考官提问"]},
        "2": {"summary": "", "beats": []},
    }
    backend = FakeBackend(
        [{"0001": {"current_emotion": "审视"}, "0002": {"current_emotion": "迟疑"}}]
    )
    emotions, _ = label_emotions(plan, summaries, backend=backend)
    prompt = backend.prompts[0]
    assert "警校面试" in prompt and "考官提问" in prompt
    assert "主语永远是说话人" in prompt
    assert emotions["1"]["labels"]["0001"]["current_emotion"] == "审视"


def test_情绪标注_未知名片段才给traits(tmp_path: Path):
    plan = _plan(tmp_path)
    plan["plan"]["f_0001"]["speaker"] = "unknown"
    backend = FakeBackend([{"0001": {"current_emotion": "紧张", "traits": ["怯场"]}}])
    emotions, _ = label_emotions(plan, {}, backend=backend)
    assert emotions["1"]["labels"]["0001"]["traits"] == ["怯场"]


def test_情绪标注_缺口自动重试(tmp_path: Path):
    """⛔ 回归：模型偶尔漏键或整场返回不可解析（实测 22 家族里 4 个家族命中），
    缺失片段要单独再要一次，而不是留空导致校验失败。"""
    plan = _plan(tmp_path)
    _merge_into_one_scene(plan)
    # 第一次只返回 0002，漏了 0001；第二次（重试）补上 0001
    backend = FakeBackend(
        [
            {"0002": {"current_emotion": "迟疑"}},
            {"0001": {"current_emotion": "审视"}},
        ]
    )
    emotions, usage = label_emotions(plan, {}, backend=backend)
    labels = emotions["1"]["labels"]
    assert labels["0001"]["current_emotion"] == "审视"
    assert labels["0002"]["current_emotion"] == "迟疑"
    assert len(backend.prompts) == 2  # 一次正常 + 一次补标
    assert "补标" in backend.prompts[1]
    assert len(usage) == 2


def test_情绪标注_无缺口时不重试(tmp_path: Path):
    plan = _plan(tmp_path)
    _merge_into_one_scene(plan)
    backend = FakeBackend(
        [{"0001": {"current_emotion": "审视"}, "0002": {"current_emotion": "迟疑"}}]
    )
    label_emotions(plan, {}, backend=backend)
    assert len(backend.prompts) == 1


def test_情绪标注_未知名缺traits也触发重试(tmp_path: Path):
    """⛔ 回归：`unknown` 角色若只返回情绪、没给片段级 traits，会写出过不了 QA 门的
    `context.json`（实测 `0040_0037`）。"""
    plan = _plan(tmp_path)
    _merge_into_one_scene(plan)
    plan["plan"]["f_0001"]["speaker"] = "unknown"
    backend = FakeBackend(
        [
            {
                "0001": {"current_emotion": "窘迫"},
                "0002": {"current_emotion": "迟疑"},
            },
            {"0001": {"current_emotion": "窘迫", "traits": ["示弱", "急切"]}},
        ]
    )
    emotions, _ = label_emotions(plan, {}, backend=backend)
    assert emotions["1"]["labels"]["0001"]["traits"] == ["示弱", "急切"]
    assert len(backend.prompts) == 2


# ---------------------------------------------------------------------------
# 组装与校验
# ---------------------------------------------------------------------------


def test_组装_角色traits优先且键归一(tmp_path: Path):
    plan = _plan(tmp_path)
    emotions = {
        "1": {
            "labels": {
                "[0001]": {"current_emotion": "审视"},
                "0002": {"current_emotion": "迟疑"},
            }
        }
    }
    traits = {"男考官": {"traits": ["严厉", "职业"]}}
    payloads = assemble_contexts(plan, emotions, traits)
    first = payloads["f_0001"]
    assert first["current_line"] == "秦风同学，你为什么要报考刑警学院"
    assert first["character_overview"] == {
        "name": "男考官",
        "traits": ["严厉", "职业"],
        "current_emotion": "审视",
    }
    assert payloads["f_0002"]["character_overview"]["traits"] == []


def test_组装_未命名角色用片段级traits(tmp_path: Path):
    plan = _plan(tmp_path)
    plan["plan"]["f_0001"]["speaker"] = "unknown"
    emotions = {
        "1": {"labels": {"0001": {"current_emotion": "紧张", "traits": ["怯场"]}}}
    }
    payloads = assemble_contexts(plan, emotions, {})
    assert payloads["f_0001"]["character_overview"]["name"] == "unknown"
    assert payloads["f_0001"]["character_overview"]["traits"] == ["怯场"]


def test_写出与校验(tmp_path: Path):
    raw_root = tmp_path / "raw"
    clip_dir = raw_root / "f_0001"
    clip_dir.mkdir(parents=True)
    (clip_dir / "transcript.txt").write_text("这是一句台词。", encoding="utf-8")
    payloads = {
        "f_0001": {
            "current_line": "这是一句台词。",
            "dialogue_context": "甲：这是一句台词。",
            "character_overview": {
                "name": "甲",
                "traits": ["直率"],
                "current_emotion": "平静地说",
            },
        }
    }
    out_dir = tmp_path / "out"
    assert write_contexts(payloads, out_dir) == 1
    assert (
        json.loads((out_dir / "f_0001.json").read_text(encoding="utf-8"))
        == payloads["f_0001"]
    )
    assert validate_contexts(payloads, raw_root) == {"f_0001": []}


def test_校验_当前台词不一致会报错(tmp_path: Path):
    raw_root = tmp_path / "raw"
    (raw_root / "f_0001").mkdir(parents=True)
    (raw_root / "f_0001" / "transcript.txt").write_text("另一句", encoding="utf-8")
    payloads = {
        "f_0001": {
            "current_line": "这是一句台词。",
            "dialogue_context": "甲：x",
            "character_overview": {
                "name": "甲",
                "traits": ["直率"],
                "current_emotion": "平静",
            },
        }
    }
    report = validate_contexts(payloads, raw_root)
    assert report["f_0001"]


def test_JSON解析容错():
    assert parse_json_object('{"a": 1}') == {"a": 1}
    assert parse_json_object('```json\n{"a": 1}\n```') == {"a": 1}
    assert parse_json_object('前面有解释 {"a": 1} 后面有尾巴') == {"a": 1}
    assert parse_json_object("不是 JSON") == {}
    assert parse_json_object("[1, 2]") == {}


def test_键归一():
    assert normalize_clip_keys({"[0002]": 1, "cs2_video_0015_0003": 2, "x": 3}) == {
        "0002": 1,
        "0003": 2,
    }


# ---------------------------------------------------------------------------
# 覆盖清单与评估
# ---------------------------------------------------------------------------


def test_覆盖清单_跳过暂缓家族(tmp_path: Path):
    script_dir = tmp_path / "scripts"
    script_dir.mkdir()
    (script_dir / "测试片.txt").write_text(SCRIPT, encoding="utf-8")
    records = {
        "f1": {"source": "电影《测试片》(2000)", "n_clips": 3},
        "f2": {"source": "电影《没有剧本》(2001)", "n_clips": 5},
        "f3": {"source": "电视剧《测试片》(2002)", "deferred": True},
    }
    rows = build_coverage(records, script_dir)
    assert [row["family"] for row in rows] == ["f1", "f2"]  # 暂缓家族被跳过
    assert rows[0]["script_file"] == "测试片.txt" and rows[0]["match"] == "exact"
    assert rows[1]["script_file"] is None and rows[1]["match"] == "none"


def test_覆盖清单_带剧本体检指标(tmp_path: Path):
    """体检指标用于发现「格式未支持」与「其实是另一部作品」。"""
    script_dir = tmp_path / "scripts"
    script_dir.mkdir()
    (script_dir / "测试片.txt").write_text(SCRIPT, encoding="utf-8")
    (script_dir / "空壳片.txt").write_text(
        "1 客厅 内 日\n\n只有动作描述\n", encoding="utf-8"
    )
    records = {
        "f1": {
            "source": "电影《测试片》(2000)",
            "n_clips": 3,
            "cast": ["刘昊然（秦风）"],
        },
        "f2": {
            "source": "电影《空壳片》(2001)",
            "n_clips": 3,
            "cast": ["某人（主角）"],
        },
    }
    rows = {row["family"]: row for row in build_coverage(records, script_dir)}
    assert rows["f1"]["n_scenes"] == 2
    assert rows["f1"]["n_dialogues"] == 4
    assert "秦风" in rows["f1"]["cast_overlap"]
    # 空壳剧本：解析器抛错 → 明确记录 error，而不是静默给出空指标
    assert rows["f2"]["error"]


def test_评估_角色与场次边界(tmp_path: Path):
    plan = _plan(tmp_path)
    plan["family_id"] = "f"
    truth = tmp_path / "roles.json"
    truth.write_text(
        json.dumps({"roles": {"男考官": ["0001"], "秦风": ["0002"]}}), encoding="utf-8"
    )
    scene_truth = tmp_path / "scenes.json"
    scene_truth.write_text(
        json.dumps({"groups": [["0001"], ["0002"]]}), encoding="utf-8"
    )
    result = evaluate_plan(plan, role_truth_path=truth, scene_truth_path=scene_truth)
    assert result["n_labeled"] == 2
    assert result["n_correct"] == 2
    assert result["accuracy"] == pytest.approx(1.0)
    assert result["by_source"]["script"]["accuracy"] == pytest.approx(1.0)
    # 两条片段分属不同场次 → 1 个真边界、1 个预测边界、命中
    assert result["scene_boundary"]["hit"] == 1


def test_评估_缺真值文件报错(tmp_path: Path):
    plan = _plan(tmp_path)
    with pytest.raises(ScriptContextError, match="角色真值"):
        evaluate_plan(plan, role_truth_path=tmp_path / "nope.json")


def test_预检_对齐率过低被拦截(tmp_path: Path):
    """⛔ 回归：`0022` 的剧本是日版《解忧杂货店》，533 行对白与 22 片段一条都对不上；
    这类家族必须在生成前拦住，而不是产出 22 个 unknown + 空情绪。"""
    plan = _plan(tmp_path)
    plan["n_clips"] = 20
    plan["n_matched"] = 1
    warning = plan_health_warning(plan, min_match_ratio=0.3)
    assert warning is not None and "对齐率过低" in warning


def test_预检_健康计划通过(tmp_path: Path):
    plan = _plan(tmp_path)
    assert plan_health_warning(plan, min_match_ratio=0.3) is None
    assert plan_health_warning({"n_clips": 0, "n_matched": 0}, min_match_ratio=0.3)


def test_评估_多家族真值与未指定身份(tmp_path: Path):
    """真值文件可含多个家族；`未知N` 按「未指定」处理，不计入准确率分母。"""
    plan = _plan(tmp_path)
    plan["family_id"] = "f"
    truth = tmp_path / "roles.json"
    truth.write_text(
        json.dumps(
            {
                "families": {
                    "other": {"占位": ["0001"]},
                    "f": {"男考官": ["0001"], "未知1": ["0002"], "秦风": ["0003"]},
                }
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    plan["plan"]["f_0002"] = dict(plan["plan"]["f_0002"], speaker="unknown")
    result = evaluate_plan(plan, role_truth_path=truth)
    # 0001 对、0002 未指定被排除、0003 不在计划里
    assert result["n_labeled"] == 1
    assert result["n_correct"] == 1
    assert result["n_unspecified"] == 1
    assert result["accuracy"] == pytest.approx(1.0)


def test_计划字段完整性(tmp_path: Path):
    plan = _plan(tmp_path)
    assert plan["n_clips"] == 2
    assert plan["n_matched"] == 2
    assert set(plan["plan"]) == {"f_0001", "f_0002"}
    for item in plan["plan"].values():
        assert set(item) >= {
            "clip_id",
            "current_line",
            "speaker",
            "speaker_source",
            "scene_id",
            "dialogue_context",
            "context_source",
        }
