"""为「无剧本家族 → 网页端 AI」路线生成逐片段的提问文本。

输入：data/context/cs2_video/layer2_identify/manifest.json（片段 → 截图清单）
输出：/tmp/cs2_prompts/{clip_id}.txt（每个片段一份提问全文）

提示词模板与 docs/reports/cs2-source-identify-prompts.md 的单片段版一致。
"""

from __future__ import annotations

import json
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
LAYER2 = REPO / "data/context/cs2_video/layer2_identify"
RAW = REPO / "data/raw"
FAMILY_CLASSIFICATION = REPO / "data/context/cs2_video/family_classification.json"
OUT_DIR = Path("/tmp/cs2_prompts")

TEMPLATE = """你是一名影视资料考证员。我会给你某个影视作品的截图（来自同一段约 3 秒的成片画面）以及这一段的台词转写（ASR 结果，可能有错别字）。

请先联网检索再回答，不要只凭记忆断言。你的任务有四步：

第一步：判断出处
- 作品名（中文名 + 年份）、媒介（电影 / 电视剧 / 网络短剧 / 综艺）、若为系列请注明第几部。
- 画面线索：演员长相/发型、服装、场景、字幕或台标、画面比例与质感。
- 台词线索：专有名词（人名、地名、机构、案件）、口头禅、剧情关键词。
- 外部证据：检索到的卡司表、剧照、剧情简介、台词库等，列出你实际看到的来源标题或链接。

第二步：判断这段话是谁说的
- 注意：这段画面里只有一个人在说话。请指出说话人饰演的角色名、以及演员名。
- 依据必须是「画面上这个人是谁」的证据（与检索到的演员剧照/卡司表做双向核对），不要仅凭台词语气或话题猜测。
- 如果证据不足，写 unknown，并说明你还缺什么证据；不要为了给出答案而挑一个名字。

第三步：给出上下文
- 结合台词内容，用 2–3 句说明这段对话发生在什么情境（谁和谁、在什么地方、因为什么事、情绪基调是什么），标明这是你的推断还是检索到的剧情。

第四步：输出 JSON（只输出 JSON，不要额外解释文字）

{{
  "source": {{"title": "作品名", "year": 1994, "medium": "电影", "series": null}},
  "source_confidence": "high | medium | low",
  "source_candidates": [
    {{"title": "备选作品", "reason_included": "...", "reason_excluded": "..."}}
  ],
  "evidence": {{
    "visual": ["画面线索1", "画面线索2"],
    "dialogue": ["台词线索1"],
    "external": [{{"claim": "外部资料支持什么", "source": "检索到的来源标题或链接"}}]
  }},
  "speaker": {{
    "character": "角色名 或 unknown",
    "actor": "演员名 或 unknown",
    "basis": "凭什么认定这张脸是这个人（例如：与某剧照的发型/眉形一致）",
    "confidence": "high | medium | low"
  }},
  "scene": {{
    "location": "地点 或 unknown",
    "participants": ["画面/台词中可确认的在场角色"],
    "situation": "这一段的情境说明，2–3 句"
  }},
  "context_json": {{
    "current_line": "把台词转写原样放这里，不要改写",
    "dialogue_context": "前后 2–3 句对白，带说话人标签，如「角色A：…」；只写有依据的，缺就留空",
    "character_overview": {{
      "name": "说话人角色名（与 speaker.character 一致）",
      "traits": ["人物特点标签，2–5 个"],
      "current_emotion": "这一句话时的具体情绪，一句话描述"
    }}
  }},
  "abstain": false,
  "abstain_reason": null
}}

硬性要求：
1. 凡是画面里看不到、检索也没查到的，一律写 unknown 或留空，禁止编造角色名与演员名。
2. 若同一作品存在多个版本（电影版 / 电视剧版 / 不同年份），必须说明你排除了哪个、凭什么。
3. 若整体无法确定出处，把 abstain 设为 true、abstain_reason 写清「试过哪些检索词、还缺什么」，source 写 {{"title": "unknown", ...}}，不要硬猜。
4. 输出必须能被 JSON 解析（不要加 markdown 代码块、不要注释）。

素材如下：
- 片段编号：{clip_id}
- 截图：图1
- 台词转写：{transcript}
- 已知信息（可能为空或不准确，仅供参考，不得直接采信）：{known}
"""


def main() -> None:
    manifest = json.loads((LAYER2 / "manifest.json").read_text(encoding="utf-8"))
    classifications = json.loads(FAMILY_CLASSIFICATION.read_text(encoding="utf-8"))
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    written = 0
    for family, entry in manifest.items():
        known = classifications.get(family, {}).get("source") or ""
        for clip_id in entry["clips"]:
            transcript_path = RAW / clip_id / "transcript.txt"
            transcript = (
                transcript_path.read_text(encoding="utf-8").strip()
                if transcript_path.exists()
                else ""
            )
            text = TEMPLATE.format(clip_id=clip_id, transcript=transcript, known=known)
            (OUT_DIR / f"{clip_id}.txt").write_text(text, encoding="utf-8")
            written += 1
    print(f"wrote {written} prompts to {OUT_DIR}")


if __name__ == "__main__":
    main()
