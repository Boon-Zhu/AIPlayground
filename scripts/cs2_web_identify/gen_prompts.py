"""为「无剧本家族 → 网页端 AI」路线生成提问文本（单片段版 / 批量版）。

输入：data/context/cs2_video/layer2_identify/manifest.json（片段 → 截图清单）
输出：
    单片段版  /tmp/cs2_prompts/{clip_id}.txt
    批量版    /tmp/cs2_prompts/batch/{family}__{序号}.txt
              + /tmp/cs2_prompts/batch_index.json（批次 → 片段清单）

提示词模板与 docs/reports/cs2-source-identify-prompts.md 的单片段版一致。

用法：
    python scripts/cs2_web_identify/gen_prompts.py                 # 单片段版（853 份）
    python scripts/cs2_web_identify/gen_prompts.py --mode batch --batch-size 4
"""

from __future__ import annotations

import argparse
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

BATCH_BLOCK = """【片段 {order}】clip_id: {clip_id}
- 截图：图{order}
- 台词转写：{transcript}"""

BATCH_TEMPLATE = """你是一名影视资料考证员。下面给你同一个影视作品里**连续的 {n} 段画面**（按时间顺序编号），
每段各有一张截图（图1…图{n}）和该段的台词转写（ASR 结果，可能有错别字）。

请**先联网检索**再回答，不要只凭记忆断言。

【输出纪律，务必遵守】
1. 你必须为**每一张截图**分别输出一条结果：`type=clip` 的行数必须**恰好等于 {n}**，
   顺序与截图编号一致。
2. 不得合并、不得省略、不得写「同上」、不得因为某张判定不出来就跳过——
   判定不出来的那条**也要输出**，把 character / actor 写成 "unknown"。
3. 每条结果里的 `clip_id` 必须**一字不差**原样复制我给的编号：形如
   `cs2_video_0024_0001`（家族号 4 位 + 片段号 4 位），**不要省略前导 0、
   不要改写、不要自编号**。

第一步：判断出处（整批共用一条结论）
- 作品名（中文名 + 年份）、媒介（电影 / 电视剧 / 网络短剧 / 综艺）、若为系列请注明第几部。
- 画面线索：演员长相/发型、服装、场景、字幕或台标、画面比例与质感。
- 台词线索：专有名词（人名、地名、机构、案件）、口头禅、剧情关键词。
- 外部证据：检索到的卡司表、剧照、剧情简介、台词库等，列出你实际看到的来源标题或链接。

第二步：逐张判断说话人
- 每张画面里**只有一个人在说话**。请指出该说话人饰演的角色名、以及演员名。
- 依据必须是「画面上这个人是谁」的证据（与检索到的演员剧照/卡司表做双向核对），
  不要仅凭台词语气或话题猜测；相邻片段的台词可以互相印证，但**不得**因为某角色在别处
  出现过就默认这一段也是他。
- 证据不足写 "unknown"，并在 basis 里说明还缺什么证据。

第三步：逐张给出上下文与角色概述
- 结合该段台词，用 2–3 句说明情境（谁和谁、在哪、因为什么、情绪基调），标明是推断还是检索到的剧情。

第四步：输出格式（**每行一条 JSON**，不要数组、不要 markdown 代码块、不要额外解释）

**所有字段都是平铺的，不要嵌套对象**（只有 traits / visual / dialogue / external 是数组）——
嵌套对象最容易漏写收尾括号，整行就废了。

第 1 行给出整批共用的出处与证据：
{{"type":"source","title":"作品名","year":1994,"medium":"电影","series":null,"source_confidence":"high","visual":["画面线索1"],"dialogue":["台词线索1"],"external":["外部资料支持什么 —— 检索到的来源标题或链接"],"abstain":false,"abstain_reason":null}}

随后**每个片段单独一行**，共 {n} 行，顺序与截图编号一致：
{{"type":"clip","clip_id":"原样复制我给的编号","current_line":"该段台词转写原样，不要改写","character":"角色名 或 unknown","actor":"演员名 或 unknown","basis":"凭什么认定这张脸是这个人","speaker_confidence":"high","location":"地点 或 unknown","participants":["画面/台词中可确认的在场角色"],"situation":"这一段的情境说明，2–3 句","traits":["人物特点标签，2–5 个"],"current_emotion":"这一句话时的具体情绪，一句话描述"}}

硬性要求：
1. 总共输出 {n} + 1 = {total} 行，每行必须是**独立、完整、可单独解析的 JSON**，
   一行写完不许换行；`clip_id` 一个都不能少、一个都不能重复或改写。
2. 漏写一行、把两段合成一行、或写「同上」，都算这次任务失败。
3. 画面里看不到、检索也没查到的，一律写 unknown 或留空，禁止编造角色名与演员名。
4. 若同一作品存在多个版本（电影版 / 电视剧版 / 不同年份），必须说明你排除了哪个、凭什么。
5. 若整批无法确定出处，把 abstain 设为 true、abstain_reason 写清「试过哪些检索词、还缺什么」，
   source 写 {{"title": "unknown", ...}}；但**逐片段的行仍要全部输出**（说话人可全为 unknown）。

素材（共 {n} 段，按时间顺序）：
{blocks}
- 已知信息（可能为空或不准确，仅供参考，不得直接采信）：{known}
"""


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("single", "batch"), default="single")
    parser.add_argument("--batch-size", type=int, default=4, help="批量版每批几个片段")
    parser.add_argument("--families", default=None, help="逗号分隔，缺省=全部 26 家族")
    args = parser.parse_args()

    manifest = json.loads((LAYER2 / "manifest.json").read_text(encoding="utf-8"))
    classifications = json.loads(FAMILY_CLASSIFICATION.read_text(encoding="utf-8"))
    families = args.families.split(",") if args.families else list(manifest)
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    if args.mode == "batch":
        write_batch(manifest, classifications, families, args.batch_size)
        return

    written = 0
    for family in families:
        entry = manifest[family]
        known = classifications.get(family, {}).get("source") or ""
        for clip_id in entry["clips"]:
            text = render_single(clip_id, known)
            (OUT_DIR / f"{clip_id}.txt").write_text(text, encoding="utf-8")
            written += 1
    print(f"wrote {written} prompts to {OUT_DIR}")


def read_transcript(clip_id: str) -> str:
    path = RAW / clip_id / "transcript.txt"
    return path.read_text(encoding="utf-8").strip() if path.exists() else ""


def render_single(clip_id: str, known: str) -> str:
    """单片段提问全文（一次一张图）。"""
    return TEMPLATE.format(
        clip_id=clip_id, transcript=read_transcript(clip_id), known=known
    )


def render_batch(clip_ids: list[str], known: str) -> str:
    """批量提问全文（一次 N 张图，强制逐张出结果）。"""
    blocks = "\n".join(
        BATCH_BLOCK.format(
            order=order, clip_id=clip_id, transcript=read_transcript(clip_id)
        )
        for order, clip_id in enumerate(clip_ids, 1)
    )
    return BATCH_TEMPLATE.format(
        n=len(clip_ids), total=len(clip_ids) + 1, blocks=blocks, known=known
    )


def write_batch(
    manifest: dict, classifications: dict, families: list[str], batch_size: int
) -> None:
    out_dir = OUT_DIR / "batch"
    out_dir.mkdir(parents=True, exist_ok=True)
    index: dict[str, list[str]] = {}
    batches = 0
    for family in families:
        clips = list(manifest[family]["clips"])
        known = classifications.get(family, {}).get("source") or ""
        for start in range(0, len(clips), batch_size):
            chunk = clips[start : start + batch_size]
            key = f"{family}__{start // batch_size + 1:03d}"
            text = render_batch(chunk, known)
            (out_dir / f"{key}.txt").write_text(text, encoding="utf-8")
            index[key] = chunk
            batches += 1
    (OUT_DIR / "batch_index.json").write_text(
        json.dumps(index, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"wrote {batches} batch prompts to {out_dir}（每批 {batch_size} 个片段）")


if __name__ == "__main__":
    main()
