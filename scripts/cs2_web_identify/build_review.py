"""为「需人工核对的片段」生成核对图与明细清单。

两类需人工判断的片段：
  ① 名字冲突簇（`web_ai_conflicts.json`）：同一张脸被判成两个不同角色 → 需要看图判断哪个对；
  ② 孤立名字清单（`web_ai_checklist.json`）：家族内只被 1 个片段使用的角色名，
     没有对照可交叉验证，是残余风险最高的一批。

产物（`data/context/cs2_video/web_ai_review/`）：
  conflict_{family}_{cluster}.png   同簇片段并排对比图（带编号/角色/台词）
  checklist_sheet_{n}.png           孤立名字缩略图网格（带编号/角色）
  REVIEW.md                         逐条明细（片段、角色、演员、台词、截图路径）

用法：python scripts/cs2_web_identify/build_review.py
"""

from __future__ import annotations

import json
import textwrap
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

REPO = Path(__file__).resolve().parents[2]
CONTEXT = REPO / "data/context/cs2_video"
WEB_AI = CONTEXT / "web_ai"
SCRIPT_CONTEXT = CONTEXT / "script_context"
STILLS = CONTEXT / "layer2_identify"
OUT = WEB_AI / "web_ai_review"

FONT_CANDIDATES = (
    "/usr/share/fonts/opentype/noto/NotoSerifCJK-Regular.ttc",
    "/usr/share/fonts/opentype/noto/NotoSerifCJK-Bold.ttc",
)
CELL = 300
PAD = 10


def load_font(size: int) -> ImageFont.FreeTypeFont:
    for path in FONT_CANDIDATES:
        if Path(path).is_file():
            return ImageFont.truetype(path, size)
    raise SystemExit("找不到中文字体，无法生成核对图")


def load_answers() -> dict[str, dict]:
    answers: dict[str, dict] = {}
    for path in WEB_AI.glob("cs2_video_*/*.json"):
        data = json.loads(path.read_text(encoding="utf-8"))
        if data.get("answer"):
            answers[data["clip_id"]] = data
    return answers


def brief(clip_id: str, answers: dict[str, dict]) -> dict[str, str]:
    data = answers.get(clip_id) or {}
    answer = data.get("answer") or {}
    speaker = answer.get("speaker") or {}
    overview = (answer.get("context_json") or {}).get("character_overview") or {}
    transcript = ""
    path = REPO / "data/raw" / clip_id / "transcript.txt"
    if path.is_file():
        transcript = path.read_text(encoding="utf-8").strip()
    return {
        "clip_id": clip_id,
        "character": str(speaker.get("character") or "unknown"),
        "actor": str(speaker.get("actor") or "unknown"),
        "transcript": transcript,
        "emotion": str(overview.get("current_emotion") or ""),
        "source": str((answer.get("source") or {}).get("title") or ""),
        "still": str(STILLS / clip_id.rsplit("_", 1)[0] / f"{clip_id}.jpg"),
    }


def draw_caption(
    draw: ImageDraw.ImageDraw, xy: tuple[int, int], lines: list[str], size: int
) -> None:
    font = load_font(size)
    x, y = xy
    for line in lines:
        draw.text((x, y), line, font=font, fill=(20, 20, 20))
        y += size + 4


def build_conflict_sheets(conflicts: dict, answers: dict[str, dict]) -> list[Path]:
    made: list[Path] = []
    for entry in conflicts["conflicts"]:
        family = entry["family"]
        cluster = entry["cluster_id"]
        rows: list[dict[str, str]] = []
        for name, clips in entry["clips"].items():
            for clip_id in clips:
                info = brief(clip_id, answers)
                info["csv_name"] = name
                rows.append(info)
        cols = len(rows)
        cell_h = CELL + 150
        sheet = Image.new("RGB", (cols * (CELL + PAD) + PAD, cell_h + 46), "white")
        draw = ImageDraw.Draw(sheet)
        draw_caption(
            draw,
            (PAD, 8),
            [f"{family} 簇{cluster}｜同一人脸簇内出现多个角色名，请判断哪个正确"],
            20,
        )
        for index, info in enumerate(rows):
            x = PAD + index * (CELL + PAD)
            y = 46
            ImageDraw.Draw(sheet).rectangle([x, y, x + CELL, y + CELL], outline="gray")
            still = Path(info["still"])
            if still.is_file():
                image = Image.open(still).convert("RGB")
                image.thumbnail((CELL - 4, CELL - 4))
                sheet.paste(
                    image,
                    (x + (CELL - image.width) // 2, y + (CELL - image.height) // 2),
                )
            draw_caption(
                draw,
                (x + 2, y + CELL + 6),
                [
                    info["clip_id"],
                    f"标注：{info['csv_name']}",
                    f"角色/演员：{info['character']} / {info['actor']}",
                    *textwrap.wrap(f"台词：{info['transcript']}", 16)[:2],
                ],
                16,
            )
        path = OUT / f"conflict_{family}_{cluster}.png"
        sheet.save(path)
        made.append(path)
    return made


def build_checklist_sheets(checklist: dict, answers: dict[str, dict]) -> list[Path]:
    made: list[Path] = []
    items = [brief(item["clip_id"], answers) for item in checklist["items"]]
    per_sheet = 24
    cols = 6
    for start in range(0, len(items), per_sheet):
        chunk = items[start : start + per_sheet]
        sheet_index = start // per_sheet + 1
        cell_h = CELL + 90
        rows = (len(chunk) + cols - 1) // cols
        sheet = Image.new(
            "RGB", (cols * (CELL + PAD) + PAD, rows * cell_h + 46), "white"
        )
        draw = ImageDraw.Draw(sheet)
        draw_caption(
            draw,
            (PAD, 8),
            [
                f"孤立角色名清单（{sheet_index}/{(len(items) + per_sheet - 1) // per_sheet}）"
                "｜家族内只出现 1 次、无对照可交叉验证"
            ],
            20,
        )
        for index, info in enumerate(chunk):
            col = index % cols
            row = index // cols
            x = PAD + col * (CELL + PAD)
            y = 46 + row * cell_h
            ImageDraw.Draw(sheet).rectangle([x, y, x + CELL, y + CELL], outline="gray")
            still = Path(info["still"])
            if still.is_file():
                image = Image.open(still).convert("RGB")
                image.thumbnail((CELL - 4, CELL - 4))
                sheet.paste(
                    image,
                    (x + (CELL - image.width) // 2, y + (CELL - image.height) // 2),
                )
            draw_caption(
                draw,
                (x + 2, y + CELL + 6),
                [
                    info["clip_id"],
                    f"{info['character']} / {info['actor']}",
                    *textwrap.wrap(info["transcript"], 17)[:2],
                ],
                15,
            )
        path = OUT / f"checklist_sheet_{sheet_index}.png"
        sheet.save(path)
        made.append(path)
    return made


def write_review_md(conflicts: dict, checklist: dict, answers: dict[str, dict]) -> Path:
    lines = [
        "# 需人工核对的片段（网页端 AI 产物）",
        "",
        f"生成时间：{__import__('datetime').date.today()}；数据源：`web_ai_conflicts.json`、"
        "`web_ai_checklist.json`",
        "",
        "## A. 名字冲突簇（同一张脸被判成两个不同角色）",
        "",
        "同簇的片段必须**看截图判断**：如果是同一个人，把其中一个名字写进 "
        "`name_aliases.json` 归一；如果是两个人，说明其中一条判错，需修正该片段的角色名。",
        "",
    ]
    for entry in conflicts["conflicts"]:
        family, cluster = entry["family"], entry["cluster_id"]
        lines.append(f"### `{family}` 簇 {cluster}")
        lines.append("")
        lines.append(f"- 对比图：`web_ai_review/conflict_{family}_{cluster}.png`")
        lines.append("")
        lines.append("| 片段 | 当前标注 | 角色 / 演员 | 台词 | 情绪 | 截图 |")
        lines.append("|---|---|---|---|---|---|")
        for name, clips in entry["clips"].items():
            for clip_id in clips:
                info = brief(clip_id, answers)
                lines.append(
                    f"| `{clip_id}` | {name} | {info['character']} / {info['actor']} | "
                    f"{info['transcript']} | {info['emotion'][:24]} | `{info['still']}` |"
                )
        lines.append("")
    lines += [
        "## B. 孤立角色名清单（家族内只出现 1 次）",
        "",
        "这些名字没有对照可交叉验证，是残余风险最高的一批；核对要点是**截图与角色是否对得上**"
        "（造型/年龄/性别/场景）。",
        "",
        "| # | 片段 | 家族 | 角色 / 演员 | 台词 | 截图 |",
        "|---|---|---|---|---|---|",
    ]
    for index, item in enumerate(checklist["items"], 1):
        info = brief(item["clip_id"], answers)
        lines.append(
            f"| {index} | `{info['clip_id']}` | {item['family']} | "
            f"{info['character']} / {info['actor']} | {info['transcript']} | `{info['still']}` |"
        )
    path = OUT / "REVIEW.md"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    conflicts = json.loads(
        (SCRIPT_CONTEXT / "web_ai_conflicts.json").read_text("utf-8")
    )
    checklist = json.loads((CONTEXT / "web_ai_checklist.json").read_text("utf-8"))
    answers = load_answers()
    sheets = build_conflict_sheets(conflicts, answers)
    sheets += build_checklist_sheets(checklist, answers)
    review = write_review_md(conflicts, checklist, answers)
    print(
        f"冲突簇 {conflicts['totals']['conflicts']} 个、孤立名字 {checklist['totals']['isolated_names']} 条"
    )
    for path in sheets:
        print("  图:", path.relative_to(REPO))
    print("  明细:", review.relative_to(REPO))


if __name__ == "__main__":
    main()
