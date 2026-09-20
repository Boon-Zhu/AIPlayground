"""从豆包「最近」列表里抢救结果：逐个打开会话 → 按片段号落盘。

用途：批量驱动被中断、或有人手动在浏览器里跑过几轮时，那些**已经跑完但没落盘**
的结果还留在会话里。本脚本按对话列表逐个打开、解析、只写还没有结果文件的片段。

用法：
    python scripts/cs2_web_identify/salvage.py --dry-run          # 只看会捞到什么
    python scripts/cs2_web_identify/salvage.py                    # 落盘
    python scripts/cs2_web_identify/salvage.py --match 影视 --match 银河补习班

注意：只做只读的 `open` 导航，不会发消息；但会改变当前标签页的页面。
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))

import drive  # noqa: E402

OUT_ROOT = REPO / "data/context/cs2_video/web_ai"
CLIP_RE = re.compile(r"cs2_video_\d{4}_\d{4}")
# 明确不是我们任务的会话标题（首页推荐卡片误点出来的）
BLOCKLIST = ("减大肚子方法", "肚子大快速瘦身方法", "手机内存清理方法", "忍住笑声的方法")


def list_conversations(browser: drive.Browser) -> list[dict[str, str]]:
    browser.run("open", drive.HOME_URL)
    time.sleep(4)
    raw = browser.eval_js(
        """(()=>JSON.stringify([...document.querySelectorAll('a[href*="/chat/"]')]
        .map(a=>({t:(a.innerText||'').trim().replace(/\\n/g,' '),h:a.getAttribute('href')}))
        .filter(x=>x.h&&/^\\/chat\\/\\d+/.test(x.h))))()"""
    )
    return json.loads(raw)


def saved(clip_id: str) -> bool:
    return (OUT_ROOT / clip_id.rsplit("_", 1)[0] / f"{clip_id}.json").exists()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--match", action="append", default=None, help="标题关键词（可多次）"
    )
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    browser = drive.Browser()
    conversations = list_conversations(browser)
    keywords = args.match or []
    candidates = [
        c
        for c in conversations
        if not any(bad in c["t"] for bad in BLOCKLIST)
        and (not keywords or any(k in c["t"] for k in keywords))
    ]
    if args.limit:
        candidates = candidates[: args.limit]
    print(f"候选会话 {len(candidates)} / 最近列表 {len(conversations)}")

    salvaged = 0
    scanned = 0
    for conv in candidates:
        browser.run("open", "https://www.doubao.com" + conv["h"])
        time.sleep(3)
        body = ""
        for attempt in range(3):
            try:
                body = browser.body_text()
                break
            except Exception as exc:  # noqa: BLE001 - 页面重时 CDP 会超时，跳过即可
                print(f"  {conv['t'][:14]:<16} 读取失败（第 {attempt + 1} 次）：{exc}")
                time.sleep(4)
        if not body:
            continue
        scanned += 1
        ids = sorted({i for i in CLIP_RE.findall(body) if not saved(i)})
        if not ids:
            continue
        answer, mode = drive.extract_with_mode(body, ids)
        has_search = "参考" in body and "篇资料" in body
        print(
            f"  {conv['t'][:14]:<16} {conv['h'][-12:]} 片段 {len(ids)} "
            f"解析={mode} 检索证据={has_search}"
        )
        if answer is None or args.dry_run:
            continue
        for clip_id in ids:
            drive.save(
                clip_id,
                "ok",
                body,
                "https://www.doubao.com" + conv["h"],
                f"{clip_id.rsplit('_', 1)[0]}__salvage",
                drive.normalize(answer, clip_id, ids),
                mode,
            )
            salvaged += 1
    print(f"扫描 {scanned} 个会话，落盘 {salvaged} 条片段")


if __name__ == "__main__":
    main()
