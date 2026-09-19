"""用 agent-browser 驱动豆包网页，逐片段跑「截图 + 台词」来源识别。

每个片段必须落在**全新会话**里，否则上一轮/上一片段的图片会污染本轮判断
（2026-09-19 实测事故：`open /chat/` 有时直接落回已有会话，多个片段挤进同一会话，
同一张截图在两个会话里各跑了一次）。因此本脚本有三道守卫：

    ① 开新会话：优先点侧栏「新对话」，其次 `open /chat/`，并反复校验 URL == /chat/；
    ② 发送前校验：URL 为 /chat/、无已挂图片、输入框空；
    ③ 发送后校验：会话 URL 必须是本轮首次出现（否则说明复用了旧会话，立即中止）。

用法：
    python scripts/cs2_web_identify/drive.py --family cs2_video_0003
    python scripts/cs2_web_identify/drive.py --clips cs2_video_0003_0001 --force

等待采用三级梯度（默认 10/15/20 分钟）：单个任务常见 5–15 分钟，10 分钟没完就延长到
15，再没完延长到 20，超时记 timeout 并保留原始正文。

产物：data/context/cs2_video/web_ai/{family}/{clip_id}.json
日志：data/context/cs2_video/web_ai/_run.log

注意（2026-09-19 实测）：
- 浏览器命令必须在沙箱外运行（socket 目录只读）。
- 不要在 exec 会话里用 `nohup ... &` 起这个脚本：会话一结束进程就被回收，
  表现为日志停在半路、没有报错。用前台长会话跑，或自己配好常驻环境。
- 同时运行的对话务必 ≤3 个；本脚本默认串行（1 个）。
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import random
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))

from parse_answer import is_prompt_template, last_json_object  # noqa: E402

PROMPT_DIR = Path("/tmp/cs2_prompts")
STILLS = REPO / "data/context/cs2_video/layer2_identify"
OUT_ROOT = REPO / "data/context/cs2_video/web_ai"
MANIFEST = STILLS / "manifest.json"
LOG_PATH = OUT_ROOT / "_run.log"

HOME_URL = "https://www.doubao.com/chat/"
FINISH_MARKER = "共用时"  # 豆包工作模式跑完一轮输出「共用时 X 分 Y 秒」

# 触发即中止并汇报的页面特征（人机验证 / 登录墙 / 额度耗尽）
ABORT_MARKERS = (
    "请选择所有符合描述",
    "拖动到下方",
    "安全验证",
    "登录以解锁",
    "算力紧张",
)

PLUS_ICON = "M12.0005 2.25"
HAS_EDITOR = "(()=>String(!!document.querySelector('.ProseMirror')))()"
HAS_FILE_INPUT = (
    "(()=>String(document.querySelectorAll('input[type=file]').length>0))()"
)
HAS_PLUS = (
    "(()=>String([...document.querySelectorAll('button[data-slot=\"dropdown-menu-trigger\"]')]"
    f".filter(e=>(e.querySelector('svg')?.innerHTML||'').includes('{PLUS_ICON}')"
    "&&e.getBoundingClientRect().width>0).length>0))()"
)
HAS_MENU_ITEM = "(()=>String(document.body.innerText.includes('上传文件或图片')))()"
ON_HOME = "(()=>String(location.pathname==='/chat/'))()"


def log(message: str) -> None:
    stamp = dt.datetime.now().strftime("%H:%M:%S")
    line = f"[{stamp}] {message}"
    print(line, flush=True)
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    with LOG_PATH.open("a", encoding="utf-8") as fh:
        fh.write(line + "\n")


class Browser:
    def __init__(self) -> None:
        self.session = os.environ.get("AGENT_BROWSER_SESSION", "doubao")
        self.profile = os.environ.get(
            "AGENT_BROWSER_PROFILE",
            os.path.expanduser("~/.agent-browser/profiles/doubao"),
        )

    def run(self, *args: str, timeout: int = 120) -> str:
        cmd = [
            "agent-browser",
            "--session",
            self.session,
            "--profile",
            self.profile,
            *args,
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
        if proc.returncode != 0:
            raise RuntimeError(
                f"agent-browser {' '.join(args)} failed: {proc.stderr.strip()}"
            )
        return proc.stdout

    def eval_js(self, js: str) -> str:
        """执行 JS 并返回真正的字符串结果（eval 输出是 JSON 引号包裹的）。"""
        raw = self.run("eval", js).strip()
        try:
            value = json.loads(raw)
        except json.JSONDecodeError:
            return raw
        return value if isinstance(value, str) else json.dumps(value)

    def body_text(self) -> str:
        return self.eval_js("document.body.innerText")

    def state(self) -> dict[str, object]:
        raw = self.eval_js(
            """(()=>{const ed=document.querySelector('.ProseMirror');return JSON.stringify({
            url:location.href, path:location.pathname,
            blobs:document.querySelectorAll('img[src^=blob]').length,
            editor:(ed?ed.innerText.trim().length:0)})})()"""
        )
        return json.loads(raw)


def wait_until(browser: Browser, js: str, timeout: float, poll: float = 1.0) -> bool:
    """轮询 JS 条件直到为真；JS 需返回 'true'/'false' 字符串。"""
    deadline = time.time() + timeout
    while time.time() < deadline:
        if browser.eval_js(js) == "true":
            return True
        time.sleep(poll)
    return False


def editor_len(browser: Browser) -> int:
    return int(
        browser.eval_js(
            "(()=>String(document.querySelector('.ProseMirror')?.innerText.trim().length??-1))()"
        )
    )


def blob_count(browser: Browser) -> int:
    return int(
        browser.eval_js(
            "(()=>String(document.querySelectorAll('img[src^=blob]').length))()"
        )
    )


def click_new_chat(browser: Browser) -> bool:
    """点侧栏「新对话」。工作模式的侧栏有这一项，比 open URL 可靠。"""
    result = browser.eval_js(
        """(()=>{
        const exact=e=>e.textContent.trim()==='新对话';
        const cands=[...document.querySelectorAll('button,[role=button],a,div,span')]
          .filter(e=>exact(e)&&e.offsetParent);
        if(!cands.length) return 'nf';
        cands[0].click();
        return 'ok';
        })()"""
    )
    return result == "ok"


def is_fresh(browser: Browser) -> bool:
    state = browser.state()
    return (
        state.get("path") == "/chat/"
        and int(state.get("blobs", 0)) == 0
        and int(state.get("editor", 0)) == 0
    )


def start_new_conversation(browser: Browser, attempts: int = 3) -> bool:
    """确保当前是全新会话：URL 停在 /chat/ 且没有残留图片/草稿。"""
    for attempt in range(1, attempts + 1):
        if click_new_chat(browser) and wait_until(browser, ON_HOME, 8):
            time.sleep(1.5)
            if is_fresh(browser):
                return True
        url = HOME_URL if attempt == 1 else f"{HOME_URL}?t={int(time.time())}"
        browser.run("open", url)
        if wait_until(browser, HAS_EDITOR, 40) and wait_until(browser, ON_HOME, 15):
            time.sleep(1.5)
            if is_fresh(browser):
                return True
        log(f"  第 {attempt} 次未能进入全新会话（url={browser.state().get('url')}）")
    return False


def open_attach_menu(browser: Browser) -> None:
    browser.eval_js(
        f"""(()=>{{
        const bs=[...document.querySelectorAll('button[data-slot="dropdown-menu-trigger"]')]
          .filter(e=>(e.querySelector('svg')?.innerHTML||'').includes('{PLUS_ICON}')
                    && e.getBoundingClientRect().width>0);
        if(!bs.length) return 'nf';
        const b=bs[0], r=b.getBoundingClientRect();
        ['pointerdown','pointerup','click'].forEach(t=>b.dispatchEvent(
          new PointerEvent(t,{{bubbles:true,cancelable:true,composed:true,
            clientX:r.x+10,clientY:r.y+10}})));
        return 'opened';
        }})()"""
    )


def click_upload_item(browser: Browser) -> None:
    browser.eval_js(
        """(()=>{
        const el=[...document.querySelectorAll('div,li,button')]
          .filter(e=>e.textContent.trim()==='上传文件或图片'&&e.offsetParent).pop();
        if(!el) return 'nf';
        el.click();
        return 'clicked';
        })()"""
    )


def attach_image(browser: Browser, image: Path, attempts: int = 4) -> bool:
    """开附件菜单 → 选「上传文件或图片」→ 上传。整段流程失败会重试。"""
    for attempt in range(1, attempts + 1):
        if wait_until(browser, HAS_FILE_INPUT, 1, poll=0.5):
            break
        if not wait_until(browser, HAS_PLUS, 15):
            log(f"  附件按钮未出现（第 {attempt} 次）")
            time.sleep(2)
            continue
        open_attach_menu(browser)
        if wait_until(browser, HAS_MENU_ITEM, 6, poll=0.5):
            click_upload_item(browser)
        else:
            log(f"  附件菜单未展开（第 {attempt} 次）")
        if wait_until(browser, HAS_FILE_INPUT, 12, poll=0.5):
            break
        log(f"  附件入口第 {attempt} 次未就绪，重试")
    else:
        return False
    browser.run("upload", "input[type=file]", str(image))
    time.sleep(2)
    return blob_count(browser) >= 1


def answer_json(body: str) -> str | None:
    """只从最后一次「共用时」之后取 JSON。

    两个坑：① 提示词模板自身就是合法 JSON，全篇扫描会把用户消息当回答；
    ② 一个会话里若混进多个片段，最后一条用户消息的模板同样会被误取。
    用「共用时」把回答区切开，并配合 start_new_conversation 的守卫一起用。
    """
    index = body.rfind(FINISH_MARKER)
    if index < 0:
        return None
    candidate = last_json_object(body[index:])
    if candidate is not None:
        try:
            if is_prompt_template(json.loads(candidate)):
                return None
        except json.JSONDecodeError:
            return None
    return candidate


def ask_clip(
    browser: Browser,
    clip_id: str,
    waits_minutes: list[int],
    poll: int,
    seen_urls: set[str],
) -> tuple[str, str, str | None]:
    """跑完一个片段，返回 (状态, 正文, 会话 URL)。状态 ∈ ok/nojson/abort/timeout。"""
    image = STILLS / clip_id.rsplit("_", 1)[0] / f"{clip_id}.jpg"
    prompt = (PROMPT_DIR / f"{clip_id}.txt").read_text(encoding="utf-8")

    log(f"{clip_id}: 开新会话")
    if not start_new_conversation(browser):
        return "abort", f"{clip_id}: 无法进入全新会话，疑似复用旧会话", None
    if not attach_image(browser, image):
        return "abort", f"{clip_id}: 截图未挂上", None

    if editor_len(browser) > 0:  # 清掉可能被恢复的草稿
        browser.run("click", ".ProseMirror")
        browser.run("press", "Control+a")
        browser.run("press", "Delete")
        time.sleep(0.5)

    browser.run("click", ".ProseMirror")
    browser.run("keyboard", "inserttext", prompt)
    time.sleep(1)
    if editor_len(browser) < len(prompt) * 0.9:
        return "abort", f"{clip_id}: 提示词未进入输入框", None

    browser.run("press", "Enter")
    time.sleep(4)
    body = browser.body_text()
    for marker in ABORT_MARKERS:
        if marker in body:
            return "abort", f"{clip_id}: 命中中止特征「{marker}」", None
    if clip_id not in body:
        return "abort", f"{clip_id}: 消息未随图片发出（正文里找不到片段编号）", None

    conv_url = str(browser.state().get("url"))
    if conv_url in seen_urls:
        return "abort", f"{clip_id}: 复用了本轮已用过的会话 {conv_url}", conv_url
    seen_urls.add(conv_url)
    log(f"{clip_id}: 会话 {conv_url.rsplit('/', 1)[-1]}")

    start = time.time()
    stable = 0
    last_len = -1
    body = ""
    for tier_index, tier_minutes in enumerate(waits_minutes):
        tier_deadline = start + tier_minutes * 60
        while time.time() < tier_deadline:
            time.sleep(poll)
            body = browser.body_text()
            for marker in ABORT_MARKERS:
                if marker in body:
                    return "abort", f"{clip_id}: 命中中止特征「{marker}」", conv_url
            if answer_json(body) is not None:
                return "ok", body, conv_url
            if len(body) == last_len:
                stable += 1
                if stable >= 3 and FINISH_MARKER in body:
                    return "nojson", body, conv_url
            else:
                stable = 0
                last_len = len(body)
        if tier_index + 1 < len(waits_minutes):
            log(
                f"  {clip_id}: 已等 {tier_minutes} 分钟未完成，延长到 {waits_minutes[tier_index + 1]} 分钟"
            )
    return "timeout", body, conv_url


def save(clip_id: str, status: str, body: str, conv_url: str | None) -> None:
    family = clip_id.rsplit("_", 1)[0]
    out_dir = OUT_ROOT / family
    out_dir.mkdir(parents=True, exist_ok=True)
    candidate = answer_json(body)
    payload = {
        "clip_id": clip_id,
        "family": family,
        "status": status,
        "conversation_url": conv_url,
        "image": str(STILLS / family / f"{clip_id}.jpg"),
        "answer": json.loads(candidate) if candidate else None,
        "raw_body": body,
    }
    (out_dir / f"{clip_id}.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )


def resolve_clips(args: argparse.Namespace) -> list[str]:
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    if args.clips:
        return [c.strip() for c in args.clips.split(",") if c.strip()]
    families = args.family.split(",") if args.family else list(manifest)
    clips: list[str] = []
    for family in families:
        clips.extend(manifest[family]["clips"])
    return clips


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--family", help="逗号分隔的家族名；缺省=全部")
    parser.add_argument("--clips", help="逗号分隔的片段名")
    parser.add_argument("--limit", type=int, default=0, help="最多处理多少片段")
    parser.add_argument(
        "--waits",
        default="10,15,20",
        help="三级等待梯度（分钟），逗号分隔，超最后一档记 timeout",
    )
    parser.add_argument("--poll", type=int, default=20, help="轮询间隔秒数")
    parser.add_argument("--gap", type=int, default=25, help="片段之间的基础间隔秒数")
    parser.add_argument("--skip-existing", action="store_true")
    parser.add_argument("--force", action="store_true", help="忽略已有结果，重跑")
    args = parser.parse_args()

    waits = [int(v) for v in args.waits.split(",") if v.strip()]
    clips = resolve_clips(args)
    if args.skip_existing and not args.force:
        clips = [
            c
            for c in clips
            if not (OUT_ROOT / c.rsplit("_", 1)[0] / f"{c}.json").exists()
        ]
    if args.limit:
        clips = clips[: args.limit]

    browser = Browser()
    seen_urls: set[str] = set()
    log(f"开始：{len(clips)} 个片段，等待梯度 {waits} 分钟")
    for index, clip_id in enumerate(clips, 1):
        log(f"[{index}/{len(clips)}] {clip_id}")
        try:
            status, body, conv_url = ask_clip(
                browser, clip_id, waits, args.poll, seen_urls
            )
        except Exception as exc:  # noqa: BLE001 - 任何异常都要留档并中止
            log(f"{clip_id}: 异常终止 {exc}")
            save(clip_id, "error", str(exc), None)
            return
        save(clip_id, status, body, conv_url)
        log(f"{clip_id}: {status}")
        if status == "abort":
            log(f"中止：{body}")
            return
        if index < len(clips):
            time.sleep(args.gap + random.uniform(0, 15))
    log("全部完成")


if __name__ == "__main__":
    main()
