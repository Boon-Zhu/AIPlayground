"""用 agent-browser 驱动豆包网页，逐片段/逐批跑「截图 + 台词」来源识别。

两种模式：
    单片段  一次一张图（--batch-size 1，默认）
    批量    一次 N 张图，提示词强制「results 长度必须等于 N、逐张出结果」
            （解析侧同样强制：results 里少任意一个 clip_id 就继续等，不算完成）

并发：--tabs L 用 L 个浏览器标签页做「分道」，每道同一时刻只有一个对话在跑。
豆包方面建议**同时运行的对话 ≤3**，所以 L 默认 1、上限建议 3。

会话卫生（2026-09-19 事故后加的守卫，别关）：
    ① 提交前：必须落在全新会话（点侧栏「新对话」或 open /chat/ 后 pathname == /chat/）；
    ② 提交前：无已挂图片、输入框为空；
    ③ 提交后：会话 URL 必须是本轮首次出现，撞车立即中止。

用法：
    # 单片段
    python scripts/cs2_web_identify/drive.py --family cs2_video_0018
    # 批量 4 张 + 3 道并发
    python scripts/cs2_web_identify/drive.py --family cs2_video_0024 --batch-size 4 --tabs 3
    # 先试一批：只跑 1 批、跑完即停
    python scripts/cs2_web_identify/drive.py --family cs2_video_0024 --batch-size 4 --limit-batches 1

产物：data/context/cs2_video/web_ai/{family}/{clip_id}.json
      批量模式下每个片段各存一份（answer 已归一成与单片段相同的结构）
日志：data/context/cs2_video/web_ai/_run.log

注意：浏览器命令必须在沙箱外运行；不要在 exec 会话里 `nohup ... &` 起本脚本。
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import random
import re
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))

from gen_prompts import render_batch, render_single  # noqa: E402
from parse_answer import (  # noqa: E402
    TEMPLATE_TITLES,
    canonical_key,
    parse_response,
)

STILLS = REPO / "data/context/cs2_video/layer2_identify"
OUT_ROOT = REPO / "data/context/cs2_video/web_ai"
MANIFEST = STILLS / "manifest.json"
FAMILY_CLASSIFICATION = REPO / "data/context/cs2_video/family_classification.json"
LOG_PATH = OUT_ROOT / "_run.log"

HOME_URL = "https://www.doubao.com/chat/"
FINISH_MARKER = "共用时"  # 豆包工作模式跑完一轮输出「共用时 X 分 Y 秒」

ABORT_MARKERS = (
    "请选择所有符合描述",
    "拖动到下方",
    "安全验证",
    "登录以解锁",
    "算力紧张",
    "额度用完了",
    "开通豆包订阅",
    "恢复为你服务",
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
# 模型选择器 / 模型菜单（普通对话模式右下角；工作模式是「豆包 快速/自动 高」）
MODEL_WANT = "Turbo"
# 模型选择器/菜单项的文字是「豆包 快速」「豆包 2.1 Turbo」「专家」这类**短标签**；
# 早期用 /(Turbo|快速|专家|自动)/ 模糊匹配，会命中首页「为你推荐」卡片
# （例如「…自动化任务？」「快速记忆技巧」），一点就凭空多出一个会话，模型也没切成。
MODEL_TEXT_JS = """(()=>{
const re=/^(豆包\\s*)?(快速|2\\.1\\s*Turbo|Turbo|专家)$/;
const b=[...document.querySelectorAll('button')]
  .filter(e=>e.offsetParent&&re.test((e.innerText||'').trim()));
return b.length? b[b.length-1].innerText.trim():'';})()"""
HAS_MODEL_MENU = (
    "(()=>String([...document.querySelectorAll('[role=menu]')]"
    ".filter(e=>e.offsetParent).length>0))()"
)
CLICK_MODEL_JS = """(()=>{
const re=/^(豆包\\s*)?(快速|2\\.1\\s*Turbo|Turbo|专家)$/;
const b=[...document.querySelectorAll('button')]
  .filter(e=>e.offsetParent&&re.test((e.innerText||'').trim()));
const el=b[b.length-1];
if(!el) return 'nf';
const r=el.getBoundingClientRect();
['pointerdown','mousedown','pointerup','mouseup','click'].forEach(t=>{
  const E=t.startsWith('pointer')?PointerEvent:MouseEvent;
  el.dispatchEvent(new E(t,{bubbles:true,cancelable:true,composed:true,
    clientX:r.x+r.width/2,clientY:r.y+r.height/2,button:0}));});
return 'opened';})()"""
CLICK_MODEL_ITEM_JS = """(()=>{
const menu=[...document.querySelectorAll('[role=menu]')].filter(e=>e.offsetParent)[0];
if(!menu) return 'nf';
const has=e=>((e.textContent||'').includes('WANT'));
// 优先点菜单项本体（role=menuitem），退而求其次点包含该文字的叶子节点
let el=[...menu.querySelectorAll('[role=menuitem],[role=option],[data-state]')]
  .filter(e=>e.offsetParent&&has(e))[0];
if(!el){
  const leaves=[...menu.querySelectorAll('*')]
    .filter(e=>e.offsetParent&&has(e)&&e.children.length===0);
  el=leaves[leaves.length-1];
}
if(!el) return 'nf';
const r=el.getBoundingClientRect();
['pointerdown','mousedown','pointerup','mouseup','click'].forEach(t=>{
  const E=t.startsWith('pointer')?PointerEvent:MouseEvent;
  el.dispatchEvent(new E(t,{bubbles:true,cancelable:true,composed:true,
    clientX:r.x+r.width/2,clientY:r.y+r.height/2,button:0}));});
return 'ok';})()"""
# 工作模式在 /chat/，普通对话模式会重定向到 /chat（无尾斜杠），两种都算首页
ON_HOME = "(()=>String(location.pathname.replace(/\\/$/,'')==='/chat'))()"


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
        self.tab: str | None = None

    def run(self, *args: str, timeout: int = 180) -> str:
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

    def use_tab(self, tab: str) -> None:
        if self.tab != tab:
            self.run("tab", tab)
            self.tab = tab

    def tab_ids(self) -> list[str]:
        return re.findall(r"\[(t\d+)\]", self.run("tab", "list"))

    def ensure_tabs(self, count: int) -> list[str]:
        tabs = self.tab_ids()
        while len(tabs) < count:
            self.run("tab", "new", HOME_URL)
            tabs = self.tab_ids()
        return tabs[:count]

    def eval_js(self, js: str) -> str:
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


FOCUS_EDITOR_JS = """(()=>{
const ed=document.querySelector('.ProseMirror');
if(!ed) return 'nf';
ed.focus(); ed.click();
return 'ok';})()"""


def focus_editor(browser: Browser) -> bool:
    """聚焦输入框。

    不要用 `agent-browser click <sel>`：它是「先解析元素、再按坐标发真实鼠标事件」，
    开新会话时页面正好重排，坐标会漂到「为你推荐」卡片上——实测就因此点出过
    几个莫名其妙的会话。改成节点定向的 JS focus，点击永远落在这个元素上。
    """
    return browser.eval_js(FOCUS_EDITOR_JS) == "ok"


def blob_count(browser: Browser) -> int:
    return int(
        browser.eval_js(
            "(()=>String(document.querySelectorAll('img[src^=blob]').length))()"
        )
    )


def click_new_chat(browser: Browser) -> bool:
    result = browser.eval_js(
        """(()=>{
        const c=[...document.querySelectorAll('button,[role=button],a,div,span')]
          .filter(e=>e.textContent.trim()==='新对话'&&e.offsetParent);
        if(!c.length) return 'nf';
        c[0].click();
        return 'ok';
        })()"""
    )
    return result == "ok"


def is_fresh(browser: Browser) -> bool:
    state = browser.state()
    return (
        str(state.get("path", "")).rstrip("/") == "/chat"
        and int(state.get("blobs", 0)) == 0
        and int(state.get("editor", 0)) == 0
    )


def start_new_conversation(browser: Browser, attempts: int = 3) -> bool:
    for attempt in range(1, attempts + 1):
        if click_new_chat(browser) and wait_until(browser, ON_HOME, 8):
            time.sleep(1.5)
            if is_fresh(browser):
                return True
        url = HOME_URL if attempt == 1 else f"{HOME_URL}?t={int(time.time())}"
        browser.run("open", url)
        if wait_until(browser, HAS_EDITOR, 45) and wait_until(browser, ON_HOME, 15):
            time.sleep(1.5)
            if is_fresh(browser):
                return True
        log(f"  第 {attempt} 次未能进入全新会话（url={browser.state().get('url')}）")
    return False


def ensure_model(browser: Browser, want: str = MODEL_WANT) -> bool:
    """确认当前会话用的是目标模型；新会话可能回落到默认模型，所以要每批都查。"""
    time.sleep(1.5)  # 刚切到新会话时 React 可能还没 hydrate，点早了点不开菜单
    text = browser.eval_js(MODEL_TEXT_JS)
    if want in text:
        return True
    for attempt in range(1, 4):
        browser.eval_js(CLICK_MODEL_JS)
        if wait_until(browser, HAS_MODEL_MENU, 10, poll=0.5):
            clicked = browser.eval_js(CLICK_MODEL_ITEM_JS.replace("WANT", want))
            if clicked == "ok":
                time.sleep(1.5)
                text = browser.eval_js(MODEL_TEXT_JS)
                if want in text:
                    return True
                log(f"  模型未切换成功（当前「{text}」）")
            else:
                log(f"  模型菜单里没找到「{want}」（第 {attempt} 次）")
        else:
            log(f"  模型菜单未打开（第 {attempt} 次）")
        time.sleep(1.5)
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


def attach_images(browser: Browser, images: list[Path], attempts: int = 4) -> bool:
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
    browser.run("upload", "input[type=file]", *[str(p) for p in images])
    time.sleep(2 + len(images))
    return blob_count(browser) >= len(images)


def extract_with_mode(body: str, clip_ids: list[str]) -> tuple[dict | None, str | None]:
    """取回答（整块 JSON → NDJSON → 字段级抢救）。

    单片段：要带 speaker；批量：每个 clip_id 都必须有结果（少一条就继续等）。
    提示词模板自身是合法 JSON，必须拒掉。

    豆包工作模式跑完会打「共用时 X 分 Y 秒」，从那里往后切最干净；
    普通对话模式没有这个标记，直接在整段正文里找（模板会被 is_prompt_template
    和「clip_id 覆盖不全」两条规则挡掉）。
    """
    index = body.rfind(FINISH_MARKER)
    return parse_response(body[index:] if index >= 0 else body, clip_ids)


def extract_answer(body: str, clip_ids: list[str]) -> dict | None:
    return extract_with_mode(body, clip_ids)[0]


def normalize(answer: dict, clip_id: str, clip_ids: list[str]) -> dict:
    """批量结果里的单条 → 与单片段同构的 answer。"""
    if len(clip_ids) == 1:
        return answer
    entry = next(
        r
        for r in answer["results"]
        if isinstance(r, dict)
        and canonical_key(str(r.get("clip_id"))) == canonical_key(clip_id)
    )
    entry = {**entry, "clip_id": clip_id}  # 用我方编号覆盖模型可能写歪的编号
    return {
        "source": answer.get("source"),
        "source_confidence": answer.get("source_confidence"),
        "evidence": answer.get("evidence"),
        "speaker": entry.get("speaker"),
        "scene": entry.get("scene"),
        "context_json": {
            "current_line": entry.get("current_line"),
            "dialogue_context": "",
            "character_overview": entry.get("character_overview"),
        },
        "abstain": answer.get("abstain"),
        "abstain_reason": answer.get("abstain_reason"),
    }


def save(
    clip_id: str,
    status: str,
    body: str,
    conv_url: str | None,
    batch_key: str | None,
    answer: dict | None,
    parse_mode: str | None = None,
) -> None:
    family = clip_id.rsplit("_", 1)[0]
    out_dir = OUT_ROOT / family
    out_dir.mkdir(parents=True, exist_ok=True)
    if answer is not None:
        answer = fill_source(answer, family)
    payload = {
        "clip_id": clip_id,
        "family": family,
        "status": status,
        "parse_mode": parse_mode,
        "batch_key": batch_key,
        "conversation_url": conv_url,
        "image": str(STILLS / family / f"{clip_id}.jpg"),
        "answer": answer,
        "raw_body": body,
    }
    (out_dir / f"{clip_id}.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )


_CLASSIFICATION: dict | None = None


def fill_source(answer: dict, family: str) -> dict:
    """模型漏写 source 行时，用家族级已知出处回填，并标记来源。

    批量提问里 `source` 是整批共用的；豆包偶尔（尤其是快速模型）会整行漏写。
    已知出处本来就在 `family_classification.json` 里，回填比丢掉整批划算。
    """
    source = answer.get("source")
    title = source.get("title") if isinstance(source, dict) else None
    if title and title not in TEMPLATE_TITLES:
        return answer
    global _CLASSIFICATION
    if _CLASSIFICATION is None:
        _CLASSIFICATION = json.loads(FAMILY_CLASSIFICATION.read_text(encoding="utf-8"))
    known = _CLASSIFICATION.get(family, {}).get("source")
    if not known:
        return answer
    return {
        **answer,
        "source": {"title": known},
        "_source_from_family": True,
    }


def submit_batch(
    browser: Browser,
    clip_ids: list[str],
    known: str,
    batch_key: str,
    seen_urls: set[str],
) -> tuple[dict | None, str | None]:
    """在当前标签页提交一批。成功返回 (记录, None)，失败返回 (None, 原因)。"""
    images = [STILLS / c.rsplit("_", 1)[0] / f"{c}.jpg" for c in clip_ids]
    prompt = (
        render_single(clip_ids[0], known)
        if len(clip_ids) == 1
        else render_batch(clip_ids, known)
    )
    label = clip_ids[0] if len(clip_ids) == 1 else batch_key

    if not start_new_conversation(browser):
        return None, f"{label}: 无法进入全新会话，疑似复用旧会话"
    if not ensure_model(browser):
        # 宁可停下也不再「警告后继续」：快速模型不会真去联网检索，产出质量会明显偏低
        return (
            None,
            f"{label}: 无法切到「{MODEL_WANT}」模型，已停止（避免产出低质数据）",
        )
    if not attach_images(browser, images):
        return None, f"{label}: {len(images)} 张截图未全部挂上"

    if editor_len(browser) > 0:
        focus_editor(browser)
        browser.run("press", "Control+a")
        browser.run("press", "Delete")
        time.sleep(0.5)
    focus_editor(browser)
    browser.run("keyboard", "inserttext", prompt)
    time.sleep(1)
    if editor_len(browser) < len(prompt) * 0.9:
        return None, f"{label}: 提示词未进入输入框"

    browser.run("press", "Enter")
    time.sleep(4)
    # 图文错位守卫（用户 2026-09-21 反馈的网页 bug：单条消息里模型只看到图、没看到提示词）。
    # 两种表现都要拦：① 提示词还留在输入框；② 提示词没进消息、只落到侧栏「草稿」里
    # （那种情况输入框是空的，所以只查输入框会漏判）。
    check = json.loads(
        browser.eval_js(
            f"""(()=>{{
            const ed=document.querySelector('.ProseMirror');
            const edText=ed?ed.innerText:'';
            const body=document.body.innerText;
            const outside=(s)=>body.includes(s)&&!edText.includes(s);
            return JSON.stringify({{
              editorLen: edText.trim().length,
              inMessage: outside({json.dumps(clip_ids[0])}),
            }});}})()"""
        )
    )
    if int(check.get("editorLen", 0)) > 20:
        return None, f"{label}: 提示词仍留在输入框（图文错位），未随图片发出"
    if not check.get("inMessage"):
        return None, f"{label}: 提示词没进入消息（只发出去图片/落到草稿），疑似图文错位"
    body = browser.body_text()
    for marker in ABORT_MARKERS:
        if marker in body:
            return None, f"{label}: 命中中止特征「{marker}」"
    if clip_ids[0] not in body:
        return None, f"{label}: 消息未随图片发出（正文里找不到片段编号）"

    conv_url = str(browser.state().get("url"))
    if conv_url in seen_urls:
        return None, f"{label}: 复用了本轮已用过的会话 {conv_url}"
    seen_urls.add(conv_url)

    return {
        "clips": clip_ids,
        "batch_key": batch_key,
        "start": time.time(),
        "tier": 0,
        "conv_url": conv_url,
        "body": body,
        "tab": browser.tab,
    }, None


def poll_lane(browser: Browser, lane: dict, waits: list[int]) -> tuple[str, str | None]:
    """查一次这一道。返回 (状态, 原因)，状态 ∈ pending/ok/abort/timeout。"""
    body = browser.body_text()
    lane["body"] = body
    for marker in ABORT_MARKERS:
        if marker in body:
            return "abort", f"命中中止特征「{marker}」"
    answer, mode = extract_with_mode(body, lane["clips"])
    if answer is not None:
        # 普通对话模式没有「共用时」标记，要求正文不再增长再确认一次，
        # 免得在流式输出中途就按残缺答案收工。
        if lane.get("answer_len") == len(body):
            lane["answer"] = answer
            lane["mode"] = mode
            return "ok", None
        lane["answer_len"] = len(body)
    else:
        lane["answer_len"] = None
    elapsed = time.time() - lane["start"]
    while lane["tier"] + 1 < len(waits) and elapsed > waits[lane["tier"]] * 60:
        lane["tier"] += 1
        log(
            f"  {lane['batch_key']}: 已等 {waits[lane['tier'] - 1]} 分钟未完成，"
            f"延长到 {waits[lane['tier']]} 分钟"
        )
    if elapsed > waits[-1] * 60:
        return "timeout", f"超过 {waits[-1]} 分钟仍未完成"
    return "pending", None


def resolve_batches(
    batches: list[list[str]], args: argparse.Namespace
) -> list[list[str]]:
    if args.skip_existing and not args.force:
        batches = [
            [
                c
                for c in chunk
                if not (OUT_ROOT / c.rsplit("_", 1)[0] / f"{c}.json").exists()
            ]
            for chunk in batches
        ]
        batches = [chunk for chunk in batches if chunk]
    return batches


def build_batches(args: argparse.Namespace) -> list[list[str]]:
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    picked: list[str] = []
    if args.clips:
        picked = [c.strip() for c in args.clips.split(",") if c.strip()]
    if args.clips_file:
        text = Path(args.clips_file).read_text(encoding="utf-8")
        picked += [c.strip() for c in re.split(r"[,\s]+", text) if c.strip()]
    family_args = args.family.split(",") if args.family else []
    if picked:
        grouped: dict[str, list[str]] = {}
        for clip_id in picked:
            grouped.setdefault(clip_id.rsplit("_", 1)[0], []).append(clip_id)
        # --clips/--clips-file 指定的（通常是"补跑遗留"）排在前面先跑，
        # 再由 --family 指定的家族整族跑
        families = list(dict.fromkeys([*grouped, *family_args]))
    else:
        grouped = {}
        families = family_args or list(manifest)
    # 按家族分别切批：跨家族的批会把两部作品的截图混在一起，
    # 「同一个影视作品」的前提和整批共用的已知信息就都不成立了。
    batches: list[list[str]] = []
    for family in families:
        clips = grouped.get(family) or list(manifest[family]["clips"])
        batches.extend(
            clips[i : i + args.batch_size]
            for i in range(0, len(clips), args.batch_size)
        )
    return batches


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--family", help="逗号分隔的家族名；缺省=全部")
    parser.add_argument("--clips", help="逗号分隔的片段名（与 --family 二选一）")
    parser.add_argument(
        "--clips-file",
        help="片段清单文件（每行一个或用逗号分隔），便于把待补跑清单放进仓库、命令保持简短",
    )
    parser.add_argument("--batch-size", type=int, default=1, help="每批几张图")
    parser.add_argument("--tabs", type=int, default=1, help="并发分道数（建议 ≤3）")
    parser.add_argument("--limit-batches", type=int, default=0, help="最多跑多少批")
    parser.add_argument("--waits", default=None, help="等待梯度（分钟），如 10,15,20")
    parser.add_argument("--poll", type=int, default=20, help="轮询间隔秒数")
    parser.add_argument("--gap", type=int, default=25, help="同一道两批之间的间隔秒数")
    parser.add_argument("--skip-existing", action="store_true")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    if args.tabs < 1:
        parser.error("--tabs 至少为 1")
    waits = (
        [int(v) for v in args.waits.split(",") if v.strip()]
        if args.waits
        else ([10, 15, 20] if args.batch_size == 1 else [15, 25, 40])
    )
    batches = resolve_batches(build_batches(args), args)
    if args.limit_batches:
        batches = batches[: args.limit_batches]

    classifications = json.loads(FAMILY_CLASSIFICATION.read_text(encoding="utf-8"))
    browser = Browser()
    seen_urls: set[str] = set()
    tabs = browser.ensure_tabs(args.tabs)
    queue = [
        (f"{chunk[0].rsplit('_', 1)[0]}__{i:03d}", chunk)
        for i, chunk in enumerate(batches, 1)
    ]
    lane_state = {tab: None for tab in tabs}  # tab -> 正在跑的记录
    lane_next = {tab: 0.0 for tab in tabs}  # 该道下一次可提交的时刻（节流用）
    done = 0
    log(
        f"开始：{len(batches)} 批 / 每批 {args.batch_size} 张 / {len(tabs)} 道并发 / "
        f"等待梯度 {waits} 分钟"
    )

    while queue or any(lane_state.values()):
        now = time.time()
        for tab, lane in lane_state.items():
            if lane is not None or not queue or now < lane_next[tab]:
                continue
            batch_key, chunk = queue.pop(0)
            family = chunk[0].rsplit("_", 1)[0]
            known = classifications.get(family, {}).get("source") or ""
            browser.use_tab(tab)
            record, err = submit_batch(browser, chunk, known, batch_key, seen_urls)
            if err is not None:
                log(f"中止：{err}")
                return
            lane_state[tab] = record
            log(f"{batch_key}: 已提交（标签 {tab}，{len(chunk)} 张）")

        for tab in list(lane_state):
            lane = lane_state[tab]
            if lane is None:
                continue
            browser.use_tab(tab)
            status, reason = poll_lane(browser, lane, waits)
            if status == "pending":
                continue
            answer = lane.get("answer") if status == "ok" else None
            parse_mode = lane.get("mode") if status == "ok" else None
            for clip_id in lane["clips"]:
                normalized = (
                    normalize(answer, clip_id, lane["clips"]) if answer else None
                )
                save(
                    clip_id,
                    status,
                    lane["body"],
                    lane["conv_url"],
                    lane["batch_key"],
                    normalized,
                    parse_mode,
                )
            done += 1
            log(f"{lane['batch_key']}: {status}{'' if not reason else ' - ' + reason}")
            lane_state[tab] = None
            lane_next[tab] = time.time() + args.gap + random.uniform(0, 15)
            if status == "abort":
                log(f"中止：{reason}")
                return

        if any(lane_state.values()) or queue:
            time.sleep(args.poll)

    log(f"全部完成：{done} 批")


if __name__ == "__main__":
    main()
