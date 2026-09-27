---
name: doubao-web-use
description: 用 agent-browser 驱动豆包网页（doubao.com/chat）上传图片与文件、提问并取回复。当任务明确要求把图片或文件交给豆包网页处理，或需要豆包侧的联网检索能力时使用；只是想看图并描述内容时用自身视觉能力即可，不必绕道网页。
allowed-tools: Bash(agent-browser:*)
metadata:
  verified-env: agent-browser 0.37.1 / Chrome for Testing 153.0.8010.47 / WSL2 Ubuntu 26.04
  verified-date: 2026-09-16（对话模式首验收）；2026-09-19（豆包工作模式 + 对话模式 + 会话卫生事故复盘）
---

# 豆包网页自动化

用 agent-browser 在豆包网页上完成「上传图片或文件 → 提问 → 取回复」。命令行通用语义（快照、点击、会话管理）见 agent-browser skill；本 skill 只记录豆包特有的部分。

## 0. 先选路线：豆包对话 还是 豆包工作

**同一个网址会落到两套完全不同的 UI，命令不能混用。** 入口都是 `https://www.doubao.com/chat/`：

| | **路线 A：豆包对话** | **路线 B：豆包工作** |
|---|---|---|
| 怎么进 | 匿名，或普通豆包账号 | **飞书个人版账号**登录后自动落到工作台 |
| 一眼识别 | `有什么我能帮你的吗？` + `对话/工作` 两个 tab | 左上角「豆包 工作」是不可点的标签 |
| 右下角模型 | `豆包 快速` / **`豆包 2.1 Turbo`** / `专家` | `自动 高` |
| 附件入口 | 输入区「+」→ **直接出现 file input**（无中间菜单） | 输入区「+」→ 先弹菜单，再点 **`上传文件或图片`** |
| 纯文本提问 | 正常 | **会被拒**：`算力紧张，办公能力得晚点才能用了` |
| 单轮耗时 | **约 2–3 分钟/轮**（4 张图一批） | **5–15 分钟/轮**（：1.5 / 2.2 / 9 / 13 / 14.4） |
| 完成标志 | 无专用标记 → 用「解析成功 + 正文不再增长」 | 正文出现 **`共用时 X 分 Y 秒`** |
| 额度 | 宽松（实测连续跑几十批未见限制） | 免费额度很小，容易「算力紧张」/额度用完 |
| 详见 | §2 | §3 |

**一行判断当前在哪套 UI**（选路线前先跑）：

```bash
agent-browser eval "(()=>{const t=document.body.innerText;return JSON.stringify({chat:/有什么我能帮你的吗/.test(t),work:/今天有什么工作要处理|新工作任务/.test(t),model:(t.match(/(豆包 2\.1 Turbo|豆包 快速|自动 高)/)||[])[0]})})()"
```

**飞书个人版账号登录后没有切回「对话」的入口**（2026-09-19 实测：左上角切换器 `aria-disabled="true"`，账号菜单里也没有）。想走对话模式就得**退出该账号**；想走工作模式就用飞书账号登录。两套流程的产物与解析规则不通用，切换后要同步改脚本（本仓库 `scripts/cs2_web_identify/drive.py` 两种模式都支持）。

## 1. 通用前置

```bash
export AGENT_BROWSER_SESSION=doubao
export DISPLAY=:0                      # WSLg 显示到 Windows 桌面
agent-browser --headed --profile ~/.agent-browser/profiles/doubao open https://www.doubao.com/chat/
```

- 窗口经 WSLg 显示在 Windows 桌面，需要登录时手机扫码一次，凭据留在 profile 目录，后续带同一个 `--profile` 复用。
- **登录态会掉**：页面上重新出现「登录」按钮、账号名消失就是掉了。
  2026-09-19 踩过一次：窗口被关掉后，后续命令在没有 `--profile` 的情况下起了一个
  **临时 profile 的 headless 实例**（`--user-data-dir=/tmp/agent-browser-chrome-*`），
  于是「莫名其妙掉登录」。**重开窗口要显式带 `--headed --profile <持久目录>`**，
  并用 `ps -eo args | grep profiles/doubao` 确认进程真的用了持久 profile、且没有 `--headless`。
- 沙箱内 agent-browser 起不来：socket 目录只读，报 `Failed to create socket directory: Read-only file system (os error 30)`。所有 browser 命令都要以升级权限运行。
- 截图等临时证据别放 `/tmp`——环境重启会清空；要留档就写进仓库目录。
- headed 的 UA 是正常 `Chrome/153`，headless 是 `HeadlessChrome`；本机实测里这是验证码出现与否的差异所在（两种模式 `navigator.webdriver` 都是 true）。
- **长跑别用 `nohup ... &`**：exec 会话一结束进程就被回收（日志停在半路、没有任何报错）。要在前台长会话里跑。

---

## 2. 路线 A：豆包对话（普通账号，推荐用于批量）

### 2.1 先选模型：`豆包 2.1 Turbo`

右下角模型选择器默认是 `豆包 快速`；**要联网检索就得手动切到 `豆包 2.1 Turbo`**。
实测 2.1 Turbo 一批 4 张图会真去检索（回复里带「已完成思考，参考 33 篇资料」）。

**未登录（匿名）状态下用不了 `豆包 2.1 Turbo`**（该模型要消耗额度）：点菜单项会「点不动」，
选择器始终停在 `豆包 快速`（2026-09-21 实测；同一台机器登录后一次切换成功）。
所以**批量前先确认已登录**，否则会在不知情的情况下用快速模型跑出低质数据。

选择器**会跨新会话保持**，但仍建议每批提交前查一次（换浏览器/掉登录后会回落）。
选择器与菜单都只认真实指针事件，`element.click()` 打不开：

```bash
# 读当前模型
agent-browser eval "(()=>{const b=[...document.querySelectorAll('button')].filter(e=>e.offsetParent&&/(Turbo|快速|专家)/.test(e.innerText||''));return b.length?b[0].innerText.trim():''})()"
# 打开模型菜单（先 pointerdown/mousedown/pointerup/mouseup/click 一套打全）
agent-browser eval "(()=>{const b=[...document.querySelectorAll('button')].filter(e=>e.offsetParent&&/(Turbo|快速|专家)/.test(e.innerText||''))[0];const r=b.getBoundingClientRect();['pointerdown','mousedown','pointerup','mouseup','click'].forEach(t=>{const E=t.startsWith('pointer')?PointerEvent:MouseEvent;b.dispatchEvent(new E(t,{bubbles:true,cancelable:true,composed:true,clientX:r.x+r.width/2,clientY:r.y+r.height/2,button:0}))});return 'opened'})()"
# 菜单 [role=menu] 里点含 "Turbo" 的叶子节点（同样一套事件）
```

⚠️ **选择器必须严格匹配模型标签**：模型按钮的文字是**短标签**（`豆包 快速` / `豆包 2.1 Turbo` / `专家`）。
用 `/(Turbo|快速|专家|自动)/` 这种模糊匹配会命中首页「为你推荐」卡片
（如「…自动化任务？」「快速记忆技巧分享」）——点下去不但切不了模型，还会**凭空多出一个会话**
（2026-09-27 复盘确认，之前看到的 `减大肚子方法`/`拍照翻译处理外文菜单`/`自动同步功能`
一类莫名会话就是这条路径 + 手动浏览共同造成的）。用锚定的正则，并取**最后一个**命中项
（模型选择器在输入区最右侧）：

```js
const re=/^(豆包\s*)?(快速|2\.1\s*Turbo|Turbo|专家)$/;
const b=[...document.querySelectorAll('button')].filter(e=>e.offsetParent&&re.test((e.innerText||'').trim()));
const el=b[b.length-1];   // 输入区里的模型选择器
```

**守卫（建议批量脚本都加）**：切不到目标模型就**中止**，不要「警告后继续」——
快速模型不联网检索，产出会明显偏低（实测 0047 有 20 条就是这么来的，后来整批重跑）。
另外注意：新会话刚切过去时 React 可能还没 hydrate，第一次点击常打不开菜单，
要留 1.5 秒 + 重试 3 次；点菜单项优先点 `role=menuitem` / `[data-state]` 本体。

### 2.2 单轮流程

```bash
IMG=/绝对路径/frame.jpg
PROMPT_FILE=/绝对路径/prompt.txt

# 0. 开新会话（见 §4 会话卫生）
agent-browser eval "(()=>{const c=[...document.querySelectorAll('button,[role=button],a,div,span')].filter(e=>e.textContent.trim()==='新对话'&&e.offsetParent);if(!c.length)return 'nf';c[0].click();return 'ok'})()"
# 对话模式首页 URL 是 https://www.doubao.com/chat（无尾斜杠），校验时两种都要接受

# 1. 附件：「+」直接创建 file input（没有中间菜单）
agent-browser eval "(()=>{const b=[...document.querySelectorAll('button[data-slot=\"dropdown-menu-trigger\"]')].filter(e=>(e.querySelector('svg')?.innerHTML||'').includes('M12.0005 2.25')&&e.getBoundingClientRect().width>0)[0];if(!b)return 'nf';const r=b.getBoundingClientRect();['pointerdown','mousedown','pointerup','mouseup','click'].forEach(t=>{const E=t.startsWith('pointer')?PointerEvent:MouseEvent;b.dispatchEvent(new E(t,{bubbles:true,cancelable:true,composed:true,clientX:r.x+r.width/2,clientY:r.y+r.height/2,button:0}))});return 'opened'})()"
agent-browser eval "document.querySelectorAll('input[type=file]').length"   # 期望 ≥1（会有多个，都 accept 图片）

# 2. 上传（可以一次多张：批量提问就靠这个）
agent-browser upload "input[type=file]" "$IMG"
agent-browser eval "document.querySelectorAll('img[src^=blob]').length"    # 期望 == 上传张数

# 3. 填提问——多行文本别用 type（换行会被当回车发出去），用 keyboard inserttext
agent-browser eval "(()=>{const ed=document.querySelector('.ProseMirror');if(!ed)return 'nf';ed.focus();ed.click();return 'ok'})()"
agent-browser keyboard inserttext "$(cat "$PROMPT_FILE")"

# 4. 发送
agent-browser press Enter

# 5. 取回复——读文本，不读像素
agent-browser eval "document.body.innerText"
```

**发送后必查**：`document.querySelector('.ProseMirror').innerText.trim().length` 应为 0。
若非 0，说明**这条消息只把图片发出去了、提示词没跟上**（用户 2026-09-21 反馈的网页 bug；
额度将尽/人机验证后更容易出现），此时模型只会看到图。**开新对话即恢复**。
注意：这条守卫不能靠「正文里找得到片段编号」代替——输入框内容也算在 `body.innerText` 里，会漏判。

更稳的判据是**「片段编号是否出现在输入框之外」**（也就是真的在消息里）：

```bash
agent-browser eval "(()=>{const ed=document.querySelector('.ProseMirror');const edText=ed?ed.innerText:'';const body=document.body.innerText;return JSON.stringify({editorLen:edText.trim().length,inMessage:body.includes('cs2_video_0024_0001')&&!edText.includes('cs2_video_0024_0001')})})()"
# 期望 {editorLen:0, inMessage:true}；editorLen>0 或 inMessage=false 都按错位处理（中止 + 开新对话）
```

两种错位形态都要拦：① 提示词还留在输入框；② 提示词没进消息、只落到侧栏「草稿」
（这种输入框是空的，只查输入框会漏判）。
**但会话标题变成 `图片内容` / `图片信息` 不能当判据**：2026-09-21 抽查到标题是 `图片内容`
的会话里提示词其实发出去了，只是豆包自动命名跑偏。

### 2.3 怎么判断「跑完了」

对话模式**没有** `共用时` 标记。可靠的判据是两条同时成立：

1. 能从正文里解析出**完整的**答案（批量时每个 clip_id 都有结果）；
2. **正文长度不再变化**（再查一轮确认一次），避免在流式输出中途按残缺答案收工。

等待用**三级梯度**（对话模式单轮 2–3 分钟，梯度可以短些）：`5 → 10 → 15` 分钟，
超时记 timeout 并保留原始正文。工作模式用 `10 → 15 → 20`。

### 2.4 批量提问的格式约定（很关键）

一次给多张图能显著省时间，但模型会「偷懒」和「写坏 JSON」。实测两种坏法：

1. **少写几条**：把几段合并、或写「同上」；
2. **写坏结构**：嵌套对象漏收尾括号（`scene` 没闭合就写 `character_overview`，
   4 条结果全废）；把 `cs2_video_0024_0001` 抄成 `cs2_video_0024_001`（少一个 0）。

因此提示词要同时做三件事：

- **输出纪律**：`type=clip` 的行数必须**恰好等于截图数**、顺序对应、一条都不能少；
  判不出来的也要输出（写 `unknown`）；`clip_id` 一字不差（形如 `cs2_video_0024_0001`，
  家族号 4 位 + 片段号 4 位，不要省略前导 0）。
- **用 NDJSON（每行一条独立 JSON）**，不要一个大数组：某行写坏只影响那一行。
- **字段全平铺**，不要嵌套对象（只有 traits / visual / dialogue / external 是数组）：

```jsonc
{"type":"source","title":"作品名","year":1994,"medium":"电影","series":null,"source_confidence":"high","visual":["…"],"dialogue":["…"],"external":["结论 —— 来源链接"],"abstain":false,"abstain_reason":null}
{"type":"clip","clip_id":"cs2_video_0024_0001","current_line":"台词原文","character":"角色名 或 unknown","actor":"演员名 或 unknown","basis":"凭什么认定","speaker_confidence":"high","location":"…","participants":["…"],"situation":"2–3 句","traits":["…"],"current_emotion":"…"}
```

### 2.5 解析侧的三级降级（配合上面的格式）

1. **整块 JSON**（兼容模型偶尔仍写成一个大对象）；
2. **NDJSON 逐行**：单行解析失败时，先试 **补 1–3 个右括号**再解析（实测最常见坏法就是这个）；
3. **字段级抢救**：按 `clip_id` 切段、按字段名逐个抓值，救回来的结果打 `_salvaged` 标记便于复核。

另外 **`clip_id` 要放宽匹配**：把 `cs2_video_(\d+)_(\d+)` 归一成整数再比对，
这样 `..._001` 也能对上 `..._0001`；落盘时再**用我方编号覆盖**模型写的编号。

参考实现：本仓库 `scripts/cs2_web_identify/parse_answer.py`（含 `canonical_key` / `_loads_lenient` / `to_entry`）。

---

## 3. 路线 B：豆包工作（飞书个人版账号登录后）

### 3.1 两个关键差异

1. **纯文本消息会被拒**：回 `算力紧张，办公能力得晚点才能用了。开通豆包订阅，免等待`。
   → 每次**必须带附件**（图片）一起发；带图片的提问能正常跑完。
2. **回复分两段**：进行中显示 `已处理 X 分 Y 秒`，跑完显示 **`共用时 X 分 Y 秒`**——这是判断「本轮结束」的可靠标志。

### 3.2 已验证流程

```bash
IMG=/绝对路径/frame.jpg
PROMPT_FILE=/绝对路径/prompt.txt          # 多行提示词放文件里

# 0. 开一个全新会话（见 §4，不要省）
agent-browser eval "(()=>{const c=[...document.querySelectorAll('button,[role=button],a,div,span')].filter(e=>e.textContent.trim()==='新对话'&&e.offsetParent);if(!c.length)return 'nf';c[0].click();return 'ok'})()"
agent-browser eval "location.pathname"                       # 期望 "/chat/"

# 1. 打开附件菜单——radix dropdown 只认 pointerdown，element.click() 无效
agent-browser eval "(()=>{const b=[...document.querySelectorAll('button[data-slot=\"dropdown-menu-trigger\"]')].filter(e=>(e.querySelector('svg')?.innerHTML||'').includes('M12.0005 2.25')&&e.getBoundingClientRect().width>0)[0];if(!b)return 'nf';const r=b.getBoundingClientRect();['pointerdown','pointerup','click'].forEach(t=>b.dispatchEvent(new PointerEvent(t,{bubbles:true,cancelable:true,composed:true,clientX:r.x+10,clientY:r.y+10})));return 'opened'})()"
agent-browser eval "document.body.innerText.includes('上传文件或图片')"   # 期望 true

# 2. 点菜单项，file input 此刻才被创建
agent-browser eval "(()=>{const el=[...document.querySelectorAll('div,li,button')].filter(e=>e.textContent.trim()==='上传文件或图片'&&e.offsetParent).pop();if(!el)return 'nf';el.click();return 'clicked'})()"
agent-browser eval "document.querySelectorAll('input[type=file]').length"  # 期望 1

# 3. 上传——选择器必须是朴素的 input[type=file]
agent-browser upload "input[type=file]" "$IMG"
agent-browser eval "document.querySelectorAll('img[src^=blob]').length"    # 期望 ≥1

# 4. 填提问——用 keyboard inserttext；多行文本别用 type
agent-browser eval "(()=>{const ed=document.querySelector('.ProseMirror');if(!ed)return 'nf';ed.focus();ed.click();return 'ok'})()"
agent-browser keyboard inserttext "$(cat "$PROMPT_FILE")"

# 5. 发送
agent-browser press Enter

# 6. 取回复——读文本，不读像素
agent-browser eval "document.body.innerText"
#    没跑完：正文里有「已处理 …」；跑完：正文里有「共用时 X 分 Y 秒」
```

等待用**三级梯度** `10 → 15 → 20` 分钟，超时记 timeout 并保留原始正文。
不要用固定大超时硬等，也不要用小超时反复重发。

### 3.3 取回复的两个坑

1. **`共用时` 才是完成标志**。`已处理 …` 是进行中，此时正文还在长。
2. **提示词模板本身就是合法 JSON**。按「全页扫描最后一个 `{...}`」取回答，会把**用户消息里的模板**当成回答（模板自带 `source` / `speaker` / `abstain`，能通过宽松校验）。
   正确做法：只从**最后一次 `共用时` 之后**取括号平衡的 JSON，并额外校验 `source.title != "作品名"`、`speaker.character != "角色名 或 unknown"`。

---

## 4. 通用：会话卫生（一个任务 = 一个新会话）

**事故现象**（2026-09-19）：同一张截图在两个会话里各跑了一次；另有多个片段挤进同一个会话。

**根因**（三条叠加，均已复现/定位）：

1. **`open https://www.doubao.com/chat/` 不保证开新会话**——它经常直接落回已有会话
   （实测某次 `open /chat/` 后 `location.pathname` 仍是 `/chat/38442871469604098`）。
   于是「换个 URL 就是新会话」的假设不成立：相邻片段堆进同一会话，上一张图仍留在上下文里，模型会把旧图当成「图 1」。
2. **解析器把提示词模板当回答**，于是 40 秒就判定「完成」并切走；那次被切走的会话其实还在后台继续跑。
3. **删掉误判结果后重跑同一批片段** → 同一张图被第二次提交到新会话，与前一次同时在跑——这就是「同一图片在多个会话里被识别」的直接来源。

**三道守卫**（批量前必须都做）：

| # | 时机 | 校验 |
|---|---|---|
| ① | 发送前 | 真的开了新会话：点侧栏 `新对话`（两种模式都有），或 `open /chat/` 后确认 `location.pathname` 去掉尾斜杠后等于 `/chat` |
| ② | 发送前 | 干净：`img[src^=blob]` 数量为 0、`.ProseMirror` 为空（有草稿就 `Control+a` + `Delete` 清掉） |
| ③ | 发送后 | 会话 URL 必须是**本轮首次出现**；撞上本轮用过的 URL 就立刻中止并汇报（说明复用了旧会话） |

另外：**别在误判后删结果重跑同一批片段**。要么确认上一轮已在页面上停止，要么接受那条作废、隔开时间再补。

## 5. 通用：频率与并发

- **节拍器按路线取**：对话模式约 **2–3 分钟/轮**；工作模式 **5–15 分钟/轮**。
- **同时运行的对话不要超过 3 个**；超了容易触发人机验证甚至封号。多道并发用**多标签页**
  （`tab new` / `tab t1`，同一浏览器同一登录态，比开多个 session 省一次登录）。
- 轮次之间留 25 秒以上并加随机抖动；不要连发。
- 出现人机验证 / 登录墙：**停下来交给人处理**，自动过验证属于绕过反机器人机制。

### 5.1 「随机误点」不是反检测手段

**结论：不要往这个方向做。** 我们确实观察到过脚本误点首页「为你推荐」卡片、凭空多出
几个会话（如 `减大肚子方法`），但那**不是**有效的降检测手段：

- 平台的检测主要看账号级行为/频次、设备指纹与挑战应答，**不看**你点没点推荐卡片；
  真实用户的点击是有目的的，随机误点并不更像人。
- 它反过来有害：污染「最近」列表、可能把焦点/上下文带到别的会话，
  与 §4 的会话卫生直接冲突。
- 真正有效的只有三条：**控制总量与并发（≤3）**、**放慢并加抖动**、**持久登录态 + 可见窗口**。

所以脚本里凡是「点击」都应当是**节点定向**的（`element.click()` / `element.focus()`），
不要用「先解析元素、再按坐标发鼠标事件」的写法——页面重排时坐标会漂到别的元素上。
本仓库 `drive.py` 的 `focus_editor()` 就是为此把 `.ProseMirror` 的坐标点击换成了 JS 聚焦。

## 6. 通用：失败分支

- **人机验证弹窗**（「…请选择所有符合描述的图片，并拖动到下方」）：headless 首条消息即触发；换 `--headed` 重跑。自动完成验证属于绕过反机器人机制，交给人处理。
- **登录墙 / 掉登录**（页面重新出现「登录」按钮）：扫码登录后重试；若是**窗口被关后重开**，注意必须带 `--profile`（见 §1）。
- **`算力紧张，办公能力得晚点才能用了`**：工作模式纯文本额度耗尽 → 改带图片一起发；仍不行就停下汇报（或改走对话模式）。
- **`✗ Element not found`**：选择器或 ref 失效。`snapshot -i -c` 重新定位，别复用跨命令的 `@eN`。
- **`✗ Daemon process exited during startup`**：通常是在沙箱内运行，改用升级权限。
- **日志停在半路、没有任何报错**：多半是 `nohup ... &` 起的进程随 exec 会话被回收，改用前台长会话跑。

## 7. 通用：命令语义上的坑

- **后台进程会被回收**：在 exec 会话里 `nohup cmd &`，会话一结束进程就消失（无报错、无退出码）。要长跑就在前台会话里跑。
- **坐标点击有竞态**：`agent-browser click <sel>` 是先解析元素再按坐标点，React 重排时会点歪（见 §5.1）。要确定命中就用 `eval` 做节点定向点击。
- **refs 跨命令失效**：`@eN` 只在当次快照内有效，React 重渲染后即作废。稳妥做法是把快照与点击写进同一次调用，或改用 CSS 选择器。
- **`eval` 是持久 JS 上下文**：同名 `const` 第二次声明会报 `Identifier 'x' has already been declared`，一律用 IIFE 包裹。
- **`type` 是 `type <selector> <text>`**：只传文本时 CLI 把它当选择器，报 `Element not found: <你的文本>`；且它逐字符发真实按键，**多行文本里的换行会变成回车=发送**。多行提问一律用 `keyboard inserttext`。

radix 菜单（附件入口、模型选择器）只响应真实指针事件，`element.click()` 打不开；
但菜单**项**用 `click()` 可以。自定义 `data-*` 标记配合 CLI 选择器不可靠
（React 重渲染叠加定位器解析问题），改版后优先用上面列出的结构性选择器。
