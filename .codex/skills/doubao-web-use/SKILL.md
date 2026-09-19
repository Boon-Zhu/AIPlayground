---
name: doubao-web-use
description: 用 agent-browser 驱动豆包网页（doubao.com/chat）上传图片与文件、提问并取回复。当任务明确要求把图片或文件交给豆包网页处理，或需要豆包侧的联网检索能力时使用；只是想看图并描述内容时用自身视觉能力即可，不必绕道网页。
allowed-tools: Bash(agent-browser:*)
metadata:
  verified-env: agent-browser 0.37.1 / Chrome for Testing 153.0.8010.47 / WSL2 Ubuntu 26.04
  verified-date: 2026-09-16（对话模式首验收）；2026-09-19（豆包工作模式 + 会话卫生事故复盘）
---

# 豆包网页自动化

用 agent-browser 在豆包网页上完成「上传图片或文件 → 提问 → 取回复」。命令行通用语义（快照、点击、会话管理）见 agent-browser skill；本 skill 只记录豆包特有的部分。

## 先判断值不值得走这条路

- 只是要「看看这张图里有什么」→ 直接用自身视觉能力。
- 需要豆包的**联网检索**，或要把识别挪出 agent 上下文批量跑 → 用本 skill。
- **单次任务不是秒级**：图片提问常见 **1.5–15 分钟**（2026-09-19 实测：1.5 / 2.2 / 9 / 13 / 14.4 分钟），因为工作模式会真的去联网检索。批量前按「每张 5–15 分钟」估工期，别按「15–30 秒」估。

豆包会主动联网搜资料，答案未必落在画面本身。要求它只描述画面时，把这句话写进提问里。

## 前置：一次性建立登录态

豆包给匿名访问的额度极低：headless 下首条消息就撞人机验证，headed 下第二条消息弹登录。固定用「可见窗口 + 持久登录态」：

```bash
export AGENT_BROWSER_SESSION=doubao
export DISPLAY=:0                      # WSLg 显示到 Windows 桌面
agent-browser --headed --profile ~/.agent-browser/profiles/doubao open https://www.doubao.com/chat/
```

窗口经 WSLg 显示在 Windows 桌面，手机扫码登录一次即可，凭据留在 profile 目录，后续命令带同一个 `--profile` 就复用。**登录态会过期**：某次运行后页面重新出现「登录」按钮、账号名消失，就是掉登录了，要重新扫码（点 `登录` → 「使用豆包或飞书账号登录」二维码）。

- 沙箱内 agent-browser 起不来：socket 目录只读，报 `Failed to create socket directory: Read-only file system (os error 30)`。所有 browser 命令都要以升级权限运行。
- 截图等临时证据别放 `/tmp`——环境重启会清空。要留档就写进仓库目录。
- headed 的 UA 是正常 `Chrome/153`，headless 是 `HeadlessChrome`；这是本机实测中验证码出现与否的差异所在，两种模式下 `navigator.webdriver` 都是 true。

## 两种界面：对话模式 / 豆包工作

登录前后不是同一套 UI，命令不能混用：

| | 对话模式（未登录时的 `/chat/`） | 豆包工作（飞书个人版账号登录后） |
|---|---|---|
| 入口 | `有什么我能帮你的吗？` + `对话/工作` 两个 tab | 左上角「豆包 工作」是**不可点的标签**，直接落在工作台 |
| 回复速度 | 秒级 | 5–15 分钟（真去检索） |
| 附件入口 | 输入区工具栏第一个无名字按钮（`button` 列表索引会漂移） | 输入区左下「+」：`button[data-slot="dropdown-menu-trigger"]` 且图标 path 含 `M12.0005 2.25` |
| 附件菜单 | 点了就动态创建 file input | 先弹菜单，需再点菜单项 **`上传文件或图片`** 才创建 file input |
| 备注 | 匿名额度极低 | 侧栏有 **`新对话`**；纯文本提问会被拒（见下） |

**飞书个人版账号登录后没有切回「对话」的入口**（2026-09-19 实测：左上角切换器 `aria-disabled="true"`，账号菜单里也没有）。此时按**豆包工作**模式操作。

工作模式的两个关键差异：

1. **纯文本消息会被拒**：回 `算力紧张，办公能力得晚点才能用了。开通豆包订阅，免等待`。
   → 每次**必须带附件**（图片）一起发；带图片的提问能正常跑完。
2. **回复分两段**：进行中显示 `已处理 X 分 Y 秒`，跑完显示 **`共用时 X 分 Y 秒`**——这是判断「本轮结束」的可靠标志。

## 已验证流程（豆包工作模式，2026-09-19）

每步的完成判据写在注释里；判据不成立就先走「失败分支」，不要继续往下推。

```bash
IMG=/绝对路径/frame.jpg
PROMPT_FILE=/绝对路径/prompt.txt          # 多行提示词放文件里

# 0. 开一个全新会话（见「会话卫生」，不要省）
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

# 4. 填提问——用 keyboard inserttext；多行文本别用 type（换行会被当回车发出去）
agent-browser click ".ProseMirror"
agent-browser keyboard inserttext "$(cat "$PROMPT_FILE")"
agent-browser eval "document.querySelector('.ProseMirror').innerText.trim().length"  # 期望≈原文长度

# 5. 发送
agent-browser press Enter
agent-browser eval "location.href"                          # 期望变成 /chat/<新会话 id>

# 6. 取回复——读文本，不读像素
agent-browser eval "document.body.innerText"
#    没跑完：正文里有「已处理 …」；跑完：正文里有「共用时 X 分 Y 秒」
```

等待用**三级梯度**：先等 10 分钟，没完延长到 15，再没完延长到 20，超时记 timeout 并保留原始正文。不要用固定大超时硬等，也不要用小超时反复重发。

## 取回复：两个必须知道的坑

1. **`共用时` 才是完成标志**。`已处理 …` 是进行中，此时正文还在长。
2. **提示词模板本身就是合法 JSON**。按「全页扫描最后一个 `{...}`」取回答，会把**用户消息里的模板**当成回答（模板自带 `source` / `speaker` / `abstain` 三个键，能通过任何宽松校验）。
   正确做法：只从**最后一次 `共用时` 之后**取括号平衡的 JSON，并额外校验 `source.title != "作品名"`、`speaker.character != "角色名 或 unknown"`。

本仓库 `scripts/cs2_web_identify/parse_answer.py` 是这两条规则的参考实现。

## 会话卫生：一个任务 = 一个新会话（2026-09-19 事故复盘）

**事故现象**：同一张截图在两个会话里各跑了一次；另有多个片段挤进同一个会话。

**根因**（三条叠加，均已复现/定位）：

1. **`open https://www.doubao.com/chat/` 不保证开新会话**——它经常直接落回已有会话
   （实测某次 `open /chat/` 后 `location.pathname` 仍是 `/chat/38442871469604098`）。
   于是「换个 URL 就是新会话」的假设不成立：相邻片段堆进同一会话，上一张图仍留在上下文里，模型会把旧图当成「图 1」。
2. **解析器把提示词模板当回答**（见上），于是 40 秒就判定「完成」并切走；那次被切走的会话其实还在后台继续跑。
3. **删掉误判结果后重跑同一批片段** → 同一张图被第二次提交到新会话，与前一次同时在跑——这就是「同一图片在多个会话里被识别」的直接来源。

**三道守卫**（批量前必须都做）：

| # | 时机 | 校验 |
|---|---|---|
| ① | 发送前 | 真的开了新会话：点侧栏 `新对话`（工作模式可靠入口），或 `open /chat/` 后确认 `location.pathname === "/chat/"` |
| ② | 发送前 | 干净：`img[src^=blob]` 数量为 0、`.ProseMirror` 为空（有草稿就 `Control+a` + `Delete` 清掉） |
| ③ | 发送后 | 会话 URL 必须是**本轮首次出现**；撞上本轮用过的 URL 就立刻中止并汇报（说明复用了旧会话） |

另外：**别在误判后删结果重跑同一批片段**。要么确认上一轮已在页面上停止，要么接受那条作废、隔开时间再补。

## 频率与并发

- **单个任务 5–15 分钟是常态**，把它当作节拍器：串行跑即可，不要为提速塞满队列。
- **同时运行的对话不要超过 3 个**；超了容易触发人机验证甚至封号。
- 片段之间留 25 秒以上并加随机抖动；不要连发。
- 出现人机验证 / 登录墙：**停下来交给人处理**，自动过验证属于绕过反机器人机制。

## 失败分支

- **人机验证弹窗**（「…请选择所有符合描述的图片，并拖动到下方」）：headless 首条消息即触发；换 `--headed` 重跑。自动完成验证属于绕过反机器人机制，交给人处理。
- **登录墙 / 掉登录**（页面重新出现「登录」按钮）：扫码登录后重试。
- **`算力紧张，办公能力得晚点才能用了`**：工作模式纯文本额度耗尽，改带图片一起发；仍不行就停下汇报。
- **`✗ Element not found`**：选择器或 ref 失效。`snapshot -i -c` 重新定位，别复用跨命令的 `@eN`。
- **`✗ Daemon process exited during startup`**：通常是在沙箱内运行，改用升级权限。
- **脚本日志停在半路、没有任何报错**：多半是 `nohup ... &` 起的进程随 exec 会话被回收，改用前台长会话跑。

## 命令语义上的四个坑

- **后台进程会被回收**：在 exec 会话里 `nohup cmd &`，会话一结束进程就消失（无报错、无退出码）。要长跑就在前台会话里跑。
- **refs 跨命令失效**：`@eN` 只在当次快照内有效，React 重渲染后即作废。稳妥做法是把快照与点击写进同一次调用，或改用 CSS 选择器。
- **`eval` 是持久 JS 上下文**：同名 `const` 第二次声明会报 `Identifier 'x' has already been declared`，一律用 IIFE 包裹。
- **`type` 是 `type <selector> <text>`**：只传文本时 CLI 把它当选择器，报 `Element not found: <你的文本>`；且它逐字符发真实按键，**多行文本里的换行会变成回车=发送**。多行提问一律用 `keyboard inserttext`。

radix 菜单（附件入口）只响应真实指针事件，`element.click()` 打不开；但菜单**项**用 `click()` 可以。自定义 `data-*` 标记配合 CLI 选择器不可靠（React 重渲染叠加定位器解析问题），改版后优先用上面列出的结构性选择器。
