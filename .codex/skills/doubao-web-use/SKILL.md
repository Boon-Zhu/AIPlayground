---
name: doubao-web-use
description: 用 agent-browser 驱动豆包网页（doubao.com/chat）上传图片与文件、提问并取回复。当任务明确要求把图片或文件交给豆包网页处理，或需要豆包侧的联网检索能力时使用；只是想看图并描述内容时用自身视觉能力即可，不必绕道网页。
allowed-tools: Bash(agent-browser:*)
metadata:
  verified-env: agent-browser 0.37.1 / Chrome for Testing 153.0.8010.47 / WSL2 Ubuntu 26.04（2026-09-16）
---

# 豆包网页自动化

用 agent-browser 在豆包网页上完成「上传图片或文件 → 提问 → 取回复」。命令行通用语义（快照、点击、会话管理）见 agent-browser skill；本 skill 只记录豆包特有的部分。

## 先判断值不值得走这条路

单张图走网页的稳态成本约 1–1.5k token（含读取回复正文），与本机自身看图（约 1.5–2k）相当；调试期则高出一个量级，其中浏览器截图占一半以上。所以：

- 只是要「看看这张图里有什么」→ 直接用自身视觉能力。
- 需要豆包的联网检索或其模型版本，或要把识别挪出 agent 上下文批量跑 → 用本 skill。

豆包会主动联网搜资料，答案未必落在画面本身。要求它只描述画面时，把这句话写进提问里。

## 前置：一次性建立登录态

豆包给匿名访问的额度极低：headless 下首条消息就撞人机验证，headed 下第二条消息弹登录。固定用「可见窗口 + 持久登录态」：

```bash
export AGENT_BROWSER_SESSION=doubao
agent-browser --headed --profile ~/.agent-browser/profiles/doubao open https://www.doubao.com/chat/
```

窗口经 WSLg 显示在 Windows 桌面（本机 `DISPLAY=:0`），手机扫码登录一次即可，凭据留在 profile 目录，后续命令带同一个 `--profile` 就复用。

- 沙箱内 agent-browser 起不来：socket 目录只读，报 `Failed to create socket directory: Read-only file system (os error 30)`。所有 browser 命令都要以升级权限运行。
- 截图等临时证据别放 `/tmp`——环境重启会清空。要留档就写进仓库目录。
- headed 的 UA 是正常 `Chrome/153`，headless 是 `HeadlessChrome`；这是本机实测中验证码出现与否的差异所在，两种模式下 `navigator.webdriver` 都是 true。

## 已验证流程

每步的完成判据写在注释里；判据不成立就先走「失败分支」，不要继续往下推。

```bash
IMG=/绝对路径/frame.jpg

# 1. 打开附件菜单——豆包在此刻才动态创建 file input
agent-browser eval "(()=>{document.querySelectorAll('button')[10].click(); return 'clicked'})()"
agent-browser eval "document.querySelectorAll('input[type=file]').length"        # 期望 1

# 2. 上传——选择器必须是朴素的 input[type=file]
agent-browser upload "input[type=file]" "$IMG"
agent-browser eval "document.querySelectorAll('img[src^=blob]').length"          # 期望 ≥1，且页面出现文件名 chip

# 3. 提问——type 的签名是 type <selector> <text>
agent-browser type ".ProseMirror" "只描述画面：图中人物的表情和姿态"
agent-browser eval "document.querySelector('.ProseMirror').innerText.trim()"     # 期望非空

# 4. 发送
agent-browser press Enter

# 5. 取回复——读文本，不读像素
agent-browser eval "document.body.innerText.replace(/\s+/g,' ').slice(-800)"
```

回复一般 15–30 秒到齐。隔几秒重复第 5 步，直到正文不再变化即为完成。

## 页面结构要点

2026-09-16 在 0.37.1 + Chrome 153 上验证；豆包改版后需要重新定位。

- 输入编辑器是 tiptap：`.ProseMirror`（`contenteditable`），首选这个选择器。
- 附件入口是输入区工具栏第一个无名字按钮 `document.querySelectorAll('button')[10]`。索引会随会话状态漂移，找不到时先 `snapshot -i -c` 重新定位。
- 上传 input 在点开附件后才出现，`accept` 覆盖 `.jpg/.jpeg/.png/.webp/.pdf/.docx` 等。
- 判「图片已挂上」：`img[src^=blob]` ≥ 1，且页面出现文件名 chip。

## 失败分支

- **人机验证弹窗**（「…请选择所有符合描述的图片，并拖动到下方」）：headless 首条消息即触发；换成 `--headed` 重跑，本机实测首条直接出结果。自动完成验证属于绕过反机器人机制，交给人处理。
- **登录墙**（「登录以解锁更多功能」）：匿名额度用尽，扫码登录后重试。
- **`✗ Element not found`**：选择器或 ref 失效。`snapshot -i -c` 重新定位，别复用跨命令的 `@eN`。
- **`✗ Daemon process exited during startup`**：通常是在沙箱内运行，改用升级权限。

## 命令语义上的三个坑

- **refs 跨命令失效**：`@eN` 只在当次快照内有效，React 重渲染后即作废。稳妥做法是把快照与点击写进同一次调用，或改用 CSS 选择器。
- **`eval` 是持久 JS 上下文**：同名 `const` 第二次声明会报 `Identifier 'x' has already been declared`，一律用 IIFE 包裹。
- **`type` 是 `type <selector> <text>`**：只传文本时 CLI 把它当选择器，报 `Element not found: <你的文本>`。

自定义 `data-*` 标记配合 CLI 选择器不可靠（React 重渲染叠加定位器解析问题），改版后优先用上面列出的结构性选择器。
