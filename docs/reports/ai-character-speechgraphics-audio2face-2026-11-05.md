# Speech Graphics 与 NVIDIA Audio2Face：面向 AI 个性化游戏的概念调研

调研日期：2026-11-05。本文只讨论初期概念：编剧 AI 产出当前台词/剧情信息，如何变成角色面部动画；是否同时提供表演意图待讨论，不确立产品、采购或实现路线。TTS 是否进入流程尚未决定，游戏也可能采用回合式预生成。文中“事实”来自官方文档、厂商案例和作者技术报告；“推论”是对本项目的解释。没有运行这些软件、比较同素材效果或观看页面内视频。

## 1. 先回答核心问题

**两家都远超过“声音大小控制嘴巴”，也都不能仅凭成熟的动画画面，被认定为已经解决剧情表演。** Speech Graphics 把音频分析、可编辑的肌肉系统、角色行为模式和制作工具组合起来；Audio2Face-3D 把语音与情绪条件转换成几何运动，再解算成目标绑定能消费的权重。二者都有外部导演控制入口，不必把所有表演信息都寄托在音频自动推断上。[Speech Graphics 技术总览](https://docs.speech-graphics.com/en/sgx/4.6/speech-graphics-solutions-overview)、[Audio2Face-3D SDK](https://github.com/NVIDIA/Audio2Face-3D-SDK/blob/main/docs/README.md)

**Harness 也不是空白市场。** SG Com 已有听者角色、行为模式映射、idle、同步播放等功能；NVIDIA 有情绪覆盖、角色停止和动画混合接口。值得讨论的差别是：游戏如何根据关系、隐瞒、说服、冲突与玩家选择，持续决定角色此刻“想让别人看到什么”，再选择已有控制能力或生成更细的运动，而不是泛称“模型外面加一层编排”。[SG Com Roles](https://docs.speech-graphics.com/en/sg-com/5.3/sg-com-roles)、[ACE Character Animation](https://docs.nvidia.com/ace/ace-unreal-plugin/2.5/ace-unreal-plugin-animation.html)

## 2. 名称与版本必须拆开

| 名称 | 在链路中的位置 | 不能混同的概念 |
|---|---|---|
| SGX | 音频文件到面部动画的制作套件：Producer 批处理、Director 时间线编辑、Studio 角色适配 | 自动初稿不等于最终无人工动画 |
| SGX Runtime | SGX 4.6 新增；编译、压缩并在引擎同步播放已生成的 SGX 动画 | “Runtime”不意味着运行时从新音频生成动画 |
| SG Com | 音频流驱动的实时 SDK；Engine 生成、Player 缓冲/解码/播放，复用 SGX 角色配置 | 与 SGX Runtime 的输入和工作阶段不同 |
| Rapport | 基于 SG Com 的交互角色平台，组合语音与对话技术 | 不能把 Rapport 的完整系统能力都归给 SGX 模型 |
| 旧 Omniverse Audio2Face 应用 | OpenUSD 桌面制作/预览工具；音频驱动网格，支持转换、导出与实时使用 | 旧应用、当前 SDK、云微服务并非同一个交付物 |
| Audio2Face-3D 模型 / SDK / 插件 | 模型负责运动推断；SDK 负责推理和处理；插件连接 Maya/Unreal 等制作或运行环境 | 核心模型输出几何与最终 ARKit 通道之间还有求解和映射 |
| NVIDIA ACE | 语音、语言、动画与集成组件的更大集合 | 某游戏采用 ACE 不足以证明采用 Audio2Face；采用 A2F 也不等于生成式 NPC |

来源：[SGX 4.6 说明](https://docs.speech-graphics.com/en/sgx/4.6/what-is-sgx)、[SGX Runtime 发布说明](https://www.speech-graphics.com/news/whats-new-in-sgx-46)、[SG Com 架构](https://docs.speech-graphics.com/en/sg-com/5.3/engines-and-players)、[产品总览](https://docs.speech-graphics.com/en/sgx/4.6/speech-graphics-solutions-overview)、[旧 Omniverse 应用](https://www.nvidia.com/en-us/omniverse/apps/audio2face.md/)、[NVIDIA 开源发布](https://developer.nvidia.com/blog/nvidia-open-sources-audio2face-animation-model/)、[ACE 官方发布](https://nvidianews.nvidia.com/news/nvidia-ace-for-games-sparks-life-into-virtual-characters-with-generative-ai)。

**日期边界：** Speech Graphics 首页把 SGX 4.6 公告列为 2026-09-14；NVIDIA 开源公告是 2025-09-24。SG Com 本次访问到 5.3 文档及 5.3.1 发布说明，但页面没有各版本发布日期，因此只将其视为本日可访问的文档快照，不倒推出某项功能何时首发。GitHub `main` 和 `latest` 文档也是可变来源；具体接口以文中所列版本为准，不把不同年代示例混成一个当前 SDK 契约。[Speech Graphics 首页](https://www.speech-graphics.com/)、[SG Com Release Notes](https://docs.speech-graphics.com/en/sg-com/5.3/sg-com-release-notes)

## 3. Speech Graphics 如何产生参数

### 3.1 输入到引擎的完整链路

```text
SGX：音频文件 + 可选逐字转录 + 可选导演标记
  → 声学分析 / 有转录时的语音分析
  → 发音运动 + 非语言行为控制
  → 肌肉动态系统
  → 角色配置中的肌肉姿态、闭合姿态与目标绑定
  → 动画文件 / 编译后的 SGX 动画
  → Maya / Unreal / 游戏播放系统

SG Com：音频流 + 外部角色状态/控制
  → Engine 生成肌肉与行为动画
  → Player 缓冲、解码、按时间采样
  → 已配置的角色绑定
  → Unreal / Unity 集成或应用自身的播放系统
```

上图是官方组件关系的归纳，不是逆向得到的内部网络架构。[SGX Processing](https://docs.speech-graphics.com/en/sgx/4.3/audio-to-motion-processing)、[Character Setup](https://docs.speech-graphics.com/en/sgx/4.6/character-control-file)、[SG Com Engines and Players](https://docs.speech-graphics.com/en/sg-com/5.3/engines-and-players)

**口型机制披露到什么程度：** SGX 明确区分 phonetic 与 acoustic 两路。前者利用音频和转录，后者只需音频；转录不存在、缺少语言模块或语音分析置信度低时，可切换到 acoustic。官方称其结合音频分析、神经网络与肌肉动态模拟，但没有在这些公开文档中给出足以复现的完整网络、训练数据或权重，不能进一步猜成某种 Transformer 或某个固定音素分类器。[Audio-to-Motion Processing](https://docs.speech-graphics.com/en/sgx/4.3/audio-to-motion-processing)

**肌肉不是一张音素口型表。** 官方将 muscle 定义为类似 FACS action unit 的独立可控运动，每个有动态属性；多个肌肉协作实现发音目标，再转为姿态权重。其肌肉集合可扩展，包含舌、头部和呼吸等，不能直接等同 FACS，更不能天然等同 ARKit 52。[Introduction to Muscles](https://docs.speech-graphics.com/en/sgx/4.6/introduction-to-muscles)

**非语言行为有很强的人工设计成分。** behavior mode 是角色自定义的行为类别，其中放入多种由肌肉组成的 expression；系统在类别内选择、定时、混合并根据声音强度调整。角色可以有疲惫、挣扎、友善等模式，且可以有自身不对称习惯。这说明“自动情绪动画”可以建立在人工创作的角色表演库上。[Behavior Modes](https://docs.speech-graphics.com/en/sgx/4.6/behavior-modes)

**绑定层是真实工作。** 角色 `.k` 配置包含目标绑定、neutral pose、肌肉、闭合姿态与行为模式；动画目标可为 Blendshape 权重、骨骼变换或 UI 控件。官方当前流程要求从 Maya 定义肌肉，再由 Studio 工具继续编辑；厂商可提供初始化服务。不是导入任意头像就自动得到同质量结果。[Character Setup Process](https://docs.speech-graphics.com/en/sgx/4.6/character-control-file)、[Animation Targets](https://docs.speech-graphics.com/en/sgx/4.6/animation-targets)

### 3.2 人工发生在什么时候

| 阶段 | 人工或游戏团队工作 | 自动化已有能力 |
|---|---|---|
| 每个角色初始化 | 准备最终 rig；定义肌肉、闭合、行为库；调角色习惯并检查形变 | 配置可复用；不必逐句重新适配 |
| 每句制作（SGX） | 可以选择校正转录、编辑对齐/行为/强度、回看关键剧情段落 | Producer 批量生成；Director 可重处理和预览；没有“每句必须手调”的要求 |
| 运行时（SG Com） | 程序决定角色/听者身份、目标行为、何时切换；应用处理网络与音频播放时钟 | 自动口型、声音事件、行为生成、Player 插值与缓冲 |

依据：[SGX 工具分工](https://docs.speech-graphics.com/en/sgx/4.6/what-is-sgx)、[角色初始化](https://docs.speech-graphics.com/en/sgx/4.6/character-control-file)、[实时职责](https://docs.speech-graphics.com/en/sg-com/5.3/engines-and-players)。厂商没有公布一个可泛化的“每分钟人工修正时间”，本次也没有实测。

### 3.3 SG Com 已经做了哪些 Harness 工作

- **外部控制：** 可显式选行为模式，或把声音检测出的 positive、negative、laugh、effort 等映射到角色模式；也可控制强度、速度、眨眼频率等。negative 本身涵盖悲伤到愤怒，具体呈现仍依赖映射。[Behavior Controls](https://docs.speech-graphics.com/en/sg-com/5.3/sg-com-behavior-controls)
- **听者：** listener role 对输入语音生成无口型的非语言反应。开发者可让友善者共情，也可把说者愤怒映射为听者害怕；这不是自动证明它理解了两人的敌友关系。[SG Com Roles](https://docs.speech-graphics.com/en/sg-com/5.3/sg-com-roles)
- **注视与打断：** 当前功能页列出眼、头、躯干协调的 lookat，以及可实时打断的行为。它们是执行能力，游戏何时看向谁、何时打断仍需调用方决定。[SG Com 功能](https://docs.speech-graphics.com/en/sg-com/5.3/what-is-sg-com)
- **同步：** Engine/Player 已处理一部分时序，但应用仍要输送数据并按音频时间驱动播放；idle 也会推进动画时间。厂商的 50 ms 是组件处理延迟口径，不能当成“玩家发言到 AI 回复”的端到端时延。[Engines and Players](https://docs.speech-graphics.com/en/sg-com/5.3/engines-and-players)

### 3.4 已采用案例与观察入口

| 案例 | 一手证据及边界 | 对概念的意义 |
|---|---|---|
| **Hogwarts Legacy，2023 已发行** | 官方客户案例明确 SGX、8 种语言；制作管线将文本工具、临时语音、动画、Unreal 串联，亦保留人工标记转录及变更报告。没有证据说游戏运行时每个 NPC 都自由生成对话。[案例](https://www.speech-graphics.com/client-projects/hogwarts-legacy) | 已有“编写文本后快速在游戏内看到角色演出”的生产系统；自动化管线本身也有成熟先例 |
| **Fortnite 大厅语音社交，历史实际集成** | 官方明确 SG Com，Epic 与厂商共同配置符合美术风格的角色脸；合作自 2018。只证明大厅语音场景，不能外推为所有 NPC、Darth Vader 体验或今天仍默认启用。[案例](https://www.speech-graphics.com/client-projects/facial-animation-for-fortnite) | 玩家声音实时驱动角色并非新概念；初始化和集成仍要人工 |
| **Still Wakes the Deep，2024 已发行** | 官方明确 SGX、MetaHuman 与 Unreal 的对白口型生产；团队称短时间得到全游戏可用版本。这是厂商转述的客户结果，不是本项目效率估算。[案例与片段入口](https://www.speech-graphics.com/client-projects/still-wakes-the-deep) | 小团队可依靠既有工具获得实用初稿，但其叙事表演不是只由模型独立创造 |

上述页面包含截图、视频或片段入口。本次仅核验页面文字，不作口型、自然度或细腻程度的视觉评分。

## 4. NVIDIA Audio2Face 如何产生参数

### 4.1 模型、求解器和角色动画分别负责什么

```text
语音音频 ───────────────────┐
Audio2Emotion 自动情绪 ─┐   │
外部指定情绪/时间曲线 ──┴→ 情绪条件
                           ↓
                  Audio2Face-3D 模型
                           ↓
                皮肤/舌几何、颌与眼运动
                           ↓
                后处理 + Blendshape 求解
                           ↓
              目标角色 pose/曲线映射与混合
                           ↓
           Maya 烘焙/编辑 或 Unreal 实时播放
```

SDK 公布回归和扩散两种模型路径，输出包含皮肤、舌、颌、眼运动；几何结果可进一步通过求解器转换成 Blendshape 权重。它还提供批处理、流式累积和制作时的交互调整执行方式。因此“等整个回合生成完再播放”同样成立，不要求游戏一开始就承诺边说边生成。[SDK 文档](https://github.com/NVIDIA/Audio2Face-3D-SDK/blob/main/docs/README.md)

2025 技术报告进一步披露 v2.3 回归网络与 v3.0 扩散网络：前者结合声学特征与 Wav2Vec 2.0，后者生成连续运动；发音辅助监督有助于口型，但不能概括为“逐音素查 ARKit 表”。报告将自然语言控制情绪/面部运动放在实验章节，不能据此声称发布接口已经理解完整剧情。[NVIDIA 作者技术报告，§2、§4、§9](https://arxiv.org/html/2508.16401v1)

**输出 52 个同名通道仍不能省掉角色适配。** ACE Unreal 文档要求目标角色有对应的 pose asset；MetaHuman 还需要处理默认 MouthClose 动画冲突，并提供 A2F 专用映射资产。这是“通道格式兼容”不等于“视觉效果等价”的直接证据；头部、身体、舞台注视也不能靠 ARKit 52 全包。[ACE Character Animation](https://docs.nvidia.com/ace/ace-unreal-plugin/2.5/ace-unreal-plugin-animation.html)

### 4.2 自动情绪与外部情绪覆盖

Audio2Emotion 负责从声音推断情绪；A2F 接口也接受外部情绪。版本化 gRPC 文档允许情绪带有相对音频起点的 time code，并用 `preferred_emotion_strength` 调整外部与自动情绪的混合：0 偏向自动结果，1 使用外部情绪。支持的是一组具名情绪强度，如 joy、pain、sadness 等，不是任意剧情目标。[gRPC 情绪协议](https://docs.nvidia.com/ace/audio2face-3d-microservice/latest/text/interacting/a2f-rpc.html)

Maya 插件也把自动与手动情绪混合、总体强度分开呈现，说明它不是只有“听声音，用户无法干预”这一条路径。[Maya 情绪参数](https://docs.nvidia.com/ace/maya-ace/1.2/texts/userinterface.html)

**推论：** 外部情绪可以让同一音频呈现不同的显性情绪，甚至安排句内变化；但“掩饰痛苦以安慰对方”还包括痛苦何时泄露、笑容是否违心、看谁、停顿多久等关系与行动。把 joy 和 pain 混合，并不能自动证明观众会读出这个意图。文本条件研究也不等于已经解决长程剧情状态与多角色导演。

### 4.3 人工与运行时责任

| 阶段 | 人工或游戏团队工作 | 已有能力 |
|---|---|---|
| 每个角色初始化 | 准备 rig、pose asset、曲线映射和幅度；处理与原动画的冲突 | 官方参考角色、MetaHuman 映射及 Maya/UE 集成可减少基础工作 |
| 每句制作 | 准备录音或 TTS；可指定情绪曲线、调参数、烘焙后精修 | 音频自动生成及自动情绪可以给首稿；人工编辑不是模型运行前提 |
| 运行时 | 游戏决定发言人、状态、情绪指令和打断时机；统筹 TTS、动画及世界状态 | UE 插件能接入音频、播放动画、停止角色、向 neutral 淡出；不必重写所有播放设施 |

依据：[SDK 执行方式](https://github.com/NVIDIA/Audio2Face-3D-SDK/blob/main/docs/README.md)、[Maya 参数](https://docs.nvidia.com/ace/maya-ace/1.2/texts/userinterface.html)、[UE 角色播放](https://docs.nvidia.com/ace/ace-unreal-plugin/2.5/ace-unreal-plugin-animation.html)、[Fort Solis 的后续精修](https://www.nvidia.com/en-us/geforce/news/delta-force-fort-solis-dlss-3/)。

A2F 本身不是完整对话系统。ACE 的 Animation Graph 可以管理和混合动画状态，UE 插件亦有取消/停止接口；它们没有因此自动决定角色的剧情行动。甚至“取消生成”和“立刻停止播放已缓冲动画”也不是同一操作，公开插件说明专门区分了相关行为。[Animation Pipeline](https://docs.nvidia.com/ace/animation-pipeline/latest/docker-with-unreal-renderer.html)、[Audio2Face 接入与取消](https://docs.nvidia.com/ace/latest/workflows/kairos/ace-unreal-plugin-audio2face.html)

### 4.4 已采用案例与演示边界

| 案例 | 证据强度 | 具体使用与不能外推的部分 |
|---|---|---|
| **Fort Solis，2023 已发行** | NVIDIA 2023-08-29 发售后说明 | 明确 Audio2Face 从音频生成面部动画，之后在行业制作工具中继续精修；是生产管线采用，不能说自由对话 NPC 或零人工。[发布文章与视频入口](https://www.nvidia.com/en-us/geforce/news/delta-force-fort-solis-dlss-3/) |
| **Alien: Rogue Incursion，已发行 PCVR / PSVR2 版本** | NVIDIA 2025-01-06 明确 available now | 明确人形幸存者采用 Audio2Face，根据演员录制台词产生面部动画；不将其等同 Evolved Edition，也不说所有角色自由生成对白。[官方章节与视频入口](https://www.nvidia.com/en-gb/geforce/news/nvidia-ace-autonomous-ai-companions-pubg-naraka-bladepoint/) |
| **Mecha BREAK，2024 ACE showcase** | 官方明确 Audio2Face-3D NIM，但证据场景是演示 | 该演示有机械师对话、LLM、ASR、云 TTS 和本地动画；此页面不能证明后来的发售版本包含全部展示功能。[showcase](https://www.nvidia.com/en-us/geforce/news/gfecnt/20248/mecha-break-nvidia-ace-nims-rtx-pc-laptop-games-apps/) |
| **Kairos / Jin 拉面店，2023 技术演示** | 官方明确 Convai + Riva + NeMo + Audio2Face + UE5 | 能观察完整对话角色链路；不是独立发售游戏，也不是 A2F 单组件能力。[演示说明](https://developer.nvidia.com/blog/generative-ai-sparks-life-into-virtual-characters-with-ace-for-games/) |

补充线索：2025 开源公告还明确提到 *F1 25*、*Alien: Rogue Incursion Evolved Edition* 与 *Chernobylite 2* 的采用。本文没有进一步核验每个版本的发布范围，因此不用它们替代上面两个已核实的发行案例。[NVIDIA 开源公告](https://developer.nvidia.com/blog/nvidia-open-sources-audio2face-animation-model/)

## 5. 对“编剧 AI 驱动面部动画”的实际意义

下面是**概念推论，不是已验证能力或决定采用的方案**。

| 概念问题 | 已有组件能够承接什么 | 仍需项目决定什么 |
|---|---|---|
| 编剧 AI 只输出当前台词 | 两家主要动画路径都可承接语音音频；SGX 还可用转录辅助 | 是否加入 TTS；若完全没有音频，本文这些主要路径就不能直接当作纯文本动画器 |
| 编剧 AI 另给“显性情绪” | SG 行为模式、A2F 情绪条件可接外部指令 | 标签与幅度如何从剧情产生，如何随角色变化 |
| 编剧 AI 给“安慰、欺骗、压抑” | 可以尝试翻译成已有模式、情绪时间曲线和动画混合 | 这些行动如何可见、是否需要额外运动生成；不能直接把意图当作模型已支持的控制维度 |
| 另一角色正在听 | SG Com 已有 listener 执行层；ACE 可以结合动画状态管理 | 听者理解了什么、相信谁、什么时候反应；同一种声音可能需要相反反应 |
| 回合式生成 | 允许先得到完整语音与动画，再一起播放；制作工具/SDK 都有相关路径 | 允许等多久、是否预生成候选、如何在玩家改变选择后废弃旧结果 |
| 连续交互 | 已有流式音频、缓冲、播放、部分打断设施 | 何时中断、接续什么、怎样维护角色状态与音画一致性 |

以“我没事”为例，**需要先区分当前台词、角色内在状态、对外表演目标**：真正轻松、忍痛隐瞒、故作镇定安慰对方可以使用同一句话。已有组件能被导演，但没有证据保证“pain=0.4、joy=0.3”就会被观众理解为第三种含义。SG 的自定义行为库可以人工塑造这种风格；A2F 可以按时间改变情绪并在目标 rig 上调整；哪一种足够，最终取决于给定角色和场景下可见的演出效果。

因此目前更有价值的概念问题是：**我们想让 AI 决定的是情绪类别，还是角色为达成目标而选择的表演？** 若是后者，Harness 的候选职责应具体到剧情状态→表演意图→时间安排→组件控制→角色动画，而不是预先承诺必须自研全部底层，也不是仅靠调用成熟模型就认为问题已解决。还需要比较这些职责中已有平台已完成的部分。

## 6. 本次仍不知道什么

1. 两家在相同中文、同一角色、相同表演意图下的可见质量和剩余人工量；本次只有一手机制与案例核验。
2. Speech Graphics 专有内部模型的完整结构、训练语料与效果边界；公开的肌肉/行为解释不能代替复现信息。
3. SG Com 5.3 各功能的准确首次发布日期；本文保留当前访问快照，未做历史网页归档验证。
4. A2F 不同模型、插件和微服务版本对于复杂情绪混合的实际一致性；情绪接口存在不等于复杂表演验收通过。
5. TTS 韵律和面部导演冲突时如何仲裁；在是否采用音频尚未确定前，不应把声音路径写死。
6. 完整 AI 游戏中的长期关系、剧情约束、听者认知及玩家打断是否由一个系统一致执行；案例中的成熟动画不能独立证明这一点。

本报告仅新增研究文档，未下载模型、运行训练、修改推理代码或作出产品化决议。
