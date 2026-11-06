# AI 个性化游戏中的角色表演：概念调研总览

2026-11-05。依据官方文档、制作方访谈和研究论文；未运行模型、亲测软件或对视频画面评分。机制、人工环节和案例细节见[Speech Graphics / Audio2Face 分报告](ai-character-speechgraphics-audio2face-2026-11-05.md)、[MetaHuman / iClone 分报告](ai-character-metahuman-iclone-2026-11-05.md)、[模型与 Harness 分报告](ai-character-models-harness-2026-11-05.md)。

## 1. 当前概念是什么

探索的是：**编剧 AI 随玩家选择产生内容，角色怎样把这些内容演出来。** 当前仍在早期；先前报告的客户、插件、付费交付建议不作为本次前提，也不要求沿用现有模型输入输出。模型与 Harness（表演编排和运行控制）都值得讨论，TTS 是否参与面部生成尚未决定。

现有系统已经覆盖声音到面部动画、可编辑控制、角色适配，部分还覆盖听者反应和行为协调。新的问题应具体到“如何按剧情意图表演”，不能只写成“AI 生成表情”或“给模型加一层编排”。下图只是责任讨论框架：

```mermaid
flowchart LR
    A[游戏状态与编剧 AI 产出] --> B[表演意图：由谁确定尚待讨论]
    B --> C[Harness：安排与协调]
    C --> D[模型或已有行为]
    D --> E[角色绑定与引擎]
    E --> C
    F[可选音频或语音时序] --> C
    F --> D
```

## 2. 四款工具实际上解决什么

“实时”须拆成实时生成、编辑器预览、游戏播放；“人工”须拆成角色初始化与逐句修订。下表不作质量排名。

| 系统 | 如何生成参数 | 人在哪里 | 游戏运行与确证案例 |
|---|---|---|---|
| **Speech Graphics** | SGX 用音频及可选转录，SG Com 用音频流 → 语音/声学分析 → 肌肉动态 → 角色姿态与行为库；内部完整模型未公开。[机制](https://docs.speech-graphics.com/en/sgx/4.6/speech-graphics-solutions-overview) | 每角色定义肌肉、闭合与行为；SGX 可批量首稿，再按需改标记 | SG Com 从音频流生成；SGX Runtime 播放预制动画。[Hogwarts Legacy](https://www.speech-graphics.com/client-projects/hogwarts-legacy) 使用 SGX；[Fortnite](https://www.speech-graphics.com/client-projects/facial-animation-for-fortnite) 是历史大厅语音集成 |
| **Audio2Face 系列** | 当前 Audio2Face-3D：音频与情绪 → 回归/扩散模型生成几何 → Blendshape 求解 → 角色映射。[SDK](https://github.com/NVIDIA/Audio2Face-3D-SDK/blob/main/docs/README.md) | 初始化映射与幅度；每句可调情绪并精修，不要求逐句人工才能运行 | 已有流式、停止与淡出接口；[Fort Solis](https://www.nvidia.com/en-us/geforce/news/delta-force-fort-solis-dlss-3/) 和 [Alien: Rogue Incursion](https://www.nvidia.com/en-gb/geforce/news/nvidia-ace-autonomous-ai-companions-pubg-naraka-bladepoint/) 是已发行制作采用，未确认其具体模型版本；不能推出自由对话 NPC |
| **MetaHuman Animator** | 视频/深度或音频 → 求解器 → MetaHuman 控制曲线；角色 DNA/RigLogic 再执行；各路线算法披露不完整。[音频](https://dev.epicgames.com/documentation/en-us/metahuman/audio-driven-animation) | 捕捉要演员与导演；音频可批处理；角色装配与成片润色另计 | Python 自动化运行在编辑器；5.8 平台说明标 editor-only。[Blue Dot](https://www.metahuman.com/spotlights/behind-the-scenes-on-blue-dot-metahuman-animator-brings-stunning-fidelity-to-cinematics) 是公开技术短片；[GDC 2023](https://www.youtube.com/watch?v=uAYl2rOtgM4) 是现场 demo，非游戏发行证明 |
| **iClone** | AccuLips 做声音/文本对齐与协同发音；AccuFACE 2 追踪演员；Face Puppet/Key 提供操演与修饰。[工具链](https://www.reallusion.com/iclone/live-link/unreal-engine/feature.html) | 角色映射；逐句可修口型、操演、精修；不是一个全自动模型 | Python 写键、Live Link、UE 资产输出已确认；未确认打包游戏求解服务。[Mañana Cabana](https://magazine.reallusion.com/2023/09/13/create-cablelabs-visionary-video-real-actors-meet-with-virtual-humans/672375890/) 是公开商业片；[Love Is a Championship](https://magazine.reallusion.com/2025/01/07/pitch-produce-accuface-as-the-solution-for-rapid-film-production/672376069/) 只确认制作中采用 |

MetaHuman 是角色生态，Animator 是求解工具；采用前者不证明采用后者。ARKit 系数、iClone expression、MetaHuman 控制曲线也不是同一控制空间。编辑器能生成不等于游戏内有生成 SDK。[MetaHuman Devkit](https://www.metahuman.com/devkit)、[Animator 5.8 说明](https://dev.epicgames.com/documentation/metahuman/metahuman-5-8-release-notes-in-unreal-engine)。

## 3. 最相近的研究与系统

- **KeyframeFace**：背景与情绪/动作描述 → 语义关键帧 → ARKit 系数，接近“语境怎样变成表演”；不证明已有中文台词同步能力。[论文与代码](https://github.com/wjc12345123/KeyframeFace)
- **Express4D**：真人按自然语言指令表演，研究文本到连续面部运动；输出含 ARKit、头部与眼睛旋转，接近“服从表演描述”。数据需申请，未验证复杂剧情意图。[作者项目](https://jaron1990.github.io/Express4D/)
- **Greta**：连接意图/行为表示、LLM、TTS、行为生成与执行，直接说明 Harness 已有研究积累；当前所有中断路径是否可用不能由旧演示推定。[官方仓库](https://github.com/isir/greta)

其他有用方向是 [MMHead](https://wsj-sjtu.github.io/MMHead/) 的有声/无声文本控制、[EMOTE](https://radekd91.github.io/emote.github.io/) 的发音与情绪解耦、[ReactFace](https://github.com/lingjivoo/ReactFace) 的听者反应、[BML](https://projects.cs.ru.is/projects/behavior-markup-language/wiki/Wiki) 的行为同步及 [Convai Narrative Design](https://docs.convai.com/api-docs/convai-playground/character-customization/narrative-design) 的叙事控制。输出格式、公开权重和运行条件各不相同；文本控制已有先例，仍不能据此认定整段剧情表演已解决。

## 4. Harness 的意义与已有覆盖

Harness 可以协调剧情状态、说话权、表演时序、角色映射及执行反馈，但不能预先宣称这些都是空白：SG Com 已有 listener、lookat 和可中断行为；Audio2Face 有按时间码混合/覆盖自动情绪，ACE 提供停止与播放混合。[SG Com](https://docs.speech-graphics.com/en/sg-com/5.3/what-is-sg-com)、[A2F 情绪协议](https://docs.nvidia.com/ace/audio2face-3d-microservice/latest/text/interacting/a2f-rpc.html)、[ACE 播放控制](https://docs.nvidia.com/ace/ace-unreal-plugin/2.5/ace-unreal-plugin-animation.html)。

值得辨认的是：这些执行能力由谁根据“相信谁、向谁隐瞒什么、现在想达到什么目的”来调用。若失败来自状态或时序，编排可能关键；若模型根本表现不出克制的痛苦，编排也无法补齐。哪个更重要仍是待验证判断。

## 5. TTS 保留三条路线

| 路线 | 可取之处 | 未解决的问题 |
|---|---|---|
| 实际音频参与面部生成 | 跟随最终发音、停顿与语速 | 声音未表达的隐瞒或反讽仍需额外信息 |
| 面部模型不读音频 | 可直接安排静默表演与变化 | 说话仍需词/音素时长或其他时间约束；不读波形不等于不需同步 |
| 混合 | 意图安排表演，音频或 TTS 时序约束发音 | 嘴角、下颌同时参与情绪与发音，不能简单上下半脸相加 |

这是概念比较，不作路线选择。个性化游戏可以每回合先生成再播放，也可支持播放中断；若体验要求边生成边执行，还需处理增量生成、迟到结果取消与接续。

## 6. 用“我没事”明确一个待讨论问题

受伤的人说“我没事”，可能在坦然陈述、忍痛隐瞒，也可能在安慰对方。内在痛苦、对外目标和可见动作并不相同。微笑、短暂皱眉、转身后才露出痛苦，都可能是合理导演选择；happy/sad 标签不能唯一指定它们。

本次唯一需要继续讨论的问题是：**编剧 AI 只给当前台词与故事状态，让表演系统推断怎么演；还是也明确给出“安慰对方、掩饰痛苦”等表演意图？**

前者强调从语境推断合理表演，后者强调忠实执行可表达的意图。二者会改变模型、Harness 和评价的职责；现有证据没有替我们选定其中一条。
