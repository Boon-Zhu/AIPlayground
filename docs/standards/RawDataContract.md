# 原始片段契约

领域术语以 [CONTEXT.md](../../CONTEXT.md) 为准。字段校验由 `src/data/contracts.py` 提供，不加载模型或执行媒体处理。

历史兼容模式（legacy）：片段目录包含 `video.mp4` 与非空 `transcript.txt`，允许优先使用 `audio.wav`。`context.json` 可选，历史嵌套角色概述与 JSON 字符串保留原消费行为；诊断不替代入口原有拒绝、跳过或警告策略。没有契约版本的历史数据按此模式处理。

影片严格模式（film）：契约版本为 `film-raw-v1`，要求 `video.mp4`、非空 `transcript.txt`、`context.json`。context 包含与转写完全一致的 `current_line`、字符串 `dialogue_context`、嵌套 `character_overview`；无可靠相邻台词时允许空对话上下文，不跨场次补足。角色概述必需非空 `name`、非空字符串列表 `traits`、非空 `current_emotion`，允许非空字符串 `background`、`notes`、`scene_summary`。不接受未知角色概述字段。旧 context 生成入口继续要求非空对话上下文。

影片清单登记影片来源、当前有效片段修订与相对路径、契约版本和替换关系。单独的 `provenance.json` 保存原片范围、裁剪框、文本/角色/场次证据、算法与复核来源，不混入模型输入。不支持的新契约版本明确报错。

媒体解码、实际 1～30 秒时长、音画同步、完整发音、角色对应、单人裁剪及复核状态由影片工具检查；preprocess 负责语音与 Blendshape 质量。共享字段校验不证明这些质量已通过。
