# 首轮人工口型与标签复核清单

2026-10-10。配套[实验与梯度审计报告](vqvae-latent-gradient-round1.md)。自动诊断已完成，人工复核尚未完成。

先看 **01、05、09** 三个短片段；随后每来源的其余三段作为对照。共 12 段、29 秒。

视频左侧为原画面，右侧灰色虚线是真值、蓝线是码本向量回归预测。这里的预测来自固定诊断回归器，不是生产 Fusion Transformer。主要检查真值标签与可见嘴部及发音的一致性，不要把预测失败直接判为标签错误。

复核视频只包含完整三帧目标。01/05/09 在实际训练中还有末尾 1/1/2 个有效帧；检查这些尾帧时请另打开下面链接的原视频和消费音频。

| 编号 | 来源 | 片段 | 有效首窗口秒 | 筛选原因 |
|---:|---|---|---:|---|
| 01 | cncvs | [cncvs_s00076_001_00017](../../outputs/evidence/vqvae/vqvae_latent_prediction_round1/manual_review/01_cncvs_s00076_001_00017.mp4) | 1.60 | 短片段：补零码影响有效帧损失；检查末尾口型与长度 |
| 02 | cncvs | [cncvs_s00244_001_00021](../../outputs/evidence/vqvae/vqvae_latent_prediction_round1/manual_review/02_cncvs_s00244_001_00021.mp4) | 3.00 | 类别预测比码本向量预测差距较大；检查实际口型与标签 |
| 03 | cncvs | [cncvs_s00809_001_00035](../../outputs/evidence/vqvae/vqvae_latent_prediction_round1/manual_review/03_cncvs_s00809_001_00035.mp4) | 3.00 | 码本向量预测相对均值表现较差；排查音画配对、标签与条件缺失 |
| 04 | cncvs | [cncvs_s00076_001_00089](../../outputs/evidence/vqvae/vqvae_latent_prediction_round1/manual_review/04_cncvs_s00076_001_00089.mp4) | 2.70 | 码本向量预测相对均值较好；作为同来源对照 |
| 05 | cs2_video | [cs2_video_0054_0064](../../outputs/evidence/vqvae/vqvae_latent_prediction_round1/manual_review/05_cs2_video_0054_0064.mp4) | 1.80 | 短片段：补零码影响有效帧损失；检查末尾口型与长度 |
| 06 | cs2_video | [cs2_video_0054_0079](../../outputs/evidence/vqvae/vqvae_latent_prediction_round1/manual_review/06_cs2_video_0054_0079.mp4) | 1.90 | 类别预测比码本向量预测差距较大；检查实际口型与标签 |
| 07 | cs2_video | [cs2_video_0036_0027](../../outputs/evidence/vqvae/vqvae_latent_prediction_round1/manual_review/07_cs2_video_0036_0027.mp4) | 3.00 | 码本向量预测相对均值表现较差；排查音画配对、标签与条件缺失 |
| 08 | cs2_video | [cs2_video_0005_0014](../../outputs/evidence/vqvae/vqvae_latent_prediction_round1/manual_review/08_cs2_video_0005_0014.mp4) | 2.00 | 码本向量预测相对均值较好；作为同来源对照 |
| 09 | etk | [etk_G00012_15_13_010](../../outputs/evidence/vqvae/vqvae_latent_prediction_round1/manual_review/09_etk_G00012_15_13_010.mp4) | 1.00 | 短片段：补零码影响有效帧损失；检查末尾口型与长度 |
| 10 | etk | [etk_G00001_19_01_034](../../outputs/evidence/vqvae/vqvae_latent_prediction_round1/manual_review/10_etk_G00001_19_01_034.mp4) | 3.00 | 类别预测比码本向量预测差距较大；检查实际口型与标签 |
| 11 | etk | [etk_G00012_10_15_020](../../outputs/evidence/vqvae/vqvae_latent_prediction_round1/manual_review/11_etk_G00012_10_15_020.mp4) | 3.00 | 码本向量预测相对均值表现较差；排查音画配对、标签与条件缺失 |
| 12 | etk | [etk_G00001_07_01_009](../../outputs/evidence/vqvae/vqvae_latent_prediction_round1/manual_review/12_etk_G00001_07_01_009.mp4) | 3.00 | 码本向量预测相对均值较好；作为同来源对照 |

## 每段如何记录

1. 听到的当前台词是否由画面中的人物说出；文字是否明显转写错误。
2. 发音、闭唇、开口是否同步，是否有稳定提前或滞后；记录异常时间秒。
3. 真值 jawOpen、mouthClose、mouthPucker 等通道是否跟随可见嘴部动作，是否出现明显静止、尖峰或追踪跳变。
4. 检查画面切换、遮挡、侧脸、多人或非说话人物；首窗口有疑问时查看原媒体的前后内容。

疑似问题写“时间＋可见／可听证据”，不确定项写“无法判断”。只看了三个短片段不能外推整体标签质量。

记录表：[review.csv](../../outputs/evidence/vqvae/vqvae_latent_prediction_round1/manual_review/review.csv)；包含全部原视频、原音频、消费人声音频和 Blendshape 路径的清单：[manifest.json](../../outputs/evidence/vqvae/vqvae_latent_prediction_round1/manual_review/manifest.json)。EmotionTalk 的原始 audio.wav 与 video.mp4 分开保存，原视频内音轨不能作为复核语音。

## 原媒体与当前台词

- **01 cncvs_s00076_001_00017**：身体
  原画面：[video.mp4](../../data/raw/cncvs_s00076_001_00017/video.mp4)；消费音频：[vocals.wav](../../data/processed/B5/cncvs_s00076_001_00017/cncvs_s00076_001_00017_vocals.wav)；标签：[Blendshape](../../data/vqvae_round1_codes/B0/cncvs_s00076_001_00017/cncvs_s00076_001_00017_blendshape.npy)。
- **02 cncvs_s00244_001_00021**：所以都会笑说天主教面横叫
  原画面：[video.mp4](../../data/raw/cncvs_s00244_001_00021/video.mp4)；消费音频：[vocals.wav](../../data/processed/B5/cncvs_s00244_001_00021/cncvs_s00244_001_00021_vocals.wav)；标签：[Blendshape](../../data/vqvae_round1_codes/B0/cncvs_s00244_001_00021/cncvs_s00244_001_00021_blendshape.npy)。
- **03 cncvs_s00809_001_00035**：传统我们信息安全实际对企业来说更多的是认为这个东西是企业的一个资产你做好你的保护不让你的资产企业自身遭到
  原画面：[video.mp4](../../data/raw/cncvs_s00809_001_00035/video.mp4)；消费音频：[vocals.wav](../../data/processed/B5/cncvs_s00809_001_00035/cncvs_s00809_001_00035_vocals.wav)；标签：[Blendshape](../../data/vqvae_round1_codes/B0/cncvs_s00809_001_00035/cncvs_s00809_001_00035_blendshape.npy)。
- **04 cncvs_s00076_001_00089**：也就是在骨骼运动重力下
  原画面：[video.mp4](../../data/raw/cncvs_s00076_001_00089/video.mp4)；消费音频：[vocals.wav](../../data/processed/B5/cncvs_s00076_001_00089/cncvs_s00076_001_00089_vocals.wav)；标签：[Blendshape](../../data/vqvae_round1_codes/B0/cncvs_s00076_001_00089/cncvs_s00076_001_00089_blendshape.npy)。
- **05 cs2_video_0054_0064**：她是实打实拿那么大一个盆
  原画面：[video.mp4](../../data/raw/cs2_video_0054_0064/video.mp4)；消费音频：[vocals.wav](../../data/processed/B4/cs2_video_0054_0064/cs2_video_0054_0064_vocals.wav)；标签：[Blendshape](../../data/vqvae_round1_codes/B0/cs2_video_0054_0064/cs2_video_0054_0064_blendshape.npy)。
- **06 cs2_video_0054_0079**：这个是跟我父母对我的教育有关
  原画面：[video.mp4](../../data/raw/cs2_video_0054_0079/video.mp4)；消费音频：[vocals.wav](../../data/processed/B4/cs2_video_0054_0079/cs2_video_0054_0079_vocals.wav)；标签：[Blendshape](../../data/vqvae_round1_codes/B0/cs2_video_0054_0079/cs2_video_0054_0079_blendshape.npy)。
- **07 cs2_video_0036_0027**：今夜，是你在这里的最后一晚了
  原画面：[video.mp4](../../data/raw/cs2_video_0036_0027/video.mp4)；消费音频：[vocals.wav](../../data/processed/B4/cs2_video_0036_0027/cs2_video_0036_0027_vocals.wav)；标签：[Blendshape](../../data/vqvae_round1_codes/B0/cs2_video_0036_0027/cs2_video_0036_0027_blendshape.npy)。
- **08 cs2_video_0005_0014**：哎，这个大哥肯定是一清二楚
  原画面：[video.mp4](../../data/raw/cs2_video_0005_0014/video.mp4)；消费音频：[vocals.wav](../../data/processed/B4/cs2_video_0005_0014/cs2_video_0005_0014_vocals.wav)；标签：[Blendshape](../../data/vqvae_round1_codes/B0/cs2_video_0005_0014/cs2_video_0005_0014_blendshape.npy)。
- **09 etk_G00012_15_13_010**：你打电话了吗？
  原画面：[video.mp4](../../data/raw/etk_G00012_15_13_010/video.mp4)；消费音频：[vocals.wav](../../data/processed/B4/etk_G00012_15_13_010/etk_G00012_15_13_010_vocals.wav)；标签：[Blendshape](../../data/vqvae_round1_codes/B0/etk_G00012_15_13_010/etk_G00012_15_13_010_blendshape.npy)。
- **10 etk_G00001_19_01_034**：不不是，我我想说的是那个呃，如果我有一千万，我会捐出八百万。如果我我我现在有辆自行车，我不会它捐出去。因为我真有辆自行车，我想说的这个。
  原画面：[video.mp4](../../data/raw/etk_G00001_19_01_034/video.mp4)；消费音频：[vocals.wav](../../data/processed/B4/etk_G00001_19_01_034/etk_G00001_19_01_034_vocals.wav)；标签：[Blendshape](../../data/vqvae_round1_codes/B0/etk_G00001_19_01_034/etk_G00001_19_01_034_blendshape.npy)。
- **11 etk_G00012_10_15_020**：就普通普通朋友，就销酒的这样老同学认识的。
  原画面：[video.mp4](../../data/raw/etk_G00012_10_15_020/video.mp4)；消费音频：[vocals.wav](../../data/processed/B4/etk_G00012_10_15_020/etk_G00012_10_15_020_vocals.wav)；标签：[Blendshape](../../data/vqvae_round1_codes/B0/etk_G00012_10_15_020/etk_G00012_10_15_020_blendshape.npy)。
- **12 etk_G00001_07_01_009**：不是，我天天上班儿那么，工作那么累，我下班儿好不容易，让我先歇会儿，不行啊？
  原画面：[video.mp4](../../data/raw/etk_G00001_07_01_009/video.mp4)；消费音频：[vocals.wav](../../data/processed/B4/etk_G00001_07_01_009/etk_G00001_07_01_009_vocals.wav)；标签：[Blendshape](../../data/vqvae_round1_codes/B0/etk_G00001_07_01_009/etk_G00001_07_01_009_blendshape.npy)。
