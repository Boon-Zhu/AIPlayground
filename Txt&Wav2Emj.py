import torch
import torch.nn as nn
import torch.nn.functional as F
import math
from transformers import BertModel, BertTokenizer, AutoTokenizer, AutoModel

class PositionalEncoding(nn.Module):
    """位置编码，保持时序信息"""
    def __init__(self, d_model, max_len=5000):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer('pe', pe.unsqueeze(0))
        
    def forward(self, x):
        return x + self.pe[:, :x.size(1)]


class DramaTextEncoder(nn.Module):
    """
    剧情文本编码器：理解对话语义、情感、角色意图
    支持两种模式：实时字幕流 / 完整剧本预分析
    """
    def __init__(
        self,
        model_name='bert-base-chinese',  # 中文剧情用bert-base-chinese，英文用roberta-base
        freeze_layers=10,  # 冻结前10层，只微调最后2层
        emotion_dim=8,
        intent_dim=16
    ):
        super().__init__()
        
        # 加载预训练BERT
        self.bert = BertModel.from_pretrained(model_name)
        self.tokenizer = BertTokenizer.from_pretrained(model_name)
        
        hidden_size = self.bert.config.hidden_size  # 768
        
        # 冻结底层
        for param in self.bert.embeddings.parameters():
            param.requires_grad = False
        for i, layer in enumerate(self.bert.encoder.layer):
            if i < freeze_layers:
                for param in layer.parameters():
                    param.requires_grad = False
        
        # 剧情理解头：从文本提取结构化信息
        self.emotion_head = nn.Sequential(
            nn.Linear(hidden_size, 256),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(256, emotion_dim)  # 情感分类：开心、悲伤、愤怒、惊讶等
        )
        
        self.intent_head = nn.Sequential(
            nn.Linear(hidden_size, 256),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(256, intent_dim)   # 意图识别：提问、命令、安慰、嘲讽等
        )
        
        # 情感强度回归
        self.intensity_head = nn.Sequential(
            nn.Linear(hidden_size, 128),
            nn.ReLU(),
            nn.Linear(128, 1),
            nn.Sigmoid()
        )
        
        # 角色状态嵌入（可学习）
        self.character_embed = nn.Embedding(10, 64)  # 支持10个不同角色
        
    def encode(self, text, character_id=None):
        """
        编码单句文本
        text: str 或 List[str]
        character_id: (batch,) 角色ID
        """
        # Tokenize
        inputs = self.tokenizer(
            text if isinstance(text, list) else [text],
            return_tensors='pt',
            padding=True,
            truncation=True,
            max_length=128
        )
        inputs = {k: v.to(self.bert.device) for k, v in inputs.items()}
        
        # BERT编码
        outputs = self.bert(**inputs)
        pooled = outputs.pooler_output  # (batch, 768)
        sequence = outputs.last_hidden_state  # (batch, seq_len, 768)
        
        # 提取语义特征
        emotion_logits = self.emotion_head(pooled)      # (batch, 8)
        intent_logits = self.intent_head(pooled)        # (batch, 16)
        intensity = self.intensity_head(pooled)         # (batch, 1)
        
        # 角色嵌入
        char_feat = torch.zeros_like(pooled[:, :64])
        if character_id is not None:
            char_feat = self.character_embed(character_id)
        
        # 组合特征
        drama_feature = torch.cat([
            pooled,           # 768 - 语义
            emotion_logits,   # 8   - 情感
            intent_logits,    # 16  - 意图
            intensity,        # 1   - 强度
            char_feat         # 64  - 角色
        ], dim=-1)  # (batch, 857)
        
        return {
            'drama_feature': drama_feature,
            'emotion_logits': emotion_logits,
            'intent_logits': intent_logits,
            'intensity': intensity,
            'sequence_output': sequence,  # 用于细粒度词级对齐
            'attention_mask': inputs['attention_mask']
        }
    
    def encode_script(self, script_lines, timestamps):
        """
        编码完整剧本，带时间戳信息
        script_lines: List[str] 剧本各行
        timestamps: List[Tuple[float, float]] 每行的开始结束时间(秒)
        """
        results = []
        for line, (start, end) in zip(script_lines, timestamps):
            encoded = self.encode(line)
            encoded['start_time'] = start
            encoded['end_time'] = end
            results.append(encoded)
        return results


class TemporalAligner(nn.Module):
    """
    将离散的剧情文本特征对齐到连续的音频时间轴
    """
    def __init__(
        self,
        text_feat_dim=857,      # drama_feature维度
        audio_fps=50,           # 音频特征帧率
        anticipation_frames=10,  # 提前10帧(200ms)开始表情变化
        decay_frames=15          # 结束后15帧(300ms)衰减
    ):
        super().__init__()
        self.audio_fps = audio_fps
        self.anticipation = anticipation_frames
        self.decay = decay_frames
        
        # 可学习的对齐参数
        self.anticipation_net = nn.Sequential(
            nn.Linear(text_feat_dim, 128),
            nn.ReLU(),
            nn.Linear(128, 1),
            nn.Sigmoid()
        )
        
        self.decay_net = nn.Sequential(
            nn.Linear(text_feat_dim, 128),
            nn.ReLU(),
            nn.Linear(128, 1),
            nn.Sigmoid()
        )
        
    def align(self, text_segments, total_audio_frames):
        """
        将文本段对齐到音频帧
        
        text_segments: List[Dict]，每个包含：
            - drama_feature: (857,)
            - start_frame: int 在音频帧中的开始位置
            - end_frame: int 结束位置
            - emotion_logits: (8,)
            
        total_audio_frames: int 音频总帧数
        
        返回: (total_audio_frames, text_feat_dim) 每帧对应的文本特征
        """
        device = text_segments[0]['drama_feature'].device
        aligned_features = torch.zeros(total_audio_frames, 857, device=device)
        emotion_weights = torch.zeros(total_audio_frames, 8, device=device)
        
        for seg in text_segments:
            start = seg['start_frame']
            end = seg['end_frame']
            feat = seg['drama_feature']  # (857,)
            
            # 动态计算预期和衰减
            anti_frames = int(self.anticipation_net(feat).item() * 20)  # 0-20帧
            decay_frames = int(self.decay_net(feat).item() * 30)        # 0-30帧
            
            # 构建权重曲线
            actual_start = max(0, start - anti_frames)
            actual_end = min(total_audio_frames, end + decay_frames)
            
            # 权重：预期上升 -> 保持 -> 衰减下降
            weights = torch.ones(actual_end - actual_start, device=device)
            
            # 上升段
            rise_len = start - actual_start
            if rise_len > 0:
                weights[:rise_len] = torch.linspace(0.1, 1.0, rise_len)
            
            # 衰减段
            decay_len = actual_end - end
            if decay_len > 0:
                weights[-decay_len:] = torch.linspace(1.0, 0.1, decay_len)
            
            # 应用到特征
            for i, w in enumerate(weights):
                frame_idx = actual_start + i
                # 指数移动平均融合（处理重叠）
                aligned_features[frame_idx] = (
                    aligned_features[frame_idx] * 0.3 + feat * w * 0.7
                )
                emotion_weights[frame_idx] = seg['emotion_logits'] * w
        
        return aligned_features, emotion_weights

class CrossModalFusion(nn.Module):
    """
    音频特征与文本特征的深度交互融合
    """
    def __init__(
        self,
        audio_dim=768,
        text_dim=857,
        fusion_dim=512,
        num_layers=4,
        num_heads=8
    ):
        super().__init__()
        
        # 投影到统一维度
        self.audio_proj = nn.Linear(audio_dim, fusion_dim)
        self.text_proj = nn.Linear(text_dim, fusion_dim)
        
        # 交叉注意力层：音频Query，文本Key/Value
        self.cross_attn_layers = nn.ModuleList([
            nn.MultiheadAttention(fusion_dim, num_heads, batch_first=True)
            for _ in range(num_layers)
        ])
        
        # 自注意力层：模态内交互
        self.self_attn_layers = nn.ModuleList([
            nn.MultiheadAttention(fusion_dim, num_heads, batch_first=True)
            for _ in range(num_layers)
        ])
        
        # 门控融合
        self.gate_net = nn.Sequential(
            nn.Linear(fusion_dim * 2, fusion_dim),
            nn.Sigmoid()
        )
        
        # FFN
        self.ffn_layers = nn.ModuleList([
            nn.Sequential(
                nn.Linear(fusion_dim, fusion_dim * 4),
                nn.GELU(),
                nn.Dropout(0.1),
                nn.Linear(fusion_dim * 4, fusion_dim)
            )
            for _ in range(num_layers)
        ])
        
        self.norm_layers = nn.ModuleList([
            nn.LayerNorm(fusion_dim) for _ in range(num_layers * 3)
        ])
        
    def forward(self, audio_feat, text_feat, audio_mask=None):
        """
        audio_feat: (batch, T, 768)
        text_feat: (batch, T, 857)  已时间对齐
        """
        # 投影
        audio = self.audio_proj(audio_feat)   # (B, T, 512)
        text = self.text_proj(text_feat)      # (B, T, 512)
        
        for i in range(len(self.cross_attn_layers)):
            # 交叉注意力：音频关注文本语义
            attn_out, _ = self.cross_attn_layers[i](
                audio, text, text,
                key_padding_mask=audio_mask
            )
            audio = self.norm_layers[i*3](audio + attn_out)
            
            # 自注意力
            self_out, _ = self.self_attn_layers[i](
                audio, audio, audio,
                key_padding_mask=audio_mask
            )
            audio = self.norm_layers[i*3+1](audio + self_out)
            
            # FFN
            ffn_out = self.ffn_layers[i](audio)
            audio = self.norm_layers[i*3+2](audio + ffn_out)
        
        # 门控融合：动态决定音频vs文本的权重
        gate_input = torch.cat([audio, text], dim=-1)
        gate = self.gate_net(gate_input)  # (B, T, 512)
        
        fused = gate * audio + (1 - gate) * text
        
        return fused, gate  # 返回gate用于可解释性分析

class DramaDrivenAudio2Face(nn.Module):
    """
    完整的剧情驱动语音表情生成模型
    """
    def __init__(
        self,
        # 音频编码器 (冻结)
        audio_encoder_name='facebook/wav2vec2-base-960h',
        
        # 文本编码器 (部分冻结)
        text_encoder_name='bert-base-chinese',
        
        # 模型维度
        audio_dim=768,
        text_dim=857,  # 768+8+16+1+64
        fusion_dim=512,
        blendshape_dim=52,
        
        # 网络结构
        fusion_layers=4,
        decoder_layers=4,
        
        # 特殊功能
        use_lip_reading=False,  # 是否使用视觉唇读辅助
        use_prosody=True        # 是否显式使用韵律特征
    ):
        super().__init__()
        
        # ========== 编码器 (冻结) ==========
        from transformers import Wav2Vec2Model, Wav2Vec2Processor
        
        self.audio_processor = Wav2Vec2Processor.from_pretrained(audio_encoder_name)
        self.audio_encoder = Wav2Vec2Model.from_pretrained(audio_encoder_name)
        for param in self.audio_encoder.parameters():
            param.requires_grad = False
            
        self.text_encoder = DramaTextEncoder(text_encoder_name)
        
        # ========== 特征处理 ==========
        self.prosody_extractor = ProsodyExtractor() if use_prosody else None
        
        # 时间对齐
        self.temporal_aligner = TemporalAligner(text_feat_dim=text_dim)
        
        # 跨模态融合
        self.fusion_net = CrossModalFusion(
            audio_dim=audio_dim + (40 if use_prosody else 0),  # 加韵律特征
            text_dim=text_dim,
            fusion_dim=fusion_dim,
            num_layers=fusion_layers
        )
        
        # ========== 解码器 ==========
        self.pos_encoder = PositionalEncoding(fusion_dim)
        
        decoder_layer = nn.TransformerDecoderLayer(
            d_model=fusion_dim,
            nhead=8,
            dim_feedforward=fusion_dim * 4,
            batch_first=True
        )
        self.decoder = nn.TransformerDecoder(decoder_layer, decoder_layers)
        
        # 输出头
        self.blendshape_head = nn.Sequential(
            nn.Linear(fusion_dim, 256),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(256, blendshape_dim),
            nn.Sigmoid()
        )
        
        # 特殊blendshape控制
        self.eye_blink_head = nn.Linear(fusion_dim, 2)  # 左右眼眨眼
        self.gaze_head = nn.Linear(fusion_dim, 4)       # 视线方向
        
        # ========== 剧情记忆 (长程依赖) ==========
        self.script_memory = nn.LSTM(
            input_size=text_dim,
            hidden_size=256,
            num_layers=2,
            batch_first=True
        )
        
    def preprocess_script(self, script_lines, timestamps, character_ids=None):
        """
        预处理剧本，提取结构化特征
        在训练前调用，缓存结果
        """
        # 编码所有文本
        encoded = self.text_encoder.encode_script(script_lines, timestamps)
        
        # 构建剧情记忆（上下文理解）
        features = torch.stack([e['drama_feature'] for e in encoded])
        features = features.unsqueeze(0)  # (1, num_lines, 857)
        
        memory, _ = self.script_memory(features)
        
        # 将记忆注入每行
        for i, enc in enumerate(encoded):
            enc['context_memory'] = memory[0, i]  # 256维上下文向量
        
        return encoded
    
    def forward(
        self,
        audio_waveform,           # (batch, samples) 原始音频
        script_segments=None,     # List[Dict] 预处理后的剧本段
        emotion_override=None,    # (batch,) 可选：强制指定情感
        intensity_scale=1.0       # 全局情感强度调节
    ):
        batch_size = audio_waveform.shape[0]
        device = audio_waveform.device
        
        # ========== 音频编码 ==========
        # 提取Wav2Vec特征
        audio_inputs = self.audio_processor(
            audio_waveform.cpu().numpy(),
            sampling_rate=16000,
            return_tensors='pt',
            padding=True
        )
        audio_inputs = {k: v.to(device) for k, v in audio_inputs.items()}
        
        with torch.no_grad():
            audio_outputs = self.audio_encoder(**audio_inputs)
        audio_feat = audio_outputs.last_hidden_state  # (B, T_audio, 768)
        
        # 韵律特征（可选）
        if self.prosody_extractor is not None:
            prosody = self.prosody_extractor(audio_waveform)  # (B, T, 40)
            audio_feat = torch.cat([audio_feat, prosody], dim=-1)
        
        T_audio = audio_feat.shape[1]
        
        # ========== 文本对齐 ==========
        if script_segments is not None:
            # 将剧本段对齐到音频帧
            text_feat_aligned, emotion_weights = self.temporal_aligner.align(
                script_segments, T_audio
            )
            text_feat_aligned = text_feat_aligned.unsqueeze(0).expand(batch_size, -1, -1)
        else:
            # 无剧本：使用零向量或情感覆盖
            text_feat_aligned = torch.zeros(batch_size, T_audio, 857, device=device)
            if emotion_override is not None:
                # 注入强制情感
                for b in range(batch_size):
                    emotion_embed = torch.zeros(8, device=device)
                    emotion_embed[emotion_override[b]] = 1.0
                    text_feat_aligned[b, :, 768:776] = emotion_embed
        
        # 应用强度缩放
        text_feat_aligned[:, :, 792] *= intensity_scale  # intensity维度
        
        # ========== 跨模态融合 ==========
        fused_feat, fusion_gate = self.fusion_net(
            audio_feat, text_feat_aligned,
            audio_mask=~audio_inputs['attention_mask'].bool() if 'attention_mask' in audio_inputs else None
        )
        
        # ========== 时序解码 ==========
        fused_feat = self.pos_encoder(fused_feat)
        
        # 自回归解码（可选，用于生成更平滑的序列）
        # 或使用非自回归快速推理
        decoded = self.decoder(fused_feat, fused_feat)  # 自注意力模式
        
        # ========== 输出 ==========
        blendshape = self.blendshape_head(decoded)  # (B, T, 52)
        
        # 特殊控制
        eye_blink = torch.sigmoid(self.eye_blink_head(decoded))  # (B, T, 2)
        gaze = torch.tanh(self.gaze_head(decoded))               # (B, T, 4) [-1,1]
        
        # 后处理：将眨眼和视线注入blendshape
        # ARKit索引: 眨眼通常对应 eyeBlinkLeft(17), eyeBlinkRight(18)
        blendshape[:, :, 17] = eye_blink[:, :, 0]
        blendshape[:, :, 18] = eye_blink[:, :, 1]
        
        return {
            'blendshape': blendshape,
            'gaze': gaze,
            'fusion_gate': fusion_gate,  # 用于分析音频vs文本的权重
            'emotion_weights': emotion_weights if script_segments else None
        }


class ProsodyExtractor(nn.Module):
    """
    提取韵律特征：音高、能量、语速等
    这些特征对表情节奏很重要
    """
    def __init__(self, n_mels=40):
        super().__init__()
        self.n_mels = n_mels
        
    def forward(self, waveform, sample_rate=16000):
        # 使用torchaudio提取
        import torchaudio.transforms as T
        
        # 计算mel频谱
        mel_transform = T.MelSpectrogram(
            sample_rate=sample_rate,
            n_mels=self.n_mels,
            n_fft=400,
            hop_length=160  # 10ms
        ).to(waveform.device)
        
        mel_spec = mel_transform(waveform)  # (B, n_mels, T)
        
        # 提取统计特征
        # 对数能量
        log_energy = torch.log(mel_spec.sum(dim=1, keepdim=True) + 1e-8)
        
        # 音高（简化版，可用CREPE替代）
        # 这里用频谱质心近似
        freqs = torch.linspace(0, sample_rate//2, mel_spec.shape[1], device=waveform.device)
        spectral_centroid = (mel_spec * freqs.unsqueeze(0).unsqueeze(-1)).sum(dim=1) / (mel_spec.sum(dim=1) + 1e-8)
        
        # 组合并插值到目标帧率
        features = torch.cat([
            log_energy,                    # (B, 1, T)
            spectral_centroid.unsqueeze(1) # (B, 1, T)
        ], dim=1)
        
        # 转置到 (B, T, features)
        features = features.transpose(1, 2)
        
        return features

class ThreeStageTrainer:
    """
    阶段1: 纯音频预训练（复用之前的模型）
    阶段2: 冻结音频，训练文本对齐
    阶段3: 联合微调
    """
    
    def __init__(self, model):
        self.model = model
        
    def stage1_audio_pretrain(self, train_loader, epochs=50):
        """使用纯音频数据预训练（同之前方案）"""
        # 冻结文本相关层
        for param in self.model.text_encoder.parameters():
            param.requires_grad = False
        for param in self.model.temporal_aligner.parameters():
            param.requires_grad = False
            
        optimizer = torch.optim.AdamW(
            filter(lambda p: p.requires_grad, self.model.parameters()),
            lr=1e-4
        )
        # ... 训练循环
        
    def stage2_text_alignment(self, train_loader, epochs=30):
        """使用剧本-音频配对数据训练对齐"""
        # 冻结音频编码器
        for param in self.model.audio_encoder.parameters():
            param.requires_grad = False
            
        # 解冻文本相关层
        for param in self.model.text_encoder.parameters():
            param.requires_grad = True
            
        optimizer = torch.optim.AdamW([
            {'params': self.model.text_encoder.parameters(), 'lr': 2e-5},  # BERT用较小学习率
            {'params': self.model.temporal_aligner.parameters(), 'lr': 1e-4},
            {'params': self.model.fusion_net.parameters(), 'lr': 1e-4},
        ])
        
    def stage3_joint_finetune(self, train_loader, epochs=20):
        """联合微调，解冻所有层"""
        for param in self.model.parameters():
            param.requires_grad = True
            
        optimizer = torch.optim.AdamW([
            {'params': self.model.audio_encoder.parameters(), 'lr': 1e-6},  # 音频编码器很小
            {'params': self.model.text_encoder.parameters(), 'lr': 1e-6},
            {'params': self.model.fusion_net.parameters(), 'lr': 5e-5},
            {'params': self.model.decoder.parameters(), 'lr': 5e-5},
        ], weight_decay=0.01)

class DramaAwareLoss(nn.Module):
    """
    剧情感知的复合损失
    """
    def __init__(self):
        super().__init__()
        
    def forward(self, pred, target, model_outputs, batch):
        losses = {}
        
        # 1. 基础MSE
        losses['mse'] = F.mse_loss(pred, target)
        
        # 2. 速度平滑（保留）
        pred_vel = pred[:, 1:] - pred[:, :-1]
        target_vel = target[:, 1:] - target[:, :-1]
        losses['velocity'] = F.mse_loss(pred_vel, target_vel)
        
        # 3. 剧情一致性损失：同一句台词内表情应连贯
        if 'sentence_ids' in batch:
            sentence_consistency = 0
            for b in range(pred.shape[0]):
                sent_ids = batch['sentence_ids'][b]  # (T,) 每帧属于哪个句子
                unique_ids = torch.unique(sent_ids)
                for sid in unique_ids:
                    mask = sent_ids == sid
                    if mask.sum() > 1:
                        sent_frames = pred[b, mask]
                        # 惩罚句子内的剧烈变化
                        sent_var = torch.var(sent_frames, dim=0).mean()
                        sentence_consistency += sent_var
            losses['sentence_consistency'] = sentence_consistency / pred.shape[0]
        
        # 4. 情感分类损失（辅助任务）
        if 'emotion_labels' in batch and 'emotion_logits' in model_outputs:
            losses['emotion_cls'] = F.cross_entropy(
                model_outputs['emotion_logits'],
                batch['emotion_labels']
            )
        
        # 5. 融合门控正则化：避免过度依赖单一模态
        gate = model_outputs['fusion_gate']  # (B, T, 512)
        gate_mean = gate.mean(dim=-1)  # (B, T)
        # 鼓励门控值在0.3-0.7之间（平衡融合）
        losses['gate_balance'] = torch.mean(
            torch.abs(gate_mean - 0.5) * 2
        )
        
        # 总损失
        total = (losses['mse'] + 
                0.1 * losses['velocity'] +
                0.05 * losses.get('sentence_consistency', 0) +
                0.1 * losses.get('emotion_cls', 0) +
                0.01 * losses['gate_balance'])
        
        losses['total'] = total
        return losses




