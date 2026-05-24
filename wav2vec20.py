import torch
import torch.nn as nn
import torch.nn.functional as F
import math
from typing import Optional, Tuple, List

class Wav2Vec2Model(nn.Module):
    """
    Wav2Vec 2.0 模型的主要实现
    包含：特征编码器、量化模块、Transformer上下文网络
    """
    def __init__(
        self,
        # 特征编码器参数
        encoder_input_dim: int = 1,  # 原始音频是单通道
        encoder_layers: int = 7,  # 7层CNN
        encoder_channels: List[int] = [512, 512, 512, 512, 512, 512, 512],
        encoder_kernel_sizes: List[int] = [10, 3, 3, 3, 3, 2, 2],
        encoder_strides: List[int] = [5, 2, 2, 2, 2, 2, 2],
        
        # 特征维度
        feature_dim: int = 512,  # 特征表示z的维度
        
        # 量化模块参数
        num_codebooks: int = 2,  # G=2个码本
        codebook_size: int = 320,  # V=320个码字
        codebook_dim: int = 256,  # 每个码字的维度
        
        # Transformer参数
        transformer_layers: int = 12,
        transformer_attention_heads: int = 8,
        transformer_dim: int = 768,
        transformer_ff_dim: int = 3072,
        dropout: float = 0.1,
        
        # 训练参数
        temperature: float = 2.0,  # Gumbel Softmax的初始温度
        diversity_loss_weight: float = 0.1,
    ):
        super().__init__()
        
        self.feature_dim = feature_dim
        self.num_codebooks = num_codebooks
        self.codebook_size = codebook_size
        self.codebook_dim = codebook_dim
        self.temperature = temperature
        self.diversity_loss_weight = diversity_loss_weight
        
        # 1. 特征编码器（Feature Encoder）- 多层CNN
        self.feature_encoder = FeatureEncoder(
            input_dim=encoder_input_dim,
            num_layers=encoder_layers,
            channels=encoder_channels,
            kernel_sizes=encoder_kernel_sizes,
            strides=encoder_strides,
            output_dim=feature_dim
        )
        
        # 2. 特征投影（可选，用于调整维度）
        self.feature_projection = nn.Linear(feature_dim, transformer_dim)
        self.layer_norm = nn.LayerNorm(transformer_dim)
        
        # 3. 量化模块（Quantization Module）
        self.quantizer = GumbelQuantizer(
            input_dim=feature_dim,
            num_codebooks=num_codebooks,
            codebook_size=codebook_size,
            codebook_dim=codebook_dim,
            temperature=temperature
        )
        
        # 4. 掩码模块（Masking）
        self.mask_emb = nn.Parameter(torch.FloatTensor(transformer_dim).uniform_())
        
        # 5. Transformer上下文网络（Context Network）
        self.transformer = TransformerEncoder(
            num_layers=transformer_layers,
            hidden_size=transformer_dim,
            num_attention_heads=transformer_attention_heads,
            intermediate_size=transformer_ff_dim,
            dropout=dropout
        )
        
        # 6. 最终的线性层（用于对比学习的投影）
        self.final_projection = nn.Linear(transformer_dim, feature_dim)
        
        self._init_weights()
    
    def _init_weights(self):
        """初始化权重"""
        for name, module in self.named_modules():
            if isinstance(module, nn.Linear):
                module.weight.data.normal_(mean=0.0, std=0.02)
                if module.bias is not None:
                    module.bias.data.zero_()
            elif isinstance(module, nn.LayerNorm):
                module.bias.data.zero_()
                module.weight.data.fill_(1.0)
    
    def forward(
        self,
        audio_waveform: torch.Tensor,  # [batch_size, waveform_length]
        mask_prob: float = 0.065,  # 掩码概率
        mask_length: int = 10,  # 掩码长度
        return_loss: bool = True  # 是否返回对比损失
    ) -> dict:
        """
        前向传播
        """
        # 1. 特征编码：将原始音频转换为特征表示 Z
        features = self.feature_encoder(audio_waveform)  # [batch_size, feature_dim, time_steps]
        features = features.transpose(1, 2)  # [batch_size, time_steps, feature_dim]
        
        # 2. 量化：获取量化表示 Q
        quantized_features, quantized_indices, diversity_loss = self.quantizer(features)
        
        # 3. 特征投影：准备输入Transformer
        projected_features = self.feature_projection(features)
        projected_features = self.layer_norm(projected_features)
        
        # 4. 应用掩码
        masked_features, mask_indices = self._apply_mask(projected_features, mask_prob, mask_length)
        
        # 5. Transformer编码：获取上下文表示 C
        context_features = self.transformer(masked_features)  # [batch_size, time_steps, transformer_dim]
        
        # 6. 投影回特征维度
        context_features = self.final_projection(context_features)  # [batch_size, time_steps, feature_dim]
        
        outputs = {
            'features': features,  # 原始特征 Z
            'quantized': quantized_features,  # 量化特征 Q
            'context': context_features,  # 上下文特征 C
            'mask_indices': mask_indices,  # 掩码位置
            'diversity_loss': diversity_loss,  # 多样性损失
        }
        
        # 7. 如果需要，计算对比损失
        if return_loss:
            contrastive_loss = self._compute_contrastive_loss(
                context_features=context_features,
                quantized_features=quantized_features,
                mask_indices=mask_indices
            )
            outputs['contrastive_loss'] = contrastive_loss
            outputs['total_loss'] = contrastive_loss + self.diversity_loss_weight * diversity_loss
        
        return outputs
    
    def _apply_mask(
        self,
        features: torch.Tensor,
        mask_prob: float,
        mask_length: int
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        应用时间掩码
        """
        batch_size, seq_length, hidden_size = features.shape
        
        mask_indices = torch.zeros((batch_size, seq_length), dtype=torch.bool, device=features.device)
        
        if mask_prob > 0:
            # 计算需要掩码的时间步数量
            num_mask_spans = int(mask_prob * seq_length / mask_length)
            
            for i in range(batch_size):
                # 随机选择掩码起始位置
                start_indices = torch.randint(0, seq_length - mask_length, (num_mask_spans,))
                
                for start_idx in start_indices:
                    mask_indices[i, start_idx:start_idx + mask_length] = True
        
        # 应用掩码：用可学习的掩码token替换被掩码的位置
        masked_features = features.clone()
        masked_features[mask_indices] = self.mask_emb
        
        return masked_features, mask_indices
    
    def _compute_contrastive_loss(
        self,
        context_features: torch.Tensor,  # [batch_size, time_steps, feature_dim]
        quantized_features: torch.Tensor,  # [batch_size, time_steps, feature_dim]
        mask_indices: torch.Tensor,  # [batch_size, time_steps]
        num_negatives: int = 100
    ) -> torch.Tensor:
        """
        计算对比损失
        """
        batch_size, seq_length, feature_dim = context_features.shape
        
        # 只考虑被掩码的位置
        masked_context = context_features[mask_indices]  # [num_masked, feature_dim]
        masked_quantized = quantized_features[mask_indices]  # [num_masked, feature_dim]
        
        num_masked = masked_context.shape[0]
        
        if num_masked == 0:
            return torch.tensor(0.0, device=context_features.device)
        
        # 采样负样本（从其他被掩码的位置随机采样）
        neg_indices = torch.randint(0, num_masked, (num_masked, num_negatives))
        negatives = masked_quantized[neg_indices]  # [num_masked, num_negatives, feature_dim]
        
        # 计算相似度分数
        # 正样本相似度
        positive_scores = torch.sum(masked_context * masked_quantized, dim=-1)  # [num_masked]
        
        # 负样本相似度
        context_expanded = masked_context.unsqueeze(1)  # [num_masked, 1, feature_dim]
        negative_scores = torch.sum(context_expanded * negatives, dim=-1)  # [num_masked, num_negatives]
        
        # 合并正负样本分数
        logits = torch.cat([positive_scores.unsqueeze(-1), negative_scores], dim=-1)  # [num_masked, 1 + num_negatives]
        
        # 计算对比损失（交叉熵损失）
        labels = torch.zeros(num_masked, dtype=torch.long, device=logits.device)
        loss = F.cross_entropy(logits / 0.1, labels)  # 除以温度参数0.1
        
        return loss


class FeatureEncoder(nn.Module):
    """
    特征编码器：多层1D CNN
    将原始音频波形转换为特征表示
    """
    def __init__(
        self,
        input_dim: int = 1,
        num_layers: int = 7,
        channels: List[int] = [512, 512, 512, 512, 512, 512, 512],
        kernel_sizes: List[int] = [10, 3, 3, 3, 3, 2, 2],
        strides: List[int] = [5, 2, 2, 2, 2, 2, 2],
        output_dim: int = 512
    ):
        super().__init__()
        
        assert len(channels) == num_layers
        assert len(kernel_sizes) == num_layers
        assert len(strides) == num_layers
        
        self.conv_layers = nn.ModuleList()
        
        in_channels = input_dim
        for i in range(num_layers):
            conv = nn.Conv1d(
                in_channels=in_channels,
                out_channels=channels[i],
                kernel_size=kernel_sizes[i],
                stride=strides[i],
                padding=kernel_sizes[i] // 2
            )
            
            layer = nn.Sequential(
                conv,
                nn.LayerNorm(channels[i]),  # 对特征维度做归一化
                nn.GELU()
            )
            
            self.conv_layers.append(layer)
            in_channels = channels[i]
        
        # 最后的线性投影
        self.projection = nn.Conv1d(channels[-1], output_dim, kernel_size=1)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        x: [batch_size, input_dim, waveform_length]
        返回: [batch_size, output_dim, time_steps]
        """
        # 如果输入是 [batch_size, waveform_length]，添加通道维度
        if x.dim() == 2:
            x = x.unsqueeze(1)
        
        for conv_layer in self.conv_layers:
            x = conv_layer(x)
        
        x = self.projection(x)
        return x


class GumbelQuantizer(nn.Module):
    """
    Gumbel Softmax量化模块
    将连续特征转换为离散码本表示的组合
    """
    def __init__(
        self,
        input_dim: int = 512,
        num_codebooks: int = 2,
        codebook_size: int = 320,
        codebook_dim: int = 256,
        temperature: float = 2.0
    ):
        super().__init__()
        
        self.input_dim = input_dim
        self.num_codebooks = num_codebooks
        self.codebook_size = codebook_size
        self.codebook_dim = codebook_dim
        self.temperature = temperature
        
        # 计算每个子向量的维度
        self.subvector_dim = input_dim // num_codebooks
        
        # 如果input_dim不能被num_codebooks整除，需要调整
        if input_dim % num_codebooks != 0:
            # 添加线性层来调整维度
            self.input_projection = nn.Linear(input_dim, num_codebooks * codebook_dim)
            self.use_projection = True
        else:
            self.use_projection = False
        
        # 码本：每个码本包含 codebook_size 个 codebook_dim 维的向量
        self.codebooks = nn.ParameterList([
            nn.Parameter(torch.FloatTensor(codebook_size, codebook_dim))
            for _ in range(num_codebooks)
        ])
        
        # 计算logits的线性层
        self.logits_proj = nn.ModuleList([
            nn.Linear(codebook_dim, codebook_size)  # 每个码本独立的投影
            for _ in range(num_codebooks)
        ])
        
        self._init_codebooks()
    
    def _init_codebooks(self):
        """初始化码本"""
        for codebook in self.codebooks:
            codebook.data.normal_(mean=0.0, std=0.02)
    
    def forward(
        self,
        features: torch.Tensor  # [batch_size, time_steps, input_dim]
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        前向传播
        返回：
            quantized: [batch_size, time_steps, input_dim]
            indices: [batch_size, time_steps, num_codebooks] 每个时间步选择的码字索引
            diversity_loss: 多样性损失标量
        """
        batch_size, time_steps, input_dim = features.shape
        
        # 如果需要，调整输入维度
        if self.use_projection:
            features = self.input_projection(features)  # [batch_size, time_steps, num_codebooks * codebook_dim]
        
        # 重塑为 [batch_size * time_steps, num_codebooks, codebook_dim]
        features = features.view(-1, self.num_codebooks, self.codebook_dim)
        
        # 为每个码本计算logits
        logits = []
        for i in range(self.num_codebooks):
            # features[:, i, :] 是第i个子向量
            logit = self.logits_proj[i](features[:, i, :])  # [batch_size*time_steps, codebook_size]
            logits.append(logit)
        
        # 堆叠logits
        logits = torch.stack(logits, dim=1)  # [batch_size*time_steps, num_codebooks, codebook_size]
        
        # 应用Gumbel Softmax
        quantized, indices, diversity_loss = self._gumbel_softmax(logits)
        
        # 重塑回原始形状
        quantized = quantized.view(batch_size, time_steps, -1)  # [batch_size, time_steps, num_codebooks * codebook_dim]
        indices = indices.view(batch_size, time_steps, self.num_codebooks)
        
        # 如果之前用了投影，需要投影回原始维度
        if self.use_projection:
            # 简单的线性变换
            quantized = F.linear(quantized, self.input_projection.weight.t())
        
        return quantized, indices, diversity_loss
    
    def _gumbel_softmax(
        self,
        logits: torch.Tensor  # [batch_size*time_steps, num_codebooks, codebook_size]
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        使用Gumbel Softmax进行可微分的离散选择
        """
        # 1. 添加Gumbel噪声进行重参数化
        gumbels = -torch.empty_like(logits).exponential_().log()
        gumbels = (logits + gumbels) / self.temperature
        
        # 2. 前向传播：使用硬选择（Straight-Through Estimator）
        # 2.1 软概率分布（用于反向传播）
        soft_probs = F.softmax(gumbels, dim=-1)  # [batch_size*time_steps, num_codebooks, codebook_size]
        
        # 2.2 硬选择（用于前向传播）
        indices = soft_probs.argmax(dim=-1)  # [batch_size*time_steps, num_codebooks]
        hard_probs = F.one_hot(indices, num_classes=self.codebook_size).float()
        
        # 2.3 Straight-Through：前向用hard，反向用soft
        probs = hard_probs - soft_probs.detach() + soft_probs
        
        # 3. 通过码本查找获取量化向量
        quantized = torch.zeros(
            logits.shape[0], self.num_codebooks, self.codebook_dim,
            device=logits.device
        )
        
        for i in range(self.num_codebooks):
            # probs[:, i, :] 是第i个码本的选择概率
            # 通过矩阵乘法获取选中的码字组合
            selected = torch.matmul(probs[:, i, :], self.codebooks[i])  # [batch_size*time_steps, codebook_dim]
            quantized[:, i, :] = selected
        
        # 重塑：将码本维度合并到特征维度
        quantized = quantized.view(logits.shape[0], -1)  # [batch_size*time_steps, num_codebooks * codebook_dim]
        
        # 4. 计算多样性损失（鼓励均匀使用码本）
        avg_probs = probs.mean(dim=0)  # [num_codebooks, codebook_size]
        diversity_loss = -torch.sum(avg_probs * torch.log(avg_probs + 1e-8)) / self.num_codebooks
        
        return quantized, indices, diversity_loss


class TransformerEncoder(nn.Module):
    """
    Transformer编码器
    基于BERT架构的多层自注意力网络
    """
    def __init__(
        self,
        num_layers: int = 12,
        hidden_size: int = 768,
        num_attention_heads: int = 8,
        intermediate_size: int = 3072,
        dropout: float = 0.1,
        max_position_embeddings: int = 1024
    ):
        super().__init__()
        
        # 位置编码
        self.position_embeddings = nn.Embedding(max_position_embeddings, hidden_size)
        self.dropout = nn.Dropout(dropout)
        
        # Transformer层
        self.layers = nn.ModuleList([
            TransformerLayer(
                hidden_size=hidden_size,
                num_attention_heads=num_attention_heads,
                intermediate_size=intermediate_size,
                dropout=dropout
            )
            for _ in range(num_layers)
        ])
        
        self.layer_norm = nn.LayerNorm(hidden_size)
    
    def forward(
        self,
        hidden_states: torch.Tensor,  # [batch_size, seq_length, hidden_size]
        attention_mask: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        seq_length = hidden_states.size(1)
        position_ids = torch.arange(seq_length, dtype=torch.long, device=hidden_states.device)
        position_ids = position_ids.unsqueeze(0).expand(hidden_states.size(0), -1)
        
        position_embeddings = self.position_embeddings(position_ids)
        hidden_states = hidden_states + position_embeddings
        hidden_states = self.dropout(hidden_states)
        
        for layer in self.layers:
            hidden_states = layer(hidden_states, attention_mask)
        
        hidden_states = self.layer_norm(hidden_states)
        
        return hidden_states


class TransformerLayer(nn.Module):
    """
    单层Transformer
    包含：自注意力 + 前馈网络，每个模块后跟残差连接和层归一化
    """
    def __init__(
        self,
        hidden_size: int,
        num_attention_heads: int,
        intermediate_size: int,
        dropout: float = 0.1
    ):
        super().__init__()
        
        self.attention = MultiHeadAttention(
            hidden_size=hidden_size,
            num_attention_heads=num_attention_heads,
            dropout=dropout
        )
        self.attention_layer_norm = nn.LayerNorm(hidden_size)
        
        self.intermediate = nn.Linear(hidden_size, intermediate_size)
        self.output = nn.Linear(intermediate_size, hidden_size)
        self.output_layer_norm = nn.LayerNorm(hidden_size)
        
        self.dropout = nn.Dropout(dropout)
        self.activation = nn.GELU()
    
    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        # 自注意力子层
        residual = hidden_states
        hidden_states = self.attention_layer_norm(hidden_states)
        hidden_states = self.attention(hidden_states, attention_mask)
        hidden_states = self.dropout(hidden_states)
        hidden_states = residual + hidden_states
        
        # 前馈网络子层
        residual = hidden_states
        hidden_states = self.output_layer_norm(hidden_states)
        hidden_states = self.intermediate(hidden_states)
        hidden_states = self.activation(hidden_states)
        hidden_states = self.output(hidden_states)
        hidden_states = self.dropout(hidden_states)
        hidden_states = residual + hidden_states
        
        return hidden_states


class MultiHeadAttention(nn.Module):
    """
    多头自注意力机制
    """
    def __init__(
        self,
        hidden_size: int,
        num_attention_heads: int,
        dropout: float = 0.1
    ):
        super().__init__()
        
        self.num_attention_heads = num_attention_heads
        self.attention_head_size = hidden_size // num_attention_heads
        self.all_head_size = self.num_attention_heads * self.attention_head_size
        
        self.query = nn.Linear(hidden_size, self.all_head_size)
        self.key = nn.Linear(hidden_size, self.all_head_size)
        self.value = nn.Linear(hidden_size, self.all_head_size)
        
        self.dropout = nn.Dropout(dropout)
        self.dense = nn.Linear(hidden_size, hidden_size)
    
    def transpose_for_scores(self, x: torch.Tensor) -> torch.Tensor:
        new_x_shape = x.size()[:-1] + (self.num_attention_heads, self.attention_head_size)
        x = x.view(*new_x_shape)
        return x.permute(0, 2, 1, 3)
    
    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        mixed_query_layer = self.query(hidden_states)
        mixed_key_layer = self.key(hidden_states)
        mixed_value_layer = self.value(hidden_states)
        
        query_layer = self.transpose_for_scores(mixed_query_layer)
        key_layer = self.transpose_for_scores(mixed_key_layer)
        value_layer = self.transpose_for_scores(mixed_value_layer)
        
        # 计算注意力分数
        attention_scores = torch.matmul(query_layer, key_layer.transpose(-1, -2))
        attention_scores = attention_scores / math.sqrt(self.attention_head_size)
        
        if attention_mask is not None:
            attention_scores = attention_scores + attention_mask
        
        attention_probs = F.softmax(attention_scores, dim=-1)
        attention_probs = self.dropout(attention_probs)
        
        context_layer = torch.matmul(attention_probs, value_layer)
        context_layer = context_layer.permute(0, 2, 1, 3).contiguous()
        new_context_layer_shape = context_layer.size()[:-2] + (self.all_head_size,)
        context_layer = context_layer.view(*new_context_layer_shape)
        
        output = self.dense(context_layer)
        
        return output


# 使用示例
if __name__ == "__main__":
    # 创建模型
    model = Wav2Vec2Model(
        feature_dim=512,
        num_codebooks=2,
        codebook_size=320,
        codebook_dim=256,
        transformer_layers=12,
        transformer_dim=768,
    )
    
    # 模拟输入数据
    batch_size = 4
    audio_length = 32000  # 2秒的16kHz音频
    audio = torch.randn(batch_size, audio_length)
    
    # 前向传播
    outputs = model(audio, mask_prob=0.065, mask_length=10, return_loss=True)
    
    print(f"原始特征 Z 形状: {outputs['features'].shape}")
    print(f"量化特征 Q 形状: {outputs['quantized'].shape}")
    print(f"上下文特征 C 形状: {outputs['context'].shape}")
    print(f"掩码位置数量: {outputs['mask_indices'].sum().item()}")
    print(f"多样性损失: {outputs['diversity_loss'].item():.4f}")
    print(f"对比损失: {outputs['contrastive_loss'].item():.4f}")
    print(f"总损失: {outputs['total_loss'].item():.4f}")