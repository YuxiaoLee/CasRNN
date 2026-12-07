import torch 
import torch.nn as nn

class multiTransformer(nn.Module):
    def __init__(self, d_model, n_heads, num_layers, ff_dim, dropout=0.1):
        """
        d_model: 模型的特征维度
        n_heads: 注意力头数
        num_layers: Transformer 层数
        ff_dim: 前馈网络的维度
        dropout: Dropout 概率
        """
        super().__init__()
        self.attention = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)
        self.norm = nn.LayerNorm(d_model)
        self.ff = nn.Sequential(
            nn.Linear(d_model, ff_dim),
            nn.GELU(),
            nn.Linear(ff_dim, d_model),
            nn.Dropout(dropout)
        )

    def forward(self, x):
        attn_output, _ = self.attention(x, x, x)
        x = self.norm(attn_output + x)
        return self.ff(x)
