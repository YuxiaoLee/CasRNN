import torch
import torch.nn as nn
import torch.nn.functional as F

# ========== RevIN PatchEmbedding ==========
class RevIN_PatchEmbedding(nn.Module):
    def __init__(self, patch_size, stride, eps=1e-5):
        super().__init__()
        self.patch_size = patch_size
        self.stride = stride
        self.eps = eps
        self.mean = None
        self.stdev = None

    def forward(self, x, mode='norm'):
        if mode == 'norm':
            self._get_statistics(x)
            x = self._normalize(x)
        elif mode == 'denorm':
            x = self._denormalize(x)
        else:
            raise NotImplementedError("Mode must be 'norm' or 'denorm'")
        x = torch.cat([x, x[:, -1:].repeat(1, self.stride)], dim=-1)
        x = x.unfold(dimension=-1, size=self.patch_size, step=self.stride)
        return x

    def _get_statistics(self, x):
        self.mean = torch.mean(x, dim=-1, keepdim=True).detach()
        self.stdev = torch.sqrt(torch.var(x, dim=-1, keepdim=True,unbiased=False) + self.eps).detach()

    def _normalize(self, x):
        return (x - self.mean) / self.stdev

    def _denormalize(self, x):
        return x * self.stdev + self.mean

# ========== Learnable Positional Encoding ==========
class LearnablePositionalEncoding(nn.Module):
    def __init__(self, max_len, d_model):
        super().__init__()
        self.position_embedding = nn.Parameter(torch.zeros(1, max_len, d_model))
        nn.init.trunc_normal_(self.position_embedding, std=0.02)

    def forward(self, x):
        seq_len = x.size(1)
        return x + self.position_embedding[:, :seq_len, :]

# ========== Transformer Block ==========
class TimeSeriesTransformer(nn.Module):
    def __init__(self, d_model, num_heads, ff_dim, dropout=0.1):
        super().__init__()
        self.attention = nn.MultiheadAttention(d_model, num_heads, dropout=dropout, batch_first=True)
        self.norm1 = nn.LayerNorm(d_model)
        self.ff = nn.Sequential(
            nn.Linear(d_model, ff_dim),
            nn.GELU(),
            nn.Linear(ff_dim, d_model),
            nn.Dropout(dropout)
        )
        self.norm2 = nn.LayerNorm(d_model)

    def forward(self, x):
        attn_output, _ = self.attention(x, x, x)
        x = self.norm1(x + attn_output)
        ff_output = self.ff(x)
        x = self.norm2(x + ff_output)
        return x

class ChannelAttention(nn.Module):
    def __init__(self, d_model, num_heads, ff_dim, dropout=0.1):
        super(ChannelAttention, self).__init__()
        self.attention = nn.MultiheadAttention(d_model, num_heads, dropout=dropout, batch_first=True)
        self.norm1 = nn.LayerNorm(d_model)
        self.ff = nn.Sequential(
            nn.Linear(d_model, ff_dim),
            nn.GELU(),
            nn.Linear(ff_dim, d_model),
            nn.Dropout(dropout)
        )
        self.norm2 = nn.LayerNorm(d_model)

    def forward(self, x):
        # 自注意力
        attn_output, _ = self.attention(x, x, x)
        x = self.norm1(x + attn_output)  # 残差连接 + 归一化

        # 前馈网络
        ff_output = self.ff(x)
        x = self.norm2(x + ff_output)  # 残差连接 + 归一化
        return x

# ========== 🔥 新增：Inter-Batch Attention ==========
class InterBatchAttention(nn.Module):
    def __init__(self, d_model, num_heads, ff_dim, dropout=0.1):
        super().__init__()
        self.attn = nn.MultiheadAttention(d_model, num_heads=num_heads, dropout=dropout)
        self.norm1 = nn.LayerNorm(d_model)
        self.ff = nn.Sequential(
            nn.Linear(d_model, ff_dim),
            nn.GELU(),
            nn.Linear(ff_dim, d_model),
            nn.Dropout(dropout)
        )
        self.norm2 = nn.LayerNorm(d_model)

    def forward(self, x):  # x: [B, T, D]
        x = x.transpose(0, 1)  # [T, B, D]
        attn_out, _ = self.attn(x, x, x)  # 跨样本 attention
        x = self.norm1(x + attn_out)
        ff_output = self.ff(x)
        x = self.norm2(x + ff_output)
        x = x.transpose(0, 1)  # [B, T, D]
        return x

# ========== Flatten Head ==========
class Flatten_Head(nn.Module):
    def __init__(self, individual, n_vars, nf, target_window, head_dropout=0):
        super().__init__()
        self.individual = individual
        self.n_vars = n_vars
        if individual:
            self.linears = nn.ModuleList([nn.Linear(nf, target_window) for _ in range(n_vars)])
            self.dropouts = nn.ModuleList([nn.Dropout(head_dropout) for _ in range(n_vars)])
            self.flattens = nn.ModuleList([nn.Flatten(start_dim=-2) for _ in range(n_vars)])
        else:
            self.flatten = nn.Flatten(start_dim=-2)
            self.linear = nn.Linear(nf, target_window)
            self.dropout = nn.Dropout(head_dropout)

    def forward(self, x):  # [B, n_vars, D, N]
        if self.individual:
            x_out = []
            for i in range(self.n_vars):
                z = self.flattens[i](x[:, i, :, :])
                z = self.linears[i](z)
                z = self.dropouts[i](z)
                x_out.append(z)
            x = torch.stack(x_out, dim=1)
        else:
            x = self.flatten(x)
            x = self.linear(x)
            x = self.dropout(x)
        return x

# ========== 主模型 PatchTST ==========
class Patchtst(nn.Module):
    def __init__(self, input_dim, patch_size, d_model, num_heads, ff_dim, num_layers, target_window, seq_len,
                 dropout=0.1, head_dropout=0, individual=True):
        super().__init__()
        self.input_dim = input_dim
        self.patch_size = patch_size
        self.d_model = d_model

        self.patch_embedding = nn.ModuleList([
            RevIN_PatchEmbedding(patch_size, stride=patch_size // 2) for _ in range(input_dim)
        ])
        stride = patch_size // 2
        patch_num = (seq_len - patch_size) // stride + 2
        self.projection = nn.Linear(patch_size, d_model)
        self.position_encoding = LearnablePositionalEncoding(
            max_len=patch_num,
            d_model=d_model
        )

        self.TimeSeriesTransformers = nn.ModuleList([
            nn.ModuleList([TimeSeriesTransformer(d_model, num_heads, ff_dim, dropout) for _ in range(num_layers)])
            for _ in range(input_dim)
        ])

        # 🔥 Inter-Batch Attention for each channel
        self.inter_batch_attn = nn.ModuleList([
            nn.ModuleList([InterBatchAttention(d_model, num_heads, ff_dim, dropout=dropout)for _ in range(num_layers)])
            for _ in range(input_dim)
        ])


        self.flatten_head = Flatten_Head(
            individual=individual,
            n_vars=input_dim,
            nf=d_model * patch_num,
            target_window=target_window,
            head_dropout=head_dropout
        )

    def forward(self, x):  # x: [B, seq_len, input_dim]
        batch_size, seq_len, input_dim = x.shape

        z_out = []
        means = []
        stdevs = []
        for i in range(input_dim):
            xi = x[:, :, i]  # [B, L]
            xi = self.patch_embedding[i](xi, mode='norm')  # [B, N, patch_size]
            means.append(self.patch_embedding[i].mean)
            stdevs.append(self.patch_embedding[i].stdev)
            xi = self.projection(xi)  # [B, N, D]
            xi = self.position_encoding(xi)

            for layer_t, layer_inter in zip(self.TimeSeriesTransformers[i], self.inter_batch_attn[i]):
                xi = layer_inter(xi)    # Inter-batch attention
                xi = layer_t(xi)        # Time series self-attention
            # # 🔥 Apply Inter-Batch Attention after transformer
            # for inter_layer in self.inter_batch_attn[i]:
            #     xi = inter_layer(xi)  # [B, N, D]
                
            # for layer in self.TimeSeriesTransformers[i]:
            #     xi = layer(xi)
            
            xi = xi.permute(0, 2, 1)  # [B, D, N]
            z_out.append(xi.unsqueeze(1))  # [B, 1, D, N]

        z = torch.cat(z_out, dim=1)  # [B, input_dim, D, N]
        y_pred = self.flatten_head(z)  # [B, input_dim, target_window]
        y_pred = y_pred.permute(0, 2, 1)  # [B, target_window, input_dim]

        # ===== denorm back to original scale (per-sample, per-channel) =====
        mean = torch.cat(means, dim=1).unsqueeze(1)   # [B, 1, C]
        stdev = torch.cat(stdevs, dim=1).unsqueeze(1) # [B, 1, C]
        y_pred = y_pred              # [B, T, C]
        return y_pred

# ========== 简单测试 ==========
if __name__ == "__main__":
    batch_size = 32
    seq_len = 720
    input_dim = 3
    patch_size = 16
    d_model = 64
    num_heads = 4
    ff_dim = 128
    num_layers = 3
    target_window = 120

    model = Patchtst(
        input_dim=input_dim,
        patch_size=patch_size,
        d_model=d_model,
        num_heads=num_heads,
        ff_dim=ff_dim,
        num_layers=num_layers,
        target_window=target_window,
        seq_len=seq_len,
        head_dropout=0.1,
        individual=True
    )

    x = torch.randn(batch_size, seq_len, input_dim)
    output = model(x)

    print("输入形状:", x.shape)
    print("输出形状:", output.shape)  # [32, 120, 3]
