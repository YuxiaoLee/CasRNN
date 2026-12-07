import torch
import torch.nn as nn

# RevIN PatchEmbedding 类：标准化 + 切分为 Patch
class RevIN_PatchEmbedding(nn.Module):
    def __init__(self, patch_size, stride, eps=1e-5):
        super(RevIN_PatchEmbedding, self).__init__()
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

        # 切分成补丁
        # print(x.shape)
        x = torch.cat([x, x[:,:, -1:].repeat(1,1, self.stride)], dim=-1)
        x = x.unfold(dimension=-1, size=self.patch_size, step=self.stride)  # [batch_size, num_patches, patch_size]
        return x

    def _get_statistics(self, x):
        self.mean = torch.mean(x, dim=-1, keepdim=True).detach()
        # Use unbiased=False for stability/consistency with other models.
        self.stdev = torch.sqrt(torch.var(x, dim=-1, keepdim=True, unbiased=False) + self.eps).detach()

    def _normalize(self, x):
        return (x - self.mean) / self.stdev

    def _denormalize(self, x):
        return x * self.stdev + self.mean


# 通道和时间注意力机制
class TransformerTimeChannelAttention(nn.Module):
    def __init__(self, num_channels, d_model, num_heads, ff_dim, dropout=0.1):
        super(TransformerTimeChannelAttention, self).__init__()
        # 通道注意力
        self.channel_attention = nn.MultiheadAttention(d_model, num_heads, dropout=dropout, batch_first=True)
        self.channel_norm1 = nn.LayerNorm(d_model)
        self.channel_ff = nn.Sequential(
            nn.Linear(d_model, ff_dim),
            nn.GELU(),
            nn.Linear(ff_dim, d_model),
            nn.Dropout(dropout)
        )
        self.channel_norm2 = nn.LayerNorm(d_model)

        # 时间注意力
        self.time_attention = nn.MultiheadAttention(d_model, num_heads, dropout=dropout, batch_first=True)
        self.time_norm1 = nn.LayerNorm(d_model)
        self.time_ff = nn.Sequential(
            nn.Linear(d_model, ff_dim),
            nn.GELU(),
            nn.Linear(ff_dim, d_model),
            nn.Dropout(dropout)
        )
        self.time_norm2 = nn.LayerNorm(d_model)

        self.channel_attn_weights = None
        self.time_attn_weights = None


    def forward(self, x):
        """
        输入:
            x: [batch_size, num_patches, d_model, num_channels]
        输出:
            out: [batch_size, num_patches, d_model, num_channels]
        """
        B, P, D, C = x.shape

        # 通道注意力
        x_channel = x.permute(0, 1, 3, 2).reshape(B * P, C, D)  # 合并时间维度 -> [batch_size * num_patches, num_channels, d_model]
        attn_channel, weights_channel = self.channel_attention(x_channel, x_channel, x_channel)
        # Detach to avoid retaining computation graphs across steps.
        self.channel_attn_weights = weights_channel.mean(dim=0).detach()  # [C, C]
        x_channel = self.channel_norm1(x_channel + attn_channel)
        ff_channel = self.channel_ff(x_channel)
        x_channel = self.channel_norm2(x_channel + ff_channel)
        x_channel = x_channel.reshape(B, P, C, D).permute(0, 1, 3, 2)  # [batch_size, num_patches, d_model, num_channels]

        # 按通道计算时间注意力（向量化，避免 Python 循环开销）:
        # [B, P, D, C] -> [B*C, P, D] -> attn -> [B, P, D, C]
        x_time = x_channel.permute(0, 3, 1, 2).reshape(B * C, P, D)  # [B*C, P, D]
        attn_time, weights_time = self.time_attention(x_time, x_time, x_time)  # weights: [B*C, P, P]
        self.time_attn_weights = weights_time.mean(dim=0).detach()  # [P, P]
        x_time = self.time_norm1(x_time + attn_time)
        ff_time = self.time_ff(x_time)
        x_time = self.time_norm2(x_time + ff_time)
        x_time = x_time.reshape(B, C, P, D).permute(0, 2, 3, 1)  # [B, P, D, C]
        return x_time


# 可学习位置编码
class LearnablePositionalEncoding(nn.Module):
    def __init__(self, max_len, d_model):
        super(LearnablePositionalEncoding, self).__init__()
        self.position_embedding = nn.Parameter(torch.zeros(1, max_len, d_model, 1))
        nn.init.trunc_normal_(self.position_embedding, std=0.02)

    def forward(self, x):
        seq_len = x.size(1)
        pos_enc = self.position_embedding[:, :seq_len, :, :]
        return x + pos_enc


# Flatten Head 类
class Flatten_Head(nn.Module):
    def __init__(self, individual, n_vars, nf, target_window, head_dropout=0):
        """
        individual: 是否为每个通道独立处理
        n_vars: 变量通道数
        nf: 输入特征维度 (d_model * patch_num)
        target_window: 输出目标长度
        """
        super().__init__()
        self.individual = individual
        self.n_vars = n_vars

        if self.individual:
            self.linears = nn.ModuleList([nn.Linear(nf, target_window) for _ in range(n_vars)])
            self.dropouts = nn.ModuleList([nn.Dropout(head_dropout) for _ in range(n_vars)])
            self.flattens = nn.ModuleList([nn.Flatten(start_dim=-2) for _ in range(n_vars)])
        else:
            self.flatten = nn.Flatten(start_dim=-2)
            self.linear = nn.Linear(nf, target_window)
            self.dropout = nn.Dropout(head_dropout)

    def forward(self, x):  # x: [batch_size, nvars, d_model, patch_num]
        if self.individual:
            x_out = []
            for i in range(self.n_vars):
                z = self.flattens[i](
                    x[:, i, :, :])  # Flatten: [batch_size, d_model, patch_num] -> [batch_size, d_model * patch_num]
                z = self.linears[i](z)  # Linear -> [batch_size, target_window]
                z = self.dropouts[i](z)
                x_out.append(z)
            x = torch.stack(x_out, dim=1)  # [batch_size, nvars, target_window]
        else:
            x = self.flatten(x)
            x = self.linear(x)  # [batch_size, target_window]
            x = self.dropout(x)
        return x

# PatchTST 主模型
class Patchtst(nn.Module):
    def __init__(self, input_dim, patch_size, d_model, num_heads, ff_dim, num_layers, target_window, seq_len,
                 dropout=0.1, head_dropout=0,individual = True):
        super(Patchtst, self).__init__()
        self.input_dim = input_dim
        self.patch_size = patch_size
        self.d_model = d_model

        self.patch_embedding = RevIN_PatchEmbedding(patch_size, stride=patch_size // 2)
        self.projection = nn.Linear(patch_size, d_model)

        # 多层时间和通道注意力
        self.time_channel_attention_layers = nn.ModuleList([
            TransformerTimeChannelAttention(num_channels=input_dim, d_model=d_model, num_heads=num_heads, dropout=dropout,ff_dim = ff_dim)
            for _ in range(num_layers)
        ])

        stride = patch_size // 2
        patch_num = (seq_len - patch_size) // stride + 2
        self.position_encoding = LearnablePositionalEncoding(max_len=patch_num, d_model=d_model)

        self.flatten_head = Flatten_Head(
            individual=individual,
            n_vars=input_dim,
            nf=d_model * patch_num,  # Flatten 后的特征维度
            target_window=target_window,
            head_dropout=head_dropout
        )

    def forward(self, x):
        batch_size, seq_len, input_dim = x.shape

        patches = self.patch_embedding(x.permute(0, 2, 1), mode='norm')
        patches = patches.permute(0, 2, 3, 1)  # [batch_size, num_patches, patch_size, input_dim]

        # 投影到 d_model
        patches = patches.reshape(batch_size, -1, self.patch_size)
        patches = self.projection(patches)  # [batch_size, num_patches, d_model]
        patches = patches.view(batch_size, -1, self.d_model, input_dim)  # [batch_size, num_patches, d_model, input_dim]
        # 添加位置编码
        patches = self.position_encoding(patches)
        # 多层时间和通道注意力机制
        for layer in self.time_channel_attention_layers:
            patches = layer(patches)
        # Flatten Head
        patches = patches.permute(0,3,1,2)
        y_pred = self.flatten_head(patches)  # [batch_size, input_dim,target_window]
        y_pred = y_pred.permute(0, 2, 1)
        # ===== denorm back to original scale (per-sample, per-channel) =====
        mean = self.patch_embedding.mean.squeeze(-1).unsqueeze(1)    # [B, 1, C]
        stdev = self.patch_embedding.stdev.squeeze(-1).unsqueeze(1)  # [B, 1, C]
        y_pred = y_pred                            # [B, T, C]
        return y_pred

class EarlyStopping:
    def __init__(self, patience=5, delta=0, path='checkpoint.pt', verbose=False):
        """
        :param patience: 连续多少个 epoch 验证损失没有改善时停止训练
        :param delta: 验证损失改善的最小值（小于此值视为没有改善）
        :param path: 保存模型的路径
        :param verbose: 是否打印早停信息
        """
        self.patience = patience
        self.delta = delta
        self.path = path
        self.verbose = verbose
        self.counter = 0
        self.best_loss = None
        self.early_stop = False

    def __call__(self, val_loss, model):
        if self.best_loss is None:
            self.best_loss = val_loss
            self.save_checkpoint(val_loss, model)
        elif val_loss > self.best_loss - self.delta:
            self.counter += 1
            if self.verbose:
                print(f"EarlyStopping counter: {self.counter}/{self.patience}")
            if self.counter >= self.patience:
                self.early_stop = True
        else:
            self.best_loss = val_loss
            self.save_checkpoint(val_loss, model)
            self.counter = 0

    def save_checkpoint(self, val_loss, model):
        """保存模型"""
        if self.verbose:
            print(f"Validation loss decreased to {val_loss:.4f}. Saving model...")
        torch.save(model.state_dict(), self.path)

# 测试代码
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
        head_dropout=0.1
    )

    x = torch.randn(batch_size, seq_len, input_dim)
    output = model(x)

    print("输入形状:", x.shape)  # [32, 720, 3]
    print("输出形状:", output.shape)  # [32, 120]
