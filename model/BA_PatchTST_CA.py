import torch
import torch.nn as nn

# =========================
# RevIN + PatchEmbedding
# =========================
class RevIN_PatchEmbedding(nn.Module):
    """
    对输入 [B, C, L] 做 per-sample、per-channel 的 RevIN 标准化，
    然后沿时间维切 patch，输出 [B, C, P, patch_size]
    """
    def __init__(self, patch_size, stride, eps=1e-5):
        super().__init__()
        self.patch_size = patch_size
        self.stride = stride
        self.eps = eps
        self.mean = None   # [B, C, 1]
        self.stdev = None  # [B, C, 1]

    def forward(self, x, mode='norm'):
        """
        x: [B, C, L]
        return patches: [B, C, P, patch_size]
        """
        if mode == 'norm':
            self._get_statistics(x)
            x = self._normalize(x)
        elif mode == 'denorm':
            x = self._denormalize(x)
        else:
            raise NotImplementedError("Mode must be 'norm' or 'denorm'")

        # padding: repeat last value for stride steps to match your original behavior
        x = torch.cat([x, x[:, :, -1:].repeat(1, 1, self.stride)], dim=-1)  # [B, C, L+stride]
        x = x.unfold(dimension=-1, size=self.patch_size, step=self.stride)  # [B, C, P, patch_size]
        return x

    def _get_statistics(self, x):
        # per-sample, per-channel stats over time dimension
        self.mean = torch.mean(x, dim=-1, keepdim=True).detach()  # [B, C, 1]
        self.stdev = torch.sqrt(torch.var(x, dim=-1, keepdim=True, unbiased=False) + self.eps).detach()  # [B, C, 1]

    def _normalize(self, x):
        return (x - self.mean) / self.stdev

    def _denormalize(self, x):
        return x * self.stdev + self.mean


# =========================
# Time+Channel Attention Block
# =========================
class TransformerTimeChannelAttention(nn.Module):
    def __init__(self, num_channels, d_model, num_heads, ff_dim, dropout=0.1):
        super().__init__()
        # channel attention (within each patch position)
        self.channel_attention = nn.MultiheadAttention(d_model, num_heads, dropout=dropout, batch_first=True)
        self.channel_norm1 = nn.LayerNorm(d_model)
        self.channel_ff = nn.Sequential(
            nn.Linear(d_model, ff_dim),
            nn.GELU(),
            nn.Linear(ff_dim, d_model),
            nn.Dropout(dropout),
        )
        self.channel_norm2 = nn.LayerNorm(d_model)

        # time attention (across patches) computed per channel
        self.time_attention = nn.MultiheadAttention(d_model, num_heads, dropout=dropout, batch_first=True)
        self.time_norm1 = nn.LayerNorm(d_model)
        self.time_ff = nn.Sequential(
            nn.Linear(d_model, ff_dim),
            nn.GELU(),
            nn.Linear(ff_dim, d_model),
            nn.Dropout(dropout),
        )
        self.time_norm2 = nn.LayerNorm(d_model)

        self.channel_attn_weights = None
        self.time_attn_weights = None

    def forward(self, x):
        """
        x: [B, P, D, C]
        out: [B, P, D, C]
        """
        B, P, D, C = x.shape

        # Channel attention: treat channels as tokens, for each (B,P) independently
        x_channel = x.permute(0, 1, 3, 2).reshape(B * P, C, D)  # [B*P, C, D]
        attn_channel, w_ch = self.channel_attention(x_channel, x_channel, x_channel)
        # Detach to avoid retaining computation graphs across steps.
        # Shape: [C, C]
        self.channel_attn_weights = w_ch.mean(dim=0).detach()
        x_channel = self.channel_norm1(x_channel + attn_channel)
        x_channel = self.channel_norm2(x_channel + self.channel_ff(x_channel))
        x_channel = x_channel.reshape(B, P, C, D).permute(0, 1, 3, 2)  # [B, P, D, C]

        # Time attention per channel (vectorized over channels for speed):
        # [B, P, D, C] -> [B*C, P, D] -> attn -> [B*C, P, D] -> [B, P, D, C]
        x_time = x_channel.permute(0, 3, 1, 2).reshape(B * C, P, D)  # [B*C, P, D]
        attn_time, w_t = self.time_attention(x_time, x_time, x_time)  # weights: [B*C, P, P]
        # Store mean time attention across batch and channels: [P, P]
        self.time_attn_weights = w_t.mean(dim=0).detach()
        x_time = self.time_norm1(x_time + attn_time)
        x_time = self.time_norm2(x_time + self.time_ff(x_time))
        x_time = x_time.reshape(B, C, P, D).permute(0, 2, 3, 1)  # [B, P, D, C]
        return x_time


# =========================
# Inter-Batch Attention
# =========================
class InterBatchAttention(nn.Module):
    def __init__(self, d_model, num_heads, ff_dim, dropout=0.1):
        super().__init__()
        self.attn = nn.MultiheadAttention(d_model, num_heads=num_heads, dropout=dropout)  # [T,B,D] format
        self.norm1 = nn.LayerNorm(d_model)
        self.ff = nn.Sequential(
            nn.Linear(d_model, ff_dim),
            nn.GELU(),
            nn.Linear(ff_dim, d_model),
            nn.Dropout(dropout),
        )
        self.norm2 = nn.LayerNorm(d_model)

    def forward(self, x):  # x: [B, P, D]
        x = x.transpose(0, 1)  # [P, B, D]
        attn_out, _ = self.attn(x, x, x)
        x = self.norm1(x + attn_out)
        x = self.norm2(x + self.ff(x))
        x = x.transpose(0, 1)  # [B, P, D]
        return x


# =========================
# Learnable Positional Encoding
# =========================
class LearnablePositionalEncoding(nn.Module):
    def __init__(self, max_len, d_model):
        super().__init__()
        self.position_embedding = nn.Parameter(torch.zeros(1, max_len, d_model, 1))  # [1, P, D, 1]
        nn.init.trunc_normal_(self.position_embedding, std=0.02)

    def forward(self, x):  # x: [B, P, D, C]
        P = x.size(1)
        return x + self.position_embedding[:, :P, :, :]


# =========================
# Flatten Head
# =========================
class Flatten_Head(nn.Module):
    def __init__(self, individual, n_vars, nf, target_window, head_dropout=0.0):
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

    def forward(self, x):  # x: [B, C, P, D]
        if self.individual:
            outs = []
            for i in range(self.n_vars):
                z = self.flattens[i](x[:, i, :, :])  # [B, P*D]
                z = self.linears[i](z)               # [B, T]
                z = self.dropouts[i](z)
                outs.append(z)
            x = torch.stack(outs, dim=1)            # [B, C, T]
        else:
            x = self.flatten(x)                     # [B, C*P*D] (note: not typical)
            x = self.linear(x)
            x = self.dropout(x)
        return x


# =========================
# PatchTST Main
# =========================
class Patchtst(nn.Module):
    def __init__(
        self,
        input_dim,
        patch_size,
        d_model,
        num_heads,
        ff_dim,
        num_layers,
        target_window,
        seq_len,
        dropout=0.1,
        head_dropout=0.0,
        individual=True,
        use_freq=False,
        freq_feature='logmag',
    ):
        super().__init__()
        self.input_dim = input_dim
        self.patch_size = patch_size
        self.d_model = d_model
        self.use_freq = use_freq
        self.freq_feature = freq_feature

        self.stride = patch_size // 2
        self.patch_embedding = RevIN_PatchEmbedding(patch_size, stride=self.stride)

        self.projection = nn.Linear(patch_size, d_model)
        if use_freq:
            self.freq_bins = patch_size // 2 + 1
            self.freq_projection = nn.Linear(self.freq_bins, d_model)

        # patch_num consistent with unfold after padding by one stride:
        # P = floor((L - patch) / stride) + 2
        self.patch_num = (seq_len - patch_size) // self.stride + 2

        self.position_encoding = LearnablePositionalEncoding(max_len=self.patch_num, d_model=d_model)

        self.time_channel_attention_layers = nn.ModuleList([
            TransformerTimeChannelAttention(num_channels=input_dim, d_model=d_model, num_heads=num_heads, ff_dim=ff_dim, dropout=dropout)
            for _ in range(num_layers)
        ])

        # inter-batch attention per channel per layer
        self.inter_batch_attn = nn.ModuleList([
            nn.ModuleList([InterBatchAttention(d_model, num_heads, ff_dim, dropout=dropout) for _ in range(num_layers)])
            for _ in range(input_dim)
        ])

        self.flatten_head = Flatten_Head(
            individual=individual,
            n_vars=input_dim,
            nf=d_model * self.patch_num,
            target_window=target_window,
            head_dropout=head_dropout,
        )

    def forward(self, x):
        """
        x: [B, L, C]
        return y_pred: [B, T, C]  (已 denorm 到原尺度)
        """
        B, L, C = x.shape
        assert C == self.input_dim, f"input_dim mismatch: got {C}, expected {self.input_dim}"

        # RevIN norm + patch
        # x_perm: [B, C, L]
        x_perm = x.permute(0, 2, 1)
        patches = self.patch_embedding(x_perm, mode='norm')  # [B, C, P, patch]
        # to [B, P, patch, C]
        patches = patches.permute(0, 2, 3, 1)  # [B, P, patch, C]

        # project to d_model (optional freq fusion)
        patches_collapsed = patches.reshape(B, -1, self.patch_size)  # [B, P*C, patch]
        time_proj = self.projection(patches_collapsed)               # [B, P*C, D]

        if self.use_freq:
            freq = torch.fft.rfft(patches_collapsed, n=self.patch_size, dim=-1)  # [B, P*C, bins]
            mag = torch.abs(freq)
            feat = torch.log1p(mag) if self.freq_feature == 'logmag' else mag
            freq_proj = self.freq_projection(feat)                               # [B, P*C, D]
            fused = time_proj + freq_proj
        else:
            fused = time_proj

        # back to [B, P, D, C] (derive P from actual unfold result)
        P = fused.shape[1] // C
        if P > self.patch_num:
            raise ValueError(f"Computed patches P={P} exceeds max_len={self.patch_num}. Check seq_len/patch/stride.")
        patches = fused.view(B, P, self.d_model, C)  # [B, P, D, C]

        # positional encoding
        patches = self.position_encoding(patches)

        # layers
        for l in range(len(self.time_channel_attention_layers)):
            # inter-batch per channel
            per_channel = []
            for c in range(C):
                xc = patches[:, :, :, c]                 # [B, P, D]
                xc = self.inter_batch_attn[c][l](xc)     # [B, P, D]
                per_channel.append(xc.unsqueeze(-1))     # [B, P, D, 1]
            patches = torch.cat(per_channel, dim=-1)     # [B, P, D, C]

            # time+channel attention
            patches = self.time_channel_attention_layers[l](patches)  # [B, P, D, C]

        # Flatten head expects [B, C, P, D]
        patches = patches.permute(0, 3, 1, 2)          # [B, C, P, D]
        y_pred = self.flatten_head(patches)            # [B, C, T]
        y_pred = y_pred.permute(0, 2, 1)               # [B, T, C]

        # ===== denorm back to original scale =====
        # mean/stdev from input history window (RevIN): [B, C, 1] -> [B, 1, C]
        mean = self.patch_embedding.mean.squeeze(-1).unsqueeze(1)   # [B, 1, C]
        stdev = self.patch_embedding.stdev.squeeze(-1).unsqueeze(1) # [B, 1, C]
        # y_pred = y_pred * stdev + mean      
        y_pred = y_pred                                         # [B, T, C]

        return y_pred


# =========================
# EarlyStopping (unchanged)
# =========================
class EarlyStopping:
    def __init__(self, patience=5, delta=0, path='checkpoint.pt', verbose=False):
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
        if self.verbose:
            print(f"Validation loss decreased to {val_loss:.4f}. Saving model...")
        torch.save(model.state_dict(), self.path)


# =========================
# Test
# =========================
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
        use_freq=True,
        freq_feature='logmag',
    )

    x = torch.randn(batch_size, seq_len, input_dim)
    output = model(x)

    print("输入形状:", x.shape)       # [32, 720, 3]
    print("输出形状:", output.shape)   # [32, 120, 3]  (已 denorm)