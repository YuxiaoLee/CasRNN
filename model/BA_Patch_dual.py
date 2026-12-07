import torch
import torch.nn as nn
import torch.nn.functional as F

# ========== RevIN PatchEmbedding ==========
class RevIN_PatchEmbedding(nn.Module):
    """
    x: [B, L] -> norm -> patches: [B, N, P]
    Stores mean/stdev for denorm.
    """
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

        x = torch.cat([x, x[:, -1:].repeat(1, self.stride)], dim=-1)  # [B, L+stride]
        x = x.unfold(dimension=-1, size=self.patch_size, step=self.stride)  # [B, N, P]
        return x

    def _get_statistics(self, x):
        self.mean = torch.mean(x, dim=-1, keepdim=True).detach()
        self.stdev = torch.sqrt(torch.var(x, dim=-1, keepdim=True, unbiased=False) + self.eps).detach()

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


# ========== Transformer Block (Self-Attn + FFN) ==========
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
        attn_out, _ = self.attention(x, x, x)
        x = self.norm1(x + attn_out)
        ff_out = self.ff(x)
        x = self.norm2(x + ff_out)
        return x


# ========== Inter-Batch Attention ==========
class InterBatchAttention(nn.Module):
    """
    x: [B, T, D]
    Treat batch dimension as "sequence" at each token position (T), do attention across samples.
    """
    def __init__(self, d_model, num_heads, ff_dim, dropout=0.1):
        super().__init__()
        self.attn = nn.MultiheadAttention(d_model, num_heads=num_heads, dropout=dropout, batch_first=False)
        self.norm1 = nn.LayerNorm(d_model)
        self.ff = nn.Sequential(
            nn.Linear(d_model, ff_dim),
            nn.GELU(),
            nn.Linear(ff_dim, d_model),
            nn.Dropout(dropout)
        )
        self.norm2 = nn.LayerNorm(d_model)

    def forward(self, x):  # [B, T, D]
        x = x.transpose(0, 1)  # [T, B, D]
        attn_out, _ = self.attn(x, x, x)
        x = self.norm1(x + attn_out)
        x = self.norm2(x + self.ff(x))
        x = x.transpose(0, 1)  # [B, T, D]
        return x


# ========== Spectral Patch Embedding (rFFT log-mag) ==========
class SpectralPatchEmbedding(nn.Module):
    """
    x_norm: [B, L] -> rFFT -> log|X|: [B, F] -> unfold -> [B, Nf, f_patch]
    -> proj -> [B, Nf, D] + pos + LN
    """
    def __init__(self, seq_len, d_model, f_patch_size=8, f_stride=4, eps=1e-6, use_power=False,
                 clamp_min=-8.0, clamp_max=8.0):
        super().__init__()
        self.seq_len = seq_len
        self.d_model = d_model
        self.f_patch_size = f_patch_size
        self.f_stride = f_stride
        self.eps = eps
        self.use_power = use_power
        self.clamp_min = clamp_min
        self.clamp_max = clamp_max

        self.freq_bins = seq_len // 2 + 1
        if self.freq_bins < f_patch_size:
            raise ValueError(f"freq_bins={self.freq_bins} < f_patch_size={f_patch_size}. "
                             f"Reduce f_patch_size or increase seq_len.")
        self.freq_patch_num = (self.freq_bins - f_patch_size) // f_stride + 1

        self.spec_ln = nn.LayerNorm(self.freq_bins)   # ✅ LN over frequency axis
        self.proj = nn.Linear(f_patch_size, d_model)
        self.pos = LearnablePositionalEncoding(self.freq_patch_num, d_model)
        self.tok_ln = nn.LayerNorm(d_model)           # ✅ LN over token embedding

    def forward(self, x_norm):  # [B, L]
        X = torch.fft.rfft(x_norm, dim=-1)            # [B, F] complex
        mag = torch.abs(X)                             # [B, F]
        if self.use_power:
            mag = mag ** 2
        spec = torch.log(mag + self.eps)              # [B, F]
        spec = torch.clamp(spec, self.clamp_min, self.clamp_max)  # ✅ clamp
        spec = self.spec_ln(spec)                     # ✅ stabilize scale

        spec_p = spec.unfold(dimension=-1, size=self.f_patch_size, step=self.f_stride)  # [B, Nf, f_patch]
        tok = self.proj(spec_p)                       # [B, Nf, D]
        tok = self.pos(tok)
        tok = self.tok_ln(tok)                        # ✅ stabilize tokens
        return tok


# ========== Cross-Attention Fusion (gated) ==========
class CrossAttentionFusion(nn.Module):
    """
    Q=time tokens, K/V=freq tokens. Gated injection to avoid early training collapse.
    """
    def __init__(self, d_model, num_heads, ff_dim, dropout=0.1, gate_init=-4.0):
        super().__init__()
        self.cross = nn.MultiheadAttention(d_model, num_heads, dropout=dropout, batch_first=True)
        self.norm1 = nn.LayerNorm(d_model)
        self.ff = nn.Sequential(
            nn.Linear(d_model, ff_dim),
            nn.GELU(),
            nn.Linear(ff_dim, d_model),
            nn.Dropout(dropout)
        )
        self.norm2 = nn.LayerNorm(d_model)

        # ✅ scalar gate: sigmoid(gate_init) ~ 0.018 -> almost ignore freq at start
        self.gate = nn.Parameter(torch.tensor(gate_init, dtype=torch.float32))

    def forward(self, time_tok, freq_tok):
        attn_out, _ = self.cross(query=time_tok, key=freq_tok, value=freq_tok)
        g = torch.sigmoid(self.gate)
        x = self.norm1(time_tok + g * attn_out)   # ✅ gated fusion
        x = self.norm2(x + self.ff(x))
        return x


# ========== Flatten Head ==========
class Flatten_Head(nn.Module):
    """
    x: [B, C, D, N] -> [B, T, C]
    """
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

    def forward(self, x):  # [B, C, D, N]
        if self.individual:
            outs = []
            for i in range(self.n_vars):
                z = self.flattens[i](x[:, i, :, :])  # [B, D*N]
                z = self.linears[i](z)               # [B, T]
                z = self.dropouts[i](z)
                outs.append(z)
            x = torch.stack(outs, dim=1)            # [B, C, T]
        else:
            x = self.flatten(x)
            x = self.linear(x)
            x = self.dropout(x)
        return x


# ========== Dual-Branch PatchTST ==========
class Patchtst_DualBranch(nn.Module):
    def __init__(self,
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
                 f_patch_size=8,
                 f_stride=4,
                 spec_use_power=False,
                 use_inter_batch_attn=False):
        super().__init__()
        self.input_dim = input_dim
        self.patch_size = patch_size
        self.d_model = d_model
        self.seq_len = seq_len
        self.target_window = target_window

        stride = patch_size // 2
        self.stride = stride

        # keep RevIN module if you want, but we will compute mu/sd directly from xi for robustness
        self.patch_embedding = nn.ModuleList([
            RevIN_PatchEmbedding(patch_size, stride=stride) for _ in range(input_dim)
        ])

        patch_num = (seq_len - patch_size) // stride + 2
        self.patch_num = patch_num

        self.projection = nn.Linear(patch_size, d_model)
        self.position_encoding = LearnablePositionalEncoding(max_len=patch_num, d_model=d_model)

        self.spec_embedding = nn.ModuleList([
            SpectralPatchEmbedding(seq_len=seq_len, d_model=d_model,
                                   f_patch_size=f_patch_size, f_stride=f_stride,
                                   use_power=spec_use_power)
            for _ in range(input_dim)
        ])

        self.TimeBlocks = nn.ModuleList([
            nn.ModuleList([TimeSeriesTransformer(d_model, num_heads, ff_dim, dropout) for _ in range(num_layers)])
            for _ in range(input_dim)
        ])
        self.FreqBlocks = nn.ModuleList([
            nn.ModuleList([TimeSeriesTransformer(d_model, num_heads, ff_dim, dropout) for _ in range(num_layers)])
            for _ in range(input_dim)
        ])
        self.FuseBlocks = nn.ModuleList([
            nn.ModuleList([CrossAttentionFusion(d_model, num_heads, ff_dim, dropout) for _ in range(num_layers)])
            for _ in range(input_dim)
        ])

        if use_inter_batch_attn:
            self.inter_batch_attn = nn.ModuleList([
                nn.ModuleList([InterBatchAttention(d_model, num_heads, ff_dim, dropout=dropout) for _ in range(num_layers)])
                for _ in range(input_dim)
            ])
        else:
            self.inter_batch_attn = None

        self.flatten_head = Flatten_Head(
            individual=individual,
            n_vars=input_dim,
            nf=d_model * patch_num,
            target_window=target_window,
            head_dropout=head_dropout
        )

    def forward(self, x):  # [B, L, C]
        B, L, C = x.shape
        if L != self.seq_len or C != self.input_dim:
            raise ValueError(f"Expected x [B,{self.seq_len},{self.input_dim}], got {x.shape}")

        z_out = []
        means = []
        stdevs = []

        for i in range(self.input_dim):
            xi = x[:, :, i]  # [B, L]

            # ✅ robust per-sample stats from raw xi (always [B,1])
            mu = xi.mean(dim=-1, keepdim=True).detach()
            sd = (xi.var(dim=-1, keepdim=True, unbiased=False) + 1e-5).sqrt().detach()
            means.append(mu)
            stdevs.append(sd)

            x_norm = (xi - mu) / sd  # [B, L]  (for both branches)

            # ---- time patches (manual unfold, same effect as RevIN+unfold but no shape pitfalls) ----
            x_pad = torch.cat([x_norm, x_norm[:, -1:].repeat(1, self.stride)], dim=-1)  # [B, L+stride]
            xi_patch = x_pad.unfold(dimension=-1, size=self.patch_size, step=self.stride)  # [B, Nt, P]

            Nt = xi_patch.size(1)
            if Nt != self.patch_num:
                raise ValueError(f"Patch count mismatch: got {Nt}, expected {self.patch_num}")

            t_tok = self.projection(xi_patch)   # [B, Nt, D]
            t_tok = self.position_encoding(t_tok)

            f_tok = self.spec_embedding[i](x_norm)  # [B, Nf, D]

            for l in range(len(self.TimeBlocks[i])):
                if self.inter_batch_attn is not None:
                    t_tok = self.inter_batch_attn[i][l](t_tok)

                t_tok = self.TimeBlocks[i][l](t_tok)
                f_tok = self.FreqBlocks[i][l](f_tok)
                t_tok = self.FuseBlocks[i][l](t_tok, f_tok)

            t_tok = t_tok.permute(0, 2, 1)      # [B, D, Nt]
            z_out.append(t_tok.unsqueeze(1))    # [B, 1, D, Nt]

        z = torch.cat(z_out, dim=1)             # [B, C, D, Nt]
        y_pred = self.flatten_head(z)           # [B, C, T]
        y_pred = y_pred.permute(0, 2, 1)        # [B, T, C]

        mean = torch.cat(means, dim=1).unsqueeze(1)   # [B,1,C]
        stdev = torch.cat(stdevs, dim=1).unsqueeze(1) # [B,1,C]
        y_pred = y_pred                 # [B,T,C]
        return y_pred


if __name__ == "__main__":
    B = 4
    L = 400
    C = 3
    T = 200
    model = Patchtst_DualBranch(
        input_dim=C,
        patch_size=25,
        d_model=256,
        num_heads=8,
        ff_dim=512,
        num_layers=2,
        target_window=T,
        seq_len=L,
        dropout=0.1,
        head_dropout=0.1,
        individual=True,
        f_patch_size=8,
        f_stride=4,
        spec_use_power=False,
        use_inter_batch_attn=False,
    )
    x = torch.randn(B, L, C)
    y = model(x)
    print("x:", x.shape)
    print("y:", y.shape)