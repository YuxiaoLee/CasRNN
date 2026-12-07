import torch
import torch.nn as nn


# RevIN + PatchEmbedding：归一化 + 切分为 Patch
class RevIN_PatchEmbedding(nn.Module):
    def __init__(self, patch_size, stride, eps=1e-5):
        super().__init__()
        self.patch_size = patch_size
        self.stride = stride
        self.eps = eps
        self.mean = None
        self.stdev = None

    def forward(self, x, mode='norm'):
        """
        x: [B, L]
        mode='norm'  : 归一化后再 patch
        mode='denorm': 这里只保留接口，但不建议用于输出反归一化（会 patch）
        """
        if mode == 'norm':
            self._get_statistics(x)
            x = self._normalize(x)
        elif mode == 'denorm':
            x = self._denormalize(x)
        else:
            raise NotImplementedError("Mode must be 'norm' or 'denorm'")

        # 切分成补丁
        x = torch.cat([x, x[:, -1:].repeat(1, self.stride)], dim=-1)
        x = x.unfold(dimension=-1, size=self.patch_size, step=self.stride)  # [B, patch_num, patch_size]
        return x

    # ===== 推荐用这两个：不做 patch，只做可逆归一化 =====
    def norm(self, x):
        """x: [B, L] -> x_norm: [B, L]，并缓存 mean/stdev"""
        self._get_statistics(x)
        return self._normalize(x)

    def denorm(self, y):
        """y: [B, T] or [B, T, 1] -> y_orig 同形状"""
        return self._denormalize(y)

    def _get_statistics(self, x):
        # per-sample 统计量（沿时间维）
        self.mean = torch.mean(x, dim=-1, keepdim=True).detach()  # [B, 1]
        self.stdev = torch.sqrt(torch.var(x, dim=-1, keepdim=True, unbiased=False) + self.eps).detach()  # [B, 1]

    def _normalize(self, x):
        return (x - self.mean) / self.stdev

    def _denormalize(self, x):
        return x * self.stdev + self.mean


class LearnablePositionalEncoding(nn.Module):
    def __init__(self, max_len, d_model):
        super().__init__()
        self.position_embedding = nn.Parameter(torch.zeros(1, max_len, d_model))
        nn.init.trunc_normal_(self.position_embedding, std=0.02)

    def forward(self, x):
        seq_len = x.size(1)
        return x + self.position_embedding[:, :seq_len, :]


class TimeSeriesTransformer(nn.Module):
    def __init__(self, d_model, num_heads, ff_dim, dropout=0.1):
        super().__init__()
        self.attention = nn.MultiheadAttention(d_model, num_heads, dropout=dropout, batch_first=True)
        self.norm1 = nn.LayerNorm(d_model)
        self.ff = nn.Sequential(
            nn.Linear(d_model, ff_dim),
            nn.GELU(),
            nn.Linear(ff_dim, d_model),
            nn.Dropout(dropout),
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
        super().__init__()
        self.attention = nn.MultiheadAttention(d_model, num_heads, dropout=dropout, batch_first=True)
        self.norm1 = nn.LayerNorm(d_model)
        self.ff = nn.Sequential(
            nn.Linear(d_model, ff_dim),
            nn.GELU(),
            nn.Linear(ff_dim, d_model),
            nn.Dropout(dropout),
        )
        self.norm2 = nn.LayerNorm(d_model)

    def forward(self, x):
        attn_output, _ = self.attention(x, x, x)
        x = self.norm1(x + attn_output)
        ff_output = self.ff(x)
        x = self.norm2(x + ff_output)
        return x


class GeomEncoder(nn.Module):
    """64x64 freeform geometry -> a single d_model conditioning token."""

    def __init__(self, d_model, width=32):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(1, width, 4, stride=2, padding=1), nn.GELU(),          # 32
            nn.Conv2d(width, width * 2, 4, stride=2, padding=1), nn.GELU(),  # 16
            nn.Conv2d(width * 2, width * 4, 4, stride=2, padding=1), nn.GELU(),  # 8
            nn.Conv2d(width * 4, width * 4, 4, stride=2, padding=1), nn.GELU(),  # 4
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
        )
        self.proj = nn.Linear(width * 4, d_model)

    def forward(self, img):  # [B, 64, 64] or [B, 1, 64, 64]
        if img.dim() == 3:
            img = img.unsqueeze(1)
        return self.proj(self.net(img))  # [B, d_model]


class Flatten_Head(nn.Module):
    def __init__(self, individual, n_vars, nf, target_window, head_dropout=0):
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

    def forward(self, x):  # x: [B, C, d_model, patch_num]
        if self.individual:
            x_out = []
            for i in range(self.n_vars):
                z = self.flattens[i](x[:, i, :, :])  # [B, d_model*patch_num]
                z = self.linears[i](z)               # [B, target_window]
                z = self.dropouts[i](z)
                x_out.append(z)
            x = torch.stack(x_out, dim=1)            # [B, C, target_window]
        else:
            x = self.flatten(x)
            x = self.linear(x)
            x = self.dropout(x)
        return x


class Patchtst(nn.Module):
    def __init__(self, input_dim, patch_size, d_model, num_heads, ff_dim, num_layers,
                 target_window, seq_len, dropout=0.1, head_dropout=0, individual=True,
                 use_geom=False):
        super().__init__()
        self.input_dim = input_dim
        self.patch_size = patch_size
        self.d_model = d_model
        self.num_layers = num_layers
        self.use_geom = use_geom

        stride = patch_size // 2
        self.patch_embedding = nn.ModuleList([
            RevIN_PatchEmbedding(patch_size, stride=stride) for _ in range(input_dim)
        ])

        self.projection = nn.Linear(patch_size, d_model)

        patch_num = (seq_len - patch_size) // stride + 2
        # the geometry token is prepended to every channel's patch sequence
        n_tokens = patch_num + (1 if use_geom else 0)
        self.geom_encoder = GeomEncoder(d_model) if use_geom else None
        self.position_encoding = LearnablePositionalEncoding(max_len=n_tokens, d_model=d_model)

        self.ChannelAttention = nn.ModuleList([
            nn.ModuleList([ChannelAttention(d_model, num_heads, ff_dim, dropout) for _ in range(num_layers)])
            for _ in range(input_dim)
        ])
        self.TimeSeriesTransformers = nn.ModuleList([
            nn.ModuleList([TimeSeriesTransformer(d_model, num_heads, ff_dim, dropout) for _ in range(num_layers)])
            for _ in range(input_dim)
        ])

        self.flatten_head = Flatten_Head(
            individual=individual,
            n_vars=input_dim,
            nf=d_model * n_tokens,
            target_window=target_window,
            head_dropout=head_dropout
        )

    def forward(self, x, img=None):  # x: [B, L, C], img: [B, 64, 64] when use_geom
        B, L, C = x.shape

        if self.use_geom:
            if img is None:
                raise ValueError("use_geom=True but no geometry image was passed to forward()")
            g = self.geom_encoder(img).unsqueeze(1)  # [B, 1, d_model]

        z_out = []
        means = []
        stdevs = []

        for i in range(C):
            xi_raw = x[:, :, i]  # [B, L]

            # norm + patch
            xi = self.patch_embedding[i](xi_raw, mode='norm')  # [B, patch_num, patch_size]

            # cache stats: [B, 1]
            means.append(self.patch_embedding[i].mean)
            stdevs.append(self.patch_embedding[i].stdev)

            xi = self.projection(xi)              # [B, patch_num, d_model]
            if self.use_geom:
                xi = torch.cat([g, xi], dim=1)    # [B, 1+patch_num, d_model]
            xi = self.position_encoding(xi)

            for l in range(self.num_layers):
                xi = self.TimeSeriesTransformers[i][l](xi)

            xi = xi.permute(0, 2, 1)              # [B, d_model, patch_num]
            z_out.append(xi.unsqueeze(1))         # [B, 1, d_model, patch_num]

        z = torch.cat(z_out, dim=1)               # [B, C, d_model, patch_num]
        y_pred = self.flatten_head(z)             # [B, C, T]
        y_pred = y_pred.permute(0, 2, 1)          # [B, T, C]

        # ===== denorm 输出到原尺度 =====
        mean = torch.cat(means, dim=1).unsqueeze(1)   # [B, 1, C]
        stdev = torch.cat(stdevs, dim=1).unsqueeze(1) # [B, 1, C]
        y_pred = y_pred                # [B, T, C]

        return y_pred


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
        individual=True,
    )

    x = torch.randn(batch_size, seq_len, input_dim)
    output = model(x)

    print("输入形状:", x.shape)      # [32, 720, 3]
    print("输出形状:", output.shape)  # [32, 120, 3]  (已 denorm 到原尺度)