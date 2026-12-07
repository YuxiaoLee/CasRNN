import torch
import torch.nn as nn
import torch.nn.functional as F


# ========== Learnable Positional Encoding ==========
class LearnablePositionalEncoding(nn.Module):
    def __init__(self, max_len: int, d_model: int):
        super().__init__()
        self.position_embedding = nn.Parameter(torch.zeros(1, max_len, d_model))
        nn.init.trunc_normal_(self.position_embedding, std=0.02)

    def forward(self, x):  # [B, N, D]
        n = x.size(1)
        return x + self.position_embedding[:, :n, :]


# ========== Transformer Block (Self-Attn + FFN) ==========
class TransformerBlock(nn.Module):
    def __init__(self, d_model: int, num_heads: int, ff_dim: int, dropout: float = 0.1):
        super().__init__()
        self.attn = nn.MultiheadAttention(d_model, num_heads, dropout=dropout, batch_first=True)
        self.norm1 = nn.LayerNorm(d_model)
        self.ff = nn.Sequential(
            nn.Linear(d_model, ff_dim),
            nn.GELU(),
            nn.Linear(ff_dim, d_model),
            nn.Dropout(dropout),
        )
        self.norm2 = nn.LayerNorm(d_model)

    def forward(self, x):  # [B, N, D]
        a, _ = self.attn(x, x, x)
        x = self.norm1(x + a)
        x = self.norm2(x + self.ff(x))
        return x


# ========== PatchTST-style Flatten Head ==========
class FlattenHead(nn.Module):
    """
    tokens: [B, C, D, Np] -> flatten -> [B, C, T_out]
    """
    def __init__(self, n_vars: int, nf: int, target_window: int, individual: bool = True, head_dropout: float = 0.0):
        super().__init__()
        self.individual = individual
        self.n_vars = n_vars
        self.target_window = target_window

        if individual:
            self.flattens = nn.ModuleList([nn.Flatten(start_dim=-2) for _ in range(n_vars)])
            self.linears = nn.ModuleList([nn.Linear(nf, target_window) for _ in range(n_vars)])
            self.dropouts = nn.ModuleList([nn.Dropout(head_dropout) for _ in range(n_vars)])
        else:
            self.flatten = nn.Flatten(start_dim=-2)
            self.linear1 = nn.Linear(nf, 2*target_window)
            self.dropout = nn.Dropout(head_dropout)
            self.linear2 = nn.Linear(2*target_window, target_window)
            self.GELU = nn.GELU()

    def forward(self, x):  # [B, C, D, Np]
        if self.individual:
            outs = []
            for i in range(self.n_vars):
                z = self.flattens[i](x[:, i, :, :])
                z = self.linears[i](z)
                z = self.dropouts[i](z)
                outs.append(z)
            return torch.stack(outs, dim=1)
        else:
            z = self.flatten(x)
            z = self.linear(z)
            z = self.GELU(z)
            z = self.dropout(z)
            z = self.linear2(z)
            return z


# ========== Multi-Head FiLM (Feature-wise Linear Modulation) ==========
class MultiHeadFiLM(nn.Module):
    """
    FiLM: output = γ * x + β, with γ, β predicted from condition.
    Multi-head over N (sequence): split N into num_heads groups; each group has its own (γ_h, β_h) in R^D.
    x: [B, N, D], cond: [B, 1, D] or [B, D] -> out: [B, N, D]. Requires N % num_heads == 0.
    """
    def __init__(self, d_model: int, num_heads: int, cond_dim: int | None = None):
        super().__init__()
        self.d_model = d_model
        self.num_heads = num_heads
        cdim = cond_dim if cond_dim is not None else d_model
        self.proj_scale = nn.Linear(cdim, num_heads * d_model)
        self.proj_shift = nn.Linear(cdim, num_heads * d_model)

    def forward(self, x: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        if cond.dim() == 3:
            cond = cond.squeeze(1)
        gamma = self.proj_scale(cond)
        beta = self.proj_shift(cond)
        B, N, D = x.shape
        n_pad = (self.num_heads - N % self.num_heads) % self.num_heads
        if n_pad > 0:
            x = F.pad(x, (0, 0, 0, n_pad), value=0.0)
        N_ = x.size(1)
        gamma = gamma.view(B, self.num_heads, D).unsqueeze(2)
        beta = beta.view(B, self.num_heads, D).unsqueeze(2)
        x = x.view(B, self.num_heads, N_ // self.num_heads, D)
        out = (gamma * x + beta).reshape(B, N_, D)
        if n_pad > 0:
            out = out[:, :N, :]
        return out


# ========== CNN Image Encoder -> 1 token ==========
class ImageEncoderToken(nn.Module):
    """
    img: [B,1,H,W] -> token: [B,1,D]
    """
    def __init__(self, d_model: int = 256, dropout: float = 0.0):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(1, 32, 3, padding=1), nn.GELU(),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1), nn.GELU(),
            nn.MaxPool2d(2),
            nn.Conv2d(64, 128, 3, padding=1), nn.GELU(),
            nn.MaxPool2d(2),
            nn.Conv2d(128, 256, 3, padding=1), nn.GELU(),
            nn.AdaptiveAvgPool2d((1, 1)),
        )
        self.proj = nn.Sequential(
            nn.Flatten(1),
            nn.Linear(256, d_model),
            nn.Dropout(dropout),
        )

    def forward(self, img):
        feat = self.net(img)
        tok = self.proj(feat)
        return tok.unsqueeze(1)


# ========== Per-stage image encoder (4 independent CNNs, one per stage) ==========
class StagewiseTimeImgModel(nn.Module):
    """4 independent img_encoders (img_encoders[0]..[3]), encode_img(img, stage=k) for stage 1..4."""
    def __init__(self, d_model: int = 256):
        super().__init__()
        self.img_encoders = nn.ModuleList([
            ImageEncoderToken(d_model=d_model, dropout=0.0) for _ in range(4)
        ])

    def encode_img(self, img, stage: int | None = None):
        """stage: 1..4; if None returns list of 4 tokens."""
        if stage is None:
            return [self.img_encoders[k](img) for k in range(4)]
        return self.img_encoders[stage - 1](img)

    def get_encoder_parameters(self):
        """All encoder params for one optimizer (detach: only current stage gets grad)."""
        from itertools import chain
        return chain(
            self.img_encoders[0].parameters(),
            self.img_encoders[1].parameters(),
            self.img_encoders[2].parameters(),
            self.img_encoders[3].parameters(),
        )

    def get_encoder_module(self, stage: int):
        """Return encoder for stage 1..4 (for trainable / save/load)."""
        if stage < 1 or stage > 4:
            return None
        return self.img_encoders[stage - 1]


# ========== Dual-Branch PatchTST (Time + Image, mid-fusion) ==========
class PatchTST_TimeImg_MidFusion(nn.Module):
    """
    x: [B, L, C], img: [B, 1, H, W]
    out: [B, T_out, C]
    """
    def __init__(
        self,
        input_dim: int,
        seq_len: int,
        target_window: int,
        patch_size: int = 25,
        stride: int | None = None,
        d_model: int = 256,
        num_heads: int = 8,
        ff_dim: int = 512,
        time_layers: int = 4,
        fuse_layers: int = 2,
        dropout: float = 0.1,
        head_dropout: float = 0.0,
        individual_head: bool = True,
        img_dropout: float = 0.0,
        gate_init: float = -4.0,
    ):
        super().__init__()
        self.input_dim = input_dim
        self.seq_len = seq_len
        self.target_window = target_window
        self.patch_size = patch_size
        self.stride = stride if stride is not None else patch_size // 2
        self.d_model = d_model

        self.patch_num = (seq_len - patch_size) // self.stride + 2

        self.proj = nn.Linear(patch_size, d_model)
        self.pos_time = LearnablePositionalEncoding(self.patch_num, d_model)
        # per-channel time encoder (like PatchTST)
        self.time_blocks = nn.ModuleList([
            nn.ModuleList([TransformerBlock(d_model, num_heads, ff_dim, dropout) for _ in range(time_layers)])
            for _ in range(input_dim)
        ])
        self.img_encoder = ImageEncoderToken(d_model=d_model, dropout=img_dropout)
        self.pos_fuse = LearnablePositionalEncoding(self.patch_num, d_model)
        self.fuse_blocks = nn.ModuleList([
            TransformerBlock(d_model, num_heads, ff_dim, dropout) for _ in range(fuse_layers)
        ])
        self.img_gate = nn.Parameter(torch.tensor(gate_init, dtype=torch.float32))
        self.layer_norm_img = nn.LayerNorm(d_model)
        self.layer_norm_time = nn.LayerNorm(d_model)

        nf = d_model * self.patch_num
        self.head = FlattenHead(
            n_vars=input_dim,
            nf=nf,
            target_window=target_window,
            individual=individual_head,
            head_dropout=head_dropout,
        )

    def _patchify(self, x_norm_1d: torch.Tensor) -> torch.Tensor:
        x_pad = torch.cat([x_norm_1d, x_norm_1d[:, -1:].repeat(1, self.stride)], dim=-1)
        patches = x_pad.unfold(dimension=-1, size=self.patch_size, step=self.stride)
        return patches

    def forward(self, x, img):
        B, L, C = x.shape
        if L != self.seq_len or C != self.input_dim:
            raise ValueError(f"Expected x [B,{self.seq_len},{self.input_dim}], got {x.shape}")

        z_list = []
        mu_list = []
        sd_list = []
        img_tok = self.img_encoder(img)

        for i in range(self.input_dim):
            xi = x[:, :, i]
            mu = xi.mean(dim=-1, keepdim=True).detach()
            sd = (xi.var(dim=-1, keepdim=True, unbiased=False) + 1e-5).sqrt().detach()
            mu_list.append(mu)
            sd_list.append(sd)
            x_norm = (xi - mu) / sd

            patches = self._patchify(x_norm)
            if patches.size(1) != self.patch_num:
                raise ValueError(f"Patch count mismatch: got {patches.size(1)}, expected {self.patch_num}")
            t_tok = self.proj(patches)
            t_tok = self.pos_time(t_tok)
            for blk in self.time_blocks[i]:
                t_tok = blk(t_tok)

            g = F.silu(self.layer_norm_img(img_tok))
            tok = self.layer_norm_time(t_tok) * g
            tok = self.pos_fuse(tok)
            for blk in self.fuse_blocks:
                tok = blk(tok)
            tok_time = tok.permute(0, 2, 1)
            z_list.append(tok_time.unsqueeze(1))

        z = torch.cat(z_list, dim=1)
        y_pred = self.head(z)
        y_pred = y_pred.permute(0, 2, 1)
        mu = torch.cat(mu_list, dim=1).unsqueeze(1)
        sd = torch.cat(sd_list, dim=1).unsqueeze(1)
        y_pred = y_pred 
        return y_pred


# ========== Stage model that takes external img_tok (for shared encoder in train/test) ==========
class PatchTST_Time_UseImgToken(nn.Module):
    """
    Same as PatchTST_TimeImg_MidFusion but takes (x, img_tok); no internal img_encoder.
    """
    def __init__(
        self,
        input_dim: int,
        seq_len: int,
        target_window: int,
        patch_size: int = 25,
        stride: int | None = None,
        d_model: int = 256,
        num_heads: int = 8,
        film_num_heads: int | None = None,
        ff_dim: int = 512,
        time_layers: int = 4,
        fuse_layers: int = 2,
        dropout: float = 0.1,
        head_dropout: float = 0.0,
        individual: bool = True,
    ):
        super().__init__()
        self.input_dim = input_dim
        self.seq_len = seq_len
        self.target_window = target_window
        self.patch_size = patch_size
        self.stride = stride if stride is not None else patch_size // 2
        self.d_model = d_model
        film_h = film_num_heads if film_num_heads is not None else num_heads

        self.patch_num = (seq_len - patch_size) // self.stride + 2

        self.proj = nn.Linear(patch_size, d_model)
        self.pos_time = LearnablePositionalEncoding(self.patch_num, d_model)
        self.time_blocks = nn.ModuleList([
            nn.ModuleList([TransformerBlock(d_model, num_heads, ff_dim, dropout) for _ in range(time_layers)])
            for _ in range(input_dim)
        ])
        self.pos_fuse = LearnablePositionalEncoding(self.patch_num, d_model)
        # time encoder: pure Transformer
        self.fuse_blocks = nn.ModuleList([
            TransformerBlock(d_model, num_heads, ff_dim, dropout) for _ in range(fuse_layers)
        ])
        self.layer_norm_time = nn.LayerNorm(d_model)
        # fusion: first one FiLM right after time encoder, then for each fuse layer: Transformer + FiLM
        self.film_layers = fuse_layers + 1
        self.film = nn.ModuleList([MultiHeadFiLM(d_model, film_h, cond_dim=d_model) for _ in range(self.film_layers)])

        nf = d_model * self.patch_num
        self.head = FlattenHead(
            n_vars=input_dim,
            nf=nf,
            target_window=target_window,
            individual=individual,
            head_dropout=head_dropout,
        )

    def _patchify(self, x_norm_1d: torch.Tensor) -> torch.Tensor:
        x_pad = torch.cat([x_norm_1d, x_norm_1d[:, -1:].repeat(1, self.stride)], dim=-1)
        patches = x_pad.unfold(dimension=-1, size=self.patch_size, step=self.stride)
        return patches

    def forward(self, x: torch.Tensor, img_tok: torch.Tensor):
        """
        x: [B,L,C], img_tok: [B,1,D] (from shared encoder)
        return: [B,T_out,C]
        """
        B, L, C = x.shape
        if L != self.seq_len or C != self.input_dim:
            raise ValueError(f"Expected x [B,{self.seq_len},{self.input_dim}], got {x.shape}")
        if img_tok.ndim != 3 or img_tok.shape[0] != B or img_tok.shape[-1] != self.d_model:
            raise ValueError(f"Expected img_tok [B,1,{self.d_model}], got {img_tok.shape}")

        z_list = []
        mu_list = []
        sd_list = []

        for i in range(self.input_dim):
            xi = x[:, :, i]
            mu = xi.mean(dim=-1, keepdim=True).detach()
            sd = (xi.var(dim=-1, keepdim=True, unbiased=False) + 1e-5).sqrt().detach()
            mu_list.append(mu)
            sd_list.append(sd)
            x_norm = (xi - mu) / sd

            patches = self._patchify(x_norm)
            if patches.size(1) != self.patch_num:
                raise ValueError(f"Patch count mismatch: got {patches.size(1)}, expected {self.patch_num}")
            t_tok = self.proj(patches)
            t_tok = self.pos_time(t_tok)
            for blk in self.time_blocks[i]:
                t_tok = blk(t_tok)

            # time & image dual branches -> first FiLM
            tok = self.layer_norm_time(t_tok)
            tok = self.film[0](tok, img_tok)

            # then positional encoding for fusion
            tok = self.pos_fuse(tok)
            # fusion stack: each Transformer layer followed by its own FiLM
            for j, blk in enumerate(self.fuse_blocks):
                tok = blk(tok)
                tok = self.film[j + 1](tok, img_tok)
            tok_time = tok.permute(0, 2, 1)
            z_list.append(tok_time.unsqueeze(1))

        z = torch.cat(z_list, dim=1)
        y_pred = self.head(z)
        y_pred = y_pred.permute(0, 2, 1)
        mu = torch.cat(mu_list, dim=1).unsqueeze(1)
        sd = torch.cat(sd_list, dim=1).unsqueeze(1)
        y_pred = y_pred
        return y_pred


if __name__ == "__main__":
    B, N, D = 2, 10, 256
    film = MultiHeadFiLM(d_model=D, num_heads=8)
    xx = torch.randn(B, N, D)
    cond = torch.randn(B, 1, D)
    out = film(xx, cond)
    assert out.shape == xx.shape
    print("MultiHeadFiLM:", xx.shape, "cond:", cond.shape, "->", out.shape)

    B = 2
    L = 400
    C = 3
    T_out = 200
    x = torch.randn(B, L, C)
    img = torch.randn(B, 1, 64, 64)

    model = PatchTST_TimeImg_MidFusion(
        input_dim=C,
        seq_len=L,
        target_window=T_out,
        patch_size=25,
        stride=12,
        d_model=256,
        num_heads=8,
        ff_dim=512,
        time_layers=3,
        fuse_layers=2,
        dropout=0.1,
        head_dropout=0.1,
        individual_head=True,
        img_dropout=0.0,
        gate_init=-4.0,
    )
    y = model(x, img)
    print("PatchTST_TimeImg_MidFusion: x:", x.shape, "img:", img.shape, "y:", y.shape)

    shared = StagewiseTimeImgModel(d_model=256)
    img_tok = shared.encode_img(img, stage=1)
    stage = PatchTST_Time_UseImgToken(
        input_dim=C,
        seq_len=L,
        target_window=T_out,
        patch_size=25,
        stride=12,
        d_model=256,
        num_heads=8,
        ff_dim=512,
        time_layers=3,
        fuse_layers=2,
        dropout=0.1,
        head_dropout=0.1,
        individual=True,
    )
    y2 = stage(x, img_tok)
    print("PatchTST_Time_UseImgToken: x:", x.shape, "img_tok:", img_tok.shape, "y:", y2.shape)
