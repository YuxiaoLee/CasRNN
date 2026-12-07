"""
PINN: Physics-Informed Neural Network for damped oscillation.
Model outputs parameters of the signal:
  s(t) = sum_m A_m * exp(-alpha_m * t) * cos(omega_m * t + phi_m)
Loss is MSE between reconstructed s(t) and target time signal.
"""
import torch
import torch.nn as nn


# ---------- Image encoder (single CNN -> token) ----------
class ImageEncoderToken(nn.Module):
    """img: [B, 1, H, W] -> token: [B, 1, D]"""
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

    def forward(self, img: torch.Tensor) -> torch.Tensor:
        feat = self.net(img)
        tok = self.proj(feat)
        return tok.unsqueeze(1)


# ---------- Differentiable signal decoder (physics) ----------
def damped_osc_signal(
    t: torch.Tensor,
    A: torch.Tensor,
    alpha: torch.Tensor,
    omega: torch.Tensor,
    phi: torch.Tensor,
    use_cos: bool = True,
) -> torch.Tensor:
    """
    Compute s(t) = sum_m A_m * exp(-alpha_m * t) * cos(omega_m * t + phi_m).
    t: [T] or [B, T]
    A, alpha, omega, phi: [B, M] (M modes)
    Returns: [B, T] (or [T] if t 1D and params 1D)
    """
    if t.dim() == 1:
        t = t.unsqueeze(0)
        squeeze = True
    else:
        squeeze = False
    B, T = t.shape
    # t: [B, T], params: [B, M] -> need [B, M, T]
    t_exp = t.unsqueeze(1)  # [B, 1, T]
    A = A.unsqueeze(-1)    # [B, M, 1]
    alpha = alpha.unsqueeze(-1)
    omega = omega.unsqueeze(-1)
    phi = phi.unsqueeze(-1)

    decay = torch.exp(-alpha * t_exp)
    angle = omega * t_exp + phi
    if use_cos:
        osc = torch.cos(angle)
    else:
        osc = torch.sin(angle)
    s = (A * decay * osc).sum(dim=1)
    if squeeze:
        s = s.squeeze(0)
    return s


# ---------- Time-series encoder (0-400 input) ----------
class TimeEncoder(nn.Module):
    """time_series: [B, L, C] -> token: [B, d_model]"""
    def __init__(self, input_len: int, input_dim: int, d_model: int, dropout: float = 0.0):
        super().__init__()
        self.input_len = input_len
        self.input_dim = input_dim
        # 1D conv then pool, or linear
        self.net = nn.Sequential(
            nn.Conv1d(input_dim, 64, kernel_size=7, padding=3),
            nn.GELU(),
            nn.AdaptiveAvgPool1d(1),
            nn.Flatten(1),
            nn.Linear(64, d_model),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: [B, L, C] -> [B, d_model]"""
        x = x.transpose(1, 2)
        return self.net(x)


# ---------- PINN: Image (+ optional 0-400 time) -> params -> signal ----------
class PINNDampedOsc(nn.Module):
    """
    PINN: image (and optional time 0-400) -> latent -> (A_m, alpha_m, omega_m, phi_m).
    Reconstructed: s(t) = sum_m A_m * exp(-alpha_m*t) * cos(omega_m*t + phi_m).
    t_grid: 物理时间，只预测 400-1200 段 800 点，t[i] = (400+i)*dt_fs (fs)，dt_fs=0.1。
    """

    def __init__(
        self,
        n_modes: int = 16,
        n_channels: int = 1,
        seq_len: int = 800,
        d_model: int = 256,
        hidden: int = 512,
        dropout: float = 0.1,
        use_cos: bool = True,
        use_time_input: bool = True,
        input_len: int = 400,
        input_dim: int = 1,
        dt_fs: float = 0.1,
        t_start_idx: int = 400,
    ):
        super().__init__()
        self.n_modes = n_modes
        self.n_channels = n_channels
        self.seq_len = seq_len
        self.use_cos = use_cos
        self.use_time_input = use_time_input
        self.input_len = input_len
        self.input_dim = input_dim
        self.dt_fs = dt_fs

        self.img_encoder = ImageEncoderToken(d_model=d_model, dropout=0.0)
        if use_time_input:
            self.time_encoder = TimeEncoder(input_len=input_len, input_dim=input_dim, d_model=d_model, dropout=dropout)
            head_in = d_model * 2
        else:
            self.time_encoder = None
            head_in = d_model

        self.head = nn.Sequential(
            nn.Linear(head_in, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, n_channels * n_modes * 4),
        )
        self.global_head = nn.Sequential(
            nn.Linear(head_in, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, n_channels * 2),
        )
        # 物理时间：只预测 400-1200 段，t[i] = (t_start_idx + i) * dt_fs (fs)
        t_grid = dt_fs * (t_start_idx + torch.arange(seq_len, dtype=torch.float32))
        self.register_buffer("t_grid", t_grid)

    def _fuse_token(self, img: torch.Tensor, time_input: torch.Tensor | None = None) -> torch.Tensor:
        B = img.shape[0]
        tok = self.img_encoder(img).squeeze(1)
        if self.use_time_input:
            if time_input is None:
                time_tok = torch.zeros(B, tok.shape[1], device=tok.device, dtype=tok.dtype)
            else:
                time_tok = self.time_encoder(time_input)
            tok = torch.cat([tok, time_tok], dim=1)
        return tok

    def forward(self, img: torch.Tensor, time_input: torch.Tensor | None = None) -> dict:
        """
        img: [B, 1, H, W]
        time_input: [B, input_len, input_dim] or None (then use zeros if use_time_input)
        returns: params dict with keys A, alpha, omega, phi, each [B, n_channels, n_modes]
        """
        B = img.shape[0]
        tok = self._fuse_token(img, time_input)
        raw = self.head(tok)
        raw = raw.view(B, self.n_channels, self.n_modes, 4)
        global_raw = self.global_head(tok).view(B, self.n_channels, 2)

        A = torch.nn.functional.softplus(raw[..., 0]) + 1e-6
        alpha = torch.nn.functional.softplus(raw[..., 1]) + 1e-6
        omega = torch.nn.functional.softplus(raw[..., 2]) + 1e-6
        phi = raw[..., 3]
        gain = 1.0 + 0.1 * torch.tanh(global_raw[..., 0])
        bias = 0.1 * torch.tanh(global_raw[..., 1])

        return {"A": A, "alpha": alpha, "omega": omega, "phi": phi, "gain": gain, "bias": bias}

    def decode_signal(self, params: dict, t: torch.Tensor | None = None) -> torch.Tensor:
        """
        params: dict with A, alpha, omega, phi each [B, n_channels, n_modes]
        t: [T] or [B, T]; if None use self.t_grid
        returns: [B, T, n_channels] or [B, T] if n_channels==1
        """
        A, alpha, omega, phi = params["A"], params["alpha"], params["omega"], params["phi"]
        gain, bias = params["gain"], params["bias"]
        if t is None:
            t = self.t_grid.to(A.device)
        if t.dim() == 1:
            t = t.to(A.device).unsqueeze(0).expand(A.shape[0], -1)

        B, C, M = A.shape
        out_list = []
        for c in range(C):
            s = damped_osc_signal(
                t, A[:, c], alpha[:, c], omega[:, c], phi[:, c], use_cos=self.use_cos
            )
            out_list.append(s)
        out = torch.stack(out_list, dim=-1)
        return out * gain.unsqueeze(1) + bias.unsqueeze(1)

    def forward_signal(
        self,
        img: torch.Tensor,
        time_input: torch.Tensor | None = None,
        t: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """One call: (image [, time_input]) -> params -> signal [B, T, C]."""
        params = self.forward(img, time_input)
        return self.decode_signal(params, t)
