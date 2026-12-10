"""
Frequency-domain PINN for the freeform dataset (the fix for model/PINN_damped_osc.py).

Every freeform trace is made by dataset_process/make_freeform_dataset.py as

    y(t) = 10 * Re IFFT[ g(f) X(f) S(f) ]          (x10 as in EMDataset / prefix_sweep_ols.py)

with X(f) the FFT of the CST pulse (dataset/input_fs.txt), g(f) the 0.2 cosine taper on the
600-1200 nm band (zero outside it) and S(f) the structure's complex spectrum. Only the 50 FFT bins
inside the band enter, so a trace is an exactly known linear function of S on those bins.
`ForwardOperator` is that function, built from the generator's own code; it reproduces the stored
traces to float32 precision (freeform_train/FD_PINN/check_operator.py).

`FDPINN` maps the prefix y[0:P] (all three channels) to S(f) on those bins and then through the
operator to the whole trace, so every prediction is the response of some spectrum to the real
pulse. S(f) has two parts:

  * a linear estimate S_lin = W z + b from the whitened prefix z, started at the closed-form
    per-channel ridge solution (`ridge_init`), so the untrained model already equals ridge;
  * a resonance part from an MLP. With head="poles" it is K resonances shared by the three
    polarization channels (xx, xy, yy), with per-channel complex residues, plus a slow background:

    S_res,c(f) = exp(-i 2 pi f tau) * [ sum_k ( r_ck / (g_k + i (f - f_k)) + conj(r_ck) / (g_k + i (f + f_k)) )
                                        + b0_c + b1_c u(f) ]

    f_k and g_k (half width at half maximum) are in THz, u(f) maps the band to [-1, 1] and tau is
    the port delay (one learned number; a de-embedded dataset version subtracts its shift). The
    poles stay inside the band (265-490 THz, where the taper is at least 0.1; a resonance outside
    only adds background, which b0 and b1 carry) and no narrower than g = 2.5 THz, half the 5 THz
    FFT spacing, since the 200 fs traces cannot resolve narrower lines. In time,
    each pole is a damped oscillation exp(-2 pi g_k t) cos(2 pi f_k t + phase) that starts when the
    pulse drives it: the damped-oscillator PINN written in the frequency domain. With head="free"
    the MLP outputs S on the 50 bins directly (ablation without the resonance structure).

This removes the two reasons the time-domain PINN never learned: its decay was timed from t = 0
while the window starts at 40 fs (softplus(0) = 0.69/fs leaves ~1e-12 of each oscillator by then),
and its frequencies started near 110 THz, outside the 250-500 THz band.

Whitening: each channel's 400-sample prefix has variances spread over 17 decades, and the linear
predictor needs the faint directions. The prefix is therefore projected onto its principal
directions per channel and scaled to unit variance, in float64. Least squares in that basis is
well conditioned, and it predicts better than the eigen-solution of the normal equations in
utils/prefix_sweep_ols.py, which squares an enormous condition number (test MSE 0.0324 against
0.0353 on the reference benchmark). The linear part sees all directions of its own channel, as in
per-channel ridge. The MLP sees only directions with variance above 1e-8 of the largest: the faint
ones carry float32 rounding noise, and an MLP given them memorises individual training traces.
"""
import math

import numpy as np
import torch
import torch.nn as nn

SCALE = 10.0  # EMDataset / prefix_sweep_ols.py units


def build_operator_numpy(input_file, n_points=2000, max_time=200.0, wl_min_nm=600.0, wl_max_nm=1200.0,
                         n_wl=61, taper_ratio=0.2):
    """Operator of make_freeform_dataset.py on its own time grid, restricted to the in-band bins.

    Returns (A, f_bins, t): A [n_points, F] complex with y[n] = Re sum_k A[n, k] S_k (unscaled
    traces), f_bins [F] in THz, t [n_points] in fs. Uses the generator's functions, so the pulse
    parsing, time grid, band edges and taper are the generator's.
    """
    from scipy.fft import fft, fftfreq
    from scipy.interpolate import interp1d
    from dataset_process.make_freeform_dataset import read_time_data, cosine_taper_band, c0

    t_in, x_in = read_time_data(input_file, max_time=max_time)
    t = np.linspace(t_in[0], t_in[-1], int(n_points))
    x = interp1d(t_in, x_in, kind="linear", bounds_error=False, fill_value=0.0)(t)
    X = fft(x)
    f = fftfreq(len(t), d=(t[1] - t[0]) * 1e-15) / 1e12
    f_meas = (c0 / (np.linspace(wl_min_nm, wl_max_nm, n_wl) * 1e-9)) / 1e12
    fmin, fmax = float(f_meas.min()), float(f_meas.max())
    k = np.where((f >= fmin) & (f <= fmax))[0]  # positive in-band bins; negatives are their conjugates
    g = cosine_taper_band(np.abs(f[k]), fmin, fmax, taper_ratio=taper_ratio)
    n = np.arange(len(t))
    # ifft(Z)[n] = (1/N) sum Z_k e^{+i 2 pi k n / N}; the conjugate negative bins double the real part
    A = (2.0 / len(t)) * (g * X[k])[None, :] * np.exp(2j * np.pi * np.outer(n, k) / len(t))
    return A, f[k], t


class ForwardOperator(nn.Module):
    """S [B, C, F] complex (on the in-band FFT bins) -> trace [B, C, T] in x10 units."""

    def __init__(self, input_file, n_points=2000, max_time=200.0, taper_ratio=0.2, scale=SCALE):
        super().__init__()
        A, f_bins, t = build_operator_numpy(input_file, n_points=n_points, max_time=max_time,
                                            taper_ratio=taper_ratio)
        self.register_buffer("A_re", torch.tensor(scale * A.real, dtype=torch.float32))
        self.register_buffer("A_im", torch.tensor(scale * A.imag, dtype=torch.float32))
        self.register_buffer("f_bins", torch.tensor(f_bins, dtype=torch.float32))
        self.dt_fs = float(t[1] - t[0])
        self.n_points = int(n_points)

    @property
    def n_bins(self):
        return self.f_bins.numel()

    def forward(self, S, t0=0, t1=None):
        t1 = self.n_points if t1 is None else t1
        return S.real @ self.A_re[t0:t1].T - S.imag @ self.A_im[t0:t1].T

    def real_matrix(self, t0, t1):
        """[t1-t0, 2F] real matrix M with y = M s for s = (Re S_0, Im S_0, Re S_1, ...) of one channel."""
        M = torch.zeros(t1 - t0, 2 * self.n_bins, dtype=torch.float64, device=self.A_re.device)
        M[:, 0::2] = self.A_re[t0:t1].double()
        M[:, 1::2] = -self.A_im[t0:t1].double()
        return M


def prefix_whitening(X, rel_cut=1e-14):
    """Per-channel PCA whitening of prefixes X [N, C, P] (numpy). Keeps the directions whose variance
    is above rel_cut x the largest of that channel. Returns (mean [C*P], W [C*P, d], rel_var [d],
    channel [d]) with z = (x_flat - mean) @ W; rel_var and channel describe each column of z."""
    N, C, P = X.shape
    mean = X.reshape(N, -1).mean(0).astype(np.float64)
    blocks, rel, chan = [], [], []
    for c in range(C):
        Xc = X[:, c, :].astype(np.float64) - mean[c * P:(c + 1) * P]
        ev, V = np.linalg.eigh(Xc.T @ Xc / N)
        keep = ev > rel_cut * ev.max()
        blocks.append(V[:, keep] / np.sqrt(ev[keep]))
        rel.append(ev[keep] / ev.max())
        chan.append(np.full(int(keep.sum()), c))
    W = np.zeros((C * P, sum(b.shape[1] for b in blocks)))
    col = 0
    for c, b in enumerate(blocks):
        W[c * P:(c + 1) * P, col:col + b.shape[1]] = b
        col += b.shape[1]
    return mean, W, np.concatenate(rel), np.concatenate(chan)


class ResBlock(nn.Module):
    def __init__(self, width, dropout=0.0):
        super().__init__()
        self.net = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, width), nn.GELU(),
                                 nn.Dropout(dropout), nn.Linear(width, width))

    def forward(self, x):
        return x + self.net(x)


class FDPINN(nn.Module):
    def __init__(self, operator: ForwardOperator, prefix_len=400, n_channels=3, n_poles=16,
                 hidden=512, depth=3, dropout=0.1, head="poles", tau_init=20.0, learn_tau=True,
                 deembed_fs=0.0, in_scale=1.0, f_range=(265.0, 490.0), gamma_init=8.5,
                 gamma_min=2.5, whiten=None, linear_skip=True, mlp_cut=1e-8, mlp_sees_linear=True,
                 head_gain=0.02, pole_gain=None):
        """whiten = the tuple from prefix_whitening (stored in checkpoints), or None for raw
        prefixes divided by in_scale (then the linear part mixes channels and has no ridge start).
        mlp_sees_linear: the MLP also gets the linear spectrum estimate S_lin, a denoised summary
        of every prefix direction, including the faint ones it does not see directly.
        head_gain scales the features entering the output heads. The heads start at zero, and
        Adam's first steps move every weight by about the learning rate; summed over the hidden
        units that would set the residues to ~0.1, the size of S itself, wrecking the linear start.
        A small gain keeps the early changes to S small. pole_gain does the same for the pole
        positions and widths (default: head_gain); those move S only once residues exist, so a
        larger value lets the resonances move further from where they start."""
        super().__init__()
        self.head_gain = float(head_gain)
        self.pole_gain = float(head_gain if pole_gain is None else pole_gain)
        if head not in ("poles", "free"):
            raise ValueError("head must be 'poles' or 'free'")
        self.op = operator
        self.prefix_len, self.C, self.K, self.head_type = prefix_len, n_channels, n_poles, head
        self.f_lo, self.f_hi = map(float, f_range)
        self.gamma_min = float(gamma_min)
        self.deembed_fs = float(deembed_fs)
        self.register_buffer("in_scale", torch.tensor(float(in_scale)))
        fb = operator.f_bins
        F = operator.n_bins
        self.register_buffer("u", (2.0 * fb - (fb.max() + fb.min())) / (fb.max() - fb.min()))

        tau = torch.tensor(float(tau_init))
        self.tau_port = nn.Parameter(tau) if learn_tau else None
        if not learn_tau:
            self.register_buffer("tau_fixed", tau)

        d_raw = n_channels * prefix_len
        if whiten is not None:
            mean, W, rel_var, chan = (np.asarray(a) for a in whiten)
            # float64: the faint directions need it (their weights reach ~1e9 and float32 cancels them)
            self.register_buffer("w_mean", torch.as_tensor(mean, dtype=torch.float64))
            self.register_buffer("w_mat", torch.as_tensor(W, dtype=torch.float64))
            self.register_buffer("z_chan", torch.as_tensor(chan, dtype=torch.long))
            self.register_buffer("mlp_idx", torch.as_tensor(np.nonzero(rel_var > mlp_cut)[0], dtype=torch.long))
            out_chan = np.repeat(np.arange(n_channels), 2 * F)
            self.register_buffer("skip_mask", torch.as_tensor(out_chan[:, None] == chan[None, :], dtype=torch.float32))
            d_in, d_mlp = W.shape[1], self.mlp_idx.numel()
        else:
            self.w_mat = self.z_chan = self.mlp_idx = self.skip_mask = None
            d_in = d_mlp = d_raw

        # linear part: z -> S on the bins (layout per channel: Re S_0, Im S_0, Re S_1, ...)
        self.skip = nn.Linear(d_in, n_channels * F * 2) if linear_skip else None
        if self.skip is not None:
            nn.init.zeros_(self.skip.weight)
            nn.init.zeros_(self.skip.bias)

        self.mlp_sees_linear = bool(mlp_sees_linear and self.skip is not None)
        self.register_buffer("slin_scale", torch.tensor(1.0))   # set by ridge_init
        self.inp = nn.Sequential(nn.Linear(d_mlp + (n_channels * F * 2 if self.mlp_sees_linear else 0), hidden),
                                 nn.GELU())
        self.blocks = nn.Sequential(*[ResBlock(hidden, dropout) for _ in range(max(depth - 1, 0))])
        self.norm = nn.LayerNorm(hidden)

        if head == "poles":
            # positions/widths: zero weights and biases at an even spread across the band, so every
            # structure starts from the same in-band resonances and the encoder moves them
            self.pole_head = nn.Linear(hidden, 2 * n_poles)
            nn.init.zeros_(self.pole_head.weight)
            f0 = torch.linspace(self.f_lo + 0.08 * (self.f_hi - self.f_lo),
                                self.f_hi - 0.08 * (self.f_hi - self.f_lo), n_poles)
            p = (f0 - self.f_lo) / (self.f_hi - self.f_lo)
            g0 = torch.full((n_poles,), float(gamma_init) - self.gamma_min)
            with torch.no_grad():
                self.pole_head.bias[:n_poles] = torch.log(p / (1 - p))
                self.pole_head.bias[n_poles:] = torch.log(torch.expm1(g0))
            # residues (as peak heights rho = r / g) and background per channel; start at zero
            self.amp_head = nn.Linear(hidden, n_channels * (2 * n_poles + 4))
            nn.init.zeros_(self.amp_head.weight)
            nn.init.zeros_(self.amp_head.bias)
        else:
            self.s_head = nn.Linear(hidden, n_channels * F * 2)
            nn.init.zeros_(self.s_head.weight)
            nn.init.zeros_(self.s_head.bias)

    # ------------------------------------------------------------------ pieces
    @property
    def tau_eff(self):
        tau = self.tau_port if self.tau_port is not None else self.tau_fixed
        return tau - self.deembed_fs

    def tau_port_fs(self):
        """Learned port delay in fs, in the reference (not de-embedded) frame."""
        return float(self.tau_eff.detach()) + self.deembed_fs

    def features(self, prefix):
        x = prefix.reshape(prefix.shape[0], -1)
        if self.w_mat is None:
            return x / self.in_scale
        return ((x.double() - self.w_mean) @ self.w_mat).float()

    def encode(self, prefix, z=None):
        """Hidden features for the heads."""
        z = self.features(prefix) if z is None else z
        x = z[:, self.mlp_idx] if self.mlp_idx is not None else z
        if self.mlp_sees_linear:
            s = self.linear_part(z)
            x = torch.cat([x, torch.cat([s.real, s.imag], -1).flatten(1) / self.slin_scale], 1)
        return self.norm(self.blocks(self.inp(x)))

    def poles(self, h):
        raw = self.pole_head(self.pole_gain * h)
        f_k = self.f_lo + (self.f_hi - self.f_lo) * torch.sigmoid(raw[:, :self.K])
        g_k = self.gamma_min + nn.functional.softplus(raw[:, self.K:])
        return f_k, g_k

    def linear_part(self, z):
        w = self.skip.weight if self.skip_mask is None else self.skip.weight * self.skip_mask
        a = nn.functional.linear(z, w, self.skip.bias).view(z.shape[0], self.C, -1, 2)
        return torch.complex(a[..., 0], a[..., 1])

    def spectrum(self, prefix):
        """prefix [B, C, P] (x10 units) -> S [B, C, F] complex at the port, plus the parameters."""
        z = self.features(prefix)
        h = self.encode(prefix, z)
        B, f = prefix.shape[0], self.op.f_bins
        params = {}
        if self.head_type == "poles":
            f_k, g_k = self.poles(h)                                       # [B, K]
            a = self.amp_head(self.head_gain * h).view(B, self.C, 2 * self.K + 4)
            rho = torch.complex(a[..., :self.K], a[..., self.K:2 * self.K])  # [B, C, K]
            b0 = torch.complex(a[..., 2 * self.K], a[..., 2 * self.K + 1])  # [B, C]
            b1 = torch.complex(a[..., 2 * self.K + 2], a[..., 2 * self.K + 3])
            r = rho * g_k[:, None, :].to(rho.dtype)                         # residue = peak height x width
            ff = f[None, :, None]                                           # [1, F, 1]
            gg = g_k[:, None, :].expand(-1, f.numel(), -1)
            P1 = 1.0 / torch.complex(gg, ff - f_k[:, None, :])
            P2 = 1.0 / torch.complex(gg, ff + f_k[:, None, :])
            S = torch.einsum("bck,bfk->bcf", r, P1) + torch.einsum("bck,bfk->bcf", r.conj(), P2)
            S = S + b0[..., None] + b1[..., None] * self.u
            params.update(f_k=f_k, g_k=g_k, rho=rho, b0=b0, b1=b1)
        else:
            a = self.s_head(self.head_gain * h).view(B, self.C, f.numel(), 2)
            S = torch.complex(a[..., 0], a[..., 1])
        S = S * torch.exp(torch.complex(torch.zeros_like(f), -2.0 * math.pi * 1e-3 * f * self.tau_eff))
        if self.skip is not None:
            S = S + self.linear_part(z)
        return S, params

    def forward(self, prefix, t0=0, t1=None):
        S, params = self.spectrum(prefix)
        return self.op(S, t0, t1), S, params


@torch.no_grad()
def ridge_init(model, Xtr, Xva, t0, t1, sel=None, lam_grid=(0.0, 1e-8, 1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1),
               eps=1e-10):
    """Set the linear part to the closed-form per-channel ridge predictor of y[t0:t1], written as a
    spectrum: B (whitened prefix -> y[t0:t1]) becomes W = M+ B, where M is the operator on that
    window. Every trace is M times its true spectrum, so M W z = B z up to the small Tikhonov term
    eps. Ridge fits each output sample separately, so including the input window changes nothing
    for the target and makes the linear spectrum reproduce the input as well. Lambda is picked by
    validation MSE on sel = (s0, s1) (default the whole window). Needs a whitened model. Returns the
    lambdas and validation MSEs per channel."""
    s0, s1 = sel if sel is not None else (t0, t1)
    if model.skip is None or model.w_mat is None:
        raise ValueError("ridge_init needs whitening and the linear part")
    dev = model.skip.weight.device
    Ztr = torch.cat([model.features(Xtr[i:i + 4096, :, :model.prefix_len].to(dev)) for i in range(0, len(Xtr), 4096)]).double()
    Zva = torch.cat([model.features(Xva[i:i + 4096, :, :model.prefix_len].to(dev)) for i in range(0, len(Xva), 4096)]).double()
    M = model.op.real_matrix(t0, t1)
    MtM = M.T @ M
    Mp = torch.linalg.solve(MtM + eps * MtM.diagonal().mean() * torch.eye(MtM.shape[0], dtype=M.dtype, device=dev), M.T)
    W = torch.zeros_like(model.skip.weight, dtype=torch.float64)
    b = torch.zeros_like(model.skip.bias, dtype=torch.float64)
    n2 = 2 * model.op.n_bins
    out = []
    for c in range(model.C):
        cols = model.z_chan == c
        Z, Zv = Ztr[:, cols], Zva[:, cols]
        Y, Yv = Xtr[:, c, t0:t1].to(dev).double(), Xva[:, c, t0:t1].to(dev).double()
        zm, ym = Z.mean(0), Y.mean(0)
        G = (Z - zm).T @ (Z - zm) / len(Z)
        R = (Z - zm).T @ (Y - ym) / len(Z)
        best = None
        for lam in lam_grid:
            Bc = torch.linalg.solve(G + lam * torch.eye(G.shape[0], dtype=G.dtype, device=dev), R)
            m = float((((Zv - zm) @ Bc + ym - Yv)[:, s0 - t0:s1 - t0] ** 2).mean())
            if best is None or m < best[0]:
                best = (m, lam, Bc)
        m, lam, Bc = best
        W[c * n2:(c + 1) * n2][:, cols] = Mp @ Bc.T
        b[c * n2:(c + 1) * n2] = Mp @ (ym - zm @ Bc)
        out.append(dict(channel=c, lam=lam, val_mse=m))
    model.skip.weight.copy_(W.float())
    model.skip.bias.copy_(b.float())
    s = model.linear_part(Ztr[:8192].float())
    model.slin_scale.fill_(float(torch.cat([s.real, s.imag], -1).std()))
    return out
