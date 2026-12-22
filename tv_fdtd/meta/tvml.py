"""Schedule-conditioned forecasting on the tvds dataset (tvds_prep.py envelopes).

Task: given the complex envelopes at 'out' and 'down' up to a cut time, the full carrier
schedule u(t) (known to the designer) and optionally the geometry, predict both envelopes from
the cut to T_END = 8 ps. Splits are by geometry (tvds.split_of), so test structures are unseen.

Models (all see the same inputs; 'geo' toggles the geometry vector):
    gru     causal GRU over [masked envelope, mask, u, geo] for the whole window
    tcn     non-causal 1D U-Net over the same channels (global receptive field)
    tf      Transformer encoder over 100 fs patches of the same channels
    modal   learned quasi-static coupled-mode model: an MLP maps (geo, u) to K complex modes
            (frequency, decay, output vector) plus a complex symmetric coupling; the field after
            t_s = 0.2 ps is y(t) = C(u) Phi(t, t_s) z_s with Phi the propagator of the
            time-varying modal matrix, z_s fitted by ridge least squares to the prefix
            [t_s, t_cut]; includes the born-at-rest term -0.5 (d omega_k/dt)/omega_ref
Baselines: zero, matrix pencil on the prefix (free ring-down extrapolation, ignores u).

    python tvml.py baselines
    python tvml.py train --model modal [--no-geo] [--epochs 300] [--tag ...]
"""
import argparse
import json
import math
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, 'runs', 'tvds', 'tvds_env.npz')
RES = os.path.join(HERE, 'runs', 'tvds', 'ml')
CHANS = ('out', 'down')
TS = 20                                   # t_s = 0.2 ps on the 10 fs grid
CUTS = (50, 100, 200, 300)                # 0.5, 1, 2, 3 ps
LATE = 200                                # 'late' metric: t >= cut + 2 ps
GEO_LO = np.array([380, 370, 500, 20, 60.])
GEO_HI = np.array([420, 440, 1000, 40, 140.])
DN_SCALE = 0.08
W_REF = 2 * np.pi * 194.622e12 * 1e-12   # rad/ps
DT = 0.01                                 # ps


def load():
    d = np.load(DATA)
    A = np.stack([d['A_' + c] for c in CHANS], -1)            # N, T, C complex
    scale = float(np.sqrt(np.mean(np.abs(A[:, TS:150]) ** 2)))
    u = d['g'] * d['sched'][:, :1] / DN_SCALE                 # N, T in [-1, 0]
    geo = (d['geo'] - GEO_LO) / (GEO_HI - GEO_LO) * 2 - 1
    out = dict(A=(A / scale).astype(np.complex64), u=u.astype(np.float32),
               geo=geo.astype(np.float32), split=d['split'], run=d['run'], t=d['t'],
               sched=d['sched'], geo_raw=d['geo'], scale=scale,
               s1=np.floor(d['sched'][:, 2] / 10e-15).astype(int))
    mp = os.path.join(os.path.dirname(DATA), 'tvds_mpm.npz')
    if os.path.exists(mp):
        m = np.load(mp)
        assert np.array_equal(m['run'], d['run']), 'rerun tvds_mpm.py'
        pre, al = m['pre'] / scale, m['all'] / scale
        empty = np.abs(pre).sum((2, 3)) == 0                  # no unmodulated prefix: use 'all'
        pre[empty] = al[empty]
        poles, amps, npole = m['poles'].copy(), m['amps'].copy(), m['npole'].copy()
        e = npole == 0                                         # same fallback for the modes
        poles[e], amps[e], npole[e] = m['poles_all'][e], m['amps_all'][e], m['npole_all'][e]
        out.update(cut_grid=m['cut_grid'], mpm_pre=pre.astype(np.complex64),
                   mpm_all=al.astype(np.complex64), poles=poles, npole=npole,
                   amps=(amps / scale).astype(np.complex64))
    return out


def nmse(pred, true, cut, late=False):
    """Per-sample NMSE over t >= cut (+LATE if late), summed over channels. numpy complex."""
    s = cut + (LATE if late else 0)
    e = np.sum(np.abs(pred[:, s:] - true[:, s:]) ** 2, axis=(1, 2))
    n = np.sum(np.abs(true[:, s:]) ** 2, axis=(1, 2))
    return e / n


def spec_err(pred, true, cut):
    """Per-sample L1 error of the power spectrum of the forecast window (both channels)."""
    Fp = np.abs(np.fft.fft(pred[:, cut:], 2048, axis=1)) ** 2
    Ft = np.abs(np.fft.fft(true[:, cut:], 2048, axis=1)) ** 2
    return np.abs(Fp - Ft).sum((1, 2)) / Ft.sum((1, 2))


def summarize(pred_fn, D, idx):
    out = {}
    for c in CUTS:
        P = pred_fn(idx, c)
        Y = D['A'][idx]
        a, b = nmse(P, Y, c), nmse(P, Y, c, late=True)
        sp = spec_err(P, Y, c)
        en = np.sum(np.abs(P[:, c:]) ** 2, (1, 2)) / np.sum(np.abs(Y[:, c:]) ** 2, (1, 2)) - 1
        after = D['s1'][idx] >= c
        out[f'cut{c}'] = dict(mean=float(a.mean()), median=float(np.median(a)),
                              late_mean=float(b.mean()), late_median=float(np.median(b)),
                              spec_median=float(np.median(sp)),
                              energy_mae=float(np.mean(np.abs(en))),
                              after_median=float(np.median(a[after])) if after.any() else None,
                              before_median=float(np.median(a[~after])) if (~after).any()
                              else None, n_after=int(after.sum()), n=len(idx))
    return out


# ---------------------------------------------------------------- baselines
def mpm_extrap(x, n_out, tol=1e-6, max_order=16):
    """Complex matrix pencil on x (1D complex), extrapolated n_out further steps."""
    L = len(x)
    P = max(2, L // 3)
    Hk = np.lib.stride_tricks.sliding_window_view(x, P + 1)
    _, s, Vh = np.linalg.svd(Hk, full_matrices=False)
    M = int(min(max_order, max(1, np.sum(s > tol * s[0]))))
    V = Vh[:M].T                                   # row space of the Hankel matrix
    z = np.linalg.eigvals(np.linalg.pinv(V[:-1]) @ V[1:])
    z = np.where(np.abs(z) > 1, z / np.abs(z), z)
    Ab = z[None, :] ** np.arange(L)[:, None]
    c = np.linalg.lstsq(Ab, x, rcond=None)[0]
    k = np.arange(L, L + n_out)
    return (z[None, :] ** k[:, None]) @ c


def baselines(D):
    T = D['A'].shape[1]
    res = {}
    for sp in ('val', 'test'):
        idx = np.where(D['split'] == sp)[0]
        if len(idx) == 0:
            continue
        res[sp] = {'zero': summarize(lambda i, c: np.zeros_like(D['A'][i]), D, idx)}
        ci = {c: list(D['cut_grid']).index(c) for c in CUTS}
        for kind in ('all', 'pre'):
            res[sp]['mpm_' + kind] = summarize(
                lambda i, c: np.where(np.arange(T)[None, :, None] < c, D['A'][i],
                                      D['mpm_' + kind][i, ci[c]]), D, idx)
    return res


# ---------------------------------------------------------------- models
def prefix_scale(A, cut, n=30):
    """Per-sample RMS of the envelope over the last n steps before the cut."""
    T = A.shape[1]
    tt = torch.arange(T, device=A.device)[None, :]
    w = ((tt < cut[:, None]) & (tt >= cut[:, None] - n)).float()[..., None]
    return torch.sqrt((torch.abs(A) ** 2 * w).sum((1, 2)) / (w.sum((1, 2)) * A.shape[2])
                      ).clamp_min(1e-12)


GAMMA0 = 1.0                              # reference amplitude decay of the black-box output, 1/ps


def inputs(A, u, geo, cut, use_geo, Y0=None):
    """[B,T,F] real features: masked envelope scaled by the prefix RMS and asinh-compressed,
    mask, u, the free ring-down continuation Y0 (if given), geo. Returns also the scale."""
    B, T, C = A.shape
    tt = torch.arange(T, device=A.device)[None, :]
    mask = (tt < cut[:, None]).float()                       # B, T
    sc = prefix_scale(A, cut)
    Am = A * mask[..., None] / sc[:, None, None]
    f = [torch.asinh(Am.real), torch.asinh(Am.imag), mask[..., None], u[..., None]]
    if Y0 is not None:
        Ys = Y0 / sc[:, None, None]
        f += [torch.asinh(Ys.real), torch.asinh(Ys.imag)]
    if use_geo:
        f.append(geo[:, None, :].expand(B, T, geo.shape[1]))
    return torch.cat(f, -1), sc


def denorm(y, sc, cut, C):
    """Black-box output -> envelope: scale times a fixed reference decay after the cut."""
    T = y.shape[1]
    tt = torch.arange(T, device=y.device)[None, :]
    env = sc[:, None] * torch.exp(-GAMMA0 * DT * (tt - cut[:, None]).clamp_min(0).float())
    return torch.complex(y[..., :C], y[..., C:]) * env[..., None]


class GRUNet(nn.Module):
    def __init__(self, fin, C, h=256, layers=2):
        super().__init__()
        self.rnn = nn.GRU(fin, h, layers, batch_first=True)
        self.head = nn.Linear(h, 2 * C)
        self.C = C

    def forward(self, A, u, geo, cut, use_geo, Y0=None):
        x, sc = inputs(A, u, geo, cut, use_geo, Y0)
        y = denorm(self.head(self.rnn(x)[0]), sc, cut, self.C)
        return y if Y0 is None else Y0 + y


class TCN(nn.Module):
    """1D U-Net: 800 -> 400 -> 200 -> 100 -> 50 -> 25, skip connections."""
    def __init__(self, fin, C, w=64, depth=5):
        super().__init__()
        self.inp = nn.Conv1d(fin, w, 5, padding=2)
        self.down = nn.ModuleList()
        self.up = nn.ModuleList()
        ch = [w * min(2 ** i, 4) for i in range(depth + 1)]
        for i in range(depth):
            self.down.append(nn.Sequential(nn.Conv1d(ch[i], ch[i + 1], 4, 2, 1), nn.GELU(),
                                           nn.Conv1d(ch[i + 1], ch[i + 1], 5, padding=2),
                                           nn.GELU()))
        self.mid = nn.Sequential(nn.Conv1d(ch[-1], ch[-1], 5, padding=2), nn.GELU())
        self.glob = nn.Linear(ch[-1], ch[-1])
        for i in reversed(range(depth)):
            self.up.append(nn.Sequential(nn.ConvTranspose1d(ch[i + 1], ch[i], 4, 2, 1), nn.GELU()))
            self.up.append(nn.Sequential(nn.Conv1d(2 * ch[i], ch[i], 5, padding=2), nn.GELU()))
        self.out = nn.Conv1d(w, 2 * C, 1)
        self.C = C

    def forward(self, A, u, geo, cut, use_geo, Y0=None):
        x, sc = inputs(A, u, geo, cut, use_geo, Y0)
        h = F.gelu(self.inp(x.transpose(1, 2)))
        skips = []
        for d in self.down:
            skips.append(h)
            h = d(h)
        h = self.mid(h)
        h = h + self.glob(h.mean(-1))[..., None]
        for i in range(0, len(self.up), 2):
            h = self.up[i](h)
            h = self.up[i + 1](torch.cat([h, skips.pop()], 1))
        y = denorm(self.out(h).transpose(1, 2), sc, cut, self.C)
        return y if Y0 is None else Y0 + y


class TFNet(nn.Module):
    def __init__(self, fin, C, T, patch=10, d=192, layers=4, heads=4):
        super().__init__()
        self.p = patch
        self.emb = nn.Linear(fin * patch, d)
        self.pos = nn.Parameter(torch.randn(T // patch, d) * 0.02)
        enc = nn.TransformerEncoderLayer(d, heads, 4 * d, dropout=0.0, batch_first=True,
                                         norm_first=True)
        self.enc = nn.TransformerEncoder(enc, layers)
        self.head = nn.Linear(d, 2 * C * patch)
        self.C = C

    def forward(self, A, u, geo, cut, use_geo, Y0=None):
        x, sc = inputs(A, u, geo, cut, use_geo, Y0)
        B, T, Fe = x.shape
        h = self.emb(x.reshape(B, T // self.p, self.p * Fe)) + self.pos
        y = denorm(self.head(self.enc(h)).reshape(B, T, 2 * self.C), sc, cut, self.C)
        return y if Y0 is None else Y0 + y


class Modal(nn.Module):
    """Learned quasi-static coupled-mode model; see module docstring."""
    def __init__(self, C, K=12, gdim=5, h=256, use_geo=True, enc_h=128):
        super().__init__()
        self.K, self.C, self.use_geo = K, C, use_geo
        if not use_geo:              # geometry-free: embed the prefix instead
            self.enc = nn.GRU(2 * C + 1, enc_h, batch_first=True)
            self.enc_out = nn.Linear(enc_h, gdim)
        nout = K * (2 + 2 * C) + K * (K - 1)             # dw, log g, C (re, im), coupling
        self.net = nn.Sequential(nn.Linear(gdim + 2, h), nn.GELU(), nn.Linear(h, h), nn.GELU(),
                                 nn.Linear(h, h), nn.GELU(), nn.Linear(h, nout))
        with torch.no_grad():
            self.net[-1].weight.mul_(0.1)
            b = torch.zeros(nout)
            b[:K] = torch.linspace(-1.0, 1.1, K)          # dw / 100 rad/ps spans the band
            b[K:2 * K] = math.log(0.98 / 30 / (1 - 0.98 / 30))   # decay 1/ps
            self.net[-1].bias.copy_(b)
        self.iu = torch.triu_indices(K, K, 1)

    def params(self, g, u):
        B, T = u.shape
        z = torch.cat([g[:, None, :].expand(B, T, g.shape[1]), u[..., None], u[..., None] ** 2], -1)
        o = self.net(z)
        K, C = self.K, self.C
        dw = 100.0 * o[..., :K]                                     # rad/ps
        gam = 0.02 + 30.0 * torch.sigmoid(o[..., K:2 * K])          # 1/ps, bounded
        Cr = o[..., 2 * K:2 * K + K * C].reshape(B, T, C, K)
        Ci = o[..., 2 * K + K * C:2 * K + 2 * K * C].reshape(B, T, C, K)
        kap = o[..., 2 * K + 2 * K * C:]
        nk = K * (K - 1) // 2
        kr, ki = 10.0 * kap[..., :nk], 10.0 * kap[..., nk:]
        return dw, gam, torch.complex(Cr, Ci), torch.complex(kr, ki)

    def forward(self, A, u, geo, cut, use_geo=None, Y0=None, ridge=1e-6):
        B, T, C = A.shape
        K = self.K
        if self.use_geo:
            g = geo
        else:
            tt = torch.arange(T, device=A.device)[None, :]
            mask = (tt < cut[:, None]).float()
            x = torch.cat([(A * mask[..., None]).real, (A * mask[..., None]).imag,
                           mask[..., None]], -1)
            hseq = self.enc(x)[0]                                    # B, T, h
            hc = hseq[torch.arange(B), cut - 1]                      # state at the cut
            g = torch.tanh(self.enc_out(hc))
        dw, gam, Cv, kap = self.params(g, u)
        # born-at-rest term from the instantaneous frequency change of each mode
        wdot = torch.zeros_like(dw)
        wdot[:, 1:] = (dw[:, 1:] - dw[:, :-1]) / DT
        M = torch.zeros(B, T, K, K, dtype=torch.complex64, device=A.device)
        diag = torch.complex(-gam - 0.5 * wdot / (W_REF + dw), -dw)
        M = M + torch.diag_embed(diag)
        Kc = torch.zeros(B, T, K, K, dtype=torch.complex64, device=A.device)
        Kc[:, :, self.iu[0], self.iu[1]] = kap
        Kc = Kc + Kc.transpose(-1, -2)
        M = M - 1j * Kc
        Mh = 0.5 * (M[:, TS:-1] + M[:, TS + 1:])                    # midpoint per step
        E = torch.linalg.matrix_exp(Mh * DT)                        # B, T-TS-1, K, K
        Phi = [torch.eye(K, dtype=torch.complex64, device=A.device).expand(B, K, K)]
        for n in range(E.shape[1]):
            Phi.append(E[:, n] @ Phi[-1])
        Phi = torch.stack(Phi, 1)                                   # B, T-TS, K, K
        Dm = Cv[:, TS:] @ Phi                                       # B, T-TS, C, K
        tt = torch.arange(TS, T, device=A.device)[None, :]
        w = (tt < cut[:, None]).to(torch.complex64)                 # prefix weights
        Dw = Dm * w[..., None, None]
        G = torch.einsum('btck,btcl->bkl', Dw.conj(), Dm)
        b = torch.einsum('btck,btc->bk', Dw.conj(), A[:, TS:])
        tr = torch.diagonal(G, dim1=-2, dim2=-1).real.sum(-1) / K
        G = G + (ridge * tr + 1e-12)[:, None, None] * torch.eye(K, device=A.device)
        zs = torch.linalg.solve(G, b[..., None])[..., 0]            # B, K
        y = torch.einsum('btck,bk->btc', Dm, zs)
        r = (torch.abs(y - A[:, TS:]) ** 2 * w.real[..., None]).sum((1, 2))
        self.prefix_res = r / (torch.abs(A[:, TS:]) ** 2 * w.real[..., None]).sum((1, 2))
        out = torch.zeros_like(A)
        out[:, TS:] = y
        return out



def propagate_fit(M, Cv, A, cut, ridge=1e-6):
    """y(t) = C(t) Phi(t, t_s) z_s for t >= t_s, z_s by ridge least squares on [t_s, cut).
    M: [B,T,K,K] modal matrix (per ps), Cv: [B,T,C,K]. Returns y [B,T,C] and the normalized
    prefix residual."""
    B, T, C = A.shape
    K = M.shape[-1]
    Mh = 0.5 * (M[:, TS:-1] + M[:, TS + 1:])
    E = torch.linalg.matrix_exp(Mh * DT)
    Phi = [torch.eye(K, dtype=torch.complex64, device=A.device).expand(B, K, K)]
    for n in range(E.shape[1]):
        Phi.append(E[:, n] @ Phi[-1])
    Phi = torch.stack(Phi, 1)
    Dm = Cv[:, TS:] @ Phi
    tt = torch.arange(TS, T, device=A.device)[None, :]
    w = (tt < cut[:, None]).to(torch.complex64)
    Dw = Dm * w[..., None, None]
    G = torch.einsum('btck,btcl->bkl', Dw.conj(), Dm)
    b = torch.einsum('btck,btc->bk', Dw.conj(), A[:, TS:])
    tr = torch.diagonal(G, dim1=-2, dim2=-1).real.sum(-1) / K
    G = G + (ridge * tr + 1e-12)[:, None, None] * torch.eye(K, device=A.device)
    zs = torch.linalg.solve(G, b[..., None])[..., 0]
    y = torch.einsum('btck,bk->btc', Dm, zs)
    r = (torch.abs(y - A[:, TS:]) ** 2 * w.real[..., None]).sum((1, 2))
    r = r / (torch.abs(A[:, TS:]) ** 2 * w.real[..., None]).sum((1, 2))
    out = torch.zeros_like(A)
    out[:, TS:] = y
    return out, r


class Modal2(nn.Module):
    """Static modes from matrix pencil on the unmodulated prefix; a Transformer over the mode
    tokens (plus geometry) gives the carrier response M(u) = diag(s) + sum_j u^j (diag(ds_j)
    + K_j), C(u) = C0 (1 + sum_j u^j r_j), K_j complex symmetric couplings."""
    def __init__(self, C, use_geo=True, d=96, layers=3, J=2, K=16):
        super().__init__()
        self.C, self.J, self.K, self.use_geo = C, J, K, use_geo
        fin = 4 + 2 * C + (5 if use_geo else 0)
        self.emb = nn.Sequential(nn.Linear(fin, d), nn.GELU(), nn.Linear(d, d))
        enc = nn.TransformerEncoderLayer(d, 4, 4 * d, dropout=0.0, batch_first=True,
                                         norm_first=True)
        self.enc = nn.TransformerEncoder(enc, layers)
        self.diag = nn.Linear(d, 2 * J)
        self.port = nn.Linear(d, 2 * C * J)
        self.pair = nn.Sequential(nn.Linear(d + 2, d), nn.GELU(), nn.Linear(d, 2 * J))
        for m in (self.diag, self.port, self.pair[-1]):
            nn.init.zeros_(m.weight)
            nn.init.zeros_(m.bias)

    def forward(self, A, u, geo, cut, use_geo=None, Y0=None, aux=None):
        B, T, C = A.shape
        K, J = self.K, self.J
        z, amp, npole = aux['poles'], aux['amps'], aux['npole']        # [B,K], [B,C,K], [B]
        K = max(1, int(npole.max()))                                    # trim empty slots
        z, amp = z[:, :K], amp[:, :, :K]
        valid = torch.arange(K, device=A.device)[None, :] < npole[:, None]
        zc = torch.where(valid, z, torch.full_like(z, 0.5))
        sk = torch.log(zc) / DT                                         # per ps
        sk = torch.where(valid, sk, torch.full_like(sk, -50.0 + 0j))
        aref = torch.where(valid, amp.abs().amax(1), torch.ones_like(amp.abs()[:, 0]))
        C0 = torch.where(valid[:, None, :], amp / aref[:, None, :].clamp_min(1e-12),
                         torch.zeros_like(amp))
        la = torch.log10(amp.abs().clamp_min(1e-12)) - \
            torch.log10(amp.abs().amax((1, 2), keepdim=True).clamp_min(1e-12))
        feat = [sk.imag[..., None] / 100, torch.log(-sk.real.clamp(max=-1e-3))[..., None] / 3,
                valid.float()[..., None], torch.cos(torch.angle(C0[:, -1] * C0[:, 0].conj()))[..., None],
                la.transpose(1, 2).clamp(min=-6) / 3,
                torch.angle(amp).transpose(1, 2) * 0]
        if self.use_geo:
            feat.append(geo[:, None, :].expand(B, K, geo.shape[1]))
        pad = ~valid
        pad[:, 0] = False                                   # never mask every token
        h = self.enc(self.emb(torch.cat(feat, -1)), src_key_padding_mask=pad)
        ds = self.diag(h).reshape(B, K, J, 2)
        ds = 20.0 * torch.complex(ds[..., 0], ds[..., 1])                # rad/ps per u^j
        rp = self.port(h).reshape(B, K, J, C, 2)
        rp = torch.complex(rp[..., 0], rp[..., 1])
        dnu = (sk.imag[:, :, None] - sk.imag[:, None, :]).abs() / 100
        hp = h[:, :, None, :] + h[:, None, :, :]
        kp = self.pair(torch.cat([hp, dnu[..., None], (dnu[..., None] * 100).clamp(max=30) / 10],
                                 -1)).reshape(B, K, K, J, 2)
        kp = 5.0 * torch.complex(kp[..., 0], kp[..., 1])
        eye = torch.eye(K, device=A.device, dtype=torch.bool)
        pm = (valid[:, :, None] & valid[:, None, :] & ~eye)[..., None]
        kp = torch.where(pm, kp, torch.zeros_like(kp))
        upow = torch.stack([u ** (j + 1) for j in range(J)], -1)          # B, T, J
        dsv = torch.where(valid[..., None], ds, torch.zeros_like(ds))
        diag_t = sk[:, None, :] + torch.einsum('btj,bkj->btk', upow.to(ds.dtype), dsv)
        nu = diag_t.imag
        wdot = torch.zeros_like(nu)
        wdot[:, 1:] = (nu[:, 1:] - nu[:, :-1]) / DT
        diag_t = diag_t - 0.5 * wdot / (W_REF + nu)
        M = torch.diag_embed(diag_t) + torch.einsum('btj,bklj->btkl', upow.to(kp.dtype), kp)
        Cv = C0[:, None] * (1 + torch.einsum('btj,bkjc->btck', upow.to(rp.dtype), rp))
        y, self.prefix_res = propagate_fit(M, Cv, A, cut)
        return y


def build_model(name, C, T, use_geo, resid=False):
    fin = 2 * C + 2 + (5 if use_geo else 0) + (2 * C if resid else 0)
    if name == 'gru':
        return GRUNet(fin, C)
    if name == 'tcn':
        return TCN(fin, C)
    if name == 'tf':
        return TFNet(fin, C, T)
    if name == 'modal':
        return Modal(C, use_geo=use_geo)
    if name == 'modal2':
        return Modal2(C, use_geo=use_geo)
    raise ValueError(name)


def loss_fn(pred, true, cut, H=None):
    T = true.shape[1]
    tt = torch.arange(T, device=true.device)[None, :]
    m = (tt >= cut[:, None]).float()[..., None]
    if H is not None and H < T:                               # curriculum: [cut, cut + H)
        m = m * (tt < cut[:, None] + H).float()[..., None]
        e = (torch.abs(pred - true) ** 2 * m).sum((1, 2))
        n = (torch.abs(true) ** 2 * m).sum((1, 2))
        return (e / n).mean()
    e = (torch.abs(pred - true) ** 2 * m).sum((1, 2))
    n = (torch.abs(true) ** 2 * m).sum((1, 2))
    m2 = (tt >= cut[:, None] + LATE).float()[..., None]      # late window, weight 0.5
    e2 = (torch.abs(pred - true) ** 2 * m2).sum((1, 2))
    n2 = (torch.abs(true) ** 2 * m2).sum((1, 2))
    return (e / n).mean() + 0.5 * (e2 / n2.clamp_min(1e-30)).mean()


def train(D, a):
    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    A = torch.tensor(D['A'], device=dev)
    u = torch.tensor(D['u'], device=dev)
    geo = torch.tensor(D['geo'], device=dev)
    tr = np.where(D['split'] == 'train')[0]
    va = np.where(D['split'] == 'val')[0]
    te = np.where(D['split'] == 'test')[0]
    if len(va) == 0 or len(te) == 0:          # smoke test on a partial dataset
        print('  (no val/test geometries yet: using train runs for both)')
        va = te = tr[:8]
    if a.ntrain_geo:
        gid = np.unique(D['run'][tr] // 4)[:a.ntrain_geo]
        tr = tr[np.isin(D['run'][tr] // 4, gid)]
    N, T, C = A.shape
    model = build_model(a.model, C, T, not a.no_geo, a.resid).to(dev)
    grid = torch.tensor(D['cut_grid'], device=dev)
    Y0all = torch.tensor(D['mpm_pre'], device=dev) if a.resid else None   # N, ncut, T, C
    cidx = {int(c): k for k, c in enumerate(D['cut_grid'])}
    Pall = torch.tensor(D['poles'], device=dev)
    Aall = torch.tensor(D['amps'], device=dev)
    NPall = torch.tensor(D['npole'].astype(np.int64), device=dev)

    def aux_of(jj, ci):
        return dict(poles=Pall[jj, ci], amps=Aall[jj, ci], npole=NPall[jj, ci])
    use_geo = not a.no_geo
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-4)
    steps = a.epochs * max(1, math.ceil(len(tr) / a.bs))
    warm = max(1, steps // 20)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda k: min(1.0, (k + 1) / warm) * 0.5 * (1 + math.cos(math.pi * min(k, steps) / steps)))
    nparam = sum(p.numel() for p in model.parameters())
    tag = a.tag or f'{a.model}{"_res" if a.resid else ""}{"_nogeo" if a.no_geo else ""}_s{a.seed}'
    os.makedirs(RES, exist_ok=True)
    print(f'{tag}: {nparam/1e6:.2f} M params, train {len(tr)} val {len(va)} test {len(te)} runs',
          flush=True)

    def predict(idx, c):
        model.eval()
        out = []
        with torch.no_grad():
            for i in range(0, len(idx), 64):
                j = idx[i:i + 64]
                cut = torch.full((len(j),), c, device=dev, dtype=torch.long)
                Y0 = None if Y0all is None else Y0all[j, cidx[c]]
                kw = dict(aux=aux_of(torch.as_tensor(j, device=dev), cidx[c])) \
                    if a.model == 'modal2' else {}
                out.append(model(A[j], u[j], geo[j], cut, use_geo, Y0, **kw).cpu().numpy())
        P = np.concatenate(out)
        P[:, :c] = D['A'][idx, :c]
        return P

    if a.load:                                   # evaluate a trained model on a subset of runs
        model.load_state_dict(torch.load(os.path.join(RES, a.load + '.pt'), map_location=dev))
        runs = json.load(open(a.eval_runs))['runs']
        idx = np.where(np.isin(D['run'], runs))[0]
        res = dict(tag=a.load, runs=D['run'][idx].tolist(), sub=summarize(predict, D, idx))
        with open(os.path.join(RES, a.load + '_sub.json'), 'w') as f:
            json.dump(res, f, indent=1)
        print(a.load, f'on {len(idx)} runs:', ' '.join(
            f'{k}: {v["median"]:.4f} late {v["late_median"]:.3f}' for k, v in res['sub'].items()))
        return

    best, best_state, t0 = 1e9, None, time.time()
    for ep in range(a.epochs):
        model.train()
        perm = np.random.permutation(tr)
        tot = 0.0
        for i in range(0, len(perm), a.bs):
            j = perm[i:i + a.bs]
            ci = torch.randint(0, len(grid), (len(j),), device=dev)
            cut = grid[ci]
            Y0 = None if Y0all is None else Y0all[torch.as_tensor(j, device=dev), ci]
            H = None
            if a.curriculum > 0:
                fr = min(1.0, ep / (a.curriculum * a.epochs))
                H = int(30 * (T / 30) ** fr)                  # 0.3 ps -> full, geometric
            kw = dict(aux=aux_of(torch.as_tensor(j, device=dev), ci)) if a.model == 'modal2' else {}
            loss = loss_fn(model(A[j], u[j], geo[j], cut, use_geo, Y0, **kw), A[j], cut, H)
            if hasattr(model, 'prefix_res') and a.prefix_w > 0:
                loss = loss + a.prefix_w * model.prefix_res.mean()
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            tot += loss.item() * len(j)
        if (ep + 1) % a.eval_every == 0 or ep == a.epochs - 1:
            v = np.mean([nmse(predict(va, c), D['A'][va], c).mean() for c in CUTS])
            if v < best:
                best = v
                best_state = {k: x.detach().clone() for k, x in model.state_dict().items()}
            print(f'  ep {ep+1}: train {tot/len(tr):.4f} val {v:.4f} ({time.time()-t0:.0f} s)',
                  flush=True)
    model.load_state_dict(best_state)
    res = dict(tag=tag, model=a.model, use_geo=use_geo, resid=a.resid, nparam=nparam,
               ntrain=len(tr), args=vars(a),
               best_val=float(best), wall=time.time() - t0,
               val=summarize(predict, D, va), test=summarize(predict, D, te))
    with open(os.path.join(RES, tag + '.json'), 'w') as f:
        json.dump(res, f, indent=1)
    torch.save(best_state, os.path.join(RES, tag + '.pt'))
    for sp in ('val', 'test'):
        print(sp, ' '.join(f'{k}: {v["median"]:.4f} late {v["late_median"]:.3f} '
                           f'spec {v["spec_median"]:.3f}' for k, v in res[sp].items()), flush=True)


def main():
    torch.set_num_threads(2)
    ap = argparse.ArgumentParser()
    ap.add_argument('stage', choices=['baselines', 'train'])
    ap.add_argument('--model', default='modal')
    ap.add_argument('--no-geo', action='store_true')
    ap.add_argument('--epochs', type=int, default=300)
    ap.add_argument('--bs', type=int, default=32)
    ap.add_argument('--lr', type=float, default=None, help='default 3e-4 for tf, else 1e-3')
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--eval-every', type=int, default=10)
    ap.add_argument('--ntrain-geo', type=int, default=0)
    ap.add_argument('--tag', default='')
    ap.add_argument('--curriculum', type=float, default=0.0,
                    help='fraction of epochs over which the loss horizon grows to full')
    ap.add_argument('--prefix-w', type=float, default=0.0)
    ap.add_argument('--load', default='', help='tag of a trained model to evaluate (no training)')
    ap.add_argument('--eval-runs', default=os.path.join(RES, 'tcmt.json'),
                    help='JSON with a "runs" list, for --load')
    ap.add_argument('--resid', action='store_true',
                    help='black-box models predict the change from the free ring-down continuation')
    a = ap.parse_args()
    if a.load:
        cfg = json.load(open(os.path.join(RES, a.load + '.json')))['args']
        a.model, a.no_geo, a.resid = cfg['model'], cfg['no_geo'], cfg['resid']
    if a.lr is None:
        a.lr = 3e-4 if a.model == 'tf' else 1e-3
    D = load()
    if a.stage == 'baselines':
        res = baselines(D)
        os.makedirs(RES, exist_ok=True)
        with open(os.path.join(RES, 'baselines' + a.tag + '.json'), 'w') as f:
            json.dump(res, f, indent=1)
        for sp, r in res.items():
            for m, s in r.items():
                print(sp, m, ' '.join(f'{k}: {v["median"]:.4f} (after {v["after_median"]}) '
                                      f'late {v["late_median"]:.3f} spec {v["spec_median"]:.3f}'
                                      for k, v in s.items()))
    else:
        train(D, a)


if __name__ == '__main__':
    main()
