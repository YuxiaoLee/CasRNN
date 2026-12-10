"""Sequence models for PCM switching (dataset from gen_dataset.py).

Tasks
  emu  Emulator. Inputs: heater width, initial crystalline map X0, and the full drive P_nom(t).
       Predicts every trace (dissipated power, heater/GSST temperatures, crystalline and molten
       fractions, reflectance) and the settled final crystalline map.
  fc   Forecast under partial observation, as in a real device. The internal phase map is
       hidden. Inputs: heater width, the measured initial reflectance R0, the full drive, and the
       observable channels (P_diss, T_heater, R) up to t_c = 10 us. Predicts all channels after
       t_c and the final state.
Models
  persist  traces stay at their initial value, final map = X0
  ridge    linear in the drive history (an LTI Green's-function fit per channel, modulated by
           heater width); final map = X0
  gru      causal GRU, static embedding -> initial state, final-map head on [h_T, X0]
  tcn      causal dilated temporal convolutions with FiLM conditioning
  tf       patch Transformer over the whole drive (non-causal), all channels in one token
  pst      channel-independent PatchTST as in ../model/PatchTST.py (forecast task only): each
           observable channel sees only its own first t_c steps, as in Cas_RNN
  pstx     channel-independent PatchTST with the drive as an exogenous input (both tasks)
  pstca    pstx with channel fusion: each layer attends across channels, then along time
           (as ../model/PatchTST_CA.py)
  --ood    train on one part of the data and test on both parts (width / pulses / mixed)
  --residual  gru/tcn/tf get the ridge (LTI) prediction as extra input channels and predict
              only the correction to it
  --fp32   train without bf16 autocast (gru always trains in fp32)
Splits are by chain (chain % 10: 0-7 train, 8 val, 9 test), so no device history leaks.

Usage: python train_pcm.py --model gru --task emu --n_train 16000 [--tag lc]
"""
from __future__ import annotations

import argparse
import json
import math
import os
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data", "v1", "pcm_switch_v1.npz")
RESULTS = os.path.join(HERE, "results")
OUT_CH = ["P_diss", "T_heater", "T_pcm_mean", "T_pcm_max", "X_mean", "liq_frac", "R"]
OBS_CH = ["P_diss", "T_heater", "R"]           # measurable during an event
T_C = 100                                      # forecast cut: 10 us
dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ----------------------------------------------------------------------------- data
class PCMData:
    def __init__(self, path=DATA, eval_chain_max=None):
        d = np.load(path)
        meta = json.loads(str(d["meta"]))
        ch = meta["channels"]
        tr = d["trace"].astype(np.float64)                     # (N, T, C)
        W = d["W"].astype(np.float64)
        self.N, self.T = tr.shape[:2]
        q = lambda P: P / W[:, None] / 1e9                     # power density [GW/m^2]
        drive = q(tr[:, :, ch.index("P_nom")])
        self.q_scale = float(np.percentile(drive[drive > 0], 99)) if (drive > 0).any() else 1.0
        u = np.stack([drive / self.q_scale, np.log1p(drive)], -1)
        y = []
        for c in OUT_CH:
            v = tr[:, :, ch.index(c)]
            if c == "P_diss":
                v = q(v) / self.q_scale
            elif c.startswith("T_"):
                v = (v - 297.15) / 500.0
            y.append(v)
        y = np.stack(y, -1)
        self.chain = d["chain"]
        split = self.chain % 10
        ev_ok = np.ones(len(split), bool) if eval_chain_max is None else self.chain < eval_chain_max
        self.idx = {"train": np.where(split <= 7)[0], "val": np.where((split == 8) & ev_ok)[0],
                    "test": np.where((split == 9) & ev_ok)[0]}
        tr_idx = self.idx["train"]
        self.y_mu = y[tr_idx].reshape(-1, y.shape[-1]).mean(0)
        self.y_sd = y[tr_idx].reshape(-1, y.shape[-1]).std(0) + 1e-6
        lw = np.log(W)
        self.lw_mu, self.lw_sd = lw[tr_idx].mean(), lw[tr_idx].std()
        X0 = d["X0"].reshape(self.N, -1)
        static = np.concatenate([((lw - self.lw_mu) / self.lw_sd)[:, None], d["X0_mean"][:, None],
                                 d["R0"][:, None], X0], 1)
        f32 = lambda a: torch.tensor(a, dtype=torch.float32, device=dev)
        self.u, self.y_phys, self.static = f32(u), f32(y), f32(static)
        self.static_fc = self.static[:, [0, 2]]               # heater width and R0 only
        self.y = f32((y - self.y_mu) / self.y_sd)
        self.X0, self.Xf = f32(X0), f32(d["Xf"].reshape(self.N, -1))
        self.fin = f32(np.stack([d["Xf_mean"], d["R_final"]], 1))
        self.W = W
        self.n_pulses, self.x0_mean = d["n_pulses"], d["X0_mean"]  # for out-of-distribution splits
        self.y0 = self.y[:, 0, :]                              # initial values (known at t = 0)
        self.mu_t, self.sd_t = f32(self.y_mu), f32(self.y_sd)

    def obs_mask(self):
        m = torch.zeros(len(OUT_CH), device=dev)
        for c in OBS_CH:
            m[OUT_CH.index(c)] = 1
        return m

    def to_phys(self, y_norm):
        """normalized model output -> physical units (K for temperatures, W/m^2 x 1e9 for power)."""
        y = y_norm * self.sd_t + self.mu_t
        out = y.clone()
        for i, c in enumerate(OUT_CH):
            if c.startswith("T_"):
                out[..., i] = y[..., i] * 500.0
            elif c == "P_diss":
                out[..., i] = y[..., i] * self.q_scale
        return out


def static_inputs(D, idx, task):
    return D.static[idx] if task == "emu" else D.static_fc[idx]


def x0_inputs(D, idx, task):
    return D.X0[idx] if task == "emu" else torch.full_like(D.X0[idx], 0.5)


def model_inputs(D, idx, task):
    """Per-step input features for a batch: drive, plus masked observations for the forecast task."""
    u = D.u[idx]
    if getattr(D, "y_ridge", None) is not None:
        u = torch.cat([u, D.y_ridge[idx]], -1)
    if task == "emu":
        return u
    obs = D.y[idx] * D.obs_mask()
    t = torch.arange(D.T, device=dev)
    known = (t < T_C).float()[None, :, None]
    return torch.cat([u, obs * known, known.expand(len(idx), -1, 1)], -1)


# ----------------------------------------------------------------------------- models
class StaticEnc(nn.Module):
    def __init__(self, static_dim, d=64):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(static_dim, 256), nn.GELU(), nn.Linear(256, d))

    def forward(self, s):
        return self.net(s)


class FinalHead(nn.Module):
    """Final crystalline map (logits around X0) and [Xf_mean, R_final] from a sequence summary."""
    def __init__(self, h, map_dim=512, d_s=64):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(h + d_s + map_dim, 512), nn.GELU(), nn.Linear(512, 512), nn.GELU(),
                                 nn.Linear(512, map_dim + 2))
        self.map_dim = map_dim

    def forward(self, summ, s_emb, X0):
        o = self.net(torch.cat([summ, s_emb, X0], -1))
        Xf = torch.sigmoid(o[:, : self.map_dim] + 4.0 * (X0 - 0.5))
        return Xf, torch.sigmoid(o[:, self.map_dim:])


class GRUModel(nn.Module):
    def __init__(self, n_in, static_dim, n_out, hidden=192, layers=2):
        super().__init__()
        self.s = StaticEnc(static_dim)
        self.h0 = nn.Linear(64, layers * hidden)
        self.inp = nn.Linear(n_in + 64, hidden)
        self.gru = nn.GRU(hidden, hidden, layers, batch_first=True)
        self.head = nn.Sequential(nn.Linear(hidden + 64, hidden), nn.GELU(), nn.Linear(hidden, n_out))
        self.final = FinalHead(hidden)
        self.layers, self.hidden = layers, hidden

    def forward(self, x, static, X0):
        e = self.s(static)
        h0 = torch.tanh(self.h0(e)).view(-1, self.layers, self.hidden).transpose(0, 1).contiguous()
        z = self.inp(torch.cat([x, e[:, None].expand(-1, x.shape[1], -1)], -1))
        hs, _ = self.gru(z, h0)
        y = self.head(torch.cat([hs, e[:, None].expand(-1, x.shape[1], -1)], -1))
        Xf, fin = self.final(hs[:, -1], e, X0)
        return y, Xf, fin


class TCNModel(nn.Module):
    def __init__(self, n_in, static_dim, n_out, ch=128, levels=9, k=3):
        super().__init__()
        self.s = StaticEnc(static_dim)
        self.inp = nn.Conv1d(n_in, ch, 1)
        self.convs = nn.ModuleList()
        self.films = nn.ModuleList()
        self.pads = []
        for i in range(levels):
            dil = 2 ** i
            self.convs.append(nn.Conv1d(ch, 2 * ch, k, dilation=dil))
            self.films.append(nn.Linear(64, 2 * ch))
            self.pads.append((k - 1) * dil)
        self.out = nn.Conv1d(ch, n_out, 1)
        self.final = FinalHead(ch)

    def forward(self, x, static, X0):
        e = self.s(static)
        h = self.inp(x.transpose(1, 2))
        for conv, film, pad in zip(self.convs, self.films, self.pads):
            g, b = film(e).chunk(2, -1)
            a, gate = conv(F.pad(h, (pad, 0))).chunk(2, 1)
            h = h + torch.tanh(a * (1 + g[..., None]) + b[..., None]) * torch.sigmoid(gate)
        y = self.out(h).transpose(1, 2)
        Xf, fin = self.final(h[:, :, -1], e, X0)
        return y, Xf, fin


class TFModel(nn.Module):
    def __init__(self, n_in, static_dim, n_out, patch=10, d=128, layers=4, T=500):
        super().__init__()
        self.patch, self.n_out = patch, n_out
        self.s = StaticEnc(static_dim)
        self.emb = nn.Linear(patch * n_in, d)
        self.stat_tok = nn.Linear(64, d)
        self.pos = nn.Parameter(torch.zeros(1, T // patch + 1, d))
        nn.init.trunc_normal_(self.pos, std=0.02)
        enc = nn.TransformerEncoderLayer(d, 4, 4 * d, dropout=0.0, batch_first=True, norm_first=True)
        self.enc = nn.TransformerEncoder(enc, layers, enable_nested_tensor=False)
        self.dec = nn.Linear(d, patch * n_out)
        self.final = FinalHead(d)

    def forward(self, x, static, X0):
        B, T, C = x.shape
        e = self.s(static)
        tok = self.emb(x.reshape(B, T // self.patch, self.patch * C))
        tok = torch.cat([self.stat_tok(e)[:, None], tok], 1) + self.pos
        h = self.enc(tok)
        y = self.dec(h[:, 1:]).reshape(B, T, self.n_out)
        Xf, fin = self.final(h[:, 0], e, X0)
        return y, Xf, fin


class PatchTSTModel(nn.Module):
    """Channel-independent PatchTST built as ../model/PatchTST.py builds it: per-channel RevIN,
    patches with 50 % overlap, a shared patch projection, and a separate Transformer stack and
    flatten head per channel. The RevIN de-normalization, which the repo version skips, is applied.
    Forecast task only. Each observable channel sees nothing but its own first t_c steps (no drive,
    no other channel), the setting of the Cas_RNN models. Hidden channels stay at the training
    mean; the final state is a learned constant."""

    def __init__(self, n_u, T, patch=10, d=128, heads=8, ff=256, layers=4, dropout=0.1, map_dim=512):
        super().__init__()
        self.obs = [OUT_CH.index(c) for c in OBS_CH]
        self.cols = [n_u + i for i in self.obs]          # masked observations in model_inputs
        self.P, self.S, self.T = patch, patch // 2, T
        n_p = (T_C - patch) // self.S + 2
        self.proj = nn.Linear(patch, d)
        self.pos = nn.Parameter(torch.zeros(1, n_p, d))
        nn.init.trunc_normal_(self.pos, std=0.02)
        self.enc = nn.ModuleList([
            nn.TransformerEncoder(nn.TransformerEncoderLayer(d, heads, ff, dropout, activation="gelu", batch_first=True),
                                  layers, enable_nested_tensor=False) for _ in self.obs])
        self.heads = nn.ModuleList([nn.Linear(d * n_p, T - T_C) for _ in self.obs])
        self.Xf = nn.Parameter(torch.zeros(map_dim))
        self.fin = nn.Parameter(torch.zeros(2))

    def forward(self, x, static, X0):
        B = x.shape[0]
        lb = x[:, :T_C, self.cols]                                     # (B, t_c, n_obs)
        mu = lb.mean(1, keepdim=True)
        sd = torch.sqrt(lb.var(1, keepdim=True, unbiased=False) + 1e-5)
        z = (lb - mu) / sd
        outs = []
        for i, (enc, head) in enumerate(zip(self.enc, self.heads)):
            zi = z[:, :, i]
            zi = torch.cat([zi, zi[:, -1:].expand(-1, self.S)], 1).unfold(1, self.P, self.S)
            outs.append(head(enc(self.proj(zi) + self.pos).flatten(1)))
        fut = torch.stack(outs, -1) * sd + mu                           # RevIN de-normalization
        y = x.new_zeros(B, self.T, len(OUT_CH))
        y[:, :T_C, self.obs] = lb
        y[:, T_C:, self.obs] = fut.to(y.dtype)
        return y, torch.sigmoid(self.Xf).expand(B, -1), torch.sigmoid(self.fin).expand(B, -1)


class PatchTSTXModel(nn.Module):
    """Channel-independent PatchTST with the drive as an exogenous input. Each output channel is its
    own token sequence through one shared Transformer, with a channel embedding added. A token holds,
    for one 1 us patch, the channel's own observed values and observed flag (zero in the emulator
    task and after t_c) and the drive. A static token leads every sequence. The flatten head is
    shared across channels, as in PatchTST. Channels meet only in the final-state head."""

    def __init__(self, n_u, static_dim, T, patch=10, d=128, heads=4, layers=4):
        super().__init__()
        self.n_u, self.P, self.n_out = n_u, patch, len(OUT_CH)
        n_p = T // patch
        self.s = StaticEnc(static_dim)
        self.stat_tok = nn.Linear(64, d)
        self.emb = nn.Linear(patch * (2 + n_u), d)
        self.ch = nn.Parameter(torch.zeros(1, self.n_out, 1, d))
        self.pos = nn.Parameter(torch.zeros(1, n_p + 1, d))
        nn.init.trunc_normal_(self.ch, std=0.02)
        nn.init.trunc_normal_(self.pos, std=0.02)
        enc = nn.TransformerEncoderLayer(d, heads, 4 * d, dropout=0.0, batch_first=True, norm_first=True)
        self.enc = nn.TransformerEncoder(enc, layers, enable_nested_tensor=False)
        self.head = nn.Linear(d * n_p, T)
        self.final = FinalHead(d)
        self.register_buffer("obs_m", torch.tensor([float(c in OBS_CH) for c in OUT_CH]))

    def _tokens(self, x, static):
        B, T, _ = x.shape
        C, P, n_p = self.n_out, self.P, T // self.P
        u = x[..., :self.n_u]
        if x.shape[-1] > self.n_u:                     # forecast: masked observations + known flag
            own, flag = x[..., self.n_u:self.n_u + C], x[..., -1:] * self.obs_m
        else:
            own = flag = x.new_zeros(B, T, C)
        per_ch = torch.stack([own, flag], -1).permute(0, 2, 1, 3).reshape(B, C, n_p, 2 * P)
        drv = u.reshape(B, 1, n_p, P * self.n_u).expand(-1, C, -1, -1)
        tok = (self.emb(torch.cat([per_ch, drv], -1)) + self.ch).reshape(B * C, n_p, -1)
        e = self.s(static)
        st = (self.stat_tok(e)[:, None, None] + self.ch).reshape(B * C, 1, -1)
        return torch.cat([st, tok], 1) + self.pos, e

    def _mix(self, h, B):
        return self.enc(h)                             # attention along time, each channel alone

    def forward(self, x, static, X0):
        B, T, _ = x.shape
        C = self.n_out
        h, e = self._tokens(x, static)
        h = self._mix(h, B)
        y = self.head(h[:, 1:].reshape(B * C, -1)).view(B, C, T).transpose(1, 2)
        Xf, fin = self.final(h[:, 0].reshape(B, C, -1).mean(1), e, X0)
        return y, Xf, fin


class PatchTSTCAModel(PatchTSTXModel):
    """PatchTST + drive with channel fusion, as ../model/PatchTST_CA.py fuses channels: every layer
    first attends across the channels at each patch, then along time within each channel."""

    def __init__(self, n_u, static_dim, T, patch=10, d=128, heads=4, layers=4):
        super().__init__(n_u, static_dim, T, patch, d, heads, layers)
        del self.enc
        mk = lambda: nn.TransformerEncoderLayer(d, heads, 4 * d, dropout=0.0, batch_first=True, norm_first=True)
        self.c_layers = nn.ModuleList([mk() for _ in range(layers)])
        self.t_layers = nn.ModuleList([mk() for _ in range(layers)])

    def _mix(self, h, B):
        C, L, d = self.n_out, h.shape[1], h.shape[2]
        for cl, tl in zip(self.c_layers, self.t_layers):
            h = cl(h.view(B, C, L, d).transpose(1, 2).reshape(B * L, C, d))       # across channels
            h = tl(h.view(B, L, C, d).transpose(1, 2).reshape(B * C, L, d))       # along time
        return h


def build(name, n_in, static_dim, T, hidden=0, layers=0, n_u=2):
    n_out = len(OUT_CH)
    if name == "gru":
        return GRUModel(n_in, static_dim, n_out, hidden=hidden or 192, layers=layers or 2)
    if name == "tcn":
        return TCNModel(n_in, static_dim, n_out, ch=hidden or 128)
    if name == "tf":
        return TFModel(n_in, static_dim, n_out, d=hidden or 128, layers=layers or 4, T=T)
    if name == "pst":
        return PatchTSTModel(n_u, T, d=hidden or 128, layers=layers or 4)
    if name == "pstx":
        return PatchTSTXModel(n_u, static_dim, T, d=hidden or 128, layers=layers or 4)
    if name == "pstca":
        return PatchTSTCAModel(n_u, static_dim, T, d=hidden or 128, layers=layers or 4)
    raise ValueError(name)


# ----------------------------------------------------------------------------- metrics
@torch.no_grad()
def evaluate(D, idx, pred_y, pred_Xf, pred_fin, task):
    """MAE in physical units per channel (after t_c for the forecast task) and final-state errors."""
    yp, yt = D.to_phys(pred_y), D.to_phys(D.y[idx])
    sl = slice(T_C, None) if task == "fc" else slice(1, None)
    mae = (yp[:, sl] - yt[:, sl]).abs().mean((0, 1))
    out = {f"mae_{c}": float(mae[i]) for i, c in enumerate(OUT_CH)}
    rng = (yt[:, sl].amax(1) - yt[:, sl].amin(1)).mean(0)
    out.update({f"nmae_{c}": float(mae[i] / (rng[i] + 1e-9)) for i, c in enumerate(OUT_CH)})
    out["mae_Xf_map"] = float((pred_Xf - D.Xf[idx]).abs().mean())
    out["mae_Xf_mean"] = float((pred_fin[:, 0] - D.fin[idx, 0]).abs().mean())
    out["mae_R_final"] = float((pred_fin[:, 1] - D.fin[idx, 1]).abs().mean())
    # events whose state changed noticeably: the hard part
    chg = (D.fin[idx, 0] - D.static[idx, 1]).abs() > 0.02
    out["frac_changed"] = float(chg.float().mean())
    if chg.any():
        out["mae_Xf_mean_changed"] = float((pred_fin[chg, 0] - D.fin[idx][chg, 0]).abs().mean())
        out["mae_R_final_changed"] = float((pred_fin[chg, 1] - D.fin[idx][chg, 1]).abs().mean())
        out["mae_R_changed"] = float((yp[chg][:, sl, OUT_CH.index("R")] - yt[chg][:, sl, OUT_CH.index("R")]).abs().mean())
    return out


# ----------------------------------------------------------------------------- baselines
@torch.no_grad()
def run_persist(D, idx, task, tr_idx):
    if task == "emu":                    # everything stays at its initial value; final map = X0
        y = D.y0[idx][:, None].expand(-1, D.T, -1).clone()
        return y, D.X0[idx], torch.stack([D.static[idx, 1], D.static[idx, 2]], 1)
    # forecast: observed channels hold their last value, hidden ones the training mean (0 when
    # normalized); final state = training mean
    y = torch.zeros(len(idx), D.T, len(OUT_CH), device=dev)
    m = D.obs_mask().bool()
    y[:, :, m] = D.y[idx][:, T_C - 1:T_C, :][:, :, m].expand(-1, D.T, -1)
    return (y, D.Xf[tr_idx].mean(0, keepdim=True).expand(len(idx), -1),
            D.fin[tr_idx].mean(0, keepdim=True).expand(len(idx), -1))


def ridge_features(D, idx, task="emu", n_lag=100, n_bins=8):
    """Lagged drive (100 x 0.1 us) + 8 coarse bins of older history, times [1, z, z^2] (z = norm. log W)."""
    u = D.u[idx, :, 0]                                          # (B, T)
    B, T = u.shape
    up = F.pad(u, (n_lag + n_bins * 50, 0))
    lags = torch.stack([up[:, n_lag + n_bins * 50 - j: n_lag + n_bins * 50 - j + T] for j in range(n_lag)], -1)
    cs = torch.cumsum(F.pad(up, (1, 0)), 1)
    bins = []
    for b in range(n_bins):
        lo, hi = n_lag + 50 * b, n_lag + 50 * (b + 1)
        s = lambda off: cs[:, n_lag + n_bins * 50 - off: n_lag + n_bins * 50 - off + T]
        bins.append((s(lo) - s(hi)) / 50)
    base = torch.cat([lags, torch.stack(bins, -1)], -1)        # (B, T, n_lag + n_bins)
    z = D.static[idx, 0][:, None, None]
    feats = torch.cat([base, base * z, base * z ** 2], -1)
    st = (D.static[idx, :3] if task == "emu" else D.static_fc[idx])[:, None].expand(-1, T, -1)
    return torch.cat([feats, st, torch.ones(B, T, 1, device=dev)], -1)


@torch.no_grad()
def fit_ridge(D, tr_idx, task, lam=1e-5, chunk=512):
    XtX, XtY = None, None
    for i in range(0, len(tr_idx), chunk):
        b = tr_idx[i:i + chunk]
        Fb = ridge_features(D, b, task)
        X = Fb.reshape(-1, Fb.shape[-1]).double()
        Y = D.y[b].reshape(-1, len(OUT_CH)).double()
        XtX = X.T @ X if XtX is None else XtX + X.T @ X
        XtY = X.T @ Y if XtY is None else XtY + X.T @ Y
    n = XtX.shape[0]
    reg = lam * torch.trace(XtX) / n
    return torch.linalg.solve(XtX + reg * torch.eye(n, device=dev, dtype=torch.float64), XtY).float()


@torch.no_grad()
def run_ridge(D, idx, Wr, task, tr_idx):
    y = torch.cat([ridge_features(D, idx[i:i + 512], task) @ Wr for i in range(0, len(idx), 512)])
    if task == "emu":
        return y, D.X0[idx], torch.stack([D.static[idx, 1], D.static[idx, 2]], 1)
    return (y, D.Xf[tr_idx].mean(0, keepdim=True).expand(len(idx), -1),
            D.fin[tr_idx].mean(0, keepdim=True).expand(len(idx), -1))


# ----------------------------------------------------------------------------- training
def ood_masks(D, kind):
    """(in-distribution, out-of-distribution) event masks for --ood."""
    if kind == "width":
        return D.W <= 15e-6, D.W >= 20e-6
    if kind == "pulses":
        return D.n_pulses <= 2, D.n_pulses == 3
    if kind == "mixed":
        pure = (D.x0_mean > 0.95) | (D.x0_mean < 0.1)
        return pure, ~pure
    raise ValueError(kind)


def train(args):
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    D = PCMData(args.data, args.eval_chain_max)
    rng = np.random.default_rng(args.seed)
    tr_all = D.idx["train"]
    if args.n_train and args.n_train < len(tr_all):             # subsample whole chains
        chains = np.unique(D.chain[tr_all])
        pick = rng.choice(chains, size=max(1, args.n_train // 4), replace=False)
        tr_idx = tr_all[np.isin(D.chain[tr_all], pick)]
    else:
        tr_idx = tr_all
    va_idx, te_idx = D.idx["val"], D.idx["test"]
    if args.subset == "undriven":                               # no drive after t_c: free cooling only
        q = D.u[:, :, 0].cpu().numpy()
        ok = ~(q[:, T_C:] > 0.02 * q.max(1, keepdims=True)).any(1)
        tr_idx, va_idx, te_idx = tr_idx[ok[tr_idx]], va_idx[ok[va_idx]], te_idx[ok[te_idx]]
    te_id = te_ood = None
    if args.ood != "none":                                      # train/validate in-distribution only
        id_m, ood_m = ood_masks(D, args.ood)
        tr_idx, va_idx = tr_idx[id_m[tr_idx]], va_idx[id_m[va_idx]]
        te_id, te_ood = te_idx[id_m[te_idx]], te_idx[ood_m[te_idx]]
        te_idx = np.concatenate([te_id, te_ood])
    t0 = time.time()
    if args.model == "pst" and args.task != "fc":
        raise ValueError("pst looks back at observed channels only: use --task fc")
    if args.residual and args.model in ("pst", "pstx", "pstca"):
        raise ValueError("--residual is for gru/tcn/tf")
    res = dict(model=args.model + ("+res" if args.residual else ""), task=args.task, n_train=int(len(tr_idx)),
               seed=args.seed, tag=args.tag, hidden=args.hidden, layers=args.layers, lr=args.lr,
               fp32=bool(args.fp32 or args.model == "gru"), subset=args.subset, ood=args.ood)
    if args.model in ("persist", "ridge"):
        tr_t = torch.tensor(tr_idx, device=dev)
        if args.model == "ridge":
            Wr = fit_ridge(D, tr_t, args.task)
            out = run_ridge(D, torch.tensor(te_idx, device=dev), Wr, args.task, tr_t)
        else:
            out = run_persist(D, torch.tensor(te_idx, device=dev), args.task, tr_t)
        res.update(evaluate(D, torch.tensor(te_idx, device=dev), *out, args.task))
        res["train_s"] = time.time() - t0
        return res, None
    D.y_ridge = None
    if args.residual:                                           # LTI baseline as input and offset
        Wr = fit_ridge(D, torch.tensor(tr_idx, device=dev), args.task)
        D.y_ridge = run_ridge(D, torch.arange(D.N, device=dev), Wr, args.task, torch.tensor(tr_idx, device=dev))[0]
    n_in = D.u.shape[-1] + (len(OUT_CH) if args.residual else 0) + (len(OUT_CH) + 1 if args.task == "fc" else 0)
    static_dim = static_inputs(D, torch.arange(1, device=dev), args.task).shape[1]
    model = build(args.model, n_in, static_dim, D.T, args.hidden, args.layers, n_u=D.u.shape[-1]).to(dev)
    res["params"] = sum(p.numel() for p in model.parameters())
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=args.steps, pct_start=0.05)
    w_ch = torch.ones(len(OUT_CH), device=dev)
    tmask = torch.ones(D.T, device=dev)
    if args.task == "fc":
        tmask[:T_C] = 0.1                                       # mostly score the future
    tr_t, va_t, te_t = (torch.tensor(i, device=dev) for i in (tr_idx, va_idx, te_idx))

    def forward(idx):
        y, Xf, fin = model(model_inputs(D, idx, args.task), static_inputs(D, idx, args.task), x0_inputs(D, idx, args.task))
        if D.y_ridge is not None:
            y = y + D.y_ridge[idx]
        return y, Xf, fin

    def loss_fn(idx, out):
        y, Xf, fin = out
        l_seq = (((y - D.y[idx]) ** 2) * w_ch).mean(-1)
        l_seq = (l_seq * tmask).sum(-1).mean() / tmask.sum()
        l_map = F.mse_loss(Xf, D.Xf[idx]) * 10
        l_fin = F.mse_loss(fin, D.fin[idx]) * 10
        return l_seq + l_map + l_fin

    @torch.no_grad()
    def predict(idx_t):
        model.eval()
        outs = [forward(idx_t[i:i + 256]) for i in range(0, len(idx_t), 256)]
        model.train()
        return tuple(torch.cat([o[k] for o in outs]) for k in range(3))

    best, best_state, bad = float("inf"), None, 0
    use_amp = dev.type == "cuda"
    for step in range(1, args.steps + 1):
        b = tr_t[torch.randint(len(tr_t), (args.batch,), device=dev)]
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp and args.model != "gru" and not args.fp32):
            loss = loss_fn(b, forward(b))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        if step % args.eval_every == 0 or step == args.steps:
            pv = predict(va_t)
            vl = float(loss_fn(va_t, pv))
            if vl < best:
                best, bad = vl, 0
                best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
            else:
                bad += 1
            if args.verbose:
                print(f"  step {step:6d}  train {float(loss):.4f}  val {vl:.4f}  best {best:.4f}  "
                      f"{time.time() - t0:.0f} s", flush=True)
            if bad >= args.patience:
                break
    model.load_state_dict(best_state)
    pt = predict(te_t)
    res.update(evaluate(D, te_t, *pt, args.task))
    if te_id is not None:                                       # in- vs out-of-distribution test events
        for name, sub in (("id", te_id), ("ood", te_ood)):
            sel = torch.tensor(np.isin(te_idx, sub), device=dev)
            r = evaluate(D, te_t[sel], *(o[sel] for o in pt), args.task)
            res.update({f"{name}_{k}": v for k, v in r.items()})
        res.update(n_test_id=int(len(te_id)), n_test_ood=int(len(te_ood)))
    res.update(val_loss=best, steps_run=step, train_s=time.time() - t0)
    return res, (model, pt, te_idx)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="gru", choices=["persist", "ridge", "gru", "tcn", "tf", "pst", "pstx", "pstca"])
    ap.add_argument("--ood", default="none", choices=["none", "width", "pulses", "mixed"],
                    help="train on one part of the data and also test on another: width (train W <= 15 um, "
                         "test W >= 20 um), pulses (train 1-2 pulses, test 3), mixed (train on fully "
                         "crystalline or amorphous starts, test on mixed initial states)")
    ap.add_argument("--task", default="emu", choices=["emu", "fc"])
    ap.add_argument("--n_train", type=int, default=0)
    ap.add_argument("--steps", type=int, default=12000)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--eval_every", type=int, default=250)
    ap.add_argument("--patience", type=int, default=10)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--tag", default="")
    ap.add_argument("--data", default=DATA)
    ap.add_argument("--eval_chain_max", type=int, default=None,
                    help="score val/test only on chains below this id (keeps the v1 test set when data grow)")
    ap.add_argument("--save", action="store_true")
    ap.add_argument("--save_tag", default="", help="suffix for saved checkpoint/prediction names")
    ap.add_argument("--residual", action="store_true")
    ap.add_argument("--fp32", action="store_true", help="no bf16 autocast")
    ap.add_argument("--subset", default="all", choices=["all", "undriven"],
                    help="undriven: train, validate and test only on events with no drive after t_c")
    ap.add_argument("--hidden", type=int, default=0)
    ap.add_argument("--layers", type=int, default=0)
    ap.add_argument("--verbose", action="store_true")
    args = ap.parse_args()
    res, extra = train(args)
    os.makedirs(RESULTS, exist_ok=True)
    with open(os.path.join(RESULTS, "runs.jsonl"), "a") as f:
        f.write(json.dumps(res) + "\n")
    keys = ["mae_T_heater", "mae_T_pcm_max", "mae_X_mean", "mae_R", "mae_Xf_mean", "mae_R_final",
            "mae_Xf_map", "mae_Xf_mean_changed", "mae_R_changed"]
    print(f"{res['model']:9s} {args.task} n={res['n_train']:6d}  " +
          "  ".join(f"{k[4:]} {res[k]:.4g}" for k in keys if k in res) + f"  ({res['train_s']:.0f} s)")
    if args.save and extra is not None:
        model, pt, te_idx = extra
        os.makedirs(os.path.join(HERE, "checkpoints"), exist_ok=True)
        tag = f"{res['model']}_{args.task}_n{res['n_train']}_s{args.seed}" + (f"_{args.save_tag}" if args.save_tag else "")
        torch.save(model.state_dict(), os.path.join(HERE, "checkpoints", tag + ".pt"))
        np.savez_compressed(os.path.join(RESULTS, f"pred_{tag}.npz"), y=pt[0].float().cpu().numpy(),
                            Xf=pt[1].float().cpu().numpy(), fin=pt[2].float().cpu().numpy(), idx=te_idx)


if __name__ == "__main__":
    main()
