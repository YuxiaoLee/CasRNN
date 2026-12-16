"""Programming to an optical level: the target is a reflectance, and the readout is that reflectance.

RESULTS_v2.md Section 14: one wavelength does not give X, and a spectrum does not give it on an unseen
device. An application needs an optical state anyway, so here the levels are reflectances at 1550 nm:
  R*_q = R_c + q (R_e - R_c),  q = 0.25, 0.5, 0.75,  tolerance +-0.1 |R_e - R_c|
R_c is the crystalline reading before the first pulse and R_e the reading after the longest pulse of the
grid (13.5 us, a full RESET). Both are measured once per device with readout noise. Devices with
|R_e - R_c| < --min_contrast are left out. R(end time) need not be monotone (Section 14).

The true responses come from `readout.py curves`, which simulates every end time of the grid, so the loops
run offline. Each readout adds N(0, --sig_read^2), and the loops repeat over --seeds noise draws.
Every strategy starts from the same first pulse, the end time with the highest prior chance of a hit
(the model-free bisect0 / step0 from a lookup table, and shift, with --shift_start plug, from its own curve):
  bisect  treats R as monotone between R_c and R_e, so p = (R - R_c) / (R_e - R_c) plays the role of
          1 - X (program_verify.pick_bisect)
  shift   the model's plug-in curve (z = 0), shifted in end time to fit the readouts; the next pulse is
          the untried end time where the shifted curve is closest to R*
  bayes   K code draws, reweighted by N(readout; R_k(w), sig_lik^2 + sig_read^2); the next pulse is the
          untried end time with the highest posterior chance of a hit (each draw's chance is smoothed by
          sig_m, the model's own error)
--levels shared (the default) programs a device's three levels in turn and keeps every reading and the bayes
weights (run_loops); --levels independent starts each level from scratch, as the results before 2026-12-16.
--order sets the order of the shared levels (default 0.25,0.5,0.75; results are always listed by level).
--shift_start plug starts shift on the end time where its own (z = 0) curve is closest to R*, instead of
the shared first pulse (the code-averaged chance of a hit).
A loop stops when a readout is within tolerance. A stop counts as a hit only if the true R is within
tolerance; a wrong stop counts as a miss, as does no stop within 8 pulses (scored as 9).
--bounds adds two references with the same loops: the model's curve for the true material code (one draw),
and a perfect model (the true curve itself, one draw). Results are also broken down by GSST thickness.

--target X runs the same loops on the crystalline fraction with exact readouts, which checks the offline
loop against Section 13 (bayes_program.py simulated each pulse instead). A checkpoint without the
reflectance head (e.g. latent_dz4_b0.001_s0) then reads Section 13's cached curves.

Model curves (--curves):
  learned  the --rhead checkpoint's own reflectance head
  hybrid   the latent model predicts the final X map (32 x 16 normalized grid); the reflectance of that
           film is computed with the device's transfer-matrix optics (pcm_sim, room temperature), with the
           GSST optical constants known (an ellipsometry of the film batch), or, with --nk nominal, at
           the middle of their prior (nk_mix 0, n_am_shift 0.1)

--knob amp_20us programs with the amplitude of a 20 us pulse instead of the end time (Section 10's knob that
leaves a lateral stripe in thin films), on pulse_knobs.A_GRID indices readout.AMP_RANGE; the true responses
come from `readout.py knob --knob grid_amp_20us`.

--split val runs on the validation devices (closed_loop.SPLIT), for protocol choices that must not be made
on the test devices; it needs `closed_loop.py plans` and `readout.py knob` with --split val first.

Usage: taskset -c 0-7,12-31 python -u optical_program.py --ck latent_dz4_b0.001_s0 --curves hybrid [--target R|X]
                                                         [--knob width|amp_20us] [--split val]
Writes results/optical_program_<tag>_<target>[_shared][_<protocol>][_val].json, where <protocol> lists the
options away from their defaults (order, shift_start, sig_m, sig_lik); model curves are cached in
data/closed_loop/optical_curves_<n>[_val]_<tag>.npz, with tag <ck> or <ck>_hybrid[-nknom].
"""
from __future__ import annotations

import argparse
import json
import os
import time

import numpy as np
from scipy.stats import norm

import closed_loop as CL
import gen_dataset_v2 as G
import program_verify as PV
import readout as RO
from pcm_sim import Device

HERE = CL.HERE
NE = RO.NE
LEVELS = (0.25, 0.5, 0.75)
MAX_TRIALS = PV.MAX_TRIALS
STRATS = ("bisect", "shift", "bayes", "bisect0", "step0")
# bisect0 / step0 are model-free: the first pulse comes from a lookup table calibrated on the other
# devices (leave-one-out median of the grid index where each reaches the level), then bisection, or
# NEO-PGA-style fixed steps (STEP0 grid points) that halve whenever the direction reverses.
STEP0 = 8


def model_curves(n, K, ck, kind="learned", nk="known", knob="width", workers=0):
    """(true code, z = 0, K training-device codes) x (X, R) curves over the grid, cached. workers: processes for
    the optics of hybrid curves (0: in this process)."""
    if kind == "hybrid":
        path = os.path.join(CL.OUT, f"optical_curves_{CL.tag(n)}_{ck}_hybrid{'' if knob == 'width' else '_' + knob}.npz")
        if not os.path.exists(path):
            t, p, d = hybrid_curves(n, K, ck, knob=knob, workers=workers)
            np.savez(path, true=t, plug=p, draw=d)
        c = np.load(path)
        ch = [0, 1] if nk == "known" else [0, 2]
        return c["true"][..., ch], c["plug"][..., ch], c["draw"][..., ch]
    if not ck.endswith("_R"):                      # X only: bayes_program.py --latent's cache, R set to nan
        c = np.load(os.path.join(CL.OUT, f"bayes_curves_{CL.tag(n)}_latent-{ck}-train.npz"))
        pad = lambda a: np.stack([a, np.full_like(a, np.nan)], -1)
        return pad(c["x_true"]), pad(c["x_plug"]), pad(c["x_draw"])
    path = os.path.join(CL.OUT, f"optical_curves_{CL.tag(n)}_{ck}.npz")
    if not os.path.exists(path):
        import train_latent as TL
        t, p, d = TL.latent_curves(n, K, ck, NE, "train", out="XR")
        np.savez(path, true=t, plug=p, draw=d)
    c = np.load(path)
    return c["true"], c["plug"], c["draw"]


NS, NU = 32, 16                                    # gen_dataset.NS, NU: the normalized map


def _m2(n, d, lam):
    """Characteristic matrices of layers with index n (any shape) and thickness d: (..., 2, 2)."""
    delta = 2 * np.pi * n * d / lam
    c, s = np.cos(delta), np.sin(delta)
    m = np.empty(np.shape(n) + (2, 2), dtype=complex)
    m[..., 0, 0], m[..., 0, 1], m[..., 1, 0], m[..., 1, 1] = c, -1j * s / n, -1j * n * s, c
    return m


def _mul(A, B):
    """2 x 2 products over broadcast leading axes, written out (much faster than stacked matmul)."""
    C = np.empty(np.broadcast_shapes(A.shape, B.shape), dtype=complex)
    C[..., 0, 0] = A[..., 0, 0] * B[..., 0, 0] + A[..., 0, 1] * B[..., 1, 0]
    C[..., 0, 1] = A[..., 0, 0] * B[..., 0, 1] + A[..., 0, 1] * B[..., 1, 1]
    C[..., 1, 0] = A[..., 1, 0] * B[..., 0, 0] + A[..., 1, 1] * B[..., 1, 0]
    C[..., 1, 1] = A[..., 1, 0] * B[..., 0, 1] + A[..., 1, 1] * B[..., 1, 1]
    return C


class Optics:
    """Room-temperature reflectance of one device at one wavelength for many final films:
    pcm_sim.Device._reflectance_col at T = T0, batched over films given on the normalized grid."""

    def __init__(self, dev, lam=1550e-9):
        p, L = dev.p, np.array([[lam]])
        one = lambda v: complex(np.asarray(v).ravel()[0])
        n_sin, n_alox = one(dev._passive_nk("sin", L, p.n_sin)), one(dev._passive_nk("alox", L, p.n_alox))
        n_ox, n_si = one(dev._passive_nk("ox", L, p.n_ox)), one(dev._passive_nk("si", L, p.n_si))
        n_heater = n_si + (p.n_heater - p.n_si)
        self.top = _mul(_m2(n_sin, p.t_sin, lam), _m2(n_alox, p.t_alox, lam))
        self.bot = _mul(_mul(_m2(n_ox, p.t_ox, lam), _m2(n_heater, p.t_si, lam)), _m2(n_ox, p.t_box, lam))
        ea = one(dev._nk(p.nk_pcm_am, L, p.n_pcm_am)) ** 2
        ec = one(dev._nk(p.nk_pcm_cr, L, p.n_pcm_cr)) ** 2
        self.fa, self.fc = (ea - 1) / (ea + 2), (ec - 1) / (ec + 2)
        self.ns, self.lam, self.dz = n_si, lam, np.asarray(dev.dz_p, float)
        self.wx = dev.dx_p / dev.dx_p.sum()
        a_p = 0.5 * p.w_heater * p.pcm_frac          # gen_dataset.to_norm_grid, inverted
        xs = dev.xc[: dev.nxp] / a_p
        zs = (dev.zc[dev.jp0:dev.jp1] - dev.ze[dev.jp0]) / (dev.ze[dev.jp1] - dev.ze[dev.jp0])
        s, u = (np.arange(NS) + 0.5) / NS, (np.arange(NU) + 0.5) / NU
        self.Ax = np.stack([np.interp(xs, s, e) for e in np.eye(NS)], 1)     # (nxp, NS)
        self.Az = np.stack([np.interp(zs, u, e) for e in np.eye(NU)], 1)     # (nzp, NU)

    def native(self, Gm):
        """(B, NS, NU) normalized maps -> (B, nxp, nzp) on the device's cells."""
        return np.einsum("xs,bsu,zu->bxz", self.Ax, Gm, self.Az)

    def R(self, X):
        """(B, nxp, nzp) crystalline fraction -> (B,) area-averaged reflectance."""
        f = X * self.fc + (1 - X) * self.fa
        n = np.sqrt((1 + 2 * f) / (1 - f))
        M = np.broadcast_to(self.top, X.shape[:2] + (2, 2))
        for j in reversed(range(X.shape[2])):
            M = _mul(M, _m2(n[..., j], self.dz[j], self.lam))
        M = _mul(M, self.bot)
        Bq = M[..., 0, 0] + M[..., 0, 1] * self.ns
        Cq = M[..., 1, 0] + M[..., 1, 1] * self.ns
        return (np.abs((Bq - Cq) / (Bq + Cq)) ** 2) @ self.wx


class AmpInputs:
    """Model inputs for a fixed-width pulse at amplitude A_GRID[i] x the nominal onset for that width
    (pulse_knobs.py's amp_<w> knobs), i over readout.AMP_RANGE. The drive is normalized per event, so the
    input is the end-time input of that width with the amplitude (log V_max, log P_max in the static input)
    rescaled; V goes as the square root of the nominal power."""

    def __init__(self, plans, V, knob, n):
        import torch
        import pulse_knobs as PKN
        self.torch, self.plans = torch, plans
        _, grid, width = PKN.KNOBS[knob]
        self.iw = int(np.argmin(np.abs(CL.W_GRID - width)))
        assert abs(CL.W_GRID[self.iw] - width) < 1e-12
        self.A = grid[np.arange(*RO.AMP_RANGE)]
        self.NG = len(self.A)
        self.P1 = np.asarray(json.load(open(RO.spectra_path(n, "grid_" + knob).replace(".npz", "_P1.json")))["P1"])
        D0 = V.V2Data(CL.DATA_V2, dev="cpu")
        tr = D0.idx["train"]
        self.mu, self.sd = D0.extra[tr].mean(0), D0.extra[tr].std(0) + 1e-9

    def build(self, dev_i, gi, n_obs):
        plans = self.plans
        f = plans.build(dev_i, np.full(len(dev_i), self.iw), n_obs)
        ex = plans.Dl.extra[dev_i].copy()
        lP = np.log(self.A[gi] * self.P1[dev_i])
        ex[:, 0] += 0.5 * (lP - ex[:, 1])
        ex[:, 1] = lP
        plans.g_extra_n = self.torch.tensor(((ex - self.mu) / self.sd).astype(np.float32), device=plans.device)
        return f


def _optics_job(args):
    """Reflectance of the predicted maps (native grid via Optics) with the device's optical constants, and
    with them nominal (nk_mix 0, n_am_shift 0.1)."""
    dd, maps = args
    out = []
    for kw in ({}, dict(nk_mix=0.0, n_am_shift=0.1)):
        opt = Optics(Device(G.device_params(dict(dd, **kw))))
        out.append(np.concatenate([opt.R(opt.native(maps[i:i + 2048])) for i in range(0, len(maps), 2048)]))
    return out


def hybrid_curves(n, K, ck, seed=0, bs=256, knob="width", workers=0, only=None):
    """Per device: the latent model's final X maps for (true code, z = 0, K training-device codes) x the
    end-time grid, and their reflectance through Optics. Returns arrays (n, NE, 3), (n, NE, 3), (n, K, NE, 3)
    holding (mean X, R with the optical constants known, R with them nominal). workers > 0 computes the
    optics in that many processes while the GPU moves on; only: a list of device indices (for checks)."""
    from concurrent.futures import ProcessPoolExecutor
    import torch
    import train_latent as TL
    import train_v2 as V
    plans = CL.Plans(V, os.path.join(CL.OUT, f"long_{CL.tag(n)}.npz"), "cuda", known=V.known_names(True))
    Dl = plans.Dl
    m = TL.load(os.path.join(HERE, "checkpoints", ck + ".pt"), Dl)
    D0 = V.V2Data(CL.DATA_V2, dev="cpu", known=V.known_names(True))
    tr = D0.idx["train"]
    mu0, sd0 = D0.tparams[tr].mean(0), D0.tparams[tr].std(0) + 1e-9
    g = lambda a: torch.tensor(np.asarray(a, dtype=np.float32), device="cuda")
    with torch.no_grad():
        z_true = m.encode(g(Dl.params[:, Dl.hidden_cols]))[0].cpu().numpy()
        sel = np.random.default_rng(seed).choice(tr, K, replace=False)      # as train_latent.latent_curves
        z_k = m.encode(g(((D0.tparams[sel] - mu0) / sd0)[:, Dl.hidden_cols]))[0].cpu().numpy()
    devs = CL.test_devices(n)
    if knob == "width":
        NG, mk = NE, plans.build
    else:
        amp = AmpInputs(plans, V, knob, n)
        NG, mk = amp.NG, amp.build
    todo = list(range(n)) if only is None else list(only)
    out = np.zeros((len(todo), K + 2, NG, 3), np.float32)
    t0 = time.time()
    ex = ProcessPoolExecutor(workers) if workers > 0 else None
    futs = {}
    for di, d in enumerate(todo):
        Z = np.concatenate([z_true[d:d + 1], np.zeros((1, m.dz), np.float32), z_k])      # (K + 2, dz)
        zi, end = np.repeat(np.arange(K + 2), NG), np.tile(np.arange(NG), K + 2)
        dev_i = np.full(len(zi), d)
        n_obs = np.floor(Dl.t_s[dev_i] / plans.dt + 1e-6).astype(int)
        xs, maps = [], []
        with torch.no_grad():
            for i in range(0, len(zi), bs):
                sl = slice(i, i + bs)
                f = mk(dev_i[sl], end[sl], n_obs[sl])
                x, s_, X0 = V.make_inputs(plans, torch.arange(len(f), device=f.device), TL.PLAN, f)
                o = m(x, s_, X0, g(Z[zi[sl]]))
                xs.append(o["fin_mu"][:, 0].float().cpu().numpy())
                maps.append(o["Xf"].float().cpu().numpy())
        maps = np.concatenate(maps).reshape(-1, NS, NU).astype(np.float64)
        out[di, :, :, 0] = np.concatenate(xs).reshape(K + 2, NG)
        if ex is None:
            for j, R in enumerate(_optics_job((devs[d][1], maps))):
                out[di, :, :, 1 + j] = R.reshape(K + 2, NG)
        else:
            futs[di] = ex.submit(_optics_job, (devs[d][1], maps))
        if (di + 1) % 10 == 0:
            print(f"  hybrid curves: {di + 1} / {len(todo)} devices ({time.time() - t0:.0f} s)", flush=True)
    for di, f in futs.items():
        for j, R in enumerate(f.result()):
            out[di, :, :, 1 + j] = R.reshape(K + 2, NG)
    if ex is not None:
        ex.shutdown()
    return out[:, 0], out[:, 1], out[:, 2:]


def p_hit(y, target, tol, sig):
    return norm.cdf((target + tol - y) / sig) - norm.cdf((target - tol - y) / sig)


def shift_pick(curve, trials, target, tried):
    """Best shift of the plug-in curve to the readouts (as program_verify.pick_shift), then the untried
    end time where the shifted curve is closest to the target."""
    shifts = np.arange(-40, 41)
    w = np.array([t[0] for t in trials])
    ys = np.array([t[1] for t in trials])
    N = len(curve)
    cost = np.array([np.abs(curve[np.clip(w - s, 0, N - 1)] - ys).sum() for s in shifts])
    s = shifts[cost <= cost.min() + 1e-9]
    s = s[np.abs(s).argmin()]
    shifted = curve[np.clip(np.arange(N) - s, 0, N - 1)]
    gap = np.abs(shifted - target)
    gap[list(tried)] = np.inf
    return None if np.isinf(gap.min()) else int(gap.argmin())


def run_loops(y_true, y_plug, y_draw, targets, tol, ref, sig_m, sig_lik, sig_read, rng, first0, shared=False,
              shift_start="bayes"):
    """y_true (n, NE) true responses; targets/tol (n, L); ref (n, 2) the readings that define p for bisect;
    first0 (n, L) the lookup-table first pulse of the model-free strategies.
    shared: the levels of a device are programmed one after another, and every strategy keeps what it has seen
    on the device. Each trial starts from the crystalline film, so a reading taken for one level is a reading
    of the curve the next level needs. A level starts on a past end time whose reading already hit the new
    target, if there is one; otherwise bisect / bisect0 start inside the bracket that all readings give, shift
    fits its shift to all readings, bayes keeps its weights and step0 starts from its last end time.
    Without it every level starts from scratch.
    shift_start "plug": shift's first pulse on a device is where its own curve y_plug is closest to the target,
    not the shared first pulse.
    Returns n_trials (S, n, L) with 9 for a miss, and the share of wrong stops per strategy."""
    n, L = targets.shape
    K, N = y_draw.shape[1], y_true.shape[1]
    out = np.full((len(STRATS), n, L), MAX_TRIALS + 1.0)
    wrong = np.zeros(len(STRATS))
    sig, sig_l = np.hypot(sig_m, sig_read), np.hypot(sig_lik, sig_read)
    prog = lambda y, d: 1 - (y - ref[d, 0]) / (ref[d, 1] - ref[d, 0])   # plays X for bisect: 1 at R_c, 0 at R_e
    for d in range(n):
        hist = {s: [] for s in STRATS}             # (end time, reading) of every trial on the device
        logw = {s: np.zeros(K) for s in STRATS}
        for j in range(L):
            tg, tl = targets[d, j], tol[d, j]
            ph = p_hit(y_draw[d], tg, tl, sig)
            for si, s in enumerate(STRATS):
                if not shared:
                    hist[s], logw[s] = [], np.zeros(K)
                H, lw = hist[s], logw[s]
                first = int((np.exp(lw - lw.max())[:, None] * ph).sum(0).argmax())
                past_hit = [ww for ww, rr in H if abs(rr - tg) <= tl]
                if past_hit:
                    w = past_hit[-1]
                elif s == "step0" and H:
                    w = H[-1][0]
                elif s == "shift" and H:
                    w = shift_pick(y_plug[d], H, tg, set())
                elif s == "shift" and shift_start == "plug":
                    w = int(np.abs(y_plug[d] - tg).argmin())
                elif s in ("bisect", "bisect0"):
                    w = first if s == "bisect" else int(first0[d, j])
                    if H:
                        lo, hi = PV.bracket([(ww, prog(rr, d)) for ww, rr in H], prog(tg, d))
                        hi = min(hi, N)
                        if hi - lo > 1:
                            w = min(max(w, lo + 1), hi - 1)
                else:
                    w = int(first0[d, j]) if s.endswith("0") else first
                tried, delta, last = set(), STEP0, 0
                for t in range(MAX_TRIALS):
                    r = y_true[d, w] + rng.normal(0, sig_read)
                    H.append((w, r))
                    tried.add(w)
                    lw += -0.5 * ((r - y_draw[d, :, w]) / sig_l) ** 2
                    if abs(r - tg) <= tl:
                        if abs(y_true[d, w] - tg) <= tl:
                            out[si, d, j] = t + 1
                        else:
                            wrong[si] += 1
                        break
                    if s in ("bisect", "bisect0"):
                        w = PV.pick_bisect([(ww, prog(rr, d)) for ww, rr in H], prog(tg, d))
                        if w is not None and w >= N:           # the end of the grid
                            w = N - 1 if N - 1 not in tried else None
                    elif s == "shift":
                        w = shift_pick(y_plug[d], H, tg, tried)
                    elif s == "step0":
                        want = 1 if prog(r, d) > prog(tg, d) else -1     # still too crystalline: stronger
                        if last and want != last:
                            delta = max(1, delta // 2)
                        last = want
                        w = min(max(w + want * delta, 0), N - 1)
                        while w in tried and 0 <= w + want < N:
                            w += want
                        if w in tried:
                            w = None
                    else:
                        wt = np.exp(lw - lw.max())
                        p = (wt[:, None] * ph).sum(0) / wt.sum()
                        p[list(tried)] = -1
                        w = int(p.argmax()) if p.max() > 0 else None
                    if w is None:
                        break
    return out, wrong / (n * L)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ck", default="latent_dz4_b0.001_s0")
    ap.add_argument("--curves", choices=("learned", "hybrid"), default="hybrid")
    ap.add_argument("--nk", choices=("known", "nominal"), default="known")
    ap.add_argument("--devices", type=int, default=120)
    ap.add_argument("--draws", type=int, default=96)
    ap.add_argument("--target", choices=("R", "X"), default="R")
    ap.add_argument("--sig_read", type=float, default=0.005)
    ap.add_argument("--sig_m", type=float, default=None, help="model error in P(hit); default 0.03 (X), 0.02 (R)")
    ap.add_argument("--sig_lik", type=float, default=None, help="model part of the likelihood; default 0.05 (X), 0.03 (R)")
    ap.add_argument("--min_contrast", type=float, default=0.05)
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--knob", default="width", help="width or amp_20us")
    ap.add_argument("--bounds", action="store_true")
    ap.add_argument("--levels", choices=("shared", "independent"), default="shared",
                    help="shared: a device's levels are programmed in turn and keep its readings (run_loops)")
    ap.add_argument("--alpha_scan", action="store_true",
                    help="also run the model with its error scaled: truth + alpha (model - truth), alpha < 1")
    ap.add_argument("--order", default="0.25,0.5,0.75", help="order of the shared levels")
    ap.add_argument("--shift_start", choices=("bayes", "plug"), default="bayes",
                    help="shift's first pulse: the shared one (bayes) or where its own curve is closest (plug)")
    ap.add_argument("--split", choices=tuple(CL.SPLIT_CHAIN), default="test")
    args = ap.parse_args()
    CL.SPLIT = args.split
    order = [LEVELS.index(float(q)) for q in args.order.split(",")]
    assert sorted(order) == list(range(len(LEVELS))), args.order
    assert order == sorted(order) or args.levels == "shared", "--order matters only with shared levels"
    n, t0 = args.devices, time.time()
    if args.knob == "width":
        c, gi = np.load(RO.spectra_path(n, "curves")), np.arange(NE)
    else:
        c, gi = np.load(RO.spectra_path(n, "grid_" + args.knob)), np.arange(*RO.AMP_RANGE)
    NG = len(gi)
    assert (c["dev"] == np.repeat(np.arange(n), NG)).all() and (c["w"] == np.tile(gi, n)).all()
    X_true, R_true = c["X"].reshape(n, NG), c["R1550"].reshape(n, NG)
    m_true, m_plug, m_draw = model_curves(n, args.draws, args.ck, args.curves, args.nk, args.knob)
    tag = (args.ck + ("" if args.curves == "learned" else "_hybrid" + ("" if args.nk == "known" else "-nknom"))
           + ("" if args.knob == "width" else "_" + args.knob))
    k = 0 if args.target == "X" else 1
    y_true = X_true if args.target == "X" else R_true
    sig_m = args.sig_m if args.sig_m is not None else (0.03 if args.target == "X" else 0.02)
    sig_lik = args.sig_lik if args.sig_lik is not None else (0.05 if args.target == "X" else 0.03)
    sig_read = 0.0 if args.target == "X" else args.sig_read
    Rc_true = c["Rc"][::NG, np.argmin(np.abs(c["lam"] - 1550e-9))]
    keep = np.ones(n, bool) if args.target == "X" else np.abs(R_true[:, -1] - Rc_true) >= args.min_contrast
    rows, res = [], dict(ck=args.ck, curves=args.curves, nk=args.nk, knob=args.knob, target=args.target, devices=n, draws=args.draws, sig_m=sig_m, sig_lik=sig_lik,
                         sig_read=sig_read, seeds=args.seeds, levels=LEVELS, level_protocol=args.levels, devices_kept=int(keep.sum()),
                         order=[LEVELS[i] for i in order], shift_start=args.shift_start, split=args.split)
    # model error of each curve kind against the truth, over the grid
    for name, m in (("true code", m_true), ("z = 0", m_plug)):
        e = np.abs(m[..., k] - y_true)
        res[f"curve_mae_{name}"] = float(e.mean())
        print(f"model {args.target}(end time), {name}: MAE {e.mean():.4f} (median {np.median(e):.4f})")
    models = {"model": (m_plug[..., k], m_draw[..., k], sig_m, sig_lik)}
    if args.bounds:
        models["true material"] = (m_true[..., k], m_true[:, None, :, k], sig_m, sig_lik)
        models["perfect model"] = (y_true, y_true[:, None], 0.005, 0.01)
    if args.alpha_scan:          # how accurate must the model be: shrink its error toward the truth
        for al in (0.1, 0.25, 0.5, 0.75):
            models[f"alpha {al}"] = (y_true + al * (m_plug[..., k] - y_true),
                                     y_true[:, None] + al * (m_draw[..., k] - y_true[:, None]),
                                     max(0.005, al * sig_m), max(0.01, al * sig_lik))
    runs = {name: ([], []) for name in models}
    # lookup table of the model-free strategies: per level, the leave-one-out median over the other kept
    # devices of the first grid index where the (noiseless) progress reaches the level
    yk = y_true[keep]
    if args.target == "X":
        pk, lv = yk, np.array(LEVELS)
    else:
        pk = 1 - (yk - Rc_true[keep, None]) / (yk[:, -1:] - Rc_true[keep, None])
        lv = 1 - np.array(LEVELS)
    cross = np.array([[int(np.argmax(pk[i] <= q)) if (pk[i] <= q).any() else NG - 1 for q in lv]
                      for i in range(len(yk))])
    first0 = np.array([np.median(np.delete(cross, i, 0), 0) for i in range(len(yk))]).round().astype(int)
    reach_all = []
    for seed in range(args.seeds):
        rng = np.random.default_rng(seed)
        if args.target == "X":
            ref = np.tile([1.0, 0.0], (n, 1))
            targets = np.tile(LEVELS, (n, 1))
            tol = np.full((n, len(LEVELS)), PV.TOL)
        else:
            Rc = Rc_true + rng.normal(0, sig_read, n)
            Re = R_true[:, -1] + rng.normal(0, sig_read, n)
            ref = np.stack([Rc, Re], -1)
            targets = Rc[:, None] + np.array(LEVELS)[None] * (Re - Rc)[:, None]
            tol = 0.1 * np.abs(Re - Rc)[:, None].repeat(len(LEVELS), 1)
        for name, (plug, draw, sm, sl) in models.items():
            nt, wr = run_loops(y_true[keep], plug[keep], draw[keep], targets[keep][:, order], tol[keep][:, order],
                               ref[keep], sm, sl, sig_read, np.random.default_rng(1000 + seed), first0[:, order],
                               args.levels == "shared", args.shift_start)
            nt = nt[..., np.argsort(order)]                                  # back to the order of LEVELS
            runs[name][0].append(nt)
            runs[name][1].append(wr)
        # oracle: is the target reachable at any end time on the grid?
        reach = (np.abs(y_true[keep][:, None, :] - targets[keep][..., None]) <= tol[keep][..., None]).any(-1)
        res.setdefault("reachable", []).append(float(reach.mean()))
        reach_all.append(reach)
    print(f"devices kept: {res['devices_kept']} of {n}; targets reachable on the grid: "
          + " ".join(f"{r:.3f}" for r in res["reachable"]))
    rch = np.concatenate([r.ravel() for r in reach_all])
    devs = CL.test_devices(n)
    tk = np.array([devs[d][1]["t_pcm"] for d in range(n)])[keep] * 1e9
    tk = np.tile(np.repeat(tk, len(LEVELS)), args.seeds)                       # per target, as a.ravel() below
    res["by_thickness"], res["bounds"] = {}, {}
    for name, (trials_all, wrong_all) in runs.items():
      rows = []
      print(f"[{name}]")
      print(f"{'strategy':8s}  hit<=1  <=2   <=3   <=4   <=8   mean trials (miss = 9)  wrong stops | reachable targets: <=8, mean")
      for si, s in enumerate(STRATS):
        a = np.concatenate([t[si].ravel() for t in trials_all])
        bt = {f"{lo}-{hi} nm": dict(within_8=float((a[(tk >= lo) & (tk < hi)] <= 8).mean()),
                                    mean_trials=float(a[(tk >= lo) & (tk < hi)].mean()))
              for lo, hi in ((50, 100), (100, 200), (200, 400))}
        res["by_thickness"][f"{name} | {s}"] = bt
        row = dict(strategy=s, **{f"within_{j}": float((a <= j).mean()) for j in (1, 2, 3, 4, 8)},
                   mean_trials=float(a.mean()), median_trials=float(np.median(a)),
                   reachable_within_8=float((a[rch] <= 8).mean()), reachable_mean_trials=float(a[rch].mean()),
                   wrong_stops=float(np.mean([w[si] for w in wrong_all])),
                   by_level={str(q): float(np.concatenate([t[si][:, j] for t in trials_all]).mean())
                             for j, q in enumerate(LEVELS)})
        rows.append(row)
        print(f"{s:8s}  " + "  ".join(f"{row[f'within_{j}']:.2f}" for j in (1, 2, 3, 4, 8))
              + f"   {row['mean_trials']:.2f} (median {row['median_trials']:.0f})   {row['wrong_stops']:.3f}"
              + f"   | {row['reachable_within_8']:.2f}  {row['reachable_mean_trials']:.2f}"
              + "   [by thickness <=8: " + " ".join(f"{b} {v['within_8']:.2f}" for b, v in bt.items()) + "]")
      if name == "model":
        res["rows"] = rows
        res["per_target"] = {s: np.stack([t[si] for t in trials_all]).tolist() for si, s in enumerate(STRATS)}
      else:
        res["bounds"][name] = rows
    proto = (("" if order == sorted(order) else "_order" + "-".join(str(LEVELS[i]) for i in order))
             + ("" if args.shift_start == "bayes" else "_shift" + args.shift_start)
             + ("" if args.sig_m is None else f"_sm{args.sig_m:g}") + ("" if args.sig_lik is None else f"_sl{args.sig_lik:g}"))
    path = os.path.join(HERE, "results", f"optical_program_{tag}_{args.target}" + ("_shared" if args.levels == "shared" else "")
                        + proto + ("" if args.split == "test" else "_" + args.split) + ".json")
    json.dump(res, open(path, "w"), indent=1)
    print(f"-> {path} ({time.time() - t0:.0f} s)")


if __name__ == "__main__":
    main()
