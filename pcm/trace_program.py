"""Programming with what a trial shows while it runs: in-pulse traces in the code posterior.

RESULTS_v2.md Section 18: on a fresh device the model knows the shape of the response curve but not where
the device's transition sits, and the first level costs 4.7 trials against 3.0 with the material known.
A trial's final reflectance only says "not yet" or "too far" when the film ends up unchanged or fully
amorphous. During the pulse, though, the heater temperature (from the heater resistance and the known TCR)
and the moment the film starts to melt (the 1550 nm reflectance jumps) depend on the hidden material too.

  curves   for the 120 closed-loop test devices x the 20 us amplitude grid x (true code, z = 0, the K
           training codes of optical_program.hybrid_curves, same order): the model's heater temperature rise
           at 0.5 us samples (1-26 us) and its melt step (first 0.1 us step with liquid fraction > 1 %)
  analyze  against the true traces of `trial_traces.py` (RESULTS_v2.md Section 19), on R targets with shared
           levels (optical_program.run_loops' protocol, levels in the order 0.25, 0.5, 0.75):
           - s_R, each device's offset: the shift of the z = 0 curve along the amplitude grid that best fits
             its true curve; and whether the true melt step at one amplitude gives the same shift;
           - bayes with the heater temperature (truth + N(0, 2 K) per sample) and/or the melt step (truth +
             N(0, 3 steps), an oracle: the 1550 nm reflectance shows the melt late and not on every device)
             added to the code weights, each term scaled by alpha; shift with the melt step added to its fit
             (weight lam); shift starts where its own curve is closest to the target;
           - measurements before the first trial (heater temperature of one pulse, the crystalline and
             amorphous spectra): leave-one-out ridge to s_R;
           - which material parameters set s_R; and shift started from the true offset (the ceiling of
             anything known before the first trial).
Usage: taskset -c 0-7,12-31 python -u trace_program.py curves|analyze --ck latent_dz4_b0.001_s0_long
Writes data/closed_loop/trace_curves_<n>_<ck>_amp_20us.npz (curves) and results/trace_program.json (analyze).
"""
from __future__ import annotations

import argparse
import json
import os
import time

import numpy as np

import closed_loop as CL
import optical_program as OP
import readout as RO
import trial_traces as TT

HERE = CL.HERE
KNOB = "amp_20us"
ON = 10                                   # the pulse starts at step 10 (1 us)
SEG = slice(ON, 260, 5)                   # heater-temperature samples: every 0.5 us, 1-26 us
NO_MELT = 999


def curves_path(n, ck):
    return os.path.join(CL.OUT, f"trace_curves_{CL.tag(n)}_{ck}_{KNOB}.npz")


def melt_step(liq):
    """First step inside the 20 us pulse (steps ON..211) with liquid fraction > 1 %, else NO_MELT; last axis is time."""
    seg = liq[..., ON:212] > 0.01
    return np.where(seg.any(-1), ON + seg.argmax(-1), NO_MELT)


def trace_curves(n, K, ck, seed=0, bs=256):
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
    with torch.no_grad():                 # the codes of optical_program.hybrid_curves, in the same order
        z_true = m.encode(g(Dl.params[:, Dl.hidden_cols]))[0].cpu().numpy()
        sel = np.random.default_rng(seed).choice(tr, K, replace=False)
        z_k = m.encode(g(((D0.tparams[sel] - mu0) / sd0)[:, Dl.hidden_cols]))[0].cpu().numpy()
    amp = OP.AmpInputs(plans, V, KNOB, n)
    NG, TH, LIQ = amp.NG, V.TRACE_NAMES.index("T_heater"), V.TRACE_NAMES.index("liq_frac")
    S = len(range(*SEG.indices(Dl.T)))
    Th = np.zeros((n, K + 2, NG, S), np.float16)
    tm = np.zeros((n, K + 2, NG), np.int16)
    t0 = time.time()
    for d in range(n):
        Z = np.concatenate([z_true[d:d + 1], np.zeros((1, m.dz), np.float32), z_k])
        zi, gi = np.repeat(np.arange(K + 2), NG), np.tile(np.arange(NG), K + 2)
        dev_i = np.full(len(zi), d)
        n_obs = np.floor(Dl.t_s[dev_i] / plans.dt + 1e-6).astype(int)
        ths, tms = [], []
        with torch.no_grad():
            for i in range(0, len(zi), bs):
                sl = slice(i, i + bs)
                f = amp.build(dev_i[sl], gi[sl], n_obs[sl])
                x, s_, X0 = V.make_inputs(plans, torch.arange(len(f), device=f.device), TL.PLAN, f)
                o = m(x, s_, X0, g(Z[zi[sl]]))
                p = o["trace"].float().cpu().numpy()
                ths.append(p[:, SEG, TH] * 1000.0)                    # heater temperature rise, K
                tms.append(melt_step(p[:, :, LIQ]))
        Th[d] = np.concatenate(ths).reshape(K + 2, NG, S)
        tm[d] = np.concatenate(tms).reshape(K + 2, NG)
        if (d + 1) % 10 == 0:
            print(f"  trace curves: {d + 1} / {n} devices ({time.time() - t0:.0f} s)", flush=True)
    return Th, tm


# ----------------------------------------------------------------------------- analyze
SIG_READ, SIG_M, SIG_LIK = 0.005, 0.02, 0.03       # optical_program's defaults for R targets
SIG_T_MEAS, SIG_MELT = 2.0, 3.0                    # heater temperature noise per sample (K); melt step noise (steps)
SHIFTS = np.arange(-40, 41)


class Truth:
    """Everything analyze needs for the kept devices (|R_e - R_c| >= 0.05, as optical_program)."""

    def __init__(self, n, K, ck):
        c = np.load(RO.spectra_path(n, "grid_" + KNOB))
        self.NG = NG = RO.AMP_RANGE[1] - RO.AMP_RANGE[0]
        il = np.argmin(np.abs(c["lam"] - 1550e-9))
        R_true = c["R1550"].reshape(n, NG)
        self.Rc_all, self.Re_all = c["Rc"][::NG, il], R_true[:, -1]
        k = self.keep = np.abs(R_true[:, -1] - self.Rc_all) >= 0.05
        _, m_plug, m_draw = OP.model_curves(n, K, ck, "hybrid", "known", KNOB)
        self.yT, self.yP, self.yD = R_true[k], m_plug[k][..., 1], m_draw[k][..., 1]
        tc = np.load(curves_path(n, ck))
        Th, tm = tc["Th"][k].astype(np.float64), tc["tm"][k].astype(np.float64)
        self.ThP, self.tmP, self.ThPl, self.tmPl = Th[:, 2:], tm[:, 2:], Th[:, 1], tm[:, 1]
        self.ThTrue = Th[:, 0]
        t = np.load(TT.path(n))
        names = list(t["trace_names"])
        assert (t["dev"] == np.repeat(np.arange(n), NG)).all() and (t["w"] == np.tile(np.arange(*RO.AMP_RANGE), n)).all()
        tr = t["trace"].reshape(n, NG, t["trace"].shape[1], -1)[k]
        self.ThT = tr[:, :, SEG, names.index("T_heater")].astype(np.float64) - 297.15
        self.tmT = melt_step(tr[:, :, :, names.index("liq_frac")].astype(np.float32)).astype(np.float64)
        self.spec_c, self.spec_e = c["Rc"][::NG][k], c["R"].reshape(n, NG, -1)[k][:, -1]
        self.nd = len(self.yT)
        self.sR = np.array([self.fit_shift(self.yP[d], np.arange(NG), self.yT[d]) for d in range(self.nd)])

    def fit_shift(self, curve, w, y):
        cost = [np.abs(curve[np.clip(w - s, 0, self.NG - 1)] - y).mean() for s in SHIFTS]
        return int(SHIFTS[int(np.argmin(cost))])

    def targets(self, seed):
        rng = np.random.default_rng(seed)
        n = len(self.keep)
        Rc = self.Rc_all + rng.normal(0, SIG_READ, n)
        Re = self.Re_all + rng.normal(0, SIG_READ, n)
        tg = Rc[:, None] + np.array(OP.LEVELS)[None] * (Re - Rc)[:, None]
        tol = 0.1 * np.abs(Re - Rc)[:, None].repeat(len(OP.LEVELS), 1)
        return tg[self.keep], tol[self.keep]


def pick_shift(S, d, H, tg, tried, melt_lam=0.0, s0=None):
    """optical_program.shift_pick with the melt steps of the trials in the fit (weight melt_lam, misfit in units of
    SIG_MELT, 3 for melted vs not); with no trial yet, the curve moved by s0 (default 0)."""
    curve = S.yP[d]
    if H:
        w = np.array([h[0] for h in H]); ys = np.array([h[1] for h in H]); ms = np.array([h[2] for h in H])
        idx = np.clip(w[None] - SHIFTS[:, None], 0, S.NG - 1)
        cost = (np.abs(curve[idx] - ys[None]) / 0.01).sum(1)
        if melt_lam:
            pm = S.tmPl[d][idx]
            both = (pm < NO_MELT) & (ms[None] < NO_MELT)
            mis = (pm < NO_MELT) != (ms[None] < NO_MELT)
            cost = cost + melt_lam * (np.where(both, np.abs(pm - ms[None]) / SIG_MELT, 0) + np.where(mis, 3.0, 0)).sum(1)
        s = SHIFTS[cost <= cost.min() + 1e-9]
        s = s[np.abs(s).argmin()]
    else:
        s = 0 if s0 is None else s0
    gap = np.abs(curve[np.clip(np.arange(S.NG) - s, 0, S.NG - 1)] - tg)
    gap[list(tried)] = np.inf
    return None if np.isinf(gap.min()) else int(gap.argmin())


def loops(S, tg_all, tol_all, rng, mode, alpha=1.0, sT=5.0, corr=20, lam=0.0, oracle_start=False):
    """Shared-level trial and verify on R targets. mode: bayes (with "+T" and/or "+melt" terms) or shift.
    Returns trials (nd, L), share of wrong stops, median effective number of codes after level 1."""
    nd, L = tg_all.shape
    Kc = S.yD.shape[1]
    out = np.full((nd, L), OP.MAX_TRIALS + 1.0)
    wrong, ess = 0, []
    sig, sig_l = np.hypot(SIG_M, SIG_READ), np.hypot(SIG_LIK, SIG_READ)
    sT_tot = np.hypot(sT, SIG_T_MEAS)
    use_T, use_m, shift = "+T" in mode, "+melt" in mode, mode.startswith("shift")
    for d in range(nd):
        H, lw = [], np.zeros(Kc)
        for j in range(L):
            tg, tl = tg_all[d, j], tol_all[d, j]
            ph = OP.p_hit(S.yD[d], tg, tl, sig)
            past = [ww for ww, rr, _ in H if abs(rr - tg) <= tl]
            tried = set()
            if past:
                w = past[-1]
            elif shift:
                w = pick_shift(S, d, H, tg, tried, lam, S.sR[d] if oracle_start else None)
            else:
                w = int((np.exp(lw - lw.max())[:, None] * ph).sum(0).argmax())
            for t in range(OP.MAX_TRIALS):
                r = S.yT[d, w] + rng.normal(0, SIG_READ)
                m = S.tmT[d, w] + (rng.normal(0, SIG_MELT) if S.tmT[d, w] < NO_MELT else 0)
                H.append((w, r, m))
                tried.add(w)
                lw += -0.5 * ((r - S.yD[d, :, w]) / sig_l) ** 2
                if use_T:
                    meas = S.ThT[d, w] + rng.normal(0, SIG_T_MEAS, S.ThT.shape[-1])
                    lw += alpha * -0.5 * (((meas[None] - S.ThP[d, :, w]) / sT_tot) ** 2).sum(-1) / corr
                if use_m:
                    pm = S.tmP[d, :, w]
                    if m < NO_MELT:
                        lw += alpha * np.where(pm < NO_MELT, -0.5 * ((m - pm) / SIG_MELT) ** 2, -8.0)
                    else:
                        lw += alpha * np.where(pm < NO_MELT, -8.0, 0.0)
                if abs(r - tg) <= tl:
                    if abs(S.yT[d, w] - tg) <= tl:
                        out[d, j] = t + 1
                    else:
                        wrong += 1
                    break
                if shift:
                    w = pick_shift(S, d, H, tg, tried, lam)
                else:
                    wt = np.exp(lw - lw.max())
                    p = (wt[:, None] * ph).sum(0) / wt.sum()
                    p[list(tried)] = -1
                    w = int(p.argmax()) if p.max() > 0 else None
                if w is None:
                    break
            if j == 0:
                wt = np.exp(lw - lw.max())
                ess.append(wt.sum() ** 2 / (wt ** 2).sum())
    return out, wrong / out.size, float(np.median(ess))


def loo_ridge(X, y, lams=(0.1, 1, 10, 100, 1000)):
    """Median |leave-one-out error| of ridge regression (z-scored features), at the best lambda."""
    X = (X - X.mean(0)) / (X.std(0) + 1e-9)
    X = np.c_[np.ones(len(X)), X]
    best = None
    for lam in lams:
        e = []
        for i in range(len(y)):
            m = np.arange(len(y)) != i
            A = X[m].T @ X[m] + lam * np.eye(X.shape[1])
            A[0, 0] -= lam
            e.append(X[i] @ np.linalg.solve(A, X[m].T @ y[m]) - y[i])
        v = float(np.median(np.abs(e)))
        best = (v, lam) if best is None or v < best[0] else best
    return best


def analyze(n, K, ck, seeds=5):
    t0 = time.time()
    S = Truth(n, K, ck)
    res = dict(ck=ck, devices_kept=S.nd, seeds=seeds, sig_T_meas=SIG_T_MEAS, sig_melt_steps=SIG_MELT,
               offset_abs_median=float(np.median(np.abs(S.sR))), offset_sd=float(S.sR.std()))
    print(f"{S.nd} devices; offset s_R (grid points of 0.25 % amplitude): |median| {res['offset_abs_median']:.1f}, "
          f"s.d. {res['offset_sd']:.1f}")
    e_true = np.abs(S.ThTrue - S.ThT)
    spread = S.ThP.std(1)
    res["heater_T"] = dict(err_true_code_median=float(np.median(e_true)), code_spread_median=float(np.median(spread)))
    print(f"heater T rise: model error with the true code {np.median(e_true):.1f} K (median); spread over the codes "
          f"{np.median(spread):.1f} K")
    res["melt_offset"] = {}
    for w0 in (40, 60, 80):
        sm = np.full(S.nd, np.nan)
        for d in range(S.nd):
            if S.tmT[d, w0] >= NO_MELT:
                continue
            wv = np.clip(w0 - SHIFTS, 0, S.NG - 1)
            err = np.abs(np.where(S.tmPl[d, wv] < NO_MELT, S.tmPl[d, wv], 1e4) - S.tmT[d, w0])
            c = SHIFTS[err <= err.min() + 1e-9]
            sm[d] = c[np.abs(c).argmin()]
        ok = ~np.isnan(sm)
        r = dict(melted=int(ok.sum()), corr=float(np.corrcoef(S.sR[ok], sm[ok])[0, 1]),
                 abs_diff_median=float(np.median(np.abs(S.sR[ok] - sm[ok]))))
        res["melt_offset"][str(w0)] = r
        print(f"melt step at amplitude index {w0}: melted {r['melted']}/{S.nd}; offset from it vs s_R: r {r['corr']:.2f}, "
              f"|difference| median {r['abs_diff_median']:.1f}")
    cfgs = [("bayes", "bayes", {}), ("bayes + heater T", "bayes+T", {"alpha": 0.3}),
            ("bayes + melt (oracle)", "bayes+melt", {}), ("bayes + melt (oracle), alpha 0.3", "bayes+melt", {"alpha": 0.3}),
            ("bayes + melt (oracle), alpha 0.1", "bayes+melt", {"alpha": 0.1}),
            ("bayes + heater T + melt, alpha 0.3", "bayes+T+melt", {"alpha": 0.3}),
            ("shift", "shift", {}), ("shift + melt, lam 0.3", "shift", {"lam": 0.3}), ("shift + melt, lam 1", "shift", {"lam": 1.0}),
            ("shift + melt, lam 3", "shift", {"lam": 3.0}), ("shift from the true offset", "shift", {"oracle_start": True})]
    res["loops"] = {}
    print("shared levels 0.25 -> 0.5 -> 0.75: mean trials | level 1 / 2 / 3 | within 8 | wrong stops | codes left after level 1")
    for name, mode, kw in cfgs:
        acc, wr, es = [], [], []
        for seed in range(seeds):
            tg, tol = S.targets(seed)
            a, w_, e = loops(S, tg, tol, np.random.default_rng(1000 + seed), mode, **kw)
            acc.append(a); wr.append(w_); es.append(e)
        a = np.stack(acc)
        r = dict(mean=float(a.mean()), by_level=[float(a[..., j].mean()) for j in range(a.shape[-1])],
                 within_8=float((a <= 8).mean()), wrong=float(np.mean(wr)), ess=float(np.mean(es)))
        res["loops"][name] = r
        print(f"  {name:36s} {r['mean']:.2f} | " + " / ".join(f"{v:.2f}" for v in r["by_level"])
              + f" | {r['within_8']:.2f} | {r['wrong']:.3f} | {r['ess']:.1f}", flush=True)
    rng = np.random.default_rng(0)
    y = S.sR.astype(float)
    base = float(np.median(np.abs([y[i] - np.delete(y, i).mean() for i in range(S.nd)])))
    res["before_first_trial"] = {"nothing (the mean offset of the other devices)": dict(loo_abs_err_median=base)}
    print(f"  before the first trial, nothing (mean offset of the others)           offset LOO |error| median {base:.1f}")
    feats = {}
    for w0 in (0, 20, 40):
        meas = S.ThT[:, w0] + rng.normal(0, SIG_T_MEAS, S.ThT[:, w0].shape)
        feats[f"heater T, amplitude index {w0}"] = meas
        feats[f"heater T - z=0 prediction, amplitude index {w0}"] = meas - S.ThPl[:, w0]
    feats["crystalline spectrum"] = S.spec_c + rng.normal(0, SIG_READ, S.spec_c.shape)
    feats["amorphous spectrum (strongest pulse)"] = S.spec_e + rng.normal(0, SIG_READ, S.spec_e.shape)
    feats["both spectra"] = np.c_[feats["crystalline spectrum"], feats["amorphous spectrum (strongest pulse)"]]
    for name, X in feats.items():
        v, lam = loo_ridge(X, S.sR.astype(float))
        res["before_first_trial"][name] = dict(loo_abs_err_median=v, lam=lam)
        print(f"  before the first trial, {name:44s} offset LOO |error| median {v:.1f} (lambda {lam})")
    devs = [dd for (_, dd), k in zip(CL.test_devices(n), S.keep) if k]
    names = [k for k in devs[0] if np.std([dd[k] for dd in devs]) > 0]
    P = np.array([[dd[k] for k in names] for dd in devs])
    logp = (P > 0).all(0) & (P.max(0) / np.where(P.min(0) > 0, P.min(0), 1) > 2)
    P = np.where(logp, np.log(np.abs(P) + 1e-30), P)
    corr = {k: float(np.corrcoef(P[:, i], S.sR)[0, 1]) for i, k in enumerate(names)}
    known = set(RO.KNOWN) | {"tcr", "r_series"}
    hidden = [i for i, k in enumerate(names) if k not in known]
    X = np.c_[np.ones(S.nd), P[:, hidden]]
    b = np.linalg.lstsq(X, S.sR, rcond=None)[0]
    r2 = float(1 - ((X @ b - S.sR) ** 2).sum() / ((S.sR - S.sR.mean()) ** 2).sum())
    res["offset_vs_params"] = dict(corr=dict(sorted(corr.items(), key=lambda kv: -abs(kv[1]))), r2_hidden=r2,
                                   n_hidden=len(hidden))
    top = list(res["offset_vs_params"]["corr"].items())[:6]
    print("offset vs device parameters (log where spread > 2x): " + ", ".join(f"{k} {v:+.2f}" for k, v in top)
          + f"; R^2 of the {len(hidden)} hidden parameters (linear) {r2:.2f}")
    path = os.path.join(HERE, "results", "trace_program.json")
    json.dump(res, open(path, "w"), indent=1)
    print(f"-> {path} ({time.time() - t0:.0f} s)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("curves", "analyze"))
    ap.add_argument("--ck", default="latent_dz4_b0.001_s0_long")
    ap.add_argument("--devices", type=int, default=120)
    ap.add_argument("--draws", type=int, default=96)
    ap.add_argument("--bs", type=int, default=128, help="sequences per forward pass (the GPU is shared)")
    a = ap.parse_args()
    if a.cmd == "analyze":
        analyze(a.devices, a.draws, a.ck)
        return
    path = curves_path(a.devices, a.ck)
    Th, tm = trace_curves(a.devices, a.draws, a.ck, bs=a.bs)
    tmp = path + ".tmp.npz"
    np.savez_compressed(tmp, Th=Th, tm=tm)
    os.replace(tmp, path)
    print(f"-> {path}")


if __name__ == "__main__":
    main()
