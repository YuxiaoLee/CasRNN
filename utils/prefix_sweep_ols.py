#!/usr/bin/env python3
"""Freeform: how much does the context (prefix) length matter?

Sweeps the prefix length p and fits the best *linear* predictor (per-channel ridge,
lambda picked on a held-out validation split) from x[0:p] to a FIXED target window
y[600:1200]. Holding the target fixed means every point on the curve predicts the same
thing, so the curve isolates how much information the prefix carries.

This is the "sweep input length" item from the group-meeting slides, done with the
cheapest possible model. It also reports the per-sample trace power so the curve can be
read against the pulse peak.

Metric: MSE in raw (x10) units, as in every loss_log.txt, and R^2 = 1 - MSE / MSE_zero,
where MSE_zero is the error of predicting all zeros on the same window.

Usage (from the repo root):
    taskset -c 0-7,12-31 python utils/prefix_sweep_ols.py
Outputs:
    utils/results/freeform/prefix_sweep_ols.json
    docs/figs/prefix_sweep_ols.png
"""

import argparse
import json
import os

import numpy as np
import scipy.io as sio

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
SCALE = 10.0


def ridge_fit_eig(X, Y):
    """Per-channel ridge precompute via eigendecomposition of the Gram matrix, so that
    every lambda costs a matrix product rather than a fresh solve. Robust for the
    rank-deficient Grams this data produces (each channel lives in a ~100-dim subspace).
    X [N,p,C], Y [N,T,C] float64."""
    out = []
    for c in range(X.shape[2]):
        xc, yc = X[:, :, c], Y[:, :, c]
        xm, ym = xc.mean(0), yc.mean(0)
        Xc = xc - xm
        G = Xc.T @ Xc
        s, V = np.linalg.eigh(G)
        s = np.clip(s, 0.0, None)
        VtXtY = V.T @ (Xc.T @ (yc - ym))
        out.append((s, V, VtXtY, xm, ym, np.trace(G) / G.shape[0]))
    return out


def ridge_coef(pre, lam_rel):
    """lam_rel is relative to the mean Gram diagonal, so one grid works for every p."""
    coef = []
    for s, V, VtXtY, xm, ym, scale in pre:
        lam = lam_rel * scale
        W = V @ (VtXtY / (s + lam)[:, None])
        coef.append((W, xm, ym))
    return coef


def ridge_apply(coef, X):
    P = np.empty((X.shape[0], coef[0][0].shape[1], X.shape[2]))
    for c, (W, xm, ym) in enumerate(coef):
        P[:, :, c] = (X[:, :, c] - xm) @ W + ym
    return P


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mat", default=os.path.join(ROOT, "dataset", "freeform_data.mat"))
    ap.add_argument("--prefixes", default="100,200,300,350,400,423,450,500,550,600")
    ap.add_argument("--tg_start", type=int, default=600)
    ap.add_argument("--tg_end", type=int, default=1200)
    ap.add_argument("--val_frac", type=float, default=0.1)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out_json",
                    default=os.path.join(ROOT, "utils", "results", "freeform", "prefix_sweep_ols.json"))
    ap.add_argument("--out_png", default=os.path.join(ROOT, "docs", "figs", "prefix_sweep_ols.png"))
    args = ap.parse_args()

    prefixes = [int(p) for p in args.prefixes.split(",")]
    assert max(prefixes) <= args.tg_start, "prefix must end before the fixed target starts"

    d = sio.loadmat(args.mat, variable_names=["train", "test"])
    tr = np.asarray(d["train"], dtype=np.float32)[:, :, :args.tg_end] * SCALE  # [N,3,T]
    te = np.asarray(d["test"], dtype=np.float32)[:, :, :args.tg_end] * SCALE
    del d

    # mean power per time step (all samples, all channels): where does the energy sit?
    power = (te.astype(np.float64) ** 2).mean(axis=(0, 1))
    peak = int(np.argmax(power))

    rng = np.random.default_rng(args.seed)
    perm = rng.permutation(tr.shape[0])
    n_val = int(args.val_frac * len(perm))
    vi, ti = perm[:n_val], perm[n_val:]

    def window(a, s, e):
        return np.ascontiguousarray(a[:, :, s:e].transpose(0, 2, 1)).astype(np.float64)

    Ytr = window(tr[ti], args.tg_start, args.tg_end)
    Yva = window(tr[vi], args.tg_start, args.tg_end)
    Yte = window(te, args.tg_start, args.tg_end)
    p0_va = float((Yva ** 2).mean())
    p0_te = float((Yte ** 2).mean())

    lam_grid = [10.0 ** k for k in range(-18, 1)]
    rows = []
    for p in prefixes:
        Xtr, Xva, Xte = window(tr[ti], 0, p), window(tr[vi], 0, p), window(te, 0, p)
        pre = ridge_fit_eig(Xtr, Ytr)
        best = None
        for lam in lam_grid:
            coef = ridge_coef(pre, lam)
            m = float(((ridge_apply(coef, Xva) - Yva) ** 2).mean())
            if best is None or m < best[0]:
                best = (m, lam, coef)
        m_va, lam, coef = best
        Pte = ridge_apply(coef, Xte)
        mse = float(((Pte - Yte) ** 2).mean())
        prefix_energy = float(power[:p].sum() / power.sum())
        rows.append(dict(prefix=p, lam_rel=lam, val_mse=m_va, test_mse=mse,
                         test_r2=1.0 - mse / p0_te, prefix_energy_frac=prefix_energy))
        print(f"prefix={p:4d}  lam_rel={lam:.0e}  val MSE={m_va:.4f}  test MSE={mse:.4f}  "
              f"R2={1 - mse / p0_te:.3f}  energy in prefix={100 * prefix_energy:.2f}%",
              flush=True)

    res = dict(target=[args.tg_start, args.tg_end], peak_sample=peak,
               zero_mse_val=p0_va, zero_mse_test=p0_te,
               n_train=len(ti), n_val=len(vi), n_test=te.shape[0], rows=rows)
    os.makedirs(os.path.dirname(args.out_json), exist_ok=True)
    with open(args.out_json, "w") as f:
        json.dump(res, f, indent=2)
    print(f"peak of mean trace power at sample {peak}; wrote {args.out_json}")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, (ax0, ax1) = plt.subplots(2, 1, figsize=(7.5, 6.2), sharex=True,
                                   gridspec_kw=dict(height_ratios=[1, 1.4]))
    t = np.arange(args.tg_end)
    ax0.semilogy(t, power, color="#4a4a4a", lw=1.2)
    ax0.axvline(peak, color="#c0392b", ls="--", lw=1)
    ax0.axvspan(args.tg_start, args.tg_end, color="#2e86c1", alpha=0.10)
    ax0.text(peak + 8, power.max() * 0.3, f"peak @ {peak}", color="#c0392b", fontsize=9)
    ax0.text(args.tg_start + 10, power.max() * 0.3, "fixed target", color="#2e86c1", fontsize=9)
    ax0.set_ylabel("mean power")
    ax0.set_title("Freeform test split: trace power and linear-predictor accuracy vs prefix length",
                  fontsize=10)

    ps = [r["prefix"] for r in rows]
    r2 = [r["test_r2"] for r in rows]
    ax1.plot(ps, r2, "o-", color="#2e86c1", lw=1.6, ms=5)
    for p_, r_ in zip(ps, r2):
        ax1.annotate(f"{r_:.2f}", (p_, r_), textcoords="offset points", xytext=(0, 7),
                     ha="center", fontsize=8)
    ax1.axvline(peak, color="#c0392b", ls="--", lw=1)
    ax1.axvline(400, color="#7f8c8d", ls=":", lw=1)
    ax1.text(402, 0.93, "current\ncontext=400", color="#7f8c8d", fontsize=8, va="top")
    ax1.set_ylim(-0.02, 1.0)
    ax1.set_xlim(0, args.tg_end)
    ax1.set_xlabel("prefix length p (samples, dt = 0.1 fs)")
    ax1.set_ylabel(f"test $R^2$ on y[{args.tg_start}:{args.tg_end}]")
    ax1.grid(alpha=0.3)
    fig.tight_layout()
    os.makedirs(os.path.dirname(args.out_png), exist_ok=True)
    fig.savefig(args.out_png, dpi=150)
    print(f"wrote {args.out_png}")


if __name__ == "__main__":
    main()
