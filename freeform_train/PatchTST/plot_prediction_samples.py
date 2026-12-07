#!/usr/bin/env python3
"""Show what the freeform 400->800 predictions actually look like.

Truth is drawn as ink because it is the reference, not a peer of the two predictors;
the two models carry the categorical hues. Samples are picked at percentiles of the
per-sample in-band error rather than arbitrarily, so the figure shows the range of
behaviour instead of a flattering example.

Left column is linear amplitude around the peak, which is where the power is. Right
column is the log envelope over the whole target, which is the only place the tail
behaviour is visible at all -- on a linear axis the last 600 samples look like zero
for every method, including the correct one.

    python plot_prediction_samples.py [--run geom|ridge] [--channel 0]
"""
import argparse
import os
import sys

import numpy as np
import scipy.io as sio
import torch
from scipy.signal import hilbert

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.append(os.path.join(HERE, "..", ".."))
from model.PatchTST import Patchtst  # noqa: E402

SCALE, IN_E, TG_S, TG_E = 10.0, 400, 400, 1200
BAND = (250.0, 500.0)

INK, MUTED, GRID = "#0b0b0b", "#52514e", "#d9d8d4"
C_RIDGE, C_NET = "#2a78d6", "#eb6834"          # validated slots 1 and 2


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="geom", choices=["geom", "ridge"])
    ap.add_argument("--channel", type=int, default=0)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()

    ck_dir = os.path.join(HERE, "models", f"res_{a.run}")
    use_geom = a.run == "geom"
    dev = "cuda" if torch.cuda.is_available() else "cpu"

    want = ["test", "t"] + (["img_test"] if use_geom else [])
    d = sio.loadmat(os.path.join(HERE, "..", "..", "dataset", "freeform_data.mat"),
                    variable_names=want)
    te = np.asarray(d["test"], dtype=np.float32)[:, :, :TG_E] * SCALE
    dt = float(np.mean(np.diff(np.asarray(d["t"]).squeeze())))
    X = np.ascontiguousarray(te[:, :, :IN_E].transpose(0, 2, 1))
    Y = np.ascontiguousarray(te[:, :, TG_S:TG_E].transpose(0, 2, 1))
    G = np.asarray(d["img_test"], dtype=np.float32) if use_geom else None

    # ridge prior, exactly as the training run built it
    z = np.load(os.path.join(ck_dir, "ridge.npz"))
    R = np.empty_like(Y)
    for c in range(3):
        R[:, :, c] = ((X[:, :, c].astype(np.float64) - z["xm"][c]) @ z["W"][c]
                      + z["ym"][c]).astype(np.float32)

    model = Patchtst(input_dim=3, patch_size=24, d_model=256, num_heads=8, ff_dim=512,
                     num_layers=4, target_window=TG_E - TG_S, seq_len=IN_E,
                     use_geom=use_geom).to(dev)
    model.load_state_dict(torch.load(os.path.join(ck_dir, "best.ckpt"), map_location=dev))
    model.eval()
    P = np.empty_like(Y)
    with torch.no_grad():
        for i in range(0, X.shape[0], 256):
            xb = torch.from_numpy(X[i:i+256]).to(dev)
            gb = torch.from_numpy(G[i:i+256]).to(dev) if use_geom else None
            P[i:i+256] = model(xb, gb).float().cpu().numpy()
    P = P + R

    # rank samples by in-band spectral error, so the picks span real behaviour
    freqs = np.fft.rfftfreq(TG_E - TG_S, d=dt) * 1000.0
    m = (freqs >= BAND[0]) & (freqs < BAND[1])
    Ft = np.fft.rfft(Y, axis=1)[:, m, :]
    Fp = np.fft.rfft(P, axis=1)[:, m, :]
    err = ((np.abs(Fp - Ft) ** 2).sum(axis=(1, 2))
           / np.maximum((np.abs(Ft) ** 2).sum(axis=(1, 2)), 1e-30))
    order = np.argsort(err)
    picks = [("p10  (good)", order[int(0.10 * len(order))]),
             ("p50  (median)", order[int(0.50 * len(order))]),
             ("p90", order[int(0.90 * len(order))]),
             ("p99  (worst decile)", order[int(0.99 * len(order))])]

    ch = a.channel
    n_t = np.arange(TG_S, TG_E)
    fig, axes = plt.subplots(len(picks), 2, figsize=(13.5, 3.0 * len(picks)),
                             gridspec_kw=dict(width_ratios=[1.25, 1], hspace=0.42, wspace=0.18))
    fig.patch.set_facecolor("#fcfcfb")

    for r, (label, idx) in enumerate(picks):
        ctx, tru, rid, net = X[idx, :, ch], Y[idx, :, ch], R[idx, :, ch], P[idx, :, ch]

        ax = axes[r, 0]
        ax.axvspan(300, IN_E, color=GRID, alpha=0.45, lw=0)
        ax.plot(np.arange(300, IN_E), ctx[300:], color=MUTED, lw=1.2)
        ax.plot(n_t, tru, color=INK, lw=2.0, label="truth", zorder=3)
        ax.plot(n_t, rid, color=C_RIDGE, lw=1.6, label="ridge", zorder=2)
        ax.plot(n_t, net, color=C_NET, lw=1.6, label="ridge + net", zorder=2)
        ax.set_xlim(300, 900)
        ax.set_ylabel(f"{label}\nfield (a.u.)", fontsize=9, color=INK)
        ax.text(0.985, 0.94, f"in-band rel. err {err[idx]:.3f}", transform=ax.transAxes,
                ha="right", va="top", fontsize=8.5, color=MUTED)
        if r == 0:
            ax.text(350, ax.get_ylim()[1] * 0.86, "context", fontsize=8.5,
                    color=MUTED, ha="center")

        ax = axes[r, 1]
        for sig, col, lw, zo in ((tru, INK, 2.0, 3), (rid, C_RIDGE, 1.6, 2),
                                 (net, C_NET, 1.6, 2)):
            ax.plot(n_t, np.log10(np.maximum(np.abs(hilbert(sig)), 1e-6)),
                    color=col, lw=lw, zorder=zo)
        ax.axhline(np.log10(np.sqrt(1e-3)), color=MUTED, lw=1.0, ls=(0, (4, 3)))
        ax.set_xlim(TG_S, TG_E)
        ax.set_ylabel("log₁₀ envelope", fontsize=9, color=INK)
        if r == 0:
            ax.text(TG_E - 20, np.log10(np.sqrt(1e-3)) + 0.12, "numerical floor",
                    fontsize=8.5, color=MUTED, ha="right")

        for ax in axes[r]:
            ax.grid(True, color=GRID, lw=0.7, alpha=0.8)
            ax.set_axisbelow(True)
            for s in ("top", "right"):
                ax.spines[s].set_visible(False)
            for s in ("left", "bottom"):
                ax.spines[s].set_color(GRID)
            ax.tick_params(colors=MUTED, labelsize=8.5)
            ax.set_facecolor("#fcfcfb")
        if r == len(picks) - 1:
            for ax in axes[r]:
                ax.set_xlabel("sample index  (dt = 0.1 fs)", fontsize=9, color=INK)

    axes[0, 0].legend(frameon=False, fontsize=9, ncol=3, loc="lower left",
                      bbox_to_anchor=(0, 1.02), labelcolor=INK)
    fig.suptitle(f"freeform 400→800 predictions, channel {ch}, run '{a.run}'  "
                 f"(test set, best-val checkpoint)",
                 fontsize=11, color=INK, x=0.5, y=0.985)

    out = a.out or os.path.join(HERE, "figs", f"prediction_samples_{a.run}_ch{ch}.png")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    fig.savefig(out, dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())
    print(f"wrote {out}")
    print(f"in-band rel err over the test set: median {np.median(err):.4f}  "
          f"p90 {np.percentile(err, 90):.4f}  mean {err.mean():.4f}")


if __name__ == "__main__":
    main()
