#!/usr/bin/env python3
"""Freeform: window sweep in de-embedded coordinates, against plain truncation.

For each window length p (what a simulation stopped at that point has recorded):

* OLS, the curve to beat. The best linear predictor from x[0:p] to a FIXED target
  y[tg_start:tg_end] (per-channel ridge, one lambda picked on a held-out validation split,
  with the ridge code and split of utils/prefix_sweep_ols.py). Test R^2 = 1 - MSE / MSE_zero.

* Early stopping, scored on the spectrum S(f) recovered by FFT, since that is the output a
  stopped simulation is for:
    - truncation: the trace as recorded at the stop, zero afterwards (no prediction);
    - OLS completion: the same, plus a ridge prediction of y[p:tg_end] from x[0:p].
  The error is NMSE of S(f) over the untapered part of the band, where each trace's FFT is
  S(f) * X(f) exactly; dividing each bin by the pulse spectrum X(f) makes every frequency
  count as it counts in S(f).

Coordinates. With the de-embedded file (make_freeform_dataset.py --deembed_fs 27), sample 0
is the pattern top, so a window of p samples is p*dt after it. A real simulation with the
port where it is must still run deembed_fs longer, so both times are reported. De-embedding
is a circular advance: the first deembed_fs of the original trace wraps to the end of the
de-embedded one. Any simulation that reaches the window has recorded that part, so
truncation and completion keep it as recorded history. The OLS curve uses x[0:p] alone.

Usage (from the repo root, after building the de-embedded file):
    python dataset_process/make_freeform_dataset.py --deembed_fs 27
    python utils/window_sweep.py
    python utils/window_sweep.py --mat dataset/freeform_data.mat --tg_start 600 --tg_end 1200 \\
        --prefixes 100,200,300,400,500,600       # original coordinates: matches prefix_sweep_ols.py
Outputs (named after the dataset file):
    utils/results/freeform/window_sweep_<file>.json
    docs/figs/window_sweep_<file>.png
"""

import argparse
import importlib.util
import json
import os

import numpy as np
import scipy.io as sio

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
SCALE = 10.0      # EMDataset units, as in every loss_log.txt
C0 = 3e8
LAM_GRID = [10.0 ** k for k in range(-18, 1)]   # the grid of prefix_sweep_ols.py


def _load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# Reuse, not reimplement: the report's ridge code, and the generator's pulse and band taper.
ols = _load(os.path.join(ROOT, "utils", "prefix_sweep_ols.py"), "prefix_sweep_ols")
gen = _load(os.path.join(ROOT, "dataset_process", "make_freeform_dataset.py"), "make_freeform_dataset")


def fit_pooled(trn, val, x_win, y_win):
    """Ridge from window x_win to window y_win, one lambda for all channels picked by validation
    MSE pooled over channels, as prefix_sweep_ols.py picks it. Built one channel at a time to
    keep memory low. trn, val: [N, C, T] float32. Returns (val_mse, lam, coefs)."""
    pres, vx, vy = [], [], []
    for c in range(trn.shape[1]):
        X = trn[:, c, x_win[0]:x_win[1]].astype(np.float64)[:, :, None]
        Y = trn[:, c, y_win[0]:y_win[1]].astype(np.float64)[:, :, None]
        pres.append(ols.ridge_fit_eig(X, Y))
        del X, Y
        vx.append(val[:, c, x_win[0]:x_win[1]].astype(np.float64)[:, :, None])
        vy.append(val[:, c, y_win[0]:y_win[1]].astype(np.float64)[:, :, None])
    best = None
    for lam in LAM_GRID:
        coefs = [ols.ridge_coef(pre, lam) for pre in pres]
        sse = sum(float(((ols.ridge_apply(cf, x) - y) ** 2).sum()) for cf, x, y in zip(coefs, vx, vy))
        if best is None or sse < best[0]:
            best = (sse, lam, coefs)
    n_val = sum(y.size for y in vy)
    return best[0] / n_val, best[1], best[2]


def predict(coefs, te, x_win):
    """[N, C, T_out] predictions on the test traces."""
    return np.stack([ols.ridge_apply(cf, te[:, c, x_win[0]:x_win[1]].astype(np.float64)[:, :, None])[:, :, 0]
                     for c, cf in enumerate(coefs)], axis=1)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mat", default=os.path.join(ROOT, "dataset", "freeform_data_deembed27fs.mat"))
    ap.add_argument("--prefixes", default=",".join(str(p) for p in range(50, 401, 25)),
                    help="window lengths in samples (default 50..400: 5 to 40 fs)")
    ap.add_argument("--tg_start", type=int, default=400)
    ap.add_argument("--tg_end", type=int, default=1200)
    ap.add_argument("--val_frac", type=float, default=0.1)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--input_file", default=os.path.join(ROOT, "dataset", "input_fs.txt"))
    ap.add_argument("--max_time", type=float, default=200.0, help="as make_freeform_dataset.py")
    ap.add_argument("--taper_ratio", type=float, default=0.2, help="as make_freeform_dataset.py")
    ap.add_argument("--out_json", default=None)
    ap.add_argument("--out_png", default=None)
    args = ap.parse_args()

    stem = os.path.splitext(os.path.basename(args.mat))[0]
    out_json = args.out_json or os.path.join(ROOT, "utils", "results", "freeform", f"window_sweep_{stem}.json")
    out_png = args.out_png or os.path.join(ROOT, "docs", "figs", f"window_sweep_{stem}.png")
    prefixes = [int(p) for p in args.prefixes.split(",")]
    assert max(prefixes) <= args.tg_start, "every window must end before the fixed target starts"

    d = sio.loadmat(args.mat, variable_names=["train", "test", "t", "deembed_fs"])
    t = np.asarray(d["t"], dtype=np.float64).ravel()
    deembed_fs = float(np.asarray(d["deembed_fs"]).ravel()[0]) if "deembed_fs" in d else 0.0
    tr = np.asarray(d["train"], dtype=np.float32)[:, :, :args.tg_end] * SCALE   # [N, 3, tg_end]
    te = np.asarray(d["test"], dtype=np.float32) * SCALE                         # [N, 3, T], whole traces
    del d
    n_time, dt = te.shape[-1], float(t[1] - t[0])
    assert args.tg_end <= n_time

    rng = np.random.default_rng(args.seed)          # the split of prefix_sweep_ols.py
    perm = rng.permutation(tr.shape[0])
    n_val = int(args.val_frac * len(perm))
    val, trn = tr[perm[:n_val]], tr[perm[n_val:]]
    del tr

    # Fixed target: what predicting zero scores on the test traces.
    Yte = te[:, :, args.tg_start:args.tg_end].astype(np.float64)
    zero_mse_te = float((Yte ** 2).mean())

    # The pulse exactly as the generator builds it, and the untapered part of the band.
    t_in, x_in = gen.read_time_data(args.input_file, max_time=args.max_time)
    t_grid = np.linspace(t_in[0], t_in[-1], n_time)
    assert np.allclose(t_grid, t), "the pulse grid differs from the dataset's time axis"
    X = np.fft.rfft(np.interp(t_grid, t_in, x_in))
    f_thz = np.fft.rfftfreq(n_time, d=dt * 1e-15) / 1e12
    f61 = C0 / (np.linspace(600.0, 1200.0, 61) * 1e-9) / 1e12
    taper = gen.cosine_taper_band(f_thz, f61.min(), f61.max(), taper_ratio=args.taper_ratio)
    flat = taper >= 1.0 - 1e-12
    w = 1.0 / np.abs(X[flat]) ** 2                  # error in S(f) = error in FFT(y) / X(f)
    Ftrue = np.fft.rfft(te.astype(np.float64), axis=-1)[:, :, flat]
    s_den = float((np.abs(Ftrue) ** 2 * w).sum())

    def s_nmse(traces):
        F = np.fft.rfft(traces, axis=-1)[:, :, flat]
        return float((np.abs(F - Ftrue) ** 2 * w).sum()) / s_den

    # Recorded history: the window, plus the wrapped-around start of the original trace.
    k_wrap = int(round(deembed_fs / dt)) if deembed_fs else 0
    assert args.tg_end <= n_time - k_wrap
    energy = (te.astype(np.float64) ** 2).sum(axis=(0, 1))
    wrapped_frac = float(energy[n_time - k_wrap:].sum() / energy.sum()) if k_wrap else 0.0
    base_seen = np.zeros(n_time, dtype=bool)
    if k_wrap:
        base_seen[n_time - k_wrap:] = True
    # Floor of the completion: everything right up to tg_end, nothing after it.
    floor = te.astype(np.float64) * base_seen
    floor[:, :, :args.tg_end] = te[:, :, :args.tg_end]
    s_floor = s_nmse(floor)
    del floor

    # The pulse's own duration in this time base, for the figure: 0.5 % to 99.5 % of its energy.
    xe = np.cumsum(np.interp(t_grid, t_in, x_in) ** 2)
    xe /= xe[-1]
    pulse_on = [float(t_grid[np.searchsorted(xe, 0.005)] - t_grid[0]),
                float(t_grid[np.searchsorted(xe, 0.995)] - t_grid[0])]

    rows = []
    for p in prefixes:
        m_va, lam, coefs = fit_pooled(trn, val, (0, p), (args.tg_start, args.tg_end))
        mse = float(((predict(coefs, te, (0, p)) - Yte) ** 2).mean())
        _, lam_c, coefs_c = fit_pooled(trn, val, (0, p), (p, args.tg_end))
        seen = base_seen.copy()
        seen[:p] = True
        recorded = te.astype(np.float64) * seen
        s_trunc = s_nmse(recorded)
        recorded[:, :, p:args.tg_end] = predict(coefs_c, te, (0, p))
        s_ols = s_nmse(recorded)
        del recorded
        rows.append(dict(prefix=p, window_fs=p * dt, sim_time_fs=p * dt + deembed_fs,
                         lam_rel=lam, val_mse=m_va, test_mse=mse, test_r2=1.0 - mse / zero_mse_te,
                         lam_rel_completion=lam_c, s_nmse_truncation=s_trunc, s_nmse_ols=s_ols,
                         recorded_energy_frac=float(energy[seen].sum() / energy.sum())))
        print(f"window {p:4d} ({p * dt:5.1f} fs; run {p * dt + deembed_fs:5.1f} fs)  lam={lam:.0e}  "
              f"target R2={1 - mse / zero_mse_te:6.3f}  S(f) NMSE: truncation={s_trunc:.4f}  "
              f"OLS completion={s_ols:.4f}", flush=True)

    res = dict(mat=os.path.basename(args.mat), deembed_fs=deembed_fs, dt_fs=dt,
               target=[args.tg_start, args.tg_end], target_fs=[args.tg_start * dt, args.tg_end * dt],
               zero_mse_test=zero_mse_te, n_train=int(trn.shape[0]), n_val=int(val.shape[0]),
               n_test=int(te.shape[0]),
               flat_band_thz=[float(f_thz[flat].min()), float(f_thz[flat].max())], n_flat_bins=int(flat.sum()),
               wrapped_samples=k_wrap, wrapped_energy_frac=wrapped_frac, s_nmse_floor=s_floor,
               pulse_on_fs=pulse_on, rows=rows)
    os.makedirs(os.path.dirname(os.path.abspath(out_json)), exist_ok=True)
    with open(out_json, "w") as f:
        json.dump(res, f, indent=2)
    print(f"de-embedded by {deembed_fs:g} fs; {100 * wrapped_frac:.2f}% of the energy sits in the "
          f"wrapped first {k_wrap} samples; completion floor S(f) NMSE {s_floor:.2e}; wrote {out_json}")

    fig = plot_sweep(res)
    os.makedirs(os.path.dirname(os.path.abspath(out_png)), exist_ok=True)
    fig.savefig(out_png, dpi=200, bbox_inches="tight")
    print(f"wrote {out_png}")


def plot_sweep(res):
    """Two panels on one window axis: (a) OLS R^2 on the fixed target, (b) S(f) error of
    truncation and of OLS completion. Returns the figure."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    focal, other, pulse_grey = "#1f5fa8", "#8c8c8c", "#e6e6e6"
    d = res["deembed_fs"]
    w = [r["window_fs"] for r in res["rows"]]
    rc = {"font.size": 10, "axes.titlesize": 10, "axes.labelsize": 10, "legend.fontsize": 9,
          "xtick.labelsize": 8, "ytick.labelsize": 8, "axes.spines.top": False,
          "axes.spines.right": False, "xtick.direction": "out", "ytick.direction": "out",
          "legend.frameon": False, "axes.titlelocation": "left"}
    with plt.rc_context(rc):
        fig, (a0, a1) = plt.subplots(2, 1, figsize=(7.2, 5.8), sharex=True,
                                     gridspec_kw=dict(hspace=0.45))
        lo, hi = res["target_fs"]
        for ax in (a0, a1):
            ax.axvspan(*res["pulse_on_fs"], color=pulse_grey, zorder=0, lw=0)

        r2 = [r["test_r2"] for r in res["rows"]]
        a0.plot(w, r2, "o-", color=focal, lw=1.8, ms=4.5)
        a0.annotate(f"{r2[-1]:.2f}", (w[-1], r2[-1]), textcoords="offset points", xytext=(-4, 7),
                    ha="right", fontsize=9, color=focal)
        a0.text(np.mean(res["pulse_on_fs"]), 0.97, "pulse on", ha="center", va="top", fontsize=9,
                color="#555555")
        a0.set_ylim(-0.03, 1.0)
        a0.set_ylabel(f"$R^2$, linear prediction\nof {lo:.0f}–{hi:.0f} fs")
        a0.set_title("Linear (ridge) prediction of a fixed later window, by window length")
        if d:
            top = a0.secondary_xaxis("top", functions=(lambda x: x + d, lambda x: x - d))
            top.set_xlabel(f"simulation time with the port where it is (fs, window + {d:g} fs)")
            top.tick_params(labelsize=8, direction="out")

        a1.semilogy(w, [r["s_nmse_truncation"] for r in res["rows"]], "s-", color=other, lw=1.6, ms=4,
                    label="plain truncation (FFT of the recorded trace)")
        a1.semilogy(w, [r["s_nmse_ols"] for r in res["rows"]], "o-", color=focal, lw=1.8, ms=4.5,
                    label="linear completion, then FFT")
        a1.set_ylabel("$S(f)$ error (NMSE,\nuntapered band)")
        a1.set_title("Spectrum recovered after stopping at the window")
        a1.legend(loc="upper right")
        a1.text(0.01, 0.04, "↓ lower = better", transform=a1.transAxes, fontsize=9, color="#555555")
        a1.set_xlabel("window, measured from the pattern top (fs)" if d else "window length (fs)")
        for ax in (a0, a1):
            ax.margins(x=0.03)
        a0.text(-0.11, 1.08, "a", transform=a0.transAxes, fontsize=11, fontweight="bold")
        a1.text(-0.11, 1.08, "b", transform=a1.transAxes, fontsize=11, fontweight="bold")
    return fig


if __name__ == "__main__":
    main()
