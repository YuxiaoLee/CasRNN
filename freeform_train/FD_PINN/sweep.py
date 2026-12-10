"""
FD-PINN window sweep, on the windows and S(f) error of utils/window_sweep.py, so the PINN sits next
to the ridge and truncation baselines on the same test traces.

For each window y[0:p] it trains the PINN with train.py's settings (pole head and the no-pole
ablation by default) and scores it as window_sweep.py scores ridge: R^2 on the fixed target
y[tg_start:tg_end], and the S(f) error of the recorded trace completed up to tg_end. Next to it:
plain truncation, the report's ridge (from utils/results/freeform/window_sweep_<file>.json where
that has the window, else computed here with window_sweep.py's own functions) and the PINN's linear
start alone (whitened least squares, what every run is before training). The data are loaded once.
A run whose results file exists is skipped, so a job stopped by its time limit carries on where it
stopped when submitted again.

From the repo root:
    python freeform_train/FD_PINN/sweep.py --mat dataset/freeform_data_deembed20fs.mat   # windows 50..400
    python freeform_train/FD_PINN/sweep.py --mat dataset/freeform_data.mat --prefixes 400 # report benchmark
    python freeform_train/FD_PINN/sweep.py --mat dataset/freeform_data_deembed20fs.mat --collect  # tables only

Writes results/<file>_p<p>_<head>.json and logs/ (one per run, as train.py), results/sweep_<file>.json
and .md, and, for more than one window, docs/figs/fd_pinn_sweep_<file>.png.
"""
import argparse
import importlib.util
import json
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))


def _load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


fd = _load(os.path.join(HERE, "train.py"), "fd_pinn_train")
ws = _load(os.path.join(ROOT, "utils", "window_sweep.py"), "window_sweep")
HEAD_LABEL = {"poles": "FD-PINN, poles", "free": "FD-PINN, no poles"}


def build_parser():
    ap = fd.build_parser()
    ap.description = __doc__
    ap.add_argument("--prefixes", default=",".join(str(p) for p in range(50, 401, 25)),
                    help="windows in samples (default: window_sweep.py's, 50..400)")
    ap.add_argument("--heads", default="poles,free")
    ap.add_argument("--collect", action="store_true", help="no training: tables and figure from saved results")
    ap.add_argument("--rerun", action="store_true", help="train again where a results file exists")
    ap.add_argument("--keep_ckpt", action="store_true", help="save each run's checkpoint")
    return ap


def saved_ridge(args, stem):
    """The report's ridge rows already computed for this file and target: window_sweep.py's JSON,
    then this folder's results/ridge_<file>.json. Returns {p: row} with window_sweep.py's keys."""
    rows = {}
    for path in (os.path.join(ROOT, "utils", "results", "freeform", f"window_sweep_{stem}.json"),
                 os.path.join(args.out_dir, "results", f"ridge_{stem}.json")):
        if os.path.exists(path):
            j = json.load(open(path))
            if j["target"] == [args.tg_start, args.tg_end]:
                for r in j["rows"]:
                    rows.setdefault(r["prefix"], dict(r, source=shown(path)))
    return rows


def compute_ridge(args, stem, windows, data, spectral):
    """The report's ridge at the given windows, exactly as utils/window_sweep.py computes it (its
    functions, split and S(f) error), added to results/ridge_<file>.json."""
    print(f"[ridge] the report's ridge for windows {windows} (utils/window_sweep.py functions)", flush=True)
    perm = np.random.default_rng(args.seed).permutation(data["tr"].shape[0])   # window_sweep.py's split
    n_val = int(args.val_frac * len(perm))
    val, trn = data["tr"][perm[:n_val]], data["tr"][perm[n_val:]]
    te = data["te"]
    Yte = te[:, :, args.tg_start:args.tg_end].astype(np.float64)
    zero = float((Yte ** 2).mean())
    path = os.path.join(args.out_dir, "results", f"ridge_{stem}.json")
    saved = json.load(open(path)) if os.path.exists(path) else {}
    rows = saved["rows"] if saved.get("target") == [args.tg_start, args.tg_end] else []
    for p in windows:
        m_va, lam, coefs = ws.fit_pooled(trn, val, (0, p), (args.tg_start, args.tg_end))
        mse = float(((ws.predict(coefs, te, (0, p)) - Yte) ** 2).mean())
        _, lam_c, coefs_c = ws.fit_pooled(trn, val, (0, p), (p, args.tg_end))
        rec = spectral.recorded(p)
        s_trunc = spectral(rec)
        rec[:, :, p:args.tg_end] = ws.predict(coefs_c, te, (0, p))
        s_ols = spectral(rec)
        del rec
        rows.append(dict(prefix=p, lam_rel=lam, val_mse=m_va, test_mse=mse, test_r2=1.0 - mse / zero,
                         lam_rel_completion=lam_c, s_nmse_truncation=s_trunc, s_nmse_ols=s_ols))
        print(f"[ridge] window {p}: lambda {lam:.0e}  R2 {rows[-1]['test_r2']:.4f}  S(f) NMSE truncation "
              f"{s_trunc:.4f}  completion {s_ols:.4f}", flush=True)
    with open(path, "w") as f:
        json.dump(dict(mat=os.path.basename(args.mat), target=[args.tg_start, args.tg_end],
                       rows=sorted(rows, key=lambda r: r["prefix"])), f, indent=2)


def table(args, stem, prefixes, heads, runs, ridge):
    """Markdown tables and the summary dict."""
    any_run = next(iter(runs.values()), None)
    if any_run is None:
        return "", {}
    dt, d = any_run["window_fs"] / any_run["prefix"], any_run["deembed_fs"]
    T0, T = args.tg_start, args.tg_end
    fmt = lambda v, n: "–" if v is None else f"{v:.{n}f}"
    lin = {p: next((runs[(p, h)]["linear_start"] for h in heads if (p, h) in runs
                    and runs[(p, h)].get("linear_start")), None) for p in prefixes}
    rows = []
    for p in prefixes:
        rr, ls = ridge.get(p), lin[p]
        row = dict(prefix=p, window_fs=p * dt, sim_time_fs=p * dt + d,
                   ridge_r2=rr and rr["test_r2"], ridge_lam_rel=rr and rr["lam_rel"],
                   s_truncation=rr and rr["s_nmse_truncation"], s_ridge=rr and rr["s_nmse_ols"],
                   linear_r2=ls and ls["test"]["r2"], s_linear=ls and ls["s_nmse_completion"])
        for h in heads:
            r = runs.get((p, h))
            row[f"{h}_r2"] = r and r["test"]["r2"]
            row[f"{h}_s"] = r and r["spectral"]["s_nmse_completion"]
            row[f"{h}_s_model"] = r and r["spectral"]["s_nmse_model"]
            row[f"{h}_best_epoch"] = r and r["best_epoch"]
            row[f"{h}_tau_fs"] = r and r["tau_port_fs"]
            if r and row["s_truncation"] is None:
                row["s_truncation"] = r["spectral"]["s_nmse_truncation"]
            if r and rr and abs(r["spectral"]["s_nmse_truncation"] - rr["s_nmse_truncation"]) > 1e-9 * rr["s_nmse_truncation"]:
                print(f"[check] window {p}: truncation {r['spectral']['s_nmse_truncation']:.6g} here, "
                      f"{rr['s_nmse_truncation']:.6g} in {rr['source']}: not the same test traces or metric", flush=True)
        rows.append(row)

    band = any_run["spectral"]["flat_band_thz"]
    shift = f", de-embedded by {d:g} fs (simulation time = window + {d:g} fs)" if d else ""
    hs = [HEAD_LABEL.get(h, h) for h in heads]
    head = lambda cols: ["| Window (fs) | Simulation (fs) | " + " | ".join(cols) + " |",
                         "|---|---|" + "---|" * len(cols)]
    out = [f"### {os.path.basename(args.mat)}{shift}", "",
           f"{any_run.get('n_test', 'All')} test traces. Ridge = the report's per-channel ridge, as "
           "utils/window_sweep.py fits it; linear start = the PINN before training (whitened least squares).", "",
           f"R² = 1 − MSE / MSE(predict zero) on the fixed target y[{T0}:{T}] ({T0 * dt:.0f}–{T * dt:.0f} fs):", ""]
    out += head(["Ridge", "Linear start"] + hs)
    for r in rows:
        out.append(f"| {r['window_fs']:.1f} | {r['sim_time_fs']:.1f} | {fmt(r['ridge_r2'], 3)} | {fmt(r['linear_r2'], 3)} | "
                   + " | ".join(fmt(r[f'{h}_r2'], 3) for h in heads) + " |")
    out += ["", f"S(f) NMSE over the untapered band ({band[0]:.0f}–{band[1]:.0f} THz), stopping at the window: plain "
            f"truncation, or the recorded trace completed up to y[{T}] by each model:", ""]
    out += head(["Truncation", "Ridge", "Linear start"] + hs)
    for r in rows:
        out.append(f"| {r['window_fs']:.1f} | {r['sim_time_fs']:.1f} | {fmt(r['s_truncation'], 4)} | {fmt(r['s_ridge'], 4)} | "
                   f"{fmt(r['s_linear'], 4)} | " + " | ".join(fmt(r[f'{h}_s'], 4) for h in heads) + " |")
    out.append("")
    summary = dict(mat=os.path.basename(args.mat), deembed_fs=d, dt_fs=dt, target=[T0, T],
                   target_fs=[T0 * dt, T * dt], flat_band_thz=band, heads=heads, rows=rows)
    return "\n".join(out), summary


def plot(summary, heads):
    """(a) R^2 on the fixed target and (b) S(f) error after completion, against the window, in the
    style of utils/window_sweep.py's figure. Returns the figure."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rows, d = summary["rows"], summary["deembed_fs"]
    w = np.array([r["window_fs"] for r in rows])
    col = {"poles": "#1f5fa8", "free": "#d9822b"}
    grey, light = "#8c8c8c", "#c4c4c4"
    rc = {"font.size": 10, "axes.titlesize": 10, "axes.labelsize": 10, "legend.fontsize": 9,
          "xtick.labelsize": 8, "ytick.labelsize": 8, "axes.spines.top": False,
          "axes.spines.right": False, "xtick.direction": "out", "ytick.direction": "out",
          "legend.frameon": False, "axes.titlelocation": "left"}
    val = lambda k: np.array([np.nan if r[k] is None else r[k] for r in rows], dtype=float)
    with plt.rc_context(rc):
        fig, (a0, a1) = plt.subplots(2, 1, figsize=(7.2, 6.2), sharex=True, gridspec_kw=dict(hspace=0.45))
        lo, hi = summary["target_fs"]
        a0.plot(w, val("ridge_r2"), "s-", color=grey, lw=1.4, ms=3.5, label="ridge (report)")
        a0.plot(w, val("linear_r2"), "--", color=grey, lw=1.2, label="linear start (whitened least squares)")
        for h in heads:
            a0.plot(w, val(f"{h}_r2"), "o-", color=col.get(h, "k"), lw=1.8, ms=4, label=HEAD_LABEL.get(h, h))
        r2_all = np.concatenate([val(k) for k in ["ridge_r2", "linear_r2"] + [f"{h}_r2" for h in heads]])
        a0.set_ylim(min(-0.03, np.nanmin(r2_all) - 0.03), 1.0)
        a0.set_ylabel(f"$R^2$, prediction\nof {lo:.0f}–{hi:.0f} fs")
        a0.set_title("Prediction of a fixed later window, by window length")
        a0.legend(loc="upper left")
        if d:
            top = a0.secondary_xaxis("top", functions=(lambda x: x + d, lambda x: x - d))
            top.set_xlabel(f"simulation time with the port where it is (fs, window + {d:g} fs)")
            top.tick_params(labelsize=8, direction="out")

        a1.semilogy(w, val("s_truncation"), "s-", color=light, lw=1.4, ms=3.5, label="plain truncation")
        a1.semilogy(w, val("s_ridge"), "s-", color=grey, lw=1.4, ms=3.5, label="ridge completion")
        for h in heads:
            a1.semilogy(w, val(f"{h}_s"), "o-", color=col.get(h, "k"), lw=1.8, ms=4,
                        label=f"{HEAD_LABEL.get(h, h)} completion")
        a1.set_ylabel("$S(f)$ error (NMSE,\nuntapered band)")
        a1.set_title("Spectrum recovered after stopping at the window")
        a1.legend(loc="lower left")
        a1.text(0.99, 0.96, "↓ lower = better", transform=a1.transAxes, ha="right", va="top", fontsize=9,
                color="#555555")
        a1.set_xlabel("window, measured from the pattern top (fs)" if d else "window length (fs)")
        for ax in (a0, a1):
            ax.margins(x=0.03)
        a0.text(-0.11, 1.08, "a", transform=a0.transAxes, fontsize=11, fontweight="bold")
        a1.text(-0.11, 1.08, "b", transform=a1.transAxes, fontsize=11, fontweight="bold")
    return fig


def shown(path):
    """A path as the user would type it: relative to the repo root when inside it."""
    path = os.path.abspath(path)
    return os.path.relpath(path, ROOT) if path.startswith(ROOT + os.sep) else path


def main():
    args = build_parser().parse_args()
    stem = os.path.splitext(os.path.basename(args.mat))[0]
    prefixes = [int(p) for p in args.prefixes.split(",")]
    heads = [h for h in args.heads.split(",") if h]
    assert max(prefixes) <= args.tg_start, "every window must end before the fixed target starts"
    os.makedirs(os.path.join(args.out_dir, "results"), exist_ok=True)
    tag = lambda p, h: f"{stem}_p{p}_{h}"
    path = lambda p, h: os.path.join(args.out_dir, "results", tag(p, h) + ".json")

    data = spectral = None
    todo = [] if args.collect else [(p, h) for p in prefixes for h in heads if args.rerun or not os.path.exists(path(p, h))]
    no_ridge = [] if args.collect else [p for p in prefixes if p not in saved_ridge(args, stem)]
    print(f"[sweep] {stem}: {len(prefixes)} windows x {len(heads)} heads, {len(todo)} runs to do", flush=True)
    if todo or no_ridge:
        data = fd.load_data(args.mat, args.tg_end)
        deembed = data["deembed"] if args.deembed_fs is None else args.deembed_fs
        spectral = fd.SpectralError(data["te"], data["t"], deembed, args.input_file, args.max_time, args.taper_ratio)
    if no_ridge:
        compute_ridge(args, stem, no_ridge, data, spectral)
    for i, (p, h) in enumerate(todo):
        print(f"\n[sweep] run {i + 1}/{len(todo)}: window {p}, head {h}", flush=True)
        a = argparse.Namespace(**vars(args))
        a.prefix, a.head, a.tag, a.no_ckpt = p, h, tag(p, h), args.no_ckpt or not args.keep_ckpt
        fd.run(a, data, spectral)

    ridge = saved_ridge(args, stem)
    runs = {(p, h): json.load(open(path(p, h))) for p in prefixes for h in heads if os.path.exists(path(p, h))}
    text, summary = table(args, stem, prefixes, heads, runs, ridge)
    if not summary:
        print("[sweep] no results yet")
        return
    print("\n" + text)
    base = os.path.join(args.out_dir, "results", f"sweep_{stem}")
    with open(base + ".md", "w") as f:
        f.write(text + "\n")
    with open(base + ".json", "w") as f:
        json.dump(summary, f, indent=2)
    print(f"[saved] {shown(base)}.md and .json")
    if len(prefixes) > 1:
        png = os.path.join(ROOT, "docs", "figs", f"fd_pinn_sweep_{stem}.png")
        os.makedirs(os.path.dirname(png), exist_ok=True)
        plot(summary, heads).savefig(png, dpi=200, bbox_inches="tight")
        print(f"[saved] {shown(png)}")


if __name__ == "__main__":
    main()
