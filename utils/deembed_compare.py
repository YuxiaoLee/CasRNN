#!/usr/bin/env python3
"""Freeform: de-embedding shifts compared at equal total simulation time.

A simulation stopped at total time T has recorded the original trace on [0, T). In a file
de-embedded by tau (make_freeform_dataset.py --deembed_fs tau; tau = 0 is the reference
file) that record is the window x[0:p], p = round((T - tau) / dt), plus the first tau of
the original trace, which wraps to the end of the de-embedded trace. As in window_sweep.py,
the regression sees x[0:p] alone, and the spectrum keeps the wrapped part as recorded
history. For each T and each file this reports:

* OLS R^2 on one fixed physical target, original time [t0, t1) (default 67-147 fs, which is
  [400:1200] of the 27 fs file), with the per-channel ridge and lambda choice of
  window_sweep.py;
* S(f) NMSE over the untapered band after plain truncation and after OLS completion up to
  t1, with the error measure of window_sweep.py.

Usage (from the repo root, after building the de-embedded files):
    python dataset_process/make_freeform_dataset.py --deembed_fs 20
    python utils/deembed_compare.py
Outputs: utils/results/freeform/deembed_compare.json and deembed_compare.md
"""

import argparse
import importlib.util
import json
import os

import numpy as np
import scipy.io as sio

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
SCALE = 10.0


def _load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# The fits, the split and the S(f) measure are window_sweep.py's (which uses the report's ridge code).
ws = _load(os.path.join(ROOT, "utils", "window_sweep.py"), "window_sweep")


def evaluate(mat, sim_times, t0_fs, t1_fs, args):
    d = sio.loadmat(mat, variable_names=["train", "test", "t", "deembed_fs"])
    t = np.asarray(d["t"], dtype=np.float64).ravel()
    tau = float(np.asarray(d["deembed_fs"]).ravel()[0]) if "deembed_fs" in d else 0.0
    dt = float(t[1] - t[0])
    tg = (int(round((t0_fs - tau) / dt)), int(round((t1_fs - tau) / dt)))
    tr = np.asarray(d["train"], dtype=np.float32)[:, :, :tg[1]] * ws.SCALE
    te = np.asarray(d["test"], dtype=np.float32) * ws.SCALE
    del d
    n_time = te.shape[-1]

    rng = np.random.default_rng(args.seed)          # the split of prefix_sweep_ols.py
    perm = rng.permutation(tr.shape[0])
    n_val = int(args.val_frac * len(perm))
    val, trn = tr[perm[:n_val]], tr[perm[n_val:]]
    del tr
    Yte = te[:, :, tg[0]:tg[1]].astype(np.float64)
    zero_mse = float((Yte ** 2).mean())

    # S(f) error exactly as window_sweep.py measures it
    t_in, x_in = ws.gen.read_time_data(args.input_file, max_time=args.max_time)
    t_grid = np.linspace(t_in[0], t_in[-1], n_time)
    assert np.allclose(t_grid, t), "the pulse grid differs from the dataset's time axis"
    X = np.fft.rfft(np.interp(t_grid, t_in, x_in))
    f_thz = np.fft.rfftfreq(n_time, d=dt * 1e-15) / 1e12
    f61 = ws.C0 / (np.linspace(600.0, 1200.0, 61) * 1e-9) / 1e12
    flat = ws.gen.cosine_taper_band(f_thz, f61.min(), f61.max(), taper_ratio=args.taper_ratio) >= 1.0 - 1e-12
    w = 1.0 / np.abs(X[flat]) ** 2
    te64 = te.astype(np.float64)
    Ftrue = np.fft.rfft(te64, axis=-1)[:, :, flat]
    s_den = float((np.abs(Ftrue) ** 2 * w).sum())

    def s_nmse(traces):
        F = np.fft.rfft(traces, axis=-1)[:, :, flat]
        return float((np.abs(F - Ftrue) ** 2 * w).sum()) / s_den

    k_wrap = int(round(tau / dt)) if tau else 0
    assert tg[1] <= n_time - k_wrap
    energy = (te64 ** 2).sum(axis=(0, 1))
    base_seen = np.zeros(n_time, dtype=bool)
    if k_wrap:
        base_seen[n_time - k_wrap:] = True

    rows = []
    for T in sim_times:
        p = int(round((T - tau) / dt))
        assert 0 < p <= tg[0], f"window {p} must end before the target starts ({tg[0]})"
        _, lam, coefs = ws.fit_pooled(trn, val, (0, p), tg)
        mse = float(((ws.predict(coefs, te, (0, p)) - Yte) ** 2).mean())
        _, lam_c, coefs_c = ws.fit_pooled(trn, val, (0, p), (p, tg[1]))
        seen = base_seen.copy()
        seen[:p] = True
        recorded = te64 * seen
        s_trunc = s_nmse(recorded)
        recorded[:, :, p:tg[1]] = ws.predict(coefs_c, te, (0, p))
        s_ols = s_nmse(recorded)
        del recorded
        rows.append(dict(sim_time_fs=T, window=p, window_fs=p * dt, lam_rel=lam, test_r2=1.0 - mse / zero_mse,
                         lam_rel_completion=lam_c, s_nmse_truncation=s_trunc, s_nmse_ols=s_ols,
                         input_energy_frac=float(energy[:p].sum() / energy.sum())))
        print(f"tau {tau:4.1f} fs  T {T:5.1f} fs  window {p:4d} ({p * dt:5.1f} fs)  lam={lam:.0e}  "
              f"R2={rows[-1]['test_r2']:6.3f}  S(f) NMSE: truncation={s_trunc:.4f}  OLS completion={s_ols:.4f}",
              flush=True)
    return dict(mat=os.path.basename(mat), deembed_fs=tau, dt_fs=dt, target=list(tg), zero_mse_test=zero_mse,
                wrapped_samples=k_wrap,
                wrapped_energy_frac=float(energy[n_time - k_wrap:].sum() / energy.sum()) if k_wrap else 0.0,
                rows=rows)


def table(results, t0_fs, t1_fs):
    """Markdown: one row per total simulation time, one column group per file."""
    taus = [f"{r['deembed_fs']:g} fs" for r in results]
    lines = [f"Fixed target: original {t0_fs:g}-{t1_fs:g} fs. Windows are measured from the de-embedded zero; "
             "total simulation time = window + shift.", "",
             "| Total sim time (fs) | Window (fs): " + " / ".join(taus) + " | R²: " + " / ".join(taus)
             + " | S(f) NMSE, OLS completion: " + " / ".join(taus) + " | S(f) NMSE, truncation |",
             "|---|---|---|---|---|"]
    for i, T in enumerate(r["sim_time_fs"] for r in results[0]["rows"]):
        rs = [res["rows"][i] for res in results]
        lines.append(f"| {T:g} | " + " / ".join(f"{r['window_fs']:.1f}" for r in rs)
                     + " | " + " / ".join(f"{r['test_r2']:.3f}" for r in rs)
                     + " | " + " / ".join(f"{r['s_nmse_ols']:.4f}" for r in rs)
                     + f" | {np.mean([r['s_nmse_truncation'] for r in rs]):.4f} |")
    spread = max(np.ptp([res["rows"][i]["s_nmse_truncation"] for res in results]) for i in range(len(results[0]["rows"])))
    wraps = ", ".join(f"{r['deembed_fs']:g} fs: {100 * r['wrapped_energy_frac']:.2f}%" for r in results)
    lines += ["", f"Truncation keeps the same recorded trace in every file, so one column (the mean) is shown; the "
              f"files differ by at most {spread:.1e} (window ends rounded to a sample, shifted files resampled).",
              f"Energy in the wrapped start of the trace (recorded, but not a regression input): {wraps}."]
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mats", default=",".join(os.path.join(ROOT, "dataset", f) for f in
                    ("freeform_data.mat", "freeform_data_deembed20fs.mat", "freeform_data_deembed27fs.mat")))
    ap.add_argument("--sim_times", default="35,40,45,50,55,60,67", help="total simulation times, fs")
    ap.add_argument("--target_fs", default="67,147", help="fixed target, original time t0,t1 in fs")
    ap.add_argument("--val_frac", type=float, default=0.1)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--input_file", default=os.path.join(ROOT, "dataset", "input_fs.txt"))
    ap.add_argument("--max_time", type=float, default=200.0)
    ap.add_argument("--taper_ratio", type=float, default=0.2)
    ap.add_argument("--out", default=os.path.join(ROOT, "utils", "results", "freeform", "deembed_compare"))
    args = ap.parse_args()

    sim_times = [float(s) for s in args.sim_times.split(",")]
    t0_fs, t1_fs = (float(s) for s in args.target_fs.split(","))
    results = [evaluate(m, sim_times, t0_fs, t1_fs, args) for m in args.mats.split(",")]
    md = table(results, t0_fs, t1_fs)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out + ".json", "w") as f:
        json.dump(dict(target_fs=[t0_fs, t1_fs], sim_times_fs=sim_times, files=results), f, indent=2)
    with open(args.out + ".md", "w") as f:
        f.write(md + "\n")
    print(md)
    print(f"wrote {args.out}.json and {args.out}.md")


if __name__ == "__main__":
    main()
