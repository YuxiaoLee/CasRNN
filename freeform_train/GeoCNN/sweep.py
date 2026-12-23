"""
Geometry and window together, on the windows and S(f) error of utils/window_sweep.py.

Two ways to use the geometry CNN's spectra (train.py) with the observed window y[0:p], both scored as
utils/window_sweep.py scores ridge and the FD-PINN scores itself: R^2 = 1 - MSE / MSE(predict zero) on
the fixed target y[tg_start:tg_end], and the S(f) error of the recorded trace completed up to tg_end.

* FD-PINN + geometry (fusion.py): the FD-PINN whose correction also sees the CNN's spectrum, trained
  at each window like the FD-PINN sweep. At the windows in --nogeo_prefixes, the FD-PINN without geometry
  is trained too, with the same training seed: the seed-matched comparison for error bars. A run saved
  with the same arguments is reused, so a job stopped by its time limit carries on when submitted again;
  one saved with other arguments stops the sweep (--rerun trains it again).
* Gaussian fusion (model/GeoCNN.py): the CNN's spectrum as a Gaussian prior, its error covariance from
  the residuals of the fitting structures' single-CNN predictions (the kind the test structures get), updated with the window through the exact operator.
  The covariance shrinkage and the noise level are picked per window on the validation set. With the
  population's mean and covariance instead (no geometry), the same update is the best linear predictor
  from the window: a check on the machinery, printed and saved but not tabulated.

Next to them: plain truncation, the report's ridge (utils/window_sweep.py's functions, from saved
results where they exist), the FD-PINN from freeform_train/FD_PINN/results/sweep_<file>.json if it was
run, and the geometry alone (no simulation). The test set is used only for the scores.

From the repo root, after train.py:
    python freeform_train/GeoCNN/sweep.py                                                  # 20 fs file, windows 50..400
    python freeform_train/GeoCNN/sweep.py --mat dataset/freeform_data.mat --prefixes 400   # report benchmark
    python freeform_train/GeoCNN/sweep.py --collect                                        # tables only

Writes results/<file>_p<p>_<geo|nogeo>_s<seed>.json and logs/ (one per trained run),
results/sweep_<file>_s<seed>.json and .md and, for more than one window, docs/figs/geo_cnn_sweep_<file>_s<seed>.png.
seeds.py combines the sweeps of several training seeds.
"""
import argparse
import importlib.util
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
FD_DIR = os.path.join(ROOT, "freeform_train", "FD_PINN")
sys.path.insert(0, ROOT)
from model.GeoCNN import (GaussianFusion, choose_fusion, frame_factor, frame_rotation, real_matrix,  # noqa: E402
                          to_real, valid_bins)
from model.operators import build_operator  # noqa: E402


def _load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


fd = _load(os.path.join(FD_DIR, "train.py"), "fd_pinn_train")
fds = _load(os.path.join(FD_DIR, "sweep.py"), "fd_pinn_sweep")
geo = _load(os.path.join(HERE, "train.py"), "geo_cnn_train")
fus = _load(os.path.join(HERE, "fusion.py"), "geo_cnn_fusion")

LABEL = dict(ridge="ridge (report)", pinn="FD-PINN, poles", free="FD-PINN, no poles", nogeo="FD-PINN, no poles, this seed",
             learned="FD-PINN + geometry",
             gauss="Gaussian fusion", pop="population prior")


def build_parser():
    ap = fus.build_parser()
    ap.description = __doc__
    ap.add_argument("--prefixes", default=",".join(str(p) for p in range(50, 401, 25)),
                    help="windows in samples (default: window_sweep.py's, 50..400)")
    ap.add_argument("--sigma_grid", default=",".join(f"1e{k}" for k in range(-16, 1)),
                    help="Gaussian fusion: noise variances to pick from, relative to the mean diagonal of B^T B")
    ap.add_argument("--shrink_grid", default="0,0.1,0.25,0.5,0.8",
                    help="Gaussian fusion: shrinkages of the prior covariance toward its diagonal to pick from")
    ap.add_argument("--nogeo_prefixes", default="",
                    help="windows at which to also train the FD-PINN without geometry, with the same training seed")
    ap.add_argument("--no_learned", action="store_true", help="train nothing: the Gaussian fusion and saved runs only")
    ap.add_argument("--collect", action="store_true", help="no training: tables and figure from saved runs")
    ap.add_argument("--rerun", action="store_true", help="train FD-PINN + geometry again where a run is saved")
    ap.add_argument("--no_fig", action="store_true")
    return ap


def ridge_rows(args, stem, windows, data, spectral):
    """The report's ridge at each window: saved by window_sweep.py or the FD-PINN sweep where they have
    it, otherwise computed with their functions and saved to this folder's results/ridge_<file>.json."""
    a = argparse.Namespace(**vars(args))
    rows = {}
    for d in (FD_DIR, args.out_dir):
        a.out_dir = d
        for p, r in fds.saved_ridge(a, stem).items():
            rows.setdefault(p, r)
    missing = [p for p in windows if p not in rows]
    if missing:
        a.out_dir = args.out_dir
        fds.compute_ridge(a, stem, missing, data, spectral)
        rows.update({p: r for p, r in fds.saved_ridge(a, stem).items() if p in missing})
    return rows


def pinn_rows(stem, target):
    path = os.path.join(FD_DIR, "results", f"sweep_{stem}.json")
    if not os.path.exists(path):
        return {}
    j = json.load(open(path))
    return {r["prefix"]: r for r in j["rows"]} if j["target"] == list(target) else {}


def window_to_match(windows_fs, err, level):
    """The window (fs) at which a decreasing error curve reaches level, by interpolation in log error;
    None if it never does inside the swept windows."""
    e = np.log(np.asarray(err, float))
    w = np.asarray(windows_fs, float)
    for i in range(len(e)):
        if e[i] <= np.log(level):
            if i == 0:
                return float(w[0])
            return float(w[i - 1] + (w[i] - w[i - 1]) * (e[i - 1] - np.log(level)) / (e[i - 1] - e[i]))
    return None


def main():
    args = build_parser().parse_args()
    ts = args.seed if args.train_seed is None else args.train_seed
    op_tag = "" if args.operator == "generator" else f"_{args.operator}"
    stem = os.path.splitext(os.path.basename(args.mat))[0]
    prefixes = [int(p) for p in args.prefixes.split(",")]
    nogeo_prefixes = [int(p) for p in args.nogeo_prefixes.split(",") if p]
    T0, T = args.tg_start, args.tg_end
    assert max(prefixes + nogeo_prefixes) <= T0, "every window must end before the fixed target starts"
    grid = [float(g) for g in args.sigma_grid.split(",")]
    shrink_grid = [float(g) for g in args.shrink_grid.split(",")]
    os.makedirs(os.path.join(args.out_dir, "results"), exist_ok=True)

    data = fd.load_data(args.mat, T)                      # train up to T and whole test traces, x10
    tr, te, d = data["tr"], data["te"], data["deembed"]
    dt = float(data["t"][1] - data["t"][0])
    spectral = fd.SpectralError(te, data["t"], d, args.input_file, args.max_time, args.taper_ratio)
    Pz = np.load(args.pred)
    made_with = str(Pz["operator"]) if "operator" in Pz else "generator"
    if made_with != args.operator:
        raise ValueError(f"{args.pred} was made with the {made_with} operator, not {args.operator}")
    A, f_bins, _ = build_operator(args.operator, data["t"], args.input_file,
                                  band_k=Pz["band_k"] if "band_k" in Pz else None, max_time=args.max_time,
                                  taper_ratio=args.taper_ratio)
    valid = valid_bins(A)
    M = real_matrix(A, valid=valid)
    C = te.shape[1]
    assert np.allclose(Pz["f_bins"], f_bins) and np.array_equal(Pz["valid"], valid), "predictions are on other bins"
    vi, ti = geo.split(len(tr), args.val_frac, args.seed)
    if args.max_train:
        ti = ti[:args.max_train]
    if not (np.array_equal(Pz["val_idx"], vi) and np.array_equal(Pz["fit_idx"], ti)):
        raise ValueError(f"{args.pred} was made for other fitting or validation structures than this run's: check "
                         "--seed, --val_frac and --max_train against train.py's")
    pred_id = fus.pred_identity(Pz)
    if "train_seed" in Pz and int(Pz["train_seed"]) != ts:
        print(f"[note] the CNNs were trained with seed {int(Pz['train_seed'])}; the fusions use seed {ts}", flush=True)
    rot = frame_factor(f_bins[valid], float(Pz["frame_fs"]), d)
    vec = lambda S: to_real(S[:, :, valid].astype(complex) * rot).reshape(len(S), -1)
    mu_te, s_te = vec(Pz["S_pred_test"]), vec(Pz["S_true_test"])
    mu_va, s_va = vec(Pz["S_pred_train"][vi]), vec(Pz["S_true_train"][vi])
    y_va = tr[vi].astype(np.float64)
    for name, s, y in (("test", s_te, te), ("validation", s_va, y_va)):
        n = min(500, len(s))
        y_s = (s[:n].reshape(n * C, -1) @ M[:y.shape[-1]].T).reshape(n, C, -1)
        err = float(np.abs(y_s - y[:n]).max() / np.abs(y[:n]).max())
        if err > 1e-4:
            raise ValueError(f"{args.pred}'s {name} spectra do not reproduce {args.mat}'s traces (relative error "
                             f"{err:.1e}): another split, structure order or file")
    print(f"[data] {args.mat}: de-embedded by {d:g} fs; CNN spectra from {os.path.basename(args.pred)} "
          f"(trained on {Pz['mat']}, frame {float(Pz['frame_fs']):g} fs, {int(Pz['folds'])} cross-fitted CNNs, one per "
          f"structure); checked against this file's traces; training seed {ts}", flush=True)

    R = frame_rotation(f_bins[valid], float(Pz["frame_fs"]), d, C)
    bias, Sigma_res = R @ Pz["res_bias"], R @ Pz["res_cov"] @ R.T
    Sigma_pop, pop_mean = R @ Pz["pop_cov"] @ R.T, R @ Pz["pop_mean"]
    mu_va_b, mu_te_b = mu_va + bias, mu_te + bias
    pop = GaussianFusion(M, Sigma_pop)

    def traces_of(s, t0, t1):
        n = len(s)
        return (np.ascontiguousarray(s).reshape(n * C, -1) @ M[t0:t1].T).reshape(n, C, -1)

    Yte = te[:, :, T0:T].astype(np.float64)

    def score(s_post, p, model=True):
        """Test scores of spectra s_post [N, D] at window p: target metrics, the completion's S(f) error
        and, with model, the S(f) error of the spectra's own whole traces."""
        span = traces_of(s_post, p, T)
        out = dict(target=geo.trace_metrics(span[:, :, T0 - p:], Yte))
        rec = spectral.recorded(p)
        rec[:, :, p:T] = span
        out["s_nmse_completion"] = spectral(rec)
        del rec, span
        if model:
            out["s_nmse_model"] = spectral(traces_of(s_post, 0, te.shape[-1]))
        return out

    geo_only = score(mu_te_b, T0)
    geo_only.pop("s_nmse_completion")
    print(f"[geometry only] no simulation: target R2 {geo_only['target']['r2']:.4f}  block NMSE "
          + " ".join(f"{b:.3f}" for b in geo_only["target"]["block_nmse"])
          + f"  S(f) NMSE {geo_only['s_nmse_model']:.4f}", flush=True)

    feats = None

    def trained(p, no_geo):
        """A saved run with the same arguments, or a new one (None with --collect or --no_learned)."""
        nonlocal feats
        a = argparse.Namespace(**vars(args))
        a.prefix, a.head, a.no_geo = p, "free", no_geo
        a.tag = f"{stem}_p{p}_{'nogeo' if no_geo else 'geo'}{op_tag}_s{ts}"
        path = os.path.join(args.out_dir, "results", f"{a.tag}.json")
        key = fus.run_key(a, pred_id)
        if os.path.exists(path) and not args.rerun:
            res = json.load(open(path))
            saved = res.get("key") or {}
            diff = {k: (saved.get(k), key.get(k)) for k in sorted(set(saved) | set(key))
                    if saved.get(k) != key.get(k) and not geo.legacy_equal(k, saved, key)}
            if diff:
                raise RuntimeError(f"{fds.shown(path)} was made with other arguments (saved, now): {diff}. Delete it, "
                                   "or pass --rerun to train it again.")
            return res
        if args.collect or args.no_learned:
            return None
        if not no_geo and feats is None:
            feats = fus.geo_features(Pz, args.geo_pcs)
        print(f"\n[sweep] FD-PINN {'without geometry' if no_geo else '+ geometry'} at window {p} ({p * dt:.1f} fs), "
              f"training seed {ts}", flush=True)
        band = dict(band_k=np.asarray(Pz["band_k"])) if "band_k" in Pz else None
        return fus.run(a, data, band if no_geo else feats, spectral)

    learned = {p: trained(p, False) for p in prefixes}
    nogeo = {p: trained(p, True) for p in nogeo_prefixes}

    ridge = ridge_rows(args, stem, prefixes, data, spectral)
    pinn = pinn_rows(stem, (T0, T))
    rows = []
    for p in prefixes:
        row = dict(prefix=p, window_fs=p * dt, sim_time_fs=p * dt + d)
        s_trunc = spectral(spectral.recorded(p))
        row["s_truncation"] = s_trunc
        rr = ridge.get(p)
        if rr:
            row.update(ridge_r2=rr["test_r2"], s_ridge=rr["s_nmse_ols"], ridge_lam_rel=rr["lam_rel"])
            if abs(rr["s_nmse_truncation"] - s_trunc) > 1e-9 * s_trunc:
                print(f"[check] window {p}: truncation {s_trunc:.6g} here, {rr['s_nmse_truncation']:.6g} in "
                      f"{rr['source']}: not the same test traces or metric", flush=True)
        pr = pinn.get(p)
        if pr:
            row.update(pinn_r2=pr.get("poles_r2"), s_pinn=pr.get("poles_s"), free_r2=pr.get("free_r2"), s_free=pr.get("free_s"))
        lr_ = learned.get(p)
        if lr_:
            row.update(learned_r2=lr_["test"]["r2"], s_learned=lr_["spectral"]["s_nmse_completion"],
                       s_learned_model=lr_["spectral"]["s_nmse_model"], learned_block_nmse=lr_["test"]["block_nmse"],
                       learned_best_epoch=lr_["best_epoch"], learned_tau_fs=lr_["tau_port_fs"])
        ng = nogeo.get(p)
        if ng:
            row.update(nogeo_r2=ng["test"]["r2"], s_nogeo=ng["spectral"]["s_nmse_completion"],
                       nogeo_block_nmse=ng["test"]["block_nmse"], nogeo_best_epoch=ng["best_epoch"])
        row["s_geo_spliced"] = score(mu_te_b, p, model=False)["s_nmse_completion"]
        y_obs_va = y_va[:, :, :p].reshape(len(y_va), -1)
        y_obs_te = te[:, :, :p].astype(np.float64).reshape(len(te), -1)
        lam_s, g, sc_va = choose_fusion(M, p, T, mu_va_b, s_va, y_obs_va, grid, shrink_grid, Sigma=Sigma_res)
        sc = score(GaussianFusion(M, Sigma_res, shrink=lam_s).update(mu_te_b, y_obs_te, p, g), p)
        row.update(gauss_r2=sc["target"]["r2"], s_gauss=sc["s_nmse_completion"], s_gauss_model=sc["s_nmse_model"],
                   gauss_block_nmse=sc["target"]["block_nmse"], gauss_shrink=lam_s, gauss_sigma2_rel=g)
        _, g_pop, _ = choose_fusion(M, p, T, np.broadcast_to(pop_mean, s_va.shape), s_va, y_obs_va, grid, [0.0],
                                    Sigma=Sigma_pop)
        sc = score(pop.update(np.broadcast_to(pop_mean, s_te.shape), y_obs_te, p, g_pop), p, model=False)
        row.update(pop_r2=sc["target"]["r2"], s_pop=sc["s_nmse_completion"], pop_sigma2_rel=g_pop)
        rows.append(row)
        fmt = lambda k, n=4: "  –  " if row.get(k) is None else f"{row[k]:.{n}f}"
        print(f"[window {p:3d} = {p * dt:4.1f} fs] R2 ridge {fmt('ridge_r2', 3)}  PINN {fmt('pinn_r2', 3)}/{fmt('free_r2', 3)}  "
              f"no geometry (seed {ts}) {fmt('nogeo_r2', 3)}  +geometry {fmt('learned_r2', 3)}  Gaussian {fmt('gauss_r2', 3)}  population {fmt('pop_r2', 3)} | "
              f"S(f) truncation {fmt('s_truncation')}  ridge {fmt('s_ridge')}  PINN {fmt('s_pinn')}/{fmt('s_free')}  "
              f"no geometry {fmt('s_nogeo')}  +geometry {fmt('s_learned')}  Gaussian {fmt('s_gauss')}  population {fmt('s_pop')}", flush=True)

    summary = dict(mat=os.path.basename(args.mat), deembed_fs=d, dt_fs=dt, train_seed=ts, operator=args.operator,
                   target=[T0, T],
                   target_fs=[T0 * dt, T * dt], cnn=os.path.basename(args.pred), cnn_trained_on=str(Pz["mat"]),
                   flat_band_thz=spectral.flat_band_thz, n_test=len(te), n_val=len(vi), geometry_only=geo_only,
                   population_prior_vs_ridge_r2=[None if r.get("ridge_r2") is None else r["pop_r2"] - r["ridge_r2"]
                                                 for r in rows], rows=rows)
    if all(r.get("s_learned") is not None and r.get("s_free") is not None for r in rows):
        ch = [r["s_learned"] / r["s_free"] - 1.0 for r in rows]
        summary["learned_vs_free_s_change"] = [min(ch), max(ch)]
    pairs = [r["s_learned"] / r["s_nogeo"] - 1.0 for r in rows if r.get("s_learned") and r.get("s_nogeo")]
    if pairs:
        summary["learned_vs_nogeo_s_change"] = [min(pairs), max(pairs)]
    if len(prefixes) > 1:
        w = [r["window_fs"] for r in rows]
        level = rows[-1]["s_truncation"]
        summary["window_to_match_truncation"] = dict(
            level=level, truncation_window_fs=w[-1],
            **{k: window_to_match(w, [r.get(f"s_{k}") for r in rows], level)
               for k in ("ridge", "pinn", "free", "nogeo", "learned", "gauss")
               if all(r.get(f"s_{k}") is not None for r in rows)})
    if len(prefixes) == 1:
        pth = os.path.join(FD_DIR, "results", f"{stem}_p{prefixes[0]}_poles.json")
        if os.path.exists(pth):
            summary["pinn_block_nmse"] = json.load(open(pth))["test"]["block_nmse"]
    text = table(summary)
    print("\n" + text)
    base = os.path.join(args.out_dir, "results", f"sweep_{stem}{op_tag}_s{ts}")
    with open(base + ".md", "w") as f:
        f.write(text + "\n")
    with open(base + ".json", "w") as f:
        json.dump(summary, f, indent=2)
    print(f"[saved] {fds.shown(base)}.md and .json")
    if len(prefixes) > 1 and not args.no_fig:
        png = os.path.join(ROOT, "docs", "figs", f"geo_cnn_sweep_{stem}{op_tag}_s{ts}.png")
        os.makedirs(os.path.dirname(png), exist_ok=True)
        plot(summary).savefig(png, dpi=200, bbox_inches="tight")
        print(f"[saved] {fds.shown(png)}")


def table(s):
    rows, d = s["rows"], s["deembed_fs"]
    T0, T = s["target"]
    fmt = lambda v, n: "–" if v is None else f"{v:.{n}f}"
    g = s["geometry_only"]
    band = s["flat_band_thz"]
    shift = f", de-embedded by {d:g} fs (simulation time = window + {d:g} fs)" if d else ""
    head = lambda cols: ["| Window (fs) | Simulation (fs) | " + " | ".join(cols) + " |", "|---|---|" + "---|" * len(cols)]
    keys = ["ridge", "pinn", "free"] + (["nogeo"] if any(r.get("nogeo_r2") is not None for r in rows) else []) \
        + ["learned", "gauss"]
    cols = [LABEL[k] for k in keys]
    op = "" if s.get("operator", "generator") == "generator" else f", operator built from the data ({s['operator']})"
    out = [f"### {s['mat']}{shift}, training seed {s.get('train_seed')}{op}", "",
           f"{s['n_test']} test traces. CNN spectra: {s['cnn']} (cross-fitted CNNs from the images). FD-PINN + "
           "geometry = the FD-PINN (no poles) whose correction also sees the CNN's spectrum; Gaussian fusion = the "
           "CNN's spectrum updated with the window through the exact operator. Ridge = the report's per-channel ridge.", "",
           f"Geometry only, no simulation: R² {g['target']['r2']:.3f} on the target, S(f) NMSE {g['s_nmse_model']:.4f}, "
           "block NMSE " + " / ".join(f"{b:.3f}" for b in g["target"]["block_nmse"]) + ".", "",
           f"R² = 1 − MSE / MSE(predict zero) on the fixed target y[{T0}:{T}] ({s['target_fs'][0]:.0f}–{s['target_fs'][1]:.0f} fs):", ""]
    out += head(cols)
    for r in rows:
        out.append(f"| {r['window_fs']:.1f} | {r['sim_time_fs']:.1f} | " + " | ".join(
            fmt(r.get(f"{k}_r2"), 3) for k in keys) + " |")
    out += ["", f"S(f) NMSE over the untapered band ({band[0]:.0f}–{band[1]:.0f} THz), stopping at the window: plain "
            f"truncation, or the recorded trace completed up to y[{T}]:", ""]
    out += head(["Truncation"] + cols)
    for r in rows:
        out.append(f"| {r['window_fs']:.1f} | {r['sim_time_fs']:.1f} | {fmt(r['s_truncation'], 4)} | " + " | ".join(
            fmt(r.get(f"s_{k}"), 4) for k in keys) + " |")
    out.append("")
    if s.get("learned_vs_free_s_change"):
        lo, hi = s["learned_vs_free_s_change"]
        out.append(f"S(f) error of FD-PINN + geometry relative to FD-PINN, no poles: {100 * lo:+.0f}% to {100 * hi:+.0f}% "
                   "across the windows.")
    if s.get("learned_vs_nogeo_s_change"):
        lo, hi = s["learned_vs_nogeo_s_change"]
        out.append(f"S(f) error of FD-PINN + geometry relative to the FD-PINN trained with the same seed: "
                   f"{100 * lo:+.0f}% to {100 * hi:+.0f}% across the windows where both ran.")
    m = s.get("window_to_match_truncation")
    if m:
        out.append(f"Window needed to match plain truncation at {m['truncation_window_fs']:.1f} fs (S(f) NMSE "
                   f"{m['level']:.4f}): " + ", ".join(f"{LABEL[k]} {fmt(m.get(k), 1)} fs"
                                                    for k in keys if k in m) + ".")
    if len(rows) == 1:
        r = rows[0]
        parts = [f"{LABEL[k]} " + " / ".join(f"{b:.3f}" for b in r[f"{k}_block_nmse"])
                 for k in ("nogeo", "learned", "gauss") if r.get(f"{k}_block_nmse")]
        if s.get("pinn_block_nmse"):
            parts.insert(0, f"{LABEL['pinn']} " + " / ".join(f"{b:.3f}" for b in s["pinn_block_nmse"]))
        out.append("Block NMSE of the target (200 samples each): " + "; ".join(parts) + ".")
    pv = [v for v in s["population_prior_vs_ridge_r2"] if v is not None]
    if pv:
        out.append(f"Check: the Gaussian update with the population prior (no geometry) lands within {max(map(abs, pv)):.3f} "
                   "of ridge's R² at every window.")
    out.append("")
    return "\n".join(out)


def plot(s):
    """(a) R^2 on the fixed target and (b) S(f) error after completion, against the window, in the style
    of the FD-PINN sweep figure. One legend below both panels, outside the data; the geometry methods
    share one hue, the geometry alone (no simulation) is the dotted line, and the FD-PINN is drawn
    thinner and on top, so it stays visible where it coincides with the geometry version."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rows, d = s["rows"], s["deembed_fs"]
    w = np.array([r["window_fs"] for r in rows])
    val = lambda k: np.array([np.nan if r.get(k) is None else r[k] for r in rows], dtype=float)
    orange, purple, lilac, grey, light = "#c06a12", "#5b2a86", "#9a7bb8", "#6e6e6e", "#9a9a9a"
    rc = {"font.size": 10, "axes.titlesize": 10, "axes.labelsize": 10, "legend.fontsize": 9,
          "xtick.labelsize": 8, "ytick.labelsize": 8, "axes.spines.top": False, "axes.spines.right": False,
          "xtick.direction": "out", "ytick.direction": "out", "legend.frameon": False, "axes.titlelocation": "left"}
    g = s["geometry_only"]
    style = dict(
        trunc=dict(marker="s", ls="-", color=light, lw=1.0, ms=3.5, mfc="white", label="plain truncation", zorder=2),
        ridge=dict(marker="s", ls="-", color=grey, lw=1.2, ms=3.5, label=LABEL["ridge"], zorder=3),
        gauss=dict(marker="D", ls="--", color=lilac, lw=1.2, ms=4, mfc="white", label=LABEL["gauss"], zorder=3),
        learned=dict(marker="D", ls="-", color=purple, lw=2.4, ms=5.5, label=LABEL["learned"], zorder=4),
        free=dict(marker="o", ls="-", color=orange, lw=1.0, ms=3, label=LABEL["free"], zorder=5))
    geo_line = dict(color=purple, lw=1.0, ls=":", label="geometry only (no simulation)", zorder=1)
    with plt.rc_context(rc):
        fig, (a0, a1) = plt.subplots(2, 1, figsize=(7.2, 7.0), sharex=True, gridspec_kw=dict(hspace=0.5))
        lo, hi = s["target_fs"]
        for k, key in (("ridge", "ridge_r2"), ("gauss", "gauss_r2"), ("learned", "learned_r2"), ("free", "free_r2")):
            if np.isfinite(val(key)).any():
                a0.plot(w, val(key), **style[k])
        a0.axhline(g["target"]["r2"], **geo_line)
        allr = np.concatenate([val(k) for k in ("ridge_r2", "free_r2", "learned_r2", "gauss_r2")] + [[g["target"]["r2"]]])
        a0.set_ylim(min(-0.03, np.nanmin(allr) - 0.03), 1.0)
        a0.set_ylabel(f"$R^2$, prediction\nof {lo:.0f}–{hi:.0f} fs")
        a0.set_title("Prediction of a fixed later window, by window length", pad=8)
        if d:
            top = a0.secondary_xaxis("top", functions=(lambda x: x + d, lambda x: x - d))
            top.set_xlabel(f"simulation time with the port where it is (fs, window + {d:g} fs)")
            top.tick_params(labelsize=8, direction="out")

        for k, key in (("trunc", "s_truncation"), ("ridge", "s_ridge"), ("gauss", "s_gauss"),
                       ("learned", "s_learned"), ("free", "s_free")):
            if np.isfinite(val(key)).any():
                a1.semilogy(w, val(key), **style[k])
        a1.axhline(g["s_nmse_model"], **geo_line)
        a1.set_ylabel("$S(f)$ error (NMSE,\nuntapered band)")
        a1.set_title("Spectrum recovered after stopping at the window")
        a1.text(1.0, 1.02, "↓ lower = better", transform=a1.transAxes, ha="right", va="bottom", fontsize=9,
                color="#555555")
        a1.set_xlabel("window, measured from the pattern top (fs)" if d else "window length (fs)")
        for ax in (a0, a1):
            ax.margins(x=0.03)
        a0.text(-0.11, 1.08, "a", transform=a0.transAxes, fontsize=11, fontweight="bold")
        a1.text(-0.11, 1.08, "b", transform=a1.transAxes, fontsize=11, fontweight="bold")
        handles, labels = a1.get_legend_handles_labels()
        fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.035), ncol=3, columnspacing=1.6,
                   handlelength=2.6)
    return fig


if __name__ == "__main__":
    main()
