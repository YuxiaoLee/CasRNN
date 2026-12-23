"""
A per-structure stopping rule from the Gaussian fusion's uncertainty (direction 2 of Yuxiao's review).

For each structure and window, the Gaussian fusion (model/GeoCNN.py) gives the posterior mean of the
spectrum and its covariance. Under one prior covariance that covariance is the same for every structure,
so by itself it cannot tell which structures are done. Here a per-structure scale multiplies it: how far
the observed window departs from the CNN's prediction, in the directions the window measures (the usual
empirical-Bayes scale, shrunk toward 1 with a weight nu0 picked per window on the validation set, by
Spearman's rank correlation between predicted and actual errors). From the posterior it predicts each
structure's S(f) error of the completed trace (the per-structure version of the tables' metric), and one
factor per window, fitted on the validation set, calibrates it. A second predictor, the learned calibration,
regresses each validation structure's log error on the log of four Gaussian quantities (the predicted error,
the scale, the error from the unrecorded tail, the predicted spectral energy), per window. The covariance shrinkage and noise level
are the sweep's (read from its results, or picked again the same way).

On the test set it reports:
* calibration: Spearman's rank correlation between predicted and actual errors at each window, and the mean
  actual error in each tenth of the predicted errors;
* a stopping rule, with each predictor: each structure stops at the first window whose predicted error is under
  a threshold (or at the last window). For a range of thresholds: the mean simulation time, the S(f) NMSE of the stopped
  completions summed as in the tables, the share of structures that end under the threshold, the fixed window
  that reaches the same NMSE, and an oracle that stops on the actual error.

From the repo root, after train.py and sweep.py (it needs no GPU):
    python freeform_train/GeoCNN/stopping.py

Writes results/stopping_<file>_s<seed>.json and .md, and docs/figs/geo_cnn_stopping_<file>_s<seed>.png.
"""
import argparse
import importlib.util
import json
import os
import sys

import numpy as np
from scipy.stats import rankdata

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
FD_DIR = os.path.join(ROOT, "freeform_train", "FD_PINN")
sys.path.insert(0, ROOT)
from model.GeoCNN import GaussianFusion, choose_fusion, frame_factor, frame_rotation, real_matrix, to_real, valid_bins  # noqa: E402
from model.operators import KINDS, build_operator  # noqa: E402


def _load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


fd = _load(os.path.join(FD_DIR, "train.py"), "fd_pinn_train")
geo = _load(os.path.join(HERE, "train.py"), "geo_cnn_train")


def build_parser():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mat", default=os.path.join(ROOT, "dataset", "freeform_data_deembed20fs.mat"))
    ap.add_argument("--pred", default=os.path.join(HERE, "predictions", "freeform_data_deembed20fs_geo_cnn_s42.npz"))
    ap.add_argument("--prefixes", default=",".join(str(p) for p in range(50, 401, 25)))
    ap.add_argument("--tg_start", type=int, default=400)
    ap.add_argument("--tg_end", type=int, default=1200)
    ap.add_argument("--sigma_grid", default=",".join(f"1e{k}" for k in range(-16, 1)))
    ap.add_argument("--shrink_grid", default="0,0.1,0.25,0.5,0.8")
    ap.add_argument("--nu0_grid", default="0.5,1,2,5,10,20,50,200",
                    help="weights of the prior on each structure's scale (more = closer to one scale for all)")
    ap.add_argument("--kappa", type=float, default=10.0, help="a window direction counts when its eigenvalue > kappa x noise")
    ap.add_argument("--thresholds", default="", help="per-structure S(f) NMSE thresholds (default: 16 across the fixed-window range)")
    ap.add_argument("--operator", choices=KINDS, default="generator")
    ap.add_argument("--val_frac", type=float, default=0.1)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--train_seed", type=int, default=None)
    ap.add_argument("--max_train", type=int, default=0)
    ap.add_argument("--out_dir", default=HERE)
    ap.add_argument("--no_fig", action="store_true")
    ap.add_argument("--input_file", default=os.path.join(ROOT, "dataset", "input_fs.txt"))
    ap.add_argument("--max_time", type=float, default=200.0)
    ap.add_argument("--taper_ratio", type=float, default=0.2)
    return ap


def spearman(a, b):
    return float(np.corrcoef(rankdata(a), rankdata(b))[0, 1])


def window_to_match(windows_fs, err, level):
    e, w = np.log(np.asarray(err, float)), np.asarray(windows_fs, float)
    for i in range(len(e)):
        if e[i] <= np.log(level):
            return float(w[0]) if i == 0 else float(w[i - 1] + (w[i] - w[i - 1]) * (e[i - 1] - np.log(level)) / (e[i - 1] - e[i]))
    return None


def deciles(pred, act, n=10):
    order = np.argsort(pred)
    return [dict(pred=float(pred[g].mean()), actual=float(act[g].mean())) for g in np.array_split(order, n)]


def main():
    args = build_parser().parse_args()
    ts = args.seed if args.train_seed is None else args.train_seed
    op_tag = "" if args.operator == "generator" else f"_{args.operator}"
    stem = os.path.splitext(os.path.basename(args.mat))[0]
    prefixes = [int(p) for p in args.prefixes.split(",")]
    T0, T = args.tg_start, args.tg_end
    grid = [float(x) for x in args.sigma_grid.split(",")]
    shrink_grid = [float(x) for x in args.shrink_grid.split(",")]
    nu0_grid = [float(x) for x in args.nu0_grid.split(",")]

    data = fd.load_data(args.mat, T)
    tr, te, d = data["tr"], data["te"], data["deembed"]
    dt, N = float(data["t"][1] - data["t"][0]), te.shape[-1]
    spectral = fd.SpectralError(te, data["t"], d, args.input_file, args.max_time, args.taper_ratio)
    Pz = np.load(args.pred)
    made_with = str(Pz["operator"]) if "operator" in Pz else "generator"
    if made_with != args.operator:
        raise ValueError(f"{args.pred} was made with the {made_with} operator, not {args.operator}")
    vi, ti = geo.split(len(tr), args.val_frac, args.seed)
    if args.max_train:
        ti = ti[:args.max_train]
    if not (np.array_equal(Pz["val_idx"], vi) and np.array_equal(Pz["fit_idx"], ti)):
        raise ValueError(f"{args.pred} was made for other fitting or validation structures than this run's")
    A, f_bins, _ = build_operator(args.operator, data["t"], args.input_file,
                                  band_k=Pz["band_k"] if "band_k" in Pz else None,
                                  max_time=args.max_time, taper_ratio=args.taper_ratio)
    valid = valid_bins(A)
    M = real_matrix(A, valid=valid)
    C = te.shape[1]
    rot = frame_factor(f_bins[valid], float(Pz["frame_fs"]), d)
    vec = lambda S: to_real(S[:, :, valid].astype(complex) * rot).reshape(len(S), -1)
    R = frame_rotation(f_bins[valid], float(Pz["frame_fs"]), d, C)
    bias, Sigma = R @ Pz["res_bias"], R @ Pz["res_cov"] @ R.T
    mu_te, s_te = vec(Pz["S_pred_test"]) + bias, vec(Pz["S_true_test"])
    mu_va, s_va = vec(Pz["S_pred_train"][vi]) + bias, vec(Pz["S_true_train"][vi])
    y_va = tr[vi].astype(np.float64)

    # the tables' S(f) metric as linear maps of s: the untapered bins of FFT(trace), over the pulse spectrum
    A_gen, _, k_gen = build_operator("generator", data["t"], args.input_file, max_time=args.max_time,
                                     taper_ratio=args.taper_ratio)
    k_flat = np.where(spectral.flat)[0]
    Xf = A_gen[0, np.searchsorted(k_gen, k_flat)] * N / 2.0          # the taper is 1 on these bins
    Wn = np.exp(-2j * np.pi * np.outer(k_flat, np.arange(N)) / N) / Xf[:, None]
    real = lambda G: np.kron(np.eye(C), np.vstack([G.real, G.imag]))  # complex map of one channel -> real, all channels
    Wfull = real(Wn @ M)                                               # S on the untapered bins, from s
    den_va, den_te = ((s_va @ Wfull.T) ** 2).sum(1), ((s_te @ Wfull.T) ** 2).sum(1)
    kw = spectral.k_wrap

    choices = {}
    sweep_json = os.path.join(args.out_dir, "results", f"sweep_{stem}{op_tag}_s{ts}.json")
    if os.path.exists(sweep_json):
        for r in json.load(open(sweep_json))["rows"]:
            if r.get("gauss_sigma2_rel") is not None:
                choices[r["prefix"]] = (r["gauss_shrink"], r["gauss_sigma2_rel"])
    rows = []
    W = len(prefixes)
    pred_te, pred2_te, num_te = np.zeros((len(te), W)), np.zeros((len(te), W)), np.zeros((len(te), W))
    for w, p in enumerate(prefixes):
        yo_va = y_va[:, :, :p].reshape(len(vi), -1)
        yo_te = te[:, :, :p].astype(np.float64).reshape(len(te), -1)
        if p in choices:
            lam_s, g = choices[p]
        else:
            lam_s, g, _ = choose_fusion(M, p, T, mu_va, s_va, yo_va, grid, shrink_grid, Sigma=Sigma)
        fu = GaussianFusion(M, Sigma, shrink=lam_s)
        post_va, post_te = fu.update(mu_va, yo_va, p, g), fu.update(mu_te, yo_te, p, g)
        Sp = fu.posterior_cov(p, g)
        P_idx, Z_idx = np.arange(p, T), np.arange(T, N - kw)               # predicted span; not recorded, left at zero
        GP, GZ = real(Wn[:, P_idx] @ M[P_idx]), real(Wn[:, Z_idx] @ M[Z_idx])
        H = GP + GZ
        base_num, base_den = float(np.trace(H @ Sp @ H.T)), float(np.trace(Wfull @ Sp @ Wfull.T))
        actual = lambda post, s: (((post - s) @ GP.T - s @ GZ.T) ** 2).sum(1)
        n_va, n_te = actual(post_va, s_va), actual(post_te, s_te)
        q_va, n_dir = fu.scale_stats(mu_va, yo_va, p, g, args.kappa)
        q_te, _ = fu.scale_stats(mu_te, yo_te, p, g, args.kappa)
        parts = lambda post: (((post @ GZ.T) ** 2).sum(1), ((post @ Wfull.T) ** 2).sum(1))
        (b_va, d_va), (b_te, d_te) = parts(post_va), parts(post_te)

        def predicted(nu0, q, b, dd):
            scale = (nu0 + q) / (nu0 + n_dir)
            return (b + scale * base_num) / (dd + scale * base_den)

        a_va = n_va / den_va
        nu0 = max(nu0_grid, key=lambda nu: spearman(predicted(nu, q_va, b_va, d_va), a_va))
        p_va = predicted(nu0, q_va, b_va, d_va)
        calib = float(a_va.mean() / p_va.mean())
        pred_te[:, w], num_te[:, w] = calib * predicted(nu0, q_te, b_te, d_te), n_te
        a_te = n_te / den_te

        def feats(q, b, dd):                                                # learned calibration's inputs
            scale = (nu0 + q) / (nu0 + n_dir)
            return np.column_stack([np.ones(len(q)), np.log(predicted(nu0, q, b, dd)), np.log(scale),
                                    np.log(b + 1e-12 * b.mean() + 1e-300), np.log(dd)])

        coef = np.linalg.lstsq(feats(q_va, b_va, d_va), np.log(a_va), rcond=None)[0]
        l_va = np.exp(feats(q_va, b_va, d_va) @ coef)
        pred2_te[:, w] = a_va.mean() / l_va.mean() * np.exp(feats(q_te, b_te, d_te) @ coef)
        agg = float(n_te.sum() / den_te.sum())
        if w in (0, W - 1):                                                # the same metric on whole traces
            rec = spectral.recorded(p)
            rec[:, :, p:T] = (post_te.reshape(len(te) * C, -1) @ M[p:T].T).reshape(len(te), C, -1)
            ref = spectral(rec)
            del rec
            if abs(ref - agg) > 1e-4 * ref:
                print(f"[check] window {p}: S(f) NMSE {agg:.6g} from the linear maps, {ref:.6g} from SpectralError", flush=True)
        rows.append(dict(prefix=p, window_fs=p * dt, sim_time_fs=p * dt + d, shrink=lam_s, sigma2_rel=g, nu0=nu0,
                         calibration=calib, n_measured_directions=n_dir, spearman_val=spearman(p_va, a_va),
                         spearman_test=spearman(pred_te[:, w], a_te), spearman_val_learned=spearman(l_va, a_va),
                         spearman_test_learned=spearman(pred2_te[:, w], a_te), learned_coef=coef.tolist(),
                         s_nmse_fixed=agg, deciles_test=deciles(pred_te[:, w], a_te),
                         deciles_test_learned=deciles(pred2_te[:, w], a_te)))
        print(f"[window {p:3d} = {p * dt:4.1f} fs] S(f) NMSE {agg:.4f}  Spearman, predicted vs actual error: validation "
              f"{rows[-1]['spearman_val']:.3f}, test {rows[-1]['spearman_test']:.3f}; learned calibration: test "
              f"{rows[-1]['spearman_test_learned']:.3f}  (nu0 {nu0:g}, calibration {calib:.2f}, "
              f"{n_dir} measured directions)", flush=True)

    wins = np.array([r["window_fs"] for r in rows])
    fixed = np.array([r["s_nmse_fixed"] for r in rows])
    act_te = num_te / den_te[:, None]
    taus = ([float(x) for x in args.thresholds.split(",")] if args.thresholds else
            list(np.geomspace(np.quantile(act_te[:, -1], 0.5), np.quantile(act_te[:, 0], 0.5), 16)))
    idx = np.arange(len(te))

    def rule(score):
        out = []
        for tau in taus:
            ok = score <= tau
            stop = np.where(ok.any(1), ok.argmax(1), W - 1)
            agg = float(num_te[idx, stop].sum() / den_te.sum())
            out.append(dict(threshold=float(tau), mean_sim_fs=float((wins[stop] + d).mean()), s_nmse=agg,
                            share_under=float((act_te[idx, stop] <= tau).mean()),
                            stops=np.bincount(stop, minlength=W).tolist()))
        return out

    stop_rows, learned, oracle = rule(pred_te), rule(pred2_te), rule(act_te)
    for rr in (stop_rows, learned):
        for r in rr:
            w_eq = window_to_match(wins, fixed, r["s_nmse"])
            r["fixed_sim_fs"] = None if w_eq is None else w_eq + d
            r["saved_fs"] = None if w_eq is None else w_eq + d - r["mean_sim_fs"]
    for r, o in zip(stop_rows, oracle):
        r.update(oracle_mean_sim_fs=o["mean_sim_fs"], oracle_s_nmse=o["s_nmse"])
    summary = dict(mat=os.path.basename(args.mat), deembed_fs=d, train_seed=ts, operator=args.operator,
                   cnn=os.path.basename(args.pred), n_val=len(vi), n_test=len(te), target=[T0, T], windows=rows,
                   stopping=stop_rows, stopping_learned=learned)
    text = table(summary)
    print("\n" + text)
    base = os.path.join(args.out_dir, "results", f"stopping_{stem}{op_tag}_s{ts}")
    with open(base + ".md", "w") as f:
        f.write(text + "\n")
    with open(base + ".json", "w") as f:
        json.dump(summary, f, indent=2)
    print(f"[saved] {os.path.relpath(base, ROOT)}.md and .json")
    if not args.no_fig:
        png = os.path.join(ROOT, "docs", "figs", f"geo_cnn_stopping_{stem}{op_tag}_s{ts}.png")
        os.makedirs(os.path.dirname(png), exist_ok=True)
        plot(summary).savefig(png, dpi=200, bbox_inches="tight")
        print(f"[saved] {os.path.relpath(png, ROOT)}")


def table(s):
    d = s["deembed_fs"]
    fmt = lambda v, n: "–" if v is None else f"{v:.{n}f}"
    out = [f"### {s['mat']}" + (f", de-embedded by {d:g} fs (simulation time = window + {d:g} fs)" if d else "")
           + f", training seed {s['train_seed']}", "",
           f"Gaussian fusion with a per-structure scale; {s['n_test']} test structures, calibrated on {s['n_val']} "
           "validation structures.", "",
           "Calibration: Spearman's rank correlation between each structure's predicted and actual S(f) error, and the "
           "S(f) NMSE of the fixed window (summed as in the tables):", "",
           "| Window (fs) | Simulation (fs) | Spearman, test | Spearman, validation | Spearman, test, learned calibration | "
           "nu0 | Calibration factor | S(f) NMSE, fixed window |",
           "|---|---|---|---|---|---|---|---|"]
    for r in s["windows"]:
        out.append(f"| {r['window_fs']:.1f} | {r['sim_time_fs']:.1f} | {r['spearman_test']:.3f} | {r['spearman_val']:.3f} | "
                   f"{r['spearman_test_learned']:.3f} | {r['nu0']:g} | {r['calibration']:.2f} | {r['s_nmse_fixed']:.4f} |")
    out += ["", "Stopping rule: each structure stops at the first window whose predicted S(f) error is under the "
            "threshold, or at the last window. The fixed window reaching the same S(f) NMSE is interpolated; the oracle "
            "stops on the actual error:", "",
            "| Threshold | Gaussian: mean simulation (fs) | S(f) NMSE | Saved (fs) | Learned calibration: mean simulation (fs) | "
            "S(f) NMSE | Saved (fs) | Under threshold | Oracle: mean simulation (fs) | Oracle: S(f) NMSE |",
            "|---|---|---|---|---|---|---|---|---|---|"]
    for r, l in zip(s["stopping"], s["stopping_learned"]):
        out.append(f"| {r['threshold']:.4f} | {r['mean_sim_fs']:.1f} | {r['s_nmse']:.4f} | {fmt(r['saved_fs'], 1)} | "
                   f"{l['mean_sim_fs']:.1f} | {l['s_nmse']:.4f} | {fmt(l['saved_fs'], 1)} | {100 * l['share_under']:.0f}% | "
                   f"{r['oracle_mean_sim_fs']:.1f} | {r['oracle_s_nmse']:.4f} |")
    out += ["", "Saved = the fixed window that reaches the same S(f) NMSE, minus the mean simulation time (positive = the "
            "rule needs less simulation). Under threshold = the share of structures whose actual error ends under the "
            "threshold, with the learned calibration."]
    show = [r for r in s["windows"] if round(r["window_fs"], 1) in (5.0, 10.0, 20.0)] or s["windows"][:3]
    out += ["", "Mean predicted (learned calibration) and actual S(f) error in each tenth of the test structures, "
            "sorted by predicted error:", "",
            "| Tenth | " + " | ".join(f"{r['window_fs']:.0f} fs: predicted / actual" for r in show) + " |",
            "|---|" + "---|" * len(show)]
    for i in range(10):
        out.append(f"| {i + 1} | " + " | ".join(
            f"{r['deciles_test_learned'][i]['pred']:.4f} / {r['deciles_test_learned'][i]['actual']:.4f}" for r in show) + " |")
    out.append("")
    return "\n".join(out)


def plot(s):
    """(a) calibration: mean actual against mean predicted error per tenth, at up to three windows; (b) cost and
    accuracy: S(f) NMSE against mean simulation time, fixed windows, the stopping rule and the oracle."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FuncFormatter, LogLocator, NullFormatter

    rc = {"font.size": 10, "axes.titlesize": 10, "axes.labelsize": 10, "legend.fontsize": 9, "xtick.labelsize": 8,
          "ytick.labelsize": 8, "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
          "axes.titlelocation": "left"}
    purple, lilac, grey = "#5b2a86", "#9a7bb8", "#6e6e6e"
    show = [r for r in s["windows"] if round(r["window_fs"], 1) in (5.0, 10.0, 20.0)] or s["windows"][:3]
    shades, marks = ("#c9b3de", "#9a7bb8", "#5b2a86"), ("o", "s", "D")
    with plt.rc_context(rc):
        fig, (a0, a1) = plt.subplots(1, 2, figsize=(7.2, 3.4), gridspec_kw=dict(wspace=0.38))
        lo, hi = np.inf, 0.0
        for r, c, m in zip(show, shades, marks):
            pr = np.array([x["pred"] for x in r["deciles_test_learned"]])
            ac = np.array([x["actual"] for x in r["deciles_test_learned"]])
            lo, hi = min(lo, pr.min(), ac.min()), max(hi, pr.max(), ac.max())
            a0.loglog(pr, ac, marker=m, ls="-", lw=1.0, ms=4, color=c, label=f"{r['window_fs']:.0f} fs window")
        a0.plot([lo, hi], [lo, hi], color=grey, lw=0.8, ls=":", label="predicted = actual")
        a0.set_xlabel("predicted S(f) error (mean per tenth)")
        a0.set_ylabel("actual S(f) error")
        a0.set_title("Calibration on the test set (learned)")
        a0.legend(loc="lower right")
        fx = np.array([r["sim_time_fs"] for r in s["windows"]]), np.array([r["s_nmse_fixed"] for r in s["windows"]])
        st = s["stopping"]
        a1.semilogy(*fx, "s-", color=grey, lw=1.2, ms=3.5, label="fixed window")
        a1.semilogy([r["mean_sim_fs"] for r in st], [r["s_nmse"] for r in st], "D--", color=lilac, lw=1.2, ms=3.5,
                    mfc="white", label="stopping, Gaussian")
        sl = s["stopping_learned"]
        a1.semilogy([r["mean_sim_fs"] for r in sl], [r["s_nmse"] for r in sl], "D-", color=purple, lw=1.8, ms=4,
                    label="stopping, learned calibration")
        a1.semilogy([r["oracle_mean_sim_fs"] for r in st], [r["oracle_s_nmse"] for r in st], ":", color=purple, lw=1.4,
                    label="oracle (actual error)")
        a1.set_xlabel("mean simulation time (fs)")
        a1.set_ylabel("S(f) NMSE of the completions")
        a1.set_title("Error against simulation time")
        a1.legend(loc="lower left")
        a1.text(0.98, 0.97, "lower left = better", transform=a1.transAxes, ha="right", va="top", fontsize=9,
                color="#555555")
        for axis in (a0.xaxis, a0.yaxis, a1.yaxis):                       # 1-2-5 labels per decade, plain numbers
            axis.set_major_locator(LogLocator(base=10, subs=(1.0, 2.0, 5.0)))
            axis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
            axis.set_minor_formatter(NullFormatter())
        a0.text(-0.2, 1.06, "a", transform=a0.transAxes, fontsize=11, fontweight="bold")
        a1.text(-0.2, 1.06, "b", transform=a1.transAxes, fontsize=11, fontweight="bold")
    return fig


if __name__ == "__main__":
    main()
