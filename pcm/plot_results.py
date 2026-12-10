"""Figures for the PCM-switching dataset and models.

  python plot_results.py events     example events (drive, temperatures, crystalline fraction, R)
  python plot_results.py lc         learning curve from results/runs.jsonl (tag 'lc')
  python plot_results.py pred <stem> [task]       true vs predicted traces (results/pred_<stem>.npz)
  python plot_results.py fc_split <stem> ...      forecast-task errors after 10 us, split by whether
                                                  the drive continues past 10 us
  python plot_results.py nn_check [stem]          test-set outcome classes; closest-training-trace
                                                  lookup vs a model
  python plot_results.py scale_table              16k vs 32k events at 36k steps, by model
  python plot_results.py ood_table                in- vs out-of-distribution errors, with lookup
"""
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
FIG = os.path.join(HERE, "figures")
BLUE, ORANGE, AQUA, GRAY = "#257de0", "#f47230", "#00b894", "#8a8a8a"
INK, INK2 = "#191919", "#666666"
plt.rcParams.update({"font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
                     "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.titlecolor": INK})


def events(path=os.path.join(HERE, "data", "v1", "pcm_switch_v1.npz")):
    d = np.load(path)
    ch = json.loads(str(d["meta"]))["channels"]
    tr, W = d["trace"], d["W"]
    dX = d["Xf_mean"] - d["X0_mean"]
    t = np.arange(tr.shape[1]) * 0.1
    picks, rng = [], np.random.default_rng(1)
    # one event per outcome class: nothing, partial, full amorphization, recrystallization
    for cond in (np.abs(dX) < 0.005, (dX < -0.2) & (dX > -0.6), (d["Xf_mean"] < 0.1) & (d["X0_mean"] > 0.95),
                 dX > 0.05):
        cand = np.where(cond)[0]
        if len(cand):
            picks.append(int(rng.choice(cand)))
    titles = ["no switching", "partial amorphization", "full amorphization", "recrystallization"]
    fig, ax = plt.subplots(3, len(picks), figsize=(3.2 * len(picks), 6.4), sharex=True)
    ax = np.atleast_2d(ax).reshape(3, -1)
    for j, i in enumerate(picks):
        P = tr[i, :, ch.index("P_nom")] / 1e3
        ax[0, j].plot(t, P, color=GRAY, lw=1.5, label="nominal")
        ax[0, j].plot(t, tr[i, :, ch.index("P_diss")] / 1e3, color=BLUE, lw=1.5, label="dissipated")
        ax[0, j].set_title(f"{titles[j]}\nW = {W[i] * 1e6:.1f} µm, X: {d['X0_mean'][i]:.2f} → {d['Xf_mean'][i]:.2f}",
                           loc="left", fontsize=9)
        ax[1, j].plot(t, tr[i, :, ch.index("T_heater")], color=ORANGE, lw=1.5, label="heater")
        ax[1, j].plot(t, tr[i, :, ch.index("T_pcm_max")], color=BLUE, lw=1.5, label="GSST max")
        ax[1, j].axhline(873.15, color=GRAY, lw=0.8, ls=":")
        ax[2, j].plot(t, tr[i, :, ch.index("X_mean")], color=BLUE, lw=1.5, label="crystalline fraction")
        ax[2, j].plot(t, tr[i, :, ch.index("R")], color=ORANGE, lw=1.5, label="reflectance (1550 nm)")
        ax[2, j].set_ylim(-0.03, 1.03)
        ax[2, j].set_xlabel("time (µs)")
        for a in ax[:, j]:
            a.grid(True, color="#ececec", lw=0.7)
    ax[0, 0].set_ylabel("power (mW/µm)")
    ax[1, 0].set_ylabel("temperature (K)")
    ax[2, 0].set_ylabel("fraction / reflectance")
    for r, loc in zip(range(3), ("upper right", "upper right", "center right")):
        ax[r, 0].legend(frameon=False, fontsize=8, loc=loc)
    fig.tight_layout()
    os.makedirs(FIG, exist_ok=True)
    out = os.path.join(FIG, "example_events.png")
    fig.savefig(out, dpi=150)
    print(out, picks)


def lc(tag="lc", task="emu"):
    runs = [json.loads(l) for l in open(os.path.join(HERE, "results", "runs.jsonl"))]
    runs = [r for r in runs if r.get("tag") == tag and r["task"] == task]
    metrics = [("mae_T_heater", "heater T MAE (K)"), ("mae_R", "R(t) MAE"),
               ("mae_Xf_mean_changed", "final X MAE, switched events"), ("mae_R_final_changed", "final R MAE, switched events")]
    fig, ax = plt.subplots(1, len(metrics), figsize=(3.4 * len(metrics), 3.3))
    for a, (m, lab) in zip(ax, metrics):
        for name, col, lab_m in (("gru", BLUE, "GRU"), ("gru+res", AQUA, "GRU + ridge residual")):
            g = [r for r in runs if r["model"] == name and m in r]
            if not g:
                continue
            ns = sorted({r["n_train"] for r in g})
            mean = [np.mean([r[m] for r in g if r["n_train"] == n]) for n in ns]
            lo = [np.min([r[m] for r in g if r["n_train"] == n]) for n in ns]
            hi = [np.max([r[m] for r in g if r["n_train"] == n]) for n in ns]
            a.fill_between(ns, lo, hi, color=col, alpha=0.15, lw=0)
            a.plot(ns, mean, "-o", color=col, lw=2, ms=5, label=lab_m)
        # step-matched check: GRU with 36k steps at 16k and 32k events (same v1 test set)
        allruns = [json.loads(l) for l in open(os.path.join(HERE, "results", "runs.jsonl"))]
        ext = sorted([r for r in allruns if r.get("tag") in ("lc2_16k36", "lc2_40k") and r["model"] == "gru" and m in r],
                     key=lambda r: r["n_train"])
        if ext:
            a.plot([r["n_train"] for r in ext], [r[m] for r in ext], "o--", color=BLUE, mfc="white", mew=1.5, lw=1,
                   ms=6, label="GRU, 36k steps (16k / 32k)")
        for name, col, ls in (("ridge", ORANGE, "--"), ("persist", GRAY, ":")):
            b = [r[m] for r in runs if r["model"] == name and m in r]
            if b:
                a.axhline(b[-1], color=col, lw=1.5, ls=ls, label=name)
        a.set_xscale("log")
        a.set_yscale("log")
        a.set_xlabel("training events")
        a.set_title(lab, loc="left", fontsize=9)
        a.grid(True, which="both", color="#ececec", lw=0.7)
    ax[0].legend(frameon=False, fontsize=8)
    fig.tight_layout()
    os.makedirs(FIG, exist_ok=True)
    out = os.path.join(FIG, f"learning_curve_{task}.png")
    fig.savefig(out, dpi=150)
    print(out)


def lc_table(tag="lc", task="emu"):
    """Mean test error per training size and the local power-law exponent between sizes."""
    runs = [json.loads(l) for l in open(os.path.join(HERE, "results", "runs.jsonl"))]
    runs = [r for r in runs if r.get("tag") == tag and r["task"] == task]
    keys = ["mae_T_heater", "mae_X_mean", "mae_R", "mae_Xf_mean_changed", "mae_R_final_changed", "mae_Xf_map"]
    for name in ("gru", "gru+res"):
        g = [r for r in runs if r["model"] == name]
        ns = sorted({r["n_train"] for r in g})
        if not ns:
            continue
        print(f"== {name} ({task})")
        print("   n_train " + " ".join(f"{k[4:]:>18s}" for k in keys))
        prev = None
        for n in ns:
            vals = [np.mean([r[k] for r in g if r["n_train"] == n and k in r]) for k in keys]
            sl = ""
            if prev is not None:
                sl = "  slope " + " ".join(f"{np.log(v / p) / np.log(n / prev[0]):+.2f}" for v, p in zip(vals, prev[1]))
            print(f"   {n:7d} " + " ".join(f"{v:18.4g}" for v in vals) + sl)
            prev = (n, vals)


def _class_picks(D, idx, x0, xf, seed=3):
    """One random test event per outcome class, so a figure shows the range of behaviour rather than
    the most common case (40 % of switched events go from fully crystalline to amorphous)."""
    q = D.u[idx, :, 0].cpu().numpy() if hasattr(D.u, "cpu") else D.u[idx, :, 0]
    on = q > 0.02 * q.max(1, keepdims=True)
    n_pulse = (np.diff(on.astype(int), axis=1) == 1).sum(1) + on[:, 0]
    dx = xf - x0
    classes = [("no change", np.abs(dx) < 0.02),
               ("partial amorphization", (x0 > 0.9) & (xf > 0.2) & (xf < 0.7)),
               ("mixed initial state", (x0 > 0.2) & (x0 < 0.8) & (np.abs(dx) > 0.1)),
               ("recrystallization", dx > 0.03),
               ("3 pulses, full amorphization", (x0 > 0.9) & (xf < 0.1) & (n_pulse == 3))]
    rng = np.random.default_rng(seed)
    picks, names = [], []
    for name, m in classes:
        if m.any():
            picks.append(int(rng.choice(np.where(m)[0])))
            names.append(name)
    return picks, names


def pred(tag, task="emu", path=os.path.join(HERE, "data", "v1", "pcm_switch_v1.npz")):
    """True vs predicted traces: one test event per outcome class plus the model's worst final-X
    error (predictions from train_pcm.py --save)."""
    sys.path.insert(0, HERE)
    import torch
    from train_pcm import PCMData, OUT_CH, T_C
    D = PCMData(path)
    p = np.load(os.path.join(HERE, "results", f"pred_{tag}.npz"))
    idx = p["idx"]
    yp = D.to_phys(torch.tensor(p["y"], device=D.y.device)).cpu().numpy()
    yt = D.to_phys(D.y[torch.tensor(idx, device=D.y.device)]).cpu().numpy()
    x0 = D.static[torch.tensor(idx, device=D.y.device), 1].cpu().numpy()
    xf = D.fin[torch.tensor(idx, device=D.y.device), 0].cpu().numpy()
    fin_p = p["fin"][:, 0]
    picks, names = _class_picks(D, idx, x0, xf)
    worst = int(np.argmax(np.abs(fin_p - xf)))           # largest final-X error of this model
    picks, names = picks + [worst], names + ["largest final-X error"]
    t = np.arange(D.T) * 0.1
    rows = [("T_heater", "heater T − 297 K (K)"), ("X_mean", "crystalline fraction"), ("R", "reflectance")]
    fig, ax = plt.subplots(len(rows), len(picks), figsize=(2.9 * len(picks), 6.3), sharex=True)
    for j, k in enumerate(picks):
        for r, (c, lab) in enumerate(rows):
            i = OUT_CH.index(c)
            a = ax[r, j]
            a.plot(t, yt[k, :, i], color=GRAY, lw=2.2, label="simulation")
            a.plot(t, yp[k, :, i], color=BLUE, lw=1.4, ls="--", label=f"{tag.split('_')[0]} prediction")
            if task == "fc":
                a.axvspan(0, T_C * 0.1, color="#f2f2f2", lw=0)
            a.grid(True, color="#ececec", lw=0.7)
            lo, hi = a.get_ylim()                       # keep tiny errors from filling the panel
            span = {"X_mean": 0.1, "R": 0.05}.get(c, 0.0)
            if hi - lo < span:
                a.set_ylim(0.5 * (lo + hi) - span / 2, 0.5 * (lo + hi) + span / 2)
            if j == 0:
                a.set_ylabel(lab)
        ax[0, j].set_title(f"{names[j]}\nevent {idx[k]}: X {x0[k]:.2f} → {xf[k]:.2f}", loc="left", fontsize=9)
        ax[-1, j].set_xlabel("time (µs)")
    ax[0, 0].legend(frameon=False, fontsize=8)
    fig.tight_layout()
    out = os.path.join(FIG, f"pred_{tag}.png")
    os.makedirs(FIG, exist_ok=True)
    fig.savefig(out, dpi=150)
    print(out)


def fc_split(*stems, path=os.path.join(HERE, "data", "v1", "pcm_switch_v1.npz")):
    """Forecast-task MAE after t_c on the test set: all events, events whose drive continues past
    t_c (a model that sees only the past cannot know that drive), and events that only cool."""
    sys.path.insert(0, HERE)
    import torch
    from train_pcm import PCMData, OUT_CH, T_C
    D = PCMData(path)
    te = torch.tensor(D.idx["test"], device=D.y.device)
    y_all = D.to_phys(D.y[te]).cpu().numpy()
    yt = y_all[:, T_C:]
    q = D.u[te, :, 0].cpu().numpy()
    driven = (q[:, T_C:] > 0.02 * q.max(1, keepdims=True)).any(1)
    groups = {"all": np.ones(len(q), bool), "drive after 10 us": driven, "cooling only": ~driven}
    preds = {"persistence": np.repeat(y_all[:, T_C - 1:T_C], D.T - T_C, 1)}
    for stem in stems:
        p = np.load(os.path.join(HERE, "results", f"pred_{stem}.npz"))
        assert np.array_equal(p["idx"], D.idx["test"]), stem
        preds[stem] = D.to_phys(torch.tensor(p["y"], device=D.y.device)).cpu().numpy()[:, T_C:]
    chans = ["T_heater", "R"]
    print(f"{'':28s}" + "".join(f"{g + f' (n={m.sum()})':>26s}" for g, m in groups.items()))
    print(f"{'':28s}" + "".join(f"{'T_heater (K)':>13s}{'R':>13s}" for _ in groups))
    for name, yp in preds.items():
        vals = [np.abs(yp[m, :, OUT_CH.index(c)] - yt[m, :, OUT_CH.index(c)]).mean()
                for m in groups.values() for c in chans]
        print(f"{name:28s}" + "".join(f"{v:13.4g}" for v in vals))


def nn_check(stem="gru_emu_n16000_s0", path=os.path.join(HERE, "data", "v1", "pcm_switch_v1.npz")):
    """How alike are test and training events? Outcome classes of the test set, and the error of the
    closest training event, chosen with the test truth (an optimistic lookup), against a model."""
    sys.path.insert(0, HERE)
    import torch
    from train_pcm import PCMData, OUT_CH
    D = PCMData(path)
    tr, te = D.idx["train"], D.idx["test"]
    x0, xf = D.static[:, 1].cpu().numpy(), D.fin[:, 0].cpu().numpy()
    picks_classes = {"no change": np.abs(xf - x0) < 0.02, "crystalline -> amorphous (X0>0.9, Xf<0.1)":
                     (x0 > 0.9) & (xf < 0.1), "recrystallization": xf - x0 > 0.02}
    picks_classes["partial amorphization"] = ~np.any(np.stack(list(picks_classes.values())), 0)
    for name, m in picks_classes.items():
        print(f"  {name:44s} {m[te].mean() * 100:5.1f} % of test events")
    sw = np.abs(xf[te] - x0[te]) > 0.1
    print(f"  switched events (|dX| > 0.1) that go crystalline -> amorphous: "
          f"{picks_classes['crystalline -> amorphous (X0>0.9, Xf<0.1)'][te][sw].mean() * 100:.0f} %")
    p = np.load(os.path.join(HERE, "results", f"pred_{stem}.npz"))
    assert np.array_equal(p["idx"], te)
    yt = D.to_phys(D.y[te]).cpu().numpy()
    ym = D.to_phys(torch.tensor(p["y"], device=D.y.device)).cpu().numpy()
    print(f"  {'channel':10s} {'closest training trace':>24s} {stem:>24s}")
    for c in ("T_heater", "X_mean", "R"):
        k = OUT_CH.index(c)
        a, b = D.y[te][:, :, k], D.y[tr][:, :, k]
        j = torch.cat([torch.cdist(a[i:i + 250], b).argmin(1) for i in range(0, len(te), 250)]).cpu().numpy()
        e_nn = np.abs(D.to_phys(D.y[tr[j]]).cpu().numpy()[:, 1:, k] - yt[:, 1:, k]).mean()
        print(f"  {c:10s} {e_nn:24.4g} {np.abs(ym[:, 1:, k] - yt[:, 1:, k]).mean():24.4g}")


def _runs():
    return [json.loads(l) for l in open(os.path.join(HERE, "results", "runs.jsonl"))]


def scale_table():
    """Data scaling at 36k steps: 16k vs 32k training events (v1 test set), Transformer family vs GRU."""
    keys = [("mae_T_heater", "heater T (K)"), ("mae_X_mean", "X(t)"), ("mae_R", "R(t)"),
            ("mae_Xf_mean_changed", "final X, switched")]
    rows = {}
    for r in _runs():
        if r["task"] == "emu" and (r["tag"] == "scale1" or (r["tag"] in ("lc2_16k36", "lc2_40k") and r["model"] == "gru")):
            rows[(r["model"], 16000 if r["n_train"] < 24000 else 32000)] = r
    print(f"{'model':8s}" + "".join(f"{lab:>30s}" for _, lab in keys))
    for m in ("gru", "tf", "pstx", "pstca"):
        if (m, 16000) in rows and (m, 32000) in rows:
            a, b = rows[(m, 16000)], rows[(m, 32000)]
            print(f"{m:8s}" + "".join(f"{a[k]:10.4g} -> {b[k]:<9.4g}({100 * (1 - b[k] / a[k]):+5.1f}%)" for k, _ in keys))


def ood_table(path=os.path.join(HERE, "data", "v1b", "pcm_switch_v1_40k.npz")):
    """In- vs out-of-distribution test errors (tag ood1), with the closest-training-trace lookup
    (training set restricted to the in-distribution part, chosen with the test truth)."""
    sys.path.insert(0, HERE)
    import torch
    from train_pcm import PCMData, OUT_CH, ood_masks
    D = PCMData(path)
    runs = {(r["ood"], r["model"]): r for r in _runs() if r["tag"] == "ood1"}
    chans = [("T_heater", "heater T (K)"), ("X_mean", "X(t)"), ("R", "R(t)")]
    for kind in ("width", "pulses", "mixed"):
        id_m, ood_m = ood_masks(D, kind)
        tr = D.idx["train"][id_m[D.idx["train"]]]
        te = {"id": D.idx["test"][id_m[D.idx["test"]]], "ood": D.idx["test"][ood_m[D.idx["test"]]]}
        print(f"--- {kind}: train {len(tr)}, test id {len(te['id'])}, ood {len(te['ood'])}")
        print(f"  {'':22s}" + "".join(f"{lab:>22s}" for _, lab in chans) + f"{'final X':>22s}")
        for m in ("gru", "tf"):
            r = runs.get((kind, m))
            if r:
                vals = [f"{r[f'id_mae_{c}']:.4g} / {r[f'ood_mae_{c}']:.4g}" for c, _ in chans]
                vals.append(f"{r['id_mae_Xf_mean']:.4g} / {r['ood_mae_Xf_mean']:.4g}")
                print(f"  {m + ' (id / ood)':22s}" + "".join(f"{v:>22s}" for v in vals))
        look = []
        for c, _ in chans:
            k = OUT_CH.index(c)
            b = D.y[torch.tensor(tr, device=D.y.device)][:, :, k]
            e = {}
            for part, idx in te.items():
                it = torch.tensor(idx, device=D.y.device)
                a = D.y[it][:, :, k]
                j = torch.cat([torch.cdist(a[i:i + 250], b).argmin(1) for i in range(0, len(a), 250)])
                yt = D.to_phys(D.y[it]).cpu().numpy()[:, 1:, k]
                yn = D.to_phys(D.y[torch.tensor(tr, device=D.y.device)[j]]).cpu().numpy()[:, 1:, k]
                e[part] = np.abs(yn - yt).mean()
            look.append(f"{e['id']:.4g} / {e['ood']:.4g}")
        print(f"  {'lookup (id / ood)':22s}" + "".join(f"{v:>22s}" for v in look))


if __name__ == "__main__":
    {"events": events, "lc": lc, "lc_table": lc_table, "pred": pred, "fc_split": fc_split,
     "nn_check": nn_check, "scale_table": scale_table, "ood_table": ood_table}[sys.argv[1]](*sys.argv[2:])
