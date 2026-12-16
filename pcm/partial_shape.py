"""What sets the shape of a partial state: buried amorphous layer or lateral stripe.

Subcommands
  observe  per test device, the share of switched columns that are layered (crystal above
           amorphous), median over its partial states, for each knob run of readout.py; rank
           correlations with the device parameters. Writes results/partial_shape_observe.json.
  cause    interventions: for thick devices that are layered under the 20 us amplitude knob,
           change one physical parameter at a time, search the 20 us amplitude for mean X ~ 0.5,
           and record the layered share, the peak-temperature drops, and whether the crystal left
           on top ever melted. --iso adds every third test device at 20 us and 2 us, physics
           unchanged. Writes results/partial_shape_cause[_iso].json.
  linear   Lambda_lin from a sub-melt pulse of the same width (heat conduction only) for every run
           of `cause --iso`, against the layered share. Writes results/partial_shape_linear.json.

Lambda = lateral drop / vertical drop of the peak temperature: the bottom of the film from the
centre to the edge of the melted region, against bottom minus top at the centre. Lambda << 1
means a flat melting isotherm (buried layer), Lambda >> 1 a steep one (stripe).
"""
import argparse
import json
import os
import time
from multiprocessing import Pool

import numpy as np
from scipy.stats import spearmanr

import closed_loop as CL
import gen_dataset_v2 as G
from pcm_sim import Device, Pulse

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "results")
N_DEV = 120
VARIANTS = {
    "base": {},
    "k_liq=2": dict(k_liq=2.0),
    "k_liq=10": dict(k_liq=10.0),
    "dHf/4": dict(dHf="x0.25"),
    "cap 20 nm": dict(t_sin=20e-9),
    "G_pcm=1e9": dict(G_tbc_pcm=1e9),
    "t_box=1um": dict(t_box=1e-6),
    "k_solid x3": dict(k_am="x3", k_cr="x3", k_cr_hot="x3"),
    "40 us pulse": dict(_width=40e-6),
    "2 us pulse": dict(_width=2e-6),
    "u_max/100": dict(u_max="x0.01"),
    "cap20+k_liq2+G1e9": dict(t_sin=20e-9, k_liq=2.0, G_tbc_pcm=1e9),
}
OBS_PARAMS = ["t_pcm", "k_liq", "t_sin", "sin_cp", "G_tbc_pcm", "dHf", "W", "cp_high_scale", "k_am", "t_box",
              "u_max", "tau_low", "T_nose", "pcm_frac"]
BINS = ((0, 0.5), (0.5, 1), (1, 2), (2, 5), (5, 20), (20, np.inf))


def layered_share(M):
    """Share of switched columns (some X < 0.5) that also keep crystal (some X > 0.5); M is (columns, depth)."""
    sw = M.min(1) < 0.5
    return float(np.mean(M[sw].max(1) > 0.5)) if sw.any() else float("nan")


# ----------------------------------------------------------------------------- observe
def observe():
    devs = CL.test_devices(N_DEV)
    P = {k: np.array([devs[i][1][k] for i in range(N_DEV)]) for k in devs[0][1]}
    t = P["t_pcm"] * 1e9
    out = {}
    for knob in ("amp_20us", "spectra", "amp_2us"):
        path = os.path.join(CL.OUT, f"readout_{knob}_{N_DEV}.npz")
        if not os.path.exists(path):
            continue
        d = np.load(path)
        dev, X = d["dev"], d["X"]
        off = np.concatenate([[0], np.cumsum(d["Xf_shape"].prod(1))])
        lay = np.full(len(X), np.nan)
        for i in np.where((X > 0.1) & (X < 0.9))[0]:
            lay[i] = layered_share(d["Xf_flat"][off[i]:off[i + 1]].reshape(d["Xf_shape"][i]))
        L = np.array([np.nanmedian(lay[dev == k]) if np.isfinite(lay[dev == k]).any() else np.nan
                      for k in range(N_DEV)])
        ok = np.isfinite(L)
        thick = ok & (t >= 150)
        cap = P["t_sin"] < 50e-9
        name = "width" if knob == "spectra" else knob
        row = dict(per_device=[None if not np.isfinite(v) else float(v) for v in L],
                   by_thickness={f"{lo}-{hi} nm": dict(n=int((ok & (t >= lo) & (t < hi)).sum()),
                                                       median=float(np.median(L[ok & (t >= lo) & (t < hi)])),
                                                       share_above_half=float(np.mean(L[ok & (t >= lo) & (t < hi)] > 0.5)))
                                 for lo, hi in ((50, 100), (100, 200), (200, 400))},
                   rank_corr={nm: dict(all=[float(v) for v in spearmanr(P[nm][ok], L[ok])],
                                       thick=[float(v) for v in spearmanr(P[nm][thick], L[thick])])
                              for nm in OBS_PARAMS},
                   thick_cap20_median=float(np.median(L[thick & cap])), thick_cap_thick_median=float(np.median(L[thick & ~cap])),
                   n_thick=int(thick.sum()))
        out[name] = row
        print(f"\n== {name}: {ok.sum()} devices with partial states")
        for b, v in row["by_thickness"].items():
            print(f"  {b}: n={v['n']:3d}  layered share median {v['median']:.2f}  devices > 0.5: {v['share_above_half']:.2f}")
        print(f"  {'param':14s} rho(all)  p      rho(t >= 150 nm, n={thick.sum()})  p")
        for nm in OBS_PARAMS:
            (r1, p1), (r2, p2) = row["rank_corr"][nm]["all"], row["rank_corr"][nm]["thick"]
            print(f"  {nm:14s} {r1:+.2f}  {p1:.3f}   {r2:+.2f}  {p2:.3f}")
        print(f"  t >= 150 nm: cap 20 nm median {row['thick_cap20_median']:.2f}, cap 200-900 nm {row['thick_cap_thick_median']:.2f}")
    path = os.path.join(RES, "partial_shape_observe.json")
    json.dump(out, open(path, "w"), indent=1)
    print("->", path)


# ----------------------------------------------------------------------------- cause
def apply(dd, var):
    d = dict(dd)
    for k, v in var.items():
        if k.startswith("_"):
            continue
        d[k] = d[k] * float(v[1:]) if isinstance(v, str) else v
    return d


def run(dev, width, P):
    """One event from the crystalline film; final X, peak T and melted maps on the native cells."""
    rows = [(CL.T_ON, CL.RISE, width, CL.FALL, P, 0.0)]
    t_win = max(G.T_WIN, CL.T_ON + width + 10e-6)
    r = dev.simulate(G.make_pulse(rows), t_win + G.DT, X0=np.ones((dev.nxp, dev.nzp)))
    X, T = r["X_final"], r["T_final"]
    melted, T_peak = r["melted"].copy(), r["T_peak"].copy()
    t_extra = 0.0
    while T[dev.pcm].max() > G.T_SETTLE and t_extra < G.T_SETTLE_MAX:     # let the device cool
        span = 50e-6 if t_extra < 100e-6 else 200e-6
        rs = dev.simulate(Pulse(np.array([0.0]), np.array([0.0])), span, X0=X, T_init=T)
        X, T = rs["X_final"], rs["T_final"]
        melted |= rs["melted"]
        np.maximum(T_peak, rs["T_peak"], out=T_peak)
        t_extra += span
    w = dev.dx_p[:, None] * dev.dz_p[None, :]
    return X, T_peak, melted, float((X * w).sum() / w.sum())


def metrics(dev, X, T_peak):
    melted = T_peak >= dev.p.Tm + dev.p.melt_halfwidth     # X is reset only above the melt window
    sw = X.min(1) < 0.5
    lay_cols = sw & (X.max(1) > 0.5)
    cr = (X > 0.5) & lay_cols[:, None]                     # crystal left in layered columns
    never = float((~melted[cr]).mean()) if cr.any() else float("nan")
    xc = dev.xc[: dev.nxp]
    a_p = 0.5 * dev.p.w_heater * dev.p.pcm_frac
    centre = xc < 0.5 * a_p
    dT = float(np.mean(T_peak[centre, 0] - T_peak[centre, -1]))
    prof = X[centre].mean(0)                               # central X profile, bottom -> top
    thr = dev.p.Tm + dev.p.melt_halfwidth
    Tb, Tt = T_peak[:, 0], T_peak[:, -1]
    if (Tb >= thr).any():
        i_sw = int(np.where(Tb >= thr)[0].max())
        dT_lat, dT_v, x_sw = float(Tb[0] - Tb[i_sw]), float(Tb[0] - Tt[0]), float(xc[i_sw] / a_p)
    else:
        dT_lat = dT_v = x_sw = float("nan")
    return dict(layered=layered_share(X), never_melted=never, dT_peak=dT, dT_lat=dT_lat, dT_v=dT_v, x_sw=x_sw,
                Lam=dT_lat / max(dT_v, 0.1) if np.isfinite(dT_lat) else float("nan"),
                prof=[round(float(v), 2) for v in prof[::3]],
                top_melted=float(melted[centre, -1].mean()), bottom_melted=float(melted[centre, 0].mean()))


def cause_job(args):
    c, dd, vname = args
    t0 = time.time()
    var = VARIANTS[vname]
    width = var.get("_width", 20e-6)
    d = apply(dd, var)
    dev = Device(G.device_params(d))
    on = G.Onset(dev)
    P1 = on(width)
    states = []

    def ev(a):
        X, Tp, _, xm = run(dev, width, a * P1)
        states.append(dict(a=a, X=xm, **metrics(dev, X, Tp)))
        return xm

    lo, hi = np.log(0.7), np.log(2.5)                      # bisection on log amplitude for X ~ 0.5
    if ev(np.exp(hi)) > 0.5:
        hi = np.log(4.0)
        ev(np.exp(hi))
    for _ in range(10):
        mid = 0.5 * (lo + hi)
        x = ev(np.exp(mid))
        if abs(x - 0.5) < 0.08:
            break
        if x > 0.5:
            lo = mid
        else:
            hi = mid
    X, Tp, _, xm = run(dev, 5e-6, 0.9 * on(5e-6))         # sub-melt reference: 5 us at 0.9 x onset
    best = min(states, key=lambda s: abs(s["X"] - 0.5))
    return dict(chain=c, variant=vname, t_pcm=d["t_pcm"], t_sin=d["t_sin"], best=best,
                partial=[s for s in states if 0.15 < s["X"] < 0.85],
                dT_submelt_5us=metrics(dev, X, Tp)["dT_peak"], X_submelt=xm, wall=time.time() - t0)


def lambda_table(states):
    lam = np.array([s["Lam"] for s in states])
    lay = np.array([s["layered"] for s in states])
    rows = []
    for lo, hi in BINS:
        m = (lam >= lo) & (lam < hi)
        if m.any():
            rows.append(dict(lo=lo, hi=None if np.isinf(hi) else hi, n=int(m.sum()),
                             median=float(np.median(lay[m])), mean=float(lay[m].mean())))
    return rows


def cause(iso, workers, ndev):
    obs = json.load(open(os.path.join(RES, "partial_shape_observe.json")))
    L = np.array([np.nan if v is None else v for v in obs["amp_20us"]["per_device"]])
    devs = CL.test_devices(N_DEV)
    t = np.array([dd["t_pcm"] for _, dd in devs])
    cand = [i for i in np.argsort(-t) if t[i] >= 200e-9 and L[i] > 0.5]
    cand = sorted(cand, key=lambda i: devs[i][1]["t_sin"])              # spread over cap thickness
    pick = [cand[j] for j in np.unique(np.linspace(0, len(cand) - 1, ndev).round().astype(int))]
    print("devices (chain, t_pcm nm, cap nm, layered):",
          [(devs[i][0], round(t[i] * 1e9), round(devs[i][1]["t_sin"] * 1e9), round(float(L[i]), 2)) for i in pick])
    jobs = [(devs[i][0], devs[i][1], v) for i in pick for v in VARIANTS]
    if iso:
        jobs = [(devs[i][0], devs[i][1], v) for i in range(0, N_DEV, 3) for v in ("base", "2 us pulse")] + jobs
    out = []
    with Pool(min(workers, len(jobs))) as pool:
        for r in pool.imap_unordered(cause_job, jobs):
            b = r["best"]
            print(f"chain {r['chain']:5d} t={r['t_pcm']*1e9:4.0f} cap={r['t_sin']*1e9:4.0f} {r['variant']:18s} "
                  f"X={b['X']:.2f} layered={b['layered']:.2f} never_melted={b['never_melted']:.2f} "
                  f"dT={b['dT_peak']:6.1f} K Lambda={b['Lam']:.2f} | sub-melt 5us dT={r['dT_submelt_5us']:5.1f} K "
                  f"({r['wall']:.0f} s)", flush=True)
            out.append(r)
    path = os.path.join(RES, f"partial_shape_cause{'_iso' if iso else ''}.json")
    json.dump(out, open(path, "w"), indent=1)
    summarize(out)
    print("->", path)


def summarize(out):
    six = sorted({r["chain"] for r in out if r["variant"] == "k_liq=10"})
    print(f"\ninterventions on chains {six} (median over devices, state nearest X = 0.5):")
    for v in VARIANTS:
        seen, rr = set(), []
        for r in out:
            if r["variant"] == v and r["chain"] in six and r["chain"] not in seen:
                seen.add(r["chain"])
                rr.append(r)
        if rr:
            print(f"  {v:18s} layered {np.median([r['best']['layered'] for r in rr]):.2f}  "
                  f"peak dT {np.median([r['best']['dT_peak'] for r in rr]):5.1f} K")
    states = [dict(s, variant=r["variant"], t_pcm=r["t_pcm"]) for r in out for s in r["partial"]
              if np.isfinite(s["Lam"]) and np.isfinite(s["layered"])]
    v = np.array([s["variant"] for s in states])
    lam = np.array([s["Lam"] for s in states])
    lay = np.array([s["layered"] for s in states])
    print(f"\nLambda against the layered share, {len(states)} partial states:")
    for name, m in (("all", np.ones(len(v), bool)), ("20 us base", v == "base"), ("2 us", v == "2 us pulse"),
                    ("interventions", ~np.isin(v, ["base", "2 us pulse"]))):
        if m.sum() > 2:
            rho, p = spearmanr(lam[m], lay[m])
            print(f"  {name:14s} n={m.sum():3d}  rank corr {rho:+.2f} (p {p:.1e})")
    for row in lambda_table(states):
        print(f"  Lambda {row['lo']}-{row['hi']}: n={row['n']:3d}  layered median {row['median']:.2f}  mean {row['mean']:.2f}")
    t = np.array([s["t_pcm"] for s in states]) * 1e9
    print("\nby pulse and thickness (medians):")
    for pv in ("base", "2 us pulse"):
        for lo, hi in ((50, 100), (100, 200), (200, 400)):
            m = (v == pv) & (t >= lo) & (t < hi)
            if m.any():
                print(f"  {pv:10s} {lo}-{hi} nm: n={m.sum():3d}  Lambda {np.median(lam[m]):6.2f}  "
                      f"vertical {np.median([s['dT_v'] for s, k in zip(states, m) if k]):6.1f} K  "
                      f"lateral {np.median([s['dT_lat'] for s, k in zip(states, m) if k]):6.1f} K  layered {np.median(lay[m]):.2f}")


# ----------------------------------------------------------------------------- linear
def linear_job(args):
    c, dd, vname = args
    var = VARIANTS[vname]
    width = var.get("_width", 20e-6)
    dev = Device(G.device_params(apply(dd, var)))
    X, Tp, _, xm = run(dev, width, 0.9 * G.Onset(dev)(width))
    xc = dev.xc[: dev.nxp] / (0.5 * dev.p.w_heater * dev.p.pcm_frac)
    Tb, Tt = Tp[:, 0], Tp[:, -1]
    return dict(chain=c, variant=vname, dTv=float(Tb[0] - Tt[0]),
                lat={str(f): float(Tb[0] - np.interp(f, xc, Tb)) for f in (0.25, 0.5, 0.75)},
                rise=float(Tb[0] - dev.p.T0), X=xm)


def linear(workers):
    R = json.load(open(os.path.join(RES, "partial_shape_cause_iso.json")))
    devs = dict(CL.test_devices(N_DEV))
    jobs = sorted({(r["chain"], r["variant"]) for r in R})
    with Pool(min(workers, len(jobs))) as pool:
        out = pool.map(linear_job, [(c, devs[c], v) for c, v in jobs])
    lin = {(o["chain"], o["variant"]): o for o in out}
    print("sub-melt runs with any amorphization:", sum(o["X"] < 0.99 for o in out))
    summary = {}
    for f in ("0.25", "0.5", "0.75"):
        lam, lay, grp = [], [], []
        for r in R:
            vals = [s["layered"] for s in r["partial"] if np.isfinite(s["layered"])]
            if vals:
                o = lin[(r["chain"], r["variant"])]
                lam.append(o["lat"][f] / max(o["dTv"], 0.01))
                lay.append(float(np.median(vals)))
                grp.append(r["variant"])
        lam, lay, grp = np.array(lam), np.array(lay), np.array(grp)
        s = {}
        print(f"\nLambda_lin to {f} a_p:")
        for name, m in (("all", np.ones(len(lam), bool)), ("20 us base", grp == "base"),
                        ("interventions", ~np.isin(grp, ["base", "2 us pulse"]))):
            rho, p = spearmanr(lam[m], lay[m])
            s[name] = dict(n=int(m.sum()), rho=float(rho), p=float(p))
            print(f"  {name:14s} n={m.sum():3d} rank corr {rho:+.2f} (p {p:.1e})")
        s["bins"] = lambda_table([dict(Lam=a, layered=b) for a, b in zip(lam, lay)])
        for row in s["bins"]:
            print(f"  Lambda_lin {row['lo']}-{row['hi']}: n={row['n']:3d}  layered median {row['median']:.2f}  mean {row['mean']:.2f}")
        summary[f] = s
    path = os.path.join(RES, "partial_shape_linear.json")
    json.dump(dict(runs=out, summary=summary), open(path, "w"), indent=1)
    print("->", path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("observe", "cause", "linear"))
    ap.add_argument("--iso", action="store_true")
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--ndev", type=int, default=6)
    a = ap.parse_args()
    if a.cmd == "observe":
        observe()
    elif a.cmd == "cause":
        cause(a.iso, a.workers, a.ndev)
    else:
        linear(a.workers)


if __name__ == "__main__":
    main()
