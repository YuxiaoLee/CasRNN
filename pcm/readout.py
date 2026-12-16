"""What a real programming loop reads: reflectance instead of the crystalline fraction.

Sections 9-13 of RESULTS_v2.md read the exact simulated mean X after every pulse. A bench reads light:
the 1550 nm reflectance (a photodiode) or the camera-band reflectance (Hu's SWIR images), with noise.

  sweep   re-simulates the width-knob runs of pulse_knobs.py (end times that bracket every level on
          each of the 120 closed-loop test devices) and keeps X, the final reflectances at room
          temperature (1550 nm and camera band) and the crystalline references R0.
          Writes data/closed_loop/readout_sweep_<n>.npz.
  spectra the same runs, but keeps the final crystalline-fraction field and the room-temperature
          reflectance spectrum 600-1700 nm (10 nm steps) of the final, crystalline (X = 1) and
          amorphous (X = 0) films, so any probe wavelength or band can be read off without new runs.
          Writes data/closed_loop/readout_spectra_<n>.npz.
  curves  the same record on every end time of the programming grid (W_GRID[:131], 0.5-13.5 us), the
          true responses for optical-target programming (optical_program.py).
          Writes data/closed_loop/readout_curves_<n>.npz.
  knob    the same record for the amplitude runs of pulse_knobs.py (--knob amp_20us, amp_2us, ...): a
          fixed-width pulse whose amplitude sets the level. Section 10 found that a long pulse leaves a
          lateral stripe and a short one a buried layer. Writes data/closed_loop/readout_<knob>_<n>.npz,
          with w the index into pulse_knobs.A_GRID.
          --knob grid_amp_20us simulates every amplitude index in AMP_RANGE instead (the true responses for
          optical_program.py --knob amp_20us).
  compare reads the width and knob files: per knob, how far R(1550 nm) is from monotone in X, the two-point
          (crystalline, amorphous) X estimate by film thickness, and the shape of the partial states
          (share of film columns that are layered, crystalline over amorphous). Writes
          results/readout_knobs.json.
  analyze reads the spectra: is R(1550 nm) monotone in X; do two states of one device whose X differ
          by more than 0.2 read alike; and can X be estimated on unseen devices from a readout plus
          the crystalline (and optionally amorphous) reference, gradient boosting with grouped 5-fold
          CV by device and readout noise. Writes results/readout_analysis.json.

Usage: taskset -c 0-7,12-31 python -u readout.py sweep|spectra|curves|knob|analyze|compare [--knob amp_20us] [--devices 120] [--workers 22]
--split val runs on the validation devices (closed_loop.SPLIT; files get the suffix _val; it needs
closed_loop.py plans --split val first). sweep, spectra and the pulse_knobs.py runs exist on test devices only.
"""
from __future__ import annotations

import argparse
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np

import closed_loop as CL
import gen_dataset_v2 as G
import program_verify as PV
from pcm_sim import Device

HERE = CL.HERE


def sweep_path(n):
    return os.path.join(CL.OUT, f"readout_sweep_{CL.tag(n)}.npz")


def sweep(n, workers):
    assert CL.SPLIT == "test", "pulse_knobs.json lists runs of the test devices only"
    devs = CL.test_devices(n)
    info = json.load(open(os.path.join(CL.OUT, f"long_{CL.tag(n)}.json")))
    pk = json.load(open(os.path.join(HERE, "results", "pulse_knobs.json")))
    jobs = [(d, int(w)) for d in range(n) for w, _ in pk["per_device"][f"{d}_width"]["runs"]]
    idx = {c: d for d, (c, _) in enumerate(devs)}
    out, t0 = [], time.time()
    with ProcessPoolExecutor(workers) as ex:
        for k, (c, w, rec) in enumerate(ex.map(PV._sim_job, [(devs[d][0], devs[d][1], info[d]["P"], w)
                                                              for d, w in jobs], chunksize=4)):
            out.append((idx[c], w, rec["Xf_mean"], rec["R_final"], rec["R_final_band"], rec["R0"], rec["R0_band"],
                        rec["amorph_frac"], rec["melt_frac"]))
            if (k + 1) % 200 == 0:
                print(f"  {k + 1} / {len(jobs)} ({time.time() - t0:.0f} s)", flush=True)
    a = np.array(out, dtype=np.float64)
    np.savez(sweep_path(n), dev=a[:, 0].astype(int), w=a[:, 1].astype(int), X=a[:, 2], R=a[:, 3], Rb=a[:, 4],
             R0=a[:, 5], R0b=a[:, 6], amorph=a[:, 7], melt=a[:, 8])
    print(f"{len(jobs)} simulations ({time.time() - t0:.0f} s) -> {sweep_path(n)}")


LAMS = np.round(np.arange(600e-9, 1700e-9 + 1e-12, 10e-9), 12)


def spectrum(dev, X):
    """Area-averaged reflectance at every wavelength in LAMS, room temperature."""
    T0 = np.full((dev.nx, dev.nz), dev.p.T0)
    Rc = dev._reflectance_col(X, T0, LAMS[:, None])                    # (n_lambda, ncol)
    return (Rc * dev.dx_p).sum(1) / dev.dx_p.sum()


def _spec_job(args):
    d, dd, P, w = args[:4]
    width = CL.W_GRID[w] if len(args) == 4 else args[4]          # (d, dd, P, w[, width]): w is then a label
    dev = Device(G.device_params(dd))
    X1 = np.ones((dev.nxp, dev.nzp))
    ev = G.run_event(dev, CL.rows_for(width, P), X1)
    X = ev["X_final"]
    return (d, w, ev["Xf_mean"], ev["R_final"], spectrum(dev, X), spectrum(dev, X1), spectrum(dev, 0 * X1),
            X.astype(np.float32))


def spectra_path(n, kind="spectra"):
    return os.path.join(CL.OUT, f"readout_{kind}_{CL.tag(n)}.npz")


NE = 131                                                                # bayes_program.NE
AMP_RANGE = (60, 211)       # pulse_knobs.A_GRID indices (1.0-1.375x): every device's X crosses 0.85 .. 0.05 inside


def _onset_job(args):
    dd, width = args
    return G.Onset(Device(G.device_params(dict(dd, **CL.NOMINAL))))(width)


def spectra(n, workers, kind="spectra"):
    assert CL.SPLIT == "test" or kind in ("curves",) or kind.startswith("grid_"), \
        "pulse_knobs.json lists runs of the test devices only"
    devs = CL.test_devices(n)
    info = json.load(open(os.path.join(CL.OUT, f"long_{CL.tag(n)}.json")))
    pk = json.load(open(os.path.join(HERE, "results", "pulse_knobs.json")))
    if kind == "curves":
        jobs = [(d, devs[d][1], info[d]["P"], w) for d in range(n) for w in range(NE)]
    elif kind.startswith("amp_") or kind.startswith("grid_amp_"):      # pulse_knobs.py's amplitude knobs
        import pulse_knobs as PKN
        knob = kind.replace("grid_", "")
        _, grid, width = PKN.KNOBS[knob]
        with ProcessPoolExecutor(workers) as ex:
            P1 = list(ex.map(_onset_job, [(devs[d][1], width) for d in range(n)]))
        idx = ([list(range(*AMP_RANGE))] * n if kind.startswith("grid_")
               else [[i for i, _ in pk["per_device"][f"{d}_{knob}"]["runs"]] for d in range(n)])
        jobs = [(d, devs[d][1], grid[i] * P1[d], int(i), width) for d in range(n) for i in idx[d]]
        json.dump(dict(P1=P1, width=width), open(spectra_path(n, kind).replace(".npz", "_P1.json"), "w"))
    else:
        jobs = [(d, devs[d][1], info[d]["P"], int(w)) for d in range(n) for w, _ in pk["per_device"][f"{d}_width"]["runs"]]
    path = spectra_path(n, kind)
    out, t0 = [], time.time()
    with ProcessPoolExecutor(workers) as ex:
        for k, r in enumerate(ex.map(_spec_job, jobs, chunksize=2)):
            out.append(r)
            if (k + 1) % 200 == 0:
                print(f"  {k + 1} / {len(jobs)} ({time.time() - t0:.0f} s)", flush=True)
    Xf = [r[7] for r in out]
    np.savez(path, lam=LAMS, dev=np.array([r[0] for r in out]), w=np.array([r[1] for r in out]),
             X=np.array([r[2] for r in out]), R1550=np.array([r[3] for r in out]),
             R=np.stack([r[4] for r in out]), Rc=np.stack([r[5] for r in out]), Ra=np.stack([r[6] for r in out]),
             Xf_shape=np.array([x.shape for x in Xf]), Xf_flat=np.concatenate([x.ravel() for x in Xf]))
    print(f"{len(jobs)} simulations ({time.time() - t0:.0f} s) -> {path}")


KNOWN = ["W", "L_heater", "t_box", "t_si", "t_ox", "t_pcm", "t_alox", "t_sin", "pcm_frac", "R_sheet"]
BAND_NM = list(range(600, 1701, 100))                                   # gen_dataset_v2.BAND on the 10 nm grid
READOUTS = {"1550 nm": [1550], "camera band (mean)": "band", "1310 + 1550": [1310, 1550],
            "4 lasers 1310/1450/1550/1620": [1310, 1450, 1550, 1620],
            "spectrometer 1260-1680": list(range(1260, 1681, 10)), "600-1700 nm": list(range(600, 1701, 10))}
THICK = ((50, 100), (100, 200), (200, 400))


def analyze(n, sig=0.005, seed=0):
    from scipy.stats import spearmanr
    from sklearn.ensemble import HistGradientBoostingRegressor
    from sklearn.model_selection import GroupKFold
    d = np.load(spectra_path(n))
    lam = np.round(d["lam"] * 1e9).astype(int)
    dev, X, R, Rc, Ra = d["dev"], d["X"], d["R"], d["Rc"], d["Ra"]
    devs = CL.test_devices(n)
    geo = np.log(np.array([[devs[k][1][c] for c in KNOWN] for k in range(n)]))
    tpcm = np.exp(geo[:, KNOWN.index("t_pcm")]) * 1e9
    tbin = {f"{lo}-{hi} nm": (tpcm >= lo) & (tpcm < hi) for lo, hi in THICK}

    def feat(A, which):
        return A[:, np.isin(lam, BAND_NM)].mean(1, keepdims=True) if which == "band" else A[:, np.isin(lam, which)]

    def by_thick(v_dev):
        return {b: float(np.median(v_dev[m])) for b, m in tbin.items()}

    out = dict(devices=n, states=len(X), noise=sig, monotone={}, separability={}, estimate={})
    print(f"{len(X)} states on {n} devices; readout noise {sig}")
    for name in ("1550 nm", "camera band (mean)"):           # 1. monotone in X?
        F = feat(R, READOUTS[name])[:, 0]
        nm, rho, err = np.zeros(n), np.zeros(n), []
        for k in range(n):
            m = dev == k
            o = np.argsort(X[m])
            x, r = X[m][o], F[m][o]
            tv = np.abs(np.diff(r)).sum()
            nm[k] = (tv - abs(r[-1] - r[0])) / max(tv, 1e-9)    # share of the travel that goes backwards
            rho[k] = spearmanr(x, r).correlation
            xh = x[0] + (r - r[0]) / (r[-1] - r[0]) * (x[-1] - x[0]) if abs(r[-1] - r[0]) > 1e-6 else np.nan * r
            err.append(np.abs(np.clip(xh, 0, 1) - x))           # two-point (crystalline, amorphous) linear X
        e_dev = [float(np.mean(e > 0.1)) for e in err]
        out["monotone"][name] = dict(
            nonmono_median=float(np.median(nm)), devices_nonmono=float(np.mean(nm > 0.1)),
            rho_t_pcm=float(spearmanr(tpcm, nm).correlation), nonmono_by_thick=by_thick(nm),
            twopoint_err_median_by_thick={b: float(np.median(np.concatenate([err[k] for k in np.where(m)[0]])))
                                          for b, m in tbin.items()},
            twopoint_err_gt01_by_thick={b: float(np.mean(np.concatenate([err[k] for k in np.where(m)[0]]) > 0.1))
                                        for b, m in tbin.items()})
        print(f"  {name}: travel backwards median {np.median(nm):.2f}, devices > 0.1 {np.mean(nm > 0.1):.2f}, "
              f"rho(t_pcm) {out['monotone'][name]['rho_t_pcm']:+.2f}; two-point X error > 0.1 by thickness "
              + " ".join(f"{b} {v:.2f}" for b, v in out["monotone"][name]["twopoint_err_gt01_by_thick"].items()))
    for name, wh in READOUTS.items():                          # 2. separable along a device's trajectory?
        F = feat(R, wh)
        bad, pairs, conf = np.zeros(n, bool), 0, 0
        for k in range(n):
            m = np.where(dev == k)[0]
            far = np.triu(np.abs(X[m][:, None] - X[m][None]) > 0.2, 1)
            close = np.abs(F[m][:, None] - F[m][None]).max(-1) < 0.01
            pairs, conf, bad[k] = pairs + far.sum(), conf + (far & close).sum(), (far & close).any()
        out["separability"][name] = dict(pairs=float(conf / pairs), devices=float(bad.mean()),
                                         devices_by_thick={b: float(bad[m].mean()) for b, m in tbin.items()})
        print(f"  {name:30s} |dX| > 0.2 read within 0.01: pairs {conf / pairs:.3f}, devices {bad.mean():.2f}")
    rng = np.random.default_rng(seed)                          # 3. X on unseen devices
    for ref in ("crystalline", "crystalline + amorphous"):
        for name, wh in READOUTS.items():
            if ref != "crystalline" and name in ("camera band (mean)", "600-1700 nm"):
                continue
            Fr, Fc, Fa = (feat(A, wh) + rng.normal(0, sig, feat(A, wh).shape) for A in (R, Rc, Ra))
            Z = [Fr, Fc, Fr - Fc]
            if ref != "crystalline":
                Z += [Fa, (Fr - Fa) / np.where(np.abs(Fc - Fa) < 0.01, 0.01, Fc - Fa)]
            Z = np.hstack(Z + [geo[dev]])
            Xh = np.zeros_like(X)
            for tr, te in GroupKFold(5).split(Z, X, dev):
                m = HistGradientBoostingRegressor(max_iter=400, learning_rate=0.05, random_state=0)
                Xh[te] = np.clip(m.fit(Z[tr], X[tr]).predict(Z[te]), 0, 1)
            e = np.abs(Xh - X)
            mid = (X > 0.15) & (X < 0.85)
            row = dict(err_median=float(np.median(e)), gt01=float(np.mean(e > 0.1)),
                       mid_err_median=float(np.median(e[mid])), mid_gt01=float(np.mean(e[mid] > 0.1)),
                       gt01_by_thick={b: float(np.mean(e[np.isin(dev, np.where(m)[0])] > 0.1)) for b, m in tbin.items()})
            out["estimate"][f"{name} | {ref}"] = row
            print(f"  {name:30s} ref {ref:24s} |err| median {row['err_median']:.3f}, > 0.1 on {row['gt01']:.2f} "
                  f"(0.15 < X < 0.85: {row['mid_err_median']:.3f}, {row['mid_gt01']:.2f}); > 0.1 by thickness "
                  + " ".join(f"{v:.2f}" for v in row["gt01_by_thick"].values()))
    path = os.path.join(HERE, "results", "readout_analysis.json")
    json.dump(out, open(path, "w"), indent=1)
    print("->", path)


def compare(n, knobs=("width", "amp_20us", "amp_2us")):
    from scipy.stats import spearmanr
    devs = CL.test_devices(n)
    tpcm = np.array([devs[k][1]["t_pcm"] for k in range(n)]) * 1e9
    out = {}
    for knob in knobs:
        path = spectra_path(n, "spectra" if knob == "width" else knob)
        if not os.path.exists(path):
            continue
        d = np.load(path)
        lam = np.round(d["lam"] * 1e9).astype(int)
        dev, X = d["dev"], d["X"]
        off = np.concatenate([[0], np.cumsum(d["Xf_shape"].prod(1))])
        layered = np.full(len(X), np.nan)              # share of switched columns that are layered
        for i in np.where((X > 0.1) & (X < 0.9))[0]:
            M = d["Xf_flat"][off[i]:off[i + 1]].reshape(d["Xf_shape"][i])
            sw = M.min(1) < 0.5                       # columns with some amorphous material
            layered[i] = np.mean(M[sw].max(1) > 0.5) if sw.any() else np.nan
        row = dict(states=len(X), partial=int(np.sum((X > 0.1) & (X < 0.9))),
                   layered_columns_median=float(np.nanmedian(layered)))
        for rname, R in (("1550 nm", d["R1550"]), ("camera band", d["R"][:, np.isin(lam, BAND_NM)].mean(1))):
            nm, err = np.full(n, np.nan), [np.array([])] * n
            for k in range(n):
                m = dev == k
                if m.sum() < 3:
                    continue
                o = np.argsort(X[m])
                x, r = X[m][o], R[m][o]
                tv = np.abs(np.diff(r)).sum()
                nm[k] = (tv - abs(r[-1] - r[0])) / max(tv, 1e-9)
                if x[0] < 0.05 and x[-1] > 0.95 and abs(r[-1] - r[0]) > 1e-6:   # both ends reached
                    xh = x[0] + (r - r[0]) / (r[-1] - r[0]) * (x[-1] - x[0])
                    err[k] = np.abs(np.clip(xh, 0, 1) - x)[(x > 0.1) & (x < 0.9)]
            bins = {f"{lo}-{hi} nm": np.where((tpcm >= lo) & (tpcm < hi))[0] for lo, hi in THICK}
            e_all = np.concatenate(err)
            row[rname] = dict(
                devices=int(np.isfinite(nm).sum()), nonmono_median=float(np.nanmedian(nm)),
                devices_nonmono=float(np.nanmean(nm > 0.1)), twopoint_partial_err_median=float(np.median(e_all)),
                twopoint_partial_gt01=float(np.mean(e_all > 0.1)),
                twopoint_partial_gt01_by_thick={b: float(np.mean(np.concatenate([err[k] for k in ix]) > 0.1))
                                                for b, ix in bins.items()})
        out[knob] = row
        print(f"{knob:9s}: {row['states']} states ({row['partial']} partial); layered share of switched columns, "
              f"median {row['layered_columns_median']:.2f}")
        for rname in ("1550 nm", "camera band"):
            r = row[rname]
            print(f"   {rname:11s} non-monotone on {r['devices_nonmono']:.2f} of {r['devices']} devices "
                  f"(travel backwards median {r['nonmono_median']:.2f}); two-point X error on partial states: "
                  f"median {r['twopoint_partial_err_median']:.3f}, > 0.1 on {r['twopoint_partial_gt01']:.2f} "
                  f"[{' '.join(f'{b} {v:.2f}' for b, v in r['twopoint_partial_gt01_by_thick'].items())}]")
    json.dump(out, open(os.path.join(HERE, "results", "readout_knobs.json"), "w"), indent=1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["sweep", "spectra", "curves", "knob", "analyze", "compare"])
    ap.add_argument("--knob", default="amp_20us")
    ap.add_argument("--devices", type=int, default=120)
    ap.add_argument("--workers", type=int, default=22)
    ap.add_argument("--split", choices=tuple(CL.SPLIT_CHAIN), default="test")
    args = ap.parse_args()
    CL.SPLIT = args.split
    if args.cmd == "sweep":
        sweep(args.devices, args.workers)
    elif args.cmd in ("spectra", "curves"):
        spectra(args.devices, args.workers, args.cmd)
    elif args.cmd == "knob":
        spectra(args.devices, args.workers, args.knob)
    elif args.cmd == "compare":
        compare(args.devices)
    elif args.cmd == "analyze":
        analyze(args.devices)


if __name__ == "__main__":
    main()
