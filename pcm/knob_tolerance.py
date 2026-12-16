"""How precisely must each knob be set to hit a level? Width knob (end time at 1.15 x onset) against
the 20 us amplitude knob, on the 120 test devices, for reflectance targets (1550 nm, +-10 % of the
contrast, as optical_program.py) and X targets (+-0.1).

  * relative grid step at the targets, and the hit window as a fraction of the knob value
    (curves upsampled 20x by linear interpolation);
  * the drive-power error a target tolerates: for the width knob, re-simulate the grid end time
    nearest each target at P x (1 +- 1 %) and take dR/dlnP; for the amplitude knob, the knob is
    the power, dR/dlnA over +-4 grid points (+-1 %). Full window = 2 tol / |slope|.
Writes results/knob_tolerance.json.
"""
import argparse
import json
import os
from multiprocessing import Pool

import numpy as np

import closed_loop as CL
import gen_dataset_v2 as G
import optical_program as OP
import pulse_knobs as PK
import readout as RO
from pcm_sim import Device

HERE = os.path.dirname(os.path.abspath(__file__))
N, UP, EPS = 120, 20, 0.01
THICK = ((50, 100), (100, 200), (200, 400), (0, 1e9))


def load(knob):
    if knob == "width":
        c, gi = np.load(RO.spectra_path(N, "curves")), np.arange(OP.NE)
        kv = CL.W_GRID[gi]
    else:
        c, gi = np.load(RO.spectra_path(N, "grid_" + knob)), np.arange(*RO.AMP_RANGE)
        kv = PK.A_GRID[gi]
    NG = len(gi)
    assert (c["dev"] == np.repeat(np.arange(N), NG)).all() and (c["w"] == np.tile(gi, N)).all()
    Rc = c["Rc"][::NG, np.argmin(np.abs(c["lam"] - 1550e-9))]
    return kv, c["R1550"].reshape(N, NG), c["X"].reshape(N, NG), Rc


def widest(hit):
    idx = np.where(hit)[0]
    runs = np.split(idx, np.where(np.diff(idx) > 1)[0] + 1)
    return max(runs, key=len)


def power_job(args):
    d, dd, ws = args
    dev = Device(G.device_params(dd))
    P = CL.amplitude(dd)[0]
    return d, {w: [(float(r["R_final"]), float(r["Xf_mean"]))
                   for r in (CL.simulate(dev, w, P * (1 + s * EPS)) for s in (-1, 1))] for w in ws}


def lab(lo, hi):
    return f"{lo}-{hi} nm" if hi < 1e8 else "all"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=10)
    a = ap.parse_args()
    devs = CL.test_devices(N)
    tk = np.array([devs[d][1]["t_pcm"] for d in range(N)]) * 1e9
    K = {k: load(k) for k in ("width", "amp_20us")}
    con = {k: K[k][1][:, -1] - K[k][3] for k in K}
    keep = (np.abs(con["width"]) >= 0.05) & (np.abs(con["amp_20us"]) >= 0.05)
    out = dict(devices_kept=int(keep.sum()), eps=EPS, grid_step={}, window={}, power={})
    # grid step and relative window
    for k, (kv, R, X, Rc) in K.items():
        fine = np.linspace(kv[0], kv[-1], (len(kv) - 1) * UP + 1)
        steps, rows = [], []
        for d in np.where(keep)[0]:
            Rf, Xf = np.interp(fine, kv, R[d]), np.interp(fine, kv, X[d])
            for q in OP.LEVELS:
                i = int(np.argmin(np.abs(R[d] - (Rc[d] + q * con[k][d]))))
                steps.append((kv[min(i + 1, len(kv) - 1)] - kv[max(i - 1, 0)]) / 2 / kv[i])
                for kind, hit in (("R", np.abs(Rf - (Rc[d] + q * con[k][d])) <= 0.1 * abs(con[k][d])),
                                  ("X", np.abs(Xf - (1 - q)) <= 0.1)):
                    if hit.any():
                        b = widest(hit)
                        rows.append((tk[d], kind, (fine[1] - fine[0]) * len(b) / fine[b[len(b) // 2]]))
                    else:
                        rows.append((tk[d], kind, 0.0))
        out["grid_step"][k] = dict(median=float(np.median(steps)), p10=float(np.percentile(steps, 10)),
                                   p90=float(np.percentile(steps, 90)))
        out["window"][k] = {kind: {lab(lo, hi): float(np.median([r[2] for r in rows if r[1] == kind and lo <= r[0] < hi]))
                                   for lo, hi in THICK} for kind in ("R", "X")}
        print(f"{k}: relative grid step at the targets median {100 * out['grid_step'][k]['median']:.2f} %; "
              f"relative window median R {100 * out['window'][k]['R']['all']:.2f} %, X {100 * out['window'][k]['X']['all']:.2f} %")
    # tolerated power error
    kvw, Rw, Xw, Rcw = K["width"]
    _, Ra, Xa, Rca = K["amp_20us"]
    lnA = np.log(PK.A_GRID[np.arange(*RO.AMP_RANGE)])
    meta, per_dev = [], {}
    for d in np.where(keep)[0]:
        for kind in ("R", "X"):
            for q in OP.LEVELS:
                i = (int(np.argmin(np.abs(Rw[d] - (Rcw[d] + q * con["width"][d])))) if kind == "R"
                     else int(np.argmin(np.abs(Xw[d] - (1 - q)))))
                meta.append((d, kind, q, float(kvw[i])))
                per_dev.setdefault(d, set()).add(float(kvw[i]))
    print(f"{sum(len(v) for v in per_dev.values())} width-knob points x 2 simulations", flush=True)
    res = {}
    with Pool(a.workers) as pool:
        for d, o in pool.imap_unordered(power_job, [(d, devs[d][1], sorted(ws)) for d, ws in per_dev.items()]):
            res.update({(d, w): v for w, v in o.items()})
    rows = []
    for d, kind, q, w in meta:
        (Rm, Xm), (Rp, Xp) = res[(d, w)]
        if kind == "R":
            tol_w, tol_a = 0.1 * abs(con["width"][d]), 0.1 * abs(con["amp_20us"][d])
            sw = abs(Rp - Rm) / (2 * EPS)
            ia = int(np.argmin(np.abs(Ra[d] - (Rca[d] + q * con["amp_20us"][d]))))
            ya = Ra[d]
        else:
            tol_w = tol_a = 0.1
            sw = abs(Xp - Xm) / (2 * EPS)
            ia = int(np.argmin(np.abs(Xa[d] - (1 - q))))
            ya = Xa[d]
        lo, hi = max(ia - 4, 0), min(ia + 4, len(lnA) - 1)
        sa = abs(ya[hi] - ya[lo]) / (lnA[hi] - lnA[lo])
        rows.append((tk[d], kind, 2 * tol_w / max(sw, 1e-9), 2 * tol_a / max(sa, 1e-9)))
    for kind in ("R", "X"):
        out["power"][kind] = {}
        print(f"\n{kind} targets: tolerated relative power error (full window), median [p25]")
        for lo, hi in THICK:
            rr = np.array([(r[2], r[3]) for r in rows if r[1] == kind and lo <= r[0] < hi])
            row = dict(n=len(rr), width_median=float(np.median(rr[:, 0])), width_p25=float(np.percentile(rr[:, 0], 25)),
                       amp_median=float(np.median(rr[:, 1])), amp_p25=float(np.percentile(rr[:, 1], 25)),
                       ratio_median=float(np.median(rr[:, 1] / rr[:, 0])))
            out["power"][kind][lab(lo, hi)] = row
            print(f"  {lab(lo, hi):11s} n={row['n']:3d}  width {100 * row['width_median']:5.2f} % [{100 * row['width_p25']:.2f}]"
                  f"   amplitude {100 * row['amp_median']:5.2f} % [{100 * row['amp_p25']:.2f}]   ratio {row['ratio_median']:.2f}")
    path = os.path.join(HERE, "results", "knob_tolerance.json")
    json.dump(out, open(path, "w"), indent=1)
    print("->", path)


if __name__ == "__main__":
    main()
