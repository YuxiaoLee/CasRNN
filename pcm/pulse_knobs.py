"""Which pulse knob makes multilevel programming tolerant of the hidden material parameters?

closed_loop.py and program_verify.py set a level with the pulse end time at a fixed amplitude, and
X_final(end time) is nearly a step whose position the hidden parameters move (RESULTS_v2.md, Sections
8-9). This compares three knobs on the same test devices with the simulator alone (no learned model):
  width      end time on closed_loop.W_GRID at 1.15 x the nominal 5 us onset (the knob used so far)
  amp_<w>    amplitude of a pulse of fixed width w = 20 us (quasi-steady), 5, 2 or 0.5 us
Amplitudes are in units of the nominal-material onset for that pulse width (true geometry and
electrics, as in closed_loop.amplitude), on a 0.25 % grid. For each device and knob, bisection finds the
first grid point where X_final <= thr for every thr in THR (X_final falls as the knob grows).
Reported per knob and level X* (0.25 / 0.5 / 0.75, tolerance +-0.1):
  window    knob span that lands within the tolerance, relative to the knob value at X*
  spread    device-to-device sd of ln(knob value at X*)
  open      fraction of devices hit by the single best setting (no device knowledge at all)
  bisect    trials a model-free bisection over the population range needs, log2(range / window) + 1

Usage: taskset -c 0-7,12-31 python -u pulse_knobs.py [--devices 120] [--workers 22]
Writes results/pulse_knobs.json.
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
from pcm_sim import Device

HERE = CL.HERE
A_GRID = np.round(np.arange(0.85, 1.60 + 1e-9, 0.0025), 6)
KNOBS = {"width": ("width", CL.W_GRID),
         "amp_20us": ("amp", A_GRID, 20e-6),
         "amp_5us": ("amp", A_GRID, 5e-6),
         "amp_2us": ("amp", A_GRID, 2e-6),
         "amp_0p5us": ("amp", A_GRID, 0.5e-6)}
THR = (0.85, 0.75, 0.65, 0.6, 0.5, 0.4, 0.35, 0.25, 0.15, 0.05)
LEVELS, TOL, T_OVER = (0.25, 0.5, 0.75), 0.1, 1300.0


def _knob_job(args):
    """Bisection for every threshold on one (device, knob); returns the crossings and all runs."""
    c, dd, knob = args
    spec = KNOBS[knob]
    dev = Device(G.device_params(dd))
    on_nom = G.Onset(Device(G.device_params(dict(dd, **CL.NOMINAL))))
    if spec[0] == "width":
        grid, P_w = spec[1], CL.AMP * on_nom(CL.REF_W)
        pulse = lambda i: (grid[i], P_w)
    else:
        grid, width = spec[1], spec[2]
        P1 = on_nom(width)
        pulse = lambda i: (width, grid[i] * P1)
    runs = {}

    def run(i):
        if i not in runs:
            r = CL.simulate(dev, *pulse(i))
            runs[i] = (float(r["Xf_mean"]), float(max(r["T_pcm_peak"], r["T_heater_peak"])))
        return runs[i][0]

    n = len(grid)
    cross = {}
    for thr in THR:                                       # first index with X <= thr, n if none
        lo = max([i for i, v in runs.items() if v[0] > thr], default=-1)
        hi = min([i for i, v in runs.items() if v[0] <= thr], default=n)
        if hi == n and lo < n - 1:
            if run(n - 1) > thr:
                cross[thr] = n
                continue
            hi = n - 1
        if lo == -1 and hi > 0:
            if run(0) <= thr:
                cross[thr] = 0
                continue
            lo = 0
        while hi - lo > 1:
            mid = (lo + hi) // 2
            if run(mid) <= thr:
                hi = mid
            else:
                lo = mid
        cross[thr] = hi
    return c, knob, cross, sorted(runs.items())


def summarize(res, n):
    out = {}
    for knob, spec in KNOBS.items():
        grid = spec[1]
        N = len(grid)
        cr = [res[(d, knob)]["cross"] for d in range(n)]
        rows = {}
        for X in LEVELS:
            a = np.array([cr[d][round(X + TOL, 2)] for d in range(n)])
            b = np.array([cr[d][round(X - TOL, 2)] for d in range(n)])
            c = np.array([cr[d][X] for d in range(n)])
            ok = (b < N) & (a < N)
            g = lambda i: grid[np.minimum(i, N - 1)]
            win = np.where(ok, (g(b) - g(a)) / g(c), np.nan)
            spread = float(np.std(np.log(g(c[ok])))) if ok.sum() > 2 else float("nan")
            cover = np.array([((a <= i) & (i < b)).sum() for i in range(N)])
            rng = float(g(c[ok]).max() - g(c[ok]).min()) if ok.any() else float("nan")
            step = grid[1] - grid[0]
            win_abs = np.maximum(np.where(ok, g(b) - g(a), np.nan), step)
            rows[X] = dict(reachable=float(ok.mean()), window_rel_median=float(np.nanmedian(win)),
                           window_rel_p10=float(np.nanpercentile(win, 10)),
                           window_zero=float(np.nanmean(np.where(ok, b <= a, np.nan))),
                           spread_ln=spread, ratio=float(np.nanmedian(win)) / spread,
                           knob_median=float(np.median(g(c[ok]))) if ok.any() else None,
                           open_hit=float(cover.max() / n), open_best=float(grid[int(cover.argmax())]),
                           bisect_trials=float(np.nanmedian(np.log2(np.maximum(rng / win_abs, 1.0)) + 1)))
        r0 = np.array([cr[d][0.05] for d in range(n)])
        okr = r0 < N
        Tp = [dict(res[(d, knob)]["runs"]).get(int(r0[d]), (np.nan, np.nan))[1] if okr[d] else np.nan
              for d in range(n)]
        rows["reset"] = dict(reachable=float(okr.mean()),
                             knob_p50=float(np.median(grid[r0[okr]])) if okr.any() else None,
                             knob_p95=float(np.percentile(grid[r0[okr]], 95)) if okr.any() else None,
                             spread_ln=float(np.std(np.log(grid[r0[okr]]))) if okr.sum() > 2 else None,
                             peak_T_at_reset=float(np.nanmedian(Tp)))
        n_runs = [len(res[(d, knob)]["runs"]) for d in range(n)]
        nonmono = 0
        for d in range(n):
            xs = [v[0] for _, v in res[(d, knob)]["runs"]]
            nonmono += any(xs[j] > xs[i] + 0.05 for i in range(len(xs)) for j in range(i + 1, len(xs)))
        over = np.mean([any(v[1] > T_OVER for _, v in res[(d, knob)]["runs"]) for d in range(n)])
        out[knob] = dict(levels={str(k): v for k, v in rows.items()}, runs_per_device=float(np.mean(n_runs)),
                         nonmonotone_devices=int(nonmono), any_overdrive_in_scan=float(over))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--devices", type=int, default=120)
    ap.add_argument("--workers", type=int, default=22)
    args = ap.parse_args()
    n, t0 = args.devices, time.time()
    assert CL.T_ON + max([v[2] for v in KNOBS.values() if len(v) > 2] + [CL.W_GRID[-1]]) < G.T_WIN
    devs = CL.test_devices(n)
    jobs = [(c, dd, k) for k in KNOBS for c, dd in devs]
    idx = {c: d for d, (c, _) in enumerate(devs)}
    res = {}
    with ProcessPoolExecutor(args.workers) as ex:
        for j, (c, knob, cross, runs) in enumerate(ex.map(_knob_job, jobs, chunksize=1)):
            res[(idx[c], knob)] = dict(cross=cross, runs=runs)
            if (j + 1) % max(1, len(jobs) // 12) == 0:
                print(f"{j + 1}/{len(jobs)} device-knob scans ({time.time() - t0:.0f} s)", flush=True)
    S = summarize(res, n)
    for knob, s in S.items():
        print(f"\n{knob}: {s['runs_per_device']:.1f} runs/device, non-monotone {s['nonmonotone_devices']}, "
              f"overdrive somewhere in scan {s['any_overdrive_in_scan']:.2f}")
        print("  X*    reach  window(med/p10)  zero-win  spread  ratio  open-hit  best    bisect")
        for X in LEVELS:
            r = s["levels"][str(X)]
            print(f"  {X:.2f}  {r['reachable']:.2f}   {r['window_rel_median']:.3f}/{r['window_rel_p10']:.3f}"
                  f"      {r['window_zero']:.2f}    {r['spread_ln']:.3f}   {r['ratio']:.2f}   {r['open_hit']:.2f}"
                  f"    {r['open_best']:.4g}   {r['bisect_trials']:.1f}")
        r = s["levels"]["reset"]
        print(f"  reset reach {r['reachable']:.2f}  p50 {r['knob_p50']}  p95 {r['knob_p95']}  "
              f"spread {r['spread_ln']}  peak T at reset {r['peak_T_at_reset']:.0f} K")
    json.dump(dict(devices=n, tol=TOL, a_grid=[float(A_GRID[0]), float(A_GRID[-1]), 0.0025],
                   knobs={k: dict(kind=v[0], width=(v[2] if len(v) > 2 else None)) for k, v in KNOBS.items()},
                   summary=S, per_device={f"{d}_{k}": dict(cross={str(t): int(i) for t, i in v["cross"].items()},
                                                          runs=v["runs"]) for (d, k), v in res.items()}),
              open(os.path.join(HERE, "results", "pulse_knobs.json"), "w"), indent=1)
    print(f"\ndone ({time.time() - t0:.0f} s)")


if __name__ == "__main__":
    main()
