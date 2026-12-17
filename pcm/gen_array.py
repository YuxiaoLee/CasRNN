"""Array dataset: rows of strip pixels programmed by concurrent firing (pcm_array.ArrayDevice).

Each device is a chain of dataset v2 (its stack and hidden material) with the heater width resampled
log-uniform in W_RANGE, since wide heaters barely couple. It holds one row of N_PIX pixels at one gap,
log-uniform in GAP_RANGE, and runs a chain of EVENTS events. In each event a random subset of pixels is
erased and fired together with 20 us pulses at their own amplitudes. The erase is a SET back to the fully
crystalline state; it is assumed clean, since a ~10 ms SET keeps its neighbours below ~500 K, where
crystallization is negligible. The other pixels keep the state the previous events left them in. This is
one round of row-concurrent programming.

Amplitudes are in units of the nominal-material 20 us onset (closed_loop.amplitude convention, as the
amp_20us knob of pulse_knobs.py) and lie on its 0.25 % grid. A level is reached only within ~+-2 % of a
pixel's threshold, and concurrent neighbours move that threshold by up to ~30 %, so drives are targeted:
  targeted (P_TARGETED of events): each fired pixel gets a relative drive rho_i: with probability 0.7
     across its transition, U(r_95 - 0.02, r_05 + 0.02), where r_X is the drive (in units of onset_true)
     at which an isolated pixel of this device ends at X (bisection with pcm_sim.Device, ISO_THR), else
     U(0.85, 1.35). The powers solve S_FF P_F = rho_F x
     onset_true x S_iso, where S is the row's linear thermal coupling (pcm_array.response_matrix, mean PCM
     temperature at the pulse end) and S_iso the same quantity for an isolated pixel. Powers are clipped to
     [0.3, 1.6] x onset_true.
  independent (the rest): r = P / onset_true = r0 + d, with r0 ~ U(R0_RANGE) shared by the event and d
     small (N(0, 0.04)) or wide (U(-0.25, 0.25)).

Stored per device shard (data/array_v1/<split>/dev_<chain>.npz): the device parameters (dataset v2 names,
W overridden), gap, the nominal and true onsets, and per event and pixel: fired, A, P, X0_mean, Xf_mean,
Xf_map (pcm_array.to_norm_grid_full, float16), R_final (1550 nm), R_final_band (camera band), T_pcm_peak and
melt_frac. The initial map of event e is the final map of event e - 1 for pixels not fired (fully
crystalline before the first event), and fully crystalline for fired pixels.

Usage:
  taskset -c 0-7,12-31 python -u gen_array.py test
  taskset -c 0-7,12-31 python -u gen_array.py gen --split train --devices 1200 --workers 24
  taskset -c 0-7,12-31 python -u gen_array.py gen --split val --devices 100 --workers 24
  python gen_array.py merge --split train
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np

import closed_loop as CL
import gen_dataset_v2 as G
from pcm_array import ArrayDevice, response_matrix, run_event, to_norm_grid_full
from pcm_sim import Device, Pulse

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "data", "array_v1")
N_PIX, EVENTS = 8, 12
W_RANGE, GAP_RANGE = (5e-6, 25e-6), (1.5e-6, 10e-6)
R0_RANGE, R_CLIP = (0.72, 1.18), (0.55, 1.45)
WIDTH, T_WIN = 20e-6, 61e-6
A_STEP = 0.0025
ISO_THR = (0.95, 0.5, 0.05)
P_TARGETED = 0.75
SPLIT_RES = dict(train=(0, 1, 2, 3, 4, 5, 6, 7), val=(8,), test=(9,))
SEED = 20261216


def split_devices(split, n):
    """Parameter dicts of the first n dataset v2 chains of a split (chain % 10 in SPLIT_RES[split])."""
    d = np.load(CL.DATA_V2)
    meta = json.loads(str(d["meta"]))
    first = (d["event"] == 0) & np.isin(d["chain"] % 10, SPLIT_RES[split])
    chains, devs = d["chain"][first][:n], d["dev"][first][:n]
    return meta["dev_names"], [(int(c), dict(zip(meta["dev_names"], map(float, v)))) for c, v in zip(chains, devs)]


def _logu(rng, lo, hi):
    return float(np.exp(rng.uniform(np.log(lo), np.log(hi))))


def iso_thresholds(dev1, unit, thr=ISO_THR, lo=0.7, hi=1.7, tol=0.002):
    """Drives (in units of unit) at which an isolated pixel first ends at X <= thr, by bisection."""
    cache = {}

    def xf(r):
        if r not in cache:
            cache[r] = float(CL.simulate(dev1, WIDTH, r * unit)["Xf_mean"])
        return cache[r]
    out = []
    for t in thr:
        a = max([r for r, v in cache.items() if v > t], default=lo)
        b = min([r for r, v in cache.items() if v <= t], default=hi)
        while b - a > tol:
            m = 0.5 * (a + b)
            if xf(m) <= t:
                b = m
            else:
                a = m
        out.append(b)
    return np.array(out)


def run_chain(chain, dd, names, out_dir, events=EVENTS):
    rng = np.random.default_rng(SEED + chain)
    dd = dict(dd, W=_logu(rng, *W_RANGE))
    gap = _logu(rng, *GAP_RANGE)
    onset_nom = G.Onset(Device(G.device_params(dict(dd, **CL.NOMINAL))))(WIDTH)
    onset_true = G.Onset(Device(G.device_params(dd)))(WIDTH)
    dev = ArrayDevice(G.device_params(dd), N_PIX, gap)
    P_probe = 0.3 * onset_true
    S = response_matrix(dev, WIDTH, P_probe, CL.T_ON, CL.RISE)
    S_iso = float(response_matrix(ArrayDevice(G.device_params(dd), 1, gap), WIDTH, P_probe, CL.T_ON, CL.RISE)[0, 0])
    r_iso = iso_thresholds(Device(G.device_params(dd)), onset_true)
    r_lo, r_hi = r_iso[0] - 0.02, r_iso[-1] + 0.02
    shape = (events, N_PIX)
    rec = {k: np.zeros(shape) for k in ("A", "P", "X0_mean", "Xf_mean", "R_final", "R_final_band", "T_pcm_peak",
                                        "melt_frac")}
    rec["rho"] = np.full(shape, np.nan)
    rec["r_iso"] = r_iso
    rec["fired"] = np.zeros(shape, dtype=bool)
    rec["targeted"] = np.zeros(events, dtype=bool)
    from gen_dataset import NS, NU
    rec["Xf_map"] = np.zeros(shape + (2 * NS, NU), dtype=np.float16)
    wall = np.zeros(events)
    w = dev.dx_p[:, None] * dev.dz_p[None, :]
    w = w / w.sum()
    X = [np.ones((dev.nxp, dev.nzp)) for _ in range(N_PIX)]
    for e in range(events):
        fired = rng.random(N_PIX) < rng.uniform(0.1, 1.0)
        if not fired.any():
            fired[rng.integers(N_PIX)] = True
        targeted = rng.random() < P_TARGETED
        if targeted:
            rho = np.where(rng.random(N_PIX) < 0.7, rng.uniform(r_lo, r_hi, N_PIX), rng.uniform(0.85, 1.35, N_PIX))
            F = np.where(fired)[0]
            P_F = np.linalg.solve(S[np.ix_(F, F)], rho[F] * onset_true * S_iso)
            r = np.zeros(N_PIX)
            r[F] = np.clip(P_F / onset_true, 0.3, 1.6)
            rec["rho"][e] = np.where(fired, rho, np.nan)
        else:
            r0 = rng.uniform(*R0_RANGE)
            d = np.where(rng.random(N_PIX) < 0.7, rng.normal(0, 0.04, N_PIX), rng.uniform(-0.25, 0.25, N_PIX))
            r = np.clip(r0 + d, *R_CLIP)
        rec["targeted"][e] = targeted
        A = np.where(fired, np.round(r * onset_true / onset_nom / A_STEP) * A_STEP, 0.0)
        P = A * onset_nom
        X0 = [np.ones_like(x) if f else x for x, f in zip(X, fired)]
        pulses = [Pulse.trapezoid(CL.T_ON, CL.RISE, WIDTH, CL.FALL, p) if f else None for p, f in zip(P, fired)]
        ev = run_event(dev, pulses, T_WIN, X0=X0, seed=int(SEED + 1000 * chain + e))
        X = ev["X_final"]
        rec["fired"][e], rec["A"][e], rec["P"][e] = fired, A, P
        rec["X0_mean"][e] = [(x * w).sum() for x in X0]
        rec["Xf_mean"][e] = ev["Xf_mean"]
        rec["R_final"][e] = ev["R_final"]
        rec["R_final_band"][e] = ev["R_final_band"]
        rec["T_pcm_peak"][e] = ev["T_pcm_peak"]
        rec["melt_frac"][e] = ev["melt_frac"]
        rec["Xf_map"][e] = np.stack([to_norm_grid_full(dev, x) for x in X]).astype(np.float16)
        wall[e] = ev["wall"]
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
        tmp = os.path.join(out_dir, f"dev_{chain}.tmp.npz")
        np.savez(tmp, chain=chain, dev=np.array([dd[k] for k in names]), dev_names=np.array(names), gap=gap,
                 onset_nom=onset_nom, onset_true=onset_true, S=S, S_iso=S_iso, wall=wall, **rec)
        os.replace(tmp, os.path.join(out_dir, f"dev_{chain}.npz"))
    return chain, gap, dd["W"], float(wall.sum()), rec


def gen(split, n, workers):
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    names, devs = split_devices(split, n)
    out_dir = os.path.join(OUT, split)
    todo = [(c, dd) for c, dd in devs if not os.path.exists(os.path.join(out_dir, f"dev_{c}.npz"))]
    print(f"{split}: {len(devs)} devices, {len(todo)} to run, {EVENTS} events x {N_PIX} pixels each", flush=True)
    t0 = time.time()
    with ProcessPoolExecutor(workers) as ex:
        futs = [ex.submit(run_chain, c, dd, names, out_dir) for c, dd in todo]
        for k, f in enumerate(as_completed(futs), 1):
            c, gap, W, wall, _ = f.result()
            el = time.time() - t0
            print(f"[{k}/{len(todo)}] chain {c} W {W*1e6:.1f} um gap {gap*1e6:.1f} um  {wall:.0f} s sim"
                  f"  elapsed {el/3600:.2f} h  eta {el/k*(len(todo)-k)/3600:.2f} h", flush=True)


def merge(split):
    files = sorted(glob.glob(os.path.join(OUT, split, "dev_*[0-9].npz")))
    keys = ["fired", "A", "P", "rho", "targeted", "X0_mean", "Xf_mean", "Xf_map", "R_final", "R_final_band",
            "T_pcm_peak", "melt_frac"]
    per_dev = ["chain", "dev", "gap", "onset_nom", "onset_true", "S", "S_iso", "r_iso"]
    parts = {k: [] for k in keys + per_dev}
    for f in files:
        z = np.load(f)
        for k in keys:
            parts[k].append(z[k])
        for k in per_dev:
            parts[k].append(z[k])
        names = [str(s) for s in z["dev_names"]]
    out = {k: np.stack(v) for k, v in parts.items()}
    path = os.path.join(OUT, f"array_{split}.npz")
    np.savez(path, dev_names=np.array(names), **out)
    print(f"wrote {path}: {len(files)} devices, fired fraction {out['fired'].mean():.2f}")


def _test_job(cd):
    return run_chain(*cd, NAMES_TEST, None, events=8)


NAMES_TEST = None


def test(n=4, workers=4):
    """A few devices with 8 events each: timing and how many fired pixels land mid-transition."""
    global NAMES_TEST
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    NAMES_TEST, devs = split_devices("train", n)
    t = time.time()
    with ProcessPoolExecutor(workers) as ex:
        res = list(ex.map(_test_job, devs))
    print(f"{n} devices x 8 events in {time.time()-t:.0f} s")
    for c, gap, W, wall, rec in res:
        f = rec["fired"]
        mid = (rec["Xf_mean"] > 0.05) & (rec["Xf_mean"] < 0.95) & f
        tg = rec["targeted"][:, None] & f
        print(f"chain {c} W {W*1e6:.1f} um gap {gap*1e6:.1f} um  r_iso {np.round(rec['r_iso'], 3)}  sim {wall:.0f} s"
              f"  fired {f.sum()}  mid-transition:"
              f" targeted {mid[tg].mean():.2f} of {tg.sum()}, independent {mid[f & ~tg].mean() if (f & ~tg).any() else float('nan'):.2f}"
              f" of {(f & ~tg).sum()}")
        for e in range(2):
            print("   fired", f[e].astype(int), " rho", np.round(rec["rho"][e], 2), " A", np.round(rec["A"][e], 3),
                  " Xf", np.round(rec["Xf_mean"][e], 2))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["test", "gen", "merge"])
    ap.add_argument("--split", default="train", choices=list(SPLIT_RES))
    ap.add_argument("--devices", type=int, default=1200)
    ap.add_argument("--workers", type=int, default=24)
    a = ap.parse_args()
    if a.cmd == "test":
        test()
    elif a.cmd == "gen":
        gen(a.split, a.devices, a.workers)
    else:
        merge(a.split)
