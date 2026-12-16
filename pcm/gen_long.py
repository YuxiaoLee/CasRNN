"""Long-pulse supplement to dataset v2: single 10-34 us pulses from a crystalline film, on training devices.

RESULTS_v2.md Section 17: on the 20 us amplitude knob the latent model's reflectance error (0.02) equals
the target tolerance, and 20 us lies at the edge of dataset v2's single pulses (0.3-20 us). Few v2 events
start crystalline with a 15-20 us pulse near the knob's amplitudes. This adds them, on the training and
validation chains only (chain % 10 <= 8); the test chains, which hold the closed-loop test devices, are
never simulated here.

Each event is the programming pulse of closed_loop.py / pulse_knobs.py: one rectangular pulse starting at
T_ON with 20 ns edges, width uniform in 10-34 us (the 50 us window keeps >= 14 us of cooling), amplitude
A x the onset of that width for the *nominal* material (true geometry and electrics, as the knob uses),
A uniform in 1.0-1.35 (the knob spans 1.0-1.375; on the test devices X = 0.5 falls at 1.04-1.25 and the
partial range is ~5 % of A wide). A does not depend on the hidden material, as in the programming loop:
sampling near each device's true transition would let the drive carry the material, as the TCR did in
Section 12. Events are numbered 6.. after the chain's v2 events.

Usage (pin the cores; one thread per worker):
  OMP_NUM_THREADS=1 taskset -c 0-7,12-31 python -u gen_long.py test
  OMP_NUM_THREADS=1 taskset -c 0-7,12-31 python -u gen_long.py gen --workers 24
  python gen_long.py merge          # v2 + supplement -> data/v2_long/pcm_switch_v2long.npz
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
from pcm_sim import Device

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "data", "v2_long")
MERGED = os.path.join(OUT, "pcm_switch_v2long.npz")
EVENTS, SEED = 8, 20261215
W_RANGE, A_RANGE = (10e-6, 34e-6), (1.0, 1.35)
FAMILY = "amp_long"


def train_val_devices():
    """(chain, parameter dict) of every training and validation chain of dataset v2."""
    d = np.load(CL.DATA_V2)
    meta = json.loads(str(d["meta"]))
    first = (d["event"] == 0) & (d["chain"] % 10 <= 8)
    return [(int(c), dict(zip(meta["dev_names"], map(float, v)))) for c, v in zip(d["chain"][first], d["dev"][first])]


def run_device(c, dd, family_idx):
    dev = Device(G.device_params(dd))
    on_nom = G.Onset(Device(G.device_params(dict(dd, **CL.NOMINAL))))
    rng = np.random.default_rng([SEED, c])
    recs = []
    for k in range(EVENTS):
        width = round(float(rng.uniform(*W_RANGE)) / 1e-7) * 1e-7
        A = float(rng.uniform(*A_RANGE))
        P = A * on_nom(width)
        rec = CL.simulate(dev, width, P)
        rec["pulses"][0, 5] = A
        rec.update(chain=c, event=G.EVENTS_PER_CHAIN + k, family=family_idx,
                   dev=np.array([dd[n] for n in G.DEV_NAMES]))
        recs.append(rec)
    return recs


def _job(args):
    items, path, family_idx = args
    t0, recs = time.time(), []
    for c, dd in items:
        recs.extend(run_device(c, dd, family_idx))
    tmp = path + ".tmp.npz"
    CL.save_records(recs, tmp)
    os.replace(tmp, path)
    return path, len(recs), time.time() - t0


def generate(workers, per_shard=10, limit=None):
    devs = train_val_devices()[:limit]
    fam = len(G.FAMILIES) + 1                     # after FAMILIES + ["incremental"]
    os.makedirs(os.path.join(OUT, "shards"), exist_ok=True)
    jobs = []
    for s in range(0, len(devs), per_shard):
        path = os.path.join(OUT, "shards", f"shard_{s:05d}.npz")
        if not os.path.exists(path):
            jobs.append((devs[s:s + per_shard], path, fam))
    print(f"{len(devs)} devices x {EVENTS} events; {len(jobs)} shards to run on {workers} workers", flush=True)
    t0, done = time.time(), 0
    with ProcessPoolExecutor(workers) as ex:
        for f in as_completed([ex.submit(_job, j) for j in jobs]):
            f.result()
            done += 1
            if done % 10 == 0 or done == len(jobs):
                el = time.time() - t0
                print(f"  {done}/{len(jobs)} shards, {el / 60:.1f} min, ETA {el / done * (len(jobs) - done) / 60:.1f} min",
                      flush=True)


def merge():
    base = np.load(CL.DATA_V2)
    meta = json.loads(str(base["meta"]))
    parts = [dict(np.load(f)) for f in sorted(glob.glob(os.path.join(OUT, "shards", "shard_*.npz")))]
    keys = [k for k in base.files if k != "meta"]
    new = {k: np.concatenate([p[k] for p in parts]) for k in keys}
    assert (new["chain"] % 10 <= 8).all(), "test chains in the supplement"
    out = {k: np.concatenate([base[k], new[k].astype(base[k].dtype)]) for k in keys}
    meta["families"] = meta["families"] + [FAMILY]
    meta["note"] += f"; + gen_long.py: {len(new['chain'])} single 10-34 us pulses from crystalline on train/val chains"
    np.savez_compressed(MERGED, meta=json.dumps(meta), **out)
    dX = new["Xf_mean"] - new["X0_mean"]
    print(f"supplement: {len(new['chain'])} events on {len(np.unique(new['chain']))} chains; "
          f"unchanged |dX|<0.02 {np.mean(np.abs(dX) < 0.02) * 100:.0f} %, partial 0.1<Xf<0.9 "
          f"{np.mean((new['Xf_mean'] > 0.1) & (new['Xf_mean'] < 0.9)) * 100:.0f} %, full RESET Xf<0.05 "
          f"{np.mean(new['Xf_mean'] < 0.05) * 100:.0f} %; unsettled {(~new['settled'].astype(bool)).sum()}")
    print(f"merged {len(out['chain'])} events -> {MERGED}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["test", "gen", "merge"])
    ap.add_argument("--workers", type=int, default=24)
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args()
    if args.cmd == "test":
        t0 = time.time()
        for c, dd in train_val_devices()[:2]:
            for r in run_device(c, dd, len(G.FAMILIES) + 1):
                p = r["pulses"][0]
                print(f"chain {c} ev {r['event']}: W {dd['W'] * 1e6:5.1f} um GSST {dd['t_pcm'] * 1e9:3.0f} nm | "
                      f"width {p[2] * 1e6:4.1f} us A {p[5]:.2f} -> Xf {r['Xf_mean']:.2f}, melt {r['melt_frac']:.2f}, "
                      f"Tpeak {r['T_pcm_peak']:5.0f} K, {r['wall']:.1f} s")
        print(f"total {time.time() - t0:.0f} s")
    elif args.cmd == "gen":
        generate(args.workers, limit=args.limit)
    else:
        merge()


if __name__ == "__main__":
    main()
