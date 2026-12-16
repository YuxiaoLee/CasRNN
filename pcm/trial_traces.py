"""What a trial pulse shows while it runs: the in-pulse traces on the 20 us amplitude grid.

RESULTS_v2.md Section 18: on a fresh device, model-based programming loses most of its trials on the first
level, because the device's transition sits somewhere in a ~6 % band of drive amplitude and the final
reading of a trial only says "not yet / too far" when the film ends up unchanged or fully amorphous. The
traces during a trial (heater temperature from the known TCR, heater current, reflectance at 1550 nm and in
the camera band) may show the transition even then. This script stores them as the truth, for the same
120 test devices and 151 amplitudes as `readout.py knob --knob grid_amp_20us`.

Usage: OMP_NUM_THREADS=1 taskset -c 0-7,12-31 python -u trial_traces.py sim --workers 24
Writes data/closed_loop/trial_traces_amp_20us_<n>.npz: trace (n*151, NT, len(gen_dataset_v2.CHANNELS)) float16 on the
dataset's 0.1 us grid, dev, w (pulse_knobs.A_GRID index), Xf_mean, R_final.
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
import pulse_knobs as PKN
import readout as RO
from pcm_sim import Device

KNOB = "amp_20us"


def path(n):
    return os.path.join(CL.OUT, f"trial_traces_{KNOB}_{n}.npz")


def _job(args):
    d, dd, P, i, width = args
    dev = Device(G.device_params(dd))
    ev = G.run_event(dev, CL.rows_for(width, P), np.ones((dev.nxp, dev.nzp)))
    return d, i, ev["trace"].astype(np.float16), ev["Xf_mean"], ev["R_final"]


def sim(n, workers):
    devs = CL.test_devices(n)
    p1 = json.load(open(RO.spectra_path(n, "grid_" + KNOB).replace(".npz", "_P1.json")))   # readout.py's onsets
    _, grid, width = PKN.KNOBS[KNOB]
    assert abs(p1["width"] - width) < 1e-12
    jobs = [(d, devs[d][1], grid[i] * p1["P1"][d], i, width) for d in range(n) for i in range(*RO.AMP_RANGE)]
    out, t0 = [], time.time()
    with ProcessPoolExecutor(workers) as ex:
        for k, r in enumerate(ex.map(_job, jobs, chunksize=2)):
            out.append(r)
            if (k + 1) % 1000 == 0:
                print(f"  {k + 1} / {len(jobs)} ({time.time() - t0:.0f} s)", flush=True)
    tmp = path(n) + ".tmp.npz"
    np.savez_compressed(tmp, trace=np.stack([r[2] for r in out]), dev=np.array([r[0] for r in out]),
                        w=np.array([r[1] for r in out]), Xf_mean=np.array([r[3] for r in out]),
                        R_final=np.array([r[4] for r in out]), trace_names=np.array(G.CHANNELS))
    os.replace(tmp, path(n))
    print(f"-> {path(n)} ({time.time() - t0:.0f} s)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("sim", "test"))
    ap.add_argument("--devices", type=int, default=120)
    ap.add_argument("--workers", type=int, default=24)
    a = ap.parse_args()
    if a.cmd == "test":                  # two amplitudes of one device, against the stored final X
        devs = CL.test_devices(1)
        p1 = json.load(open(RO.spectra_path(120, "grid_" + KNOB).replace(".npz", "_P1.json")))
        _, grid, width = PKN.KNOBS[KNOB]
        g = np.load(RO.spectra_path(120, "grid_" + KNOB))
        for i in (RO.AMP_RANGE[0], RO.AMP_RANGE[0] + 75):
            t0 = time.time()
            d, _, tr, xf, rf = _job((0, devs[0][1], grid[i] * p1["P1"][0], i, width))
            ref = g["X"][(g["dev"] == 0) & (g["w"] == i)]
            print(f"  A index {i}: trace {tr.shape}, Xf {xf:.4f} (readout grid {float(ref[0]):.4f}), {time.time() - t0:.1f} s")
        return
    sim(a.devices, a.workers)


if __name__ == "__main__":
    main()
