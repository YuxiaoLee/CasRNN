"""Static calibration runs for the physics baseline (tvds_tcmt.py): for each test geometry, the
same probe with carriers held fixed in the upper strip from t = 0 at CAL_DN levels, 3 ps each.
These are what a calibrated quasi-static TCMT costs per structure, on top of the dynamic runs.

    python tvds_cal.py work [--geos 9 19 ...] [--worker i --nworkers n]
    python tvds_cal.py status
"""
import argparse
import json
import os
import sys
import time
import traceback

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)
import lum_common as lc                                    # noqa: E402
import screen2d                                            # noqa: E402
from screen2d import run_engine                            # noqa: E402
import tvds                                                # noqa: E402

OUT = os.path.join(HERE, 'runs', 'tvds_cal')
CAL_DN = (0.0, -0.01, -0.02, -0.03, -0.04, -0.06, -0.08)
T_CAL = 3e-12


def test_geos():
    return [g for g in range(tvds.N_GEO) if tvds.split_of(g) == 'test']


def path_of(g, k):
    return os.path.join(OUT, f'g{g:03d}_L{k}.npz')


def simulate(g, k):
    path = path_of(g, k)
    if os.path.exists(path):
        return None
    geo = tvds.sample_geometry(g)
    s = dict(dn_tot=CAL_DN[k], f1=1.0, t1=0.0, tau1=0.0, t2=0.0, tau2=0.0)
    fdtd = lc.open_fdtd()
    try:
        t0 = time.time()
        tvds.build(fdtd, geo, s, t_end=T_CAL)
        fsp = os.path.join(OUT, f'g{g:03d}_L{k}.fsp')
        run_engine(fdtd, fsp)
        t, _ = lc.time_trace(fdtd, 'out', 'Ez')
        kk = max(1, int(round(tvds.STORE_DT / np.diff(t).mean())))
        out = dict(t=t[::kk])
        for name in tvds.MONITORS:
            out[name] = lc.time_trace(fdtd, name, 'Ez')[1][::kk].astype(np.float32)
        wall = time.time() - t0
    finally:
        fdtd.close()
    tmp = path[:-4] + '.tmp.npz'
    np.savez(tmp, wall=wall, geo_id=g, level=k, dn=CAL_DN[k], geo=json.dumps(geo), **out)
    os.replace(tmp, path)
    for f in (os.path.join(OUT, f'g{g:03d}_L{k}.fsp'), os.path.join(OUT, f'g{g:03d}_L{k}_p0.log')):
        if os.path.exists(f):
            os.remove(f)
    return wall


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('stage', choices=['work', 'status'])
    ap.add_argument('--geos', type=int, nargs='+', default=None)
    ap.add_argument('--worker', type=int, default=0)
    ap.add_argument('--nworkers', type=int, default=1)
    a = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    geos = a.geos or test_geos()
    jobs = [(g, k) for g in geos for k in range(len(CAL_DN))]
    if a.stage == 'status':
        done = [j for j in jobs if os.path.exists(path_of(*j))]
        print(f'{len(done)}/{len(jobs)} calibration runs; geometries complete: '
              f'{[g for g in geos if all(os.path.exists(path_of(g, k)) for k in range(len(CAL_DN)))]}')
        return
    screen2d.THREADS = int(os.environ.get('TV_THREADS', '4'))
    for i, (g, k) in enumerate(jobs):
        if i % a.nworkers != a.worker:
            continue
        try:
            w = simulate(g, k)
            if w is not None:
                print(f'g{g:03d} L{k} dn {CAL_DN[k]:+.3f}: {w:.0f} s', flush=True)
        except Exception:
            print(f'g{g:03d} L{k} FAILED\n{traceback.format_exc()}', flush=True)


if __name__ == '__main__':
    main()
