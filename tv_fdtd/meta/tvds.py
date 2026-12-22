"""Forecasting dataset for time-varying metasurfaces: random bilayer strip gratings (bilayer.py
geometry family) with random carrier-injection schedules in the upper strip.

Each geometry gets K_SCHED schedules. A schedule is one or two rising carrier steps (raised
cosine ramps; carrier density only increases, so the plugin's born-at-rest current is the right
physics for every run). A fixed broadband probe (1540 nm, sigma_t 20 fs) loads all modes in
1.42-1.66 um at the start; the field is recorded for T_END at four points: 'out' 1.5 um above
the upper strip, 'down' 1.0 um below the lower strip, and one point inside each strip.

Geometry and schedule of run r are a deterministic function of r (manifest.json), so the
split by geometry is fixed before any run exists.

    python tvds.py plan                      # write manifest.json
    python tvds.py work --worker i --nworkers n [--ids a b]
    python tvds.py status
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
from screen2d import run_engine, N_SI, C0, GAMMA, wp2_for_dn   # noqa: E402
from cross_scan import DX, P, PAD, NM                      # noqa: E402
from bilayer import strips                                 # noqa: E402

OUT = os.path.join(HERE, 'runs', 'tvds')
N_GEO, K_SCHED = 240, 4
W = 500 * NM
LAM_REF = 1540 * NM                    # dn is quoted at this wavelength
T0 = LAM_REF / C0                      # one optical cycle, 5.14 fs
T_END = 8e-12
STORE_DT = 0.2e-15
PROBE_LAM, PROBE_SIGMA = 1540 * NM, 20e-15
PROBE_TC = 5 * PROBE_SIGMA
SRC_BELOW, DOWN_BELOW, OUT_ABOVE = 1.5e-6, 1.0e-6, 1.5e-6
MONITORS = ('out', 'down', 'inU', 'inL')


def split_of(g):
    return {8: 'val', 9: 'test'}.get(g % 10, 'train')


def sample_geometry(g):
    rng = np.random.default_rng(1000 + g)
    H = 5 * rng.integers(76, 85)                       # 380-420 nm
    Hu = int(np.clip(H + 5 * rng.integers(-3, 6), 370, 440))   # upper mostly red of lower
    gap = 10 * rng.integers(50, 101)                   # 500-1000 nm
    wn = 5 * rng.integers(4, 9)                        # 20-40 nm
    hn = 10 * rng.integers(6, 15)                      # 60-140 nm
    return dict(H=int(H), Hu=int(Hu), gap=int(gap), wn=int(wn), hn=int(hn), W=500)


def sample_schedule(r):
    """dn_tot < 0 at LAM_REF; step 1 brings a fraction f1 of the carriers at t1 over tau1,
    step 2 (if any) the rest at t2 over tau2. Times in s."""
    rng = np.random.default_rng(50000 + r)
    dn_tot = -rng.uniform(0.005, 0.08)
    tau = lambda: float(T0 * np.exp(rng.uniform(np.log(2), np.log(400))))
    t1 = float(rng.uniform(0.2e-12, 3.0e-12))
    tau1 = tau()
    if rng.random() < 0.5:
        f1, t2, tau2 = 1.0, 0.0, 0.0
    else:
        f1 = float(rng.uniform(0.2, 0.8))
        t2 = float(t1 + tau1 + rng.uniform(0.0, 2.5e-12))
        tau2 = tau()
    return dict(dn_tot=float(dn_tot), f1=f1, t1=t1, tau1=tau1, t2=t2, tau2=tau2)


def manifest():
    runs = []
    for g in range(N_GEO):
        geo = sample_geometry(g)
        for k in range(K_SCHED):
            r = g * K_SCHED + k
            runs.append(dict(run=r, geo_id=g, split=split_of(g), geo=geo,
                             sched=sample_schedule(r)))
    return runs


def ramp(t, t0, tau):
    if tau <= 0:
        return (t >= t0).astype(float)
    x = np.clip((t - t0) / tau, 0.0, 1.0)
    return 0.5 - 0.5 * np.cos(np.pi * x)


def level(t, s):
    """Fraction of the final plasma frequency squared present at time t (plugin's g(t))."""
    g = s['f1'] * ramp(t, s['t1'], s['tau1'])
    if s['t2'] > 0:
        g = g + (1.0 - s['f1']) * ramp(t, s['t2'], s['tau2'])
    return g


def build(fdtd, geo, s, t_end=T_END):
    H, Hu, gap = geo['H'] * NM, geo['Hu'] * NM, geo['gap'] * NM
    notch = (geo['wn'] * NM, geo['hn'] * NM)
    fdtd.newproject()
    fdtd.addfdtd()
    fdtd.set('dimension', '2D')
    fdtd.set('x min', -P / 2)
    fdtd.set('x max', P / 2)
    y_lo = -gap - H
    fdtd.set('y min', y_lo - PAD)
    fdtd.set('y max', Hu + PAD)
    fdtd.set('x min bc', 'Periodic')
    fdtd.set('y min bc', 'PML')
    fdtd.set('y max bc', 'PML')
    fdtd.set('pml layers', 48)
    fdtd.set('mesh type', 'uniform')
    fdtd.set('define x mesh by', 'maximum mesh step')
    fdtd.set('dx', DX)
    fdtd.set('define y mesh by', 'maximum mesh step')
    fdtd.set('dy', DX)
    fdtd.set('mesh refinement', 'staircase')
    fdtd.set('simulation time', t_end)
    fdtd.set('use early shutoff', False)
    lc.dielectric(fdtd, 'nSi', N_SI)
    w_ref = 2 * np.pi * C0 / LAM_REF
    wp2 = wp2_for_dn(s['dn_tot'], w_ref, GAMMA)
    lc.tv_drude(fdtd, 'carriers', 'nSi', np.sqrt(wp2), GAMMA, level_on=s['f1'], t_on=s['t1'],
                tau_on=s['tau1'], level_off=1.0 if s['t2'] > 0 else 0.0, t_off=s['t2'],
                tau_off=s['tau2'])
    for name, x0, x1, y0, y1, pumped in strips(H, W, notch, gap, Hu):
        fdtd.addrect()
        fdtd.set('name', name)
        fdtd.set('x min', x0 - DX / 2)
        fdtd.set('x max', x1 - DX / 2)
        fdtd.set('y min', y0 - DX / 2)
        fdtd.set('y max', y1 - DX / 2)
        fdtd.set('material', 'carriers' if pumped else 'nSi')
    fdtd.addplane()
    fdtd.set('name', 'source')
    fdtd.set('injection axis', 'y')
    fdtd.set('direction', 'Forward')
    fdtd.set('x', 0.0)
    fdtd.set('x span', 2 * P)
    fdtd.set('y', y_lo - SRC_BELOW)
    fdtd.set('polarization angle', 90.0)
    fdtd.set('set time domain', True)
    fdtd.set('optimize for short pulse', False)
    fdtd.set('pulse type', 'standard')
    fdtd.set('frequency', C0 / PROBE_LAM)
    fdtd.set('pulselength', 2 * np.sqrt(np.log(2)) * PROBE_SIGMA)
    fdtd.set('offset', PROBE_TC)
    a = 0.29 * W / 2
    for name, x, y in (('out', 0.0, Hu + OUT_ABOVE), ('down', 0.0, y_lo - DOWN_BELOW),
                       ('inU', a, 0.77 * Hu), ('inL', a, y_lo + 0.77 * H)):
        lc.point_monitor(fdtd, name, y, samples_per_cycle=40)
        fdtd.select(name)
        fdtd.set('x', x)


def run_path(r):
    return os.path.join(OUT, f'r{r:05d}.npz')


def simulate(run):
    r = run['run']
    path = run_path(r)
    if os.path.exists(path):
        return None
    fdtd = lc.open_fdtd()
    try:
        t0 = time.time()
        build(fdtd, run['geo'], run['sched'])
        fsp = os.path.join(OUT, f'r{r:05d}.fsp')
        run_engine(fdtd, fsp)
        t, _ = lc.time_trace(fdtd, 'out', 'Ez')
        k = max(1, int(round(STORE_DT / np.diff(t).mean())))
        out = dict(t=t[::k])
        for name in MONITORS:
            out[name] = lc.time_trace(fdtd, name, 'Ez')[1][::k].astype(np.float32)
        wall = time.time() - t0
    finally:
        fdtd.close()
    tmp = path[:-4] + '.tmp.npz'
    np.savez(tmp, wall=wall, run=r, geo=json.dumps(run['geo']), sched=json.dumps(run['sched']),
             **out)
    os.replace(tmp, path)
    for f in (os.path.join(OUT, f'r{r:05d}.fsp'), os.path.join(OUT, f'r{r:05d}_p0.log')):
        if os.path.exists(f):
            os.remove(f)
    return wall


def work(worker, nworkers, ids=None):
    runs = manifest()
    todo = [x for x in runs if (ids is None or ids[0] <= x['run'] < ids[1])]
    todo = [x for i, x in enumerate(todo) if i % nworkers == worker]
    for x in todo:
        try:
            wall = simulate(x)
            if wall is not None:
                print(f'r{x["run"]:05d} g{x["geo_id"]} {x["split"]}: {wall:.0f} s', flush=True)
        except Exception:
            print(f'r{x["run"]:05d} FAILED\n{traceback.format_exc()}', flush=True)


def status():
    runs = manifest()
    done = [x for x in runs if os.path.exists(run_path(x['run']))]
    walls = [float(np.load(run_path(x['run']))['wall']) for x in done[-20:]]
    print(f'{len(done)}/{len(runs)} runs done; recent wall {np.mean(walls) if walls else 0:.0f} s')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('stage', choices=['plan', 'work', 'status'])
    ap.add_argument('--worker', type=int, default=0)
    ap.add_argument('--nworkers', type=int, default=1)
    ap.add_argument('--ids', type=int, nargs=2, default=None)
    a = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    if a.stage == 'plan':
        runs = manifest()
        with open(os.path.join(OUT, 'manifest.json'), 'w') as f:
            json.dump(dict(N_GEO=N_GEO, K_SCHED=K_SCHED, T_END=T_END, STORE_DT=STORE_DT,
                           LAM_REF=LAM_REF, GAMMA=GAMMA, PROBE_LAM=PROBE_LAM,
                           PROBE_SIGMA=PROBE_SIGMA, runs=runs), f, indent=1)
        dn = np.array([x['sched']['dn_tot'] for x in runs])
        print(len(runs), 'runs;', {s: sum(x['split'] == s for x in runs) // K_SCHED
                                   for s in ('train', 'val', 'test')}, 'geometries;',
              f'dn {dn.min():.3f}..{dn.max():.3f}')
    elif a.stage == 'work':
        screen2d.THREADS = int(os.environ.get('TV_THREADS', '4'))
        work(a.worker, a.nworkers, a.ids)
    else:
        status()


if __name__ == '__main__':
    main()
