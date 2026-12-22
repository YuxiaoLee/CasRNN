"""Landau-Zener passage in the bilayer grating (bilayer.py): load the upper strip's mode with a
narrow probe, then ramp carriers on in the upper strip (raised cosine over tau) so its mode
sweeps through the lower strip's mode (anticrossing gap ~2 kappa ~ 5.8 nm at dn ~ -0.022).

Monitors: 'out' 1.5 um above the upper strip, 'down' 1.0 um below the lower strip (the probe
enters from 1.5 um below it), and one point inside each strip ('inU', 'inL').

    python bilayer_dyn.py static     # lossless static runs at the calibration levels
    python bilayer_dyn.py dyn        # reference + ramps for each tau
"""
import argparse
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)
import lum_common as lc                                   # noqa: E402
from screen2d import run_engine, N_SI, C0                 # noqa: E402
from cross_scan import DX, P, PAD, NM, wp2_for_dn         # noqa: E402
from bilayer import strips                                # noqa: E402

H, HU, W, NOTCH, GAP = 400 * NM, 405 * NM, 500 * NM, (30 * NM, 100 * NM), 700 * NM
LAM_REF = 1530 * NM
LAM_U0, Q_U0 = 1546.32 * NM, 1176.0        # upper-strip-like branch at dn = 0 (bilayer.py)
DN_MAX = -0.06
LEVELS_DN = (0.0, -0.005, -0.01, -0.015, -0.02, -0.025, -0.03, -0.035, -0.04, -0.05, -0.06)
TAU_CYCLES = (3, 10, 30, 100, 200, 400)
OUT = os.path.join(HERE, 'runs', 'bilayer_dyn')
SRC_BELOW, DOWN_BELOW, OUT_ABOVE = 1.5e-6, 1.0e-6, 1.5e-6
STORE_DT = 0.2e-15


class Plan:
    def __init__(self):
        self.w0 = 2 * np.pi * C0 / LAM_U0
        self.T0 = 2 * np.pi / self.w0
        self.tau_ph = Q_U0 / self.w0                      # energy lifetime of the loaded mode
        self.sigma_t = 0.5e-12                             # probe: spectral sigma ~2.5 nm
        self.t_c = 5 * self.sigma_t
        self.t_in = (SRC_BELOW + H + GAP + HU) / C0
        self.t_mod = self.t_c + 5 * self.sigma_t + self.t_in
        self.taus = np.array(TAU_CYCLES) * self.T0
        self.tail = 4e-12
        self.wp2 = wp2_for_dn(DN_MAX, 2 * np.pi * C0 / LAM_REF)
        # calibration: broadband probe over both branches
        self.cal_w = 2 * np.pi * C0 / 1538e-9
        self.cal_sigma = 15e-15
        self.cal_tc = 5 * self.cal_sigma
        self.cal_end = 4e-12


def build(fdtd, wp2, t_on, tau_on, f_src, sigma_t, t_c, t_end):
    fdtd.newproject()
    fdtd.addfdtd()
    fdtd.set('dimension', '2D')
    fdtd.set('x min', -P / 2)
    fdtd.set('x max', P / 2)
    y_lo = -GAP - H
    fdtd.set('y min', y_lo - PAD)
    fdtd.set('y max', HU + PAD)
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
    if wp2 > 0:
        lc.tv_drude(fdtd, 'carriers', 'nSi', np.sqrt(wp2), 0.0, level_on=1.0, t_on=t_on,
                    tau_on=tau_on)
    for name, x0, x1, y0, y1, pumped in strips(H, W, NOTCH, GAP, HU):
        fdtd.addrect()
        fdtd.set('name', name)
        fdtd.set('x min', x0 - DX / 2)
        fdtd.set('x max', x1 - DX / 2)
        fdtd.set('y min', y0 - DX / 2)
        fdtd.set('y max', y1 - DX / 2)
        fdtd.set('material', 'carriers' if (wp2 > 0 and pumped) else 'nSi')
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
    fdtd.set('frequency', f_src)
    fdtd.set('pulselength', 2 * np.sqrt(np.log(2)) * sigma_t)
    fdtd.set('offset', t_c)
    a = 0.29 * W / 2
    for name, x, y in (('out', 0.0, HU + OUT_ABOVE), ('down', 0.0, y_lo - DOWN_BELOW),
                       ('inU', a, 0.77 * HU), ('inL', a, y_lo + 0.77 * H)):
        lc.point_monitor(fdtd, name, y, samples_per_cycle=40)
        fdtd.select(name)
        fdtd.set('x', x)


def simulate(tag, **kw):
    os.makedirs(OUT, exist_ok=True)
    path = os.path.join(OUT, tag + '.npz')
    if os.path.exists(path):
        return dict(np.load(path))
    fdtd = lc.open_fdtd()
    try:
        t0 = time.time()
        build(fdtd, **kw)
        fsp = os.path.join(OUT, tag + '.fsp')
        run_engine(fdtd, fsp)
        t, _ = lc.time_trace(fdtd, 'out', 'Ez')
        k = max(1, int(round(STORE_DT / np.diff(t).mean())))
        out = dict(t=t[::k], wall=0.0, **kw)
        for name in ('out', 'down', 'inU', 'inL'):
            out[name] = lc.time_trace(fdtd, name, 'Ez')[1][::k]
        out['wall'] = time.time() - t0
    finally:
        fdtd.close()
    np.savez(path, **out)
    for f in (os.path.join(OUT, tag + '.fsp'), os.path.join(OUT, tag + '_p0.log')):
        if os.path.exists(f):
            os.remove(f)
    print(f'  {tag}: {out["wall"]:.0f} s', flush=True)
    return out


def static_tag(k):
    return f'static_L{k:02d}'


def dyn_tag(j):
    return 'dyn_ref' if j is None else f'dyn_tau{j:02d}'


def run_static():
    Pn = Plan()
    w_ref = 2 * np.pi * C0 / LAM_REF
    for k, dn in enumerate(LEVELS_DN):
        simulate(static_tag(k), wp2=wp2_for_dn(dn, w_ref) if dn else 0.0, t_on=0.0, tau_on=0.0,
                 f_src=Pn.cal_w / (2 * np.pi), sigma_t=Pn.cal_sigma, t_c=Pn.cal_tc,
                 t_end=Pn.cal_end)


def run_dyn():
    Pn = Plan()
    common = dict(f_src=Pn.w0 / (2 * np.pi), sigma_t=Pn.sigma_t, t_c=Pn.t_c)
    simulate(dyn_tag(None), wp2=0.0, t_on=0.0, tau_on=0.0,
             t_end=Pn.t_mod + Pn.taus.max() + Pn.tail, **common)
    for j, tau in enumerate(Pn.taus):
        simulate(dyn_tag(j), wp2=Pn.wp2, t_on=Pn.t_mod, tau_on=tau,
                 t_end=Pn.t_mod + tau + Pn.tail, **common)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('stage', choices=['static', 'dyn'])
    a = ap.parse_args()
    run_static() if a.stage == 'static' else run_dyn()


if __name__ == '__main__':
    main()
