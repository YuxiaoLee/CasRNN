"""Bilayer strip grating for the mode-crossing screen: two identical notched Si strips (period
P, width W, height H, corner notch at each strip's top right) stacked with an air gap g. Each
layer's x-odd quasi-BIC couples to the other's through the evanescent field (decay length
~0.2 um at 1.53 um); pumping only the upper strip (surface-absorbed pump) detunes its mode and
sweeps it through the lower strip's mode.

Mode map as in cross_scan.py: broadband Ez dipoles in both strips, matrix pencil at points at
the same relative position in each strip; 'y-par' here is the relative sign between the two
strips (+1 symmetric, -1 antisymmetric supermode).

    python bilayer.py scan --gap 200 300 400 [--notch 30 100] [--dn 0 -0.02 ...]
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
from cross_scan import DX, P, PAD, NM, OUT, wp2_for_dn, modes   # noqa: E402


def tag_of(H, W, notch, gap, dn, lam_ref, Hu=None):
    s = f'bi_H{H:g}_W{W:g}_n{notch[0]:g}x{notch[1]:g}_g{gap:g}'
    if Hu is not None and Hu != H:
        s += f'_Hu{Hu:g}'
    if dn:
        s += f'_up_dn{dn:g}_ref{lam_ref:g}'
    return s


def strips(H, W, notch, gap, Hu=None):
    """Rectangles (name, x0, x1, y0, y1, pumped) for both strips; upper strip (height Hu,
    default H) at [0, Hu], lower strip (height H) at [-gap - H, -gap]."""
    wn, hn = notch
    Hu = H if Hu is None else Hu
    out = []
    for lay, y0, h in (('U', 0.0, Hu), ('L', -gap - H, H)):
        out.append((lay + 'body', -W / 2, W / 2, y0, y0 + h - hn, lay == 'U'))
        out.append((lay + 'top', -W / 2, W / 2 - wn, y0 + h - hn, y0 + h, lay == 'U'))
    return out


def build(fdtd, H, W, notch, gap, dn, t_end, lam_ref, Hu=None):
    Hu = H if Hu is None else Hu
    fdtd.newproject()
    fdtd.addfdtd()
    fdtd.set('dimension', '2D')
    fdtd.set('x min', -P / 2)
    fdtd.set('x max', P / 2)
    fdtd.set('y min', -gap - H - PAD)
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
    if dn:
        w_ref = 2 * np.pi * C0 / lam_ref
        lc.tv_drude(fdtd, 'carriers', 'nSi', np.sqrt(wp2_for_dn(dn, w_ref)), 0.0,
                    level_on=1.0, t_on=0.0, tau_on=0.0)
    for name, x0, x1, y0, y1, pumped in strips(H, W, notch, gap, Hu):
        fdtd.addrect()
        fdtd.set('name', name)
        fdtd.set('x min', x0 - DX / 2)                 # half a cell off the nodes
        fdtd.set('x max', x1 - DX / 2)
        fdtd.set('y min', y0 - DX / 2)
        fdtd.set('y max', y1 - DX / 2)
        fdtd.set('material', 'carriers' if (dn and pumped) else 'nSi')
    for name, x, y in (('dU', 0.37 * W / 2, 0.31 * Hu), ('dL', -0.21 * W / 2, -gap - H + 0.58 * H)):
        fdtd.adddipole()
        fdtd.set('name', name)
        fdtd.set('x', x)
        fdtd.set('y', y)
        fdtd.set('theta', 0.0)
        fdtd.set('phi', 0.0)
        fdtd.set('set time domain', True)
        fdtd.set('optimize for short pulse', False)
        fdtd.set('pulse type', 'standard')
        fdtd.set('frequency', 1.96e14)
        fdtd.set('pulselength', 12e-15)
        fdtd.set('offset', 40e-15)
    a = 0.29 * W / 2
    for name, x, y in (('pp', a, 0.77 * Hu), ('mp', -a, 0.77 * Hu),
                       ('pm', a, -gap - H + 0.77 * H), ('mm', -a, -gap - H + 0.77 * H)):
        lc.point_monitor(fdtd, name, y, samples_per_cycle=12)
        fdtd.select(name)
        fdtd.set('x', x)


def simulate(H, W, notch, gap, dn, lam_ref, t_end=2.5e-12, Hu=None):
    os.makedirs(OUT, exist_ok=True)
    tag = tag_of(H / NM, W / NM, [v / NM for v in notch], gap / NM, dn, round(lam_ref / NM),
                 None if Hu is None else Hu / NM)
    path = os.path.join(OUT, tag + '.npz')
    if os.path.exists(path):
        return tag, dict(np.load(path))
    fdtd = lc.open_fdtd()
    try:
        t0 = time.time()
        build(fdtd, H, W, notch, gap, dn, t_end, lam_ref, Hu)
        fsp = os.path.join(OUT, tag + '.fsp')
        run_engine(fdtd, fsp)
        out = {}
        for name in ('pp', 'mp', 'pm', 'mm'):
            t, ez = lc.time_trace(fdtd, name, 'Ez')
            out[name] = ez
        out['t'] = t
        out['wall'] = time.time() - t0
    finally:
        fdtd.close()
    np.savez(path, **out)
    for f in (os.path.join(OUT, tag + '.fsp'), os.path.join(OUT, tag + '_p0.log')):
        if os.path.exists(f):
            os.remove(f)
    print(f'  {tag}: {out["wall"]:.0f} s', flush=True)
    return tag, out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('stage', choices=['scan'])
    ap.add_argument('--H', type=float, default=400)
    ap.add_argument('--Hu', type=float, default=None, help='upper strip height (nm)')
    ap.add_argument('--W', type=float, default=500)
    ap.add_argument('--notch', type=float, nargs=2, default=[30, 100])
    ap.add_argument('--gap', type=float, nargs='+', default=[300])
    ap.add_argument('--dn', type=float, nargs='+', default=[0.0])
    ap.add_argument('--lamref', type=float, default=1530)
    ap.add_argument('--band', type=float, nargs=2, default=[1400, 1700])
    ap.add_argument('--qmin', type=float, default=30)
    a = ap.parse_args()
    for g in a.gap:
        for dn in a.dn:
            tag, r = simulate(a.H * NM, a.W * NM, [v * NM for v in a.notch], g * NM, dn,
                              a.lamref * NM, Hu=None if a.Hu is None else a.Hu * NM)
            print(f'{tag}:  lam(nm)   Q      x-par  layer-par  weight', flush=True)
            for l, q, px, py, wg in modes(r, q_min=a.qmin):
                if a.band[0] < l * 1e9 < a.band[1]:
                    print(f'          {l * 1e9:8.2f} {q:8.0f}  {px:+5.2f}  {py:+5.2f}  {wg:7.1e}',
                          flush=True)


if __name__ == '__main__':
    main()
