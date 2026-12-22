"""Mode map of the Si strip grating (TE, Ez along the strips, normal incidence) for the
mode-crossing screen: which x-odd (BIC-protected) modes sit near each other, and how a top
pump moves them.

A broadband Ez dipole at a generic point in the strip excites every mode; a matrix pencil on the
ring-down at four points placed mirror-symmetrically about the strip centre gives each pole's
wavelength, Q and parities (x: about the strip centre line; y: about the strip mid-height).
TE0-like modes are y-even, TE1-like y-odd; x-odd modes are BICs without a notch.

    python cross_scan.py scan  --H 400 450 ... [--W 500] [--notch 30 200] [--dn 0 --top 100]
Lengths in nm. Results go to runs/cross/<tag>.npz and are printed.
"""
import argparse
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)
import lum_common as lc                            # noqa: E402
from screen2d import run_engine, mpm_poles, N_SI, EPS_SI, C0   # noqa: E402

NM = 1e-9
DX = 5 * NM
P = 1000 * NM
PAD = 2.0e-6
OUT = os.path.join(HERE, 'runs', 'cross')
LAM_BAND = (1.05e-6, 2.6e-6)


def wp2_for_dn(dn, w):
    return (EPS_SI - (N_SI + dn) ** 2) * w ** 2          # lossless Drude: eps = eps_Si - wp2/w^2


def tag_of(H, W, notch, dn, top, side=None, lam_ref=1500, pump='top'):
    s = f'H{H:g}_W{W:g}'
    if notch:
        s += f'_n{notch[0]:g}x{notch[1]:g}'
    if side:
        s += f'_s{side[0]:g}x{side[1]:g}d{side[2]:g}'
    if dn:
        s += f'_{pump}{top:g}_dn{dn:g}'
        if lam_ref != 1500:
            s += f'_ref{lam_ref:g}'
    return s


def notch_list(H, notch, side):
    """Right-wall notches (depth, y0, y1) in m: the corner notch (wn, hn) and/or a pair
    (wn, hn, d) centred at H/2 +- d, which keeps the strip's up-down mirror symmetry."""
    out = []
    if notch:
        out.append((notch[0], H - notch[1], H))
    if side:
        wn, hn, d = side
        for c in (H / 2 + d, H / 2 - d):
            out.append((wn, c - hn / 2, c + hn / 2))
    return out


def pump_span(H, top, pump):
    """Pumped y range: the top `top` m, or a layer of that thickness centred at H/2."""
    return (H - top, H) if pump == 'top' else (H / 2 - top / 2, H / 2 + top / 2)


def build(fdtd, H, W, notch, dn, top, t_end, lam_ref=1.5e-6, side=None, pump='top'):
    """Lengths in m. Strip centred at x = 0, bottom at y = 0; notch at the top-right corner;
    top pump: static carriers in the top `top` metres (lossless), set by the index change dn."""
    fdtd.newproject()
    fdtd.addfdtd()
    fdtd.set('dimension', '2D')
    fdtd.set('x min', -P / 2)
    fdtd.set('x max', P / 2)
    y_min, y_max = -PAD, H + PAD
    fdtd.set('y min', y_min)
    fdtd.set('y max', y_max)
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
    w_ref = 2 * np.pi * C0 / lam_ref
    if dn:
        # wp chosen so that eps(w_ref) = (n + dn)^2; lossless, so Q is radiative only
        lc.tv_drude(fdtd, 'carriers', 'nSi', np.sqrt(wp2_for_dn(dn, w_ref)), 0.0,
                    level_on=1.0, t_on=0.0, tau_on=0.0)
    notches = notch_list(H, notch, side)
    yp0, yp1 = pump_span(H, top, pump) if dn else (H, H)
    # horizontal slabs between breakpoints; a slab inside a notch loses the notch column,
    # a slab inside the pumped span carries the carriers
    ys = sorted({round(v / NM, 6) * NM for v in [0.0, H, yp0, yp1] + [e for n in notches for e in n[1:]]})
    blocks = []
    for k, (ya, yb) in enumerate(zip(ys[:-1], ys[1:])):
        mid = 0.5 * (ya + yb)
        wn = max([n[0] for n in notches if n[1] < mid < n[2]], default=0.0)
        mat = 'carriers' if (dn and yp0 < mid < yp1) else 'nSi'
        blocks.append((f'slab{k}', -W / 2, W / 2 - wn, ya, yb, mat))
    for name, x0, x1, ya, yb, mat in blocks:
        if yb <= ya or x1 <= x0:
            continue
        fdtd.addrect()
        fdtd.set('name', name)
        # edges half a cell off the grid nodes, as in screen2d, so the staircase is unambiguous
        fdtd.set('x min', x0 - DX / 2)
        fdtd.set('x max', x1 - DX / 2)
        fdtd.set('y min', ya - DX / 2)
        fdtd.set('y max', yb - DX / 2)
        fdtd.set('material', mat)
    fdtd.adddipole()
    fdtd.set('name', 'dip')
    fdtd.set('x', 0.37 * W / 2)
    fdtd.set('y', 0.31 * H)
    fdtd.set('theta', 0.0)                            # along z: Ez, TE in our convention
    fdtd.set('phi', 0.0)
    fdtd.set('set time domain', True)
    fdtd.set('optimize for short pulse', False)
    fdtd.set('pulse type', 'standard')
    fdtd.set('frequency', 1.8e14)
    fdtd.set('pulselength', 5e-15)
    fdtd.set('offset', 30e-15)
    a, b = 0.29 * W / 2, 0.27 * H
    for name, x, y in (('pp', a, H / 2 + b), ('mp', -a, H / 2 + b),
                       ('pm', a, H / 2 - b), ('mm', -a, H / 2 - b)):
        lc.point_monitor(fdtd, name, y, samples_per_cycle=12)
        fdtd.select(name)
        fdtd.set('x', x)


def simulate(H, W, notch, dn, top, t_end=1.5e-12, side=None, lam_ref=1.5e-6, pump='top'):
    os.makedirs(OUT, exist_ok=True)
    tag = tag_of(H / NM, W / NM, [v / NM for v in notch] if notch else None, dn, top / NM,
                 [v / NM for v in side] if side else None, round(lam_ref / NM), pump)
    path = os.path.join(OUT, tag + '.npz')
    if os.path.exists(path):
        return tag, dict(np.load(path))
    fdtd = lc.open_fdtd()
    try:
        t0 = time.time()
        build(fdtd, H, W, notch, dn, top, t_end, lam_ref, side, pump)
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


def modes(r, t0=0.12e-12, q_min=30.0, n_samp=2400):
    """Poles in LAM_BAND with Q >= q_min: (lam, Q, x-parity, y-parity, weight)."""
    t = r['t']
    m = t >= t0
    k = max(1, m.sum() // n_samp)
    tt = t[m][::k]
    X = np.stack([np.real(r[n])[m][::k] for n in ('pp', 'mp', 'pm', 'mm')], 1)
    s, _ = mpm_poles(tt, X[:, 0] + 0.7 * X[:, 3] + 0.3 * X[:, 1] - 0.5 * X[:, 2],
                     n_max=60, tol=1e-9)
    s = s[s.imag > 0]
    w, G = s.imag, -2 * s.real
    lam = 2 * np.pi * C0 / w
    Q = np.where(G > 0, w / np.maximum(G, 1e-30), np.inf)
    keep = (lam > LAM_BAND[0]) & (lam < LAM_BAND[1]) & (Q >= q_min)
    s = s[keep]
    if len(s) == 0:
        return []
    # complex amplitude of each pole at the four points (fixed poles, least squares)
    z = np.exp(np.outer(tt - tt[0], s))
    A = np.concatenate([z, np.conj(z)], 1)
    C = np.linalg.lstsq(A, X.astype(complex), rcond=None)[0][:len(s)]   # (pole, point)
    out = []
    for p, c in zip(s, C):
        pp, mp, pm, mm = c
        px = np.real((pp * np.conj(mp) + pm * np.conj(mm)) /
                     (abs(pp) * abs(mp) + abs(pm) * abs(mm) + 1e-300))
        py = np.real((pp * np.conj(pm) + mp * np.conj(mm)) /
                     (abs(pp) * abs(pm) + abs(mp) * abs(mm) + 1e-300))
        wgt = np.sum(np.abs(c) ** 2)
        w_, G_ = p.imag, -2 * p.real
        out.append((2 * np.pi * C0 / w_, w_ / G_ if G_ > 0 else np.inf, px, py, wgt))
    tot = max(o[4] for o in out)
    return sorted([(l, q, px, py, wg / tot) for l, q, px, py, wg in out])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('stage', choices=['scan'])
    ap.add_argument('--H', type=float, nargs='+', default=[400])
    ap.add_argument('--W', type=float, default=500)
    ap.add_argument('--notch', type=float, nargs=2, default=None)
    ap.add_argument('--dn', type=float, nargs='+', default=[0.0])
    ap.add_argument('--top', type=float, default=100)
    ap.add_argument('--qmin', type=float, default=30)
    ap.add_argument('--side', type=float, nargs=3, default=None, help='wn hn d (nm)')
    ap.add_argument('--pump', choices=['top', 'mid'], default='top',
                    help='pumped layer of thickness --top: at the top, or centred at H/2')
    ap.add_argument('--lamref', type=float, default=1500,
                    help='wavelength (nm) at which the carriers give exactly dn')
    a = ap.parse_args()
    for H in a.H:
        for dn in a.dn:
            tag, r = simulate(H * NM, a.W * NM, [v * NM for v in a.notch] if a.notch else None,
                              dn, a.top * NM, side=[v * NM for v in a.side] if a.side else None,
                              lam_ref=a.lamref * NM, pump=a.pump)
            print(f'{tag}:  lam(nm)   Q      x-par  y-par  weight', flush=True)
            for l, q, px, py, wg in modes(r, q_min=a.qmin):
                print(f'          {l * 1e9:8.2f} {q:8.0f}  {px:+5.2f}  {py:+5.2f}  {wg:7.1e}', flush=True)


if __name__ == '__main__':
    main()
