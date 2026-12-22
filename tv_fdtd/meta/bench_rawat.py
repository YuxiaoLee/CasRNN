"""Benchmark: reproduce the static resonance shifts of Rawat, Mukherjee & Shvets,
arXiv:2601.11003v2 (Ge metasurface with an optically injected, localized carrier hot spot),
with Lumerical 3D FDTD and the Time-Varying Drude plugin (carriers present from t = 0).

Paper (Sec. 2.1-2.3, Fig. 1-2; COMSOL, frequency domain):
    Ge block 1.0 (x) x 1.7 (y) x 0.6 (z) um on CaF2 (n ~ 1.4), periods 1.35 x 2.0 um,
    n_Ge ~ 3.98 (eps_inf ~ 16), lossless; normally incident x-polarized light.
    Hot spot: cylinder r = 210 nm at the block centre; carriers m* = 0.041 m0,
    1/gamma = 100 fs, eps = eps_inf - wp^2/(w^2 + i gamma w).
    N_e = 0        -> ED resonance 4.34 um, Q ~ 287
    N_e = 1.6e19   -> 4.19 um, Q 318
    N_e = 3.2e20   -> 5.09 um, Q 53
Not stated in the paper, chosen here: hot-spot axis along z spanning the full block height
(SI S5 gives N_e with no z dependence), plane wave from the air side, semi-infinite CaF2.

Resonance and Q come from a matrix-pencil fit to the ring-down at a point above the
metasurface after the source pulse has passed (the paper does not say how its Q was taken).

    python bench_rawat.py [--ne 0 1.6e19 3.2e20] [--n-ge 3.98] [--dx 20e-9]
"""
import argparse
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)
import lum_common as lc               # noqa: E402
from screen2d import run_engine, mpm_poles   # noqa: E402

UM = 1e-6
C0 = lc.C0
E, ME, EPS0 = 1.602176634e-19, 9.1093837e-31, 8.8541878128e-12
PX, PY = 1.35 * UM, 2.0 * UM
WX, WY, H = 1.0 * UM, 1.7 * UM, 0.6 * UM
R_HS = 210e-9
M_EFF = 0.041 * ME
GAMMA = 1.0e13
PAPER = {0.0: (4.34, 287), 1.6e19: (4.19, 318), 3.2e20: (5.09, 53)}
OUT = os.path.join(HERE, 'runs', 'bench_rawat')


def wp_of(ne_cm3):
    return np.sqrt(ne_cm3 * 1e6 * E ** 2 / (EPS0 * M_EFF))


def build(fdtd, ne, n_ge, dx, t_end, n_sub=1.4):
    fdtd.newproject()
    fdtd.addfdtd()
    fdtd.set('dimension', '3D')
    fdtd.set('x', 0.0)
    fdtd.set('x span', PX)
    fdtd.set('y', 0.0)
    fdtd.set('y span', PY)
    fdtd.set('z min', -3.0 * UM)
    fdtd.set('z max', 3.6 * UM)
    for ax in ('x', 'y'):
        fdtd.set(f'{ax} min bc', 'Periodic')
    fdtd.set('z min bc', 'PML')
    fdtd.set('z max bc', 'PML')
    fdtd.set('mesh accuracy', 3)
    fdtd.set('simulation time', t_end)
    fdtd.set('use early shutoff', False)
    lc.dielectric(fdtd, 'Ge', n_ge)
    lc.dielectric(fdtd, 'CaF2', n_sub)
    fdtd.addrect()
    fdtd.set('name', 'substrate')
    fdtd.set('x', 0.0)
    fdtd.set('x span', 10 * PX)
    fdtd.set('y', 0.0)
    fdtd.set('y span', 10 * PY)
    fdtd.set('z min', -10 * UM)
    fdtd.set('z max', 0.0)
    fdtd.set('material', 'CaF2')
    fdtd.addrect()
    fdtd.set('name', 'block')
    fdtd.set('x', 0.0)
    fdtd.set('x span', WX)
    fdtd.set('y', 0.0)
    fdtd.set('y span', WY)
    fdtd.set('z min', 0.0)
    fdtd.set('z max', H)
    fdtd.set('material', 'Ge')
    if ne > 0:
        lc.tv_drude(fdtd, 'hotspot', 'Ge', wp_of(ne), GAMMA, level_on=1.0, t_on=0.0, tau_on=0.0)
        fdtd.addcircle()
        fdtd.set('name', 'hs')
        fdtd.set('x', 0.0)
        fdtd.set('y', 0.0)
        fdtd.set('radius', R_HS)
        fdtd.set('z min', 0.0)
        fdtd.set('z max', H)
        fdtd.set('material', 'hotspot')
        fdtd.set('override mesh order from material database', True)
        fdtd.set('mesh order', 1)
    fdtd.addmesh()
    fdtd.set('name', 'fine')
    fdtd.set('x', 0.0)
    fdtd.set('x span', PX)
    fdtd.set('y', 0.0)
    fdtd.set('y span', PY)
    fdtd.set('z min', -0.05 * UM)
    fdtd.set('z max', H + 0.05 * UM)
    fdtd.set('dx', dx)
    fdtd.set('dy', dx)
    fdtd.set('dz', dx)
    fdtd.addplane()
    fdtd.set('name', 'source')
    fdtd.set('injection axis', 'z')
    fdtd.set('direction', 'Backward')
    fdtd.set('x', 0.0)
    fdtd.set('x span', 2 * PX)
    fdtd.set('y', 0.0)
    fdtd.set('y span', 2 * PY)
    fdtd.set('z', 2.4 * UM)
    fdtd.set('polarization angle', 0.0)          # E along x for z injection
    fdtd.set('wavelength start', 3.6 * UM)
    fdtd.set('wavelength stop', 6.0 * UM)
    fdtd.addpower()
    fdtd.set('name', 'T')
    fdtd.set('monitor type', '2D Z-normal')
    fdtd.set('x', 0.0)
    fdtd.set('x span', PX)
    fdtd.set('y', 0.0)
    fdtd.set('y span', PY)
    fdtd.set('z', -1.8 * UM)
    fdtd.set('override global monitor settings', True)
    fdtd.set('frequency points', 400)
    for name, x, y, z in (('pt_air', 0.31 * PX, 0.23 * PY, 1.6 * UM),
                          ('pt_in', 0.30 * UM, 0.35 * UM, 0.3 * UM)):
        fdtd.addtime()
        fdtd.set('name', name)
        fdtd.set('monitor type', 'Point')
        fdtd.set('x', x)
        fdtd.set('y', y)
        fdtd.set('z', z)


def ringdown_pole(t, x, lam_lo=3.7e-6, lam_hi=5.8e-6):
    k = max(1, len(t) // 2000)
    s, c = mpm_poles(t[::k], x[::k], n_max=24, tol=1e-8)
    w, G = np.abs(s.imag), -2 * s.real
    lam = np.where(w > 0, 2 * np.pi * C0 / np.maximum(w, 1e-30), np.inf)
    ok = (lam > lam_lo) & (lam < lam_hi) & (G > 0)
    En = np.where(ok, np.abs(c) ** 2 / np.maximum(G, 1e-30), -1)
    order = np.argsort(-En)
    poles = [(float(lam[i] * 1e6), float(w[i] / G[i]), float(En[i] / En[order[0]]))
             for i in order[:6] if En[i] > 0]
    return poles


def run_one(fdtd, ne, n_ge, dx, t_end):
    tag = f'ne{ne:.2e}_n{n_ge:.3f}_dx{dx * 1e9:.0f}'
    os.makedirs(OUT, exist_ok=True)
    path = os.path.join(OUT, tag + '.npz')
    if os.path.exists(path):
        return dict(np.load(path, allow_pickle=True))
    t0 = time.time()
    build(fdtd, ne, n_ge, dx, t_end)
    fsp = os.path.join(OUT, tag + '.fsp')
    run_engine(fdtd, fsp)
    tr = {}
    for name in ('pt_air', 'pt_in'):
        t = np.asarray(fdtd.getdata(name, 't')).ravel()
        ex = np.asarray(fdtd.getdata(name, 'Ex')).ravel()
        tr[name] = (t, ex)
    f = np.asarray(fdtd.getdata('T', 'f')).ravel()
    T = -np.asarray(fdtd.transmission('T')).ravel()
    out = dict(ne=ne, n_ge=n_ge, dx=dx, f=f, T=T, wall=time.time() - t0,
               t_air=tr['pt_air'][0], ex_air=tr['pt_air'][1], t_in=tr['pt_in'][0], ex_in=tr['pt_in'][1])
    np.savez(path, **out)
    for fn in (fsp, os.path.join(OUT, tag + '_p0.log')):
        if os.path.exists(fn):
            os.remove(fn)
    print(f'  {tag}: {out["wall"]:.0f} s', flush=True)
    return out


def analyse(r, t_after=0.25e-12):
    res = {}
    for key in ('air', 'in'):
        t, x = r[f't_{key}'], r[f'ex_{key}']
        m = t >= t_after
        res[key] = ringdown_pole(t[m], x[m])
    lam_T = C0 / r['f']
    i = int(np.argmin(r['T']))
    res['T_min'] = (float(lam_T[i] * 1e6), float(r['T'][i]))
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ne', type=float, nargs='+', default=[0.0, 1.6e19, 3.2e20])
    ap.add_argument('--n-ge', type=float, default=3.98)
    ap.add_argument('--dx', type=float, default=20e-9)
    ap.add_argument('--t-end', type=float, default=4e-12)
    a = ap.parse_args()
    fdtd = lc.open_fdtd()
    summary = []
    try:
        for ne in a.ne:
            r = run_one(fdtd, ne, a.n_ge, a.dx, a.t_end)
            res = analyse(r)
            lam_p, Q_p = PAPER.get(ne, (np.nan, np.nan))
            best = res['air'][0] if res['air'] else (np.nan, np.nan, 0)
            print(f'N_e {ne:.2e}: Lumerical {best[0]:.3f} um, Q {best[1]:.0f} | paper {lam_p} um, Q {Q_p} '
                  f'| T min at {res["T_min"][0]:.3f} um | poles(air) {res["air"][:3]} | poles(in) {res["in"][:3]}',
                  flush=True)
            summary.append(dict(ne=ne, n_ge=a.n_ge, dx=a.dx, lum_lam=best[0], lum_Q=best[1],
                                paper_lam=lam_p, paper_Q=Q_p, T_min=res['T_min'],
                                poles_air=res['air'], poles_in=res['in'], wall=float(r['wall'])))
    finally:
        fdtd.close()
    with open(os.path.join(OUT, f'summary_n{a.n_ge:.3f}_dx{a.dx * 1e9:.0f}.json'), 'w') as fh:
        json.dump(summary, fh, indent=1)


if __name__ == '__main__':
    main()
