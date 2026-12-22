"""RCWA cross-check of the mode-crossing structure (cross_scan.py): Si strip grating P = 1000,
W = 500, height H, corner notch (wn x hn) at the top right, top `top` nm pumped with a lossless
Drude change eps(w) = eps_Si - wp2/w^2 that gives (n + dn)^2 at lam_ref. TE (E along the strips),
normal incidence. Resonances (wavelength, Q) from AAA rational fits of T(omega): |t|^2 has poles
at the resonances and their conjugates.

    python rcwa_cross.py --H 600 --notch 30 100 --top 200 --dn 0 -0.09 -0.12 -0.15 -0.25
"""
import argparse
from multiprocessing import Pool

import numpy as np
import grcwa

N_SI = 3.48
EPS_SI = N_SI ** 2
P, W = 1.0, 0.5            # um


def eps_row(Nx, eps, x_right):
    x = (np.arange(Nx) + 0.5) / Nx * P - P / 2
    return np.where((x > -W / 2) & (x < x_right), eps, 1.0)


def T_of(lam, H, wn, hn, top, dn, lam_ref, Nx=1000, nG=61, pump='top'):
    wp2 = EPS_SI - (N_SI + dn) ** 2                  # in units of w_ref^2
    out = []
    for l in lam:
        e_p = EPS_SI - wp2 * (l / lam_ref) ** 2       # Drude at this wavelength
        # layers top to bottom: [H-hn, H] notched, [H-top, H-hn] pumped full width, rest Si
        layers = []
        yp0, yp1 = (H - top, H) if pump == 'top' else (H / 2 - top / 2, H / 2 + top / 2)
        cuts = sorted({round(v, 9) for v in (0.0, H - hn, yp0, yp1, H)})
        for ya, yb in reversed(list(zip(cuts[:-1], cuts[1:]))):
            mid = 0.5 * (ya + yb)
            eps = e_p if (dn and yp0 < mid < yp1) else EPS_SI
            xr = W / 2 - wn if mid > H - hn else W / 2
            layers.append((yb - ya, eps_row(Nx, eps, xr)))
        o = grcwa.obj(nG, [P, 0], [0, 0.01], 1.0 / l, 0.0, 0.0, verbose=0)
        o.Add_LayerUniform(1.0, 1.0)
        for thick, _ in layers:
            o.Add_LayerGrid(thick, Nx, 4)
        o.Add_LayerUniform(1.0, 1.0)
        o.Init_Setup(Gmethod=0)
        o.MakeExcitationPlanewave(0.0, 0.0, 1.0, 0.0, order=0)
        o.GridLayer_geteps(np.concatenate([np.repeat(row.reshape(Nx, 1), 4, 1).ravel()
                                           for _, row in layers]))
        R, T = o.RT_Solve(normalize=1)
        out.append(T)
    return np.array(out)


def T_bilayer(lam, H, Hu, gap, wn, hn, dn, lam_ref, Nx=1000, nG=61):
    """Two notched strips (upper height Hu, pumped uniformly; lower height H) with an air gap."""
    wp2 = EPS_SI - (N_SI + dn) ** 2
    out = []
    for l in lam:
        e_p = EPS_SI - wp2 * (l / lam_ref) ** 2 if dn else EPS_SI
        layers = [(hn, eps_row(Nx, e_p, W / 2 - wn)), (Hu - hn, eps_row(Nx, e_p, W / 2)),
                  (gap, None),
                  (hn, eps_row(Nx, EPS_SI, W / 2 - wn)), (H - hn, eps_row(Nx, EPS_SI, W / 2))]
        o = grcwa.obj(nG, [P, 0], [0, 0.01], 1.0 / l, 0.0, 0.0, verbose=0)
        o.Add_LayerUniform(1.0, 1.0)
        for thick, row in layers:
            if row is None:
                o.Add_LayerUniform(thick, 1.0)
            else:
                o.Add_LayerGrid(thick, Nx, 4)
        o.Add_LayerUniform(1.0, 1.0)
        o.Init_Setup(Gmethod=0)
        o.MakeExcitationPlanewave(0.0, 0.0, 1.0, 0.0, order=0)
        o.GridLayer_geteps(np.concatenate([np.repeat(row.reshape(Nx, 1), 4, 1).ravel()
                                           for _, row in layers if row is not None]))
        R, T = o.RT_Solve(normalize=1)
        out.append(T)
    return np.array(out)


def aaa(z, f, tol=1e-11, mmax=60):
    """AAA rational approximation (Nakatsukasa, Sete & Trefethen 2018): returns poles."""
    z, f = np.asarray(z, complex), np.asarray(f, complex)
    J = np.ones(len(z), bool)
    zj, fj = [], []
    R = np.full(len(z), np.mean(f))
    for _ in range(mmax):
        j = np.argmax(np.abs(f - R) * J)
        zj.append(z[j]); fj.append(f[j]); J[j] = False
        C = 1.0 / (z[J, None] - np.array(zj)[None, :])
        A = (f[J, None] - np.array(fj)[None, :]) * C
        _, _, Vh = np.linalg.svd(A, full_matrices=False)
        wj = Vh[-1].conj()
        N = C @ (wj * np.array(fj))
        D = C @ wj
        R = f.copy()
        R[J] = N / D
        if np.max(np.abs(f - R)) <= tol * np.max(np.abs(f)):
            break
    m = len(zj)
    B = np.eye(m + 1, dtype=complex); B[0, 0] = 0
    E = np.zeros((m + 1, m + 1), complex)
    E[0, 1:] = wj; E[1:, 0] = 1; E[1:, 1:] = np.diag(zj)
    from scipy.linalg import eig
    ev = eig(E, B, right=False)
    return ev[np.isfinite(ev)]


def one(args):
    H, wn, hn, top, dn, lam_ref, lo, hi, n, pump, bi = args
    lam = np.linspace(lo, hi, n)
    if bi:
        T = T_bilayer(lam, H, bi[1], bi[0], wn, hn, dn, lam_ref)
    else:
        T = T_of(lam, H, wn, hn, top, dn, lam_ref, pump=pump)
    k = 1.0 / lam                                     # frequency in 1/um
    kc = k.mean()
    poles = aaa(k - kc, T) + kc
    res = []
    for p in poles:
        if p.imag > 0 and 1.0 / hi < p.real < 1.0 / lo:
            res.append((1e3 / p.real, p.real / (2 * p.imag)))
    return dn, sorted(res)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--H', type=float, default=600)
    ap.add_argument('--notch', type=float, nargs=2, default=[30, 100])
    ap.add_argument('--top', type=float, default=200)
    ap.add_argument('--dn', type=float, nargs='+', default=[0.0])
    ap.add_argument('--lamref', type=float, default=1100)
    ap.add_argument('--band', type=float, nargs=2, default=[1070, 1150])
    ap.add_argument('--n', type=int, default=321)
    ap.add_argument('--procs', type=int, default=6)
    ap.add_argument('--pump', choices=['top', 'mid'], default='top')
    ap.add_argument('--bilayer', type=float, nargs=2, default=None, metavar=('GAP', 'HU'),
                    help='two strips: air gap and upper-strip height (nm); --dn pumps the upper')
    a = ap.parse_args()
    jobs = [(a.H / 1e3, a.notch[0] / 1e3, a.notch[1] / 1e3, a.top / 1e3, dn, a.lamref / 1e3,
             a.band[0] / 1e3, a.band[1] / 1e3, a.n, a.pump,
             None if a.bilayer is None else (a.bilayer[0] / 1e3, a.bilayer[1] / 1e3))
            for dn in a.dn]
    with Pool(min(a.procs, len(jobs))) as p:
        for dn, res in p.map(one, jobs):
            print(f'dn {dn:+.3f}: ' + '  '.join(f'{l:8.2f} nm Q {q:7.0f}' for l, q in res
                                                 if q > 20), flush=True)


if __name__ == '__main__':
    main()
