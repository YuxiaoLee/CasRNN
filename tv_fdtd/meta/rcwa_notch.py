"""Quasi-BIC Q vs a corner notch on the P=1.0, w=0.5, h=0.4 um Si strip (TE, normal incidence)."""
import numpy as np, grcwa, json, sys
from multiprocessing import Pool
from scipy.optimize import least_squares
N_SI = 3.48; P, W, H = 1.0, 0.5, 0.4

def eps_row(Nx, w_left, w_right):
    x = (np.arange(Nx) + 0.5) / Nx * P - P / 2
    return np.where((x > -w_left) & (x < w_right), N_SI**2, 1.0)

def T_of(lam, wn, hn, Nx=500, nG=61):
    out = []
    lower = np.repeat(eps_row(Nx, W / 2, W / 2).reshape(Nx, 1), 4, 1)
    upper = np.repeat(eps_row(Nx, W / 2, W / 2 - wn).reshape(Nx, 1), 4, 1)
    for l in lam:
        o = grcwa.obj(nG, [P, 0], [0, 0.01], 1.0 / l, 0.0, 0.0, verbose=0)
        o.Add_LayerUniform(1.0, 1.0)
        o.Add_LayerGrid(hn, Nx, 4) if hn > 0 else None
        o.Add_LayerGrid(H - hn, Nx, 4)
        o.Add_LayerUniform(1.0, 1.0)
        o.Init_Setup(Gmethod=0)
        o.MakeExcitationPlanewave(0.0, 0.0, 1.0, 0.0, order=0)
        o.GridLayer_geteps(np.concatenate(([upper.ravel()] if hn > 0 else []) + [lower.ravel()]))
        R, T = o.RT_Solve(normalize=1)
        out.append(T)
    return np.array(out)

def fano_fit(lam, T):
    w = 2 * np.pi / lam
    def model(p):
        a, b, w0, g, q = p
        e = (w - w0) / (g / 2)
        return a + b * (q + e) ** 2 / (1 + e ** 2)
    i = np.argmax(np.abs(T - np.median(T)))
    p0 = [np.median(T), -0.5, w[i], 2e-3 * w[i], 0.0]
    s = least_squares(lambda p: model(p) - T, p0)
    return s.x[2] / abs(s.x[3]), 2 * np.pi / s.x[2], float(np.sqrt(np.mean(s.fun ** 2)))

def one(a):
    wn, hn = a
    lam = np.linspace(1.50, 1.60, 801)
    T = T_of(lam, wn, hn)
    i = np.argmax(np.abs(np.gradient(T)))
    sel = np.abs(lam - lam[i]) < 0.02
    Q, l0, rms = fano_fit(lam[sel], T[sel])
    return dict(wn=wn, hn=hn, Q=float(Q), lam0=float(l0), rms=rms, Tmin=float(T.min()), Tmax=float(T.max()))

if __name__ == "__main__":
    jobs = [(wn, hn) for wn in (0.03, 0.06, 0.10) for hn in (0.1, 0.2)]
    with Pool(6) as p:
        for r in p.map(one, jobs):
            print(r, flush=True)
