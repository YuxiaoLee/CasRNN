"""RCWA (grcwa) scan of a suspended Si strip grating, TE (E along the strips), to place a bright
guided-mode resonance and the symmetry-protected dark mode (BIC at normal incidence, visible as a
narrow Fano feature off normal) near 1.55 um."""
import sys, json
import numpy as np, grcwa

N_SI = 3.48

def spectrum(P, w, h, lam, theta_deg=0.0, nG=61, Nx=400):
    out = []
    x = (np.arange(Nx) + 0.5) / Nx * P
    eps = np.repeat(np.where(np.abs(x - P / 2) < w / 2, N_SI**2, 1.0).reshape(Nx, 1), 4, axis=1).astype(float)
    for l in lam:
        obj = grcwa.obj(nG, [P, 0], [0, 0.01], 1.0 / l, np.deg2rad(theta_deg), 0.0, verbose=0)
        obj.Add_LayerUniform(1.0, 1.0)
        obj.Add_LayerGrid(h, Nx, 4)
        obj.Add_LayerUniform(1.0, 1.0)
        obj.Init_Setup(Gmethod=0)
        obj.MakeExcitationPlanewave(0.0, 0.0, 1.0, 0.0, order=0)   # s-pol: E along y (strips)
        obj.GridLayer_geteps(eps.ravel())
        R, T = obj.RT_Solve(normalize=1)
        out.append(T)
    return np.array(out)

def _one(args):
    P, ff, h = args
    lam = np.linspace(1.30, 1.80, 501)
    T0 = spectrum(P, ff * P, h, lam, 0.0)
    T1 = spectrum(P, ff * P, h, lam, 1.0)
    d = np.abs(T1 - T0)
    return dict(P=P, ff=ff, h=h, Tmin0=float(T0.min()), lam_Tmin0=float(lam[T0.argmin()]),
                lam_dark=float(lam[d.argmax()]), dmax=float(d.max()), T0=T0.tolist(), T1=T1.tolist())

if __name__ == "__main__":
    from multiprocessing import Pool
    jobs = [(P, ff, h) for P in (0.80, 0.90, 1.00) for ff in (0.4, 0.5, 0.6) for h in (0.22, 0.30, 0.40)]
    with Pool(14) as pool:
        res = pool.map(_one, jobs)
    for r in res:
        print({k: r[k] for k in ("P", "ff", "h", "Tmin0", "lam_Tmin0", "lam_dark", "dmax")})
    json.dump(res, open(sys.argv[1], "w"))
