"""Time-interface benchmark from Rawat, Mukherjee & Shvets, arXiv:2601.11003v2, Sec. 4.1:
the metasurface-guided wave (MGW) at k_x = 0.92 pi/p_x, k_y = 0 is at 70.1 THz (~4.27 um);
carriers in the hot spot go N_e: 0 -> 3.2e20 cm^-3 over ~16 fs at t = 3000 fs, and the probe's
spectrum afterwards peaks at ~59.4 THz (~5.05 um), "exactly" the eigenmode prediction.

Here: the same unit cell as bench_rawat.py with Bloch x boundaries at that k_x (periodic y,
PML z). A z dipole and an x dipole off-centre in the block, short pulse at 70 THz, excite the
guided band; the plugin ramps the carriers on (raised cosine, 16 fs) at 3000 fs.
    ti      the time-interface run: spectrum before and after 3000 fs
    static  carriers present from t = 0: eigenfrequency of the band at N_e = 3.2e20
"""
import argparse, json, os, sys, time
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE)); sys.path.insert(0, HERE)
import lum_common as lc                      # noqa: E402
from screen2d import run_engine, mpm_poles   # noqa: E402
import bench_rawat as B                      # noqa: E402

UM = 1e-6
KX = 0.92 * np.pi / B.PX
NE_PEC = 3.2e20
T_TI, TAU_TI = 3000e-15, 16e-15
OUT = os.path.join(HERE, 'runs', 'bench_rawat_ti')


def build(fdtd, mode, t_end, n_ge=3.98, dx=20e-9):
    # start from the static benchmark cell, then swap boundaries and sources
    B.build(fdtd, NE_PEC, n_ge, dx, t_end)
    fdtd.select('source'); fdtd.delete()
    fdtd.select('T'); fdtd.delete()
    fdtd.select('FDTD')
    fdtd.set('x min bc', 'Bloch')
    fdtd.set('set based on source angle', False)
    fdtd.set('bloch units', 'SI')
    fdtd.set('kx', KX)
    if mode == 'ti':
        fdtd.setmaterial('hotspot', 'level_on', 1.0)
        fdtd.setmaterial('hotspot', 't_on', T_TI)
        fdtd.setmaterial('hotspot', 'tau_on', TAU_TI)
    for name, ax, (x, y, z) in (('dz', 'z', (0.21 * UM, 0.33 * UM, 0.25 * UM)),
                                ('dxp', 'x', (-0.27 * UM, 0.41 * UM, 0.35 * UM))):
        fdtd.adddipole()
        fdtd.set('name', name)
        fdtd.set('x', x); fdtd.set('y', y); fdtd.set('z', z)
        fdtd.set('theta', 0.0 if ax == 'z' else 90.0)
        fdtd.set('phi', 0.0)
        fdtd.set('set time domain', True)
        fdtd.set('optimize for short pulse', False)
        fdtd.set('pulse type', 'standard')
        fdtd.set('frequency', 70e12)
        fdtd.set('pulselength', 60e-15)
        fdtd.set('offset', 200e-15)


def run(mode, t_end):
    os.makedirs(OUT, exist_ok=True)
    path = os.path.join(OUT, mode + '.npz')
    if os.path.exists(path):
        return dict(np.load(path))
    fdtd = lc.open_fdtd()
    try:
        t0 = time.time()
        build(fdtd, mode, t_end)
        fsp = os.path.join(OUT, mode + '.fsp')
        run_engine(fdtd, fsp)
        out = dict(wall=0.0)
        for name in ('pt_air', 'pt_in'):
            t = np.asarray(fdtd.getdata(name, 't')).ravel()
            for c in ('Ex', 'Ey', 'Ez'):
                out[f'{name}_{c}'] = np.asarray(fdtd.getdata(name, c)).ravel()
            out['t'] = t
        out['wall'] = time.time() - t0
        np.savez(path, **out)
        for f in (fsp, os.path.join(OUT, mode + '_p0.log')):
            if os.path.exists(f):
                os.remove(f)
        print(f'  {mode}: {out["wall"]:.0f} s', flush=True)
        return out
    finally:
        fdtd.close()


def peaks(t, x, t0, t1, f_lo=50e12, f_hi=80e12):
    m = (t >= t0) & (t <= t1)
    tt, xx = t[m], x[m]
    dt = tt[1] - tt[0]
    n = 1 << int(np.ceil(np.log2(16 * len(xx))))
    X = np.fft.fft(xx * np.hanning(len(xx)), n)
    f = np.fft.fftfreq(n, dt)
    sel = (np.abs(f) >= f_lo) & (np.abs(f) <= f_hi)
    i = np.argmax(np.where(sel, np.abs(X), 0))
    return float(abs(f[i]))


def poles(t, x, t0, t1):
    m = (t >= t0) & (t <= t1)
    k = max(1, m.sum() // 2000)
    s, c = mpm_poles(t[m][::k], x[m][::k], n_max=24, tol=1e-8)
    w, G = s.imag, -2 * s.real
    En = np.abs(c) ** 2 / np.maximum(np.abs(G), 1e-3 * np.abs(w))
    o = np.argsort(-En)
    return [(float(abs(w[i]) / (2 * np.pi) / 1e12), float(abs(w[i]) / G[i]) if G[i] > 0 else np.inf,
             float(En[i] / En[o[0]])) for i in o[:6]]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('modes', nargs='+', choices=['ti', 'static'])
    a = ap.parse_args()
    res = {}
    for mode in a.modes:
        r = run(mode, 4.2e-12 if mode == 'ti' else 2.5e-12)
        t = r['t']
        for name in ('pt_in_Ez', 'pt_in_Ex', 'pt_air_Ez'):
            x = np.real(r[name])
            if mode == 'ti':
                pre = (peaks(t, x, 0.5e-12, T_TI), poles(t, x, 0.6e-12, T_TI)[:3])
                post = (peaks(t, x, T_TI + 0.05e-12, t[-1]), poles(t, x, T_TI + 0.05e-12, t[-1])[:3])
                res[f'{mode}_{name}'] = dict(pre_peak_THz=pre[0], pre_poles=pre[1],
                                             post_peak_THz=post[0], post_poles=post[1])
            else:
                res[f'{mode}_{name}'] = dict(peak_THz=peaks(t, x, 0.4e-12, t[-1]),
                                             poles=poles(t, x, 0.45e-12, t[-1])[:3])
            print(mode, name, res[f'{mode}_{name}'], flush=True)
    print('paper: 70.1 THz before, ~59.4 THz after the time interface', flush=True)
    json.dump(res, open(os.path.join(OUT, 'summary.json'), 'a'), indent=1)


if __name__ == '__main__':
    main()
