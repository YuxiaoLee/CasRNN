"""Turn tvds runs into ML arrays: complex envelopes on a 10 fs grid plus the known schedule.

x(t) = Re[A(t) exp(i 2 pi f_ref t)], A band-limited to |f - f_ref| < 40 THz (Tukey taper from
30 THz) and resampled exactly in the frequency domain (the trace starts at zero and has decayed
by ~1e-4 at T_END, so the periodic wrap is negligible). The probe band 1.42-1.66 um is
-14..+16 THz around f_ref = 194.6 THz.

    python tvds_prep.py            # -> runs/tvds/tvds_env.npz
"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from tvds import OUT, manifest, run_path, level, MONITORS          # noqa: E402

DT_ENV = 10e-15
B_PASS, B_STOP = 30e12, 40e12
GEO_KEYS = ('H', 'Hu', 'gap', 'wn', 'hn')


def envelope(t, x, n_env, f_ref):
    N = len(x)
    T = N * (t[1] - t[0])
    X = np.fft.fft(x)
    f = np.fft.fftfreq(N, t[1] - t[0])
    fe = np.fft.fftfreq(n_env, T / n_env)                  # envelope bins, same df = 1/T
    k_ref = int(round(f_ref * T))
    idx = k_ref + np.round(fe * T).astype(int)
    a = np.abs(fe)
    w = np.where(a < B_PASS, 1.0,
                 np.where(a < B_STOP, 0.5 + 0.5 * np.cos(np.pi * (a - B_PASS) / (B_STOP - B_PASS)),
                          0.0))
    E = X[idx] * w
    A = np.fft.ifft(E) * n_env / N * 2.0
    te = t[0] + np.arange(n_env) * T / n_env
    return te, A, k_ref / T


def main():
    runs = [x for x in manifest() if os.path.exists(run_path(x['run']))]
    d0 = np.load(run_path(runs[0]['run']))
    t = d0['t']
    T = len(t) * (t[1] - t[0])
    n_env = int(round(T / DT_ENV))
    f_ref0 = 2.99792458e8 / 1540e-9
    env = {m: np.zeros((len(runs), n_env), np.complex64) for m in MONITORS}
    g = np.zeros((len(runs), n_env), np.float32)
    for i, x in enumerate(runs):
        d = np.load(run_path(x['run']))
        assert len(d['t']) == len(t)
        for m in MONITORS:
            te, A, f_ref = envelope(d['t'], d[m].astype(float), n_env, f_ref0)
            env[m][i] = A
        g[i] = level(te, x['sched'])
    sch = np.array([[x['sched'][k] for k in ('dn_tot', 'f1', 't1', 'tau1', 't2', 'tau2')]
                    for x in runs])
    geo = np.array([[x['geo'][k] for k in GEO_KEYS] for x in runs], float)
    split = np.array([x['split'] for x in runs])
    out = os.path.join(OUT, 'tvds_env.npz')
    np.savez(out, t=te.astype(np.float64), f_ref=f_ref, g=g, sched=sch, geo=geo, split=split,
             run=np.array([x['run'] for x in runs]), geo_id=np.array([x['geo_id'] for x in runs]),
             **{'A_' + m: env[m] for m in MONITORS})
    # round-trip check on the first run
    te, A, f_ref = envelope(t, d0['out'].astype(float), n_env, f_ref0)
    Ai = np.interp(t, te, A.real) + 1j * np.interp(t, te, A.imag)
    xr = np.real(Ai * np.exp(2j * np.pi * f_ref * t))
    m = t > 0.3e-12
    err = np.sum((xr[m] - d0['out'][m]) ** 2) / np.sum(d0['out'][m].astype(float) ** 2)
    print(f'{len(runs)} runs -> {out}; n_env {n_env}, f_ref {f_ref/1e12:.3f} THz, '
          f'round-trip NMSE (linear interp) {err:.2e}')


if __name__ == '__main__':
    main()
