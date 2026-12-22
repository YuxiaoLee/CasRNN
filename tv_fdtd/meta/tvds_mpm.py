"""Free ring-down continuation of every run for a grid of cut times (matrix pencil on the
complex envelopes, poles shared by 'out' and 'down').

Two prefixes per cut c:
    'pre'   [t_s, min(c, t_first_step))   the unmodulated part only (the schedule is known),
            so the continuation is exact until the first carrier step
    'all'   [t_s, c)                      the naive choice that ignores the schedule
Returns the fit on the prefix and the extrapolation after it, plus the poles, for every run in
tvds_env.npz -> runs/tvds/tvds_mpm.npz.
"""
import os
import sys
from multiprocessing import Pool

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
CUT_GRID = np.arange(50, 301, 10)
TS = 20
K_MAX = 16
MIN_LEN = 12


def mpm_joint(X, tol=1e-5, max_order=K_MAX):
    """X: [L, C] complex. Shared poles z (|z| < 1) and amplitudes c [C, M]."""
    L = X.shape[0]
    P = max(2, L // 2)
    Hk = np.concatenate([np.lib.stride_tricks.sliding_window_view(X[:, ch], P + 1)
                         for ch in range(X.shape[1])], 0)
    _, s, Vh = np.linalg.svd(Hk, full_matrices=False)
    M = int(min(max_order, P - 1, max(1, np.sum(s > tol * s[0]))))
    V = Vh[:M].T
    z = np.linalg.eigvals(np.linalg.pinv(V[:-1]) @ V[1:])
    z = z[np.abs(z) < 1.0]
    if len(z) == 0:
        return z, np.zeros((X.shape[1], 0), complex)
    Ab = z[None, :] ** np.arange(L)[:, None]
    c = np.linalg.lstsq(Ab, X, rcond=None)[0].T
    return z, c


def one(args):
    A, s1, T = args                                   # A: [T, C]
    n = len(CUT_GRID)
    out = {k: np.zeros((n, T, A.shape[1]), np.complex64) for k in ('pre', 'all')}
    poles = {k: np.zeros((n, K_MAX), np.complex64) for k in ('pre', 'all')}
    amps = {k: np.zeros((n, A.shape[1], K_MAX), np.complex64) for k in ('pre', 'all')}
    npole = {k: np.zeros(n, np.int16) for k in ('pre', 'all')}
    for j, c in enumerate(CUT_GRID):
        for kind, end in (('pre', min(c, s1)), ('all', c)):
            if end - TS < MIN_LEN:
                continue
            z, cc = mpm_joint(A[TS:end].astype(np.complex128))
            if len(z) == 0:
                continue
            k = np.arange(T - TS)
            out[kind][j, TS:] = ((z[None, :] ** k[:, None]) @ cc.T).astype(np.complex64)
            m = len(z)
            poles[kind][j, :m] = z
            amps[kind][j, :, :m] = cc
            npole[kind][j] = m
    return (out['pre'], out['all'], poles['pre'], amps['pre'], npole['pre'], poles['all'],
            amps['all'], npole['all'])


def main():
    d = np.load(os.path.join(HERE, 'runs', 'tvds', 'tvds_env.npz'))
    A = np.stack([d['A_out'], d['A_down']], -1)
    T = A.shape[1]
    s1 = np.floor(d['sched'][:, 2] / 10e-15).astype(int)      # first carrier step, grid index
    with Pool(4) as p:
        res = p.map(one, [(A[i], s1[i], T) for i in range(len(A))], chunksize=4)
    pre, al, poles, amps, npole, poles_a, amps_a, npole_a = (np.stack(x) for x in zip(*res))
    np.savez(os.path.join(HERE, 'runs', 'tvds', 'tvds_mpm.npz'), run=d['run'], cut_grid=CUT_GRID,
             pre=pre, all=al, poles=poles, amps=amps, npole=npole, poles_all=poles_a,
             amps_all=amps_a, npole_all=npole_a)
    print(f'{len(A)} runs, {len(CUT_GRID)} cuts; mean #poles (pre, cut 100) '
          f'{npole[:, list(CUT_GRID).index(100)].mean():.1f}')


if __name__ == '__main__':
    main()
