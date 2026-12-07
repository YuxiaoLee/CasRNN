"""Checks libtvdrude.so against closed-form results through test_harness (no Lumerical).

Natural units, lambda = 1, so k = w0 = 2*pi and one optical period is 1.

1. Flash ionisation: wp jumps 0 -> wp in vacuum. Forward/backward E amplitudes
   (1 +- w0/W)/2 at W = sqrt(w0^2 + wp^2), plus a static wiggler mode H = wp^2/W^2.
2. Temporal boundary: eps jumps 1 -> 4 through delta_eps_inf, D and B continuous.
   Forward/backward E amplitudes 3/8 and -1/8 at w0/2.
3. Smooth pump ramp with collisions, an index change and partial recombination,
   against a tight ODE integration of the same uniform-medium model.

Each case runs at three resolutions; the error should drop as the grid is refined, down
to the float32 floor of the plugin interface.
"""
import os
import subprocess
import sys
import tempfile

import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import minimize_scalar

HERE = os.path.dirname(os.path.abspath(__file__))
PLUGIN = os.path.join(HERE, 'libtvdrude.so')
HARNESS = os.path.join(HERE, 'test_harness')
K = W0 = 2 * np.pi
NWL = 4


def run_harness(ppw, t_end, U=1.0, wp=0.0, gamma=0.0, deps=0.0, level_on=0.0,
                t_on=0.0, tau_on=0.0, level_off=0.0, t_off=0.0, tau_off=0.0):
    dz = 1.0 / ppw
    dt = 0.5 * dz
    nz = NWL * ppw
    nsteps = int(round(t_end / dt))
    with tempfile.TemporaryDirectory() as tmp:
        out = os.path.join(tmp, 'rec.bin')
        params = [nz, dz, dt, nsteps, 1, U, K, wp, gamma, deps,
                  level_on, t_on, tau_on, level_off, t_off, tau_off]
        subprocess.run([HARNESS, PLUGIN, out], input=' '.join(f'{p:.17g}' for p in params),
                       text=True, check=True)
        with open(out, 'rb') as f:
            nrec = int(np.frombuffer(f.read(8), np.int64)[0])
            rec = np.frombuffer(f.read(), np.float64).reshape(nrec, 6)
    return dict(tE=rec[:, 0], aE=rec[:, 1] + 1j * rec[:, 2],
                tH=rec[:, 3], aH=rec[:, 4] + 1j * rec[:, 5])


def fit_two_waves(t, a, W_guess, t0, with_const):
    """a(t) ~ f e^{-iW(t-t0)} + b e^{+iW(t-t0)} [+ c]; W by 1D search, rest linear."""
    def design(W):
        cols = [np.exp(-1j * W * (t - t0)), np.exp(1j * W * (t - t0))]
        if with_const:
            cols.append(np.ones_like(t))
        return np.stack(cols, 1)

    def resid(W):
        A = design(W)
        coef = np.linalg.lstsq(A, a, rcond=None)[0]
        return np.linalg.norm(A @ coef - a)

    W = minimize_scalar(resid, bounds=(0.95 * W_guess, 1.05 * W_guess),
                        method='bounded', options=dict(xatol=1e-12)).x
    coef = np.linalg.lstsq(design(W), a, rcond=None)[0]
    return W, coef


def test_flash(ppw, wp=W0):
    t_b, t_end = 2.0, 12.0
    r = run_harness(ppw, t_end, wp=wp, level_on=1.0, t_on=t_b)
    W = np.sqrt(W0**2 + wp**2)
    m = r['tE'] > t_b + 0.5
    Wf, (f, b, c) = fit_two_waves(r['tE'][m], r['aE'][m], W, t_b, True)
    mh = r['tH'] > t_b + 0.5
    _, (_, _, hw) = fit_two_waves(r['tH'][mh], r['aH'][mh], Wf, t_b, True)
    exact = dict(W=W, fwd=(1 + W0 / W) / 2, bwd=(1 - W0 / W) / 2, wiggler=wp**2 / W**2)
    got = dict(W=Wf, fwd=abs(f), bwd=abs(b), wiggler=abs(hw))
    return exact, got


def test_boundary(ppw):
    t_b, t_end = 2.0, 14.0
    r = run_harness(ppw, t_end, deps=3.0, level_on=1.0, t_on=t_b)
    m = r['tE'] > t_b + 0.5
    Wf, (f, b) = fit_two_waves(r['tE'][m], r['aE'][m], W0 / 2, t_b, False)
    exact = dict(W=W0 / 2, fwd=3 / 8, bwd=1 / 8)
    got = dict(W=Wf, fwd=abs(f), bwd=abs(b))
    return exact, got


SMOOTH = dict(U=2.0, wp=1.2 * W0, gamma=0.15 * W0, deps=0.5, level_on=1.0, t_on=2.0,
              tau_on=1.5, level_off=0.3, t_off=6.0, tau_off=2.0)


def _g(p, t):
    def ramp(t, t0, tau):
        x = np.clip((t - t0) / tau, 0.0, 1.0)
        return 0.5 - 0.5 * np.cos(np.pi * x)

    def dramp(t, t0, tau):
        inside = (t > t0) & (t < t0 + tau)
        return np.where(inside, 0.5 * np.pi / tau * np.sin(np.pi * (t - t0) / tau), 0.0)
    g = p['level_on'] * ramp(t, p['t_on'], p['tau_on']) \
        + (p['level_off'] - p['level_on']) * ramp(t, p['t_off'], p['tau_off'])
    dg = p['level_on'] * dramp(t, p['t_on'], p['tau_on']) \
        + (p['level_off'] - p['level_on']) * dramp(t, p['t_off'], p['tau_off'])
    return g, dg


def ode_reference(p, t_end, t_eval_E, t_eval_H):
    """Continuum uniform medium, e^{ikz} amplitudes of (D, H, J, P); E = (D-P)/eps(t)."""
    wp2, gam, U, deps = p['wp']**2, p['gamma'], p['U'], p['deps']

    def rhs(t, y):
        D, H, J, P = y
        g, dg = _g(p, np.array(t))
        g, dg = float(g), float(dg)
        E = (D - P) / (U + deps * g)
        r = -dg / g if (dg < 0 and g > 0) else 0.0
        return [-1j * K * H, -1j * K * E, -(gam + r) * J + wp2 * g * E, J]

    y0 = np.array([U, np.sqrt(U), 0, 0], complex)
    edges = sorted({0.0, p['t_on'], p['t_on'] + p['tau_on'], p['t_off'],
                    p['t_off'] + p['tau_off'], t_end})
    ts, ys = [], []
    for a, b in zip(edges[:-1], edges[1:]):
        sol = solve_ivp(rhs, (a, b), y0, method='DOP853', rtol=1e-11, atol=1e-13,
                        dense_output=True)
        ts.append((a, b))
        ys.append(sol.sol)
        y0 = sol.y[:, -1]

    def evaluate(t):
        out = np.empty((4, t.size), complex)
        for (a, b), s in zip(ts, ys):
            m = (t >= a) & (t <= b)
            out[:, m] = s(t[m])
        return out

    yE, yH = evaluate(t_eval_E), evaluate(t_eval_H)
    g, _ = _g(p, t_eval_E)
    E = (yE[0] - yE[3]) / (U + deps * g)
    return E, yH[1]


def test_smooth(ppw):
    t_end = 12.0
    r = run_harness(ppw, t_end, **SMOOTH)
    E, H = ode_reference(SMOOTH, t_end, r['tE'], r['tH'])
    return (np.max(np.abs(r['aE'] - E)) / np.max(np.abs(E)),
            np.max(np.abs(r['aH'] - H)) / np.max(np.abs(H)))


def main():
    if not (os.path.exists(PLUGIN) and os.path.exists(HARNESS)):
        sys.exit('run ./build.sh first')
    ppws = (20, 40, 80)

    print('1. flash ionisation, wp = w0 (relative error vs closed form)')
    for ppw in ppws:
        ex, got = test_flash(ppw)
        print(f'   ppw={ppw:3d}  ' + '  '.join(
            f'{k}: {got[k]:.5f} vs {ex[k]:.5f} ({abs(got[k] / ex[k] - 1):.1e})' for k in ex))

    print('2. temporal boundary, eps 1 -> 4')
    for ppw in ppws:
        ex, got = test_boundary(ppw)
        print(f'   ppw={ppw:3d}  ' + '  '.join(
            f'{k}: {got[k]:.5f} vs {ex[k]:.5f} ({abs(got[k] / ex[k] - 1):.1e})' for k in ex))

    print('3. smooth ramp + collisions + index change + recombination (max error vs ODE)')
    for ppw in ppws:
        eE, eH = test_smooth(ppw)
        print(f'   ppw={ppw:3d}  E: {eE:.2e}   H: {eH:.2e}')


if __name__ == '__main__':
    main()
