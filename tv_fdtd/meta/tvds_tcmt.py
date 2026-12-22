"""Calibrated quasi-static multi-mode TCMT on the tvds test geometries (the physics baseline).

Per geometry, from the static runs of tvds_cal.py (carriers fixed at CAL_DN levels):
  1. envelopes of 'out'/'down' on the 10 fs grid at the dataset's f_ref, matrix pencil on
     [0.2, 3] ps with poles shared by both monitors -> complex rates s_k and amplitudes;
  2. modes tracked from level to level by assignment on |delta s| (adiabatic eigen-branches);
  3. ports from reciprocity: the probe enters through the 'down' port, so a mode's amplitude at
     monitor ch is d_ch d_down P(s), with P(s) the Laplace transform of the known probe
     envelope; d_down = sqrt(c_down / P), d_out = c_out / (P d_down), sign kept continuous.
Dynamic run: carrier level x(t) (plasma frequency squared relative to dn = -0.08), s_k(x) and
d_k(x) by PCHIP, born-at-rest term -0.5 (d omega_k/dt)/omega_k, no coupling between modes;
mode amplitudes fitted by ridge least squares to the prefix (tvml.propagate_fit).
Variants: 'poles' (ports fixed at dn = 0) and 'ports' (level-dependent ports).

    python tvds_tcmt.py modes            # cache the mode tables of every calibrated geometry
    python tvds_tcmt.py eval             # predictions and metrics on calibrated test runs
"""
import argparse
import json
import os
import sys

import numpy as np
import torch
from scipy.interpolate import PchipInterpolator
from scipy.optimize import linear_sum_assignment

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)
import tvds                                                # noqa: E402
import tvml                                                # noqa: E402
from tvds_cal import CAL_DN, OUT as CAL_OUT, path_of       # noqa: E402
from tvds_mpm import mpm_joint                             # noqa: E402
from screen2d import wp2_for_dn, GAMMA, C0                 # noqa: E402

F_REF = 194.62186012780394e12          # tvds_env.npz f_ref (bin of the 8 ps record)
DT_ENV = 10e-15
K_KEEP = 12


def envelope_fixed(t, x, f_ref=F_REF, dt_env=DT_ENV, b_pass=30e12, b_stop=40e12):
    """Envelope at exactly f_ref (same convention as tvds_prep: x = Re[A exp(i 2 pi f_ref t)])."""
    N = len(x)
    X = np.fft.fft(x)
    f = np.fft.fftfreq(N, t[1] - t[0])
    a = np.abs(f - f_ref)
    w = np.where(a < b_pass, 1.0, np.where(a < b_stop, 0.5 + 0.5 * np.cos(
        np.pi * (a - b_pass) / (b_stop - b_pass)), 0.0)) * (f > 0)
    z = np.fft.ifft(X * w) * 2.0
    A = z * np.exp(-2j * np.pi * f_ref * t)
    te = np.arange(int(np.floor((t[-1] - t[0]) / dt_env)) + 1) * dt_env + t[0]
    return te, np.interp(te, t, A.real) + 1j * np.interp(te, t, A.imag)


def probe_laplace(s):
    """P(s) = int p(t) exp(-s t) dt for the probe envelope p (Gaussian, sigma 20 fs, centre
    100 fs, carrier 1540 nm vs f_ref), s in 1/ps."""
    sig, tc = tvds.PROBE_SIGMA * 1e12, tvds.PROBE_TC * 1e12
    dp = 2 * np.pi * (C0 / tvds.PROBE_LAM - F_REF) * 1e-12
    q = 1j * dp - s
    return np.sqrt(2 * np.pi) * sig * np.exp(q * tc + 0.5 * sig ** 2 * q ** 2)


def level_modes(g, k):
    d = np.load(path_of(g, k))
    t = d['t']
    X = np.stack([envelope_fixed(t, d[m].astype(float))[1] for m in ('out', 'down')], -1)
    X = X[tvml.TS:]
    z, c = mpm_joint(X, tol=1e-7, max_order=16)
    s = np.log(z) / tvml.DT                                    # 1/ps
    energy = (np.abs(c) ** 2).sum(0) / (2 * np.maximum(-s.real, 1e-3))
    return s, c, energy


def mode_table(g):
    """Tracked modes: s [L, K], ports d [L, 2, K] (normalized per mode to |d(0)| = 1)."""
    L = len(CAL_DN)
    s0, c0, e0 = level_modes(g, 0)
    keep = np.argsort(-e0)[:K_KEEP]
    keep = keep[(e0[keep] > 1e-6 * e0.max()) & (-s0[keep].real < 40)]
    K = len(keep)
    S = np.zeros((L, K), complex)
    Cm = np.zeros((L, 2, K), complex)
    S[0], Cm[0] = s0[keep], c0[:, keep]
    for l in range(1, L):
        s, c, e = level_modes(g, l)
        ok = (e > 1e-7 * e.max()) & (-s.real < 60)
        s, c = s[ok], c[:, ok]
        cost = np.abs(S[l - 1][:, None] - s[None, :])
        r, q = linear_sum_assignment(cost)
        S[l], Cm[l] = S[l - 1], Cm[l - 1]                       # unmatched: hold
        for i, j in zip(r, q):
            if cost[i, j] < 10.0:
                S[l, i], Cm[l, :, i] = s[j], c[:, j]
    # ports from reciprocity; amplitudes c are referenced to t_s, move them to t = 0
    ref = Cm * np.exp(-S * tvml.TS * tvml.DT)[:, None, :]
    P = probe_laplace(S)
    D = np.zeros_like(Cm)
    D[:, 1] = np.sqrt(ref[:, 1] / P)
    for l in range(1, L):                                       # continuous sign branch
        flip = np.abs(D[l, 1] + D[l - 1, 1]) < np.abs(D[l, 1] - D[l - 1, 1])
        D[l, 1] = np.where(flip, -D[l, 1], D[l, 1])
    D[:, 0] = ref[:, 0] / (P * D[:, 1])
    return S, D


def x_levels():
    w_ref = 2 * np.pi * C0 / tvds.LAM_REF
    wmax = wp2_for_dn(-0.08, w_ref, GAMMA)
    return np.array([wp2_for_dn(dn, w_ref, GAMMA) / wmax for dn in CAL_DN]), w_ref, wmax


def predict(D, i, cut, S, Dp, variant):
    """Prediction [T, C] for dataset sample i at cut index."""
    xl, w_ref, wmax = x_levels()
    dn_tot = D['sched'][i, 0]
    x = D['u'][i] * tvml.DN_SCALE / dn_tot * wp2_for_dn(dn_tot, w_ref, GAMMA) / wmax  # g(t) * rel
    x = np.clip(x, 0.0, 1.0)
    st = PchipInterpolator(xl, S.real, axis=0)(x) + 1j * PchipInterpolator(xl, S.imag, axis=0)(x)
    nu = st.imag
    wdot = np.zeros_like(nu)
    wdot[1:] = (nu[1:] - nu[:-1]) / tvml.DT
    diag = st - 0.5 * wdot / (tvml.W_REF + nu)
    if variant == 'ports':
        dt_ = (PchipInterpolator(xl, Dp.real, axis=0)(x) +
               1j * PchipInterpolator(xl, Dp.imag, axis=0)(x))          # T, 2, K
    else:
        dt_ = np.broadcast_to(Dp[0], (len(x),) + Dp[0].shape)
    M = torch.diag_embed(torch.tensor(diag, dtype=torch.complex64))[None]
    Cv = torch.tensor(dt_, dtype=torch.complex64)[None]
    A = torch.tensor(D['A'][i:i + 1])
    with torch.no_grad():
        y, _ = tvml.propagate_fit(M, Cv, A, torch.tensor([cut]))
    P = y[0].numpy()
    P[:cut] = D['A'][i, :cut]
    return P


def main():
    torch.set_num_threads(2)
    ap = argparse.ArgumentParser()
    ap.add_argument('stage', choices=['modes', 'eval'])
    a = ap.parse_args()
    geos = [g for g in range(tvds.N_GEO) if tvds.split_of(g) == 'test'
            and all(os.path.exists(path_of(g, k)) for k in range(len(CAL_DN)))]
    if a.stage == 'modes':
        for g in geos:
            S, Dp = mode_table(g)
            np.savez(os.path.join(CAL_OUT, f'modes_g{g:03d}.npz'), S=S, D=Dp)
            lam = C0 / (F_REF + S.imag / (2 * np.pi) * 1e12) * 1e9
            Q = (tvml.W_REF + S.imag) / (2 * np.maximum(-S.real, 1e-6))
            print(f'g{g:03d} {tvds.sample_geometry(g)}')
            for k in np.argsort(lam[0]):
                print(f'   mode {k}: ' + ' '.join(f'{lam[l, k]:.1f}/{Q[l, k]:.0f}'
                                                  for l in range(len(CAL_DN)))
                      + f'   |d_out| {np.abs(Dp[0, 0, k]):.2e}->{np.abs(Dp[-1, 0, k]):.2e}'
                      + f' |d_dn| {np.abs(Dp[0, 1, k]):.2e}->{np.abs(Dp[-1, 1, k]):.2e}')
        return
    D = tvml.load()
    idx = np.array([i for i in range(len(D['run'])) if D['run'][i] // tvds.K_SCHED in geos])
    if len(idx) == 0:
        print('no calibrated test geometry with dynamic runs yet')
        return
    tabs = {g: np.load(os.path.join(CAL_OUT, f'modes_g{g:03d}.npz')) for g in geos}
    res = {}
    for variant in ('poles', 'ports'):
        def fn(ii, c):
            return np.stack([predict(D, i, c, tabs[D['run'][i] // tvds.K_SCHED]['S'],
                                     tabs[D['run'][i] // tvds.K_SCHED]['D'], variant)
                             for i in ii])
        res['tcmt_' + variant] = tvml.summarize(fn, D, idx)
    ci = {c: list(D['cut_grid']).index(c) for c in tvml.CUTS}
    T = D['A'].shape[1]
    res['mpm_pre'] = tvml.summarize(lambda ii, c: np.where(
        np.arange(T)[None, :, None] < c, D['A'][ii], D['mpm_pre'][ii, ci[c]]), D, idx)
    out = dict(geos=geos, runs=D['run'][idx].tolist(), cal_ps_per_geo=len(CAL_DN) * 3.0, res=res)
    with open(os.path.join(tvml.RES, 'tcmt.json'), 'w') as f:
        json.dump(out, f, indent=1)
    print(f'{len(idx)} test runs on {len(geos)} calibrated geometries')
    for k, r in res.items():
        print(k, ' '.join(f'{c}: {v["median"]:.4f} late {v["late_median"]:.3f} '
                          f'spec {v["spec_median"]:.3f}' for c, v in r.items()))


if __name__ == '__main__':
    main()
