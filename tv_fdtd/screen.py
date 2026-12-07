"""Store-shift-release screen: does single-mode time-varying CMT reproduce Lumerical?

Cavity from cavity.py (Q ~ 85 / 320 / 1170 for N = 4 / 6 / 8). A probe pulse at the
resonance loads the cavity; once it has passed, carriers in the Si defect ramp on (raised
cosine over tau_rise) and blue-shift the stored light; a monitor 1 um behind the right
mirror records what leaks out.

The cheap model is single-mode TCMT driven by quasi-static parameters w(wp2), Gamma(wp2)
and Gamma_rad(wp2), each read off a static Lumerical run with the carriers held fixed
(Gamma_rad from runs with collisions switched off). The field leaving the cavity is

    s(t) = s0 A(t) sqrt(Gamma_rad(t) / Gamma_rad0) exp(-int_t0^t (i w + Gamma/2) dt')

with the parameters taken at the cavity time t - tau_g (tau_g: defect face to monitor).
A(t) comes in two versions (TCMT.field): the textbook one conserves photon number,
A = sqrt(w/w0); the one matching carriers born at rest conserves U*w, A = sqrt(w0/w)
for a rising density (Qu et al., PRE 98, 023202; Dodin & Fisch, Phys. Plasmas 17,
112113). s0, w0 and Gamma0 are fitted to the unmodulated reference run, so TCMT and
Lumerical start from the same stored field and differ only in how they follow the
modulation.

    python screen.py run       Lumerical runs, each cached in runs/screen/<tag>.npz
    python screen.py analyse   TCMT comparison -> runs/screen/results.npz
    TV_DY=2.5e-9 python screen.py run ...   same structure on a finer grid, in
                                            runs/screen_dy2.5nm/ (convergence check)
"""
import argparse
import os
import time

import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.optimize import least_squares

import cavity as cv
import lum_common as lc

HERE = os.path.dirname(os.path.abspath(__file__))
RUNS = os.path.join(HERE, 'runs', 'screen' if cv.DY == cv.GEOM_DY else f'screen_dy{cv.DY * 1e9:g}nm')
UM = 1e-6
PAD, GAP = 1.5 * UM, 1.0 * UM          # vacuum each side; source / monitor 1 um from stack
NS = (4, 6, 8)
DN = (-0.003, -0.01, -0.03, -0.1, -0.3)
TAU_CYCLES = (0.1, 0.2, 0.5, 1, 2, 5, 10, 20, 50, 100)
N_LEVELS = 12
STORE_DT = 0.1e-15


class Plan:
    """Timeline and carrier levels for one cavity, all from the static TMM pole."""

    def __init__(self, N):
        self.N = N
        p = cv.pole(N)
        self.w_c = p.real
        self.Gamma0 = -2 * p.imag
        self.tau = 1 / self.Gamma0
        self.T0 = 2 * np.pi / self.w_c
        self.Q = self.w_c / self.Gamma0
        self.tau_g = cv.group_delay(N, self.w_c, GAP)
        self.sigma_t = max(0.25 * self.tau, 3 * self.T0)
        self.t_c = 5 * self.sigma_t
        self.t_mod = self.t_c + 5 * self.sigma_t + self.tau_g   # probe gone from the defect
        self.t_s = self.t_mod + self.tau_g                      # same instant at the monitor
        self.taus = np.array(TAU_CYCLES) * self.T0
        self.t_end = self.t_mod + self.taus.max() + 5 * self.tau
        self.wp2 = np.array([cv.wp2_for_dn(dn, self.w_c) for dn in DN])
        self.levels = np.concatenate([[0.0], np.geomspace(self.wp2.min() / 4, self.wp2.max(),
                                                          N_LEVELS - 1)])


def build(fdtd, N, wp2, gamma, f_src, sigma_t, t_c, t_on, tau_on, t_end):
    fdtd.newproject()
    length = cv.thickness(N)
    grid = lc.setup_region(fdtd, -PAD, length + PAD, cv.DY, t_end)
    lc.dielectric(fdtd, 'nH', cv.N_H)
    lc.dielectric(fdtd, 'nL', cv.N_L)
    lc.dielectric(fdtd, 'nD', cv.N_D)
    lc.tv_drude(fdtd, 'carriers', 'nD', np.sqrt(wp2), gamma, level_on=1.0,
                t_on=t_on, tau_on=tau_on)
    mats = dict(H='nH', L='nL', D='carriers')
    seen, _ = lc.stack(fdtd, grid, 0.0, [(d, mats[tag], f'{tag}{i}')
                                         for i, (d, _, tag) in enumerate(cv.layers(N))])
    assert np.allclose(seen, [d for d, _, _ in cv.layers(N)])
    # Lumerical's pulselength is the intensity FWHM (measured: 49.9 fs for 50 fs), and the
    # field envelope is exp(-t^2 / 2 sigma^2), so pulselength = 2 sqrt(ln 2) sigma
    lc.plane_wave(fdtd, -GAP, frequency=f_src, pulselength=2 * np.sqrt(np.log(2)) * sigma_t,
                  offset=t_c)
    lc.point_monitor(fdtd, 'out', length + GAP, samples_per_cycle=40)


def simulate(fdtd, tag, **kw):
    """Run once and cache the monitor trace, decimated to about STORE_DT."""
    path = os.path.join(RUNS, tag + '.npz')
    if os.path.exists(path):
        return dict(np.load(path))
    t0 = time.time()
    build(fdtd, **kw)
    fsp = os.path.join(RUNS, tag + '.fsp')
    lc.run(fdtd, fsp)
    t, ez = lc.time_trace(fdtd, 'out', 'Ez')
    dt = float(np.asarray(fdtd.getnamed('FDTD', 'dt')).ravel()[0])
    k = max(1, int(round(STORE_DT / np.diff(t).mean())))
    out = dict(t=t[::k], ez=ez[::k], dt=dt, wall=time.time() - t0, **kw)
    np.savez(path, **out)
    for f in (fsp, os.path.join(RUNS, tag + '_p0.log')):
        if os.path.exists(f):
            os.remove(f)
    print(f'  {tag}: {out["wall"]:.1f} s', flush=True)
    return out


def calib_tag(N, k, lossless):
    return f'cal_N{N}_L{k:02d}' + ('_g0' if lossless else '')


def dyn_tag(N, i, j):
    return f'dyn_N{N}_ref' if i is None else f'dyn_N{N}_dn{i}_tau{j:02d}'


def run_all(ns, dn_idx, tau_idx):
    os.makedirs(RUNS, exist_ok=True)
    fdtd = lc.open_fdtd()
    try:
        for N in ns:
            P = Plan(N)
            print(f'N={N}: Q={P.Q:.0f}, tau_photon={P.tau * 1e15:.0f} fs, '
                  f'sim time {P.t_end * 1e12:.2f} ps', flush=True)
            for lossless in (False, True):
                g = 0.0 if lossless else cv.GAMMA
                for k, wp2 in enumerate(P.levels):
                    p = cv.pole(N, wp2, g)
                    t_end = P.t_s + 4 / (-2 * p.imag)
                    simulate(fdtd, calib_tag(N, k, lossless), N=N, wp2=wp2, gamma=g,
                             f_src=p.real / (2 * np.pi), sigma_t=P.sigma_t, t_c=P.t_c,
                             t_on=0.0, tau_on=0.0, t_end=t_end)
            common = dict(N=N, gamma=cv.GAMMA, f_src=P.w_c / (2 * np.pi),
                          sigma_t=P.sigma_t, t_c=P.t_c, t_end=P.t_end)
            simulate(fdtd, dyn_tag(N, None, None), wp2=0.0, t_on=0.0, tau_on=0.0, **common)
            for i in dn_idx:
                for j in tau_idx:
                    simulate(fdtd, dyn_tag(N, i, j), wp2=P.wp2[i], t_on=P.t_mod,
                             tau_on=P.taus[j], **common)
    finally:
        fdtd.close()


def fit_ringdown(t, x, w_guess, G_guess):
    """x(t) ~ Re[c exp((-i w - G/2)(t - t[0]))]; returns w, G (energy rate), complex c."""
    tt = t - t[0]
    scale = np.linalg.norm(x)

    def design(w, G):
        z = np.exp((-1j * w - 0.5 * G) * tt)
        return np.stack([z.real, z.imag], 1)   # Re(c z) = Re(c) Re(z) - Im(c) Im(z)

    def resid(p):
        w, G = w_guess + p[0] * G_guess, G_guess * np.exp(p[1])
        A = design(w, G)
        coef = np.linalg.lstsq(A, x, rcond=None)[0]
        return (A @ coef - x) / scale

    grid = np.linspace(-3, 3, 61)
    p0 = grid[np.argmin([np.sum(resid([g, 0.0]) ** 2) for g in grid])]
    sol = least_squares(resid, [p0, 0.0], xtol=1e-14, ftol=1e-14)
    w, G = w_guess + sol.x[0] * G_guess, G_guess * np.exp(sol.x[1])
    coef = np.linalg.lstsq(design(w, G), x, rcond=None)[0]
    return w, G, coef[0] - 1j * coef[1], np.sqrt(np.mean(sol.fun ** 2)) * np.sqrt(len(x))


def calibrate(P):
    """Quasi-static w, Gamma, Gamma_rad vs wp2 from the static runs."""
    out = {}
    for lossless in (False, True):
        g = 0.0 if lossless else cv.GAMMA
        ws, Gs, res = [], [], []
        for k, wp2 in enumerate(P.levels):
            r = dict(np.load(os.path.join(RUNS, calib_tag(P.N, k, lossless) + '.npz')))
            p = cv.pole(P.N, wp2, g)
            G = -2 * p.imag
            m = (r['t'] >= P.t_s) & (r['t'] <= P.t_s + 3.5 / G)
            w, Gf, _, rr = fit_ringdown(r['t'][m], r['ez'][m], p.real, G)
            ws.append(w)
            Gs.append(Gf)
            res.append(dict(w_tmm=p.real, G_tmm=G, resid=rr))
        out['lossless' if lossless else 'lossy'] = (np.array(ws), np.array(Gs), res)
    return out


class TCMT:
    def __init__(self, P, cal, ref):
        self.P = P
        w, G, _ = cal['lossy']
        _, Grad, _ = cal['lossless']
        m = (ref['t'] >= P.t_s) & (ref['t'] <= P.t_s + 3 * P.tau)
        self.w0, self.G0, self.s0, _ = fit_ringdown(ref['t'][m], ref['ez'][m], P.w_c, P.Gamma0)
        lv = P.levels
        self.w = PchipInterpolator(lv, w - w[0] + self.w0)
        self.G = PchipInterpolator(lv, G - G[0] + self.G0)
        self.Grad = PchipInterpolator(lv, Grad / Grad[0])

    def field(self, t, wp2, t_on, tau_on, dt, invariant):
        """Re s(t) for t >= t_s on the monitor's time axis.

        invariant='photon': U/w conserved apart from decay, the textbook adiabatic TCMT.
        invariant='carrier': U*w conserved, which is what carriers born at rest give.
        New carriers carry no momentum, so each dN dilutes the kinetic energy KE by
        KE dN/N, and KE/U = d ln w / d ln wp2 for the mode; the parameter change itself
        does no work. Hence d ln U/dt = -Gamma - |d ln w/dt| (recombination, which removes
        carriers with their momentum, loses KE |dN|/N the same way)."""
        tc = t - self.P.tau_g
        x = np.clip((tc - (t_on - dt)) / tau_on, 0.0, 1.0) if tau_on > 0 else \
            (tc >= t_on - dt).astype(float)
        lvl = wp2 * (0.5 - 0.5 * np.cos(np.pi * x)) if tau_on > 0 else wp2 * x
        w, G, Gr = self.w(lvl), self.G(lvl), self.Grad(lvl)
        rate = -1j * w - 0.5 * G
        phase = np.concatenate([[0], np.cumsum(0.5 * (rate[1:] + rate[:-1]) * np.diff(t))])
        if invariant == 'photon':
            amp = np.sqrt(Gr * w / self.w0)
        else:
            dlnw = np.concatenate([[0], np.cumsum(np.abs(np.diff(np.log(w))))])
            amp = np.sqrt(Gr) * np.exp(-0.5 * dlnw)
        return np.real(self.s0 * amp * np.exp(phase)), w[-1]


def spectrum(t, x, band):
    dt = t[1] - t[0]
    nfft = 1 << int(np.ceil(np.log2(8 * len(x))))
    X = np.fft.rfft(x, nfft) * dt
    w = 2 * np.pi * np.fft.rfftfreq(nfft, dt)
    m = (w >= band[0]) & (w <= band[1])
    return w[m], np.abs(X[m])


def centroid(t, x, w0):
    w, A = spectrum(t, x, (0.9 * w0, 1.15 * w0))
    return np.sum(w * A**2) / np.sum(A**2)


def metrics(t, lum, cheap, w0, w_final, G0, cen_ref):
    """TCMT vs Lumerical over the output after t_s. `converted` is how far the Lumerical
    output's spectral centroid moved, from the unmodulated run's to the final resonance."""
    band = (0.9 * w0, 1.15 * w0)
    w, A = spectrum(t, lum, band)
    _, B = spectrum(t, cheap, band)
    cen_l = np.sum(w * A**2) / np.sum(A**2)
    cen_t = np.sum(w * B**2) / np.sum(B**2)
    dt = t[1] - t[0]
    U_l, U_t = np.sum(lum**2) * dt, np.sum(cheap**2) * dt
    return dict(spec=np.linalg.norm(A - B) / np.linalg.norm(A),
                wave=np.linalg.norm(lum - cheap) / np.linalg.norm(lum),
                energy=U_t / U_l - 1,
                centroid=(cen_t - cen_l) / G0,
                converted=(cen_l - cen_ref) / (w_final - w0) if w_final != w0 else 0.0)


def analyse(ns):
    results = {}
    for N in ns:
        P = Plan(N)
        cal = calibrate(P)
        ref = dict(np.load(os.path.join(RUNS, dyn_tag(N, None, None) + '.npz')))
        model = TCMT(P, cal, ref)
        print(f'\nN={N}  Q_tmm={P.Q:.0f}  Q_lum={model.w0 / model.G0:.0f}  '
              f'w_lum/w_tmm-1={model.w0 / P.w_c - 1:+.1e}  tau_g={P.tau_g * 1e15:.2f} fs')
        w_l, G_l, info = cal['lossy']
        dw = np.array([(w - i['w_tmm']) / i['G_tmm'] for w, i in zip(w_l, info)])
        dG = np.array([G / i['G_tmm'] - 1 for G, i in zip(G_l, info)])
        print(f'  static poles, Lumerical vs TMM over {len(w_l)} carrier levels: '
              f'dw/Gamma {dw.min():+.3f}..{dw.max():+.3f}, dGamma/Gamma {dG.min():+.3f}..{dG.max():+.3f}')

        m = ref['t'] >= P.t_s
        t = ref['t'][m]
        cen_ref = centroid(t, ref['ez'][m], model.w0)
        base, _ = model.field(t, 0.0, 0.0, 0.0, ref['dt'], 'carrier')
        floor = metrics(t, ref['ez'][m], base, model.w0, model.w0, model.G0, cen_ref)
        print(f'  floor (no modulation): spec {floor["spec"]:.1e}  wave {floor["wave"]:.1e}  '
              f'energy {floor["energy"]:+.1e}')

        keys = ('spec', 'wave', 'energy', 'centroid', 'converted')
        out = dict(Q=model.w0 / model.G0, tau=1 / model.G0, T0=P.T0, tau_g=P.tau_g,
                   **{f'floor_{k}': v for k, v in floor.items()})
        runs = {(i, j): dict(np.load(os.path.join(RUNS, dyn_tag(N, i, j) + '.npz')))
                for i in range(len(DN)) for j in range(len(TAU_CYCLES))
                if os.path.exists(os.path.join(RUNS, dyn_tag(N, i, j) + '.npz'))}

        def evaluate(inv):
            R = {k: np.full((len(DN), len(TAU_CYCLES)), np.nan) for k in keys}
            for (i, j), r in runs.items():
                m = r['t'] >= P.t_s
                t = r['t'][m]
                cheap, w_fin = model.field(t, P.wp2[i], P.t_mod, P.taus[j], float(r['dt']), inv)
                mm = metrics(t, r['ez'][m], cheap, model.w0, w_fin, model.G0, cen_ref)
                for k in keys:
                    R[k][i, j] = mm[k]
            return R

        # 'carrier_fit': the same model with one global delay offset per cavity, chosen to
        # minimise the mean spectral error over all runs: a lower bound for single-mode TCMT,
        # which has no notion of the time light takes to cross the mirror
        variants = {'photon': (P.tau_g, 'photon'), 'carrier': (P.tau_g, 'carrier')}
        tau_g0 = P.tau_g
        scan = []
        for d in np.arange(-4.0, 4.01, 0.25) * 1e-15:
            P.tau_g = tau_g0 + d
            scan.append((np.nanmean(evaluate('carrier')['spec']), d))
        best = min(scan)[1]
        variants['carrier_fit'] = (tau_g0 + best, 'carrier')
        out['fit_delay_offset'] = best
        for name, (tg, inv) in variants.items():
            P.tau_g = tg
            R = evaluate(inv)
            label = f'{name} (delay {tg * 1e15:.2f} fs)'
            for k in ('spec', 'energy'):
                print(f'  TCMT {label} {k} error, rows dn, columns tau_rise in cycles:')
                print('    dn \\ tau ' + ' '.join(f'{c:>7g}' for c in TAU_CYCLES))
                for i, dn in enumerate(DN):
                    print(f'    {dn:>8g} ' + ' '.join(f'{v:+7.3f}' for v in R[k][i]))
            out.update({f'{name}_{k}': v for k, v in R.items()})
        P.tau_g = tau_g0
        print('  converted fraction (Lumerical):')
        for i, dn in enumerate(DN):
            print(f'    {dn:>8g} ' + ' '.join(f'{v:7.2f}' for v in out['carrier_converted'][i]))
        results[N] = out

    np.savez(os.path.join(RUNS, 'results.npz'), DN=DN, TAU_CYCLES=TAU_CYCLES, NS=ns,
             **{f'N{N}_{k}': v for N, d in results.items() for k, v in d.items()})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('stage', choices=['run', 'analyse'])
    ap.add_argument('--ns', type=int, nargs='+', default=list(NS))
    ap.add_argument('--dn-idx', type=int, nargs='+', default=list(range(len(DN))),
                    help='indices into DN to run (default all)')
    ap.add_argument('--tau-idx', type=int, nargs='+', default=list(range(len(TAU_CYCLES))),
                    help='indices into TAU_CYCLES to run (default all)')
    a = ap.parse_args()
    run_all(a.ns, a.dn_idx, a.tau_idx) if a.stage == 'run' else analyse(a.ns)


if __name__ == '__main__':
    main()
