"""Store-shift-release screen on a 2D metasurface: does quasi-static single-mode TCMT still work?

Structure: suspended Si strip grating, period 1.0 um, strip 0.5 x 0.4 um, TE (E along the
strips, Ez in Lumerical's 2D). At normal incidence the strip's antisymmetric guided-mode
resonance is a symmetry-protected BIC near 1.55 um; a corner notch (wn x hn) breaks the mirror
symmetry and turns it into a quasi-BIC (RCWA: Q ~ 210 for 30 x 200 nm, ~740 for 30 x 100 nm,
`rcwa_notch.py`). A broad symmetric mode (Q ~ 6) sits near 1.46 um, so the pair is ~5 % apart
in frequency: rises shorter than ~20 cycles are not adiabatic with respect to the mode spacing.

A probe pulse loads the quasi-BIC; after it has passed, carriers ramp on (raised cosine over
tau) in one of three pump regions, with the same local index change dn in each:
    uniform  the whole strip
    left     the left half of the strip (changes the mirror asymmetry, so it couples the
             quasi-BIC to the symmetric modes and changes its radiative rate)
    top      the top 100 nm (surface-absorbed pump; vertically non-uniform, mirror symmetric)
A point monitor 1.5 um above the strip (first diffraction orders are evanescent, decay length
0.2 um) records the transmitted field.

The cheap model is the 1D screen's quasi-static single-mode TCMT (screen.TCMT logic), with
w(wp2), Gamma(wp2) and Gamma_rad(wp2) read off static Lumerical runs with carriers held fixed
in the same region (Gamma_rad from runs with collisions off), U*w invariant, a free-space
delay from the strip to the monitor, and a variant with one fitted global delay.

    python screen2d.py run [--configs ...] [--cal-only]
    python screen2d.py analyse
"""
import argparse
import os
import sys
import time

import numpy as np
from scipy.interpolate import PchipInterpolator

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import lum_common as lc          # noqa: E402
from screen import fit_ringdown, metrics, centroid   # noqa: E402

UM = 1e-6
C0 = lc.C0
N_SI = 3.48
EPS_SI = N_SI ** 2
GAMMA = 1.0e13                    # Drude collision rate, as in the 1D screen
DX = 5e-9
P_CELLS, W_CELLS, H_CELLS = 200, 100, 80          # 1.0 um period, 0.5 um strip, 0.4 um
NOTCH = dict(Q210=(6, 40), Q740=(6, 20))           # (wn, hn) in cells
TOP_CELLS = 20                                     # 100 nm pumped surface layer
GAP, PAD = 1.5 * UM, 2.0 * UM
DOWN_Y = 1.0 * UM                                  # 'down' monitor depth below the strip
LAM_GUESS = dict(Q210=1.528e-6, Q740=1.535e-6)
CONFIGS = ('uniform', 'left', 'top')
DN = (-0.01, -0.03, -0.1, -0.3)
TAU_CYCLES = (0.5, 1, 2, 5, 10, 20, 50)
N_LEVELS = 10
STORE_DT = 0.1e-15
THREADS = int(os.environ.get('TV_THREADS', '8'))


def runs_dir(cav):
    return os.path.join(HERE, 'runs', cav)


def wp2_for_dn(dn, w, gamma=GAMMA):
    return (EPS_SI - (N_SI + dn) ** 2) * (w ** 2 + gamma ** 2)


def regions(cav):
    """Non-overlapping Si blocks (name, i0, i1, j0, j1) in cells, x from the region's x min,
    y from the strip bottom; plus the set of blocks each pump config fills with carriers."""
    wn, hn = NOTCH[cav]
    i0 = (P_CELLS - W_CELLS) // 2
    im = i0 + W_CELLS // 2
    i1 = i0 + W_CELLS
    jn, jt = H_CELLS - hn, H_CELLS - TOP_CELLS
    assert hn > TOP_CELLS
    blocks = [('LL', i0, im, 0, jn), ('LR', im, i1, 0, jn),
              ('UL', i0, im, jn, jt), ('UR', im, i1 - wn, jn, jt),
              ('TL', i0, im, jt, H_CELLS), ('TR', im, i1 - wn, jt, H_CELLS)]
    pumped = dict(uniform={'LL', 'LR', 'UL', 'UR', 'TL', 'TR'}, left={'LL', 'UL', 'TL'},
                  top={'TL', 'TR'})
    return blocks, pumped


def build(fdtd, cav, config, wp2, gamma, f_src, sigma_t, t_c, t_on, tau_on, t_end):
    fdtd.newproject()
    fdtd.addfdtd()
    fdtd.set('dimension', '2D')
    x_min = -0.5 * P_CELLS * DX
    fdtd.set('x min', x_min)
    fdtd.set('x max', x_min + P_CELLS * DX)
    y_min, y_max = -PAD, H_CELLS * DX + PAD
    fdtd.set('y min', y_min)
    fdtd.set('y max', y_max)
    fdtd.set('x min bc', 'Periodic')
    fdtd.set('y min bc', 'PML')
    fdtd.set('y max bc', 'PML')
    fdtd.set('pml layers', 48)
    fdtd.set('mesh type', 'uniform')
    fdtd.set('define x mesh by', 'maximum mesh step')
    fdtd.set('dx', DX)
    fdtd.set('define y mesh by', 'maximum mesh step')
    fdtd.set('dy', DX)
    fdtd.set('mesh refinement', 'staircase')
    fdtd.set('simulation time', t_end)
    fdtd.set('use early shutoff', False)
    gy = lc.Grid(y_min, DX)
    j_base = gy.node(0.0)
    lc.dielectric(fdtd, 'nSi', N_SI)
    lc.tv_drude(fdtd, 'carriers', 'nSi', np.sqrt(wp2), gamma, level_on=1.0, t_on=t_on,
                tau_on=tau_on)
    blocks, pumped = regions(cav)
    for name, i0, i1, j0, j1 in blocks:
        fdtd.addrect()
        fdtd.set('name', name)
        fdtd.set('x min', x_min + (i0 - 0.5) * DX)
        fdtd.set('x max', x_min + (i1 - 0.5) * DX)
        fdtd.set('y min', gy.half(j_base + j0))
        fdtd.set('y max', gy.half(j_base + j1))
        fdtd.set('material', 'carriers' if (wp2 > 0 and name in pumped[config]) else 'nSi')
    fdtd.addplane()
    fdtd.set('name', 'source')
    fdtd.set('injection axis', 'y')
    fdtd.set('direction', 'Forward')
    fdtd.set('x', 0.0)
    fdtd.set('x span', 2 * P_CELLS * DX)
    fdtd.set('y', -GAP)
    fdtd.set('polarization angle', 90.0)
    fdtd.set('set time domain', True)
    fdtd.set('optimize for short pulse', False)
    fdtd.set('pulse type', 'standard')
    fdtd.set('frequency', f_src)
    fdtd.set('pulselength', 2 * np.sqrt(np.log(2)) * sigma_t)
    fdtd.set('offset', t_c)
    lc.point_monitor(fdtd, 'out', H_CELLS * DX + GAP, samples_per_cycle=40)
    # downward radiation, between the source and the strip (zeroth order only: P < lambda)
    lc.point_monitor(fdtd, 'down', -DOWN_Y, samples_per_cycle=40)


ENGINE = '/opt/lumerical/v252/bin/fdtd-engine-ompi-lcl'


def run_engine(fdtd, fsp):
    """Save, run the CPU engine directly (no job manager, so the user's Lumerical resource
    settings, which point at the GPU engine, are neither used nor rewritten), reload."""
    import subprocess
    fdtd.save(fsp)
    env = dict(os.environ)
    if 'ANSYSLMD_LICENSE_FILE' not in env:
        ini = os.path.expanduser('~/.config/Lumerical/License.ini')
        host = [l.split('=', 1)[1].strip() for l in open(ini) if 'host=' in l]
        if host:
            env['ANSYSLMD_LICENSE_FILE'] = host[0]
    r = subprocess.run(['/usr/bin/mpiexec', '--bind-to', 'none', '-n', '1', ENGINE, '-t', str(THREADS), fsp],
                       env=env, cwd=os.path.dirname(fsp), capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError(f'engine failed ({r.returncode}): {r.stdout[-800:]} {r.stderr[-800:]}')
    fdtd.load(fsp)


def simulate(fdtd, cav, tag, **kw):
    d = runs_dir(cav)
    path = os.path.join(d, tag + '.npz')
    if os.path.exists(path):
        return dict(np.load(path))
    t0 = time.time()
    build(fdtd, cav, **kw)
    fsp = os.path.join(d, tag + '.fsp')
    run_engine(fdtd, fsp)
    t, ez = lc.time_trace(fdtd, 'out', 'Ez')
    dt = float(np.asarray(fdtd.getnamed('FDTD', 'dt')).ravel()[0])
    k = max(1, int(round(STORE_DT / np.diff(t).mean())))
    out = dict(t=t[::k], ez=ez[::k], dt=dt, wall=time.time() - t0, **kw)
    td, ezd = lc.time_trace(fdtd, 'down', 'Ez')
    if len(td) == len(t):
        out['ez_down'] = ezd[::k]
    np.savez(path, **out)
    for f in (fsp, os.path.join(d, tag + '_p0.log')):
        if os.path.exists(f):
            os.remove(f)
    print(f'  {cav}/{tag}: {out["wall"]:.1f} s', flush=True)
    return out


def mpm_poles(t, x, n_max=20, tol=1e-7):
    """Complex rates s_k (x ~ sum Re c_k exp(s_k t)) and amplitudes by matrix pencil."""
    L = len(x)
    Pn = L // 3
    Hk = np.lib.stride_tricks.sliding_window_view(x, Pn + 1)
    _, s, Vt = np.linalg.svd(Hk, full_matrices=False)
    M = int(min(n_max, max(1, np.sum(s > tol * s[0]))))
    V = Vt[:M].T
    z = np.linalg.eigvals(np.linalg.pinv(V[:-1]) @ V[1:])
    dt = t[1] - t[0]
    A = z[None, :] ** np.arange(L)[:, None]
    c = np.linalg.lstsq(A, x.astype(complex), rcond=None)[0]
    return np.log(z) / dt, c


def find_mode(t, x, w_guess):
    """Dominant long-lived pole near w_guess: returns (w, Gamma) as fit_ringdown seeds."""
    k = max(1, len(t) // 1500)
    s, c = mpm_poles(t[::k], x[::k])
    w, G = np.abs(s.imag), -2 * s.real
    ok = (np.abs(w / w_guess - 1) < 0.12) & (G > 0)
    if not ok.any():
        raise RuntimeError('no pole near the guess')
    score = np.where(ok, np.abs(c) ** 2 / np.maximum(G, 1e-30), -1)   # largest energy
    i = int(np.argmax(score))
    return w[i], G[i]


class Plan:
    def __init__(self, cav, w0=None, G0=None):
        self.cav = cav
        self.w_c = w0 if w0 else 2 * np.pi * C0 / LAM_GUESS[cav]
        self.Gamma0 = G0 if G0 else self.w_c / (210 if cav == 'Q210' else 740)
        self.tau = 1 / self.Gamma0
        self.T0 = 2 * np.pi / self.w_c
        self.tau_g = (GAP + 0.5 * H_CELLS * DX) / C0
        self.t_in = (GAP + 0.5 * H_CELLS * DX) / C0
        self.sigma_t = max(0.25 * self.tau, 3 * self.T0)
        self.t_c = 5 * self.sigma_t
        self.t_mod = self.t_c + 5 * self.sigma_t + self.t_in
        self.t_s = self.t_mod + self.tau_g
        self.taus = np.array(TAU_CYCLES) * self.T0
        self.t_end = self.t_mod + self.taus.max() + 5 * self.tau
        self.wp2 = np.array([wp2_for_dn(dn, self.w_c) for dn in DN])
        self.levels = np.concatenate([[0.0], np.geomspace(self.wp2.min() / 4, self.wp2.max(),
                                                          N_LEVELS - 1)])
        # calibration: broadband probe, ring-down window after it
        self.cal_sigma = 3 * self.T0
        self.cal_tc = 5 * self.cal_sigma
        self.cal_ts = self.cal_tc + 5 * self.cal_sigma + self.t_in + self.tau_g


def cal_tag(config, k, lossless):
    return f'cal_{config}_L{k:02d}' + ('_g0' if lossless else '')


def dyn_tag(config, i, j):
    return 'dyn_ref' if i is None else f'dyn_{config}_dn{i}_tau{j:02d}'


def ringdown(r, t_s, w_guess, n_tau=3.5, G_guess=None):
    m = r['t'] >= t_s
    t, x = r['t'][m], r['ez'][m]
    wg, Gg = find_mode(t, x, w_guess)
    if G_guess is not None:
        Gg = G_guess if not np.isfinite(Gg) else Gg
    m2 = t <= t[0] + n_tau / Gg
    return fit_ringdown(t[m2], x[m2], wg, Gg)


def level0(fdtd, cav):
    """Static run without carriers to pin w0, Gamma0 before planning anything else."""
    P = Plan(cav)
    r = simulate(fdtd, cav, cal_tag('none', 0, False), config='uniform', wp2=0.0, gamma=GAMMA,
                 f_src=P.w_c / (2 * np.pi), sigma_t=P.cal_sigma, t_c=P.cal_tc, t_on=0.0,
                 tau_on=0.0, t_end=P.cal_ts + 6 * P.tau)
    w, G, _, res = ringdown(r, P.cal_ts, P.w_c)
    return w, G, res


def run_all(cav, configs, cal_only):
    os.makedirs(runs_dir(cav), exist_ok=True)
    fdtd = lc.open_fdtd()
    try:
        w0, G0, res = level0(fdtd, cav)
        P = Plan(cav, w0, G0)
        print(f'{cav}: lambda0 {2 * np.pi * C0 / w0 * 1e9:.1f} nm, Q {w0 / G0:.0f}, '
              f'tau {P.tau * 1e15:.0f} fs, fit resid {res:.1e}, dyn sim time {P.t_end * 1e12:.2f} ps',
              flush=True)
        for config in configs:
            for lossless in (False, True):
                g = 0.0 if lossless else GAMMA
                for k, wp2 in enumerate(P.levels):
                    if k == 0 and config != configs[0]:
                        continue                     # level 0 is the same structure for all
                    simulate(fdtd, cav, cal_tag(config if k else 'any', k, lossless),
                             config=config, wp2=wp2, gamma=g, f_src=w0 / (2 * np.pi),
                             sigma_t=P.cal_sigma, t_c=P.cal_tc, t_on=0.0, tau_on=0.0,
                             t_end=P.cal_ts + 5 * P.tau)
        if cal_only:
            return
        common = dict(gamma=GAMMA, f_src=w0 / (2 * np.pi), sigma_t=P.sigma_t, t_c=P.t_c,
                      t_end=P.t_end)
        simulate(fdtd, cav, dyn_tag(None, None, None), config='uniform', wp2=0.0, t_on=0.0,
                 tau_on=0.0, **common)
        for config in configs:
            for i in range(len(DN)):
                for j in range(len(TAU_CYCLES)):
                    simulate(fdtd, cav, dyn_tag(config, i, j), config=config, wp2=P.wp2[i],
                             t_on=P.t_mod, tau_on=P.taus[j], **common)
    finally:
        fdtd.close()


def split_tag(config, k):
    return f'split_{config if k else "any"}_L{k:02d}'


def run_split(cav, configs):
    """Lossless static runs with the up and down monitors: upward share of the radiation."""
    os.makedirs(runs_dir(cav), exist_ok=True)
    d = runs_dir(cav)
    r0 = dict(np.load(os.path.join(d, cal_tag('none', 0, False) + '.npz')))
    P0 = Plan(cav)
    w0, G0, _, _ = ringdown(r0, P0.cal_ts, P0.w_c)
    P = Plan(cav, w0, G0)
    fdtd = lc.open_fdtd()
    try:
        for config in configs:
            for k, wp2 in enumerate(P.levels):
                simulate(fdtd, cav, split_tag(config, k), config=config, wp2=wp2, gamma=0.0,
                         f_src=w0 / (2 * np.pi), sigma_t=P.cal_sigma, t_c=P.cal_tc, t_on=0.0,
                         tau_on=0.0, t_end=P.cal_ts + 5 * P.tau)
    finally:
        fdtd.close()


def up_share(P, config):
    """eta_up = |c_up|^2 / (|c_up|^2 + |c_down|^2) per level, both monitors fitted with the
    up monitor's (w, Gamma); air on both sides, so |E|^2 is power in the zeroth order."""
    eta, wl = [], []
    for k in range(len(P.levels)):
        r = dict(np.load(os.path.join(runs_dir(P.cav), split_tag(config, k) + '.npz')))
        w, G, _, _ = ringdown(r, P.cal_ts, wl[-1] if wl else P.w_c)
        m = (r['t'] >= P.cal_ts) & (r['t'] <= P.cal_ts + 3.5 / G)
        _, _, cu, _ = fit_ringdown(r['t'][m], r['ez'][m], w, G)
        _, _, cd, _ = fit_ringdown(r['t'][m], r['ez_down'][m], w, G)
        # the down monitor is (GAP - DOWN_Y) closer to the strip, so at the same window start
        # it sees the mode that much later in its decay
        Ud = abs(cd) ** 2 * np.exp(G * (GAP - DOWN_Y) / C0)
        wl.append(w)
        eta.append(abs(cu) ** 2 / (abs(cu) ** 2 + Ud))
    return np.array(eta)


class TCMT:
    def __init__(self, P, cal, ref, eta=None):
        """eta: upward share of the radiation per level (two-port model: the monitor reads
        the up port, whose rate is Gamma_rad * eta_up); None reads Gamma_rad as one port."""
        self.P = P
        w, G = cal['lossy']
        _, Grad = cal['lossless']
        m = (ref['t'] >= P.t_s) & (ref['t'] <= P.t_s + 3 * P.tau)
        self.w0, self.G0, self.s0, _ = fit_ringdown(ref['t'][m], ref['ez'][m], P.w_c, P.Gamma0)
        lv = P.levels
        self.w = PchipInterpolator(lv, w - w[0] + self.w0)
        self.G = PchipInterpolator(lv, G - G[0] + self.G0)
        port = Grad / Grad[0] if eta is None else Grad / Grad[0] * eta / eta[0]
        self.Grad = PchipInterpolator(lv, port)

    def field(self, t, wp2, t_on, tau_on, dt, invariant='carrier'):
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


def calibrate(P, config):
    out = {}
    for lossless in (False, True):
        ws, Gs = [], []
        for k in range(len(P.levels)):
            r = dict(np.load(os.path.join(runs_dir(P.cav), cal_tag(config if k else 'any', k,
                                                                    lossless) + '.npz')))
            wg = ws[-1] if ws else P.w_c
            w, G, _, _ = ringdown(r, P.cal_ts, wg)
            ws.append(w)
            Gs.append(G)
        out['lossless' if lossless else 'lossy'] = (np.array(ws), np.array(Gs))
    return out


def analyse(cav, configs):
    d = runs_dir(cav)
    r0 = dict(np.load(os.path.join(d, cal_tag('none', 0, False) + '.npz')))
    P0 = Plan(cav)
    w0, G0, _, _ = ringdown(r0, P0.cal_ts, P0.w_c)
    P = Plan(cav, w0, G0)
    ref = dict(np.load(os.path.join(d, dyn_tag(None, None, None) + '.npz')))
    keys = ('spec', 'wave', 'energy', 'centroid', 'converted')
    results = {}
    for config in configs:
        cal = calibrate(P, config)
        model = TCMT(P, cal, ref)
        have_split = all(os.path.exists(os.path.join(d, split_tag(config, k) + '.npz'))
                         for k in range(len(P.levels)))
        eta = up_share(P, config) if have_split else None
        wl, Gl = cal['lossy']
        print(f'\n{cav} / {config}: Q {model.w0 / model.G0:.0f}; static shift at max level '
              f'{(wl[-1] - wl[0]) / model.G0:+.2f} linewidths, Gamma x{Gl[-1] / Gl[0]:.2f}, '
              f'Gamma_rad x{cal["lossless"][1][-1] / cal["lossless"][1][0]:.2f}')
        m = ref['t'] >= P.t_s
        t = ref['t'][m]
        cen_ref = centroid(t, ref['ez'][m], model.w0)
        base, _ = model.field(t, 0.0, 0.0, 0.0, ref['dt'])
        floor = metrics(t, ref['ez'][m], base, model.w0, model.w0, model.G0, cen_ref)
        print(f'  floor: spec {floor["spec"]:.1e} wave {floor["wave"]:.1e} energy {floor["energy"]:+.1e}')
        if eta is not None:
            print('  upward share eta_up per level: ' + ' '.join(f'{e:.3f}' for e in eta))
        runs = {}
        for i in range(len(DN)):
            for j in range(len(TAU_CYCLES)):
                f = os.path.join(d, dyn_tag(config, i, j) + '.npz')
                if os.path.exists(f):
                    runs[(i, j)] = dict(np.load(f))

        def evaluate(model=model):
            R = {k: np.full((len(DN), len(TAU_CYCLES)), np.nan) for k in keys}
            for (i, j), r in runs.items():
                m = r['t'] >= P.t_s
                tt = r['t'][m]
                cheap, w_fin = model.field(tt, P.wp2[i], P.t_mod, P.taus[j], float(r['dt']))
                mm = metrics(tt, r['ez'][m], cheap, model.w0, w_fin, model.G0, cen_ref)
                for k in keys:
                    R[k][i, j] = mm[k]
            return R
        tg0 = P.tau_g
        scan = []
        for dd in np.arange(-4.0, 4.01, 0.25) * 1e-15:
            P.tau_g = tg0 + dd
            scan.append((np.nanmean(evaluate()['spec']), dd))
        best = min(scan)[1]
        out = dict(floor=floor, fit_delay=best)
        variants = [('carrier', tg0, model), ('carrier_fit', tg0 + best, model)]
        if eta is not None:
            variants.append(('two_port', tg0, TCMT(P, cal, ref, eta)))
        for name, tg, mdl in variants:
            P.tau_g = tg
            R = evaluate(mdl)
            for k in ('spec', 'energy'):
                print(f'  TCMT {name} (delay {tg * 1e15:.2f} fs) {k} error; rows dn, cols tau in cycles')
                print('    dn \\ tau ' + ' '.join(f'{c:>7g}' for c in TAU_CYCLES))
                for i, dn in enumerate(DN):
                    print(f'    {dn:>8g} ' + ' '.join(f'{v:+7.3f}' for v in R[k][i]))
            out.update({f'{name}_{k}': v for k, v in R.items()})
        P.tau_g = tg0
        print('  converted fraction (Lumerical):')
        for i, dn in enumerate(DN):
            print(f'    {dn:>8g} ' + ' '.join(f'{v:7.2f}' for v in out['carrier_converted'][i]))
        results[config] = out
    np.savez(os.path.join(d, 'results.npz'), DN=DN, TAU_CYCLES=TAU_CYCLES,
             **{f'{c}_{k}': v for c, o in results.items() for k, v in o.items()
                if not isinstance(v, dict)})
    return results


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('stage', choices=['run', 'analyse', 'level0', 'split'])
    ap.add_argument('--cav', default='Q210', choices=list(NOTCH))
    ap.add_argument('--configs', nargs='+', default=list(CONFIGS))
    ap.add_argument('--cal-only', action='store_true')
    a = ap.parse_args()
    if a.stage == 'level0':
        os.makedirs(runs_dir(a.cav), exist_ok=True)
        fdtd = lc.open_fdtd()
        try:
            w, G, res = level0(fdtd, a.cav)
            print(f'lambda0 {2 * np.pi * C0 / w * 1e9:.2f} nm, Q {w / G:.1f}, resid {res:.1e}')
        finally:
            fdtd.close()
    elif a.stage == 'run':
        run_all(a.cav, a.configs, a.cal_only)
    elif a.stage == 'split':
        run_split(a.cav, a.configs)
        P0 = Plan(a.cav)
        r0 = dict(np.load(os.path.join(runs_dir(a.cav), cal_tag('none', 0, False) + '.npz')))
        w0, G0, _, _ = ringdown(r0, P0.cal_ts, P0.w_c)
        P = Plan(a.cav, w0, G0)
        for c in a.configs:
            eta = up_share(P, c)
            print(f'{c}: eta_up ' + ' '.join(f'{e:.3f}' for e in eta) +
                  f'   ratio max/0 {eta[-1] / eta[0]:.3f}', flush=True)
    else:
        analyse(a.cav, a.configs)


if __name__ == '__main__':
    main()
