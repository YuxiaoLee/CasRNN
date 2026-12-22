"""Two-mode non-Hermitian coupled-mode model of the bilayer grating, fitted to static eigenvalues.

Diabatic basis: u (upper-strip mode, pumped) and l (lower-strip mode). In units of 1/lambda
(1/um), complex frequency nu = nu_r - i nu_i (Q = nu_r / (2 nu_i)):
    M(x) = [[a0 + a1 x + a2 x^2,  c], [c,  b]],   x = wp2 / wp2(dn = -0.06)
with complex a0, a1, a2 (the pump moves the upper mode and may change its radiation), complex b
and a complex coupling c (coherent kappa plus radiative coupling through the shared ports).
Eigenvalues of M are the two branches; the fit uses every static level.
"""
import re
import sys

import numpy as np
from scipy.optimize import least_squares

N_SI = 3.48
EPS_SI = N_SI ** 2


def x_of(dn, dn_max=-0.06):
    return (EPS_SI - (N_SI + dn) ** 2) / (EPS_SI - (N_SI + dn_max) ** 2)


def parse_modemap(path, lo=1515.0, hi=1550.0, qmin=300):
    """{dn: [(lam_nm, Q), ...]} for the x-odd branches in [lo, hi] from a bilayer.py log."""
    out, dn = {}, None
    for line in open(path):
        m = re.match(r'^(bi_\S+?):\s+lam', line)
        if m:
            t = m.group(1)
            mm = re.search(r'_up_dn(-?[0-9.]+)_', t)
            dn = float(mm.group(1)) if mm else 0.0
            out[dn] = []
        elif dn is not None and re.match(r'^\s{6,}[0-9]', line):
            v = line.split()
            lam, Q, px = float(v[0]), float(v[1]), float(v[2])
            if lo < lam < hi and Q > qmin and px < -0.5:
                out[dn].append((lam, Q))
    return {k: sorted(v) for k, v in out.items() if len(v) == 2}


def nu_of(lam_nm, Q):
    nr = 1e3 / lam_nm
    return nr - 1j * nr / (2 * Q)


def eig2(a, b, c):
    m, d = 0.5 * (a + b), np.sqrt((0.5 * (a - b)) ** 2 + c ** 2)
    return m + d, m - d


def unpack(p):
    a0, a1, a2, b, c = (p[0] + 1j * p[1], p[2] + 1j * p[3], p[4] + 1j * p[5],
                        p[6] + 1j * p[7], p[8] + 1j * p[9])
    return a0, a1, a2, b, c


def model_eigs(p, xs):
    a0, a1, a2, b, c = unpack(p)
    out = []
    for x in xs:
        e1, e2 = eig2(a0 + a1 * x + a2 * x * x, b, c)
        out.append(sorted([e1, e2], key=lambda z: -z.real))   # higher nu (shorter lam) first
    return np.array(out)


def fit(data):
    dns = sorted(data, reverse=True)
    xs = np.array([x_of(d) for d in dns])
    obs = np.array([sorted([nu_of(l, q) for l, q in data[d]], key=lambda z: -z.real) for d in dns])
    nr0 = obs.real.mean()

    def resid(p):
        e = model_eigs(p, xs)
        r = (e - obs) / np.array([1.0, 1.0])
        # weight imaginary parts more: they are 1e3 smaller but carry the Q information
        return np.concatenate([(e.real - obs.real).ravel() * 1e4,
                               (e.imag - obs.imag).ravel() * 3e5])
    # start: upper mode red (lower nu) at x = 0, moving up; lower mode fixed
    lu0, ll = data[dns[0]][1][0], data[dns[0]][0][0]
    p0 = [1e3 / 1546.0, -1e3 / 1546 / 2000, 1e3 / 1521 - 1e3 / 1546, 0, 0, 0,
          1e3 / 1536.0, -1e3 / 1536 / 2000, 1e3 / 1536 ** 2 * 3.0, 0]
    best = None
    for s in (1, -1):
        for ci in (0.0, 2e-4, -2e-4):
            q = list(p0)
            q[8] *= s
            q[9] = ci
            r = least_squares(resid, q, x_scale='jac', max_nfev=20000)
            if best is None or r.cost < best.cost:
                best = r
    return best, xs, obs


if __name__ == '__main__' and not (len(sys.argv) > 1 and sys.argv[1] == 'analyse'):
    data = parse_modemap(sys.argv[1] if len(sys.argv) > 1 else 'runs/bilayer_pump.log')
    best, xs, obs = fit(data)
    a0, a1, a2, b, c = unpack(best.x)
    e = model_eigs(best.x, xs)
    to_lam = lambda z: 1e3 / z.real
    to_Q = lambda z: z.real / (-2 * z.imag)
    print('levels:', sorted(data, reverse=True))
    for x, o, m in zip(xs, obs, e):
        print(f'  x {x:.3f}: obs ' + '  '.join(f'{to_lam(z):8.2f} nm Q {to_Q(z):6.0f}' for z in o) +
              '  | fit ' + '  '.join(f'{to_lam(z):8.2f} nm Q {to_Q(z):6.0f}' for z in m))
    nr = a0.real
    to_nm = lambda dnu: dnu / nr ** 2 * 1e3       # d(lambda) for a d(nu) in 1/um, in nm
    print(f'upper mode at x=0: {1e3 / a0.real:.2f} nm Q {to_Q(a0):.0f}; shift to x=1: '
          f'{1e3 / (a0 + a1 + a2).real - 1e3 / a0.real:+.2f} nm, Q {to_Q(a0 + a1 + a2):.0f}')
    print(f'lower mode: {1e3 / b.real:.2f} nm Q {to_Q(b):.0f}')
    print(f'coupling c: kappa {to_nm(c.real):+.3f} nm, radiative part {to_nm(c.imag):+.3f} nm '
          f'(|c| {to_nm(abs(c)):.3f} nm)')


# ---------------------------------------------------------------------------------------------
# Dynamics: single-mode adiabatic TCMT vs the two-mode model, against bilayer_dyn.py runs
# ---------------------------------------------------------------------------------------------
import os                                                     # noqa: E402
from scipy.interpolate import PchipInterpolator               # noqa: E402
from scipy.integrate import solve_ivp                          # noqa: E402

C0 = 299792458.0
TWO_PI_C = 2 * np.pi * C0 * 1e6          # omega = TWO_PI_C * nu, nu in 1/um


def ring_poles(t, x, nus, t0, t1):
    """Complex amplitudes A_k of x(t) ~ Re sum_k A_k exp(-i omega_k (t - t0)) on [t0, t1]."""
    m = (t >= t0) & (t <= t1)
    Z = np.exp(-1j * np.outer(t[m] - t0, TWO_PI_C * np.asarray(nus)))
    A = np.concatenate([Z.real, -Z.imag], 1)
    coef = np.linalg.lstsq(A, x[m], rcond=None)[0]
    k = len(nus)
    return coef[:k] + 1j * coef[k:]


def measured_poles(t, x, guess, t0, t1):
    """The two matrix-pencil poles nearest to the model guesses (nu in 1/um)."""
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from screen2d import mpm_poles
    m = (t >= t0) & (t <= t1)
    k = max(1, m.sum() // 3000)
    s_, _ = mpm_poles(t[m][::k], x[m][::k], n_max=30, tol=1e-9)
    s_ = s_[s_.imag > 0]
    nus = (s_.imag - 1j * (-s_.real)) / TWO_PI_C        # omega - i Gamma/2  ->  nu
    out = []
    for g in guess:
        out.append(nus[np.argmin(np.abs(nus - g))])
    return np.array(out)


def rot(theta):
    c, s_ = np.cos(theta), np.sin(theta)
    return np.array([[c, -s_], [s_, c]])


class TwoMode:
    """M(x) = R(theta) diag(nu_hi, nu_lo) R(theta)^T in the diabatic (u, l) basis: eigenvalues
    interpolated from the measured static poles, the complex mixing angle from the fit."""
    def __init__(self, p, xs, nus):
        self.p = p
        self.xs = np.asarray(xs)
        o = np.argsort(self.xs)
        self.nu = [PchipInterpolator(self.xs[o], nus[o, k].real) for k in range(2)]
        self.nui = [PchipInterpolator(self.xs[o], nus[o, k].imag) for k in range(2)]
        th = [self._theta_fit(x) for x in self.xs[o]]
        th = np.asarray(th)
        th = np.unwrap(2 * th.real) / 2 + 1j * th.imag      # eigenvectors are fixed up to sign: period pi
        self.thr = PchipInterpolator(self.xs[o], th.real)
        self.thi = PchipInterpolator(self.xs[o], th.imag)
        self.au = lambda x: unpack(p)[0] + unpack(p)[1] * x + unpack(p)[2] * x * x

    def _theta_fit(self, x):
        """tan 2 theta = 2c / (a - b); column 0 of R(theta) is the higher-nu branch."""
        a0, a1, a2, b, c = unpack(self.p)
        a = a0 + a1 * x + a2 * x * x
        return 0.5 * np.arctan(2 * c / (a - b) + 0j) + (0.5 * np.pi if (a - b).real < 0 else 0.0)

    def eig(self, x):
        e = np.array([self.nu[k](x) + 1j * self.nui[k](x) for k in range(2)])
        return e, rot(self.thr(x) + 1j * self.thi(x))

    def M(self, x):
        e, V = self.eig(x)
        return V @ np.diag(e) @ V.T


def ramp(t, t_on, tau):
    xx = np.clip((t - t_on) / tau, 0.0, 1.0)
    return 0.5 - 0.5 * np.cos(np.pi * xx)


def two_mode_field(model, a_init, t, t_on, tau, d_up, invariant=True):
    """Integrate da/dt = -i omega(M) a (+ carrier invariant on the pumped mode) from t[0], in a
    frame rotating at the mean branch frequency."""
    nref = np.mean(model.eig(0.0)[0].real)

    def rhs(tt, y):
        a = y[:2] + 1j * y[2:]
        x = ramp(tt, t_on, tau)
        da = -1j * TWO_PI_C * ((model.M(x) - nref * np.eye(2)) @ a)
        if invariant and t_on <= tt <= t_on + tau:
            dx = 0.5 * np.pi / tau * np.sin(np.pi * (tt - t_on) / tau)
            au = model.au(x)
            dau = unpack(model.p)[1] + 2 * unpack(model.p)[2] * x
            da[0] += -0.5 * (dau.real / au.real) * dx * a[0]
        return np.concatenate([da.real, da.imag])
    y0 = np.concatenate([a_init.real, a_init.imag])
    sol = solve_ivp(rhs, (t[0], t[-1]), y0, t_eval=t, rtol=1e-9, atol=1e-12,
                    max_step=max(tau / 50, 1e-15) if tau > 0 else np.inf)
    a = (sol.y[:2] + 1j * sol.y[2:]) * np.exp(-1j * TWO_PI_C * nref * (t - t[0]))[None, :]
    if callable(d_up):
        x = ramp(t, t_on, tau)
        D = np.array([d_up(xx) for xx in x])
        return np.real(np.sum(D * a.T, 1)), a
    return np.real(d_up @ a), a


def single_mode_field(model, k0, c0, t, t_on, tau, d_up, invariant=True):
    """Adiabatic following of branch k0: phase from its eigenvalue, output amplitude from
    d_up . v(x), energy factor from the carrier invariant weighted by the pumped share |v_u|^2."""
    x = ramp(t, t_on, tau)
    e = np.array([model.eig(xx)[0][k0] for xx in x])
    V = np.array([model.eig(xx)[1][:, k0] for xx in x])
    port = np.array([v @ d_up(xx) for v, xx in zip(V, x)]) if callable(d_up) else V @ d_up
    ph = np.concatenate([[0], np.cumsum(0.5 * (e[1:] + e[:-1]) * np.diff(t))]) * TWO_PI_C
    amp = np.ones(len(t))
    if invariant:
        w = e.real
        fu = np.abs(V[:, 0]) ** 2 / np.sum(np.abs(V) ** 2, 1)
        dl = np.concatenate([[0], np.cumsum(0.5 * (fu[1:] + fu[:-1]) * np.abs(np.diff(np.log(w))))])
        amp = np.exp(-0.5 * dl)
    return np.real(c0 * port * amp * np.exp(-1j * ph))


def port_vectors(model, static, t_after, delay_out, delay_down):
    """Up/down port vectors (common arbitrary scale) from R = A_out / A_down per branch and level:
    (d_up . v) = R (d_down . v)  ->  null space. Amplitudes use each run's measured poles."""
    rows, info = [], []
    for x, r in static:
        e, V = model.eig(x)
        T = 2.5 / (TWO_PI_C * (-e.imag).max())
        Ao = ring_poles(r['t'], r['out'], e, t_after, t_after + T)
        Ad = ring_poles(r['t'], r['down'], e, t_after, t_after + T)
        for k in range(2):
            R = Ao[k] / Ad[k] * np.exp(-1j * TWO_PI_C * e[k] * (delay_out - delay_down))
            rows.append([V[0, k], V[1, k], -R * V[0, k], -R * V[1, k]])
            info.append((x, k, abs(Ao[k]), abs(Ad[k])))
    A = np.array(rows)
    _, sv, Vh = np.linalg.svd(A)
    d = Vh[-1].conj()
    resid = np.abs(A @ d) / (np.abs(A) @ np.abs(d))
    return d[:2], d[2:], sv, resid, info


def analyse():
    import bilayer_dyn as B
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    from screen import metrics
    Pn = B.Plan()
    here = os.path.dirname(os.path.abspath(__file__))
    static = [(x_of(dn), dict(np.load(os.path.join(B.OUT, B.static_tag(k) + '.npz'))))
              for k, dn in enumerate(B.LEVELS_DN)]
    t_after = Pn.cal_tc + 5 * Pn.cal_sigma + (B.SRC_BELOW + B.H + B.GAP + B.HU + B.OUT_ABOVE) / C0 \
        + 20e-15
    # delays measured from the middle of the gap
    delay_out = (B.GAP / 2 + B.HU + B.OUT_ABOVE) / C0
    delay_down = (B.GAP / 2 + B.H + B.DOWN_BELOW) / C0
    tau_in = (B.SRC_BELOW + B.H + B.GAP / 2) / C0
    # measured static poles, then the two-level fit on all levels
    p_mm = fit(parse_modemap(os.path.join(here, 'runs', 'bilayer_pump.log')))[0].x
    nus = np.array([measured_poles(r['t'], r['out'], model_eigs(p_mm, [x])[0], t_after,
                                   t_after + 3e-12) for x, r in static])
    data = {dn: [(1e3 / z.real, z.real / (-2 * z.imag)) for z in nus[k]]
            for k, dn in enumerate(B.LEVELS_DN)}
    best, xs, obs = fit(data)
    e_fit = model_eigs(best.x, xs)
    print('static poles (measured | two-level fit):')
    for x, o, m in zip(xs, obs, e_fit):
        print(f'  x {x:.3f}: ' + '  '.join(f'{1e3 / z.real:8.2f} nm Q {z.real / (-2 * z.imag):6.0f}'
                                          for z in o) + '  | ' +
              '  '.join(f'{1e3 / z.real:8.2f} Q {z.real / (-2 * z.imag):6.0f}' for z in m))
    a0, a1, a2, b, c = unpack(best.x)
    nr = a0.real
    print(f'  kappa {c.real / nr ** 2 * 1e3:+.3f} nm, radiative coupling {c.imag / nr ** 2 * 1e3:+.3f} nm')
    model = TwoMode(best.x, xs, nus)
    d_up, d_down, sv, resid, _ = port_vectors(model, static, t_after, delay_out, delay_down)
    print(f'port fit: singular values {sv[-2]:.2e} / {sv[-1]:.2e}, max row residual {resid.max():.2e}')
    # radiative consistency: |d_u|^2 + ... vs the fitted decay rates at x = 0 (common scale)
    G = np.outer(d_up, d_up.conj()) + np.outer(d_down, d_down.conj())
    Mx = model.M(0.0)
    print(f'  ports: Gamma_uu/Gamma_ll {G[0, 0].real / G[1, 1].real:.3f} vs model '
          f'{-Mx[0, 0].imag / -Mx[1, 1].imag:.3f}')
    fixed_port = d_up
    xs_p, dus, dds, mis = port_vectors_level(
        model, static, (Pn.cal_w, Pn.cal_sigma, Pn.cal_tc, t_after), (tau_in, delay_out, delay_down))
    print('level-dependent ports: radiative-matrix mismatch per level ' +
          ' '.join(f'{v:.3f}' for v in mis))
    print('  |d_up| per level (u, l): ' + '  '.join(f'{abs(d[0]):.3f},{abs(d[1]):.3f}' for d in dus))
    d_up = PortInterp(xs_p, dus)

    ref = dict(np.load(os.path.join(B.OUT, B.dyn_tag(None) + '.npz')))
    e0, V0 = model.eig(0.0)
    t1 = Pn.t_mod + delay_out
    A_ref = ring_poles(ref['t'], ref['out'], e0, t1, t1 + 2e-12)
    cvec = A_ref / (d_up(0.0) @ V0)
    a_init = V0 @ cvec
    k0 = int(np.argmax(np.abs(cvec)))
    print(f'initial state: branch amplitudes |c| {np.abs(cvec[0]):.3e} {np.abs(cvec[1]):.3e} '
          f'(loaded branch {k0}: {1e3 / e0[k0].real:.2f} nm)')
    w0 = TWO_PI_C * e0[k0].real
    G0 = -2 * TWO_PI_C * e0[k0].imag
    e1, V1 = model.eig(1.0)
    m_ref = ref['t'] >= t1
    from screen import centroid
    cen_ref = centroid(ref['t'][m_ref], ref['out'][m_ref], w0)
    print('\n tau(cyc)  | Lumerical: post-ramp share in the upper-strip-like branch | '
          'two-mode share | single-mode | spec err two / one | energy err two / one')
    rows = []
    for j, tc in enumerate(B.TAU_CYCLES):
        f = os.path.join(B.OUT, B.dyn_tag(j) + '.npz')
        if not os.path.exists(f):
            continue
        r = dict(np.load(f))
        tau = Pn.taus[j]
        m = r['t'] >= t1
        t_out = r['t'][m]
        t_str = t_out - delay_out
        two, a_two = two_mode_field(model, a_init, t_str, Pn.t_mod, tau, d_up)
        one = single_mode_field(model, k0, cvec[k0], t_str, Pn.t_mod, tau, d_up)
        c_fix = A_ref / (fixed_port @ V0)
        two_fix, _ = two_mode_field(model, V0 @ c_fix, t_str, Pn.t_mod, tau, fixed_port)
        mf = metrics(t_out, r['out'][m], two_fix, w0, TWO_PI_C * e1[k0].real, G0, cen_ref)
        w_fin = TWO_PI_C * e1[k0].real
        mt = metrics(t_out, r['out'][m], two, w0, w_fin, G0, cen_ref)
        mo = metrics(t_out, r['out'][m], one, w0, w_fin, G0, cen_ref)
        # post-ramp branch amplitudes at the out monitor (final measured poles), as energy shares
        ta = Pn.t_mod + tau + delay_out + 30e-15
        T = 1.5e-12
        def share(sig):
            A = ring_poles(t_out, sig, e1, ta, min(ta + T, t_out[-1]))
            # convert output amplitude to mode amplitude: divide by d_up . v
            amp = np.abs(A / (d_up(1.0) @ V1)) ** 2
            # the upper-strip-like branch at x = 1 is the one with the larger |v_u|
            ku = int(np.argmax(np.abs(V1[0, :])))
            return amp[ku] / amp.sum()
        rows.append((tc, share(r['out'][m]), share(two), share(one), mt['spec'], mo['spec'],
                     mt['energy'], mo['energy'], mf['spec'], mf['energy']))
        print(f'  {tc:6g}   |  {rows[-1][1]:.3f}  |  {rows[-1][2]:.3f}  |  {rows[-1][3]:.3f}  |  '
              f'{mt["spec"]:.3f} / {mo["spec"]:.3f}  |  {mt["energy"]:+.3f} / {mo["energy"]:+.3f}'
              f'  | fixed ports: {mf["spec"]:.3f} / {mf["energy"]:+.3f}', flush=True)
    np.save(os.path.join(B.OUT, 'analysis_rows.npy'), np.array(rows))
    return rows



def port_vectors_level(model, static, cal, geo):
    """Level-dependent up/down port vectors from absolute static amplitudes.
    A_mon,k = (d_mon . v_k)(d_in . v_k) F_k with d_in = d_down (reciprocity) and
    F_k = exp(-(w_k - w_s)^2 s^2 / 2) exp(-i w_k (t0 - t_c - tau_in - tau_mon)) (complex w_k).
    Returns xs, d_up[x], d_down[x] (common scale) and the radiative-matrix mismatch per level."""
    w_s, sig, t_c, t0 = cal
    tau_in, tau_out, tau_dn = geo
    xs, dus, dds, mis = [], [], [], []
    for x, r in static:
        e, V = model.eig(x)
        T = 2.5 / (TWO_PI_C * (-e.imag).max())
        Ao = ring_poles(r['t'], r['out'], e, t0, t0 + T)
        Ad = ring_poles(r['t'], r['down'], e, t0, t0 + T)
        w = TWO_PI_C * e
        Fo = np.exp(-(w - w_s) ** 2 * sig ** 2 / 2) * np.exp(-1j * w * (t0 - t_c - tau_in - tau_out))
        Fd = np.exp(-(w - w_s) ** 2 * sig ** 2 / 2) * np.exp(-1j * w * (t0 - t_c - tau_in - tau_dn))
        yd = np.sqrt(Ad / Fd)
        best = None
        Mx = model.M(x)
        GM = 1j * (Mx - Mx.conj().T)                          # radiative matrix (lossless)
        for sgn in (1, -1):
            ydk = yd * np.array([1, sgn])
            yu = Ao / Fo / ydk
            du, dd = V @ yu, V @ ydk
            Gp = np.outer(du, du.conj()) + np.outer(dd, dd.conj())
            K = np.trace(GM).real / np.trace(Gp).real
            m = np.linalg.norm(K * Gp - GM) / np.linalg.norm(GM)
            if best is None or m < best[0]:
                best = (m, du, dd)
        # fix the global sign by continuity with the previous level
        m, du, dd = best
        if dus and np.abs(du - dus[-1]).sum() > np.abs(du + dus[-1]).sum():
            du, dd = -du, -dd
        xs.append(x); dus.append(du); dds.append(dd); mis.append(m)
    return np.array(xs), np.array(dus), np.array(dds), np.array(mis)


class PortInterp:
    def __init__(self, xs, ds):
        o = np.argsort(xs)
        self.f = [(PchipInterpolator(xs[o], ds[o, i].real), PchipInterpolator(xs[o], ds[o, i].imag))
                  for i in range(ds.shape[1])]

    def __call__(self, x):
        return np.array([fr(x) + 1j * fi(x) for fr, fi in self.f])


if __name__ == '__main__' and len(sys.argv) > 1 and sys.argv[1] == 'analyse':
    analyse()
