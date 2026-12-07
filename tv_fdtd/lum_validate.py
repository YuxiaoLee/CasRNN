"""Validates the Lumerical setup and the Time-Varying Drude plugin against closed forms.

    static --material builtin   Drude slab with Lumerical's Plasma material: R, T vs TMM
    static --material plugin    same slab through the plugin, carriers on from t = 0
    flash                       a thick vacuum region is ionised at once while a long
                                pulse sits inside it: frequency upshift, forward and
                                backward amplitudes, and the static wiggler field

The first check tests the 1D-as-2D setup itself, the second the plugin's U/V convention,
units and base material, the third its time keeping inside the real engine.
"""
import argparse
import os

import numpy as np

import lum_common as lc
import tmm

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'runs')
UM = 1e-6


def static(material):
    eps_inf, wp, gamma = 2.0, 2.0e15, 1.0e14
    dy, d = 5e-9, 0.3 * UM
    lam0, lam1 = 1.0 * UM, 2.2 * UM
    fdtd = lc.open_fdtd()
    try:
        grid = lc.setup_region(fdtd, -3 * UM, 3 * UM, dy, 300e-15)
        if material == 'builtin':
            mat = lc.plasma(fdtd, 'drude', eps_inf, wp, gamma)
            f_chk = lc.C0 / np.array([1.0, 1.4, 2.2]) / UM
            n_lum = np.asarray(fdtd.getindex(mat, f_chk)).ravel()
            n_ref = np.sqrt(tmm.drude(eps_inf, wp, gamma)(2 * np.pi * f_chk))
            print('Plasma material index vs eps_inf - wp^2/(w^2 + i gamma w):')
            for lam, a, b in zip([1.0, 1.4, 2.2], n_lum, n_ref):
                print(f'   {lam:.1f} um   Lumerical {a:.5f}   formula {b:.5f}')
        else:
            base = lc.dielectric(fdtd, 'base', np.sqrt(eps_inf))
            mat = lc.tv_drude(fdtd, 'drude', base, wp, gamma)
        (d,), _ = lc.stack(fdtd, grid, 0.0, [(d, mat, 'slab')])
        lc.plane_wave(fdtd, -1.5 * UM, wavelength_start=lam0, wavelength_stop=lam1)
        lc.power_monitor(fdtd, 'R', -2.0 * UM, 200)
        lc.power_monitor(fdtd, 'T', 1.5 * UM, 200)
        lc.point_monitor(fdtd, 'pt', 1.0 * UM)
        os.makedirs(OUT, exist_ok=True)
        lc.run(fdtd, os.path.join(OUT, f'static_{material}.fsp'))
        f, T = lc.transmission(fdtd, 'T')
        _, R = lc.transmission(fdtd, 'R')
        R = -R
        _, ex = lc.time_trace(fdtd, 'pt', 'Ex')
        _, ez = lc.time_trace(fdtd, 'pt', 'Ez')
    finally:
        fdtd.close()
    r, t = tmm.rt(2 * np.pi * f, [(d, tmm.drude(eps_inf, wp, gamma))])
    print(f'{material}: polarisation check max|Ex| = {np.abs(ex).max():.2e}, '
          f'max|Ez| = {np.abs(ez).max():.2e}')
    print(f'{material}: max |T - T_tmm| = {np.abs(T - abs(t)**2).max():.2e}   '
          f'max |R - R_tmm| = {np.abs(R - abs(r)**2).max():.2e}   '
          f'(T range {T.min():.3f}-{T.max():.3f}, R range {R.min():.3f}-{R.max():.3f})')
    np.savez(os.path.join(OUT, f'static_{material}.npz'), f=f, T=T, R=R,
             T_tmm=abs(t)**2, R_tmm=abs(r)**2)


def _fit_harmonic(t, cols_fn, y, W_guess, span=0.05):
    """y ~ Re[sum_k c_k e^{-iW t}-type columns]; W by bounded 1D search, c linear."""
    from scipy.optimize import minimize_scalar

    def solve(W):
        A = cols_fn(W)
        c, *_ = np.linalg.lstsq(A, y, rcond=None)
        return c, np.linalg.norm(A @ c - y)
    W = minimize_scalar(lambda W: solve(W)[1], bounds=((1 - span) * W_guess,
                        (1 + span) * W_guess), method='bounded',
                        options=dict(xatol=1e-9 * W_guess)).x
    c, res = solve(W)
    return W, c, res


def flash():
    """Vacuum region [-20, 20] um ionised at t_s (wp = w0) while the centre of a 600 fs pulse
    passes y = 0. Until the edges are heard from (20 um / c = 67 fs) the centre behaves as
    an unbounded medium. With alpha the complex field at the point at t_s, i.e.
    E(t_s-) = Re(alpha), the three modes give, at the point and for tau = t - t_s,

        E(tau)      = Re[(a alpha + b conj(alpha)) e^{-iW tau}]
        eta0 H(tau) = Re[(w0/W)(a alpha - b conj(alpha)) e^{-iW tau}] + c Re(alpha)

    with a = (1 + w0/W)/2, b = (1 - w0/W)/2, c = (wp/W)^2 and W = sqrt(w0^2 + wp^2). The
    backward wave enters as conj(alpha) because at a fixed point it runs as e^{+iW tau}.

    Lumerical labels the output of its first update t = 0, one step behind the plugin's
    counter, so carriers switch on at t_on - dt on the monitor's time axis (read off the
    recorded plugin storage: count = t/dt + 1).

    The wiggler is c Re(alpha), so a switch near a zero of E leaves it unmeasurable: the
    O(dt) ambiguity in the discrete switch time moves Re(alpha) by w0 dt |alpha| ~ 0.06
    |alpha|. A first run without the switch finds a crest of E near the pulse centre and
    the second run switches there."""
    lam0 = 1.55 * UM
    f0 = lc.C0 / lam0
    w0 = 2 * np.pi * f0
    wp = w0
    W = np.sqrt(w0**2 + wp**2)
    dy = 20e-9
    y_src, L = -26 * UM, 40 * UM
    offset, pulselength = 1500e-15, 600e-15
    t_mid = offset + (0.0 - y_src) / lc.C0
    os.makedirs(OUT, exist_ok=True)

    def simulate(t_on, tag):
        fdtd = lc.open_fdtd()
        try:
            grid = lc.setup_region(fdtd, -30 * UM, 30 * UM, dy, t_mid + 80e-15)
            base = lc.dielectric(fdtd, 'vac', 1.0)
            mat = lc.tv_drude(fdtd, 'flash', base, wp, 0.0, level_on=1.0, t_on=t_on)
            lc.stack(fdtd, grid, -L / 2, [(L, mat, 'region')])
            lc.plane_wave(fdtd, y_src, frequency=f0, pulselength=pulselength, offset=offset)
            lc.point_monitor(fdtd, 'pt', 0.0, plugin=mat)
            lc.run(fdtd, os.path.join(OUT, f'flash_{tag}.fsp'))
            t, ez = lc.time_trace(fdtd, 'pt', 'Ez')
            _, hx = lc.time_trace(fdtd, 'pt', 'Hx')
            _, count = lc.time_trace(fdtd, 'pt', 'storage_Ez_0')
            dt = float(np.asarray(fdtd.getnamed('FDTD', 'dt')).ravel()[0])
        finally:
            fdtd.close()
        return t, ez, hx * 376.730313668, count, dt  # eta0*H = E for a +y vacuum wave

    t, ez, _, _, dt = simulate(1.0, 'reference')
    m = np.abs(t - t_mid) < 20e-15
    tm = t[m] - t_mid
    cr, *_ = np.linalg.lstsq(np.stack([np.cos(w0 * tm), np.sin(w0 * tm)], 1), ez[m], rcond=None)
    t_sw = t_mid + np.angle(cr[0] + 1j * cr[1]) / w0  # E = |p| cos(w0 (t - t_sw)) there

    t, ez, h, count, dt = simulate(t_sw + dt, 'switched')
    np.savez(os.path.join(OUT, 'flash.npz'), t=t, ez=ez, h=h, count=count, t_sw=t_sw, dt=dt)

    lag = np.abs(count - (t / dt + 1)).max()
    pre = (t > t_sw - 20e-15) & (t <= t_sw)
    post = (t > t_sw + 1e-15) & (t < t_sw + 40e-15)
    tp, tq = t[pre] - t_sw, t[post] - t_sw

    def cols_pre(w):
        return np.stack([np.cos(w * tp), np.sin(w * tp)], 1)

    def cols_post(w):
        z = np.zeros_like(tq)
        cs, sn = np.cos(w * tq), np.sin(w * tq)
        return np.vstack([np.stack([cs, sn, z, z, z], 1),
                          np.stack([z, z, cs, sn, np.ones_like(tq)], 1)])

    # Re[p e^{-iw tau}] = Re(p) cos + Im(p) sin
    w_pre, cp, _ = _fit_harmonic(tp, cols_pre, ez[pre], w0, span=0.01)
    Wf, c, _ = _fit_harmonic(tq, cols_post, np.concatenate([ez[post], h[post]]), W)
    alpha = cp[0] + 1j * cp[1]
    S, Dh, h_static = c[0] + 1j * c[1], c[2] + 1j * c[3], c[4]
    fwd = 0.5 * (S + (Wf / w0) * Dh)             # a alpha
    bwd = 0.5 * (S - (Wf / w0) * Dh)             # b conj(alpha)
    a, b, cw = (1 + w0 / W) / 2, (1 - w0 / W) / 2, (wp / W) ** 2

    def ang(z):
        return np.angle(z, deg=True)
    print(f'plugin step count vs monitor time: max |count - (t/dt + 1)| = {lag:.2g}')
    print(f'incident frequency at the point: {w_pre / w0 - 1:+.1e} from w0; '
          f'Re(alpha)/|alpha| = {alpha.real / abs(alpha):+.3f}')
    print(f'W            : {Wf / W - 1:+.2e} relative to sqrt(w0^2 + wp^2)')
    print(f'forward  a   : {abs(fwd) / abs(alpha):.5f} vs {a:.5f}   '
          f'phase {ang(fwd / alpha):+.2f} deg vs 0')
    print(f'backward b   : {abs(bwd) / abs(alpha):.5f} vs {b:.5f}   '
          f'phase {ang(bwd / np.conj(alpha)):+.2f} deg vs 0')
    print(f'wiggler  c   : {h_static / alpha.real:.5f} vs {cw:.5f}')


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest='cmd', required=True)
    s = sub.add_parser('static')
    s.add_argument('--material', choices=['builtin', 'plugin'], default='builtin')
    sub.add_parser('flash')
    a = ap.parse_args()
    if a.cmd == 'static':
        static(a.material)
    else:
        flash()


if __name__ == '__main__':
    main()
