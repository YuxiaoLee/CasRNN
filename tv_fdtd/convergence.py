"""Grid convergence of the screen: the same N=4 structure on dy = 5 nm and 2.5 nm.

Prints, per run present on both grids,
  * how far Lumerical's own output spectrum moves when the grid is halved, in the metric
    used for TCMT (the discretisation error of the reference);
  * the TCMT spectral and energy errors on each grid (does the conclusion move?).
Run `TV_DY=2.5e-9 python screen.py analyse --ns 4` first.
"""
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
COARSE = os.path.join(HERE, 'runs', 'screen')
FINE = os.path.join(HERE, 'runs', 'screen_dy2.5nm')
N = 4


def spectrum_on(t, x, w):
    dt = t[1] - t[0]
    nfft = 1 << int(np.ceil(np.log2(8 * len(x))))
    X = np.abs(np.fft.rfft(x, nfft)) * dt
    wf = 2 * np.pi * np.fft.rfftfreq(nfft, dt)
    return np.interp(w, wf, X)


def main():
    import screen as sc   # imported here so TV_DY stays unset for the coarse Plan
    P = sc.Plan(N)
    band = np.linspace(0.9 * P.w_c, 1.15 * P.w_c, 20001)
    rc, rf = np.load(os.path.join(COARSE, 'results.npz')), np.load(os.path.join(FINE, 'results.npz'))
    print(f'N={N}: Q {float(rc[f"N{N}_Q"]):.2f} (5 nm) vs {float(rf[f"N{N}_Q"]):.2f} (2.5 nm)')
    print('   dn   tau/cyc  Lumerical 5 vs 2.5 nm | TCMT spec err 5 / 2.5 nm | '
          'TCMT energy err 5 / 2.5 nm   (U*w TCMT, TMM delay)')
    for i, dn in enumerate(sc.DN):
        for j, tc in enumerate(sc.TAU_CYCLES):
            tag = sc.dyn_tag(N, i, j) + '.npz'
            if not (os.path.exists(os.path.join(COARSE, tag)) and
                    os.path.exists(os.path.join(FINE, tag))):
                continue
            a, b = np.load(os.path.join(COARSE, tag)), np.load(os.path.join(FINE, tag))
            ma, mb = a['t'] >= P.t_s, b['t'] >= P.t_s
            A = spectrum_on(a['t'][ma], a['ez'][ma], band)
            B = spectrum_on(b['t'][mb], b['ez'][mb], band)
            d = np.linalg.norm(A - B) / np.linalg.norm(B)
            s5, s25 = rc[f'N{N}_carrier_spec'][i, j], rf[f'N{N}_carrier_spec'][i, j]
            e5, e25 = rc[f'N{N}_carrier_energy'][i, j], rf[f'N{N}_carrier_energy'][i, j]
            print(f'{dn:>7g} {tc:>7g}   {d:>18.1e}   |   {s5:.4f} / {s25:.4f}    |'
                  f'    {e5:+.4f} / {e25:+.4f}')


if __name__ == '__main__':
    main()
