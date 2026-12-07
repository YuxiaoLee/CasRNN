"""1D Fabry-Perot cavity used by the store-shift-release screen, on the solver's grid.

vac | (H L)^N | D | (L H)^N | vac, quarter-wave H/L = 2.0/1.45 at 1.55 um and a
half-wave Si defect D (3.48) that holds the pump-generated carriers. Thicknesses are
rounded to whole multiples of GEOM_DY, and the TMM uses the rounded values, so TMM and
Lumerical describe the same structure. The solver grid DY (env TV_DY, for convergence
checks) must divide GEOM_DY, so refining the grid leaves the structure unchanged.
"""
import os

import numpy as np

import tmm

C0 = tmm.C0
LAM0 = 1.55e-6
N_H, N_L, N_D = 2.0, 1.45, 3.48
EPS_D = N_D**2
GEOM_DY = 5e-9
DY = float(os.environ.get('TV_DY', GEOM_DY))
GAMMA = 1.0e13          # Drude momentum relaxation, 1/(100 fs)
assert abs(GEOM_DY / DY - round(GEOM_DY / DY)) < 1e-9, 'TV_DY must divide 5 nm'


def cells(d):
    return max(1, int(round(d / GEOM_DY)))


D_H = cells(LAM0 / (4 * N_H)) * GEOM_DY
D_L = cells(LAM0 / (4 * N_L)) * GEOM_DY
D_D = cells(LAM0 / (2 * N_D)) * GEOM_DY


def defect_eps(wp2, gamma=GAMMA):
    return lambda w: EPS_D - wp2 / (w**2 + 1j * gamma * w)


def layers(N, wp2=0.0, gamma=GAMMA):
    """(thickness, eps, tag) left to right, vacuum half-spaces excluded."""
    mirror_l = [(D_H, N_H**2, 'H'), (D_L, N_L**2, 'L')] * N
    mirror_r = [(D_L, N_L**2, 'L'), (D_H, N_H**2, 'H')] * N
    return mirror_l + [(D_D, defect_eps(wp2, gamma), 'D')] + mirror_r


def tmm_layers(N, wp2=0.0, gamma=GAMMA):
    return [(d, e) for d, e, _ in layers(N, wp2, gamma)]


def thickness(N):
    return sum(d for d, _, _ in layers(N))


def defect_span(N):
    y0 = N * (D_H + D_L)
    return y0, y0 + D_D


def pole(N, wp2=0.0, gamma=GAMMA, w_seed=None):
    """Complex resonance w - i Gamma/2 of the defect mode (Gamma = energy decay rate)."""
    w0 = 2 * np.pi * C0 / LAM0
    L = tmm_layers(N, wp2, gamma)
    if w_seed is None:
        w_seed = tmm.peak_guess(L, 0.93 * w0, 1.07 * w0)
    return tmm.find_pole(L, w_seed)


def wp2_for_dn(dn, w, gamma=GAMMA):
    """Carrier density (as wp^2) that shifts Re n of the defect by dn at frequency w."""
    return (EPS_D - (N_D + dn) ** 2) * (w**2 + gamma**2)


def group_delay(N, w, gap):
    """Delay from the defect's right face to a point `gap` beyond the right mirror, from
    the phase of E(monitor)/E(defect face); the cavity resonance cancels in the ratio."""
    right = [(d, e) for d, e, _ in layers(N)[2 * N + 1:]]

    def phase(x):
        M = tmm.transfer_matrix(np.array([x]), right)
        return np.angle(np.exp(1j * x * gap / C0) / (M[0, 0, 0] + M[0, 1, 0]))
    dw = 1e-6 * w
    return np.angle(np.exp(1j * (phase(w + dw) - phase(w - dw)))) / (2 * dw)


if __name__ == '__main__':
    w0 = 2 * np.pi * C0 / LAM0
    print(f'cells: H {D_H / DY:.0f}, L {D_L / DY:.0f}, D {D_D / DY:.0f} (dy = {DY * 1e9:g} nm)')
    for N in range(3, 10):
        p = pole(N)
        Q = p.real / (-2 * p.imag)
        tau = 1 / (-2 * p.imag)
        print(f'N={N}: lambda_res = {2 * np.pi * C0 / p.real * 1e9:.2f} nm  Q = {Q:7.1f}  '
              f'tau_photon = {tau * 1e15:7.1f} fs  length = {thickness(N) * 1e6:.2f} um  '
              f'mirror delay = {group_delay(N, p.real, 1e-6) * 1e15:.2f} fs')
