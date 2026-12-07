"""Normal-incidence transfer matrix for multilayers between vacuum half-spaces.

Convention e^{-i w t}, so loss means Im(eps) > 0. Lengths and c are in any consistent
units; w is the angular frequency in the same units (w = 2 pi c / lambda).
A layer is (thickness, eps) where eps is a number or a callable eps(w).
"""
import numpy as np

C0 = 299792458.0


def drude(eps_inf, wp, gamma):
    return lambda w: eps_inf - wp**2 / (w**2 + 1j * gamma * w)


def _eps(eps, w):
    return eps(w) if callable(eps) else np.full_like(w, eps, dtype=complex)


def transfer_matrix(w, layers, c=C0):
    """2x2 matrix mapping (E, eta0*H) at the right end to the left end, shape (2, 2, nw)."""
    w = np.atleast_1d(np.asarray(w, complex))
    M = np.zeros((2, 2, w.size), complex)
    M[0, 0] = M[1, 1] = 1.0
    for d, eps in layers:
        n = np.sqrt(_eps(eps, w))
        delta = n * w * d / c
        cs, sn = np.cos(delta), np.sin(delta)
        L = np.array([[cs, -1j * sn / n], [-1j * n * sn, cs]])
        M = np.einsum('ijw,jkw->ikw', M, L)
    return M


def rt(w, layers, c=C0):
    """Amplitude reflection and transmission for incidence from the left."""
    M = transfer_matrix(w, layers, c)
    den = M[0, 0] + M[0, 1] + M[1, 0] + M[1, 1]
    t = 2.0 / den
    r = (M[0, 0] + M[0, 1]) * t - 1.0
    return r, t


def find_pole(layers, w0, c=C0, tol=1e-13, maxit=200):
    """Complex resonance frequency near w0 (zero of 1/t), by secant iteration."""
    def f(w):
        M = transfer_matrix(w, layers, c)
        return complex((M[0, 0] + M[0, 1] + M[1, 0] + M[1, 1])[0])
    a, b = complex(w0), complex(w0) * (1 - 1e-4j)
    fa, fb = f(a), f(b)
    for _ in range(maxit):
        if fb == fa:
            break
        x = b - fb * (b - a) / (fb - fa)
        a, fa, b, fb = b, fb, x, f(x)
        if abs(b - a) < tol * abs(b):
            return b
    raise RuntimeError('pole search did not converge')


def peak_guess(layers, w_lo, w_hi, c=C0, n=20001):
    """Frequency of maximum transmission in [w_lo, w_hi], for seeding find_pole."""
    w = np.linspace(w_lo, w_hi, n)
    _, t = rt(w, layers, c)
    return w[np.argmax(np.abs(t))]
