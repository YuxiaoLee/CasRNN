"""
Operators that map a spectrum on frequency bins to a trace, built from the data rather than from
dataset_process/make_freeform_dataset.py.

The FD-PINN and the geometry model predict S on frequency bins and map it to the trace with an operator
y[n] = Re sum_k A[n, k] S_k (unscaled traces). build_operator_numpy (model/FD_PINN.py) builds the exact
one from the generator's own pulse reader, 61-point wavelength band and cosine taper, none of which new
data will have. build_operator makes it from what any time-domain dataset has:

* "excitation": A[n, k] = (2/N) X_k exp(2 pi i k n / N), with X the FFT of the excitation signal (a
  two-column text file: time in fs, value), interpolated onto the traces' time grid. S is then the
  transfer function, the trace's spectrum over the excitation's, with no taper.
* "dft": A[n, k] = (2/N) exp(2 pi i k n / N), with no excitation at all: S is the trace's own spectrum.
* "generator": the exact operator, for comparison.

The estimated operators use the positive FFT bins where the training traces carry energy (mean power
above band_rel times its peak). Like the exact one, they treat a trace as periodic over its N samples.
On the freeform data they span the same traces as the exact operator, scaled differently per bin, so a
change in the scores comes from how the models are parameterized and regularized, not from what they can
represent.

MatrixOperator wraps any such A as a drop-in for FD_PINN.ForwardOperator.
"""
import numpy as np
import torch
import torch.nn as nn

from model.FD_PINN import SCALE, build_operator_numpy

KINDS = ("generator", "excitation", "dft")


def read_excitation(path):
    """(t in fs, value) from a two-column text file; lines starting with # are skipped."""
    d = np.loadtxt(path, comments="#")
    return d[:, 0], d[:, 1]


def data_band(traces, rel=1e-6, chunk=2000):
    """Indices of the positive FFT bins where the mean power of traces [N, C, T] is above rel x its peak."""
    P = 0.0
    for i in range(0, len(traces), chunk):
        P = P + (np.abs(np.fft.rfft(np.asarray(traces[i:i + chunk], dtype=np.float64), axis=-1)) ** 2).sum((0, 1))
    return np.where(P[1:] >= rel * P[1:].max())[0] + 1        # no DC


def build_operator(kind, t, input_file=None, band_k=None, traces=None, band_rel=1e-6, max_time=200.0,
                   taper_ratio=0.2):
    """(A [T, F] complex, f_bins [F] in THz, band_k [F] FFT bin indices) for traces on the time grid t (fs).
    The estimated kinds take their bins from band_k, or from the energy of traces."""
    t = np.asarray(t, dtype=np.float64)
    N, dt = len(t), float(t[1] - t[0])
    if kind not in KINDS:
        raise ValueError(f"unknown operator {kind!r}; choose from {KINDS}")
    if kind == "generator":
        A, f, t_op = build_operator_numpy(input_file, n_points=N, max_time=max_time, taper_ratio=taper_ratio)
        assert np.allclose(t_op, t), "the pulse grid differs from the dataset's time axis"
        return A, f, np.rint(f * N * dt * 1e-3).astype(int)
    if band_k is None and traces is None:
        raise ValueError("an estimated operator needs its bins (band_k) or training traces to find them")
    k = np.asarray(data_band(traces, band_rel) if band_k is None else band_k, dtype=int)
    f = k / (N * dt * 1e-15) / 1e12
    A = (2.0 / N) * np.exp(2j * np.pi * np.outer(np.arange(N), k) / N)
    if kind == "excitation":
        t_in, x_in = read_excitation(input_file)
        A = A * np.fft.fft(np.interp(t, t_in, x_in, left=0.0, right=0.0))[k][None, :]
    return A, f, k


class MatrixOperator(nn.Module):
    """Any operator A [T, F] (y = Re A S, unscaled) as a drop-in for FD_PINN.ForwardOperator:
    S [B, C, F] complex -> trace [B, C, T] in x10 units."""

    def __init__(self, A, f_bins, dt_fs, scale=SCALE):
        super().__init__()
        self.register_buffer("A_re", torch.tensor(scale * A.real, dtype=torch.float32))
        self.register_buffer("A_im", torch.tensor(scale * A.imag, dtype=torch.float32))
        self.register_buffer("f_bins", torch.tensor(f_bins, dtype=torch.float32))
        self.dt_fs = float(dt_fs)
        self.n_points = int(A.shape[0])

    @property
    def n_bins(self):
        return self.f_bins.numel()

    def forward(self, S, t0=0, t1=None):
        t1 = self.n_points if t1 is None else t1
        return S.real @ self.A_re[t0:t1].T - S.imag @ self.A_im[t0:t1].T

    def real_matrix(self, t0, t1):
        """[t1-t0, 2F] real matrix M with y = M s for s = (Re S_0, Im S_0, Re S_1, ...) of one channel."""
        M = torch.zeros(t1 - t0, 2 * self.n_bins, dtype=torch.float64, device=self.A_re.device)
        M[:, 0::2] = self.A_re[t0:t1].double()
        M[:, 1::2] = -self.A_im[t0:t1].double()
        return M
