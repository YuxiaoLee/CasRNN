"""
Check that the FD-PINN forward operator (model/FD_PINN.py) reproduces the stored freeform traces.

From the repo root:
    python freeform_train/FD_PINN/check_operator.py
    python freeform_train/FD_PINN/check_operator.py --mat dataset/freeform_data_deembed27fs.mat

For a few test structures it rebuilds S(f) on the FFT grid from raw_data.mat with the generator's
own functions, applies the operator, and prints the worst relative error against the stored traces.
Float32 storage alone gives about 6e-8. A de-embedded .mat carries its shift, which is applied.
"""
import argparse
import os
import sys

import numpy as np
import scipy.io as sio
from scipy.fft import fftfreq, fftshift, ifftshift

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, ROOT)
from dataset_process.make_freeform_dataset import build_sparam_from_data, make_S_on_fft_grid  # noqa: E402
from model.FD_PINN import build_operator_numpy  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mat", default=os.path.join(ROOT, "dataset", "freeform_data.mat"))
    ap.add_argument("--raw", default=os.path.join(ROOT, "dataset", "raw_data", "raw_data", "raw_data.mat"))
    ap.add_argument("--n", type=int, default=20, help="number of test structures to check (x3 channels)")
    args = ap.parse_args()

    d = sio.loadmat(args.mat, variable_names=["test", "sample_indices", "deembed_fs"])
    te, si = d["test"], d["sample_indices"].ravel()
    n_train = si.size - te.shape[0]                      # the generator stores train rows first
    tau = float(np.ravel(d["deembed_fs"])[0]) if "deembed_fs" in d else 0.0
    raw = sio.loadmat(args.raw, variable_names=["data"])["data"]

    A, f_bins, t = build_operator_numpy(os.path.join(ROOT, "dataset", "input_fs.txt"), n_points=te.shape[2])
    f = fftfreq(len(t), d=(t[1] - t[0]) * 1e-15) / 1e12  # the generator's FFT grid, unshifted order
    k = np.nonzero(np.isin(f, f_bins))[0]

    worst = 0.0
    rng = np.random.default_rng(0)
    for i in rng.choice(te.shape[0], args.n, replace=False):
        for ch in range(te.shape[1]):
            f_meas, S_meas = build_sparam_from_data(raw, sample_idx=int(si[n_train + i]), chan_idx=ch)
            S = ifftshift(make_S_on_fft_grid(fftshift(f), f_meas, S_meas, taper_ratio=0.0))[k]
            y = (A @ (S * np.exp(2j * np.pi * f_bins * tau * 1e-3))).real
            worst = max(worst, float(np.abs(y - te[i, ch]).max() / np.abs(te[i, ch]).max()))
    print(f"{os.path.basename(args.mat)}: de-embedded by {tau:g} fs, {len(k)} in-band bins "
          f"({f_bins.min():.1f}-{f_bins.max():.1f} THz); worst relative error over {args.n * te.shape[1]} "
          f"traces = {worst:.1e} -> {'OK' if worst < 1e-5 else 'MISMATCH'}")


if __name__ == "__main__":
    main()
