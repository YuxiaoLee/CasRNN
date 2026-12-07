# Freeform time traces generated on the fly from the OpotLLM 1M spectra.
#
# freeform/raw_data/IFFT.py built the 60k set in dataset/freeform_data.mat as
#     y(t) = Re IFFT[ S(f) * FFT(x(t)) ]
# from 61-point spectra (600-1200 nm). This module applies the same transform to the
# 1M spectra in OpotLLM/data/dataset_201 (201 points, 700-1700 nm), per batch, so no
# 24 GB file is written. Deliberate differences from IFFT.py:
#
#   * conj   OpotLLM labels come from Lumerical (exp(-iwt)); numpy's FFT is exp(+iwt).
#            Without the conjugate the traces are anti-causal (pre-onset energy 2.3e-2
#            vs 8.8e-5 with it).
#   * pulse  the CST pulse in input_fs.txt has only 90% of its energy in 176-428 THz.
#            Default is a Gaussian at the band centre with sigma_f = 34 THz: the band
#            edges sit at 3.7 sigma (amplitude 1.6e-3), so no taper is needed, and with
#            t0 = 20 fs the excitation is above 1e-3 of its peak only in 2.6-37.4 fs.
#            The [0:400] prefix (40 fs) therefore holds the whole excitation and the
#            [400:1200] target is source-free ring-down.
#   * interp real/imag linear interpolation onto the FFT bins, so a trace is exactly
#            linear in S. IFFT.py's |S| + unwrapped-phase mode is kept ("magphase") so the
#            old set can be reproduced (see check_optollm_freeform.py).
#   * scale  traces are multiplied by 20, which puts the [400:1200] target RMS at ~0.5,
#            the same regime as the old set after EMDataset's x10 (0.58).
#
# The OpotLLM split (900000 / 50001 / 49999, exact-duplicate geometries kept within one
# split) is used as is.
#
# Usage (checks: dataset_process/check_optollm_freeform.py; reference numbers:
# utils/optollm_baselines.py):
#   freeform_train/PatchTST:   python trian.py --dataset OptoLLM --num_workers 4 [--use_geom]
#   freeform_train/Stru+time:  python train.py --data_source optollm --num_workers 4

import os
from dataclasses import dataclass, asdict

import numpy as np
import torch
from torch.utils.data import Dataset

C0 = 299_792_458.0
REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
DEFAULT_ROOT = os.path.abspath(os.path.join(REPO_ROOT, "..", "OpotLLM", "data", "dataset_201"))

# OpotLLM grid: linspace(700, 1700, 201) nm, index 0 = 700 nm (OpotLLM/FDTD/pilot_L_train.py)
OPTO_WAVELENGTH_NM = np.linspace(700.0, 1700.0, 201)
OPTO_FREQ_THZ = (C0 / (OPTO_WAVELENGTH_NM[::-1] * 1e-9)) / 1e12   # ascending
OPTO_BAND_THZ = (float(OPTO_FREQ_THZ[0]), float(OPTO_FREQ_THZ[-1]))  # 176.35 .. 428.27
# reporting bands: below / 1200-1700 nm / 900-1200 nm / 700-900 nm / above
OPTO_BAND_EDGES_THZ = [(0.0, OPTO_BAND_THZ[0]), (OPTO_BAND_THZ[0], 250.0), (250.0, 333.1),
                       (333.1, OPTO_BAND_THZ[1]), (OPTO_BAND_THZ[1], 1000.0),
                       (1000.0, 2500.0), (2500.0, np.inf)]


def cosine_taper(abs_f, fmin, fmax, ratio):
    """Same band taper as IFFT.py's cosine_taper_band."""
    f = np.asarray(abs_f, dtype=np.float64)
    edge = (fmax - fmin) * float(np.clip(ratio, 0.0, 0.49))
    g = np.zeros_like(f)
    g[(f >= fmin + edge) & (f <= fmax - edge)] = 1.0
    if edge > 0:
        lo = (f >= fmin) & (f < fmin + edge)
        g[lo] = 0.5 * (1 - np.cos(np.pi * (f[lo] - fmin) / edge))
        hi = (f > fmax - edge) & (f <= fmax)
        g[hi] = 0.5 * (1 - np.cos(np.pi * (fmax - f[hi]) / edge))
    return g


def gaussian_pulse(n_time, dt_fs, f0_thz, sigma_f_thz, t0_fs):
    """Unit-peak Gaussian-modulated cosine; sigma_t = 1 / (2 pi sigma_f)."""
    t = np.arange(n_time) * dt_fs
    sigma_t = 1e3 / (2 * np.pi * sigma_f_thz)  # fs
    return np.exp(-0.5 * ((t - t0_fs) / sigma_t) ** 2) * np.cos(2 * np.pi * f0_thz * 1e-3 * (t - t0_fs))


class SpectrumToTrace:
    """y(t) = irfft[ S(f) X(f) ] on a fixed FFT grid -- a vectorised IFFT.py.

    S: (..., n_freq) complex on the ascending grid f_meas_thz, numpy time convention.
    Bins outside [f_meas[0], f_meas[-1]] are zero, as in IFFT.py.
    """

    def __init__(self, f_meas_thz, x, dt_fs, taper_ratio=0.0, interp="reim", scale=1.0):
        f = np.asarray(f_meas_thz, dtype=np.float64)
        if np.any(np.diff(f) <= 0):
            raise ValueError("f_meas_thz must be strictly ascending")
        if interp not in ("reim", "magphase"):
            raise ValueError(f"interp must be 'reim' or 'magphase', got {interp!r}")
        x = np.asarray(x, dtype=np.float64)
        self.n_time = int(x.size)
        self.dt_fs = float(dt_fs)
        self.interp = interp
        self.scale = float(scale)

        f_fft = np.fft.rfftfreq(self.n_time, d=self.dt_fs * 1e-15) / 1e12
        self.n_rfft = f_fft.size
        self.band = np.nonzero((f_fft >= f[0]) & (f_fft <= f[-1]))[0]
        fb = f_fft[self.band]
        self.f_band_thz = fb
        self._j = np.clip(np.searchsorted(f, fb, side="right") - 1, 0, f.size - 2)
        self._w = (fb - f[self._j]) / (f[self._j + 1] - f[self._j])
        gain = cosine_taper(fb, f[0], f[-1], taper_ratio) if taper_ratio > 0 else np.ones_like(fb)
        self._xg = np.fft.rfft(x)[self.band] * gain

    def grid_response(self, S):
        """S interpolated onto the in-band FFT bins, (..., n_band) complex."""
        def lin(v):
            return v[..., self._j] * (1.0 - self._w) + v[..., self._j + 1] * self._w
        if self.interp == "reim":
            return lin(S.real) + 1j * lin(S.imag)
        return lin(np.abs(S)) * np.exp(1j * lin(np.unwrap(np.angle(S), axis=-1)))

    def __call__(self, S):
        S = np.asarray(S)
        Y = np.zeros(S.shape[:-1] + (self.n_rfft,), dtype=np.complex128)
        Y[..., self.band] = self.grid_response(S) * self._xg
        return (np.fft.irfft(Y, n=self.n_time, axis=-1) * self.scale).astype(np.float32)


@dataclass(frozen=True)
class TraceConfig:
    n_time: int = 2000
    dt_fs: float = 0.1
    f0_thz: float = 302.3        # band centre
    sigma_f_thz: float = 34.0    # band edges at 3.7 sigma
    t0_fs: float = 20.0          # excitation over by 40 fs = end of the [0:400] prefix
    taper_ratio: float = 0.0
    interp: str = "reim"
    scale: float = 20.0

    def describe(self):
        return ", ".join(f"{k}={v}" for k, v in asdict(self).items())


def make_converter(cfg=TraceConfig()):
    x = gaussian_pulse(cfg.n_time, cfg.dt_fs, cfg.f0_thz, cfg.sigma_f_thz, cfg.t0_fs)
    return SpectrumToTrace(OPTO_FREQ_THZ, x, cfg.dt_fs, taper_ratio=cfg.taper_ratio,
                           interp=cfg.interp, scale=cfg.scale)


def spectra_from_targets(z):
    """OpotLLM targets (n, 201, 3, 2) real/imag, index 0 = 700 nm, Lumerical exp(-iwt)
    -> (n, 3, 201) complex, ascending frequency, numpy exp(+iwt) (i.e. conjugated)."""
    z = np.asarray(z, dtype=np.float64)
    s = z[..., 0] - 1j * z[..., 1]
    return np.ascontiguousarray(s.transpose(0, 2, 1)[..., ::-1])


class OptoLLMFreeformDataset(Dataset):
    """Drop-in for EMDataset('Freeform'): items are a [3, T] trace (xx, xy, yy) or,
    with with_img, (trace, image [1, 64, 64] float32 in {0, 1}).

    Traces are generated per batch through __getitems__. Memmaps are opened lazily so
    DataLoader workers never share an inherited handle.
    """

    def __init__(self, root=DEFAULT_ROOT, split="train", with_img=False, limit=0, seed=0,
                 converter=None):
        if split not in ("train", "val", "test"):
            raise ValueError(f"split must be train/val/test, got {split!r}")
        self.root = os.path.abspath(root)
        with np.load(os.path.join(self.root, "splits.npz"), allow_pickle=False) as sp:
            idx = np.asarray(sp[split], dtype=np.int64)
        if limit and 0 < limit < idx.size:
            idx = np.sort(np.random.default_rng(seed).choice(idx, size=int(limit), replace=False))
        self.split = split
        self.indices = idx
        self.with_img = bool(with_img)
        self.converter = converter if converter is not None else make_converter()
        self._targets = None
        self._images = None

    def _open(self):
        if self._targets is None:
            self._targets = np.load(os.path.join(self.root, "targets_complex.npy"), mmap_mode="r")
        if self.with_img and self._images is None:
            self._images = np.load(os.path.join(self.root, "images.npy"), mmap_mode="r")
        return self._targets, self._images

    def __getstate__(self):
        state = self.__dict__.copy()
        state["_targets"] = None
        state["_images"] = None
        return state

    def __len__(self):
        return int(self.indices.size)

    def _load(self, positions):
        gidx = self.indices[np.asarray(positions, dtype=np.int64)]
        order = np.argsort(gidx, kind="stable")   # read the memmap in ascending order
        inv = np.empty_like(order)
        inv[order] = np.arange(order.size)
        targets, images = self._open()
        waves = self.converter(spectra_from_targets(targets[gidx[order]]))[inv]
        imgs = None
        if self.with_img:
            imgs = np.asarray(images[gidx[order]], dtype=np.float32)[inv]
        return waves, imgs

    def __getitem__(self, index):
        waves, imgs = self._load([index])
        w = torch.from_numpy(waves[0])
        return (w, torch.from_numpy(imgs[0])) if self.with_img else w

    def __getitems__(self, indices):
        waves, imgs = self._load(indices)
        w = torch.from_numpy(waves)
        if self.with_img:
            im = torch.from_numpy(imgs)
            return [(w[k], im[k]) for k in range(w.shape[0])]
        return [w[k] for k in range(w.shape[0])]

    def head_waveforms(self, n):
        """First n traces of the split as one [n, 3, T] tensor (for dataset statistics)."""
        waves, _ = self._load(np.arange(min(int(n), len(self))))
        return torch.from_numpy(waves)


def add_optollm_args(parser):
    g = parser.add_argument_group("OptoLLM 1M freeform (traces generated on the fly)")
    g.add_argument("--opto_root", type=str, default=DEFAULT_ROOT,
                   help="OpotLLM prepared dataset (targets_complex.npy, images.npy, splits.npz)")
    g.add_argument("--opto_train_limit", type=int, default=0, help="random subset of the train split; 0 = all 900000")
    g.add_argument("--opto_val_limit", type=int, default=0, help="random subset of the val split; 0 = all 50001")
    g.add_argument("--opto_test_limit", type=int, default=0, help="random subset of the test split; 0 = all 49999")
    g.add_argument("--pulse_f0_thz", type=float, default=TraceConfig.f0_thz)
    g.add_argument("--pulse_sigma_f_thz", type=float, default=TraceConfig.sigma_f_thz)
    g.add_argument("--pulse_t0_fs", type=float, default=TraceConfig.t0_fs)
    g.add_argument("--trace_scale", type=float, default=TraceConfig.scale)
    return g


def build_optollm_datasets(args, with_img):
    """-> ({'train', 'val', 'test'}: OptoLLMFreeformDataset, TraceConfig)."""
    cfg = TraceConfig(f0_thz=args.pulse_f0_thz, sigma_f_thz=args.pulse_sigma_f_thz,
                      t0_fs=args.pulse_t0_fs, scale=args.trace_scale)
    conv = make_converter(cfg)
    limits = {"train": args.opto_train_limit, "val": args.opto_val_limit, "test": args.opto_test_limit}
    ds = {s: OptoLLMFreeformDataset(args.opto_root, s, with_img=with_img, limit=limits[s],
                                    seed=args.seed, converter=conv)
          for s in ("train", "val", "test")}
    return ds, cfg
