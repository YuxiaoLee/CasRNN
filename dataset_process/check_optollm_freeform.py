# Self-checks for optollm_freeform.py. Run from anywhere:
#   taskset -c 0-7,12-31 python dataset_process/check_optollm_freeform.py
# Every check prints PASS/FAIL with the measured number; exit code 1 on any FAIL.

import os
import sys

import numpy as np
import torch
from scipy.io import loadmat
from scipy.signal import hilbert

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from dataset_process.optollm_freeform import (  # noqa: E402
    OPTO_BAND_THZ, OPTO_FREQ_THZ, OptoLLMFreeformDataset, SpectrumToTrace, TraceConfig,
    gaussian_pulse, make_converter, spectra_from_targets,
)

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
failures = []


def check(name, ok, detail):
    print(f"[{'PASS' if ok else 'FAIL'}] {name}: {detail}")
    if not ok:
        failures.append(name)


def read_time_data(path, max_time=None):
    t, x = [], []
    with open(path) as f:
        for line in f:
            if line.startswith("#") or not line.strip() or "Parameters" in line:
                continue
            p = line.split()
            try:
                tt, xx = float(p[0]), float(p[1])
            except (ValueError, IndexError):
                continue
            if max_time is None or tt <= max_time:
                t.append(tt)
                x.append(xx)
    o = np.argsort(t)
    return np.asarray(t)[o], np.asarray(x)[o]


# 1) the converter reproduces the old 60k set (IFFT.py settings: CST pulse, c0 = 3e8,
#    600-1200 nm / 61 points, |S| + unwrapped-phase interpolation, taper 0.2)
raw = loadmat(os.path.join(REPO, "dataset/raw_data/raw_data/raw_data.mat"))["data"]
ds_old = loadmat(os.path.join(REPO, "dataset/freeform_data.mat"), variable_names=["train", "sample_indices"])
t_in, x_in = read_time_data(os.path.join(REPO, "dataset/input_fs.txt"), max_time=200)
t = np.linspace(t_in[0], t_in[-1], 2000)
f61 = 3e8 / (np.linspace(600, 1200, 61) * 1e-9) / 1e12
o61 = np.argsort(f61)
old_conv = SpectrumToTrace(f61[o61], np.interp(t, t_in, x_in), t[1] - t[0], taper_ratio=0.2, interp="magphase")
rows = ds_old["sample_indices"].ravel()[:300]
amp, pha = raw[rows, :183].reshape(-1, 3, 61), raw[rows, 183:].reshape(-1, 3, 61)
y = old_conv((amp * np.exp(1j * pha))[..., o61])
ref = ds_old["train"][:300]
err = np.abs(y - ref).max() / np.abs(ref).max()
check("reproduces freeform_data.mat (300 samples)", err < 1e-6, f"max rel err {err:.1e}")

# 2) OpotLLM side
conv = make_converter()
cfg = TraceConfig()
tg = np.load(os.path.join(OptoLLMFreeformDataset().root, "targets_complex.npy"), mmap_mode="r")
S = spectra_from_targets(tg[:2000])

a, b = S[:1000], S[1000:]
lin = np.abs(conv(a + b) - conv(a) - conv(b)).max() / np.abs(conv(a)).max()
check("traces are linear in S", lin < 1e-5, f"max rel deviation {lin:.1e}")

x = gaussian_pulse(cfg.n_time, cfg.dt_fs, cfg.f0_thz, cfg.sigma_f_thz, cfg.t0_fs)
X = np.fft.rfft(x)
f_fft = np.fft.rfftfreq(cfg.n_time, d=cfg.dt_fs * 1e-15) / 1e12
inb = (f_fft >= OPTO_BAND_THZ[0]) & (f_fft <= OPTO_BAND_THZ[1])
e_in = np.sum(np.abs(X[inb]) ** 2) / np.sum(np.abs(X) ** 2)
check("pulse energy inside 176-428 THz", e_in > 0.9999, f"{e_in:.6f}")
xe = np.fft.irfft(np.where(inb, X, 0), n=cfg.n_time)
env = np.abs(hilbert(xe))
env /= env.max()
tt = np.arange(cfg.n_time) * cfg.dt_fs
above = tt[env > 1e-3]
check("excitation (band-limited) above 1e-3 only inside the [0:400] prefix",
      above.min() >= 0 and above.max() < 40.0, f"{above.min():.1f}..{above.max():.1f} fs")


def pre_onset(conv_, S_):
    w = conv_(S_)[:, 0].astype(np.float64)
    e = np.abs(hilbert(w, axis=-1)) ** 2
    on = int(np.argmax(env > 1e-3))
    return np.median(e[:, :on].sum(1) / e.sum(1))


p_conj = pre_onset(conv, S[:500])
p_raw = pre_onset(conv, np.conj(S[:500]))
check("conjugated (numpy convention) traces are causal", p_conj < 1e-3 < p_raw,
      f"pre-onset energy {p_conj:.1e} with conj vs {p_raw:.1e} without")

w = conv(S)
E = (w.astype(np.float64) ** 2).sum(1)
frac = np.median(E[:, 400:1200].sum(1) / E.sum(1))
rms = float(np.sqrt(np.mean(w[..., 400:1200].astype(np.float64) ** 2)))
check("target [400:1200] RMS ~ 0.5 (old set after x10: 0.58)", 0.3 < rms < 0.8,
      f"RMS {rms:.3f}, median energy fraction in target {frac:.3f}")

# 3) dataset plumbing
sizes = {s: len(OptoLLMFreeformDataset(split=s)) for s in ("train", "val", "test")}
check("split sizes", sizes == {"train": 900000, "val": 50001, "test": 49999}, str(sizes))

ds = OptoLLMFreeformDataset(split="val", with_img=True, limit=512, seed=0)
batch = ds.__getitems__([5, 3, 400, 0])
single = [ds[i] for i in (5, 3, 400, 0)]
same = all(torch.equal(bw, sw) and torch.equal(bi, si) for (bw, bi), (sw, si) in zip(batch, single))
check("__getitems__ == __getitem__ (unsorted indices)", same,
      f"trace {tuple(batch[0][0].shape)} {batch[0][0].dtype}, image {tuple(batch[0][1].shape)} "
      f"values {sorted(torch.unique(batch[0][1]).tolist())}")

direct = ds.converter(spectra_from_targets(tg[ds.indices[:64]]))
loader = torch.utils.data.DataLoader(ds, batch_size=64, shuffle=False, num_workers=2)
w0, im0 = next(iter(loader))
check("DataLoader with workers matches direct generation", torch.equal(w0, torch.from_numpy(direct)),
      f"batch {tuple(w0.shape)}, images {tuple(im0.shape)}, finite {bool(torch.isfinite(w0).all())}")

print("\nall checks passed" if not failures else f"\n{len(failures)} FAILED: {failures}")
sys.exit(1 if failures else 0)
