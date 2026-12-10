"""Regenerate dataset/freeform_data.mat from the raw freeform spectra.

Each trace is y(t) = Re IFFT[S(f) * FFT(x(t))]: S(f) is the simulated 61-point
600-1200 nm spectrum of one structure (xx, xy, yy) from raw_data.mat, and x(t) is the CST
excitation pulse in input_fs.txt. The 64x64 structure images come from raw_img.mat.

This is the original generator (freeform/raw_data/IFFT.py) with three changes that do not
touch the numerics: default paths follow this repo, the pulse file is parsed once instead
of once per trace, and structure images are written by default (--no-img to skip).

From the repo root, after unpacking the data archive:
    python dataset_process/make_freeform_dataset.py
Output: dataset/freeform_data.mat (2.4 GB; 50000/10000 x 3 x 2000 float32 + 64x64 images).

De-embedded version (--deembed_fs TAU). The spectra carry a fixed ~27 fs reference-plane
delay (REPORT.md, section 6.5), so the response reaches the port well after the pulse.
--deembed_fs TAU multiplies S(f) by exp(+i 2 pi f TAU) on the FFT grid before the inverse
FFT. Because each trace is band-limited and one full FFT period long, this is an exact
circular advance of the same trace: de-embedded sample n equals the original signal at
time n*dt + TAU. Everything else (split, seed, band limit, taper, images) is unchanged, and
the result goes to a separate file, so dataset/freeform_data.mat stays the reference:
    python dataset_process/make_freeform_dataset.py --deembed_fs 27
Output: dataset/freeform_data_deembed27fs.mat, with deembed_fs stored in the file.
De-embedding the data does not shorten a real simulation: the port still records TAU of
dead time, so report it separately from any time saving (or move the port in the solver).
"""
import os
import argparse
from functools import lru_cache
import numpy as np
from scipy.io import loadmat, savemat
from scipy.interpolate import interp1d
from scipy.fft import fft, ifft, fftfreq, fftshift, ifftshift

c0 = 3e8  # m/s


def read_time_data(filename, max_time=None):
    t, x = _read_time_data_cached(filename, max_time)
    return t.copy(), x.copy()


@lru_cache(maxsize=8)
def _read_time_data_cached(filename, max_time=None):
    time, values = [], []
    with open(filename, "r") as f:
        for line in f:
            if line.startswith("#") or line.strip() == "" or ("Parameters" in line):
                continue
            parts = line.strip().split()
            if len(parts) < 2:
                continue
            try:
                t = float(parts[0])
                v = float(parts[1])
            except ValueError:
                continue
            if (max_time is None) or (t <= max_time):
                time.append(t)
                values.append(v)
    t = np.array(time, dtype=float)
    x = np.array(values, dtype=float)
    if t.size == 0:
        return t, x
    order = np.argsort(t)
    return t[order], x[order]


def to_seconds_scale(time_unit: str) -> float:
    if time_unit == "fs":
        return 1e-15
    if time_unit == "ps":
        return 1e-12
    if time_unit == "s":
        return 1.0
    raise ValueError("time_unit must be in {'fs','ps','s'}")


def build_sparam_from_data(data, sample_idx=0, chan_idx=0, wl_min_nm=600.0, wl_max_nm=1200.0, n_wl=61):
    """
    data[N,366]:
      first 183: amp, last 183: phase
      channels: xx(61), xy(61), yy(61)
    returns:
      f_thz (ascending), S(f) complex
    """
    data = np.asarray(data)
    N, D = data.shape
    if D != 366:
        raise ValueError(f"Expected 366 columns, got {D}")

    amp_all = data[:, :183]
    phi_all = data[:, 183:]

    n_ch = 3
    if 183 != n_ch * n_wl:
        raise ValueError("Expected 183 == 3*61")

    amp_ch = amp_all.reshape(N, n_ch, n_wl)
    phi_ch = phi_all.reshape(N, n_ch, n_wl)

    amp = amp_ch[sample_idx, chan_idx, :]
    phi_raw = phi_ch[sample_idx, chan_idx, :]

    # phase -> radians (auto detect)
    phi_min, phi_max = float(phi_raw.min()), float(phi_raw.max())
    if phi_min >= -0.05 and phi_max <= 1.05:
        phi = (phi_raw * 2.0 * np.pi) - np.pi
    elif phi_min >= -np.pi * 1.05 and phi_max <= np.pi * 1.05:
        phi = phi_raw
    elif phi_min >= -180.0 * 1.05 and phi_max <= 180.0 * 1.05:
        phi = np.deg2rad(phi_raw)
    else:
        phi = phi_raw

    phi = np.angle(np.exp(1j * phi))          # wrap [-pi, pi]
    S_lambda = amp * np.exp(1j * phi)         # complex vs wavelength

    wl_nm = np.linspace(wl_min_nm, wl_max_nm, n_wl)
    wl_m = wl_nm * 1e-9
    f_thz = (c0 / wl_m) / 1e12                # THz

    sort_idx = np.argsort(f_thz)
    return f_thz[sort_idx], S_lambda[sort_idx]


def cosine_taper_band(abs_f_thz, fmin_thz, fmax_thz, taper_ratio=0.2):
    f = np.asarray(abs_f_thz)
    fmin, fmax = float(fmin_thz), float(fmax_thz)
    bw = max(fmax - fmin, 1e-12)
    tr = float(np.clip(taper_ratio, 0.0, 0.49))
    edge = bw * tr

    gain = np.zeros_like(f, dtype=float)
    inner_lo = fmin + edge
    inner_hi = fmax - edge

    flat = (f >= inner_lo) & (f <= inner_hi)
    gain[flat] = 1.0

    if edge > 0:
        lo = (f >= fmin) & (f < inner_lo)
        x = (f[lo] - fmin) / edge
        gain[lo] = 0.5 * (1 - np.cos(np.pi * x))

        hi = (f > inner_hi) & (f <= fmax)
        x = (fmax - f[hi]) / edge
        gain[hi] = 0.5 * (1 - np.cos(np.pi * x))

    return gain


def make_S_on_fft_grid(f_shift_thz, f_meas_thz, S_meas, taper_ratio=0.2):
    """
    Interpolate |S| and unwrapped phase to FFT grid (positive freqs),
    enforce conjugate symmetry (negative freqs),
    and set out-of-band to ZERO.
    """
    f_meas_thz = np.asarray(f_meas_thz)
    S_meas = np.asarray(S_meas)

    fmin = float(f_meas_thz.min())
    fmax = float(f_meas_thz.max())

    mag = np.abs(S_meas)
    pha = np.unwrap(np.angle(S_meas))

    mag_itp = interp1d(f_meas_thz, mag, kind="linear", fill_value=0.0, bounds_error=False)
    pha_itp = interp1d(f_meas_thz, pha, kind="linear", fill_value=0.0, bounds_error=False)

    pos = (f_shift_thz >= 0)
    f_pos = f_shift_thz[pos]
    f_neg_abs = -f_shift_thz[~pos]

    S_pos = mag_itp(f_pos) * np.exp(1j * pha_itp(f_pos))
    S_neg = np.conj(mag_itp(f_neg_abs) * np.exp(1j * pha_itp(f_neg_abs)))

    # hard zero out of measured band
    S_pos[(f_pos < fmin) | (f_pos > fmax)] = 0.0 + 0j
    S_neg[(f_neg_abs < fmin) | (f_neg_abs > fmax)] = 0.0 + 0j

    S_shift = np.empty_like(f_shift_thz, dtype=complex)
    S_shift[pos] = S_pos
    S_shift[~pos] = S_neg

    # taper edges to reduce ringing
    gain = cosine_taper_band(np.abs(f_shift_thz), fmin, fmax, taper_ratio=taper_ratio)
    S_shift *= gain

    # DC real
    z = np.argmin(np.abs(f_shift_thz))
    S_shift[z] = S_shift[z].real + 0j

    return S_shift


def apply_sparam_ifft(input_file, f_meas_thz, S_meas, num_points, time_unit, max_time, taper_ratio,
                      deembed_fs=0.0):
    t_in, x_in = read_time_data(input_file, max_time=max_time)
    if t_in.size < 4:
        raise RuntimeError("Input file too short.")

    # uniform time grid
    t = np.linspace(t_in[0], t_in[-1], int(num_points))
    x = interp1d(t_in, x_in, kind="linear", bounds_error=False, fill_value=0.0)(t)

    dt_s = (t[1] - t[0]) * to_seconds_scale(time_unit)

    X = fft(x)
    f_thz = (fftfreq(len(t), d=dt_s)) / 1e12

    X_shift = fftshift(X)
    f_shift = fftshift(f_thz)

    S_shift = make_S_on_fft_grid(f_shift, f_meas_thz, S_meas, taper_ratio=taper_ratio)

    if deembed_fs:
        # Remove a pure propagation delay: y(t) -> y(t + tau), i.e. S(f) * exp(+i 2 pi f tau).
        # f_shift is in THz and tau in fs, so f * tau carries a factor 1e12 * 1e-15 = 1e-3.
        # The factor is Hermitian on the symmetric FFT grid, so the trace stays real.
        S_shift = S_shift * np.exp(2j * np.pi * f_shift * float(deembed_fs) * 1e-3)

    y = np.real(ifft(ifftshift(S_shift * X_shift)))
    return t, y


def load_and_slice_images(img_mat_path: str, sample_indices: np.ndarray,
                          train_size: int, test_size: int,
                          img_var: str = "img",
                          img_dtype=np.float32):
    """
    raw_img.mat contains img of shape [H, W, N] (MATLAB)
    Return img_train [train_size, H, W], img_test [test_size, H, W]
    """
    m = loadmat(img_mat_path)
    if img_var not in m:
        keys = [k for k in m.keys() if not k.startswith("__")]
        raise KeyError(f"'{img_var}' not found in {img_mat_path}. Available: {keys}")

    img = np.asarray(m[img_var])
    if img.ndim != 3:
        raise ValueError(f"Expected 3D array [H,W,N], got shape {img.shape}")

    H, W, Nimg = img.shape
    total = train_size + test_size
    if sample_indices.size != total:
        raise ValueError("sample_indices length mismatch total")

    if Nimg < int(sample_indices.max()) + 1:
        raise ValueError(f"raw_img has N={Nimg}, but sample_indices max={sample_indices.max()}")

    # MATLAB layout [H,W,N] -> slice then transpose -> [N,H,W]
    img_sel = img[:, :, sample_indices.astype(np.int64)]          # [H, W, total]
    img_sel = np.transpose(img_sel, (2, 0, 1))                    # [total, H, W]

    if img_dtype is not None:
        img_sel = img_sel.astype(img_dtype, copy=False)

    img_train = img_sel[:train_size]
    img_test = img_sel[train_size:train_size + test_size]

    # If you prefer NCHW for PyTorch CNN, uncomment:
    # img_train = img_train[:, None, :, :]  # [N,1,H,W]
    # img_test  = img_test[:, None, :, :]   # [N,1,H,W]

    return img_train, img_test, (H, W, Nimg)


def generate_dataset(out_path, mat_path, input_file,
                     train_size=50000, test_size=10000,
                     num_points=2500, time_unit="fs", max_time=None,
                     channels=(0, 1, 2), taper_ratio=0.2, seed=1234,
                     dtype=np.float32,
                     with_img=False, img_mat_path="./raw_img.mat", img_var="img", img_dtype=np.float32,
                     deembed_fs=0.0):

    mat = loadmat(mat_path)
    if "data" not in mat:
        raise RuntimeError("mat file has no variable 'data'")
    data = mat["data"]
    N = data.shape[0]

    total = train_size + test_size
    if total > N:
        raise ValueError(f"Need {total} samples but data has {N} rows")

    # unified time axis
    t_in, _ = read_time_data(input_file, max_time=max_time)
    if t_in.size < 2:
        raise RuntimeError("Invalid input time axis.")
    t_out = np.linspace(t_in[0], t_in[-1], int(num_points))

    # shuffle indices (REAL shuffle, actually used)
    rng = np.random.default_rng(seed)
    sample_indices = rng.permutation(N)[:total].astype(np.int32)

    C = len(channels)
    train_y = np.zeros((train_size, C, num_points), dtype=dtype)
    test_y  = np.zeros((test_size,  C, num_points), dtype=dtype)

    base_names = ["xx", "xy", "yy"]
    channel_names = [base_names[i] if i < 3 else f"ch{i}" for i in channels]

    # optional images
    img_train = None
    img_test = None
    img_shape_src = None
    if with_img:
        img_train, img_test, img_shape_src = load_and_slice_images(
            img_mat_path=img_mat_path,
            sample_indices=sample_indices,
            train_size=train_size,
            test_size=test_size,
            img_var=img_var,
            img_dtype=img_dtype,
        )

    for i in range(total):
        src_idx = int(sample_indices[i])
        is_train = (i < train_size)
        out_i = i if is_train else (i - train_size)

        for ci, ch in enumerate(channels):
            f_meas_thz, S_meas = build_sparam_from_data(data, sample_idx=src_idx, chan_idx=ch)
            t_u, y_u = apply_sparam_ifft(
                input_file=input_file,
                f_meas_thz=f_meas_thz,
                S_meas=S_meas,
                num_points=num_points,
                time_unit=time_unit,
                max_time=max_time,
                taper_ratio=taper_ratio,
                deembed_fs=deembed_fs,
            )

            # safety: align to t_out
            y_out = interp1d(t_u, y_u, kind="linear", bounds_error=False, fill_value=0.0)(t_out)

            if is_train:
                train_y[out_i, ci] = y_out.astype(dtype, copy=False)
            else:
                test_y[out_i, ci] = y_out.astype(dtype, copy=False)

        if (i + 1) % 100 == 0 or (i + 1) == total:
            print(f"\rGenerating {i+1}/{total}", end="")
    print()

    channel_names_mat = np.array(channel_names, dtype="U2")
    time_unit_mat = np.array(time_unit, dtype="U2")

    payload = {
        "channel_names": channel_names_mat,
        "sample_indices": sample_indices.reshape(1, -1).astype(np.int32),
        "t": t_out.reshape(1, -1).astype(np.float64),
        "train": train_y.astype(np.float32),
        "test": test_y.astype(np.float32),
        "time_unit": time_unit_mat,
    }
    if deembed_fs:
        # Only de-embedded files carry this, so the reference file's contents are unchanged.
        payload["deembed_fs"] = np.array([[float(deembed_fs)]])

    if with_img:
        payload["img_var"] = np.array(str(img_var), dtype="U32")
        payload["img_shape_src"] = np.array(img_shape_src, dtype=np.int32).reshape(1, -1)  # [1,3]
        payload["img_train"] = img_train
        payload["img_test"] = img_test

    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    savemat(out_path, payload, do_compression=False)

    print(f"Saved: {out_path}")
    print(f"  train_y: {train_y.shape}  test_y: {test_y.shape}  t: {t_out.shape}")
    if deembed_fs:
        print(f"  de-embedded by {float(deembed_fs):g} fs: sample n is the original signal at n*dt + {float(deembed_fs):g} fs")
    if with_img:
        print(f"  img_train: {img_train.shape}  img_test: {img_test.shape}  (src H,W,N={img_shape_src})")


if __name__ == "__main__":
    p = argparse.ArgumentParser("Dataset generator: y(t)=IFFT(S(f)*FFT(x(t))) [CLEAN + optional images]")
    p.add_argument("--out", type=str, default=None,
                   help="Output file (default ./dataset/freeform_data.mat, or "
                        "./dataset/freeform_data_deembed<TAU>fs.mat with --deembed_fs)")
    p.add_argument("--deembed_fs", "--deembed-fs", dest="deembed_fs", type=float, default=0.0,
                   help="Remove this reference-plane delay in fs (exact circular advance) and write a "
                        "separate de-embedded file; 0 (default) builds the reference dataset")
    p.add_argument("--mat-path", type=str, default="./dataset/raw_data/raw_data/raw_data.mat")
    p.add_argument("--input-file", type=str, default="./dataset/input_fs.txt")

    p.add_argument("--train-size", type=int, default=50000)
    p.add_argument("--test-size", type=int, default=10000)
    p.add_argument("--time-points", type=int, default=2000)
    p.add_argument("--time-unit", type=str, choices=["fs", "ps", "s"], default="fs")
    p.add_argument("--max-time", type=float, default=200)
    p.add_argument("--channels", type=str, default="0,1,2")
    p.add_argument("--taper-ratio", type=float, default=0.2)
    p.add_argument("--seed", type=int, default=42)

    # image options
    p.add_argument("--with-img", dest="with_img", action="store_true", default=True, help="Save structure images from raw_img.mat (default)")
    p.add_argument("--no-img", dest="with_img", action="store_false", help="Skip the structure images")
    p.add_argument("--img-path", type=str, default="./dataset/raw_data/raw_data/raw_img.mat")
    p.add_argument("--img-var", type=str, default="img", help="Variable name in raw_img.mat (default: img)")
    p.add_argument("--img-dtype", type=str, default="float32", help="Image dtype: float32/float64/uint8 (default: float32)")

    args = p.parse_args()
    channels = tuple(int(s) for s in args.channels.split(",") if s.strip() != "")

    # The reference file must stay the reference: a de-embedded dataset always gets its own name.
    ref_out = "./dataset/freeform_data.mat"
    if args.out is None:
        args.out = ref_out if not args.deembed_fs else f"./dataset/freeform_data_deembed{args.deembed_fs:g}fs.mat"
    elif args.deembed_fs and os.path.abspath(args.out) == os.path.abspath(ref_out):
        p.error(f"--deembed_fs would overwrite the reference {ref_out}; choose another --out")

    # parse dtype string for images
    img_dtype = None
    if args.with_img:
        try:
            img_dtype = np.dtype(args.img_dtype).type
        except Exception as e:
            raise ValueError(f"Invalid --img-dtype {args.img_dtype}: {e}")

    generate_dataset(
        out_path=args.out,
        mat_path=args.mat_path,
        input_file=args.input_file,
        train_size=args.train_size,
        test_size=args.test_size,
        num_points=args.time_points,
        time_unit=args.time_unit,
        max_time=args.max_time,
        channels=channels,
        taper_ratio=args.taper_ratio,
        seed=args.seed,
        with_img=args.with_img,
        img_mat_path=args.img_path,
        img_var=args.img_var,
        img_dtype=img_dtype,
        deembed_fs=args.deembed_fs,
    )