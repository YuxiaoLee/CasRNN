# -*- coding: utf-8 -*-
"""
Plot time-domain samples and compare FFT between:
  - zero-padded input (truncate to input_len then pad zeros)
  - full target

Reference is NOT used (per your request).

Usage:
  python tools/plot_dataset_and_fft.py

Make sure your project root contains:
  dataset_process/dataset_full_test_1.py  (EMDataset)
  dataset/*.mat (your data files)

Author: (generated)
"""

import os
import sys
from typing import Optional, Sequence, Tuple

import numpy as np
import matplotlib.pyplot as plt
import argparse

# make project root importable when running this file directly
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from dataset_process.dataset_full_test_1 import EMDataset


def _to_numpy(x) -> np.ndarray:
    """Convert torch.Tensor or array-like to numpy.ndarray."""
    try:
        import torch

        if isinstance(x, torch.Tensor):
            return x.detach().cpu().numpy()
    except Exception:
        pass
    return np.asarray(x)


def _linear_trend_metrics(x: np.ndarray):
    """
    x: [T]
    returns slope (per step), drift_in_std (total drift / std), r2
    """
    x = np.asarray(x, dtype=np.float64)
    T = int(x.shape[0])
    if T < 3:
        return 0.0, 0.0, 0.0
    t = np.arange(T, dtype=np.float64)
    slope, intercept = np.polyfit(t, x, deg=1)
    y_hat = slope * t + intercept
    ss_res = float(np.sum((x - y_hat) ** 2))
    ss_tot = float(np.sum((x - x.mean()) ** 2))
    r2 = 0.0 if ss_tot <= 1e-12 else float(1.0 - ss_res / ss_tot)
    std = float(np.std(x))
    drift = slope * (T - 1)
    drift_in_std = 0.0 if std <= 1e-12 else float(drift / std)
    return float(slope), float(drift_in_std), float(r2)


def _rolling_mean_std(x: np.ndarray, window: int):
    """
    x: [T] float
    returns (rm, rs) as np.ndarray with length T-window+1
    """
    x = np.asarray(x, dtype=np.float64)
    T = int(x.shape[0])
    w = int(max(3, min(window, T)))
    if T < w:
        w = T
    if w <= 1:
        return np.asarray([float(x.mean())]), np.asarray([float(x.std())])
    rm = np.empty(T - w + 1, dtype=np.float64)
    rs = np.empty(T - w + 1, dtype=np.float64)
    for i in range(T - w + 1):
        seg = x[i : i + w]
        rm[i] = seg.mean()
        rs[i] = seg.std()
    return rm, rs


def _acf(x: np.ndarray, max_lag: int):
    """
    x: [T]
    returns acf[0..max_lag], with acf[0]=1
    """
    x = np.asarray(x, dtype=np.float64)
    x = x - x.mean()
    denom = float(np.dot(x, x))
    if denom <= 1e-12:
        return np.ones(int(max_lag) + 1, dtype=np.float64)
    out = np.empty(int(max_lag) + 1, dtype=np.float64)
    out[0] = 1.0
    for lag in range(1, int(max_lag) + 1):
        out[lag] = float(np.dot(x[:-lag], x[lag:]) / denom)
    return out


def _pacf_yw(x: np.ndarray, max_lag: int) -> np.ndarray:
    """
    Partial ACF via Yule-Walker / Levinson-Durbin.

    Returns pacf[0..max_lag] with pacf[0] = 1.
    """
    x = np.asarray(x, dtype=np.float64)
    T = x.shape[0]
    max_lag = int(max_lag)
    if max_lag >= T:
        max_lag = T - 1
    if max_lag < 0:
        raise ValueError("max_lag must be non-negative")

    acf = _acf(x, max_lag)
    pacf = np.empty_like(acf)
    pacf[0] = 1.0
    if max_lag == 0:
        return pacf

    phi = np.zeros((max_lag + 1, max_lag + 1), dtype=np.float64)
    sigma = acf[0]

    phi[1, 1] = acf[1] / sigma if sigma != 0.0 else 0.0
    sigma *= 1.0 - phi[1, 1] ** 2
    pacf[1] = phi[1, 1]

    for k in range(2, max_lag + 1):
        num = acf[k] - np.dot(phi[1:k, k - 1], acf[1:k][::-1])
        den = sigma
        phi[k, k] = 0.0 if den == 0.0 else num / den
        for j in range(1, k):
            phi[j, k] = phi[j, k - 1] - phi[k, k] * phi[k - j, k - 1]
        sigma *= 1.0 - phi[k, k] ** 2
        pacf[k] = phi[k, k]

    return pacf


def _fft_peak_ratio(x: np.ndarray):
    """
    Rough periodicity indicator:
    peak_ratio = max(non-DC power) / total(non-DC power)
    """
    x = np.asarray(x, dtype=np.float64)
    x = x - x.mean()
    if x.shape[0] < 8:
        return 0.0
    spec = np.fft.rfft(x)
    p = (spec.real**2 + spec.imag**2)
    if p.shape[0] <= 2:
        return 0.0
    p = p[1:]  # drop DC
    tot = float(p.sum())
    if tot <= 1e-12:
        return 0.0
    return float(p.max() / tot)


def _try_adf_kpss(x: np.ndarray):
    """
    Returns (adf_p, kpss_p) if statsmodels is available, else (None, None).
    ADF: p < 0.05 suggests stationary (reject unit root).
    KPSS: p > 0.05 suggests stationary (fail to reject stationarity).
    """
    try:
        from statsmodels.tsa.stattools import adfuller, kpss  # type: ignore
    except Exception:
        return None, None
    x = np.asarray(x, dtype=np.float64)
    x = x[np.isfinite(x)]
    if x.shape[0] < 20:
        return None, None
    try:
        adf_p = float(adfuller(x, autolag="AIC")[1])
    except Exception:
        adf_p = None
    try:
        kpss_p = float(kpss(x, regression="c", nlags="auto")[1])
    except Exception:
        kpss_p = None
    return adf_p, kpss_p


def _stationarity_summary(x: np.ndarray, window: int, max_lag: int):
    x = np.asarray(x, dtype=np.float64)
    x = x[np.isfinite(x)]
    T = int(x.shape[0])
    if T < 8:
        return {"T": T, "note": "too short"}

    std = float(np.std(x))
    rm, rs = _rolling_mean_std(x, window=window)
    roll_mean_cv = float(np.std(rm) / (std + 1e-12))
    roll_std_cv = float(np.std(rs) / (std + 1e-12))

    slope, drift_in_std, r2 = _linear_trend_metrics(x)
    acf = _acf(x, max_lag=max_lag)
    acf1 = float(acf[1]) if acf.shape[0] > 1 else 0.0
    peak_ratio = _fft_peak_ratio(x)
    adf_p, kpss_p = _try_adf_kpss(x)

    heuristic_stationary = (roll_mean_cv < 0.10) and (roll_std_cv < 0.20) and (abs(drift_in_std) < 0.50)

    test_stationary = None
    if adf_p is not None and kpss_p is not None:
        test_stationary = (adf_p < 0.05) and (kpss_p > 0.05)
    elif adf_p is not None:
        test_stationary = (adf_p < 0.05)
    elif kpss_p is not None:
        test_stationary = (kpss_p > 0.05)

    return {
        "T": T,
        "std": std,
        "roll_mean_cv": roll_mean_cv,
        "roll_std_cv": roll_std_cv,
        "trend_drift_in_std": float(drift_in_std),
        "trend_r2": float(r2),
        "acf1": acf1,
        "fft_peak_ratio": peak_ratio,
        "adf_p": adf_p,
        "kpss_p": kpss_p,
        "heuristic_stationary": bool(heuristic_stationary),
        "test_stationary": test_stationary,
    }


def _zscore_1d(x: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    mu = float(np.mean(x))
    sd = float(np.std(x))
    return (x - mu) / (sd + eps)


def _downsample_1d(x: np.ndarray, max_len: int = 1024) -> np.ndarray:
    """Simple stride downsample to cap compute cost."""
    x = np.asarray(x, dtype=np.float64)
    T = int(x.shape[0])
    if T <= max_len:
        return x
    step = int(np.ceil(T / float(max_len)))
    return x[::step]


def _pairwise_cosine_sims(X: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    """
    X: [N, L]
    return sims for upper triangle (excluding diagonal): shape [N*(N-1)/2]
    """
    X = np.asarray(X, dtype=np.float64)
    if X.ndim != 2:
        raise ValueError(f"Expected 2D array, got {X.shape}")
    N, L = X.shape
    if N < 2:
        return np.asarray([], dtype=np.float64)
    norms = np.linalg.norm(X, axis=1, keepdims=True)
    Xn = X / (norms + eps)
    S = Xn @ Xn.T  # [N,N]
    iu = np.triu_indices(N, k=1)
    return S[iu]


def _sim_summary(sim: np.ndarray):
    sim = np.asarray(sim, dtype=np.float64)
    if sim.size == 0:
        return {"n_pairs": 0}
    return {
        "n_pairs": int(sim.size),
        "mean": float(sim.mean()),
        "std": float(sim.std()),
        "p05": float(np.quantile(sim, 0.05)),
        "p50": float(np.quantile(sim, 0.50)),
        "p95": float(np.quantile(sim, 0.95)),
        "min": float(sim.min()),
        "max": float(sim.max()),
    }


def _fft_mag_vec(x: np.ndarray) -> np.ndarray:
    """
    x: [T] raw
    returns magnitude spectrum (excluding DC) as 1D vector.
    """
    x = np.asarray(x, dtype=np.float64)
    x = x - float(np.mean(x))
    spec = np.fft.rfft(x)
    mag = np.abs(spec)
    if mag.shape[0] <= 1:
        return mag
    return mag[1:]  # drop DC


def _dataset_ts_diagnostics(
    ds: EMDataset,
    dataset_name: str,
    indices: Sequence[int],
    window: int = 100,
    max_lag: int = 50,
    input_len: Optional[int] = None,
    segments: str = "all",  # full | input | target | all
    sim_diag: bool = False,
    sim_max_len: int = 1024,
):
    """
    Print time-series diagnostics on RAW signals for multiple samples.

    Assumes each sample is [C, T] (or [T] -> treated as [1,T]).
    """
    segs = set([segments])
    if segments == "all":
        segs = {"full", "input", "target"}

    stats_acc = {  # key -> list of summary dicts
        "full": [],
        "input": [],
        "target": [],
    }

    # similarity buffers (each entry is one channel segment vector)
    sim_buf_time = {"full": [], "input": [], "target": []}
    sim_buf_fft = {"full": [], "input": [], "target": []}

    for idx in indices:
        print(x.shape)
        if x.ndim == 1:
            x = x[None, :]
        C, T = x.shape
        ilen = int(input_len) if input_len is not None else min(300, max(1, T // 2))
        ilen = max(1, min(ilen, T - 1)) if T >= 2 else 1

        for c in range(C):
            if "full" in segs:
                stats_acc["full"].append(_stationarity_summary(x[c], window=window, max_lag=max_lag))
                if sim_diag:
                    v = _downsample_1d(_zscore_1d(x[c]), max_len=sim_max_len)
                    sim_buf_time["full"].append(v)
                    sim_buf_fft["full"].append(_downsample_1d(_fft_mag_vec(v), max_len=sim_max_len))
            if "input" in segs:
                stats_acc["input"].append(_stationarity_summary(x[c][:ilen], window=window, max_lag=max_lag))
                if sim_diag:
                    v = _downsample_1d(_zscore_1d(x[c][:ilen]), max_len=sim_max_len)
                    sim_buf_time["input"].append(v)
                    sim_buf_fft["input"].append(_downsample_1d(_fft_mag_vec(v), max_len=sim_max_len))
            if "target" in segs:
                stats_acc["target"].append(_stationarity_summary(x[c][ilen:], window=window, max_lag=max_lag))
                if sim_diag:
                    v = _downsample_1d(_zscore_1d(x[c][ilen:]), max_len=sim_max_len)
                    sim_buf_time["target"].append(v)
                    sim_buf_fft["target"].append(_downsample_1d(_fft_mag_vec(v), max_len=sim_max_len))

    def _agg(name: str, items: Sequence[dict]):
        if not items:
            return None
        roll_mean_cv = float(np.mean([d["roll_mean_cv"] for d in items if "roll_mean_cv" in d]))
        roll_std_cv = float(np.mean([d["roll_std_cv"] for d in items if "roll_std_cv" in d]))
        drift_std = float(np.mean([d["trend_drift_in_std"] for d in items if "trend_drift_in_std" in d]))
        acf1 = float(np.mean([d["acf1"] for d in items if "acf1" in d]))
        peak = float(np.mean([d["fft_peak_ratio"] for d in items if "fft_peak_ratio" in d]))
        stationary_rate = float(np.mean([1.0 if d.get("heuristic_stationary") else 0.0 for d in items]))
        return {
            "name": name,
            "n": len(items),
            "roll_mean_cv": roll_mean_cv,
            "roll_std_cv": roll_std_cv,
            "drift_std": drift_std,
            "acf1": acf1,
            "fft_peak_ratio": peak,
            "stationary_rate": stationary_rate,
        }

    print(f"[TS diag] dataset={dataset_name} | samples={len(indices)} | window={window} | max_lag={max_lag}")
    if segments != "full" and input_len is not None:
        print(f"[TS diag] segment split: input_len={input_len}")

    for seg_name in ("full", "input", "target"):
        if seg_name not in segs:
            continue
        a = _agg(seg_name, stats_acc[seg_name])
        if a is None:
            continue
        print(
            f"  - {a['name']}: n={a['n']} "
            f"mean(roll_mean_cv)={a['roll_mean_cv']:.4g} mean(roll_std_cv)={a['roll_std_cv']:.4g} "
            f"mean(drift_std)={a['drift_std']:.4g} mean(acf1)={a['acf1']:.4g} "
            f"mean(fft_peak_ratio)={a['fft_peak_ratio']:.4g} "
            f"stationary_rate={a['stationary_rate']:.2%}"
        )

    if sim_diag:
        # To compute cosine similarities, all vectors must have same length.
        # We crop to the minimum length observed in each segment buffer.
        print(f"[SIM diag] dataset={dataset_name} | sim_max_len={sim_max_len} (z-scored raw; cosine similarity)")
        for seg_name in ("full", "input", "target"):
            if seg_name not in segs:
                continue
            buf_t = sim_buf_time[seg_name]
            buf_f = sim_buf_fft[seg_name]
            if len(buf_t) < 2:
                continue
            Lmin_t = int(min(v.shape[0] for v in buf_t))
            Lmin_f = int(min(v.shape[0] for v in buf_f))
            Xt = np.stack([v[:Lmin_t] for v in buf_t], axis=0)
            Xf = np.stack([v[:Lmin_f] for v in buf_f], axis=0)
            sim_t = _pairwise_cosine_sims(Xt)
            sim_f = _pairwise_cosine_sims(Xf)
            st = _sim_summary(sim_t)
            sf = _sim_summary(sim_f)
            print(
                f"  - {seg_name} time: pairs={st['n_pairs']} mean={st.get('mean', float('nan')):.4g} "
                f"p05={st.get('p05', float('nan')):.4g} p50={st.get('p50', float('nan')):.4g} p95={st.get('p95', float('nan')):.4g}"
            )
            print(
                f"    {seg_name} fft : pairs={sf['n_pairs']} mean={sf.get('mean', float('nan')):.4g} "
                f"p05={sf.get('p05', float('nan')):.4g} p50={sf.get('p50', float('nan')):.4g} p95={sf.get('p95', float('nan')):.4g}"
            )


def _resolve_t_total_s(
    t_total_s: Optional[float],
    t_total_ps: Optional[float],
    t_total_fs: Optional[float],
) -> float:
    """
    Resolve total time window in seconds.

    Priority: explicit seconds > ps > fs.
    """
    if t_total_s is not None:
        return float(t_total_s)
    if t_total_ps is not None:
        return float(t_total_ps) * 1e-12
    if t_total_fs is not None:
        return float(t_total_fs) * 1e-15
    raise ValueError("Must provide one of t_total_s / t_total_ps / t_total_fs")


def plot_dataset_sample(
    dataset,
    index: int = 0,
    channels: Optional[Sequence[int]] = None,
    figsize: Tuple[int, int] = (12, 4),
    title: Optional[str] = None,
    save_path: Optional[str] = None,
    show: bool = True,
):
    """
    Plot a single sample from a dataset that returns arrays shaped as [channels, seq_len].

    For 1 channel: plot two panels (0:300) and (300:2500).
    For multi-channel: plot each channel on its own axis (full 0:2500).
    """
    sample = dataset[index]
    x = _to_numpy(sample)

    if x.ndim == 1:
        x = x[None, :]
    elif x.ndim != 2:
        raise ValueError(f"Expected sample with 1 or 2 dims, got shape {x.shape}")

    num_channels, seq_len = x.shape

    if channels is None:
        channels = list(range(num_channels))
    else:
        channels = [c for c in channels if 0 <= c < num_channels]
        if not channels:
            raise ValueError("No valid channels to plot after filtering.")

    nch = len(channels)
    time = np.arange(seq_len)

    if nch == 1:
        fig, ax = plt.subplots(2, 1, figsize=figsize, sharex=False)
        c = channels[0]
        ax[0].plot(time[0:300], x[c][0:300], label=f"ch{c}")
        ax[1].plot(time[300:seq_len], x[c][300:seq_len], label=f"ch{c}")

        if title is None:
            title = f"Sample #{index} | shape: {x.shape}"
        ax[0].set_title(title)

        for a in ax:
            a.set_xlabel("time")
            a.set_ylabel("value")
            a.legend()
            a.grid(True, alpha=0.3)

        fig.tight_layout()
    else:
        fig, axes = plt.subplots(
            nch, 1, figsize=(figsize[0], figsize[1] * nch), sharex=True
        )
        if title is None:
            title = f"Sample #{index} | shape: {x.shape}"
        fig.suptitle(title, y=1.02)

        for i, c in enumerate(channels):
            axes[i].plot(time[:seq_len], x[c][:seq_len], color=f"C{i}")
            axes[i].set_ylabel(f"ch{c}")
            axes[i].grid(True, alpha=0.3)

        axes[-1].set_xlabel("time")
        fig.tight_layout()

    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        fig.savefig(save_path, dpi=150)

    if show:
        plt.show()
        return None
    return fig, ax if nch == 1 else axes


def plot_fft_input_compare(
    dataset,
    index: int = 0,
    input_len: int = 300,
    t_total_s: Optional[float] = None,
    t_total_ps: float = 60.0,
    t_total_fs: Optional[float] = None,
    freq_range_THz: Tuple[float, float] = (1.70, 1.85),
    channels: Optional[Sequence[int]] = None,
    figsize: Tuple[int, int] = (12, 8),
    title: Optional[str] = None,
    save_path: Optional[str] = None,
    show: bool = True,
    detrend: bool = True,
    apply_window: bool = False,
    y_div: float = 1.0,
):
    """
    Compare FFT between:
      - full target sequence y_full
      - zero-padded input sequence y_zero = y_full[:input_len] + zeros

    Plots (for each channel):
      1) magnitude |F| (full vs zero)
      2) ratio |F_zero|/|F_full|
      3) diff  |F_zero|-|F_full|
      4) phase diff unwrap(angle(F_zero)) - unwrap(angle(F_full))

    Reference is NOT used.
    """
    sample = dataset[index]
    x = _to_numpy(sample)

    if x.ndim == 1:
        x = x[None, :]
    elif x.ndim != 2:
        raise ValueError(f"Expected sample with 1 or 2 dims, got shape {x.shape}")

    C, T = x.shape
    if not (0 < input_len < T):
        raise ValueError(f"input_len must be in (0, {T}), got {input_len}")

    if channels is None:
        channels = list(range(C))
    else:
        channels = [c for c in channels if 0 <= c < C]
        if not channels:
            raise ValueError("No valid channels to plot after filtering.")

    # time step and frequency axis
    t_total_s = _resolve_t_total_s(t_total_s, t_total_ps, t_total_fs)
    dt_s = float(t_total_s) / max(1, T - 1)
    freq_THz = np.fft.rfftfreq(T, d=dt_s) / 1e12

    df_THz = (1.0 / (T * dt_s)) / 1e12
    nyq_THz = (0.5 / dt_s) / 1e12
    print(
        f"[FFT axis check] T={T}, t_total={t_total_s:.3e}s ({t_total_s*1e12:.2f} ps), dt={dt_s*1e15:.3f} fs, "
        f"Nyquist={nyq_THz:.3f} THz, df={df_THz:.6f} THz"
    )

    f0, f1 = map(float, freq_range_THz)
    fmin, fmax = (f0, f1) if f0 <= f1 else (f1, f0)
    band = (freq_THz >= fmin) & (freq_THz <= fmax)
    if not np.any(band):
        raise ValueError(
            f"No FFT bins in band [{fmin},{fmax}] THz. Check t_total_s/seq_len."
        )

    nch = len(channels)
    fig, axes = plt.subplots(
        4 * nch, 1, figsize=(figsize[0], max(figsize[1], 2) * nch), sharex=True
    )
    if 4 * nch == 1:
        axes = [axes]

    eps = 1e-12

    for i, c in enumerate(channels):
        y_full = x[c].astype(np.float64) / float(y_div)
        y_zero = np.concatenate(
            [y_full[:input_len], np.zeros(T - input_len, dtype=np.float64)]
        )

        if detrend:
            y_full = y_full - np.mean(y_full)
            y_zero = y_zero - np.mean(y_zero)

        if apply_window:
            w = np.hanning(T)
            y_full = y_full * w
            y_zero = y_zero * w

        F_full = np.fft.rfft(y_full)
        F_zero = np.fft.rfft(y_zero)

        mag_full = np.abs(F_full)[band]
        mag_zero = np.abs(F_zero)[band]

        ph_full = np.unwrap(np.angle(F_full))[band]
        ph_zero = np.unwrap(np.angle(F_zero))[band]

        ratio = mag_zero / (mag_full + eps)
        diff = mag_zero - mag_full
        phdiff = ph_zero - ph_full

        ax_mag = axes[4 * i + 0]
        ax_ratio = axes[4 * i + 1]
        ax_diff = axes[4 * i + 2]
        ax_phdiff = axes[4 * i + 3]

        # (1) magnitude
        ax_mag.plot(
            freq_THz[band],
            mag_zero,
            "--",
            lw=2.0,
            color="#b6b600",
            label="|F| zero-pad",
        )
        ax_mag.plot(
            freq_THz[band],
            mag_full,
            "--",
            lw=2.0,
            color="tab:blue",
            label="|F| full",
        )
        ax_mag.set_ylabel(f"ch{c}\n|F|")
        ax_mag.grid(True, alpha=0.3)
        ax_mag.legend(loc="upper left")

        # (2) ratio
        ax_ratio.plot(freq_THz[band], ratio, lw=2.0)
        ax_ratio.axhline(1.0, ls="--", lw=1.0)
        ax_ratio.set_ylabel("ratio")
        ax_ratio.grid(True, alpha=0.3)

        # (3) diff
        ax_diff.plot(freq_THz[band], diff, lw=2.0)
        ax_diff.axhline(0.0, ls="--", lw=1.0)
        ax_diff.set_ylabel("diff")
        ax_diff.grid(True, alpha=0.3)

        # (4) phase diff
        ax_phdiff.plot(freq_THz[band], phdiff, lw=2.0)
        ax_phdiff.axhline(0.0, ls="--", lw=1.0)
        ax_phdiff.set_ylabel("Δphase")
        ax_phdiff.grid(True, alpha=0.3)

        if i == 0:
            if title is None:
                title = (
                    f"FFT compare | idx={index} | input_len={input_len} "
                    f"| band={fmin:.2f}-{fmax:.2f} THz"
                )
            ax_mag.set_title(title)

    axes[-1].set_xlabel("Frequency (THz)")
    axes[-1].set_xlim(fmin, fmax)
    fig.tight_layout()

    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        fig.savefig(save_path, dpi=150)

    if show:
        plt.show()
        return None
    return fig, axes


def plot_fft_band_paper_style(
    dataset,
    index: int = 0,
    input_len: int = 300,
    t_total_s: Optional[float] = None,
    t_total_ps: float = 60.0,
    t_total_fs: Optional[float] = None,
    freq_range_THz: Tuple[float, float] = (1.70, 1.85),
    channels: Optional[Sequence[int]] = None,
    figsize: Tuple[int, int] = (12, 6),
    title: Optional[str] = None,
    save_path: Optional[str] = None,
    show: bool = True,
    detrend: bool = True,
    apply_window: bool = False,
    normalize_transmission: bool = True,
    detrend_linear_phase: bool = True,
    y_div: float = 1.0,
):
    """
    "Paper-style" plot: do rFFT, then show only a frequency band.

    Curves:
      - Zero-padded input: y[:input_len] + zeros
      - Target: full y

    For each channel, plot:
      - Transmission: normalized |FFT(y)|
      - Phase: angle(FFT(y)) after optional unwrap + linear detrend (time-delay removal)

    This matches the workflow "direct FFT then select 1.70–1.85 THz".
    """
    sample = dataset[index]
    print(sample.shape)
    x = _to_numpy(sample)
    if x.ndim == 1:
        x = x[None, :]
    elif x.ndim != 2:
        raise ValueError(f"Expected sample with 1 or 2 dims, got shape {x.shape}")

    C, T = x.shape
    if not (0 < input_len < T):
        raise ValueError(f"input_len must be in (0, {T}), got {input_len}")

    if channels is None:
        channels = list(range(C))
    else:
        channels = [c for c in channels if 0 <= c < C]
        if not channels:
            raise ValueError("No valid channels to plot after filtering.")

    # FFT axis
    t_total_s = _resolve_t_total_s(t_total_s, t_total_ps, t_total_fs)
    dt_s = float(t_total_s) / max(1, T - 1)
    freq_THz = np.fft.rfftfreq(T, d=dt_s) / 1e12

    f0, f1 = map(float, freq_range_THz)
    fmin, fmax = (f0, f1) if f0 <= f1 else (f1, f0)
    band = (freq_THz >= fmin) & (freq_THz <= fmax)
    idx = np.where(band)[0]
    if idx.size == 0:
        raise ValueError(f"No FFT bins in band [{fmin},{fmax}] THz. Check t_total_s/seq_len.")
    f_plot = freq_THz[idx]

    eps = 1e-12
    nch = len(channels)
    fig, axes = plt.subplots(nch, 2, figsize=(max(figsize[0], 10), max(figsize[1], 3) * nch), sharex="col")
    if nch == 1:
        axes = np.asarray([axes])

    # styles similar to the reference figure
    style = {
        "Zero-padded input": dict(color="#b6b600", linestyle="--", linewidth=3.0, alpha=0.9),
        "Target": dict(color="tab:blue", linestyle="--", linewidth=3.0, alpha=0.9),
    }

    for i, c in enumerate(channels):
        y_full = x[c].astype(np.float64) / float(y_div)
        y_zero = np.concatenate([y_full[:input_len], np.zeros(T - input_len, dtype=np.float64)], axis=0)

        if detrend:
            y_full = y_full - np.mean(y_full)
            y_zero = y_zero - np.mean(y_zero)

        if apply_window:
            w = np.hanning(T)
            y_full = y_full * w
            y_zero = y_zero * w

        F_full = np.fft.rfft(y_full[:-1000])
        F_zero = np.fft.rfft(y_zero[:-1000])

        mag_full = np.abs(F_full)[idx]
        mag_zero = np.abs(F_zero)[idx]

        ph_full = np.unwrap(np.angle(F_full))[idx]
        ph_zero = np.unwrap(np.angle(F_zero))[idx]

        if detrend_linear_phase and f_plot.size >= 2:
            # remove linear term vs frequency (time delay)
            a_full, b_full = np.polyfit(f_plot, ph_full, deg=1)
            a_zero, b_zero = np.polyfit(f_plot, ph_zero, deg=1)
            ph_full = ph_full - (a_full * f_plot + b_full)
            ph_zero = ph_zero - (a_zero * f_plot + b_zero)

        # align phase to start at 0
        ph_full = ph_full - ph_full[0]
        ph_zero = ph_zero - ph_zero[0]

        # Transmission normalization (so target ~1 in band)
        if normalize_transmission:
            denom = float(np.max(mag_full)) + eps
            mag_full = mag_full / denom
            mag_zero = mag_zero / denom

        ax_t = axes[i, 0]
        ax_p = axes[i, 1]

        ax_t.plot(f_plot, mag_zero, label="Zero-padded input", **style["Zero-padded input"])
        ax_t.plot(f_plot, mag_full, label="Target", **style["Target"])
        ax_t.set_ylabel("Transmission")
        ax_t.grid(True, alpha=0.3)

        ax_p.plot(f_plot, ph_zero, label="Zero-padded input", **style["Zero-padded input"])
        ax_p.plot(f_plot, ph_full, label="Target", **style["Target"])
        ax_p.set_ylabel("Phase")
        ax_p.grid(True, alpha=0.3)

        if i == 0:
            if title is None:
                title = f"FFT band | idx={index} | input_len={input_len} | {fmin:.2f}-{fmax:.2f} THz"
            ax_t.set_title(title)
            ax_p.set_title("")
            ax_t.legend(loc="lower left")
            ax_p.legend(loc="lower left")

    axes[-1, 0].set_xlabel("Frequency (THz)")
    axes[-1, 1].set_xlabel("Frequency (THz)")
    for i in range(nch):
        axes[i, 0].set_xlim(fmin, fmax)
        axes[i, 1].set_xlim(fmin, fmax)

    fig.tight_layout()

    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        fig.savefig(save_path, dpi=150)

    if show:
        plt.show()
        return None
    return fig, axes


def plot_dataset_acf_pacf(
    ds: EMDataset,
    dataset_name: str,
    index: int = 0,
    max_lag: int = 50,
    save_dir: Optional[str] = None,
) -> None:
    """
    For a generic EMDataset sample (shape [C, T] or [T]), plot ACF/PACF for each channel.
    """
    sample = ds[int(index)]
    x = _to_numpy(sample)
    if x.ndim == 1:
        x = x[None, :]
    C, T = x.shape
    max_lag = int(max_lag)
    max_lag = max(1, min(max_lag, T - 1))

    lags = np.arange(max_lag + 1, dtype=np.int32)
    fig, axes = plt.subplots(
        C,
        2,
        figsize=(8, max(3, C * 2.5)),
        constrained_layout=True,
        sharex="col",
    )
    if C == 1:
        axes = np.expand_dims(axes, axis=0)

    for c in range(C):
        y = x[c]
        acf_vals = _acf(y, max_lag=max_lag)
        pacf_vals = _pacf_yw(y, max_lag=max_lag)

        ax_acf = axes[c, 0]
        ax_pacf = axes[c, 1]

        ax_acf.stem(lags, acf_vals, basefmt="k-")
        ax_acf.set_ylabel(f"ch{c}")
        ax_acf.grid(True, alpha=0.3)
        if c == C - 1:
            ax_acf.set_xlabel("Lag")
        if c == 0:
            ax_acf.set_title(f"{dataset_name} ACF")

        ax_pacf.stem(lags, pacf_vals, basefmt="k-")
        ax_pacf.grid(True, alpha=0.3)
        if c == C - 1:
            ax_pacf.set_xlabel("Lag")
        if c == 0:
            ax_pacf.set_title(f"{dataset_name} PACF")

    if save_dir is not None:
        os.makedirs(save_dir, exist_ok=True)
        out_path = os.path.join(
            save_dir, f"{dataset_name.lower()}_acf_pacf_idx{int(index)}.png"
        )
        fig.savefig(out_path, dpi=200)
        plt.close(fig)
    else:
        plt.show()


def main():
    ap = argparse.ArgumentParser(description="Plot dataset samples / FFT and diagnose raw signal stationarity.")
    ap.add_argument("--dataset", type=str, default="New_Dielectric", choices=["New_Dielectric", "Dielectric", "Freeform", "All"])
    ap.add_argument("--mode", type=str, default="train", choices=["train", "test"])
    ap.add_argument("--index", type=int, default=100, help="Index to plot (single sample).")
    ap.add_argument("--no_plots", action="store_true", default=False, help="Skip plotting; diagnostics only.")
    ap.add_argument("--ts_diag", action="store_true", default=False, help="Print raw time-series diagnostics.")
    ap.add_argument("--ts_samples", type=int, default=10, help="How many random samples for diagnostics.")
    ap.add_argument("--ts_seed", type=int, default=0)
    ap.add_argument("--ts_window", type=int, default=100)
    ap.add_argument("--ts_max_lag", type=int, default=50)
    ap.add_argument("--ts_segments", type=str, default="all", choices=["full", "input", "target", "all"])
    ap.add_argument("--sim_diag", action="store_true", default=False,
                    help="Also print sample-to-sample similarity (time-domain + FFT magnitude), based on the same random samples.")
    ap.add_argument("--sim_max_len", type=int, default=1024, help="Downsample length cap for similarity computations.")
    ap.add_argument("--do_acf_pacf", action="store_true", default=True,
                    help="Also plot ACF/PACF for the selected index of each dataset.")
    args = ap.parse_args()

    configs = {
        "New_Dielectric": {
            "file_path": "../dataset/dataset.mat",
            "var_name": "train_data",
            "dataset": "New_Dielectric",
            "channels": None,
            "save_path": "./results/new_dielectric/new_dielectric_data.png",
            # optional fft
            "do_fft": False,
        },
        "Dielectric": {
            "file_path": "../dataset/Ex_data_average_final_set.mat",
            "var_name": "Ex_train_a",
            "dataset": "Dielectric",
            "channels": None,
            "save_path": "./results/dielectric/dielectric_data.png",
            "do_fft": True,
            "fft_save_path": "./results/dielectric/dielectric_fft.png",
            # FFT params
            "input_len": 300,
            "t_total_ps": 60.0,  # ps-level time window
            "freq_range_THz": (1.70, 1.85),
            "detrend": True,
            "apply_window": False,
            "y_div": 1000.0,
        },
        "Freeform": {
            "file_path": "../dataset/freeform_data.mat",
            "var_name": "train",
            "dataset": "Freeform",
            "channels": None,  # None = plot all channels
            "save_path": "./results/freeform/freeform_data.png",
            "do_fft": True,
            "fft_save_path": "./results/freeform/freeform_fft.png",
            # FFT params (fs-level time window; 600–1200nm -> 249.8–499.7 THz)
            "input_len": 500,
            "t_total_fs": 200.0,
            "freq_range_THz": (249.827, 499.654),
            "detrend": True,
            "apply_window": False,
            "y_div": 100.0,
        },
    }

    base_dir = os.path.dirname(os.path.abspath(__file__))
    rng = np.random.default_rng(int(args.ts_seed))

    selected = list(configs.keys()) if args.dataset == "All" else [args.dataset]

    for name in selected:
        cfg = configs[name]
        file_path = os.path.abspath(os.path.join(base_dir, cfg["file_path"]))
        ds = EMDataset(file_path, cfg["var_name"], args.mode, dataset=cfg["dataset"])

        # diagnostics
        if args.ts_diag:
            n = int(max(1, min(args.ts_samples, len(ds))))
            idxs = rng.integers(low=0, high=len(ds), size=n).tolist()
            _dataset_ts_diagnostics(
                ds,
                dataset_name=cfg["dataset"],
                indices=idxs,
                window=int(args.ts_window),
                max_lag=int(args.ts_max_lag),
                input_len=cfg.get("input_len", None),
                segments=str(args.ts_segments),
                sim_diag=bool(args.sim_diag),
                sim_max_len=int(args.sim_max_len),
            )

        if args.no_plots:
            continue

        # 1) plot time-domain sample
        plot_dataset_sample(
            ds,
            index=int(args.index),
            channels=cfg["channels"],
            title=f"{cfg['dataset']} | {cfg['var_name']} | idx={int(args.index)}",
            save_path=cfg["save_path"],
            show=True,
        )

        # 1b) ACF/PACF for this dataset (optional)
        if args.do_acf_pacf:
            save_dir_acf = os.path.abspath(
                os.path.join(base_dir, "results", cfg["dataset"].lower(), "acf_pacf")
            )
            plot_dataset_acf_pacf(
                ds,
                dataset_name=cfg["dataset"],
                index=int(args.index),
                max_lag=int(args.ts_max_lag),
                save_dir=save_dir_acf,
            )

        # 2) plot FFT compare (optional)
        if cfg.get("do_fft", False):
            plot_fft_band_paper_style(
                ds,
                index=int(args.index),
                input_len=cfg.get("input_len", 300),
                t_total_ps=cfg.get("t_total_ps", None),
                t_total_fs=cfg.get("t_total_fs", None),
                freq_range_THz=cfg.get("freq_range_THz", (1.70, 1.85)),
                channels=cfg["channels"],
                title=f"{cfg['dataset']} FFT compare | idx={int(args.index)}",
                save_path=cfg.get("fft_save_path"),
                show=True,
                detrend=cfg.get("detrend", True),
                apply_window=cfg.get("apply_window", False),
                y_div=cfg.get("y_div", 1.0),
            )


if __name__ == "__main__":
    main()