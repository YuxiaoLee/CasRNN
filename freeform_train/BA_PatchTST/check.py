import os
import sys
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

import argparse
import numpy as np
import torch
import matplotlib.pyplot as plt
from torch.utils.data import DataLoader

from dataset_process.dataset_full_test_1 import EMDataset
from model import BA_PatchTST_CA, PatchTST_CA, BA_PatchTST, PatchTST


def _safe_load_state_dict(path: str):
    try:
        return torch.load(path, weights_only=True)
    except TypeError:
        return torch.load(path, map_location="cpu")


def _load_ckpt_flexible(m: torch.nn.Module, path: str):
    sd = _safe_load_state_dict(path)
    try:
        m.load_state_dict(sd, strict=True)
        return True
    except RuntimeError as e:
        print(f"[WARN] strict load failed for '{os.path.basename(path)}': {e}")
        # strict=False still errors on size mismatch. Filter out mismatched shapes.
        msd = m.state_dict()
        filtered = {}
        dropped_shape = 0
        dropped_missing = 0
        for k, v in sd.items():
            if k not in msd:
                dropped_missing += 1
                continue
            try:
                if tuple(msd[k].shape) != tuple(v.shape):
                    dropped_shape += 1
                    continue
            except Exception:
                dropped_shape += 1
                continue
            filtered[k] = v
        missing, unexpected = m.load_state_dict(filtered, strict=False)
        if dropped_shape or dropped_missing:
            print(f"[WARN]  dropped keys: shape_mismatch={dropped_shape}, not_in_model={dropped_missing}")
        if missing:
            print(f"[WARN]  missing keys after filter: {len(missing)}")
        if unexpected:
            print(f"[WARN]  unexpected keys after filter: {len(unexpected)}")
        print("[WARN]  Proceeding with partial load (results may be meaningless if architectures differ).")
        return False


def _get_revin_stats_from_model(m):
    # patch_embedding.mean/stdev shapes differ across implementations, normalize to [B,1,C]
    pe = getattr(m, "patch_embedding", None)
    if pe is None or getattr(pe, "mean", None) is None or getattr(pe, "stdev", None) is None:
        raise RuntimeError("Model does not expose patch_embedding.mean/stdev; cannot inspect RevIN.")
    mean = pe.mean
    stdev = pe.stdev
    # mean/stdev could be [B,C,1] (multi-channel) or [B,1] (single channel)
    if mean.ndim == 3:  # [B,C,1] -> [B,1,C]
        mean = mean.squeeze(-1).unsqueeze(1)
        stdev = stdev.squeeze(-1).unsqueeze(1)
    elif mean.ndim == 2:  # [B,1] -> [B,1,1]
        mean = mean.unsqueeze(-1)
        stdev = stdev.unsqueeze(-1)
    else:
        raise RuntimeError(f"Unexpected mean shape: {tuple(mean.shape)}")
    return mean, stdev


def _to_norm(x_raw: torch.Tensor, mean: torch.Tensor, stdev: torch.Tensor):
    return (x_raw - mean) / stdev


def _to_raw(x_norm: torch.Tensor, mean: torch.Tensor, stdev: torch.Tensor):
    return x_norm * stdev + mean


def _mse_mae(y_pred: torch.Tensor, y_true: torch.Tensor):
    """
    y_pred/y_true: [B, T, C]
    returns (mse_all, mae_all, mse_ch[C], mae_ch[C]) as python floats/lists
    """
    err = (y_pred - y_true)
    mse_ch = (err ** 2).mean(dim=(0, 1)).detach().cpu().tolist()
    mae_ch = err.abs().mean(dim=(0, 1)).detach().cpu().tolist()
    mse_all = float((err ** 2).mean().detach().cpu().item())
    mae_all = float(err.abs().mean().detach().cpu().item())
    return mse_all, mae_all, mse_ch, mae_ch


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
    # O(T*w) is fine here (T<=2000)
    rm = np.empty(T - w + 1, dtype=np.float64)
    rs = np.empty(T - w + 1, dtype=np.float64)
    for i in range(T - w + 1):
        seg = x[i:i + w]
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
    p = (spec.real ** 2 + spec.imag ** 2)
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
        # regression="c": level-stationarity; nlags="auto" chooses a lag truncation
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
    roll_mean_cv = float(np.std(rm) / (std + 1e-12))  # variation of mean relative to global std
    roll_std_cv = float(np.std(rs) / (std + 1e-12))   # variation of std relative to global std

    slope, drift_in_std, r2 = _linear_trend_metrics(x)
    acf = _acf(x, max_lag=max_lag)
    acf1 = float(acf[1]) if acf.shape[0] > 1 else 0.0
    acf10 = float(acf[min(10, max_lag)]) if acf.shape[0] > 10 else float(acf[-1])
    peak_ratio = _fft_peak_ratio(x)
    adf_p, kpss_p = _try_adf_kpss(x)

    # Heuristic "weak stationarity" indicator (mean/var stability + low drift)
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
        "trend_slope": float(slope),
        "trend_drift_in_std": float(drift_in_std),
        "trend_r2": float(r2),
        "acf1": acf1,
        "acf10": acf10,
        "fft_peak_ratio": peak_ratio,
        "adf_p": adf_p,
        "kpss_p": kpss_p,
        "heuristic_stationary": bool(heuristic_stationary),
        "test_stationary": test_stationary,
    }


def _build_stage_models(model_type: str, input_dim: int, patch_len: int, d_model: int, num_heads: int, ff_dim: int, num_layers: int,
                        use_freq: bool, freq_feature: str, device: str):
    windows = [(400, 200), (200, 200), (200, 200), (200, 200)]  # (seq_len, target_window)
    if model_type == "BA_PatchTST_CA":
        def build(seq_len, tw):
            return BA_PatchTST_CA.Patchtst(input_dim, patch_len, d_model, num_heads, ff_dim, num_layers, tw, seq_len,
                                           use_freq=use_freq, freq_feature=freq_feature).to(device)
        output_scale = "raw"  # BA_PatchTST_CA denorms at end
    elif model_type == "PatchTST_CA":
        def build(seq_len, tw):
            return PatchTST_CA.Patchtst(input_dim, patch_len, d_model, num_heads, ff_dim, num_layers, tw, seq_len).to(device)
        output_scale = "raw"  # PatchTST_CA denorms at end
    elif model_type == "BA_PatchTST":
        def build(seq_len, tw):
            return BA_PatchTST.Patchtst(input_dim, patch_len, d_model, num_heads, ff_dim, num_layers, tw, seq_len).to(device)
        output_scale = "raw"  # BA_PatchTST denorms at end
    else:
        def build(seq_len, tw):
            return PatchTST.Patchtst(input_dim, patch_len, d_model, num_heads, ff_dim, num_layers, tw, seq_len).to(device)
        output_scale = "raw"  # PatchTST.py denorms at end

    models = [build(seq_len, tw) for (seq_len, tw) in windows]
    for m in models:
        m.eval()
    return models, output_scale


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser(description="Inspect RevIN normalization through the 4-stage cascade.")
    ap.add_argument("--model_type", type=str, default="BA_PatchTST_CA",
                    choices=["PatchTST", "PatchTST_CA", "BA_PatchTST_CA", "BA_PatchTST"])
    ap.add_argument("--ckpt_dir", type=str, default="./models", help="Directory containing FF_model*.ckpt")
    ap.add_argument("--batch_size", type=int, default=64)
    ap.add_argument("--sample_idx", type=int, default=0)
    ap.add_argument("--no_show", action="store_true", default=False)
    ap.add_argument("--use_freq", action="store_true", default=False)
    ap.add_argument("--freq_feature", type=str, choices=["logmag", "mag"], default="logmag")
    ap.add_argument("--ts_diag", action="store_true", default=False,
                    help="Print simple time-series diagnostics (stationarity/ACF/FFT, optional ADF/KPSS if statsmodels installed).")
    ap.add_argument("--ts_what", type=str, default="input", choices=["input", "target", "output", "all"],
                    help="Which series to diagnose (raw & norm).")
    ap.add_argument("--ts_window", type=int, default=100, help="Rolling window length for mean/std stability.")
    ap.add_argument("--ts_max_lag", type=int, default=50, help="Max lag for ACF summary.")
    ap.add_argument("--ts_only", action="store_true", default=False,
                    help="Only diagnose RAW time series (no model forward / no ckpt loading).")
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    base_dir = os.path.dirname(os.path.abspath(__file__))
    mat_path = os.path.abspath(os.path.join(base_dir, "..", "..", "dataset", "freeform_data.mat"))

    # Load one sample
    ds = EMDataset(mat_path, "test", "test", transform=None, dataset="Freeform")
    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=True, num_workers=0)
    batch = next(iter(loader))  # [B, 3, T]
    sample_idx = int(max(0, min(args.sample_idx, batch.shape[0] - 1)))
    sample = batch[sample_idx:sample_idx + 1]  # [1, 3, T]
    x_hist = sample[:, :, 0:400].permute(0, 2, 1).contiguous().to(device)  # [1, 400, 3]
    targets = sample[:, :, 400:1200].permute(0, 2, 1).contiguous().to(device)  # [1, 800, 3]
    t1 = targets[:, 0:200, :]
    t2 = targets[:, 200:400, :]
    t3 = targets[:, 400:600, :]
    t4 = targets[:, 600:800, :]

    # If requested, diagnose raw signals only and exit.
    if args.ts_only:
        def _diag_tensor(tag: str, x_raw_t: torch.Tensor):
            raw_np = x_raw_t[0].detach().cpu().numpy()  # [T, C]
            print(f"[Raw TS] {tag}: window={args.ts_window}, max_lag={args.ts_max_lag}, T={raw_np.shape[0]}")
            for c in range(raw_np.shape[1]):
                s = _stationarity_summary(raw_np[:, c], window=args.ts_window, max_lag=args.ts_max_lag)
                adf = s.get("adf_p", None)
                kpss = s.get("kpss_p", None)
                test_hint = s.get("test_stationary", None)
                test_str = ""
                if test_hint is not None:
                    test_str = ", test=" + ("stationary" if test_hint else "nonstationary")
                print(
                    f"  - ch{c}: roll_mean_cv={s.get('roll_mean_cv'):.3g} roll_std_cv={s.get('roll_std_cv'):.3g} "
                    f"drift_std={s.get('trend_drift_in_std'):.3g} acf1={s.get('acf1'):.3g} fft_peak_ratio={s.get('fft_peak_ratio'):.3g} "
                    f"ADF_p={adf if adf is not None else 'NA'} KPSS_p={kpss if kpss is not None else 'NA'} "
                    f"-> heuristic={'stationary' if s.get('heuristic_stationary') else 'nonstationary'}{test_str}"
                )

        _diag_tensor("history x_hist (500)", x_hist.cpu())
        _diag_tensor("target stage1 t1 (250)", t1.cpu())
        _diag_tensor("target stage2 t2 (250)", t2.cpu())
        _diag_tensor("target stage3 t3 (500)", t3.cpu())
        _diag_tensor("target stage4 t4 (1000)", t4.cpu())
        return

    # Build + load models
    models, output_scale = _build_stage_models(
        args.model_type, input_dim=3, patch_len=25, d_model=256, num_heads=8, ff_dim=512, num_layers=4,
        use_freq=args.use_freq, freq_feature=args.freq_feature, device=device,
    )
    ckpt_paths = [os.path.join(args.ckpt_dir, f"FF_model{i}.ckpt") for i in (1, 2, 3, 4)]
    for m, p in zip(models, ckpt_paths):
        if os.path.exists(p):
            _load_ckpt_flexible(m, p)

    # Cascade forward (native scale)
    stage_inputs = []
    stage_targets = [t1, t2, t3, t4]

    in1 = x_hist
    out1 = models[0](in1)
    in2 = out1
    out2 = models[1](in2)
    out3 = models[2](out2)
    out4 = models[3](out3)

    stage_inputs = [in1, in2, out3, out4]
    stage_outputs = [out1, out2, out3, out4]

    out_dir = os.path.abspath(os.path.join(base_dir, "figs", "revin_stages"))
    os.makedirs(out_dir, exist_ok=True)
    print(f"[Info] output_scale={output_scale} (model outputs are in this scale)")

    for k in range(4):
        m = models[k]
        x_in = stage_inputs[k]
        y_model = stage_outputs[k]
        y_tgt_raw = stage_targets[k]

        mean, stdev = _get_revin_stats_from_model(m)  # [1,1,3]

        # Convert between raw/norm depending on model's native output scale
        if output_scale == "raw":
            x_raw = x_in
            x_norm = _to_norm(x_raw, mean, stdev)
            y_raw = y_model
            y_norm = _to_norm(y_raw, mean, stdev)
        else:  # output_scale == "norm"
            x_norm = x_in
            x_raw = _to_raw(x_norm, mean, stdev)
            y_norm = y_model
            y_raw = _to_raw(y_norm, mean, stdev)

        y_tgt_norm = _to_norm(y_tgt_raw, mean, stdev)

        # Print stats (per-channel)
        mb = x_raw.mean(dim=1).squeeze(0).detach().cpu().numpy()
        sb = x_raw.std(dim=1, unbiased=False).squeeze(0).detach().cpu().numpy()
        ma = x_norm.mean(dim=1).squeeze(0).detach().cpu().numpy()
        sa = x_norm.std(dim=1, unbiased=False).squeeze(0).detach().cpu().numpy()
        print(f"[Stage {k+1}] input raw mean={mb}, std={sb} | input norm mean={ma}, std={sa}")

        # Quantitative metrics (norm-space and raw-space)
        mse_n, mae_n, mse_n_ch, mae_n_ch = _mse_mae(y_norm, y_tgt_norm)
        mse_r, mae_r, mse_r_ch, mae_r_ch = _mse_mae(y_raw, y_tgt_raw)
        print(f"[Stage {k+1}] norm  MSE(all)={mse_n:.6g} MAE(all)={mae_n:.6g} | MSE(ch)={np.array(mse_n_ch)} MAE(ch)={np.array(mae_n_ch)}")
        print(f"[Stage {k+1}] raw   MSE(all)={mse_r:.6g} MAE(all)={mae_r:.6g} | MSE(ch)={np.array(mse_r_ch)} MAE(ch)={np.array(mae_r_ch)}")

        # Time-series diagnostics (stationarity-ish)
        if args.ts_diag:
            def _maybe_diag(tag: str, raw_t: torch.Tensor, norm_t: torch.Tensor):
                raw_np = raw_t[0].detach().cpu().numpy()   # [T, C]
                norm_np = norm_t[0].detach().cpu().numpy() # [T, C]
                print(f"[Stage {k+1}] TS diag on {tag}: window={args.ts_window}, max_lag={args.ts_max_lag}")
                for c in range(raw_np.shape[1]):
                    s_raw = _stationarity_summary(raw_np[:, c], window=args.ts_window, max_lag=args.ts_max_lag)
                    s_nrm = _stationarity_summary(norm_np[:, c], window=args.ts_window, max_lag=args.ts_max_lag)
                    adf = s_raw.get("adf_p", None)
                    kpss = s_raw.get("kpss_p", None)
                    test_hint = s_raw.get("test_stationary", None)
                    test_str = ""
                    if test_hint is not None:
                        test_str = ", test=" + ("stationary" if test_hint else "nonstationary")
                    print(
                        f"  - ch{c} raw: roll_mean_cv={s_raw.get('roll_mean_cv'):.3g} roll_std_cv={s_raw.get('roll_std_cv'):.3g} "
                        f"drift_std={s_raw.get('trend_drift_in_std'):.3g} acf1={s_raw.get('acf1'):.3g} fft_peak_ratio={s_raw.get('fft_peak_ratio'):.3g} "
                        f"ADF_p={adf if adf is not None else 'NA'} KPSS_p={kpss if kpss is not None else 'NA'} "
                        f"-> heuristic={'stationary' if s_raw.get('heuristic_stationary') else 'nonstationary'}"
                        f"{test_str}"
                    )
                    print(
                        f"    ch{c} norm: roll_mean_cv={s_nrm.get('roll_mean_cv'):.3g} roll_std_cv={s_nrm.get('roll_std_cv'):.3g} "
                        f"drift_std={s_nrm.get('trend_drift_in_std'):.3g} acf1={s_nrm.get('acf1'):.3g} fft_peak_ratio={s_nrm.get('fft_peak_ratio'):.3g} "
                        f"-> heuristic={'stationary' if s_nrm.get('heuristic_stationary') else 'nonstationary'}"
                    )

            if args.ts_what in ("input", "all"):
                _maybe_diag("input", x_raw, x_norm)
            if args.ts_what in ("target", "all"):
                _maybe_diag("target", y_tgt_raw, y_tgt_norm)
            if args.ts_what in ("output", "all"):
                _maybe_diag("output", y_raw, y_norm)

        # Plot: norm-space (what you asked) + raw-space
        fig, axes = plt.subplots(2, 3, figsize=(18, 6), sharex="row")
        for c in range(3):
            axes[0, c].plot(y_tgt_norm[0, :, c].detach().cpu().numpy(), label="target(norm)", linewidth=1.1)
            axes[0, c].plot(y_norm[0, :, c].detach().cpu().numpy(), label="pred(norm)", linewidth=1.1, alpha=0.9)
            axes[0, c].set_title(f"Stage {k+1} ch{c}: norm-space")
            axes[0, c].grid(True, alpha=0.3)
            if c == 0:
                axes[0, c].legend(loc="upper right")

            axes[1, c].plot(y_tgt_raw[0, :, c].detach().cpu().numpy(), label="target(raw)", linewidth=1.1)
            axes[1, c].plot(y_raw[0, :, c].detach().cpu().numpy(), label="pred(raw)", linewidth=1.1, alpha=0.9)
            axes[1, c].set_title(f"Stage {k+1} ch{c}: raw-space")
            axes[1, c].grid(True, alpha=0.3)
            if c == 0:
                axes[1, c].legend(loc="upper right")

        fig.tight_layout()
        fig_path = os.path.join(out_dir, f"stage{k+1}_{args.model_type}_s{sample_idx}.png")
        fig.savefig(fig_path, dpi=150)
        plt.close(fig)
        print("[Saved]", fig_path)

    if not args.no_show:
        print(f"[Done] Plots saved under: {out_dir}")


if __name__ == "__main__":
    main()
