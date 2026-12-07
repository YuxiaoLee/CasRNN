import os
import sys
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')))

import argparse
import random
import numpy as np
import torch
from torch import nn
from torchvision import transforms
from torch.utils.data import Dataset, DataLoader
import matplotlib.pyplot as plt
from scipy.io import loadmat

from dataset_process.dataset_full_test_1 import EMDataset
from model.Dual_patchtst import StagewiseTimeImgModel, PatchTST_Time_UseImgToken


device = "cuda" if torch.cuda.is_available() else "cpu"


def set_seed(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


# 与 utils/plot_freeform_results.load_structure_image 保持同一套结构形状逻辑
IMG_H, IMG_W = 64, 64


def _process_structure_array_batch(img_array: np.ndarray, n_samples: int, img_h: int = IMG_H, img_w: int = IMG_W) -> np.ndarray:
    """与 plot_freeform_results.load_structure_image 相同逻辑，整批得到 [N, 1, H, W]。"""
    img = np.asarray(img_array, dtype=np.float32)
    if img.ndim == 3 and img.shape[2] in (50000, 10000) and img.shape[0] not in (50000, 10000):
        img = np.transpose(img, (2, 0, 1))
    if img.ndim == 4:
        if img.shape[0] == img.shape[1]:
            n = img.shape[0]
            img = img[np.arange(n), np.arange(n), :, :].copy()
        elif img.shape[0] == 1 and img.shape[1] == n_samples:
            img = img[0, :, :, :]
        elif img.shape[0] == n_samples and img.shape[1] == 1:
            img = img[:, 0, :, :]
        elif img.shape[0] == n_samples and img.shape[3] >= 1:
            img = img[:, :, :, 0]
        else:
            raise ValueError(f"Unexpected 4D img shape: {img.shape} (n_samples={n_samples})")
    if img.ndim == 3:
        if img.shape[1] == img_h and img.shape[2] == img_w:
            pass
        elif img.shape[0] == img_h and img.shape[1] == img_w:
            raise ValueError("(H, W, C) single-image format not supported for batch; need (N, H, W).")
        elif img.shape[0] > 16 and img.shape[0] != 3:
            pass
        else:
            pass
    elif img.ndim == 2:
        if img.shape == (img_h, img_w):
            raise ValueError("Single (64,64) image not supported for batch.")
        if img.shape[1] == img_h * img_w:
            img = img.reshape(-1, img_h, img_w)
        elif img.shape[0] == img_h * img_w:
            img = np.transpose(img, (1, 0))
            img = img.reshape(-1, img_h, img_w)
        else:
            raise ValueError(f"Unexpected 2D img shape: {img.shape}")
    else:
        raise ValueError(f"Unexpected img ndim: {img.ndim} shape {img.shape}")
    if img.shape[0] != n_samples:
        raise ValueError(f"Processed img shape[0]={img.shape[0]} != n_samples={n_samples}")
    return img[:, None, :, :]


class TimeImgWrapper(Dataset):
    """
    Wrap EMDataset (time only) with images from .mat.
    Returns (ori_data, img). 结构形状逻辑与 utils/plot_freeform_results.load_structure_image 一致。
    """

    def __init__(self, time_dataset: Dataset, img_array: np.ndarray, img_norm: str = "minmax"):
        super().__init__()
        self.time_ds = time_dataset
        n_samples = len(time_dataset)
        img = _process_structure_array_batch(img_array, n_samples)

        if img_norm == "minmax":
            # per-sample minmax over all pixels
            flat = img.reshape(img.shape[0], -1)  # [N, H*W or C*H*W]
            mn = flat.min(axis=1, keepdims=True)  # [N,1]
            mx = flat.max(axis=1, keepdims=True)
            denom = (mx - mn)
            denom[denom < 1e-6] = 1.0
            mn = mn.reshape(-1, 1, 1, 1)
            denom = denom.reshape(-1, 1, 1, 1)
            img = (img - mn) / denom
        elif img_norm == "none":
            pass
        else:
            raise ValueError("img_norm must be 'none' or 'minmax'")

        self.img = torch.from_numpy(img)  # [N,1,H,W] (or [N,C,H,W])

        if len(self.time_ds) != self.img.shape[0]:
            raise ValueError(f"Length mismatch: time_ds={len(self.time_ds)} vs img={self.img.shape[0]}")

    def __len__(self):
        return len(self.time_ds)

    def __getitem__(self, idx):
        return self.time_ds[idx], self.img[idx]


def build_full_sequences(input_seq: np.ndarray, pred: np.ndarray, target: np.ndarray):
    input_seq = np.asarray(input_seq, dtype=np.float32)
    pred = np.asarray(pred, dtype=np.float32)
    target = np.asarray(target, dtype=np.float32)
    if input_seq.ndim != 2 or pred.ndim != 2 or target.ndim != 2:
        raise ValueError(
            f"Expected [T, C] arrays, got input={input_seq.shape}, pred={pred.shape}, target={target.shape}"
        )
    if input_seq.shape[1] != target.shape[1] or pred.shape[1] != target.shape[1]:
        raise ValueError(
            f"Channel mismatch: input={input_seq.shape}, pred={pred.shape}, target={target.shape}"
        )

    target_len = target.shape[0]
    pred_len = pred.shape[0]
    if pred_len < target_len:
        pred_pad = np.zeros((target_len - pred_len, target.shape[1]), dtype=np.float32)
        pred_aligned = np.concatenate([pred, pred_pad], axis=0)
    else:
        pred_aligned = pred[:target_len]

    zero_pad = np.zeros_like(target, dtype=np.float32)
    full_target = np.concatenate([input_seq, target], axis=0)
    full_pred = np.concatenate([input_seq, pred_aligned], axis=0)
    full_zero = np.concatenate([input_seq, zero_pad], axis=0)
    return full_target, full_pred, full_zero


def plot_time_and_save(
    input_seq,
    pred,
    target,
    save_path: str,
    title: str = "Prediction vs Target",
):
    input_seq = np.asarray(input_seq)
    pred = np.asarray(pred)
    target = np.asarray(target)
    T_out, C = pred.shape
    fig, axes = plt.subplots(C, 1, figsize=(12, 3.2 * C), sharex=True, squeeze=False)
    x_in = np.arange(input_seq.shape[0])
    x_tg = np.arange(input_seq.shape[0], input_seq.shape[0] + T_out)
    ch_labels = ["Sxx", "Sxy", "Syy"]
    for c in range(C):
        ax_time = axes[c, 0]
        # 只画预测区间的 Target / Pred，不再显示 Input 曲线
        ax_time.plot(x_tg, target[:, c], label="Target", color="tab:blue", linewidth=1.2)
        ax_time.plot(x_tg, pred[:, c], label="Pred", color="tab:orange", linewidth=1.2, alpha=0.9)
        label = ch_labels[c] if c < len(ch_labels) else f"ch{c}"
        ax_time.set_ylabel(label)
        ax_time.grid(True, alpha=0.3)
        if c == 0:
            ax_time.set_title(f"{title} | Time")
        if c == C - 1:
            ax_time.set_xlabel("time")
        if c == 0:
            ax_time.legend(loc="upper right")
    fig.tight_layout()
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    fig.savefig(save_path, dpi=150)
    plt.close(fig)


def read_time_data(filename, max_time_fs=None):
    time, values = [], []
    with open(filename, "r", encoding="utf-8") as f:
        for line in f:
            if line.startswith("#") or line.strip() == "" or "Parameters" in line:
                continue
            parts = line.strip().split()
            if len(parts) < 2:
                continue
            try:
                t = float(parts[0])
                v = float(parts[1])
            except ValueError:
                continue
            if max_time_fs is None or t <= max_time_fs:
                time.append(t)
                values.append(v)
    return np.array(time, dtype=np.float64), np.array(values, dtype=np.float64)


def load_ref_fft_from_time_file(path, target_len: int, total_time_fs: float, detrend=True, apply_window=False) -> np.ndarray:
    t_fs, v = read_time_data(path, max_time_fs=total_time_fs)
    if v.size == 0:
        raise ValueError(f"No valid samples read from: {path}")

    if t_fs.size >= 2 and t_fs.size == v.size:
        order = np.argsort(t_fs)
        t_fs = t_fs[order]
        v = v[order]
        t_unique, idx = np.unique(t_fs, return_index=True)
        v_unique = v[idx]
        t_target = np.linspace(0.0, float(total_time_fs), int(target_len))
        r_time = np.interp(t_target, t_unique, v_unique).astype(np.float64)
    else:
        src = v if v.size > 0 else t_fs
        x_src = np.linspace(0.0, 1.0, len(src))
        x_tgt = np.linspace(0.0, 1.0, int(target_len))
        r_time = np.interp(x_tgt, x_src, np.asarray(src, dtype=np.float64))

    if detrend:
        r_time = r_time - np.mean(r_time)
    if apply_window:
        r_time = r_time * np.hanning(len(r_time))

    return np.fft.rfft(r_time)


def plot_sparam_multi_and_save(
    signals_y,
    ref_fft,
    save_path,
    dt_s,
    freq_band_THz=None,
    title: str = "S-parameter",
    normalize_transmission: bool = False,
    unwrap_phase: bool = True,
    detrend_linear_phase: bool = False,
    phase_wrap: bool = True,
):
    if not signals_y:
        raise ValueError("signals_y must be non-empty")
    if dt_s is None or float(dt_s) <= 0:
        raise ValueError(f"dt_s must be positive, got {dt_s}")

    ref_fft = np.asarray(ref_fft)
    if ref_fft.ndim != 1:
        raise ValueError(f"ref_fft must be 1D [F], got {ref_fft.shape}")

    labels, ys = [], []
    for lab, y in signals_y:
        labels.append(str(lab))
        ys.append(np.asarray(y, dtype=np.float64))

    T, C = ys[0].shape
    for y in ys[1:]:
        if y.shape != (T, C):
            raise ValueError(f"All signals must share shape {(T, C)}, got {y.shape}")

    f_expected = T // 2 + 1
    if ref_fft.shape[0] != f_expected:
        raise ValueError(f"ref_fft length mismatch: {ref_fft.shape[0]} vs expected {f_expected}")

    eps = 1e-12
    r_safe = ref_fft.astype(np.complex128).copy()
    r_safe[np.abs(r_safe) < eps] = eps + 0j

    freq_thz = np.fft.rfftfreq(T, d=float(dt_s)) / 1e12
    if freq_band_THz is not None:
        f0, f1 = float(freq_band_THz[0]), float(freq_band_THz[1])
        fmin, fmax = (f0, f1) if f0 <= f1 else (f1, f0)
        idx = np.where((freq_thz >= fmin) & (freq_thz <= fmax))[0]
        if idx.size == 0:
            raise ValueError(f"No frequency bins in band [{fmin:.3f}, {fmax:.3f}] THz")
    else:
        idx = np.arange(freq_thz.shape[0])
    f_plot = freq_thz[idx].astype(np.float64)

    s_list = []
    for y in ys:
        y0 = y - np.mean(y, axis=0, keepdims=True)
        y_fft = np.fft.rfft(y0, axis=0)
        s_list.append(y_fft / r_safe[:, None])

    trans_list = [np.abs(s)[idx, :] for s in s_list]
    phase_list = [np.angle(s)[idx, :] for s in s_list]

    if unwrap_phase:
        phase_list = [np.unwrap(p, axis=0) for p in phase_list]
    if detrend_linear_phase and f_plot.size >= 3:
        f_hz = f_plot * 1e12
        for i in range(len(phase_list)):
            for c in range(C):
                p = phase_list[i][:, c]
                a, b = np.polyfit(f_hz, p, deg=1)
                phase_list[i][:, c] = p - (a * f_hz + b)
    if phase_wrap:
        phase_list = [np.angle(np.exp(1j * p)) for p in phase_list]

    if normalize_transmission:
        ref_idx = labels.index("input + target_tail") if "input + target_tail" in labels else 0
        denom = np.max(trans_list[ref_idx], axis=0, keepdims=True) + eps
        trans_list = [t / denom for t in trans_list]

    fig, axes = plt.subplots(C, 2, figsize=(14, 3 * C), sharex="col")
    if C == 1:
        axes = np.asarray([axes])

    style = {
        "input + zero_padding": dict(color="#b6b600", linestyle="--", linewidth=3.0, alpha=0.9),
        "input + pred_tail": dict(color="k", linestyle="--", linewidth=3.0, alpha=0.9),
        "input + target_tail": dict(color="tab:blue", linestyle="--", linewidth=3.0, alpha=0.9),
    }
    fallback_colors = [f"C{i}" for i in range(len(labels))]

    for c in range(C):
        ax_t = axes[c, 0]
        ax_p = axes[c, 1]
        for i, lab in enumerate(labels):
            kw = dict(color=fallback_colors[i], linestyle="--", linewidth=2.0, alpha=0.9)
            kw.update(style.get(lab, {}))
            ax_t.plot(f_plot, trans_list[i][:, c], label=lab, **kw)
            ax_p.plot(f_plot, phase_list[i][:, c], label=lab, **kw)

        ax_t.set_ylabel(f"ch{c}\nTransmission |S|")
        ax_p.set_ylabel(f"ch{c}\nPhase (rad)")
        ax_t.grid(True, alpha=0.3)
        ax_p.grid(True, alpha=0.3)

        if c == 0:
            ax_t.set_title(title + " | Transmission")
            ax_p.set_title(title + " | Phase")
            ax_t.legend(loc="lower left")
            ax_p.legend(loc="lower left")
        if c == C - 1:
            ax_t.set_xlabel("Frequency (THz)")
            ax_p.set_xlabel("Frequency (THz)")

    if freq_band_THz is not None:
        for c in range(C):
            axes[c, 0].set_xlim(np.min(f_plot), np.max(f_plot))
            axes[c, 1].set_xlim(np.min(f_plot), np.max(f_plot))

    fig.tight_layout()
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    fig.savefig(save_path, dpi=150)
    plt.close(fig)


def plot_time_and_sparam_combined(
    input_seq,
    pred,
    target,
    full_zero,
    full_pred,
    full_target,
    ref_fft,
    save_path,
    dt_s,
    freq_band_THz=None,
    title: str = "Time + S-parameter",
    normalize_transmission: bool = False,
    unwrap_phase: bool = True,
    detrend_linear_phase: bool = False,
    phase_wrap: bool = True,
):
    """
    将时间域 (Target/Pred) 和 S 参数 (Transmission + Phase) 画在一个图里:
      - 行: 通道 (Sxx, Sxy, Syy)
      - 列: [Time, Transmission |S|, Phase]
    """
    input_seq = np.asarray(input_seq)
    pred = np.asarray(pred)
    target = np.asarray(target)
    full_zero = np.asarray(full_zero)
    full_pred = np.asarray(full_pred)
    full_target = np.asarray(full_target)

    T_out, C = pred.shape
    ch_labels = ["Sxx", "Sxy", "Syy"]

    # ---- 时间轴 ----
    x_in = np.arange(input_seq.shape[0])
    x_tg = np.arange(input_seq.shape[0], input_seq.shape[0] + T_out)

    # ---- 频域准备 (基本与 plot_sparam_multi_and_save 相同) ----
    signals_y = [
        ("input + zero_padding", full_zero),
        ("input + pred_tail", full_pred),
        ("input + target_tail", full_target),
    ]
    labels, ys = [], []
    for lab, y in signals_y:
        labels.append(str(lab))
        ys.append(np.asarray(y, dtype=np.float64))

    T, C2 = ys[0].shape
    if C2 != C:
        raise ValueError(f"Channel mismatch between time/out ({C}) and S-param ({C2})")
    for y in ys[1:]:
        if y.shape != (T, C2):
            raise ValueError(f"All S-param signals must share shape {(T, C2)}, got {y.shape}")

    ref_fft = np.asarray(ref_fft)
    f_expected = T // 2 + 1
    if ref_fft.shape[0] != f_expected:
        raise ValueError(f"ref_fft length mismatch: {ref_fft.shape[0]} vs expected {f_expected}")

    eps = 1e-12
    r_safe = ref_fft.astype(np.complex128).copy()
    r_safe[np.abs(r_safe) < eps] = eps + 0j

    freq_thz = np.fft.rfftfreq(T, d=float(dt_s)) / 1e12
    if freq_band_THz is not None:
        f0, f1 = float(freq_band_THz[0]), float(freq_band_THz[1])
        fmin, fmax = (f0, f1) if f0 <= f1 else (f1, f0)
        idx = np.where((freq_thz >= fmin) & (freq_thz <= fmax))[0]
        if idx.size == 0:
            raise ValueError(f"No frequency bins in band [{fmin:.3f}, {fmax:.3f}] THz")
    else:
        idx = np.arange(freq_thz.shape[0])
    f_plot = freq_thz[idx].astype(np.float64)

    s_list = []
    for y in ys:
        y0 = y - np.mean(y, axis=0, keepdims=True)
        y_fft = np.fft.rfft(y0, axis=0)
        s_list.append(y_fft / r_safe[:, None])

    trans_list = [np.abs(s)[idx, :] for s in s_list]
    phase_list = [np.angle(s)[idx, :] for s in s_list]

    if unwrap_phase:
        phase_list = [np.unwrap(p, axis=0) for p in phase_list]
    if detrend_linear_phase and f_plot.size >= 3:
        f_hz = f_plot * 1e12
        for i in range(len(phase_list)):
            for c in range(C):
                p = phase_list[i][:, c]
                a, b = np.polyfit(f_hz, p, deg=1)
                phase_list[i][:, c] = p - (a * f_hz + b)
    if phase_wrap:
        phase_list = [np.angle(np.exp(1j * p)) for p in phase_list]

    if normalize_transmission:
        ref_idx = labels.index("input + target_tail") if "input + target_tail" in labels else 0
        denom = np.max(trans_list[ref_idx], axis=0, keepdims=True) + eps
        trans_list = [t / denom for t in trans_list]

    # ---- 画图: C x 3 (Time / |S| / Phase) ----
    fig, axes = plt.subplots(C, 3, figsize=(18, 3.2 * C), sharex="col")
    if C == 1:
        axes = np.asarray([axes])

    style = {
        "input + zero_padding": dict(color="#b6b600", linestyle="--", linewidth=2.5, alpha=0.9),
        "input + pred_tail": dict(color="k", linestyle="--", linewidth=2.5, alpha=0.9),
        "input + target_tail": dict(color="tab:blue", linestyle="--", linewidth=2.5, alpha=0.9),
    }
    fallback_colors = [f"C{i}" for i in range(len(labels))]

    for c in range(C):
        label_ch = ch_labels[c] if c < len(ch_labels) else f"ch{c}"

        # (1) Time: only Target & Pred
        ax_time = axes[c, 0]
        ax_time.plot(x_tg, target[:, c], label="Target", color="tab:blue", linewidth=1.4)
        ax_time.plot(x_tg, pred[:, c], label="Pred", color="tab:orange", linewidth=1.4, alpha=0.9)
        ax_time.set_ylabel(label_ch)
        ax_time.grid(True, alpha=0.3)
        if c == 0:
            ax_time.set_title(f"{title} | Time")
            ax_time.legend(loc="upper right")
        if c == C - 1:
            ax_time.set_xlabel("time")

        # (2) Transmission |S|
        ax_t = axes[c, 1]
        for i, lab in enumerate(labels):
            kw = dict(color=fallback_colors[i], linestyle="--", linewidth=2.0, alpha=0.9)
            kw.update(style.get(lab, {}))
            ax_t.plot(f_plot, trans_list[i][:, c], label=lab, **kw)
        ax_t.set_ylabel(f"{label_ch}\nTransmission |S|")
        ax_t.grid(True, alpha=0.3)
        if c == 0:
            ax_t.set_title("S-parameter |S|")
            ax_t.legend(loc="lower left")
        if c == C - 1:
            ax_t.set_xlabel("Frequency (THz)")

        # (3) Phase
        ax_p = axes[c, 2]
        for i, lab in enumerate(labels):
            kw = dict(color=fallback_colors[i], linestyle="--", linewidth=2.0, alpha=0.9)
            kw.update(style.get(lab, {}))
            ax_p.plot(f_plot, phase_list[i][:, c], label=lab, **kw)
        ax_p.set_ylabel(f"{label_ch}\nPhase (rad)")
        ax_p.grid(True, alpha=0.3)
        if c == 0:
            ax_p.set_title("S-parameter Phase")
            ax_p.legend(loc="lower left")
        if c == C - 1:
            ax_p.set_xlabel("Frequency (THz)")

    if freq_band_THz is not None:
        for c in range(C):
            axes[c, 1].set_xlim(np.min(f_plot), np.max(f_plot))
            axes[c, 2].set_xlim(np.min(f_plot), np.max(f_plot))

    fig.tight_layout()
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    fig.savefig(save_path, dpi=150)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description="Time+Image dual-branch Freeform Test + Visualization")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--batch_size", type=int, default=128)
    parser.add_argument("--num_workers", type=int, default=0)
    parser.add_argument("--pin_memory", action="store_true")
    parser.add_argument("--no_pin_memory", dest="pin_memory", action="store_false")
    parser.set_defaults(pin_memory=None)

    # data
    parser.add_argument("--mat_path", type=str, default="../../dataset/freeform_data.mat")
    parser.add_argument("--split", type=str, choices=["train", "test"], default="test")
    parser.add_argument("--img_norm", type=str, choices=["none", "minmax"], default="minmax")

    # model hyperparams (should match train.py)
    parser.add_argument("--input_dim", type=int, default=3, 
    help="input dimension of the time series, if input_dim=1, the time series is 1D, if input_dim=3, the time series is 3D")
    parser.add_argument("--channel_prediction", type=int, default=0, choices=[0, 1, 2, 3],
                        help="0: all channels; 1/2/3: evaluate/plot only that channel (1-indexed).")
    parser.add_argument("--patch_len", type=int, default=24)
    parser.add_argument("--stride", type=int, default=12)
    parser.add_argument("--d_model", type=int, default=256)
    parser.add_argument("--num_heads", type=int, default=8)
    parser.add_argument("--film_num_heads", type=int, default=20, help="FiLM heads; default=num_heads")
    parser.add_argument("--ff_dim", type=int, default=1024)
    parser.add_argument("--time_layers", type=int, default=2)
    parser.add_argument("--fuse_layers", type=int, default=2)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--head_dropout", type=float, default=0.1)

    # loss config (for reporting)
    parser.add_argument("--freeform_loss", type=str, choices=["concat", "segment"], default="concat")
    parser.add_argument("--seg_w", type=float, nargs=4, default=[1.0, 1.0, 1.0, 1.0])

    # weights / output
    parser.add_argument("--weights_dir", type=str, default="./models_time_img")
    parser.add_argument("--sample_index", type=int, default=20)
    parser.add_argument("--save_path", type=str, default="./figs/sample_pred_time_img.png")
    parser.add_argument("--dt_ps", type=float, default=1e-4, help="Sampling interval in ps for FFT->THz conversion. 0.1 fs = 1e-4 ps.")
    parser.add_argument("--fft_min_thz", type=float, default=250.0)
    parser.add_argument("--fft_max_thz", type=float, default=500.0)
    parser.add_argument("--substrate_time_file", type=str, default="../../dataset/substrate_time.txt")
  

    args = parser.parse_args()
    set_seed(args.seed)

    pin_memory = torch.cuda.is_available() if args.pin_memory is None else args.pin_memory
    persistent_workers = args.num_workers > 0

    # ---- load images from mat ----
    base_dir = os.path.dirname(os.path.abspath(__file__))
    mat_path = os.path.abspath(os.path.join(base_dir, args.mat_path))
    m = loadmat(mat_path)
    if "img_train" not in m or "img_test" not in m:
        raise RuntimeError("freeform_data.mat missing img_train/img_test. Please regenerate dataset with images saved.")
    img_arr = np.asarray(m["img_train"] if args.split == "train" else m["img_test"])
    # 若 .mat 存成 (H, W, N)，转为 (N, H, W)
    if img_arr.ndim == 3 and img_arr.shape[2] in (50000, 10000) and img_arr.shape[0] not in (50000, 10000):
        img_arr = np.transpose(img_arr, (2, 0, 1))

    # ---- time dataset (EMDataset) ----
    DATASET = "Freeform"
    var_key = args.split
    time_ds = EMDataset(mat_path, var_key, args.split, transform=transforms.ToTensor(), dataset=DATASET)
    if img_arr.shape[0] != len(time_ds):
        raise ValueError(
            f"Image/split size mismatch: img shape[0]={img_arr.shape[0]} vs time len={len(time_ds)}. "
            "Ensure .mat stores images as (N, H, W) with N matching train/test size."
        )
    full_ds = TimeImgWrapper(time_ds, img_arr, img_norm=args.img_norm)

    dataloader = DataLoader(
        full_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=pin_memory,
        persistent_workers=persistent_workers,
    )

    # ---- build per-stage img encoder (4 independent CNNs) + 4 stages ----
    shared = StagewiseTimeImgModel(d_model=args.d_model).to(device)

    windows = [(400, 200), (200, 200), (200, 200), (200, 200)]

    def build_stage(seq_len, tw):
        return PatchTST_Time_UseImgToken(
            input_dim=args.input_dim,
            seq_len=seq_len,
            target_window=tw,
            patch_size=args.patch_len,
            stride=args.stride if args.stride > 0 else (args.patch_len // 2),
            d_model=args.d_model,
            num_heads=args.num_heads,
            film_num_heads=args.film_num_heads,
            ff_dim=args.ff_dim,
            time_layers=args.time_layers,
            fuse_layers=args.fuse_layers,
            dropout=args.dropout,
            head_dropout=args.head_dropout,
        ).to(device)

    model1, model2, model3, model4 = [build_stage(s, t) for (s, t) in windows]

    # ---- load weights (same filenames as train.py) ----
    for k in range(1, 5):
        path = os.path.join(args.weights_dir, f"stage_img_encoder{k}.ckpt")
        try:
            ckpt = torch.load(path, map_location=device, weights_only=True)
        except TypeError:
            ckpt = torch.load(path, map_location=device)
        shared.get_encoder_module(k).load_state_dict(ckpt, strict=False)
    sd1 = torch.load(os.path.join(args.weights_dir, "stage1.ckpt"), map_location=device)
    sd2 = torch.load(os.path.join(args.weights_dir, "stage2.ckpt"), map_location=device)
    sd3 = torch.load(os.path.join(args.weights_dir, "stage3.ckpt"), map_location=device)
    sd4 = torch.load(os.path.join(args.weights_dir, "stage4.ckpt"), map_location=device)
    model1.load_state_dict(sd1, strict=False)
    model2.load_state_dict(sd2, strict=False)
    model3.load_state_dict(sd3, strict=False)
    model4.load_state_dict(sd4, strict=False)

    for e in shared.img_encoders:
        e.eval()
    model1.eval()
    model2.eval()
    model3.eval()
    model4.eval()

    criterion = nn.MSELoss()

    ch_pred = getattr(args, "channel_prediction", 0)

    def _pred_tgt(pred, tgt):
        if ch_pred == 0:
            return pred, tgt
        return pred[:, :, ch_pred - 1 : ch_pred], tgt[:, :, ch_pred - 1 : ch_pred]

    print(f"[Channel] predict={'all' if ch_pred == 0 else f'ch{ch_pred}'}")

    # ---- pick one sample ----
    with torch.no_grad():
        dataset_len = len(full_ds)
        clamped_idx = int(np.clip(args.sample_index, 0, dataset_len - 1))
        target_batch_idx = clamped_idx // args.batch_size
        inbatch_idx = clamped_idx % args.batch_size
        print(f"[DATA] split='{args.split}', sample idx={clamped_idx} (batch {target_batch_idx}, pos {inbatch_idx})")

        batch = None
        for bi, (ori_data, img) in enumerate(dataloader):
            if bi == target_batch_idx:
                batch = (ori_data, img)
                break
        if batch is None:
            raise RuntimeError(f"Failed to fetch batch {target_batch_idx} from dataloader.")

        ori_data, img = batch
        print(f"[DATA] batch ori_data shape: {ori_data.shape}, img shape: {img.shape}")

        ori_data = ori_data[inbatch_idx : inbatch_idx + 1]  # [1, C, T_full]
        img = img[inbatch_idx : inbatch_idx + 1]            # [1, 1, H, W]

        # Slices consistent with train.py: input [0:400], target [400:1200] (800 pts, 4×200)
        data = ori_data[:, :, 0:400].permute(0, 2, 1).to(device)        # [1, 400, C]
        targets = ori_data[:, :, 400:1200].permute(0, 2, 1).to(device)   # [1, 800, C]
        if ch_pred != 0:
            data = data[:, :, ch_pred - 1 : ch_pred]
            targets = targets[:, :, ch_pred - 1 : ch_pred]

        img = img.to(device)
        img_tok1, img_tok2, img_tok3, img_tok4 = (shared.encode_img(img, k) for k in range(1, 5))

        out1 = model1(data, img_tok1)
        out2 = model2(out1, img_tok2)
        out3 = model3(out2, img_tok3)
        out4 = model4(out3, img_tok4)
        out = torch.cat((out1, out2, out3, out4), dim=1)  # [1, 800, C]

        t1 = targets[:, 0:200, :]
        t2 = targets[:, 200:400, :]
        t3 = targets[:, 400:600, :]
        t4 = targets[:, 600:800, :]
        o1, t1c = _pred_tgt(out1, t1)
        o2, t2c = _pred_tgt(out2, t2)
        o3, t3c = _pred_tgt(out3, t3)
        o4, t4c = _pred_tgt(out4, t4)
        out_c, tgt_c = _pred_tgt(out, targets)

        l1 = criterion(o1, t1c)
        l2 = criterion(o2, t2c)
        l3 = criterion(o3, t3c)
        l4 = criterion(o4, t4c)
        loss_concat = criterion(out_c, tgt_c)

        if args.freeform_loss == "concat":
            loss_used = loss_concat
        else:
            w1, w2, w3, w4 = (float(x) for x in args.seg_w)
            wsum = (w1 + w2 + w3 + w4) if (w1 + w2 + w3 + w4) != 0 else 1.0
            loss_used = (w1 * l1 + w2 * l2 + w3 * l3 + w4 * l4) / wsum

        print(
            f"[LOSS] used={loss_used.item():.4f} | concat={loss_concat.item():.4f} "
            f"(L1={l1.item():.4f} L2={l2.item():.4f} L3={l3.item():.4f} L4={l4.item():.4f})"
        )

        inp_np = data[0].detach().cpu().numpy()     # [400, C]
        pred_np = out_c[0].detach().cpu().numpy()   # [800, C] or [800, 1] when ch_pred != 0
        tgt_np = tgt_c[0].detach().cpu().numpy()    # [800, C] or [800, 1] when ch_pred != 0

        full_target_np, full_pred_np, full_zero_np = build_full_sequences(inp_np, pred_np, tgt_np)
        title = f"Freeform Time+Img dual-branch | split={args.split} | sample#{clamped_idx}"
        # 单独的时间域图（保留原有行为）
        plot_time_and_save(
            inp_np,
            pred_np,
            tgt_np,
            args.save_path,
            title=title,
        )
        print(f"Saved time-domain figure: {args.save_path}")

        dt_s = float(args.dt_ps) * 1e-12
        total_time_fs = float(args.dt_ps) * 1e3 * max(full_target_np.shape[0] - 1, 1)
        ref_path = os.path.abspath(os.path.join(base_dir, args.substrate_time_file))
        ref_fft = load_ref_fft_from_time_file(
            ref_path,
            target_len=full_target_np.shape[0],
            total_time_fs=total_time_fs,
            detrend=True,
            apply_window=False,
        )
        print(
            f"[S-param] N={full_target_np.shape[0]}, dt={dt_s * 1e15:.4f} fs, "
            f"band={args.fft_min_thz:.1f}-{args.fft_max_thz:.1f} THz"
        )

        # 时间 + 频域 合并为三列的图
        combined_path = os.path.splitext(args.save_path)[0] + "_sparam.png"
        plot_time_and_sparam_combined(
            input_seq=inp_np,
            pred=pred_np,
            target=tgt_np,
            full_zero=full_zero_np,
            full_pred=full_pred_np,
            full_target=full_target_np,
            ref_fft=ref_fft,
            save_path=combined_path,
            dt_s=dt_s,
            freq_band_THz=(args.fft_min_thz, args.fft_max_thz),
            title=title + f" | N={full_target_np.shape[0]}",
            normalize_transmission=False,
            unwrap_phase=True,
            detrend_linear_phase=False,
            phase_wrap=True,
        )
        print(f"Saved combined Time + S-parameter figure: {combined_path}")


if __name__ == "__main__":
    import multiprocessing as mp

    try:
        mp.set_start_method("spawn", force=True)
    except RuntimeError:
        pass
    main()

