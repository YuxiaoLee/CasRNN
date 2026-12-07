import os
import sys
import argparse
from typing import Optional

import numpy as np
import matplotlib.pyplot as plt
from scipy.io import loadmat

# 允许从项目根目录导入
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from dataset_process.dataset_full_test_1 import EMDataset  # type: ignore


def _to_numpy(x) -> np.ndarray:
    """安全地转成 numpy 数组."""
    try:
        import torch

        if isinstance(x, torch.Tensor):
            return x.detach().cpu().numpy()
    except Exception:
        pass
    return np.asarray(x)


def load_freeform_sample(
    index: int = 0,
    mode: str = "train",
) -> np.ndarray:
    """
    从 freeform 数据集中取出一个样本.

    返回形状为 [C, T] 的数组, C=3 通道.
    """
    base_dir = os.path.dirname(os.path.abspath(__file__))
    mat_path = os.path.abspath(os.path.join(base_dir, "..", "dataset", "freeform_data.mat"))

    var_name = "train" if mode == "train" else "test"
    ds = EMDataset(mat_path, var_name, mode, dataset="Freeform")
    if not (0 <= index < len(ds)):
        raise IndexError(f"index {index} out of range 0..{len(ds)-1}")

    sample = ds[index]  # [C, T]
    arr = _to_numpy(sample).astype(np.float64)
    # EMDataset 返回 [C, T]; 保持这一形状
    if arr.ndim == 2:
        return arr
    elif arr.ndim == 1:
        return arr[None, :]
    else:
        raise ValueError(f"Unexpected sample shape {arr.shape}, expected [C, T]")


def compute_acf(
    x: np.ndarray,
    max_lag: int,
) -> np.ndarray:
    """
    计算单通道序列的自相关函数 (ACF).

    返回形状为 [max_lag + 1] 的数组, acf[0] = 1.
    """
    x = np.asarray(x, dtype=np.float64)
    x = x - x.mean()
    n = x.shape[0]
    max_lag = int(max_lag)
    if max_lag >= n:
        max_lag = n - 1
    if max_lag < 0:
        raise ValueError("max_lag must be non-negative")

    var = np.dot(x, x) / n
    if var <= 0.0:
        return np.ones(max_lag + 1, dtype=np.float64)

    acf_full = np.correlate(x, x, mode="full")
    mid = acf_full.size // 2
    acf_vals = acf_full[mid : mid + max_lag + 1] / (var * n)
    return acf_vals


def compute_pacf_yw(
    x: np.ndarray,
    max_lag: int,
) -> np.ndarray:
    """
    使用 Yule-Walker / Levinson-Durbin 递推计算 PACF.

    返回形状为 [max_lag + 1] 的数组, pacf[0] = 1.
    """
    x = np.asarray(x, dtype=np.float64)
    n = x.shape[0]
    max_lag = int(max_lag)
    if max_lag >= n:
        max_lag = n - 1
    if max_lag < 0:
        raise ValueError("max_lag must be non-negative")

    acf = compute_acf(x, max_lag)
    pacf = np.empty_like(acf)
    pacf[0] = 1.0
    if max_lag == 0:
        return pacf

    # Levinson-Durbin 递推
    phi = np.zeros((max_lag + 1, max_lag + 1), dtype=np.float64)
    sigma = acf[0]

    phi[1, 1] = acf[1] / sigma
    sigma *= 1.0 - phi[1, 1] ** 2
    pacf[1] = phi[1, 1]

    for k in range(2, max_lag + 1):
        num = acf[k] - np.dot(phi[1:k, k - 1], acf[1:k][::-1])
        den = sigma
        if den == 0.0:
            phi[k, k] = 0.0
        else:
            phi[k, k] = num / den
        for j in range(1, k):
            phi[j, k] = phi[j, k - 1] - phi[k, k] * phi[k - j, k - 1]
        sigma *= 1.0 - phi[k, k] ** 2
        pacf[k] = phi[k, k]

    return pacf


def load_structure_image(
    index: int,
    mat_path: str,
    var_name: Optional[str] = None,
    img_h: int = 64,
    img_w: int = 64,
) -> np.ndarray:
    """
    从 raw_img.mat 里取出一个结构图像.

    尝试读取给定变量名, 如果没给或不存在, 取第一个非 __ 开头的变量.
    支持形状:
      - [N, H, W] 或 [N, H, W, C] -> 选第 index 个
      - [H, W] 或 [H, W, C]       -> 直接使用
    """
    mat = loadmat(mat_path)
    keys = [k for k in mat.keys() if not k.startswith("__")]
    if not keys:
        raise ValueError(f"No valid arrays found in {mat_path}")

    # 优先使用给定变量名；如果没找到，再退回第一个 key，并提示一下
    if var_name is not None and var_name in mat:
        arr = mat[var_name]
    else:
        if var_name is not None and var_name not in mat:
            print(f"[WARN] raw_img_var='{var_name}' not found in {mat_path}; using '{keys[0]}' instead.")
        arr = mat[keys[0]]

    arr = np.asarray(arr)

    if arr.ndim == 4:  # [N, H, W, C]
        n = arr.shape[0]
        idx = max(0, min(index, n - 1))
        img = arr[idx]
    elif arr.ndim == 3:
        # [N, H, W] 或 [H, W, C]
        if arr.shape[1] == img_h and arr.shape[2] == img_w:
            # 明确 [N, 64, 64]
            n = arr.shape[0]
            idx = max(0, min(index, n - 1))
            img = arr[idx]
        elif arr.shape[0] == img_h and arr.shape[1] == img_w:
            # [64, 64, C] 或类似，取其中一个通道
            img = arr[:, :, 0]
        elif arr.shape[0] > 16 and arr.shape[0] != 3:
            # 更像 [N, H, W]
            n = arr.shape[0]
            idx = max(0, min(index, n - 1))
            img = arr[idx]
        else:
            img = arr
    elif arr.ndim == 2:
        # 可能是 [N, 4096] 或 [64, 64] 之类
        if arr.shape == (img_h, img_w):
            img = arr
        elif arr.shape[1] == img_h * img_w:
            # [N, 4096] -> 选一行 reshape 成 64x64
            n = arr.shape[0]
            idx = max(0, min(index, n - 1))
            img = arr[idx].reshape(img_h, img_w)
        elif arr.shape[0] == img_h * img_w:
            # [4096, N] 这种少见情况
            img = arr[:, 0].reshape(img_h, img_w)
        else:
            img = arr
    else:
        raise ValueError(f"Unexpected structure shape {arr.shape}")

    return img.astype(np.float64)


def compute_fft_mag_phase(
    y: np.ndarray,
    dt_fs: float,
    fmin_thz: float,
    fmax_thz: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    对单通道时域信号做 FFT, 返回指定频段 (THz) 的频率、幅度和相位(度).
    """
    y = np.asarray(y, dtype=np.float64)
    T = y.shape[0]
    dt_s = dt_fs * 1e-15
    freq_hz = np.fft.rfftfreq(T, d=dt_s)
    freq_thz = freq_hz / 1e12
    spec = np.fft.rfft(y)
    mag = np.abs(spec)
    phase = np.angle(spec)

    mask = (freq_thz >= fmin_thz) & (freq_thz <= fmax_thz)
    freq_thz_band = freq_thz[mask]
    mag_band = mag[mask]
    phase_band = phase[mask]

    # 相位展开后再映射回 [-180, 180] 度，避免跳变
    phase_unwrapped = np.unwrap(phase_band)
    phase_deg = np.rad2deg(phase_unwrapped)
    phase_deg = (phase_deg + 180.0) % 360.0 - 180.0

    return freq_thz_band, mag_band, phase_deg


def plot_freeform_structure_and_response(
    index: int = 0,
    mode: str = "train",
    dt_fs: float = 0.1,
    freq_min_thz: float = 249.827,
    freq_max_thz: float = 499.654,
    raw_img_mat: Optional[str] = None,
    raw_img_var: Optional[str] = None,
    save_path: Optional[str] = None,
    show: bool = True,
) -> None:
    """
    对于 Freeform 数据:
      1) 画结构 (来自 dataset/raw_data/raw_img.mat);
      2) 画 3 个通道的时域响应;
      3) 画 3 个通道的频域幅度 (250–500 THz).
    """
    sample = load_freeform_sample(index=index, mode=mode)  # [C, T]
    C, T = sample.shape

    # 结构: 尽量从 raw_img.mat 读取; 读取失败则只打印 warning，不再用 time 序列伪装结构
    struct = None
    if raw_img_mat is not None:
        try:
            struct = load_structure_image(index=index, mat_path=raw_img_mat, var_name=raw_img_var)
        except Exception as e:  # noqa: F841
            print(f"[WARN] Failed to load structure from {raw_img_mat}: {e}")

    t_fs = np.arange(T, dtype=np.float64) * dt_fs

    # (1) 结构图单独一张 figure
    struct_fig = None
    if struct is not None:
        struct_fig, ax_s = plt.subplots(1, 1, figsize=(5, 4), constrained_layout=True)
        im = ax_s.imshow(struct, aspect="auto", origin="lower", cmap="viridis")
        ax_s.set_title(f"Freeform structure (index={index}, mode={mode})")
        struct_fig.colorbar(im, ax=ax_s, orientation="vertical", label="Value")

    # (2) 三个通道的时域 + 频域 (幅度 + 相位)，分开画在 3x3 子图里
    fig, axes = plt.subplots(C, 3, figsize=(14, 3 * C), constrained_layout=True, sharex="col")
    if C == 1:
        axes = np.expand_dims(axes, axis=0)

    # 通道标签和颜色
    ch_labels = ["Sxx", "Sxy", "Syy"]
    colors = ["tab:blue", "tab:orange", "tab:green"]

    for ch in range(C):
        # time
        ax_t = axes[ch, 0]
        y = sample[ch]
        color = colors[ch % len(colors)]
        label = ch_labels[ch] if ch < len(ch_labels) else f"ch{ch}"
        ax_t.plot(t_fs, y, lw=1.5, color=color)
        ax_t.set_ylabel(label)
        ax_t.grid(True, alpha=0.3)
        if ch == C - 1:
            ax_t.set_xlabel("Time (fs)")
        if ch == 0:
            ax_t.set_title("Time-domain")

        # freq: 幅度
        ax_mag = axes[ch, 1]
        f_thz, mag, phase_deg = compute_fft_mag_phase(
            y, dt_fs=dt_fs, fmin_thz=freq_min_thz, fmax_thz=freq_max_thz
        )
        ax_mag.plot(f_thz, mag, lw=1.5, color=color, label=f"{label} |S|")
        ax_mag.grid(True, alpha=0.3)
        ax_mag.set_ylabel("|S|")
        if ch == C - 1:
            ax_mag.set_xlabel("Frequency (THz)")
        if ch == 0:
            ax_mag.set_title(f"Frequency magnitude ({freq_min_thz:.1f}–{freq_max_thz:.1f} THz)")
        ax_mag.legend(loc="upper right")

        # freq: 相位
        ax_phase = axes[ch, 2]
        ax_phase.plot(f_thz, phase_deg, lw=1.5, color=color, linestyle="--", label=f"{label} phase")
        ax_phase.grid(True, alpha=0.3)
        ax_phase.set_ylabel("Phase (deg)")
        if ch == C - 1:
            ax_phase.set_xlabel("Frequency (THz)")
        if ch == 0:
            ax_phase.set_title(f"Frequency phase ({freq_min_thz:.1f}–{freq_max_thz:.1f} THz)")
        ax_phase.legend(loc="upper right")

    # 保存与显示
    if save_path is not None:
        base = os.path.abspath(save_path)
        save_dir = os.path.dirname(base)
        os.makedirs(save_dir, exist_ok=True)
        # 主 figure（时域+频域）
        fig.savefig(base, dpi=200)
        # 结构图另存一个后缀
        if struct_fig is not None:
            root, ext = os.path.splitext(base)
            struct_fig.savefig(root + "_structure" + ext, dpi=200)

    if show:
        plt.show()
    else:
        if struct_fig is not None:
            plt.close(struct_fig)
        plt.close(fig)


def plot_freeform_acf_pacf(
    index: int = 0,
    mode: str = "train",
    max_lag: int = 100,
) -> None:
    """
    对 Freeform 数据的一个样本, 画三个通道的 ACF / PACF.

    ACF / PACF 分别是形状 [max_lag + 1] 的一维序列.
    """
    sample = load_freeform_sample(index=index, mode=mode)  # [C, T]
    c, _ = sample.shape
    max_lag = int(max_lag)

    fig, axes = plt.subplots(c, 2, figsize=(8, 3 * c), constrained_layout=True, sharex="col")
    if c == 1:
        axes = np.expand_dims(axes, axis=0)

    ch_labels = ["Sxx", "Sxy", "Syy"]
    colors = ["tab:blue", "tab:orange", "tab:green"]

    lags = np.arange(max_lag + 1, dtype=np.int32)

    for ch in range(c):
        y = sample[ch]
        label = ch_labels[ch] if ch < len(ch_labels) else f"ch{ch}"
        color = colors[ch % len(colors)]

        acf_vals = compute_acf(y, max_lag=max_lag)
        pacf_vals = compute_pacf_yw(y, max_lag=max_lag)

        # ACF
        ax_acf = axes[ch, 0]
        ax_acf.stem(lags, acf_vals, linefmt=color, markerfmt="o", basefmt="k-")
        ax_acf.set_ylabel(label)
        ax_acf.grid(True, alpha=0.3)
        if ch == c - 1:
            ax_acf.set_xlabel("Lag")
        if ch == 0:
            ax_acf.set_title("ACF")

        # PACF
        ax_pacf = axes[ch, 1]
        ax_pacf.stem(lags, pacf_vals, linefmt=color, markerfmt="o", basefmt="k-")
        ax_pacf.grid(True, alpha=0.3)
        if ch == c - 1:
            ax_pacf.set_xlabel("Lag")
        if ch == 0:
            ax_pacf.set_title("PACF")

    # 保存到固定目录, 若不存在则创建
    out_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "results", "freeform", "acf_pacf"))
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, f"freeform_acf_pacf_{index}_{mode}.png")
    plt.savefig(out_path, dpi=200)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot Freeform structure + time & frequency response")
    parser.add_argument("--index", type=int, default=20000, help="Sample index in Freeform dataset")
    parser.add_argument("--mode", type=str, default="train", choices=["train", "test"], help="Use train or test split")
    parser.add_argument("--dt_fs", type=float, default=0.1, help="Time step in fs for FFT")
    parser.add_argument("--freq_min_thz", type=float, default=249.827, help="Min frequency (THz)")
    parser.add_argument("--freq_max_thz", type=float, default=499.654, help="Max frequency (THz)")
    parser.add_argument(
        "--raw_img_mat",
        type=str,
        default="../dataset/raw_data/raw_data/raw_img.mat",
        help="Path to raw_img.mat for structure visualization",
    )
    parser.add_argument(
        "--raw_img_var",
        type=str,
        default="raw_img",
        help="Variable name inside raw_img.mat (default: first non-__ key)",
    )
    parser.add_argument("--save_path", type=str, default="./figs/freeform_structure_time_freq.png")
    parser.add_argument("--no_show", action="store_true", default=False)
    parser.add_argument("--max_lag", type=int, default=100, help="Maximum lag for ACF/PACF")
    args = parser.parse_args()

    plot_freeform_structure_and_response(
        index=int(args.index),
        mode=str(args.mode),
        dt_fs=float(args.dt_fs),
        freq_min_thz=float(args.freq_min_thz),
        freq_max_thz=float(args.freq_max_thz),
        raw_img_mat=os.path.abspath(os.path.join(os.path.dirname(__file__), args.raw_img_mat)),
        raw_img_var=args.raw_img_var,
        save_path=args.save_path,
        show=not bool(args.no_show),
        )

    plot_freeform_acf_pacf(
        index=int(args.index),
        mode=str(args.mode),
        max_lag=int(args.max_lag),
    )

if __name__ == "__main__":
    main()

