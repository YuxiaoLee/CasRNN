import os
from typing import Optional, Tuple

import numpy as np
from scipy.io import loadmat


def resolve_from_utils_dir(path: Optional[str], default_name: str) -> str:
    base_dir = os.path.dirname(os.path.abspath(__file__))
    if path is None:
        return os.path.abspath(os.path.join(base_dir, default_name))
    if os.path.isabs(path):
        return path
    return os.path.abspath(os.path.join(base_dir, path))


def load_freeform_channel(
    mat_path: str,
    split: str,
    idx: int,
    channel: int,
    n_take: int,
) -> Tuple[np.ndarray, np.ndarray]:
    mat = loadmat(mat_path)
    if split not in ("train", "test"):
        raise ValueError("split must be 'train' or 'test'")
    if "t" not in mat:
        raise KeyError(f"{mat_path} missing 't'")
    if split not in mat:
        raise KeyError(f"{mat_path} missing '{split}'")

    t_fs = mat["t"].squeeze().astype(np.float64)[:n_take]
    x = mat[split].astype(np.float64)  # [N, C, T]
    if x.ndim != 3:
        raise ValueError(f"Unexpected {split} shape {x.shape}, expected [N, C, T]")
    if not (0 <= idx < x.shape[0]):
        raise IndexError(f"idx {idx} out of range 0..{x.shape[0]-1}")
    if not (0 <= channel < x.shape[1]):
        raise IndexError(f"channel {channel} out of range 0..{x.shape[1]-1}")

    # Keep scaling aligned with dataset_process/dataset_full_test_1.py
    y = x[idx, channel, :n_take] * 10.0
    return t_fs, y


def plot_svd_decomposition(
    *,
    t_fs: np.ndarray,
    y_work: np.ndarray,
    y_recon: np.ndarray,
    component_series: np.ndarray,
    singular_values: np.ndarray,
    weights: np.ndarray,
    idx: int,
    channel: int,
    split: str,
    save_path: str,
) -> tuple[str, str]:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt  # noqa: E402

    t_fs = np.asarray(t_fs, dtype=np.float64)
    y_work = np.asarray(y_work, dtype=np.float64)
    y_recon = np.asarray(y_recon, dtype=np.float64)
    component_series = np.asarray(component_series, dtype=np.float64)
    singular_values = np.asarray(singular_values, dtype=np.float64)
    weights = np.asarray(weights, dtype=np.float64)

    r, n_time = component_series.shape
    if n_time != y_work.shape[0]:
        raise ValueError(f"component_series length mismatch: {n_time} vs {y_work.shape[0]}")

    fig_h = 2.0 * (r + 1)
    fig, axes = plt.subplots(r + 1, 1, figsize=(12, fig_h), sharex=True)
    if r == 1:
        axes = [axes]

    ax0 = axes[0]
    ax0.plot(t_fs, y_work, label="y(t) centered", linewidth=1.0)
    ax0.plot(t_fs, y_recon, label=f"reconstruction (rank={r})", linewidth=1.0, alpha=0.95)
    ax0.set_title(f"Freeform {split} idx={idx} ch={channel} | SVD-Hankel decomposition")
    ax0.set_ylabel("amplitude (centered)")
    ax0.grid(True, alpha=0.3)
    ax0.legend(loc="best")

    for k in range(r):
        ax = axes[k + 1]
        ax.plot(t_fs, component_series[k], linewidth=0.8, color="tab:blue")
        ax.set_ylabel(f"comp {k}")
        ax.grid(True, alpha=0.3)
        ax.text(
            0.01,
            0.82,
            f"w={weights[k]:.3f}\nsv={singular_values[k]:.3g}",
            transform=ax.transAxes,
            fontsize=8,
            bbox=dict(boxstyle="round", facecolor="white", alpha=0.7, edgecolor="0.8"),
        )
    axes[-1].set_xlabel("time (fs)")
    fig.tight_layout()

    fig2, axw = plt.subplots(1, 1, figsize=(10, 4))
    ks = np.arange(r)
    axw.bar(ks - 0.15, singular_values[:r], width=0.3, label="singular_values")
    axw.bar(ks + 0.15, weights[:r], width=0.3, label="energy_weights")
    axw.set_title("Top components summary")
    axw.set_xlabel("component index k")
    axw.grid(True, alpha=0.3)
    axw.legend(loc="best")
    fig2.tight_layout()

    base = os.path.splitext(os.path.abspath(save_path))[0]
    out1 = base + "_times_and_components.png"
    out2 = base + "_weights.png"
    os.makedirs(os.path.dirname(out1), exist_ok=True)
    fig.savefig(out1, dpi=200)
    fig2.savefig(out2, dpi=200)
    plt.close(fig)
    plt.close(fig2)
    return out1, out2
