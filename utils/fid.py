# -*- coding: utf-8 -*-
"""
物理 FID (Free Induction Decay, 自由感应衰减) 工具与示例。

时间网格：固定 1200 个时间点，间隔 dt = 0.1 fs，即
  t[i] = i * 0.1 fs,  i = 0, 1, ..., 1199  =>  t in [0, 119.9] fs

单组分：M_k(t) = A_k * exp(-t/T2_k) * cos(omega_k*t + phi_k)
可叠加形式：M(t) = sum_k M_k(t) = sum_k A_k * exp(-t/T2_k) * cos(omega_k*t + phi_k)
与 PINN 中一致：alpha_k = 1/T2_k。

Usage:
  python utils/fid.py   # 运行示例：生成 FID 并绘图
"""
from __future__ import annotations

import math
import numpy as np
from typing import Tuple, Optional, Sequence

try:
    import torch
    _HAS_TORCH = True
except ImportError:
    _HAS_TORCH = False

try:
    from scipy.optimize import least_squares
    _HAS_SCIPY = True
except Exception:  # pragma: no cover
    least_squares = None
    _HAS_SCIPY = False

# 固定时间网格：间隔 0.1 fs，1200 点
DT_FS = 0.1
N_TIME = 1200


def time_grid_1200(dt_fs: float = DT_FS, n_pts: int = N_TIME) -> np.ndarray:
    """时间轴：n_pts 点，间隔 dt_fs (fs). 默认 1200 点、0.1 fs."""
    return np.arange(n_pts, dtype=np.float64) * dt_fs


# -----------------------------------------------------------------------------
# 单组分 FID：M(t) = A * exp(-t/T2) * cos(omega*t + phi)
# -----------------------------------------------------------------------------

def fid_signal_np(
    t: np.ndarray,
    A: float,
    T2: float,
    omega: float,
    phi: float = 0.0,
    use_cos: bool = True,
) -> np.ndarray:
    """
    单组分 FID（NumPy）.
    M(t) = A * exp(-t/T2) * cos(omega*t + phi)

    Parameters
    ----------
    t : array, shape (T,)
        时间序列 (单位与 T2、omega 一致，如 s 或 fs).
    A : float
        振幅.
    T2 : float
        横向弛豫时间 (同一时间单位). 衰减率 alpha = 1/T2.
    omega : float
        角频率 (rad/单位时间).
    phi : float
        初相位 (rad).
    use_cos : bool
        True 用 cos，False 用 sin.

    Returns
    -------
    out : array, shape (T,)
    """
    t = np.asarray(t, dtype=np.float64)
    decay = np.exp(-t / T2)
    angle = omega * t + phi
    osc = np.cos(angle) if use_cos else np.sin(angle)
    return A * decay * osc


def fid_signal_multi_np(
    t: np.ndarray,
    A: np.ndarray,
    T2: np.ndarray,
    omega: np.ndarray,
    phi: np.ndarray,
    use_cos: bool = True,
) -> np.ndarray:
    """
    多组分 FID（NumPy），叠加形式.
    M(t) = sum_k A_k * exp(-t/T2_k) * cos(omega_k*t + phi_k)

    Parameters
    ----------
    t : array, shape (T,)
    A, T2, omega, phi : array, shape (K,)   K 个组分

    Returns
    -------
    out : array, shape (T,)
    """
    t = np.asarray(t, dtype=np.float64)
    A = np.atleast_1d(np.asarray(A))
    T2 = np.atleast_1d(np.asarray(T2))
    omega = np.atleast_1d(np.asarray(omega))
    phi = np.atleast_1d(np.asarray(phi))
    if not (A.shape[0] == T2.shape[0] == omega.shape[0] == phi.shape[0]):
        raise ValueError("A, T2, omega, phi must have same length")
    out = np.zeros_like(t, dtype=np.float64)
    for k in range(len(A)):
        out += fid_signal_np(t, A[k], T2[k], omega[k], phi[k], use_cos=use_cos)
    return out


def fid_superpose_np(
    t: np.ndarray,
    components: Sequence[Tuple[float, float, float, float]],
    use_cos: bool = True,
) -> np.ndarray:
    """
    可叠加形式：逐组分加入后求和.
    components: list of (A_k, T2_k, omega_k, phi_k)，每项一个组分，叠加得到 M(t).

    Parameters
    ----------
    t : array, shape (T,)  建议用 time_grid_1200() 得到 1200 点、0.1 fs 间隔
    components : list of (A, T2, omega, phi)

    Returns
    -------
    out : array, shape (T,)
    """
    out = np.zeros_like(t, dtype=np.float64)
    for (A, T2, omega, phi) in components:
        out += fid_signal_np(t, A, T2, omega, phi, use_cos=use_cos)
    return out


# -----------------------------------------------------------------------------
# 与 PINN 阻尼振荡的对应：alpha = 1/T2
# -----------------------------------------------------------------------------

def fid_from_alpha_np(
    t: np.ndarray,
    A: np.ndarray,
    alpha: np.ndarray,
    omega: np.ndarray,
    phi: np.ndarray,
    use_cos: bool = True,
) -> np.ndarray:
    """
    用衰减率 alpha（PINN 常用）表示的多组分 FID.
    alpha_k = 1/T2_k  =>  M(t) = sum_k A_k * exp(-alpha_k*t) * cos(omega_k*t + phi_k)
    """
    T2 = 1.0 / np.asarray(alpha)
    return fid_signal_multi_np(t, A, T2, omega, phi, use_cos=use_cos)


# -----------------------------------------------------------------------------
# PyTorch 版本（物理 FID：T2 弛豫时间，内部用 alpha=1/T2 计算，与 PINN 阻尼振荡一致）
# -----------------------------------------------------------------------------

if _HAS_TORCH:

    def fid_signal_torch(
        t: torch.Tensor,
        A: torch.Tensor,
        T2: torch.Tensor,
        omega: torch.Tensor,
        phi: torch.Tensor,
        use_cos: bool = True,
    ) -> torch.Tensor:
        """
        多组分 FID（PyTorch），支持 batch.
        t: [T] 或 [B, T];  A, T2, omega, phi: [B, K] 或 [K].
        Returns: [T] 或 [B, T].
        """
        alpha = 1.0 / T2.clamp(min=1e-8)
        if t.dim() == 1:
            t = t.unsqueeze(0)
            squeeze = True
        else:
            squeeze = False
        B, T = t.shape
        t_exp = t.unsqueeze(1)
        A = A.unsqueeze(-1)
        alpha = alpha.unsqueeze(-1)
        omega = omega.unsqueeze(-1)
        phi = phi.unsqueeze(-1)
        decay = torch.exp(-alpha * t_exp)
        angle = omega * t_exp + phi
        osc = torch.cos(angle) if use_cos else torch.sin(angle)
        s = (A * decay * osc).sum(dim=1)
        if squeeze:
            s = s.squeeze(0)
        return s

else:
    fid_signal_torch = None


# -----------------------------------------------------------------------------
# 示例：生成 FID 并绘图（1200 点，0.1 fs 间隔，叠加形式）
# -----------------------------------------------------------------------------

def run_example(
    dt_fs: float = DT_FS,
    n_pts: int = N_TIME,
    save_path: Optional[str] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    示例：时间间隔 0.1 fs、1200 个时间点，用可叠加形式构造多组分 FID。

    Parameters
    ----------
    dt_fs : float
        时间步长 (fs)，默认 0.1.
    n_pts : int
        时间点数，默认 1200. t[i] = i * dt_fs.
    save_path : str, optional
        若给出则保存图片到此路径.

    Returns
    -------
    t : (n_pts,) 时间轴 (fs)，范围 [0, (n_pts-1)*dt_fs]
    signal : (n_pts,) FID 信号（多组分叠加）
    """
    t = time_grid_1200(dt_fs=dt_fs, n_pts=n_pts)

    # 可叠加形式：每个元素 (A, T2/fs, omega/rad/fs, phi/rad)
    components = [
        (100, 2000, 0.05, 0.1 * np.pi),
        (100, 500, 0.12, 0.5 * np.pi),
    ]
    signal = fid_superpose_np(t, components, use_cos=True)

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(1, 1, figsize=(8, 4))
        ax.plot(t, signal, "b-", lw=1.2, label="FID (multi-component)")
        ax.set_xlabel("Time (fs)")
        ax.set_ylabel("M(t)")
        ax.set_title(f"FID (superposed), {len(t)} pts, dt={dt_fs} fs")
        ax.legend()
        ax.grid(True, alpha=0.3)
        plt.tight_layout()
        if save_path:
            plt.savefig(save_path, dpi=150)
            print(f"[FID] Figure saved to {save_path}")
        plt.close()
    except Exception as e:
        print(f"[FID] Plot skipped: {e}")

    return t, signal


# -----------------------------------------------------------------------------
# 拟合：把观测信号 y(t) 分解为多组分 FID 的参数（A/alpha/omega/phi）
# -----------------------------------------------------------------------------
def fit_fid_components_np(
    t_fs: np.ndarray,
    y: np.ndarray,
    n_components: int = 2,
    *,
    # FFT 初值搜索区间（THz），Freeform 频段通常在 ~250-500 THz
    omega_init_band_thz: Tuple[float, float] = (200.0, 700.0),
    # alpha 初值（通过包络对数拟合得到）
    alpha_bounds: Tuple[float, float] = (1e-6, 1.0),  # 1/fs
    omega_bounds_rad_fs: Tuple[float, float] = (1e-3, 10.0),  # rad/fs
    # 优化预算
    max_nfev: int = 20000,
    # 为了更稳：先去均值（物理信号理想情况下均值接近 0）
    subtract_mean: bool = True,
) -> dict:
    """
    拟合多组分 FID：
      y(t) ~= sum_k A_k * exp(-alpha_k * t) * cos(omega_k * t + phi_k)

    参数单位（取决于 t_fs 单位为 fs）：
      alpha_k: 1/fs
      omega_k: rad/fs
      phi_k: rad
      T2_k = 1/alpha_k: fs

    Returns
    -------
    dict: 包含
      - A, alpha, T2, omega, phi: shape (K,)
      - rmse: float
      - y_fit: shape (T,)
      - n_components: int
    """
    if not _HAS_SCIPY:
        raise ImportError("fit_fid_components_np requires scipy (scipy.optimize.least_squares).")

    t_fs = np.asarray(t_fs, dtype=np.float64).reshape(-1)
    y = np.asarray(y, dtype=np.float64).reshape(-1)
    if t_fs.shape[0] != y.shape[0]:
        raise ValueError(f"t_fs and y length mismatch: {t_fs.shape[0]} vs {y.shape[0]}")
    if n_components < 1:
        raise ValueError("n_components must be >= 1")

    dt_fs = float(np.median(np.diff(t_fs))) if t_fs.shape[0] >= 2 else DT_FS

    y_work = y - y.mean() if subtract_mean else y.copy()
    y_abs_peak = float(np.max(np.abs(y_work)))
    if y_abs_peak < 1e-12:
        raise ValueError("y is too close to zero; cannot fit.")

    # ---- 1) FFT 估计 omega 初值（从幅度谱峰值选 K 个）----
    T = y_work.shape[0]
    dt_s = dt_fs * 1e-15
    freq_hz = np.fft.rfftfreq(T, d=dt_s)
    freq_thz = freq_hz / 1e12
    spec = np.abs(np.fft.rfft(y_work))

    f0, f1 = omega_init_band_thz
    mask = (freq_thz >= f0) & (freq_thz <= f1)
    if not np.any(mask):
        # 回退：不限制频段
        mask = np.ones_like(freq_thz, dtype=bool)
        mask[0] = False  # 排除 DC

    idx_candidates = np.where(mask)[0]
    # 没有足够候选时，直接取前/后
    k_pick = min(n_components, idx_candidates.size)
    if k_pick < 1:
        raise RuntimeError("Failed to find FFT candidates for omega initialization.")

    # 选最大幅值的 k_pick 个点
    top_local = np.argsort(spec[idx_candidates])[-k_pick:][::-1]
    peak_idxs = idx_candidates[top_local]
    omega_init_thz = freq_thz[peak_idxs]
    omega_init = (2.0 * np.pi * omega_init_thz * 1e-3).astype(np.float64)  # rad/fs

    # 如果 K > 候选数：补一些离散频率（用等间隔代替）
    if k_pick < n_components:
        omega_all = (2.0 * np.pi * freq_thz[mask] * 1e-3).astype(np.float64)
        # 以 omega_init 的最远扩展填补
        extra = np.linspace(np.min(omega_all), np.max(omega_all), n_components - k_pick)
        omega_init = np.concatenate([omega_init, extra], axis=0)

    # 为避免重复：做个轻微去重 + 补齐
    omega_init = np.asarray(omega_init, dtype=np.float64)
    omega_init = np.clip(omega_init, omega_bounds_rad_fs[0], omega_bounds_rad_fs[1])

    # ---- 2) 用包络对数拟合粗估 alpha 初值 ----
    # envelope 用 |y|，并用最简单的滑动平均平滑以减少振荡导致的 log 不稳
    env = np.abs(y_work)
    env = np.maximum(env, 1e-12)
    win = max(5, T // 50)  # 跟随长度自适应
    if win % 2 == 0:
        win += 1
    if win < T:
        kernel = np.ones(win, dtype=np.float64) / win
        env_smooth = np.convolve(env, kernel, mode="same")
    else:
        env_smooth = env
    # 只取前段做初估（避免接近噪声）
    end = max(10, int(0.5 * T))
    tt = t_fs[:end]
    vv = env_smooth[:end]
    logv = np.log(vv)
    slope, intercept = np.polyfit(tt, logv, deg=1)  # logv ≈ slope*t + intercept
    alpha0 = max(1e-12, float(-slope))
    alpha0 = float(np.clip(alpha0, alpha_bounds[0], alpha_bounds[1]))

    # ---- 3) 用固定 alpha0/omega_init 的线性模型初始化 A/phi ----
    # y(t) ≈ exp(-alpha0*t) * [ B_k cos(omega_k t) + C_k sin(omega_k t) ]
    # 其中：B = A cos(phi), C = -A sin(phi)  => phi = atan2(-C, B), A = sqrt(B^2+C^2)
    K = n_components
    e = np.exp(-alpha0 * t_fs)  # (T,)
    X = np.zeros((T, 2 * K), dtype=np.float64)
    for k in range(K):
        w = float(omega_init[k])
        X[:, 2 * k] = e * np.cos(w * t_fs)
        X[:, 2 * k + 1] = e * np.sin(w * t_fs)
    # least squares 求 B,C
    bc, *_ = np.linalg.lstsq(X, y_work, rcond=None)
    B = bc[0::2]
    C = bc[1::2]
    A_init = np.sqrt(B * B + C * C)
    phi_init = np.arctan2(-C, B)

    # ---- 4) 非线性优化：A/alpha/omega/phi ----
    # 参数向量布局：
    #   [A(0..K-1), log_alpha(0..K-1), omega(0..K-1), phi(0..K-1)]
    x0 = np.concatenate(
        [
            A_init,
            np.log(np.maximum(alpha0, 1e-12)) * np.ones(K, dtype=np.float64),
            omega_init[:K],
            phi_init[:K],
        ],
        axis=0,
    )

    # bounds
    A_bound = 10.0 * y_abs_peak
    lb = np.concatenate(
        [
            -A_bound * np.ones(K),
            np.log(alpha_bounds[0]) * np.ones(K),
            omega_bounds_rad_fs[0] * np.ones(K),
            -math.pi * np.ones(K),
        ],
        axis=0,
    )
    ub = np.concatenate(
        [
            A_bound * np.ones(K),
            np.log(alpha_bounds[1]) * np.ones(K),
            omega_bounds_rad_fs[1] * np.ones(K),
            math.pi * np.ones(K),
        ],
        axis=0,
    )

    # SciPy's bounded least_squares is sensitive to initial guesses that land
    # slightly outside bounds due to numerical roundoff or exact-boundary values.
    # Nudge x0 into the open interval (lb, ub) to keep optimization robust.
    eps = 1e-9
    x0 = np.clip(x0, lb + eps, ub - eps)

    def _residual(p: np.ndarray) -> np.ndarray:
        A = p[0:K]
        alpha = np.exp(p[K : 2 * K])
        omega = p[2 * K : 3 * K]
        phi = p[3 * K : 4 * K]
        y_fit = fid_from_alpha_np(t_fs, A, alpha, omega, phi, use_cos=True)
        return y_fit - y_work

    res = least_squares(
        _residual,
        x0,
        bounds=(lb, ub),
        max_nfev=max_nfev,
        ftol=1e-12,
        xtol=1e-12,
        gtol=1e-12,
        verbose=0,
    )

    p = res.x
    A = p[0:K]
    alpha = np.exp(p[K : 2 * K])
    omega = p[2 * K : 3 * K]
    phi = p[3 * K : 4 * K]
    y_fit = fid_from_alpha_np(t_fs, A, alpha, omega, phi, use_cos=True)
    rmse = float(np.sqrt(np.mean((y_fit - y_work) ** 2)))

    # 排序：按 omega 升序，便于跨 channel 对齐比较
    order = np.argsort(omega)
    A = A[order]
    alpha = alpha[order]
    omega = omega[order]
    phi = phi[order]
    T2 = 1.0 / alpha

    return {
        "n_components": K,
        "A": A,
        "alpha": alpha,
        "T2": T2,
        "omega": omega,
        "phi": phi,
        "rmse": rmse,
        "y_fit": y_fit,
        "y_work": y_work,
        "dt_fs": dt_fs,
        "success": bool(res.success),
        "status": int(res.status),
        "message": str(res.message),
    }


# -----------------------------------------------------------------------------
# 值分解（SVD）: 对单通道时间序列做 Hankel 矩阵分解（SSA 思想）
# -----------------------------------------------------------------------------
def _hankel_matrix(y: np.ndarray, L: int) -> np.ndarray:
    """
    构造 Hankel/延迟嵌入矩阵：
      y: (N,)
      H: (L, K) 其中 K = N-L+1
      H[i, j] = y[i+j]
    """
    y = np.asarray(y, dtype=np.float64).reshape(-1)
    N = y.shape[0]
    if not (2 <= L <= N - 1):
        raise ValueError(f"L must satisfy 2 <= L <= N-1, got L={L}, N={N}")
    K = N - L + 1
    H = np.empty((L, K), dtype=np.float64)
    for i in range(L):
        H[i, :] = y[i : i + K]
    return H


def _diagonal_averaging(H: np.ndarray) -> np.ndarray:
    """
    把矩阵 H 映射回一维序列（SSA 的 diagonal averaging）。
    H: (L, K)
    return: (N,) where N = L + K - 1
    """
    H = np.asarray(H, dtype=np.float64)
    L, K = H.shape
    N = L + K - 1
    out = np.zeros(N, dtype=np.float64)
    counts = np.zeros(N, dtype=np.float64)
    # 显式转成 Python int，避免某些情况下 i/j 或 i+j 不是整数索引
    Li = int(L)
    Ki = int(K)
    for i in range(Li):
        for j in range(Ki):
            idx = int(i + j)
            out[idx] += float(H[i, j])
            counts[idx] += 1.0
    counts = np.maximum(counts, 1.0)
    return out / counts


def svd_hankel_decompose_np(
    t_fs: np.ndarray,
    y: np.ndarray,
    n_components: int = 5,
    *,
    # Hankel window
    L: Optional[int] = None,
    subtract_mean: bool = True,
    return_component_series: bool = True,
) -> dict:
    """
    用 SVD 对 Hankel 矩阵做值分解，得到每个分量的重构效果。

    输出通常用于分析“主要模态/能量集中”是否跨样本一致（以及后续多通道耦合）。
    """
    t_fs = np.asarray(t_fs, dtype=np.float64).reshape(-1)
    y = np.asarray(y, dtype=np.float64).reshape(-1)
    if t_fs.shape[0] != y.shape[0]:
        raise ValueError(f"t_fs and y length mismatch: {t_fs.shape[0]} vs {y.shape[0]}")
    N = y.shape[0]
    if n_components < 1:
        raise ValueError("n_components must be >= 1")
    if N < 5:
        raise ValueError(f"signal too short: N={N}")

    if subtract_mean:
        y_work = y - float(y.mean())
    else:
        y_work = y.copy()

    if L is None:
        L = N // 2
    L = int(L)
    # ensure feasible range
    if L <= 1:
        L = 2
    if L >= N:
        L = N - 1
    if L > N - 1:
        L = N - 1

    # build Hankel and SVD
    H = _hankel_matrix(y_work, L=L)  # (L, K)
    # compact SVD enough
    U, s, Vt = np.linalg.svd(H, full_matrices=False)
    r = min(int(n_components), s.shape[0])

    # component weights by energy
    s2 = s[:r] ** 2
    total = float(np.sum(s ** 2)) if np.sum(s ** 2) > 0 else 1.0
    weights = s2 / total

    # reconstruct with top-r components
    H_approx = (U[:, :r] * s[:r]) @ Vt[:r, :]
    y_recon = _diagonal_averaging(H_approx)
    rmse = float(np.sqrt(np.mean((y_recon - y_work) ** 2)))

    component_series = None
    if return_component_series:
        # optionally return each individual component series (used for visualization)
        component_series_list = []
        for k in range(r):
            H_k = np.outer(U[:, k] * s[k], Vt[k, :])
            component_series_list.append(_diagonal_averaging(H_k))
        component_series = np.stack(component_series_list, axis=0)  # (r, N)

    return {
        "method": "svd_hankel",
        "n_components": r,
        "H_shape": tuple(H.shape),
        "L": L,
        "singular_values": s[:r],
        "weights": weights,
        "y_recon": y_recon,
        "y_work": y_work,
        "rmse": rmse,
        "component_series": component_series,  # (r, N) or None
        "dt_fs": float(np.median(np.diff(t_fs))) if t_fs.shape[0] >= 2 else DT_FS,
    }


if __name__ == "__main__":
    import os
    base = os.path.dirname(os.path.abspath(__file__))
    save_dir = os.path.join(base, "figs")
    os.makedirs(save_dir, exist_ok=True)
    save_path = os.path.join(save_dir, "fid_example.png")

    t, signal = run_example(
        dt_fs=DT_FS,
        n_pts=N_TIME,
        save_path=save_path,
    )
    print(f"[FID] dt={DT_FS} fs, n_pts={N_TIME}, t_range=[{t[0]:.1f}, {t[-1]:.1f}] fs")
