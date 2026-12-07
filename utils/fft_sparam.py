import numpy as np
import torch
from scipy.io import loadmat


def read_time_data(filename, max_time=None):
    """
    读取 time-domain txt: 每行 [time, value]
    跳过以 '#' 开头、空行、包含 'Parameters' 的行。
    返回:
      - time_fs: np.ndarray [N] (单位: fs)
      - values:  np.ndarray [N]
    """
    time, values = [], []
    with open(filename, 'r') as f:
        for line in f:
            if line.startswith('#') or line.strip() == '' or 'Parameters' in line:
                continue
            try:
                parts = line.strip().split()
                if len(parts) >= 2:
                    t = float(parts[0])
                    v = float(parts[1])
                    if max_time is None or t <= max_time:
                        time.append(t)
                        values.append(v)
            except ValueError:
                continue
    return np.array(time, dtype=np.float64), np.array(values, dtype=np.float64)


def load_x_uniform_from_file(path, target_len, max_time=None):
    """
    加载 input_fs.txt 并插值到 target_len 点，时间列单位 fs。
    返回:
      - x_uniform (np.ndarray [target_len])
      - t_seconds (np.ndarray [target_len], 单位: 秒)
    """
    t, v = read_time_data(path, max_time=max_time)
    if t.size >= 2 and v.size == t.size:
        order = np.argsort(t)
        t = t[order]
        v = v[order]
        t_unique, idx = np.unique(t, return_index=True)
        v_unique = v[idx]
        t_min, t_max = float(t_unique[0]), float(t_unique[-1])
        t_target = np.linspace(t_min, t_max, target_len)
        x_uniform = np.interp(t_target, t_unique, v_unique)
        t_seconds = t_target * 1e-15
        return x_uniform, t_seconds
    # 回退：无时间列时，视为等间隔
    src = v if v.size > 0 else t
    if src.size <= 1:
        # 极端情况，返回零数组
        return np.zeros(target_len, dtype=np.float64), np.linspace(0.0, 1.0e-12, target_len)
    x_src = np.linspace(0.0, 1.0, len(src))
    x_tgt = np.linspace(0.0, 1.0, target_len)
    x_uniform = np.interp(x_tgt, x_src, src.astype(np.float64))
    t_seconds = np.linspace(0.0, 1.0e-12, target_len)
    return x_uniform, t_seconds


def build_sparam_from_data(data, sample_idx=0, chan_idx=0, wl_min_nm=600.0, wl_max_nm=1200.0, n_wl=61):
    """
    从 data[N,366] 取出指定样本与通道的 amplitude/phase，构造 S(f)，频率单位 THz。
    返回:
      - frequencies_thz [n_wl]
      - s_complex       [n_wl] (complex)
    """
    data = np.asarray(data)
    N, D = data.shape
    assert D == 366, f"data 列数应为 366, 当前 {D}"
    amp_all = data[:, :183]
    phi_all = data[:, 183:]
    n_ch = 3
    assert 183 == n_ch * n_wl
    amp_ch = amp_all.reshape(N, n_ch, n_wl)
    phi_ch = phi_all.reshape(N, n_ch, n_wl)
    if not (0 <= sample_idx < N):
        raise IndexError(f"sample_idx 超界: 0 <= {sample_idx} < {N}")
    if not (0 <= chan_idx < n_ch):
        raise IndexError(f"chan_idx 超界: 0 <= {chan_idx} < {n_ch}")
    amp = amp_ch[sample_idx, chan_idx, :]
    phi_raw = phi_ch[sample_idx, chan_idx, :]
    phi_min, phi_max = float(np.min(phi_raw)), float(np.max(phi_raw))
    if phi_min >= -0.05 and phi_max <= 1.05:
        phi = (phi_raw * 2.0 * np.pi) - np.pi
    elif phi_min >= -np.pi * 1.05 and phi_max <= np.pi * 1.05:
        phi = phi_raw
    elif phi_min >= -180.0 * 1.05 and phi_max <= 180.0 * 1.05:
        phi = np.deg2rad(phi_raw)
    else:
        phi = phi_raw
    phi = np.angle(np.exp(1j * phi))
    wl_nm = np.linspace(wl_min_nm, wl_max_nm, n_wl)
    wl_m = wl_nm * 1e-9
    c0 = 299792458.0
    f_hz = c0 / wl_m
    f_thz = f_hz / 1e12
    sort_idx = np.argsort(f_thz)
    frequencies_thz = f_thz[sort_idx]
    s_complex = (amp * np.exp(1j * phi))[sort_idx]
    return frequencies_thz, s_complex


def recover_sparam_torch(y_time: torch.Tensor, x_uniform: torch.Tensor, dt_seconds: float):
    """
    y_time:  [B, T] (float/complex), time-domain response (first part GT + later predicted)
    x_uniform: [T]  (float/complex), input time-domain signal aligned with y_time
    dt_seconds: time step in seconds
    返回:
      - freq_pos_thz: [F] positive frequency axis in THz
      - S_rec_pos:    [B, F] recovered S-parameter (complex) for positive frequencies
    """
    # FFT (unshifted); use rfft to get non-negative frequencies
    Y = torch.fft.rfft(y_time, dim=-1)  # [B, F]
    X = torch.fft.rfft(x_uniform, dim=-1)  # [F]
    # avoid division by zero
    eps = 1e-8
    X_safe = X.clone()
    X_safe.real = torch.where(torch.abs(X.real) < eps, torch.sign(X.real) * eps, X.real)
    X_safe.imag = torch.where(torch.abs(X.imag) < eps, torch.sign(X.imag) * eps, X.imag)
    S_rec = Y / X_safe  # [B, F]
    # frequency axis
    F = S_rec.shape[-1]
    freq_hz = np.fft.rfftfreq(n=(F - 1) * 2, d=dt_seconds)  # numpy for convenience
    freq_pos_thz = torch.from_numpy(freq_hz / 1e12).to(S_rec.device).to(torch.float32)  # [F]
    return freq_pos_thz, S_rec


def sparam_supervised_loss(S_rec_pos: torch.Tensor,
                           freq_pos_thz: torch.Tensor,
                           gt_freqs_thz: np.ndarray,
                           gt_S_complex: np.ndarray,
                           amp_weight: float = 1.0,
                           phase_weight: float = 1.0):
    """
    将 GT 的 S(f) 采样到我们的正频率格点上（nearest neighbor），计算幅度与相位 MSE。
    返回: loss, amp_mse, phase_mse
    """
    device = S_rec_pos.device
    B, F = S_rec_pos.shape
    # build nearest indices (numpy) then gather (torch) - gradients flow into S_rec_pos
    freq_pos_np = freq_pos_thz.detach().cpu().numpy()
    idxs = np.searchsorted(freq_pos_np, gt_freqs_thz)
    idxs = np.clip(idxs, 0, F - 1).astype(np.int64)  # [n_wl]
    idxs_t = torch.from_numpy(idxs).to(device)
    # expand to batch gather
    idxs_exp = idxs_t.unsqueeze(0).expand(B, -1)  # [B, n_wl]
    S_sel = torch.gather(S_rec_pos, dim=1, index=idxs_exp)  # complex gather not supported directly
    # torch.gather supports real tensors; handle complex by stacking real/imag
    # Workaround: select real/imag separately
    S_real = torch.gather(S_rec_pos.real, dim=1, index=idxs_exp)
    S_imag = torch.gather(S_rec_pos.imag, dim=1, index=idxs_exp)
    # GT tensors
    gt_S = torch.from_numpy(gt_S_complex.astype(np.complex64)).to(device)
    gt_real = gt_S.real.unsqueeze(0).expand(B, -1)
    gt_imag = gt_S.imag.unsqueeze(0).expand(B, -1)
    # amplitude loss
    amp_rec = torch.sqrt(S_real**2 + S_imag**2)
    amp_gt = torch.sqrt(gt_real**2 + gt_imag**2)
    amp_mse = torch.mean((amp_rec - amp_gt) ** 2)
    # phase loss (wrap to [-pi, pi])
    phase_rec = torch.atan2(S_imag, S_real)
    phase_gt = torch.atan2(gt_imag, gt_real)
    dphi = torch.angle(torch.exp(1j * (phase_rec - phase_gt)))
    phase_mse = torch.mean(dphi ** 2)
    loss = amp_weight * amp_mse + phase_weight * phase_mse
    return loss, amp_mse.detach(), phase_mse.detach()


