import os
import sys
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..','..')))

import torch
from torchvision import transforms
from torch import nn
from dataset_process.dataset_full_test_1 import EMDataset
import matplotlib.pyplot as plt
from model import BA_PatchTST_CA, BA_PatchTST, PatchTST
import random
import numpy as np
import argparse

device = 'cuda' if torch.cuda.is_available() else 'cpu'

# 物理常数
c0 = 299792458.0  # m/s


def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def plot_and_save(pred, target, save_path, title='Prediction vs Target'):
    """
    pred/target: [T, C] numpy
    """
    pred = np.asarray(pred)
    target = np.asarray(target)
    T, C = pred.shape

    fig, axes = plt.subplots(C, 1, figsize=(12, 3 * C), sharex=True)
    if C == 1:
        axes = [axes]
    x = np.arange(T)
    for c in range(C):
        axes[c].plot(x, target[:, c], label='Target', color='tab:blue', linewidth=1.2)
        axes[c].plot(x, pred[:, c], label='Pred', color='tab:orange', linewidth=1.2, alpha=0.9)
        axes[c].set_ylabel(f'ch{c}')
        axes[c].grid(True, alpha=0.3)
        if c == 0:
            axes[c].set_title(title)
        if c == C - 1:
            axes[c].set_xlabel('time')
        if c == 0:
            axes[c].legend(loc='upper right')
    fig.tight_layout()
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    fig.savefig(save_path, dpi=150)
    plt.close(fig)


def read_time_data(filename, max_time=None):
    """
    读取 time-domain txt: 每行 [time, value]
    跳过以 '#' 开头、空行、包含 'Parameters' 的行。
    time 单位：由你的文件决定（你这里假设是 fs）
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


def load_ref_fft_from_time_file(path, target_len: int, total_time_fs: float, detrend=True, apply_window=False) -> np.ndarray:
    """
    Read substrate reference time signal (time in fs, value), resample to target_len uniformly over [0,total_time_fs],
    return rFFT spectrum R(f) (complex) on that grid.
    """
    t_fs, v = read_time_data(path, max_time=total_time_fs)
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
        # no time column -> assume uniform samples
        src = v if v.size > 0 else t_fs
        x_src = np.linspace(0.0, 1.0, len(src))
        x_tgt = np.linspace(0.0, 1.0, int(target_len))
        r_time = np.interp(x_tgt, x_src, np.asarray(src, dtype=np.float64))

    if detrend:
        r_time = r_time - np.mean(r_time)

    if apply_window:
        r_time = r_time * np.hanning(len(r_time))

    R = np.fft.rfft(r_time)  # [F]
    return R


def plot_sparam_multi_and_save(
    signals_y,
    ref_fft,
    save_path,
    dt_s,
    freq_band_THz=None,
    title: str = "S-parameter",
    normalize_transmission: bool = True,
    unwrap_phase: bool = True,
    detrend_linear_phase: bool = True,
    phase_wrap: bool = True,
):
    """
    Compute S(f)=Y(f)/R(f) using rFFT, then plot Transmission(|S|^2 or |S|) + Phase(angle S).

    signals_y: list of (label, y_time[T,C]) numpy
    ref_fft: complex array [F] reference spectrum R(f) (same FFT grid)
    dt_s: sampling interval in seconds
    """
    if not signals_y:
        raise ValueError("signals_y must be non-empty")
    if dt_s is None or float(dt_s) <= 0:
        raise ValueError(f"dt_s must be positive, got {dt_s}")

    ref_fft = np.asarray(ref_fft)
    if ref_fft.ndim != 1:
        raise ValueError(f"ref_fft must be 1D [F], got {ref_fft.shape}")

    labels = []
    ys = []
    for lab, y in signals_y:
        labels.append(str(lab))
        ys.append(np.asarray(y).astype(np.float64))

    T, C = ys[0].shape
    for y in ys[1:]:
        if y.shape != (T, C):
            raise ValueError(f"All y must share same shape [T,C]={T,C}, got {y.shape}")

    F_expected = T // 2 + 1
    if ref_fft.shape[0] != F_expected:
        raise ValueError(f"ref_fft length mismatch: {ref_fft.shape[0]} vs expected F={F_expected} (from T={T})")

    eps = 1e-12
    R_safe = ref_fft.astype(np.complex128).copy()
    R_safe[np.abs(R_safe) < eps] = eps + 0j

    # frequency axis
    freq_THz = np.fft.rfftfreq(T, d=float(dt_s)) / 1e12

    # band mask
    if freq_band_THz is not None:
        f0, f1 = float(freq_band_THz[0]), float(freq_band_THz[1])
        fmin, fmax = (f0, f1) if f0 <= f1 else (f1, f0)
        mask = (freq_THz >= fmin) & (freq_THz <= fmax)
        idx = np.where(mask)[0]
        if idx.size == 0:
            raise ValueError(f"No frequency bins in band [{fmin:.3f},{fmax:.3f}] THz")
    else:
        idx = np.arange(freq_THz.shape[0])

    f_plot = freq_THz[idx].astype(np.float64)

    # compute S for each signal: S = Y/R
    S_list = []
    for y in ys:
        y0 = y - np.mean(y, axis=0, keepdims=True)  # DC remove
        Y = np.fft.rfft(y0, axis=0)                 # [F,C]
        S = Y / R_safe[:, None]                     # [F,C]
        S_list.append(S)

    # Transmission & phase
    trans_list = [np.abs(S)[idx, :] for S in S_list]    # |S|
    phase_list = [np.angle(S)[idx, :] for S in S_list]  # angle(S)

    if unwrap_phase:
        phase_list = [np.unwrap(p, axis=0) for p in phase_list]

    # Remove linear phase term vs frequency (time delay)
    # IMPORTANT: do fit in *Hz* for numeric stability (not THz)
    if detrend_linear_phase and f_plot.size >= 3:
        f_Hz = f_plot * 1e12
        for i in range(len(phase_list)):
            for c in range(C):
                p = phase_list[i][:, c]
                a, b = np.polyfit(f_Hz, p, deg=1)  # p ~ a*f + b
                phase_list[i][:, c] = p - (a * f_Hz + b)

    # Optionally wrap phase back to [-pi, pi] for clean plotting
    if phase_wrap:
        phase_list = [np.angle(np.exp(1j * p)) for p in phase_list]

    # Normalize transmission (per-channel)
    if normalize_transmission:
        ref_idx = labels.index("input + target_tail") if "input + target_tail" in labels else 0
        ref = trans_list[ref_idx]
        denom = np.max(ref, axis=0, keepdims=True) + eps
        trans_list = [t / denom for t in trans_list]

    # Plot: C rows x 2 cols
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

        ax_t.set_ylabel(f"ch{c}\nTransmission |S| (norm)")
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


def main():
    parser = argparse.ArgumentParser(description="BA_PatchTST Freeform Test + Visualization")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--batch_size", type=int, default=128)
    parser.add_argument("--num_workers", type=int, default=0)
    parser.add_argument("--pin_memory", action="store_true")
    parser.add_argument("--no_pin_memory", dest="pin_memory", action="store_false")
    parser.set_defaults(pin_memory=None)
    parser.add_argument("--d_model", type=int, default=256)
    parser.add_argument("--num_heads", type=int, default=8)
    parser.add_argument("--ff_dim", type=int, default=512)
    parser.add_argument("--num_layers", type=int, default=4)
    parser.add_argument("--patch_len", type=int, default=25)
    parser.add_argument("--use_freq", action="store_true")
    parser.add_argument("--freq_feature", type=str, choices=["logmag", "mag"], default="logmag")
    parser.add_argument("--model_type", type=str, choices=["BA_PatchTST", "BA_PatchTST_CA", "PatchTST"], default="BA_PatchTST")
    parser.add_argument("--cascade_mode", type=str, choices=["joint", "detach"], default="joint")
    parser.add_argument("--freeform_loss", type=str, choices=["concat", "segment"], default="segment")
    parser.add_argument("--seg_w", type=float, nargs=4, default=[1.0, 1.0, 1.0, 1.0])

    parser.add_argument("--weights_dir", type=str, default="./models")
    parser.add_argument("--dataset_file", type=str, default="../../dataset/freeform_data.mat")
    parser.add_argument("--var_name", type=str, default="test")
    parser.add_argument("--gt_index", type=int, default=1000)
    parser.add_argument("--save_path", type=str, default="./figs/sample_pred.png")

    # FFT display band (wavelength in nm -> frequency in THz)
    parser.add_argument("--wl_min_nm", type=float, default=600.0)
    parser.add_argument("--wl_max_nm", type=float, default=1200.0)

    parser.add_argument("--total_time_fs", type=float, default=200.0,
                        help="Total time window (fs) for the full sequence, used to scale FFT frequency axis.")

    parser.add_argument("--substrate_time_file", type=str, default="../../dataset/substrate_time.txt",
                        help="Time-domain substrate reference; its rFFT is used as R(w) in S(w)=Y/R.")

    # 如果你确实想缩放信号幅度（比如数据单位很大），建议 reference 也一起缩放
    parser.add_argument("--signal_scale", type=float, default=1.0,
                        help="Multiply ALL time signals (including substrate reference) by this factor before FFT. "
                             "Keep 1.0 if unsure.")
    args = parser.parse_args()

    set_seed(args.seed)

    pin_memory = torch.cuda.is_available() if args.pin_memory is None else args.pin_memory
    persistent_workers = True if (args.num_workers and args.num_workers > 0) else False

    # Data
    cwd = os.getcwd()
    dir_path = os.path.join(cwd, args.dataset_file)
    dataset = EMDataset(dir_path, args.var_name, args.var_name,
                        transform=transforms.ToTensor(), dataset='Freeform')

    dataloader = torch.utils.data.DataLoader(
        dataset,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        shuffle=False,
        pin_memory=pin_memory,
        persistent_workers=persistent_workers
    )

    # Models (4 stages, total predict 2000 from input 750 in your code)
    input_dim = 3
    if args.model_type == "BA_PatchTST_CA":
        Builder = BA_PatchTST_CA.Patchtst 
    elif args.model_type == "PatchTST":
        Builder = PatchTST.Patchtst 
    elif args.model_type == "BA_PatchTST":
        Builder = BA_PatchTST.Patchtst 
    else:
        raise ValueError(f"Invalid model type: {args.model_type}")

    model1 = Builder(input_dim, args.patch_len, args.d_model, args.num_heads, args.ff_dim, args.num_layers, 200, 400).to(device)
    model2 = Builder(input_dim, args.patch_len, args.d_model, args.num_heads, args.ff_dim, args.num_layers, 200, 200).to(device)
    model3 = Builder(input_dim, args.patch_len, args.d_model, args.num_heads, args.ff_dim, args.num_layers, 200, 200).to(device)
    model4 = Builder(input_dim, args.patch_len, args.d_model, args.num_heads, args.ff_dim, args.num_layers, 200, 200).to(device)

    def _adapt_state_dict_for_ca(sd):
        key = 'position_encoding.position_embedding'
        if key in sd:
            p = sd[key]
            if hasattr(p, "dim") and p.dim() == 3 and p.shape[-1] != 1:
                sd = dict(sd)
                sd[key] = p.unsqueeze(-1)
        return sd

    # Load weights
    sd1 = torch.load(os.path.join(args.weights_dir, 'FF_model1.ckpt'), weights_only=True)
    sd2 = torch.load(os.path.join(args.weights_dir, 'FF_model2.ckpt'), weights_only=True)
    sd3 = torch.load(os.path.join(args.weights_dir, 'FF_model3.ckpt'), weights_only=True)
    sd4 = torch.load(os.path.join(args.weights_dir, 'FF_model4.ckpt'), weights_only=True)
    if args.model_type == "BA_PatchTST_CA":
        sd1, sd2, sd3, sd4 = _adapt_state_dict_for_ca(sd1), _adapt_state_dict_for_ca(sd2), _adapt_state_dict_for_ca(sd3), _adapt_state_dict_for_ca(sd4)

    model1.load_state_dict(sd1, strict=False)
    model2.load_state_dict(sd2, strict=False)
    model3.load_state_dict(sd3, strict=False)
    model4.load_state_dict(sd4, strict=False)
    model1.eval(); model2.eval(); model3.eval(); model4.eval()

    criterion = nn.MSELoss()

    # ---- inference one sample ----
    with torch.no_grad():
        dataset_len = len(dataset)
        clamped_idx = int(np.clip(args.gt_index, 0, dataset_len - 1))
        target_batch_idx = clamped_idx // args.batch_size
        inbatch_idx = clamped_idx % args.batch_size
        print(f"[DATA] var='{args.var_name}', sample idx={clamped_idx} (batch {target_batch_idx}, pos {inbatch_idx})")

        ori_data = None
        for bi, batch in enumerate(dataloader):
            if bi == target_batch_idx:
                ori_data = batch
                break
        if ori_data is None:
            raise RuntimeError(f"Failed to fetch batch {target_batch_idx} from dataloader.")
        print(f"[DATA] batch shape: {ori_data.shape}")

        ori_data = ori_data[inbatch_idx:inbatch_idx+1]  # [1, C, 2500]

        data = ori_data[:, :, :400].permute(0, 2, 1).to(device)          # [1, 400, 3]
        targets = ori_data[:, :, 400:1200].permute(0, 2, 1).to(device)   # [1, 800, 3]

        output1 = model1(data)

        if args.cascade_mode == "detach":
            output2 = model2(output1.detach())
        else:
            output2 = model2(output1)

        output3 = model3(output2)
        output4 = model4(output3.detach() if args.cascade_mode == "detach" else output3)

        output = torch.cat((output1, output2, output3, output4), dim=1)  # [1, 2000, 3]

        # segment metrics
        t1 = targets[:, 0:200, :]
        t2 = targets[:, 200:400, :]
        t3 = targets[:, 400:600, :]
        t4 = targets[:, 600:800, :]
        l1 = criterion(output1, t1)
        l2 = criterion(output2, t2)
        l3 = criterion(output3, t3)
        l4 = criterion(output4, t4)
        loss_concat = criterion(output, targets)

        if args.freeform_loss == "concat":
            loss_used = loss_concat
        else:
            w1, w2, w3, w4 = (float(x) for x in args.seg_w)
            wsum = (w1 + w2 + w3 + w4) if (w1 + w2 + w3 + w4) != 0 else 1.0
            loss_used = (w1 * l1 + w2 * l2 + w3 * l3 + w4 * l4) / wsum

        print(
            f"[LOSS] used={loss_used.item():.4f} | concat={loss_concat.item():.4f} "
            f"(L1:{l1.item():.4f} L2:{l2.item():.4f} L3:{l3.item():.4f} L4:{l4.item():.4f})"
        )

    pred_np = output[0].detach().cpu().numpy()      # [2000, 3]
    tgt_np = targets[0].detach().cpu().numpy()      # [2000, 3]
    title = f"Freeform {args.model_type} ({args.cascade_mode}) | sample#{clamped_idx}"
    plot_and_save(pred_np, tgt_np, args.save_path, title=title)
    print(f"Saved time-domain pred vs target: {args.save_path}")

    # ---- dt from total_time_fs ----
    full_len_for_dt = int(ori_data.shape[-1])  # usually 2500
    if args.total_time_fs is None or float(args.total_time_fs) <= 0:
        raise ValueError("total_time_fs must be > 0 for correct frequency axis in THz.")
    dt_s = (float(args.total_time_fs) * 1e-15) / max(1, (full_len_for_dt - 1))
    nyq_THz = (0.5 / dt_s) / 1e12
    df_THz = (1.0 / (full_len_for_dt * dt_s)) / 1e12
    print(f"[FFT] total_time_fs={args.total_time_fs:.2f} fs, N={full_len_for_dt}, dt={dt_s*1e15:.4f} fs, Nyq={nyq_THz:.1f} THz, df={df_THz:.6f} THz")

    # wavelength band -> frequency band (THz)
    fmin_THz = c0 / (float(args.wl_max_nm) * 1e-9) / 1e12
    fmax_THz = c0 / (float(args.wl_min_nm) * 1e-9) / 1e12
    band_THz = (min(fmin_THz, fmax_THz), max(fmin_THz, fmax_THz))
    print(f"[FFT] Display band: {args.wl_min_nm:.0f}-{args.wl_max_nm:.0f} nm -> {band_THz[0]:.1f}-{band_THz[1]:.1f} THz")

    # ---- build full-length signals: input + zero / pred_tail / target_tail ----
    full_len = int(ori_data.shape[-1])  # 2500
    pred_len = int(pred_np.shape[0])    # 2000
    # input_len = full_len - pred_len     # 500
    input_len = 400
    if input_len <= 0:
        raise RuntimeError(f"Invalid lengths: full_len={full_len}, pred_len={pred_len} -> input_len={input_len}")

    # ori_data: [1, C, Tfull] -> [Tfull, C]
    full_np = ori_data[0].detach().cpu().numpy().transpose(1, 0)
    head = full_np[:input_len, :]  # [500, 3]
    head1 = full_np[:500, :]
    zeros_tail = np.zeros((full_len - head.shape[0], full_np.shape[1]), dtype=head.dtype)
    zeros_tail_pred = np.zeros((full_len - pred_len - input_len, full_np.shape[1]), dtype=head.dtype)

    sig_zero = np.concatenate([head, zeros_tail[:, :]], axis=0)   # [2500,3]
    sig_pred = np.concatenate([head, pred_np[:, :]], axis=0)      # [2500,3]
    sig_pred = np.concatenate([sig_pred, zeros_tail_pred[:, :]], axis=0)      # [2500,3]
    sig_tgt  = np.concatenate([head, tgt_np[:, :]], axis=0)       # [2500,3]
    sig_tgt = np.concatenate([sig_tgt, zeros_tail_pred[:, :]], axis=0)       # [2500,3]

    # optional scaling: scale BOTH sample signals and substrate ref consistently
    scale = float(args.signal_scale)
    sig_zero *= scale/10
    sig_pred *= scale/10
    sig_tgt  *= scale/10

    # ---- load substrate reference R(f) on same grid ----
    total_time_fs_val = float(args.total_time_fs)
    ref_fft = load_ref_fft_from_time_file(
        args.substrate_time_file,
        target_len=full_len,
        total_time_fs=total_time_fs_val,
        detrend=True,
        apply_window=False
    )
    # scale reference consistently
    ref_fft *= scale

    # ---- plot S-parameter ----
    sparam_path = os.path.splitext(args.save_path)[0] + "_sparam.png"
    plot_sparam_multi_and_save(
        signals_y=[
            ("input + zero_padding", sig_zero),
            ("input + pred_tail", sig_pred),
            ("input + target_tail", sig_tgt),
        ],
        ref_fft=ref_fft,
        save_path=sparam_path,
        dt_s=dt_s,
        freq_band_THz=band_THz,
        title=title + f" | S-parameter (N={full_len})",
        normalize_transmission=False,
        unwrap_phase=True,
        detrend_linear_phase=False,
        phase_wrap=True,
    )
    print(f"Saved S-parameter figure: {sparam_path}")


if __name__ == "__main__":
    import multiprocessing as mp
    try:
        mp.set_start_method("spawn", force=True)
    except RuntimeError:
        pass
    main()