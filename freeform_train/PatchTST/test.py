import os
import sys
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..','..')))
import torch.onnx
from torchvision import transforms
from torch import nn
from dataset_process.dataset_full_test_1 import EMDataset
import matplotlib.pyplot as plt
from model import BA_PatchTST_CA, PatchTST, PatchTST_CA
from utils.fft_sparam import (
    load_x_uniform_from_file,
    build_sparam_from_data,
)
from scipy.io import loadmat
import random
import numpy as np
from tqdm import tqdm
import argparse

device = 'cuda' if torch.cuda.is_available() else 'cpu'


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


def main():
    parser = argparse.ArgumentParser(description="BA_PatchTST Freeform Test + Visualization")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--num_workers", type=int, default=0)
    parser.add_argument("--model_type", type=str, choices=["PatchTST", "PatchTST_CA"], default="PatchTST")
    parser.add_argument("--pin_memory", action="store_true")
    parser.add_argument("--no_pin_memory", dest="pin_memory", action="store_false")
    parser.set_defaults(pin_memory=None)
    parser.add_argument("--d_model", type=int, default=256)
    parser.add_argument("--num_heads", type=int, default=16)
    parser.add_argument("--ff_dim", type=int, default=512)
    parser.add_argument("--num_layers", type=int, default=4)
    parser.add_argument("--patch_len", type=int, default=16)
    parser.add_argument("--weights_dir", type=str, default="./models")
    parser.add_argument("--dataset_file", type=str, default="../../dataset/freeform_data.mat")
    parser.add_argument("--var_name", type=str, default="train")
    parser.add_argument("--save_path", type=str, default="./figs/sample_pred.png")
    # optional FFT compare args
    parser.add_argument("--x_fs_file", type=str, default="../../dataset/input_fs.txt")
    parser.add_argument("--gt_mat_file", type=str, default="../../dataset/raw_data/raw_data/raw_data.mat")
    parser.add_argument("--gt_data_var", type=str, default="data")
    parser.add_argument("--gt_amp_var", type=str, default="amplitude")
    parser.add_argument("--gt_phase_var", type=str, default="phase")
    parser.add_argument("--gt_freq_var", type=str, default="frequencies_thz")
    parser.add_argument("--wl_min_nm", type=float, default=600.0)
    parser.add_argument("--wl_max_nm", type=float, default=1200.0)
    parser.add_argument("--n_wl", type=int, default=61)
    parser.add_argument("--gt_test_offset", type=int, default=50000)
    parser.add_argument("--gt_index", type=int, default=0)
    parser.add_argument("--ch_idx", type=int, default=0)
    args = parser.parse_args()

    set_seed(args.seed)

    pin_memory = torch.cuda.is_available() if args.pin_memory is None else args.pin_memory
    persistent_workers = True if (args.num_workers and args.num_workers > 0) else False

    # Data
    cwd = os.getcwd()
    dir_path = os.path.join(cwd, args.dataset_file)
    dataset = EMDataset(dir_path, args.var_name, args.var_name, transform=transforms.ToTensor(), dataset='Freeform')
    dataloader = torch.utils.data.DataLoader(
        dataset,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        shuffle=False,
        pin_memory=pin_memory,
        persistent_workers=persistent_workers
    )

    # Models (4 stacked windows = 500 each -> total 2000)
    input_dim = 3
    if args.model_type == "PatchTST":
        model1 = PatchTST.Patchtst(input_dim, args.patch_len, args.d_model, args.num_heads, args.ff_dim, args.num_layers, 250, 500).to(device)
        model2 = PatchTST.Patchtst(input_dim, args.patch_len, args.d_model, args.num_heads, args.ff_dim, args.num_layers, 250, 250).to(device)
        model3 = PatchTST.Patchtst(input_dim, args.patch_len, args.d_model, args.num_heads, args.ff_dim, args.num_layers, 500, 500).to(device)
        model4 = PatchTST.Patchtst(input_dim, args.patch_len, args.d_model, args.num_heads, args.ff_dim, args.num_layers, 1000, 500).to(device)
    elif args.model_type == "PatchTST_CA":
        model1 = PatchTST_CA.Patchtst(input_dim, args.patch_len, args.d_model, args.num_heads, args.ff_dim, args.num_layers, 250, 500).to(device)
        model2 = PatchTST_CA.Patchtst(input_dim, args.patch_len, args.d_model, args.num_heads, args.ff_dim, args.num_layers, 250, 250).to(device)
        model3 = PatchTST_CA.Patchtst(input_dim, args.patch_len, args.d_model, args.num_heads, args.ff_dim, args.num_layers, 500, 500).to(device)
        model4 = PatchTST_CA.Patchtst(input_dim, args.patch_len, args.d_model, args.num_heads, args.ff_dim, args.num_layers, 1000, 500).to(device)

    # Load weights
    sd1 = torch.load(os.path.join(args.weights_dir, 'FF_model1.ckpt'), weights_only=True)
    sd2 = torch.load(os.path.join(args.weights_dir, 'FF_model2.ckpt'), weights_only=True)
    sd3 = torch.load(os.path.join(args.weights_dir, 'FF_model3.ckpt'), weights_only=True)
    sd4 = torch.load(os.path.join(args.weights_dir, 'FF_model4.ckpt'), weights_only=True)
    model1.load_state_dict(sd1, strict=False)
    model2.load_state_dict(sd2, strict=False)
    model3.load_state_dict(sd3, strict=False)
    model4.load_state_dict(sd4, strict=False)
    model1.eval(); model2.eval(); model3.eval(); model4.eval()
    criterion = nn.MSELoss()
    # Inference one batch
    with torch.no_grad():
        ori_data = next(iter(dataloader))
        # slices consistent with training: input 0:500 -> predict 500:2500
        data = ori_data[:, :, 0:500].permute(0, 2, 1).to(device)        # [B, 500, 3]
        targets = ori_data[:, :, 500:2500].permute(0, 2, 1).to(device)   # [B, 2000, 3]
        output1 = model1(data)
        output2 = model2(output1)
        data1 = torch.cat((output1,output2),dim=1)
        output3 = model3(data1)
        output4 = model4(output3)
        output = torch.cat((output1, output2, output3, output4), dim=1)
        loss = criterion(output, targets)
        print(f"Single Sample Loss: {loss.item():.4f}")


    # Pick first sample and plot
    pred_np = output[0].detach().cpu().numpy()      # [T, C]
    tgt_np = targets[0].detach().cpu().numpy()      # [T, C]
    title = "Freeform PatchTST | sample#0"
    plot_and_save(pred_np, tgt_np, args.save_path, title=title)
    print(f"Saved figure to: {args.save_path}")

    # ----- FFT-based S-parameter recovery and plotting (aligned with BA version) -----
    try:
        # construct full y(t)
        ch = max(0, min(args.ch_idx, pred_np.shape[1]-1))
        y_head = ori_data[0, ch, :500].detach().cpu().numpy()
        y_tail = pred_np[:, ch]
        y_time = np.concatenate([y_head, y_tail], axis=0)
        # load x_uniform and dt
        x_uniform, t_seconds = load_x_uniform_from_file(args.x_fs_file, target_len=len(y_time))
        dt_s = float(np.mean(np.diff(t_seconds)))
        # frequency axis for FFT (Hz->THz)
        N = len(y_time)
        freq_axis_THz = np.fft.fftfreq(N, d=dt_s) / 1e12
        # load GT S(f)
        mat = loadmat(args.gt_mat_file)
        sidx = int(args.gt_test_offset) + int(args.gt_index)
        if args.gt_data_var in mat:
            data_raw = np.asarray(mat[args.gt_data_var])
            frequencies_thz, s_complex = build_sparam_from_data(
                data=data_raw, sample_idx=sidx, chan_idx=ch,
                wl_min_nm=args.wl_min_nm, wl_max_nm=args.wl_max_nm, n_wl=args.n_wl
            )
        else:
            amp_gt = np.asarray(mat[args.gt_amp_var])
            phase_gt = np.asarray(mat[args.gt_phase_var])
            frequencies_thz = np.asarray(mat[args.gt_freq_var]).squeeze()
            if amp_gt.ndim == 3:
                s_complex = amp_gt[sidx, ch] * np.exp(1j * phase_gt[sidx, ch])
            else:
                s_complex = amp_gt[sidx] * np.exp(1j * phase_gt[sidx])
        # Your original method: direct ratio with band-based thresholding
        y_time_c = y_time.astype(np.complex128)/100
        x_uniform_c = x_uniform.astype(np.complex128)
        Y_recover = np.fft.fftshift(np.fft.fft(y_time_c))
        X_f_full = np.fft.fftshift(np.fft.fft(x_uniform_c))
        S_recover = np.zeros_like(Y_recover, dtype=np.complex128)
        freq_shifted = np.fft.fftshift(freq_axis_THz)
        fmin_meas = float(np.min(frequencies_thz))
        fmax_meas = float(np.max(frequencies_thz))
        print(f"\n=== S(f) Recovery Diagnostics (PatchTST) ===")
        print(f"Measurement band: {fmin_meas:.1f} - {fmax_meas:.1f} THz")
        mask_band = (np.abs(freq_shifted) >= fmin_meas) & (np.abs(freq_shifted) <= fmax_meas)
        X_in_band = np.abs(X_f_full[mask_band])
        X_total = np.abs(X_f_full)
        print(f"|X(f)| in band: max={np.max(X_in_band):.3e}, mean={np.mean(X_in_band):.3e}")
        print(f"|X(f)| total:   max={np.max(X_total):.3e}, mean={np.mean(X_total):.3e}")
        X_max_in_band = np.max(X_in_band) if X_in_band.size > 0 else np.max(X_total)
        thresh = 0.01 * X_max_in_band
        valid_mask = np.abs(X_f_full) > thresh
        S_recover[valid_mask] = Y_recover[valid_mask] / X_f_full[valid_mask]
        print(f"Valid points for recovery: {np.sum(valid_mask)} / {len(valid_mask)}")
        # use only positive frequencies
        mask_pos = freq_shifted >= 0
        freq_fft = freq_shifted[mask_pos]
        S_fft = S_recover[mask_pos]
        X_pos = X_f_full[mask_pos]
        in_meas_band = (freq_fft >= fmin_meas) & (freq_fft <= fmax_meas)
        # validity by input magnitude relative to band max in band
        band_max = np.max(np.abs(X_pos[in_meas_band])) if np.any(in_meas_band) else np.max(np.abs(X_pos))
        thresh = 0.01 * band_max
        amp_X = np.abs(X_pos)
        mask_valid = amp_X > thresh
        mask = in_meas_band & mask_valid
        if not np.any(mask):
            print("WARNING: No valid points in overlapping frequency band for comparison")
        else:
            freq_fft_v = freq_fft[mask]
            S_fft_v = S_fft[mask]
            # interpolate GT onto freq_fft_v
            from scipy.interpolate import interp1d
            f_real = interp1d(frequencies_thz, s_complex.real, kind='linear', fill_value="extrapolate", bounds_error=False)
            f_imag = interp1d(frequencies_thz, s_complex.imag, kind='linear', fill_value="extrapolate", bounds_error=False)
            S_theory = f_real(freq_fft_v) + 1j * f_imag(freq_fft_v)
            # plot
            plt.figure(figsize=(12, 8))
            plt.subplot(2, 1, 1)
            plt.plot(freq_fft_v, np.abs(S_theory), 'k-', label='GT |S(f)|', linewidth=2)
            plt.plot(freq_fft_v, np.abs(S_fft_v), 'r--', label='Recovered |S(f)|', linewidth=1.5, alpha=0.8)
            plt.xlabel('Frequency (THz)'); plt.ylabel('Magnitude'); plt.title('S-parameter Magnitude (PatchTST)'); plt.legend(); plt.grid(True)
            plt.subplot(2, 1, 2)
            plt.plot(freq_fft_v, np.angle(S_theory), 'k-', label='GT Phase', linewidth=2)
            plt.plot(freq_fft_v, np.angle(S_fft_v), 'r--', label='Recovered Phase', linewidth=1.5, alpha=0.8)
            plt.xlabel('Frequency (THz)'); plt.ylabel('Phase (rad)'); plt.title('S-parameter Phase (PatchTST)'); plt.legend(); plt.grid(True)
            plt.tight_layout()
            sparam_path = os.path.splitext(args.save_path)[0] + "_sparam.png"
            os.makedirs(os.path.dirname(sparam_path), exist_ok=True)
            plt.savefig(sparam_path, dpi=150)
            plt.close()
            print(f"Saved S-parameter figure: {sparam_path}")
            # errors
            rel_err = np.linalg.norm(S_fft_v - S_theory) / (np.linalg.norm(S_theory) + 1e-12)
            amp_mse = float(np.mean((np.abs(S_fft_v) - np.abs(S_theory))**2))
            dphi = np.angle(S_fft_v * np.conj(S_theory))
            phase_mse = float(np.mean(dphi**2))
            print(f"Relative error ||S_rec - S|| / ||S|| = {rel_err:.3e}")
            print(f"Mean amplitude error: {np.mean(np.abs(np.abs(S_fft_v) - np.abs(S_theory))):.4f}")
            print(f"Mean phase error: {np.mean(np.abs(dphi)):.4f} rad ({np.rad2deg(np.mean(np.abs(dphi))):.2f} deg)")
            print(f"[FFT] amp MSE: {amp_mse:.6e}, phase MSE: {phase_mse:.6e} (rad^2)")
    except Exception as e:
        print(f"[FFT][WARN] Skipped FFT recover/plot: {e}")


if __name__ == "__main__":
    import multiprocessing as mp
    try:
        mp.set_start_method("spawn", force=True)
    except RuntimeError:
        pass
    main()

