"""
Check script: load one batch, run model forward, compute time loss + RFFT magnitude loss,
and optionally plot time-domain and frequency-domain (magnitude) pred vs target.
Run from freeform_train/Stru+time/ e.g.:
  python check_rfft.py --save_dir ./models_time_img
"""
import os
import sys
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')))

import argparse
import random
import numpy as np
import torch
from torch import nn
from torchvision import transforms
from torch.utils.data import DataLoader, random_split
from scipy.io import loadmat
import matplotlib.pyplot as plt

from dataset_process.dataset_full_test_1 import EMDataset
from model.Dual_patchtst import StagewiseTimeImgModel, PatchTST_Time_UseImgToken

device = 'cuda' if torch.cuda.is_available() else 'cpu'

# Data slices (same as train)
in_s, in_e, tg_s, tg_e = (0, 400, 400, 1200)


def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def rfft_magnitude_loss(pred: torch.Tensor, target: torch.Tensor, criterion, time_dim: int = 1):
    """RFFT magnitude loss: pred/target [B, T, C] -> rfft along time_dim -> loss on magnitude."""
    pred_fft = torch.fft.rfft(pred, dim=time_dim)
    target_fft = torch.fft.rfft(target, dim=time_dim)
    return criterion(pred_fft.abs(), target_fft.abs())


class TimeImgWrapper(torch.utils.data.Dataset):
    def __init__(self, time_dataset, img_array: np.ndarray, img_norm="minmax"):
        super().__init__()
        self.time_ds = time_dataset
        img = np.asarray(img_array, dtype=np.float32)
        if img.ndim == 3:
            img = img[:, None, :, :]
        elif img.ndim == 4 and img.shape[0] == img.shape[1]:
            n = img.shape[0]
            img = img[np.arange(n), np.arange(n), :, :].copy()[:, None, :, :]
        if img_norm == "minmax":
            flat = img.reshape(img.shape[0], -1)
            mn, mx = flat.min(axis=1, keepdims=True), flat.max(axis=1, keepdims=True)
            denom = (mx - mn)
            denom[denom < 1e-6] = 1.0
            mn = mn.reshape(-1, 1, 1, 1)
            denom = denom.reshape(-1, 1, 1, 1)
            img = (img - mn) / denom
        self.img = torch.from_numpy(img)
        assert len(self.time_ds) == self.img.shape[0]

    def __len__(self):
        return len(self.time_ds)

    def __getitem__(self, idx):
        return self.time_ds[idx], self.img[idx]


def main():
    parser = argparse.ArgumentParser(description="Check RFFT loss on one batch")
    parser.add_argument("--mat_path", type=str, default='../../dataset/freeform_data.mat')
    parser.add_argument("--train_key", type=str, default="train")
    parser.add_argument("--img_norm", type=str, choices=["none", "minmax"], default="minmax")
    parser.add_argument("--train_ratio", type=float, default=0.9)
    parser.add_argument("--save_dir", type=str, default="./models_time_img")
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--sample_idx", type=int, default=0, help="Which sample in batch to plot (0-based)")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--no_plot", action="store_true", help="Skip saving plots")
    parser.add_argument("--plot_dir", type=str, default="./figs", help="Where to save check_rfft plots")
    parser.add_argument("--dt_fs", type=float, default=0.1, help="Sampling interval in fs (for frequency axis)")
    parser.add_argument("--freq_min_thz", type=float, default=250.0, help="Display frequency band min (THz)")
    parser.add_argument("--freq_max_thz", type=float, default=500.0, help="Display frequency band max (THz)")

    # model (must match train)
    parser.add_argument("--input_dim", type=int, default=3)
    parser.add_argument("--patch_len", type=int, default=24)
    parser.add_argument("--stride", type=int, default=12)
    parser.add_argument("--d_model", type=int, default=256)
    parser.add_argument("--num_heads", type=int, default=8)
    parser.add_argument("--film_num_heads", type=int, default=None, help="FiLM heads; default=num_heads")
    parser.add_argument("--ff_dim", type=int, default=512)
    parser.add_argument("--time_layers", type=int, default=2)
    parser.add_argument("--fuse_layers", type=int, default=2)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--head_dropout", type=float, default=0.1)

    args = parser.parse_args()
    set_seed(args.seed)

    base_dir = os.path.dirname(os.path.abspath(__file__))
    mat_path = os.path.abspath(os.path.join(base_dir, args.mat_path))
    save_dir = os.path.abspath(os.path.join(base_dir, args.save_dir))

    # ---- data ----
    m = loadmat(mat_path)
    if "img_train" not in m:
        raise RuntimeError("mat missing img_train")
    full_time_ds = EMDataset(mat_path, args.train_key, 'train', transform=transforms.ToTensor(), dataset="Freeform")
    full_ds = TimeImgWrapper(full_time_ds, m["img_train"], img_norm=args.img_norm)
    train_size = int(args.train_ratio * len(full_ds))
    val_size = len(full_ds) - train_size
    _, val_ds = random_split(full_ds, [train_size, val_size], generator=torch.Generator().manual_seed(args.seed))
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False)

    # ---- model (same as train) ----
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

    for k in range(1, 5):
        enc_path = os.path.join(save_dir, f"stage_img_encoder{k}.ckpt")
        if not os.path.isfile(enc_path):
            raise FileNotFoundError(f"Encoder checkpoint not found: {enc_path}")
        try:
            sd_enc = torch.load(enc_path, map_location=device, weights_only=True)
        except TypeError:
            sd_enc = torch.load(enc_path, map_location=device)
        shared.get_encoder_module(k).load_state_dict(sd_enc, strict=False)

    for k, mod in [(1, model1), (2, model2), (3, model3), (4, model4)]:
        path = os.path.join(save_dir, f"stage{k}.ckpt")
        if not os.path.isfile(path):
            raise FileNotFoundError(f"Checkpoint not found: {path}")
        try:
            ckpt = torch.load(path, map_location=device, weights_only=True)
        except TypeError:
            ckpt = torch.load(path, map_location=device)
        mod.load_state_dict(ckpt)

    for e in shared.img_encoders:
        e.eval()
    model1.eval()
    model2.eval()
    model3.eval()
    model4.eval()

    criterion = nn.HuberLoss()

    # ---- one batch ----
    batch = next(iter(val_loader))
    ori_data, img = batch[0].to(device), batch[1].to(device)
    data = ori_data[:, :, in_s:in_e].permute(0, 2, 1)
    targets = ori_data[:, :, tg_s:tg_e].permute(0, 2, 1)

    with torch.no_grad():
        img_tok1, img_tok2, img_tok3, img_tok4 = (shared.encode_img(img, k) for k in range(1, 5))
        out1 = model1(data, img_tok1)
        out2 = model2(out1, img_tok2)
        out3 = model3(out2, img_tok3)
        out4 = model4(out3, img_tok4)
        out = torch.cat((out1, out2, out3, out4), dim=1)

    loss_time = criterion(out, targets).item()
    loss_rfft = rfft_magnitude_loss(out/10, targets/10, criterion).item()

    print(f"[Check RFFT] Batch size={out.shape[0]}, out shape={out.shape}")
    print(f"  Time loss (Huber): {loss_time:.6f}")
    print(f"  RFFT magnitude loss (Huber on |FFT|): {loss_rfft:.6f}")

    if not args.no_plot:
        os.makedirs(os.path.join(base_dir, args.plot_dir), exist_ok=True)
        si = min(args.sample_idx, out.shape[0] - 1)
        T, C = out.shape[1], out.shape[2]
        dt_fs = float(args.dt_fs)
        dt_s = dt_fs * 1e-15  # fs -> seconds

        # Time: pred vs target, x-axis in fs (dt=0.1 fs)
        t_fs = np.arange(T, dtype=np.float64) * dt_fs
        fig, axes = plt.subplots(C, 1, figsize=(12, 3 * C), sharex=True)
        if C == 1:
            axes = [axes]
        for c in range(C):
            axes[c].plot(t_fs, targets[si, :, c].cpu().numpy(), label='Target', color='tab:blue', lw=1.2)
            axes[c].plot(t_fs, out[si, :, c].cpu().numpy(), label='Pred', color='tab:orange', lw=1.2, alpha=0.9)
            axes[c].set_ylabel(f'ch{c}')
            axes[c].legend(loc='upper right')
            axes[c].grid(True, alpha=0.3)
        axes[-1].set_xlabel('time (fs)')
        axes[0].set_title(f'Check RFFT — sample {si} (time, dt={dt_fs} fs)')
        fig.tight_layout()
        time_path = os.path.join(base_dir, args.plot_dir, "check_rfft_time.png")
        fig.savefig(time_path, dpi=150)
        plt.close(fig)
        print(f"  Saved time plot: {time_path}")

        # Freq: magnitude + phase, x-axis in THz, band 250–500 THz
        pred_fft = torch.fft.rfft(out[si:si+1]/10, dim=1)
        target_fft = torch.fft.rfft(targets[si:si+1]/10, dim=1)
        mag_pred = pred_fft[0].abs().cpu().numpy()
        mag_tgt = target_fft[0].abs().cpu().numpy()
        phase_pred = np.angle(pred_fft[0].cpu().numpy())
        phase_tgt = np.angle(target_fft[0].cpu().numpy())
        # unwrap for continuous phase
        phase_pred = np.unwrap(phase_pred, axis=0)
        phase_tgt = np.unwrap(phase_tgt, axis=0)

        freq_thz = np.fft.rfftfreq(T, d=dt_s) / 1e12
        f_min = min(args.freq_min_thz, args.freq_max_thz)
        f_max = max(args.freq_min_thz, args.freq_max_thz)
        mask = (freq_thz >= f_min) & (freq_thz <= f_max)
        freq_plot = freq_thz[mask]
        mag_pred_band = mag_pred[mask]
        mag_tgt_band = mag_tgt[mask]
        phase_pred_band = phase_pred[mask]
        phase_tgt_band = phase_tgt[mask]

        # Magnitude
        fig2, axes2 = plt.subplots(C, 1, figsize=(12, 3 * C), sharex=True)
        if C == 1:
            axes2 = [axes2]
        for c in range(C):
            axes2[c].plot(freq_plot, mag_tgt_band[:, c], label='|FFT Target|', color='tab:blue', lw=1.2)
            axes2[c].plot(freq_plot, mag_pred_band[:, c], label='|FFT Pred|', color='tab:orange', lw=1.2, alpha=0.9)
            axes2[c].set_ylabel(f'ch{c} magnitude')
            axes2[c].legend(loc='upper right')
            axes2[c].grid(True, alpha=0.3)
        axes2[-1].set_xlabel('Frequency (THz)')
        axes2[0].set_title(f'Check RFFT — sample {si} ({f_min:.0f}-{f_max:.0f} THz, dt={dt_fs} fs)')
        fig2.tight_layout()
        freq_path = os.path.join(base_dir, args.plot_dir, "check_rfft_magnitude.png")
        fig2.savefig(freq_path, dpi=150)
        plt.close(fig2)
        print(f"  Saved magnitude spectrum: {freq_path} ({f_min:.0f}-{f_max:.0f} THz)")

        # Phase (rad)
        fig3, axes3 = plt.subplots(C, 1, figsize=(12, 3 * C), sharex=True)
        if C == 1:
            axes3 = [axes3]
        for c in range(C):
            axes3[c].plot(freq_plot, phase_tgt_band[:, c], label='Phase Target', color='tab:blue', lw=1.2)
            axes3[c].plot(freq_plot, phase_pred_band[:, c], label='Phase Pred', color='tab:orange', lw=1.2, alpha=0.9)
            axes3[c].set_ylabel(f'ch{c} phase (rad)')
            axes3[c].legend(loc='upper right')
            axes3[c].grid(True, alpha=0.3)
        axes3[-1].set_xlabel('Frequency (THz)')
        axes3[0].set_title(f'Check RFFT — sample {si} phase ({f_min:.0f}-{f_max:.0f} THz)')
        fig3.tight_layout()
        phase_path = os.path.join(base_dir, args.plot_dir, "check_rfft_phase.png")
        fig3.savefig(phase_path, dpi=150)
        plt.close(fig3)
        print(f"  Saved phase spectrum: {phase_path} ({f_min:.0f}-{f_max:.0f} THz)")
        # Phase error in band (mean abs circular diff, rad)
        phase_diff = np.angle(np.exp(1j * (phase_pred_band - phase_tgt_band)))
        phase_mae = np.abs(phase_diff).mean()
        print(f"  Phase MAE in band (rad): {phase_mae:.4f}")


if __name__ == "__main__":
    main()
