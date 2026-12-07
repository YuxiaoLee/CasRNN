"""
PINN test: load model, run on one sample, plot predicted vs target time signal.
"""
import os
import sys
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

import argparse
import numpy as np
import torch
from torch.utils.data import DataLoader
from torchvision import transforms
from scipy.io import loadmat
import matplotlib.pyplot as plt

from dataset_process.dataset_full_test_1 import EMDataset
from model.PINN_damped_osc import PINNDampedOsc

from train import _process_structure_array_batch, TimeImgWrapper, IMG_H, IMG_W

device = "cuda" if torch.cuda.is_available() else "cpu"


def main():
    parser = argparse.ArgumentParser(description="PINN test: plot predicted damped-osc signal vs target")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--mat_path", type=str, default="../../dataset/freeform_data.mat")
    parser.add_argument("--split", type=str, choices=["train", "test"], default="test")
    parser.add_argument("--img_norm", type=str, choices=["none", "minmax"], default="minmax")
    parser.add_argument("--n_modes", type=int, default=16)
    parser.add_argument("--n_channels", type=int, default=1)
    parser.add_argument("--seq_len", type=int, default=800, help="Predict 400-1200 segment (800 points)")
    parser.add_argument("--d_model", type=int, default=256)
    parser.add_argument("--hidden", type=int, default=512)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--channel_prediction", type=int, default=1, choices=[0, 1, 2, 3],
                        help="Must match train; 0: all channels, 1/2/3: that channel only")
    parser.add_argument("--weights_dir", type=str, default="./models_pinn")
    parser.add_argument("--sample_index", type=int, default=0)
    parser.add_argument("--save_path", type=str, default="./figs/sample_pred_pinn.png")
    parser.add_argument("--dt_fs", type=float, default=0.1, help="Time step in fs (must match train)")

    args = parser.parse_args()

    base_dir = os.path.dirname(os.path.abspath(__file__))
    mat_path = os.path.abspath(os.path.join(base_dir, args.mat_path))
    m = loadmat(mat_path)
    if "img_train" not in m or "img_test" not in m:
        raise RuntimeError("freeform_data.mat missing img_train/img_test.")
    img_arr = np.asarray(m["img_train"] if args.split == "train" else m["img_test"])
    if img_arr.ndim == 3 and img_arr.shape[2] in (50000, 10000) and img_arr.shape[0] not in (50000, 10000):
        img_arr = np.transpose(img_arr, (2, 0, 1))

    DATASET = "Freeform"
    time_ds = EMDataset(mat_path, args.split, args.split, transform=transforms.ToTensor(), dataset=DATASET)
    if img_arr.shape[0] != len(time_ds):
        raise ValueError(f"Image/split size mismatch: {img_arr.shape[0]} vs {len(time_ds)}")
    full_ds = TimeImgWrapper(time_ds, img_arr, img_norm=args.img_norm)
    dataloader = DataLoader(full_ds, batch_size=128, shuffle=False, num_workers=0)

    ch_pred = getattr(args, "channel_prediction", 0)
    n_channels = args.n_channels if ch_pred == 0 else 1

    ckpt_path = os.path.join(base_dir, args.weights_dir, "pinn.ckpt")
    if not os.path.isfile(ckpt_path):
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")
    state = torch.load(ckpt_path, map_location=device)
    state.pop("t_grid", None)

    # Infer n_modes from checkpoint so model shape matches (avoid size mismatch)
    if "head.3.weight" in state:
        out_dim = state["head.3.weight"].shape[0]
        # head out: n_channels * n_modes * 4
        inferred_n_modes = out_dim // (n_channels * 4)
        if inferred_n_modes * n_channels * 4 != out_dim:
            inferred_n_modes = args.n_modes
        else:
            args.n_modes = inferred_n_modes
            print(f"[Test] Using n_modes={args.n_modes} from checkpoint (head out_dim={out_dim})")

    model = PINNDampedOsc(
        n_modes=args.n_modes,
        n_channels=n_channels,
        seq_len=args.seq_len,
        d_model=args.d_model,
        hidden=args.hidden,
        dropout=args.dropout,
        use_cos=True,
        use_time_input=True,
        input_len=400,
        input_dim=n_channels,
        dt_fs=args.dt_fs,
        t_start_idx=400,
    ).to(device)
    # strict=False: t_grid was popped so we use model's own buffer (matches seq_len/dt_fs)
    model.load_state_dict(state, strict=False)
    model.eval()

    tg_s, tg_e = 400, 1200
    idx = min(max(0, args.sample_index), len(full_ds) - 1)
    batch_idx = idx // 128
    inbatch_idx = idx % 128
    batch = None
    for bi, (ori_data, img) in enumerate(dataloader):
        if bi == batch_idx:
            batch = (ori_data, img)
            break
    if batch is None:
        raise RuntimeError(f"Failed to get batch for sample index {idx}")

    ori_data, img = batch
    ori_data = ori_data[inbatch_idx : inbatch_idx + 1].to(device)
    img = img[inbatch_idx : inbatch_idx + 1].to(device)
    time_in = ori_data[:, :, 0:400].permute(0, 2, 1)
    if ch_pred != 0:
        time_in = time_in[:, :, ch_pred - 1 : ch_pred]
    if ori_data.shape[2] < tg_e:
        raise ValueError(f"Sample time length {ori_data.shape[2]} < {tg_e}; check data.")
    targets = ori_data[:, :, tg_s:tg_e].permute(0, 2, 1)
    if ch_pred != 0:
        targets = targets[:, :, ch_pred - 1 : ch_pred]

    with torch.no_grad():
        pred_signal = model.forward_signal(img, time_input=time_in)

    pred_np = pred_signal[0].cpu().numpy()
    tgt_np = targets[0].cpu().numpy()
    loss = float(((pred_signal - targets) ** 2).mean().item())
    print(f"[Sample {idx}] MSE = {loss:.6f}")

    C = pred_np.shape[1]
    fig, axes = plt.subplots(C, 1, figsize=(12, 3.2 * max(C, 1)), sharex=True, squeeze=False)
    x_tg = np.arange(pred_np.shape[0])
    ch_labels = ["Sxx", "Sxy", "Syy"]
    for c in range(C):
        ax = axes[c, 0]
        ax.plot(x_tg, tgt_np[:, c], label="Target", color="tab:blue", linewidth=1.2)
        ax.plot(x_tg, pred_np[:, c], label="PINN pred", color="tab:orange", linewidth=1.2, alpha=0.9)
        ax.set_ylabel(ch_labels[c] if c < len(ch_labels) else f"ch{c}")
        ax.grid(True, alpha=0.3)
        if c == 0:
            ax.set_title(f"PINN damped-osc (400-1200, 800 pts) | sample#{idx} | MSE={loss:.4f}")
            ax.legend(loc="upper right")
        if c == C - 1:
            ax.set_xlabel("time step")
    fig.tight_layout()
    os.makedirs(os.path.dirname(args.save_path), exist_ok=True)
    fig.savefig(args.save_path, dpi=150)
    plt.close(fig)
    print(f"Saved: {args.save_path}")


if __name__ == "__main__":
    main()
