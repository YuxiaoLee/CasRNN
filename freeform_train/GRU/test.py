import os
import sys
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

import argparse
import random
import torch
from torch import nn
from torch.utils.data import DataLoader
import numpy as np
import matplotlib.pyplot as plt
from tqdm import tqdm
from scipy.io import loadmat
from torchvision import transforms

from dataset_process.dataset_full_test_1 import EMDataset
from freeform_train.GRU.train import GRUSegmentModel, set_seed


device = "cuda" if torch.cuda.is_available() else "cpu"


def main():
    parser = argparse.ArgumentParser(description="GRU baseline test: 400 history + 3×200 future")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--num_workers", type=int, default=0)

    parser.add_argument("--mat_path", type=str, default="../../dataset/freeform_data.mat")
    parser.add_argument("--test_key", type=str, default="test")

    parser.add_argument("--input_dim", type=int, default=3)
    parser.add_argument(
        "--channel_prediction",
        type=int,
        default=0,
        choices=[0, 1, 2, 3],
        help="0: all channels; 1/2/3: only that channel (1-indexed).",
    )
    parser.add_argument("--hidden_size", type=int, default=256)
    parser.add_argument("--num_layers", type=int, default=2)

    parser.add_argument("--weights_dir", type=str, default="./models_gru")
    parser.add_argument("--sample_index", type=int, default=20)
    parser.add_argument("--save_path", type=str, default="./figs/sample_pred_gru.png")

    args = parser.parse_args()
    set_seed(args.seed)

    base_dir = os.path.dirname(os.path.abspath(__file__))
    mat_path = os.path.abspath(os.path.join(base_dir, args.mat_path))

    DATASET = "Freeform"
    test_time_ds = EMDataset(mat_path, args.test_key, "test", transform=transforms.ToTensor(), dataset=DATASET)

    pin_memory = torch.cuda.is_available()
    persistent = args.num_workers > 0
    test_loader = DataLoader(
        test_time_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=pin_memory,
        persistent_workers=persistent,
    )

    ch_pred = int(args.channel_prediction)
    input_dim = args.input_dim if ch_pred == 0 else 1

    model = GRUSegmentModel(input_dim=input_dim, hidden_size=args.hidden_size, num_layers=args.num_layers).to(device)
    ckpt_path = os.path.join(base_dir, args.weights_dir, "gru_freeform.ckpt")
    state = torch.load(ckpt_path, map_location=device)
    model.load_state_dict(state, strict=False)
    model.eval()

    criterion = nn.MSELoss()

    in_s, in_e, tg_s, tg_e = 0, 400, 400, 1200

    def _select_channel(x: torch.Tensor) -> torch.Tensor:
        if ch_pred == 0:
            return x
        return x[:, :, ch_pred - 1 : ch_pred]

    t_l1_sum = t_l2_sum = t_l3_sum = t_l4_sum = t_concat_sum = 0.0

    # 用于画单个样本
    sample_idx = None
    sample_inp = None
    sample_pred = None
    sample_tgt = None

    with torch.no_grad():
        for batch_idx, ori_data in enumerate(tqdm(test_loader, desc="[Test-GRU]")):
            ori_data = ori_data.to(device)

            data = ori_data[:, :, in_s:in_e].permute(0, 2, 1)      # [B, 400, C]
            targets = ori_data[:, :, tg_s:tg_e].permute(0, 2, 1)   # [B, 800, C]

            t1 = targets[:, 0:200, :]
            t2 = targets[:, 200:400, :]
            t3 = targets[:, 400:600, :]
            t4 = targets[:, 600:800, :]

            ctx1 = _select_channel(data)
            out1 = model(ctx1, out_len=200)

            out2 = model(out1, out_len=200)

            out3 = model(out2, out_len=200)

            out4 = model(out3, out_len=200)

            out_full = torch.cat((out1, out2, out3, out4), dim=1)

            o1, t1c = _select_channel(out1), _select_channel(t1)
            o2, t2c = _select_channel(out2), _select_channel(t2)
            o3, t3c = _select_channel(out3), _select_channel(t3)
            o4, t4c = _select_channel(out4), _select_channel(t4)
            of, tf = _select_channel(out_full), _select_channel(targets)

            t_l1_sum += criterion(o1, t1c).item()
            t_l2_sum += criterion(o2, t2c).item()
            t_l3_sum += criterion(o3, t3c).item()
            t_l4_sum += criterion(o4, t4c).item()
            t_concat_sum += criterion(of, tf).item()

            # 记录指定样本用于画图
            if sample_idx is None:
                dataset_len = len(test_time_ds)
                clamped = int(np.clip(args.sample_index, 0, dataset_len - 1))
                sample_batch_idx = clamped // args.batch_size
                inbatch_idx = clamped % args.batch_size
                sample_idx = (sample_batch_idx, inbatch_idx)

            if sample_idx is not None and batch_idx == sample_idx[0]:
                bi = sample_idx[1]
                # 恢复原始多通道数据用于绘图（不裁通道）
                full_inp = ori_data[bi : bi + 1, :, in_s:in_e].permute(0, 2, 1)   # [1, 400, C]
                full_tgt = ori_data[bi : bi + 1, :, tg_s:tg_e].permute(0, 2, 1)   # [1, 800, C]
                # 对应的预测 (已经是可能降维后的 of / tf)。如果只看单通道就用 of/tf。
                sample_inp = full_inp[0].detach().cpu().numpy()   # [400, C]
                sample_tgt = full_tgt[0].detach().cpu().numpy()   # [800, C]
                sample_pred = of[bi : bi + 1][0].detach().cpu().numpy()  # [800, C or 1]

    n = max(batch_idx + 1, 1)
    print(
        f"[Test-GRU] concat={t_concat_sum/n:.6f} "
        f"(L1={t_l1_sum/n:.6f}, L2={t_l2_sum/n:.6f}, L3={t_l3_sum/n:.6f}, L4={t_l4_sum/n:.6f})"
    )

    # ---- 画时间域预测图 ----
    if sample_inp is not None and sample_pred is not None and sample_tgt is not None:
        os.makedirs(os.path.dirname(os.path.join(os.path.dirname(os.path.abspath(__file__)), args.save_path)), exist_ok=True)
        inp = sample_inp
        pred = sample_pred
        tgt = sample_tgt
        T_out, C = pred.shape
        fig, axes = plt.subplots(C, 1, figsize=(12, 3.0 * C), sharex=True, squeeze=False)
        x_in = np.arange(inp.shape[0])
        x_tg = np.arange(inp.shape[0], inp.shape[0] + T_out)
        ch_labels = ["Sxx", "Sxy", "Syy"]
        for c in range(C):
            ax = axes[c, 0]
            ax.plot(x_in, inp[:, c], label="Input (0-400)", color="tab:green", linewidth=1.0, alpha=0.8)
            ax.plot(x_tg, tgt[:, c], label="Target (400-1200)", color="tab:blue", linewidth=1.2)
            ax.plot(x_tg, pred[:, c], label="Pred", color="tab:orange", linewidth=1.2, alpha=0.9)
            label = ch_labels[c] if c < len(ch_labels) else f"ch{c}"
            ax.set_ylabel(label)
            ax.grid(True, alpha=0.3)
            if c == 0:
                ax.set_title("GRU Freeform Prediction (time-domain)")
            if c == C - 1:
                ax.set_xlabel("time index")
            if c == 0:
                ax.legend(loc="upper right")
        fig.tight_layout()
        save_abs = os.path.abspath(os.path.join(os.path.dirname(__file__), args.save_path))
        fig.savefig(save_abs, dpi=150)
        plt.close(fig)
        print(f"[Plot] saved GRU time prediction figure to: {save_abs}")


if __name__ == "__main__":
    main()

