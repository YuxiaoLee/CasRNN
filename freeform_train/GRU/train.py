import os
import sys
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

import argparse
import random
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, random_split
from torchvision import transforms
from tqdm import tqdm
from scipy.io import loadmat

from dataset_process.dataset_full_test_1 import EMDataset


device = "cuda" if torch.cuda.is_available() else "cpu"


def set_seed(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


class GRUSegmentModel(nn.Module):
    """
    Simple encoder-decoder GRU:
      - encoder: runs on context [B, T_in, C]
      - decoder: generates T_out steps, conditioned on encoder final hidden.
    """

    def __init__(self, input_dim: int, hidden_size: int = 256, num_layers: int = 2):
        super().__init__()
        self.input_dim = input_dim
        self.hidden_size = hidden_size
        self.num_layers = num_layers

        self.encoder = nn.GRU(
            input_size=input_dim,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
        )
        self.decoder = nn.GRU(
            input_size=input_dim,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
        )
        self.output_proj = nn.Linear(hidden_size, input_dim)

    def forward(self, context: torch.Tensor, out_len: int = 200) -> torch.Tensor:
        """
        context: [B, T_in, C]
        return:  [B, out_len, C]
        """
        bsz, _, _ = context.shape
        _, h = self.encoder(context)  # h: [num_layers, B, H]

        # use last context step as initial decoder input
        dec_in = context[:, -1:, :]  # [B, 1, C]
        outputs = []
        for _ in range(out_len):
            dec_out, h = self.decoder(dec_in, h)
            y = self.output_proj(dec_out)  # [B, 1, C]
            outputs.append(y)
            dec_in = y
        return torch.cat(outputs, dim=1)


def _tf_mix(pred: torch.Tensor, tgt: torch.Tensor, tf_ratio: float) -> torch.Tensor:
    """
    Teacher forcing mix between previous prediction and GT.
    pred, tgt: [B, T, C]
    """
    if tf_ratio <= 0.0:
        return pred.detach()
    if tf_ratio >= 1.0:
        return tgt.detach()
    mask = (torch.rand(pred.shape[0], 1, 1, device=pred.device) < tf_ratio).to(pred.dtype)
    return mask * tgt.detach() + (1.0 - mask) * pred.detach()


def main():
    parser = argparse.ArgumentParser(description="GRU baseline: 400 history + 3×200 future (400-200-200-200)")

    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--batch_size", type=int, default=128)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--lr", type=float, default=5e-4)
    parser.add_argument("--weight_decay", type=float, default=1e-6)
    parser.add_argument("--num_workers", type=int, default=0)

    parser.add_argument("--mat_path", type=str, default="../../dataset/freeform_data.mat")
    parser.add_argument("--train_key", type=str, default="train")
    parser.add_argument("--test_key", type=str, default="test")
    parser.add_argument("--train_ratio", type=float, default=0.8)

    parser.add_argument("--input_dim", type=int, default=3)
    parser.add_argument(
        "--channel_prediction",
        type=int,
        default=0,
        choices=[0, 1, 2, 3],
        help="0: 所有通道; 1/2/3: 只预测对应通道 (1-indexed)",
    )
    parser.add_argument("--hidden_size", type=int, default=256)
    parser.add_argument("--num_layers", type=int, default=2)

    parser.add_argument("--tf_ratio", type=float, default=0.0)
    parser.add_argument("--save_dir", type=str, default="./models_gru")
    parser.add_argument("--skip_test", action="store_true", default=False)

    args = parser.parse_args()
    set_seed(args.seed)

    base_dir = os.path.dirname(os.path.abspath(__file__))
    mat_path = os.path.abspath(os.path.join(base_dir, args.mat_path))
    os.makedirs(args.save_dir, exist_ok=True)
    logs_dir = os.path.join(base_dir, "logs_gru")
    os.makedirs(logs_dir, exist_ok=True)
    log_file = os.path.join(logs_dir, "loss_log.txt")

    m = loadmat(mat_path)
    DATASET = "Freeform"
    full_time_ds = EMDataset(mat_path, args.train_key, "train", transform=transforms.ToTensor(), dataset=DATASET)

    train_size = int(args.train_ratio * len(full_time_ds))
    val_size = len(full_time_ds) - train_size
    train_ds, val_ds = random_split(
        full_time_ds,
        [train_size, val_size],
        generator=torch.Generator().manual_seed(args.seed),
    )

    pin_memory = torch.cuda.is_available()
    persistent = args.num_workers > 0
    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=pin_memory,
        persistent_workers=persistent,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=pin_memory,
        persistent_workers=persistent,
    )

    ch_pred = int(args.channel_prediction)
    input_dim = args.input_dim if ch_pred == 0 else 1

    model = GRUSegmentModel(input_dim=input_dim, hidden_size=args.hidden_size, num_layers=args.num_layers).to(device)
    criterion = nn.L1Loss()
    mse_loss = nn.MSELoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    in_s, in_e, tg_s, tg_e = 0, 400, 400, 1200  # 与其它脚本对齐

    def _select_channel(x: torch.Tensor) -> torch.Tensor:
        # x: [B, T, C_all]
        if ch_pred == 0:
            return x
        return x[:, :, ch_pred - 1 : ch_pred]

    def _pred_tgt(pred: torch.Tensor, tgt: torch.Tensor):
        return _select_channel(pred), _select_channel(tgt)

    print(f"[GRU] input_dim={input_dim}, hidden={args.hidden_size}, layers={args.num_layers}")
    print(f"[Data] in=[{in_s}:{in_e}], target=[{tg_s}:{tg_e}] -> 400 history + 4×200 future")
    print(f"[Channel] predict={'all' if ch_pred == 0 else f'ch{ch_pred}'}")

    history = []
    best_val = float("inf")

    for epoch in range(args.epochs):
        model.train()
        train_loss_sum = 0.0
        seg1_sum = seg2_sum = seg3_sum = seg4_sum = 0.0

        pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{args.epochs} [Train-GRU]")
        for batch_idx, ori_data in enumerate(pbar):
            ori_data = ori_data.to(device)

            data = ori_data[:, :, in_s:in_e].permute(0, 2, 1)      # [B, 400, C]
            targets = ori_data[:, :, tg_s:tg_e].permute(0, 2, 1)   # [B, 800, C]

            t1 = targets[:, 0:200, :]
            t2 = targets[:, 200:400, :]
            t3 = targets[:, 400:600, :]
            t4 = targets[:, 600:800, :]

            optimizer.zero_grad(set_to_none=True)

            # stage1: context = 0-400
            out1 = model(_select_channel(data), out_len=200)
            o1, t1c = _pred_tgt(out1, t1)
            l1 = criterion(o1, t1c)

            # stage2: context = mix(out1, t1)（仅用上一段，不再拼接 0-400）
            ctx2 = _tf_mix(out1, _select_channel(t1), args.tf_ratio)
            out2 = model(ctx2, out_len=200)
            o2, t2c = _pred_tgt(out2, t2)
            l2 = criterion(o2, t2c)

            # stage3: context = mix(out2, t2)
            ctx3 = _tf_mix(out2, _select_channel(t2), args.tf_ratio)
            out3 = model(ctx3, out_len=200)
            o3, t3c = _pred_tgt(out3, t3)
            l3 = criterion(o3, t3c)

            # stage4: context = mix(out3, t3)
            ctx4 = _tf_mix(out3, _select_channel(t3), args.tf_ratio)
            out4 = model(ctx4, out_len=200)
            o4, t4c = _pred_tgt(out4, t4)
            l4 = criterion(o4, t4c)

            loss = (l1 + l2 + l3 + l4) / 4.0
            loss.backward()
            optimizer.step()

            train_loss_sum += loss.item()
            seg1_sum += l1.item()
            seg2_sum += l2.item()
            seg3_sum += l3.item()
            seg4_sum += l4.item()

            pbar.set_postfix(
                loss=float(loss.item()),
                L1=float(l1.item()),
                L2=float(l2.item()),
                L3=float(l3.item()),
                L4=float(l4.item()),
            )

        n_train = max(len(train_loader), 1)
        train_loss = train_loss_sum / n_train

        # ---- validation ----
        model.eval()
        val_loss_sum = 0.0
        v1_sum = v2_sum = v3_sum = v4_sum = 0.0
        with torch.no_grad():
            for ori_data in tqdm(val_loader, desc=f"Epoch {epoch+1} [Val-GRU]", leave=False):
                ori_data = ori_data.to(device)

                data = ori_data[:, :, in_s:in_e].permute(0, 2, 1)
                targets = ori_data[:, :, tg_s:tg_e].permute(0, 2, 1)

                t1 = targets[:, 0:200, :]
                t2 = targets[:, 200:400, :]
                t3 = targets[:, 400:600, :]
                t4 = targets[:, 600:800, :]

                # 验证时无 teacher forcing：后续段只用上一段预测作为输入
                out1 = model(_select_channel(data), out_len=200)
                o1, t1c = _pred_tgt(out1, t1)
                l1 = mse_loss(o1, t1c)

                out2 = model(out1, out_len=200)
                o2, t2c = _pred_tgt(out2, t2)
                l2 = mse_loss(o2, t2c)

                out3 = model(out2, out_len=200)
                o3, t3c = _pred_tgt(out3, t3)
                l3 = mse_loss(o3, t3c)

                out4 = model(out3, out_len=200)
                o4, t4c = _pred_tgt(out4, t4)
                l4 = mse_loss(o4, t4c)

                v_loss = (l1 + l2 + l3 + l4) / 4.0
                val_loss_sum += v_loss.item()
                v1_sum += l1.item()
                v2_sum += l2.item()
                v3_sum += l3.item()
                v4_sum += l4.item()

        n_val = max(len(val_loader), 1)
        val_loss = val_loss_sum / n_val
        v1 = v1_sum / n_val
        v2 = v2_sum / n_val
        v3 = v3_sum / n_val
        v4 = v4_sum / n_val

        history.append(
            dict(
                epoch=epoch + 1,
                train_loss=train_loss,
                val_loss=val_loss,
                v1=v1,
                v2=v2,
                v3=v3,
                v4=v4,
            )
        )

        print(
            f"Epoch [{epoch+1}/{args.epochs}] "
            f"Train={train_loss:.4f} | "
            f"Val={val_loss:.4f} "
            f"(L1={v1:.4f} L2={v2:.4f} L3={v3:.4f} L4={v4:.4f})"
        )

        if val_loss < best_val:
            best_val = val_loss
            torch.save(model.state_dict(), os.path.join(args.save_dir, "gru_freeform.ckpt"))
            print(f"[Saved best] val={best_val:.6f} -> {args.save_dir}")

    with open(log_file, "w") as f:
        for rec in history:
            f.write(
                f"Epoch {rec['epoch']}, "
                f"Train={rec['train_loss']:.6f}, "
                f"Val={rec['val_loss']:.6f}, "
                f"ValL1={rec['v1']:.6f}, ValL2={rec['v2']:.6f}, "
                f"ValL3={rec['v3']:.6f}, ValL4={rec['v4']:.6f}\n"
            )

    if args.skip_test:
        return


if __name__ == "__main__":
    main()

