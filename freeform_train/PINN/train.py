"""
PINN training: image -> damped oscillation params -> reconstructed signal.
"""
import os
import sys
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

import argparse
import random
import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.data import Dataset, DataLoader, random_split
from torchvision import transforms
from tqdm import tqdm
from scipy.io import loadmat

from dataset_process.dataset_full_test_1 import EMDataset
from model.PINN_damped_osc import PINNDampedOsc

device = "cuda" if torch.cuda.is_available() else "cpu"

IMG_H, IMG_W = 64, 64


def fft_logmag_loss(pred: torch.Tensor, gt: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    pred_f = torch.fft.rfft(pred, dim=1)
    gt_f = torch.fft.rfft(gt, dim=1)
    pred_mag = torch.log(torch.abs(pred_f) + eps)
    gt_mag = torch.log(torch.abs(gt_f) + eps)
    return F.mse_loss(pred_mag, gt_mag)
def estimate_alpha_from_history(time_in: torch.Tensor, dt_fs: float, window: int = 80, eps: float = 1e-8) -> torch.Tensor:
    """
    Estimate effective damping alpha from observed history using RMS envelope decay.
    time_in: [B, L, C], typically L=400
    return: [B, C] alpha in 1/fs
    """
    l = time_in.shape[1]
    w = max(8, min(window, l // 2))
    seg_prev = time_in[:, l - 2 * w : l - w, :]
    seg_last = time_in[:, l - w :, :]
    rms_prev = torch.sqrt(seg_prev.pow(2).mean(dim=1) + eps)
    rms_last = torch.sqrt(seg_last.pow(2).mean(dim=1) + eps)
    alpha = -(torch.log(rms_last + eps) - torch.log(rms_prev + eps)) / (w * dt_fs)
    # Keep physically meaningful damping estimates.
    alpha = torch.clamp(alpha, min=0.0, max=1.0)
    return alpha


def _process_structure_array_batch(img_array: np.ndarray, n_samples: int, img_h: int = IMG_H, img_w: int = IMG_W) -> np.ndarray:
    img = np.asarray(img_array, dtype=np.float32)
    if img.ndim == 3 and img.shape[2] in (50000, 10000) and img.shape[0] not in (50000, 10000):
        img = np.transpose(img, (2, 0, 1))
    if img.ndim == 4:
        if img.shape[0] == img.shape[1]:
            n = img.shape[0]
            img = img[np.arange(n), np.arange(n), :, :].copy()
        elif img.shape[0] == 1 and img.shape[1] == n_samples:
            img = img[0, :, :, :]
        elif img.shape[0] == n_samples and img.shape[1] == 1:
            img = img[:, 0, :, :]
        elif img.shape[0] == n_samples and img.shape[3] >= 1:
            img = img[:, :, :, 0]
        else:
            raise ValueError(f"Unexpected 4D img shape: {img.shape} (n_samples={n_samples})")
    if img.ndim == 2:
        if img.shape[1] == img_h * img_w:
            img = img.reshape(-1, img_h, img_w)
        elif img.shape[0] == img_h * img_w:
            img = np.transpose(img, (1, 0))
            img = img.reshape(-1, img_h, img_w)
        else:
            raise ValueError(f"Unexpected 2D img shape: {img.shape}")
    if img.shape[0] != n_samples:
        raise ValueError(f"Processed img shape[0]={img.shape[0]} != n_samples={n_samples}")
    return img[:, None, :, :]


class TimeImgWrapper(Dataset):
    def __init__(
        self,
        time_dataset: Dataset,
        img_array: np.ndarray,
        img_norm: str = "minmax",
        *,
        return_idx: bool = False,
    ):
        super().__init__()
        self.time_ds = time_dataset
        self.return_idx = bool(return_idx)
        n_samples = len(time_dataset)
        img = _process_structure_array_batch(img_array, n_samples)
        if img_norm == "minmax":
            flat = img.reshape(img.shape[0], -1)
            mn = flat.min(axis=1, keepdims=True)
            mx = flat.max(axis=1, keepdims=True)
            denom = np.maximum(mx - mn, 1e-6)
            mn = mn.reshape(-1, 1, 1, 1)
            denom = denom.reshape(-1, 1, 1, 1)
            img = (img - mn) / denom
        elif img_norm != "none":
            raise ValueError("img_norm must be 'none' or 'minmax'")
        self.img = torch.from_numpy(img)
        if len(self.time_ds) != self.img.shape[0]:
            raise ValueError(f"Length mismatch: time_ds={len(self.time_ds)} vs img={self.img.shape[0]}")

    def __len__(self):
        return len(self.time_ds)

    def __getitem__(self, idx):
        x = self.time_ds[idx]
        img = self.img[idx]
        if self.return_idx:
            return x, img, idx
        return x, img


def set_seed(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def resolve_path(base_dir: str, path: str | None) -> str | None:
    if path is None:
        return None
    if os.path.isabs(path):
        return path
    return os.path.abspath(os.path.join(base_dir, path))


def main():
    parser = argparse.ArgumentParser(description="PINN: image -> damped osc params, loss = MSE(signal, target)")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--batch_size", type=int, default=128)
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight_decay", type=float, default=1e-5)
    parser.add_argument("--num_workers", type=int, default=4, help=">0 时后台预取数据，减轻卡顿")
    parser.add_argument("--mat_path", type=str, default="../../dataset/freeform_data.mat")
    parser.add_argument("--train_key", type=str, default="train")
    parser.add_argument("--img_norm", type=str, choices=["none", "minmax"], default="minmax")
    parser.add_argument("--train_ratio", type=float, default=0.8)
    parser.add_argument("--n_modes", type=int, default=16, help="Number of damped oscillators M")
    parser.add_argument("--n_channels", type=int, default=1, help="Target signal channels (1 or 3)")
    parser.add_argument("--seq_len", type=int, default=800, help="Predict 400-1200 segment only (800 points)")
    parser.add_argument("--d_model", type=int, default=256)
    parser.add_argument("--hidden", type=int, default=512)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--channel_prediction", type=int, default=1, choices=[0, 1, 2, 3],
                        help="0: all channels; 1/2/3: only that channel (1-indexed)")
    parser.add_argument("--dt_fs", type=float, default=0.1, help="Time step in fs (t[i]=i*dt_fs), same as freeform sampling")
    parser.add_argument("--save_dir", type=str, default="./models_pinn")
    parser.add_argument("--skip_test", action="store_true")
    parser.add_argument("--boundary_lambda", type=float, default=0.2, help="Weight for continuity loss at 400 boundary")
    parser.add_argument("--alpha_hist_lambda", type=float, default=0.0,
                        help="Weight to align predicted damping with history-estimated damping")
    parser.add_argument("--svd_alpha_lambda", type=float, default=0.0,
                        help="Weight to align predicted damping with SVD guideline alpha (precomputed).")
    parser.add_argument("--svd_alpha_npz", type=str, default=None,
                        help="Path to precomputed SVD guideline file (.npz) containing 'alpha_svd' with shape [N, 3].")
    parser.add_argument("--svd_alpha_rank", type=int, default=16,
                        help="SVD rank used when precomputing (metadata only; training does not depend on it).")
    parser.add_argument("--fid_guideline_npz", type=str, default=None,
                        help="Path to precomputed FID guideline file containing alpha_ref/omega_ref/valid_mask.")
    parser.add_argument("--fid_alpha_lambda", type=float, default=0.0,
                        help="Weight for FID alpha guideline on the predicted damped-oscillation heads.")
    parser.add_argument("--fid_omega_lambda", type=float, default=0.0,
                        help="Weight for FID omega guideline on the predicted damped-oscillation heads.")
    parser.add_argument("--use_freq_loss", action="store_true", default=False,
                        help="Add FFT log-magnitude supervision on the predicted tail")
    parser.add_argument("--freq_lambda", type=float, default=0.1,
                        help="Weight for the optional FFT log-magnitude loss")

    args = parser.parse_args()
    set_seed(args.seed)

    base_dir = os.path.dirname(os.path.abspath(__file__))
    mat_path = resolve_path(base_dir, args.mat_path)
    save_dir = resolve_path(base_dir, args.save_dir)
    svd_alpha_npz = resolve_path(base_dir, args.svd_alpha_npz)
    fid_guideline_npz = resolve_path(base_dir, args.fid_guideline_npz)
    os.makedirs(save_dir, exist_ok=True)
    logs_dir = os.path.join(base_dir, "logs")
    os.makedirs(logs_dir, exist_ok=True)

    m = loadmat(mat_path)
    if "img_train" not in m or "img_test" not in m:
        raise RuntimeError("freeform_data.mat missing img_train/img_test.")
    img_train = np.asarray(m["img_train"])
    if img_train.ndim == 3 and img_train.shape[2] in (50000, 10000) and img_train.shape[0] not in (50000, 10000):
        img_train = np.transpose(img_train, (2, 0, 1))

    DATASET = "Freeform"
    full_time_ds = EMDataset(mat_path, args.train_key, "train", transform=transforms.ToTensor(), dataset=DATASET)
    if img_train.shape[0] != len(full_time_ds):
        raise ValueError(f"Image/train size mismatch: {img_train.shape[0]} vs {len(full_time_ds)}")
    use_sample_idx = (
        args.svd_alpha_lambda > 0.0
        or args.fid_alpha_lambda > 0.0
        or args.fid_omega_lambda > 0.0
    )
    return_idx = use_sample_idx
    full_ds = TimeImgWrapper(full_time_ds, img_train, img_norm=args.img_norm, return_idx=return_idx)

    train_size = int(args.train_ratio * len(full_ds))
    val_size = len(full_ds) - train_size
    train_ds, val_ds = random_split(full_ds, [train_size, val_size], generator=torch.Generator().manual_seed(args.seed))

    pin_memory = torch.cuda.is_available()
    persistent = args.num_workers > 0
    train_loader = DataLoader(
        train_ds, batch_size=args.batch_size, shuffle=True,
        num_workers=args.num_workers, pin_memory=pin_memory, persistent_workers=persistent,
        drop_last=True,
        prefetch_factor=2 if args.num_workers > 0 else None,
    )
    val_loader = DataLoader(
        val_ds, batch_size=args.batch_size, shuffle=False,
        num_workers=args.num_workers, pin_memory=pin_memory, persistent_workers=persistent,
        prefetch_factor=2 if args.num_workers > 0 else None,
    )

    ch_pred = getattr(args, "channel_prediction", 0)
    sequential_channels = bool(ch_pred == 0)
    # PatchTST-style: process each physical channel separately, so the PINN only needs n_channels=1.
    n_channels = 1
    input_len = 400
    input_dim = n_channels

    model = PINNDampedOsc(
        n_modes=args.n_modes,
        n_channels=n_channels,
        seq_len=args.seq_len,
        d_model=args.d_model,
        hidden=args.hidden,
        dropout=args.dropout,
        use_cos=True,
        use_time_input=True,
        input_len=input_len,
        input_dim=input_dim,
        dt_fs=args.dt_fs,
        t_start_idx=400,
    ).to(device)

    criterion = nn.MSELoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    steps_per_epoch = len(train_loader)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=args.lr, steps_per_epoch=steps_per_epoch, epochs=args.epochs,
        div_factor=5, final_div_factor=50,
    )

    in_s, in_e, tg_s, tg_e = 0, 400, 400, 1200
    def get_input_0_400(ori_data):
        """0-400 时间序列作为输入 [B, 400, C]"""
        x = ori_data[:, :, in_s:in_e].permute(0, 2, 1)
        if ch_pred != 0:
            x = x[:, :, ch_pred - 1 : ch_pred]
        return x

    def get_target(ori_data):
        """只预测 400-1200 段 [B, 800, C]"""
        targets = ori_data[:, :, tg_s:tg_e].permute(0, 2, 1)
        if ch_pred != 0:
            targets = targets[:, :, ch_pred - 1 : ch_pred]
        return targets

    total_loss_log = []
    recon_loss_log = []
    val_loss_log = []
    val_recon_loss_log = []
    best_val = float("inf")

    print(f"[PINN] n_modes={args.n_modes}, n_channels={n_channels}, seq_len={args.seq_len} (predict 400-1200 only)")
    print(f"[Time] t_grid = (400+i)*dt_fs (dt_fs={args.dt_fs} fs)")
    print(f"[Channel] predict={'all' if ch_pred == 0 else f'ch{ch_pred}'}")
    print(f"[Train] epochs={args.epochs}, lr={args.lr}, batch_size={args.batch_size}")
    loss_desc = f"recon + {args.boundary_lambda}*boundary"
    if args.alpha_hist_lambda > 0:
        loss_desc += f" + {args.alpha_hist_lambda}*alpha_hist"
    if args.svd_alpha_lambda > 0:
        loss_desc += f" + {args.svd_alpha_lambda}*alpha_svd"
    if args.fid_alpha_lambda > 0:
        loss_desc += f" + {args.fid_alpha_lambda}*fid_alpha"
    if args.fid_omega_lambda > 0:
        loss_desc += f" + {args.fid_omega_lambda}*fid_omega"
    if args.use_freq_loss:
        loss_desc += f" + {args.freq_lambda}*freq"
    print(f"[Loss] {loss_desc}")

    alpha_svd_all = None
    if args.svd_alpha_lambda > 0:
        if not svd_alpha_npz:
            raise ValueError("--svd_alpha_npz must be provided when --svd_alpha_lambda > 0")
        alpha_npz = np.load(svd_alpha_npz, allow_pickle=True)
        if "alpha_svd" not in alpha_npz:
            raise KeyError(f"{svd_alpha_npz} missing key 'alpha_svd'")
        alpha_svd_all = torch.from_numpy(alpha_npz["alpha_svd"]).float().to(device)  # [N, 3]
        if alpha_svd_all.ndim != 2 or alpha_svd_all.shape[1] < 1:
            raise ValueError(f"alpha_svd has unexpected shape {tuple(alpha_svd_all.shape)}")
        print(f"[SVD guideline] loaded alpha_svd: shape={tuple(alpha_svd_all.shape)}, rank_meta={args.svd_alpha_rank}")

    fid_alpha_all = None
    fid_omega_all = None
    fid_valid_mask_all = None
    if args.fid_alpha_lambda > 0.0 or args.fid_omega_lambda > 0.0:
        if not fid_guideline_npz:
            raise ValueError("--fid_guideline_npz must be provided when FID guideline loss is enabled")
        fid_npz = np.load(fid_guideline_npz, allow_pickle=True)
        for key in ("alpha_ref", "omega_ref", "valid_mask"):
            if key not in fid_npz:
                raise KeyError(f"{fid_guideline_npz} missing key '{key}'")

        fid_alpha_all = torch.from_numpy(fid_npz["alpha_ref"]).float().to(device)
        fid_omega_all = torch.from_numpy(fid_npz["omega_ref"]).float().to(device)
        fid_valid_mask_all = torch.from_numpy(fid_npz["valid_mask"]).bool().to(device)

        if fid_alpha_all.ndim != 3 or fid_omega_all.ndim != 3:
            raise ValueError(
                f"Expected alpha_ref/omega_ref with shape [N, C, K], got "
                f"{tuple(fid_alpha_all.shape)} and {tuple(fid_omega_all.shape)}"
            )
        if fid_alpha_all.shape != fid_omega_all.shape:
            raise ValueError("alpha_ref and omega_ref must have the same shape")
        if fid_alpha_all.shape[-1] != args.n_modes:
            raise ValueError(
                f"FID guideline components K={fid_alpha_all.shape[-1]} do not match n_modes={args.n_modes}"
            )
        print(
            f"[FID guideline] loaded alpha/omega refs: shape={tuple(fid_alpha_all.shape)}, "
            f"valid={int(fid_valid_mask_all.sum().item())}/{fid_valid_mask_all.numel()}"
        )

    def masked_guideline_loss(pred: torch.Tensor, target: torch.Tensor, valid_mask: torch.Tensor, fallback: torch.Tensor) -> torch.Tensor:
        if valid_mask is None:
            return fallback
        valid = valid_mask.bool().unsqueeze(-1).expand_as(pred)
        if not bool(valid.any().item()):
            return fallback
        diff = (pred - target)[valid]
        return diff.pow(2).mean()

    def compute_total_loss(
        pred_signal,
        targets,
        time_in,
        params,
        alpha_svd_batch=None,
        fid_alpha_batch=None,
        fid_omega_batch=None,
        fid_valid_batch=None,
    ):
        loss_recon = criterion(pred_signal, targets)
        loss_boundary = criterion(pred_signal[:, 0, :], time_in[:, -1, :]) if args.boundary_lambda > 0 else torch.zeros_like(loss_recon)
        loss_alpha_hist = torch.zeros_like(loss_recon)
        loss_alpha_svd = torch.zeros_like(loss_recon)
        loss_fid_alpha = torch.zeros_like(loss_recon)
        loss_fid_omega = torch.zeros_like(loss_recon)

        alpha_pred = params["alpha"].mean(dim=-1)  # [B, C]
        if args.alpha_hist_lambda > 0:
            alpha_hist = estimate_alpha_from_history(time_in, dt_fs=args.dt_fs)  # [B, C]
            loss_alpha_hist = criterion(alpha_pred, alpha_hist)
        if args.svd_alpha_lambda > 0 and alpha_svd_batch is not None:
            loss_alpha_svd = criterion(alpha_pred, alpha_svd_batch)
        if args.fid_alpha_lambda > 0 and fid_alpha_batch is not None and fid_valid_batch is not None:
            loss_fid_alpha = masked_guideline_loss(params["alpha"], fid_alpha_batch, fid_valid_batch, loss_recon.new_zeros(()))
        if args.fid_omega_lambda > 0 and fid_omega_batch is not None and fid_valid_batch is not None:
            loss_fid_omega = masked_guideline_loss(params["omega"], fid_omega_batch, fid_valid_batch, loss_recon.new_zeros(()))
        loss_freq = fft_logmag_loss(pred_signal, targets) if args.use_freq_loss else torch.zeros_like(loss_recon)

        total = (
            loss_recon
            + args.boundary_lambda * loss_boundary
            + args.alpha_hist_lambda * loss_alpha_hist
            + args.svd_alpha_lambda * loss_alpha_svd
            + args.fid_alpha_lambda * loss_fid_alpha
            + args.fid_omega_lambda * loss_fid_omega
            + args.freq_lambda * loss_freq
        )
        return total, loss_recon

    for epoch in range(args.epochs):
        model.train()
        loss_sum = 0.0
        recon_sum = 0.0
        pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{args.epochs} [Train]")
        for batch in pbar:
            if use_sample_idx:
                ori_data, img, sample_idx = batch
                sample_idx = sample_idx.to(device)
            else:
                ori_data, img = batch
                sample_idx = None

            ori_data = ori_data.to(device)
            img = img.to(device)

            time_in_all = get_input_0_400(ori_data)
            targets_all = get_target(ori_data)

            if sequential_channels:
                # time_in_all: [B, 400, 3], targets_all: [B, 800, 3]
                total_loss = None
                total_recon = None
                for ch_id in range(time_in_all.shape[-1]):
                    time_in = time_in_all[:, :, ch_id : ch_id + 1]
                    targets = targets_all[:, :, ch_id : ch_id + 1]
                    params = model.forward(img, time_input=time_in)
                    pred_signal = model.decode_signal(params)

                    alpha_svd_batch = None
                    fid_alpha_batch = None
                    fid_omega_batch = None
                    fid_valid_batch = None
                    if alpha_svd_all is not None and sample_idx is not None:
                        alpha_svd_batch = alpha_svd_all[sample_idx, ch_id : ch_id + 1]
                    if fid_alpha_all is not None and sample_idx is not None:
                        fid_alpha_batch = fid_alpha_all[sample_idx, ch_id : ch_id + 1, :]
                        fid_omega_batch = fid_omega_all[sample_idx, ch_id : ch_id + 1, :]
                        fid_valid_batch = fid_valid_mask_all[sample_idx, ch_id : ch_id + 1]

                    loss, loss_recon = compute_total_loss(
                        pred_signal,
                        targets,
                        time_in,
                        params,
                        alpha_svd_batch=alpha_svd_batch,
                        fid_alpha_batch=fid_alpha_batch,
                        fid_omega_batch=fid_omega_batch,
                        fid_valid_batch=fid_valid_batch,
                    )
                    total_loss = loss if total_loss is None else total_loss + loss
                    total_recon = loss_recon if total_recon is None else total_recon + loss_recon

                loss_to_backprop = total_loss
                loss_recon_to_log = total_recon
            else:
                time_in = time_in_all
                targets = targets_all
                params = model.forward(img, time_input=time_in)
                pred_signal = model.decode_signal(params)

                alpha_svd_batch = None
                fid_alpha_batch = None
                fid_omega_batch = None
                fid_valid_batch = None
                if alpha_svd_all is not None and sample_idx is not None:
                    ch_id = ch_pred - 1
                    alpha_svd_batch = alpha_svd_all[sample_idx, ch_id : ch_id + 1]
                if fid_alpha_all is not None and sample_idx is not None:
                    ch_id = ch_pred - 1
                    fid_alpha_batch = fid_alpha_all[sample_idx, ch_id : ch_id + 1, :]
                    fid_omega_batch = fid_omega_all[sample_idx, ch_id : ch_id + 1, :]
                    fid_valid_batch = fid_valid_mask_all[sample_idx, ch_id : ch_id + 1]

                loss_to_backprop, loss_recon_to_log = compute_total_loss(
                    pred_signal,
                    targets,
                    time_in,
                    params,
                    alpha_svd_batch=alpha_svd_batch,
                    fid_alpha_batch=fid_alpha_batch,
                    fid_omega_batch=fid_omega_batch,
                    fid_valid_batch=fid_valid_batch,
                )

            optimizer.zero_grad(set_to_none=True)
            loss_to_backprop.backward()
            optimizer.step()
            scheduler.step()
            loss_sum += float(loss_to_backprop.item())
            recon_sum += float(loss_recon_to_log.item())
            pbar.set_postfix(loss=float(loss_to_backprop.item()), recon=float(loss_recon_to_log.item()), lr=scheduler.get_last_lr()[0])

        train_loss = loss_sum / max(len(train_loader), 1)
        train_recon = recon_sum / max(len(train_loader), 1)
        total_loss_log.append(train_loss)
        recon_loss_log.append(train_recon)

        model.eval()
        val_sum = 0.0
        val_recon_sum = 0.0
        with torch.no_grad():
            for batch in tqdm(val_loader, desc=f"Epoch {epoch+1} [Val]", leave=False):
                if use_sample_idx:
                    ori_data, img, sample_idx = batch
                    sample_idx = sample_idx.to(device)
                else:
                    ori_data, img = batch
                    sample_idx = None

                ori_data = ori_data.to(device)
                img = img.to(device)

                time_in_all = get_input_0_400(ori_data)
                targets_all = get_target(ori_data)

                if sequential_channels:
                    total_loss = None
                    total_recon = None
                    for ch_id in range(time_in_all.shape[-1]):
                        time_in = time_in_all[:, :, ch_id : ch_id + 1]
                        targets = targets_all[:, :, ch_id : ch_id + 1]
                        params = model.forward(img, time_input=time_in)
                        pred_signal = model.decode_signal(params)

                        alpha_svd_batch = None
                        fid_alpha_batch = None
                        fid_omega_batch = None
                        fid_valid_batch = None
                        if alpha_svd_all is not None and sample_idx is not None:
                            alpha_svd_batch = alpha_svd_all[sample_idx, ch_id : ch_id + 1]
                        if fid_alpha_all is not None and sample_idx is not None:
                            fid_alpha_batch = fid_alpha_all[sample_idx, ch_id : ch_id + 1, :]
                            fid_omega_batch = fid_omega_all[sample_idx, ch_id : ch_id + 1, :]
                            fid_valid_batch = fid_valid_mask_all[sample_idx, ch_id : ch_id + 1]

                        val_loss_batch, val_recon_batch = compute_total_loss(
                            pred_signal,
                            targets,
                            time_in,
                            params,
                            alpha_svd_batch=alpha_svd_batch,
                            fid_alpha_batch=fid_alpha_batch,
                            fid_omega_batch=fid_omega_batch,
                            fid_valid_batch=fid_valid_batch,
                        )
                        total_loss = val_loss_batch if total_loss is None else total_loss + val_loss_batch
                        total_recon = val_recon_batch if total_recon is None else total_recon + val_recon_batch

                    val_sum += float(total_loss.item())
                    val_recon_sum += float(total_recon.item())
                else:
                    time_in = time_in_all
                    targets = targets_all
                    params = model.forward(img, time_input=time_in)
                    pred_signal = model.decode_signal(params)

                    alpha_svd_batch = None
                    fid_alpha_batch = None
                    fid_omega_batch = None
                    fid_valid_batch = None
                    if alpha_svd_all is not None and sample_idx is not None:
                        ch_id = ch_pred - 1
                        alpha_svd_batch = alpha_svd_all[sample_idx, ch_id : ch_id + 1]
                    if fid_alpha_all is not None and sample_idx is not None:
                        ch_id = ch_pred - 1
                        fid_alpha_batch = fid_alpha_all[sample_idx, ch_id : ch_id + 1, :]
                        fid_omega_batch = fid_omega_all[sample_idx, ch_id : ch_id + 1, :]
                        fid_valid_batch = fid_valid_mask_all[sample_idx, ch_id : ch_id + 1]

                    val_loss_batch, val_recon_batch = compute_total_loss(
                        pred_signal,
                        targets,
                        time_in,
                        params,
                        alpha_svd_batch=alpha_svd_batch,
                        fid_alpha_batch=fid_alpha_batch,
                        fid_omega_batch=fid_omega_batch,
                        fid_valid_batch=fid_valid_batch,
                    )
                    val_sum += float(val_loss_batch.item())
                    val_recon_sum += float(val_recon_batch.item())
        val_loss = val_sum / max(len(val_loader), 1)
        val_recon = val_recon_sum / max(len(val_loader), 1)
        val_loss_log.append(val_loss)
        val_recon_loss_log.append(val_recon)

        print(
            f"Epoch [{epoch+1}/{args.epochs}] "
            f"Train(total={train_loss:.6f}, recon={train_recon:.6f}) | "
            f"Val(total={val_loss:.6f}, recon={val_recon:.6f})"
        )
        if val_recon < best_val:
            best_val = val_recon
            torch.save(model.state_dict(), os.path.join(save_dir, "pinn.ckpt"))
            print(f"  [Saved best] val_recon={best_val:.6f} -> {save_dir}")

    with open(os.path.join(logs_dir, "loss_log.txt"), "w") as f:
        for i, (tl, tr, vl, vr) in enumerate(zip(total_loss_log, recon_loss_log, val_loss_log, val_recon_loss_log)):
            f.write(
                f"Epoch {i+1}, "
                f"TrainTotal={tl:.6f}, TrainRecon={tr:.6f}, "
                f"ValTotal={vl:.6f}, ValRecon={vr:.6f}\n"
            )

    if args.skip_test:
        return

    # ----- test on test set -----
    img_test = np.asarray(m["img_test"])
    if img_test.ndim == 3 and img_test.shape[2] == 10000 and img_test.shape[0] != 10000:
        img_test = np.transpose(img_test, (2, 0, 1))
    test_time_ds = EMDataset(mat_path, "test", "test", transform=transforms.ToTensor(), dataset=DATASET)
    test_ds = TimeImgWrapper(test_time_ds, img_test, img_norm=args.img_norm)
    test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False, num_workers=0)

    model.load_state_dict(torch.load(os.path.join(save_dir, "pinn.ckpt"), map_location=device))
    model.eval()
    test_sum = 0.0
    n_batches = 0
    with torch.no_grad():
        for ori_data, img in test_loader:
            ori_data = ori_data.to(device)
            img = img.to(device)
            time_in = get_input_0_400(ori_data)
            targets = get_target(ori_data)
            pred_signal = model.forward_signal(img, time_input=time_in)
            test_sum += criterion(pred_signal, targets).item()
            n_batches += 1
    test_loss = test_sum / max(n_batches, 1)
    print(f"[Test] MSE = {test_loss:.6f}")


if __name__ == "__main__":
    main()
