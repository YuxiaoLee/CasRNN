import os
import sys
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..','..')))

import torch
import torch.nn.functional as F
from torchvision import transforms
from torch import nn
from torch.utils.data import Dataset, DataLoader, random_split
import matplotlib.pyplot as plt
import random
import numpy as np
from tqdm import tqdm
import argparse
from scipy.io import loadmat

from dataset_process.dataset_full_test_1 import EMDataset
from dataset_process.optollm_freeform import add_optollm_args, build_optollm_datasets, OPTO_BAND_THZ
from model.Dual_patchtst import StagewiseTimeImgModel, PatchTST_Time_UseImgToken

device = 'cuda' if torch.cuda.is_available() else 'cpu'


def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def _parse_int_list(s: str):
    return [int(x.strip()) for x in s.split(",") if x.strip() != ""]


def _parse_float_list(s: str):
    return [float(x.strip()) for x in s.split(",") if x.strip() != ""]


def _set_trainable(m: nn.Module, trainable: bool):
    for p in m.parameters():
        p.requires_grad = trainable
    m.train(trainable)


class WeightedMSE(nn.Module):
    """Weighted MSE: (weight * (pred - target)^2).mean(). weight = (|target| + eps)^exp, scalar output."""
    def __init__(self, exp: float = 0.2, eps: float = 1e-6):
        super().__init__()
        self.exp = exp
        self.eps = eps

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        mse = (pred - target).pow(2)
        weight = (target.detach().abs() + self.eps).pow(self.exp)
        return (weight * mse).mean()


# =========================
# Frequency-domain helpers
# =========================
def get_rfft_freq_axis(n_time: int, dt_fs: float, device=None):
    """
    Return rFFT frequency axis in THz.
    n_time: time length
    dt_fs: time step in fs
    """
    dt_s = dt_fs * 1e-15
    freq_hz = torch.fft.rfftfreq(n_time, d=dt_s)
    freq_thz = freq_hz / 1e12
    if device is not None:
        freq_thz = freq_thz.to(device)
    return freq_thz


def get_band_mask(freq_thz: torch.Tensor, fmin_thz: float, fmax_thz: float):
    return (freq_thz >= fmin_thz) & (freq_thz <= fmax_thz)


def rfft_magnitude_band_loss(
    pred: torch.Tensor,
    target: torch.Tensor,
    criterion,
    dt_fs: float = 0.1,
    fmin_thz: float = 250.0,
    fmax_thz: float = 500.0,
    time_dim: int = 1,
    log_mag: bool = False,
    eps: float = 1e-8,
    normalize_by_target: bool = True,
):
    """
    pred/target: [B, T, C]
    Only compute magnitude loss within selected THz band.
    If normalize_by_target=True, divide MSE by mean(target_mag^2) so the loss is
    "relative" and on a similar scale to time-domain MSE (e.g. 0.x instead of 8).
    """
    pred_fft = torch.fft.rfft(pred, dim=time_dim)
    target_fft = torch.fft.rfft(target, dim=time_dim)

    T = pred.shape[time_dim]
    freq_thz = get_rfft_freq_axis(T, dt_fs, device=pred.device)
    mask = get_band_mask(freq_thz, fmin_thz, fmax_thz)

    if time_dim != 1:
        raise NotImplementedError("Current code assumes time_dim=1")

    pred_mag = pred_fft.abs()[:, mask, :]
    target_mag = target_fft.abs()[:, mask, :]

    if log_mag:
        pred_mag = torch.log1p(pred_mag + eps)
        target_mag = torch.log1p(target_mag + eps)

    raw = criterion(pred_mag, target_mag)
    if normalize_by_target:
        scale = (target_mag.pow(2).mean() + eps).detach()
        return raw / scale
    return raw


def rfft_phase_band_loss_cos_sin(
    pred: torch.Tensor,
    target: torch.Tensor,
    criterion,
    dt_fs: float = 0.1,
    fmin_thz: float = 250.0,
    fmax_thz: float = 500.0,
    time_dim: int = 1,
    eps: float = 1e-8,
    mag_weighted: bool = True,
    min_mag_ratio: float = 0.05,
):
    """
    Phase loss via normalized complex spectrum in selected frequency band.
    pred/target: [B, T, C]
    """
    pred_fft = torch.fft.rfft(pred, dim=time_dim)
    target_fft = torch.fft.rfft(target, dim=time_dim)

    T = pred.shape[time_dim]
    freq_thz = get_rfft_freq_axis(T, dt_fs, device=pred.device)
    mask = get_band_mask(freq_thz, fmin_thz, fmax_thz)

    if time_dim != 1:
        raise NotImplementedError("Current code assumes time_dim=1")

    pred_fft = pred_fft[:, mask, :]
    target_fft = target_fft[:, mask, :]

    pred_mag = pred_fft.abs().clamp_min(eps)
    target_mag = target_fft.abs().clamp_min(eps)

    pred_cos = pred_fft.real / pred_mag
    pred_sin = pred_fft.imag / pred_mag
    tgt_cos = target_fft.real / target_mag
    tgt_sin = target_fft.imag / target_mag

    if mag_weighted:
        max_mag = target_mag.amax(dim=1, keepdim=True).clamp_min(eps)
        w = target_mag / max_mag
        w = torch.where(w >= min_mag_ratio, w, torch.zeros_like(w))

        loss_cos = (w * (pred_cos - tgt_cos).pow(2)).mean()
        loss_sin = (w * (pred_sin - tgt_sin).pow(2)).mean()
        return loss_cos + loss_sin
    else:
        return criterion(pred_cos, tgt_cos) + criterion(pred_sin, tgt_sin)


# 与 utils/plot_freeform_results.py 的 load_structure_image 保持同一套结构形状逻辑
IMG_H, IMG_W = 64, 64


def _process_structure_array_batch(img_array: np.ndarray, n_samples: int, img_h: int = IMG_H, img_w: int = IMG_W) -> np.ndarray:
    """
    与 plot_freeform_results.load_structure_image 相同逻辑，但处理整批 [N, 1, H, W]。
    支持: (H,W,N) 转置; (N,H,W); (N,4096)->(N,64,64); (N,N,H,W) 对角; (N,H,W,C) 取首通道; (1,N,H,W).
    """
    img = np.asarray(img_array, dtype=np.float32)
    # (H, W, N) -> (N, H, W)，与 train 入口一致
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
    if img.ndim == 3:
        if img.shape[1] == img_h and img.shape[2] == img_w:
            pass
        elif img.shape[0] == img_h and img.shape[1] == img_w:
            raise ValueError("(H, W, C) single-image format not supported for batch; need (N, H, W).")
        elif img.shape[0] > 16 and img.shape[0] != 3:
            pass
        else:
            pass
    elif img.ndim == 2:
        if img.shape == (img_h, img_w):
            raise ValueError("Single (64,64) image not supported for batch.")
        if img.shape[1] == img_h * img_w:
            img = img.reshape(-1, img_h, img_w)
        elif img.shape[0] == img_h * img_w:
            img = np.transpose(img, (1, 0))
            img = img.reshape(-1, img_h, img_w)
        else:
            raise ValueError(f"Unexpected 2D img shape: {img.shape}")
    else:
        raise ValueError(f"Unexpected img ndim: {img.ndim} shape {img.shape}")
    if img.shape[0] != n_samples:
        raise ValueError(f"Processed img shape[0]={img.shape[0]} != n_samples={n_samples}")
    return img[:, None, :, :]


class TimeImgWrapper(Dataset):
    """
    EMDataset provides time only. We attach img from mat.
    returns: (ori_data, img)
      ori_data: Tensor [C,T] (EMDataset single sample)
      img:      Tensor [1,H,W]
    结构形状逻辑与 utils/plot_freeform_results.load_structure_image 一致。
    """
    def __init__(self, time_dataset: Dataset, img_array: np.ndarray, img_norm="minmax"):
        super().__init__()
        self.time_ds = time_dataset
        n_samples = len(time_dataset)
        img = _process_structure_array_batch(img_array, n_samples)

        if img_norm == "minmax":
            flat = img.reshape(img.shape[0], -1)
            mn = flat.min(axis=1, keepdims=True)
            mx = flat.max(axis=1, keepdims=True)
            denom = (mx - mn)
            denom[denom < 1e-6] = 1.0
            mn = mn.reshape(-1, 1, 1, 1)
            denom = denom.reshape(-1, 1, 1, 1)
            img = (img - mn) / denom
        elif img_norm == "none":
            pass
        else:
            raise ValueError("img_norm must be 'none' or 'minmax'")

        self.img = torch.from_numpy(img)

        if len(self.time_ds) != self.img.shape[0]:
            raise ValueError(f"Length mismatch: time_ds={len(self.time_ds)} vs img={self.img.shape[0]}")

    def __len__(self):
        return len(self.time_ds)

    def __getitem__(self, idx):
        return self.time_ds[idx], self.img[idx]


def main():
    parser = argparse.ArgumentParser(description="Stage-wise Training: time (EMDataset) + per-stage img encoders")

    basic = parser.add_argument_group("basic")
    basic.add_argument("--seed", type=int, default=42)
    basic.add_argument("--batch_size", type=int, default=128)
    basic.add_argument("--weight_decay", type=float, default=1e-7)
    basic.add_argument("--num_workers", type=int, default=0)

    mode_g = parser.add_argument_group("mode")
    mode_g.add_argument("--mode", type=str, choices=["detach", "joint"], default="joint",
                        help="detach=stage-wise; joint=end-to-end or joint-segment")

    joint_g = parser.add_argument_group("joint schedule")
    joint_g.add_argument("--joint_epochs", type=int, default=300)
    joint_g.add_argument("--joint_lr", type=float, default=5e-4)
    joint_g.add_argument("--joint_lrs", type=str, default=None,
                         help="Per-stage max_lr list e.g. '5e-4,5e-4,5e-4,5e-4'")

    detach_g = parser.add_argument_group("detach schedule")
    detach_g.add_argument("--detach_stage_epochs", type=str, default="50,50,50,50")
    detach_g.add_argument("--detach_stage_lrs", type=str, default="5e-4,3e-4,3e-4,3e-4")

    data_g = parser.add_argument_group("data")
    data_g.add_argument("--data_source", type=str, choices=["mat", "optollm"], default="mat",
                        help="mat = --mat_path (the 60k set); optollm = the 1M OpotLLM spectra as "
                             "on-the-fly traces with OpotLLM's own train/val/test split")
    data_g.add_argument("--mat_path", type=str, default='../../dataset/freeform_data.mat')
    data_g.add_argument("--train_key", type=str, default="train")
    data_g.add_argument("--test_key", type=str, default="test")
    data_g.add_argument("--img_norm", type=str, choices=["none", "minmax"], default="minmax")
    data_g.add_argument("--train_ratio", type=float, default=0.8)

    model_g = parser.add_argument_group("model")
    model_g.add_argument("--input_dim", type=int, default=3, help="input dimension of the time series, if input_dim=1, the time series is 1D, if input_dim=3, the time series is 3D")
    model_g.add_argument("--channel_prediction", type=int, default=0, choices=[0,1,2,3],    
    help="0: predict all channels; 1: predict channel 1; 2: predict channel 2; 3: predict channel 3")
    model_g.add_argument("--patch_len", type=int, default=24, help="it means the patch length of the time series")
    model_g.add_argument("--stride", type=int, default=12, help="it means the stride of the time series")
    model_g.add_argument("--d_model", type=int, default=256)
    model_g.add_argument("--num_heads", type=int, default=8)
    model_g.add_argument("--film_num_heads", type=int, default=20,
                         help="FiLM heads over N (sequence); default=num_heads. patch_num must be divisible.")
    model_g.add_argument("--film_layers", type=int, default=3,
                         help="should be equal to fuse_layers")
    model_g.add_argument("--ff_dim", type=int, default=1024)
    model_g.add_argument("--time_layers", type=int, default=2)
    model_g.add_argument("--fuse_layers", type=int, default=2)
    model_g.add_argument("--dropout", type=float, default=0.1)
    model_g.add_argument("--head_dropout", type=float, default=0.1)

    loss_g = parser.add_argument_group("loss")
    loss_g.add_argument("--freeform_loss", type=str, choices=["concat", "segment"], default="concat")
    loss_g.add_argument("--seg_w", type=float, nargs=4, default=[1.0, 1.0, 1.0, 1.0])
    loss_g.add_argument("--l1_boost", type=float, default=1.0, help="Extra boost for L1 weight when freeform_loss=segment.")
    loss_g.add_argument("--l1_extra_steps", type=int, default=0, help="For joint+segment: extra optimizer steps on stage-1 (L1) per batch (0=disabled).")
    loss_g.add_argument("--concat_l1_lambda", type=float, default=0.0, help="For joint+concat: optimize loss = concat + lambda*L1 (0=concat only).")
    loss_g.add_argument("--rfft_lambda", type=float, default=1.0,
                        help="Weight for band-limited RFFT magnitude loss. 0 = off.")
    loss_g.add_argument("--phase_lambda", type=float, default=1.0,
                        help="Weight for band-limited phase cos/sin loss. 0 = off.")
    loss_g.add_argument("--loss_domain", type=str, choices=["time", "freq", "hybrid"], default="time",
                        help="time: optimize time loss only; freq: optimize amp+phase only; hybrid: optimize both.")
    loss_g.add_argument("--save_metric", type=str, choices=["time", "freq", "hybrid"], default="time",
                        help="Metric used to select the best checkpoint on validation set.")
    loss_g.add_argument("--tf_ratio", type=float, default=0,
                        help="Teacher forcing: prob to feed GT prev segment as input to next stage (train only)")
    loss_g.add_argument("--tf_start", type=float, default=None,
                        help="Teacher forcing ratio at epoch 1 (default: use tf_ratio)")
    loss_g.add_argument("--tf_end", type=float, default=None,
                        help="Teacher forcing ratio at final epoch (default: same as tf_start)")
    loss_g.add_argument("--dt_fs", type=float, default=0.1,
                        help="Time resolution in fs.")
    loss_g.add_argument("--freq_min_thz", type=float, default=None,
                        help="Lower bound of frequency band for spectral loss (default 250, or 176.35 for optollm).")
    loss_g.add_argument("--freq_max_thz", type=float, default=None,
                        help="Upper bound of frequency band for spectral loss (default 500, or 428.27 for optollm).")
    loss_g.add_argument("--log_mag", action="store_true", default=False,
                        help="Use log-magnitude for band-limited frequency-domain loss.")
    loss_g.add_argument("--phase_mag_weighted", action="store_true", default=False,
                        help="Weight phase loss by target magnitude inside the selected band.")
    loss_g.add_argument("--phase_min_mag_ratio", type=float, default=0,
                        help="Ignore very low-magnitude bins in weighted phase loss. 0 = off.")
    loss_g.add_argument("--no_amp_normalize", action="store_true",
                        help="Disable normalizing amp loss by target power (default: normalize so Amp ~ 0.x like L1-L4).")

    misc_g = parser.add_argument_group("misc")
    misc_g.add_argument("--tqdm_every", type=int, default=20)
    misc_g.add_argument("--show_plot", action="store_true", default=False)
    misc_g.add_argument("--skip_test", action="store_true", default=False)
    misc_g.add_argument("--save_dir", type=str, default=None,
                        help="default ./models_time_img, or ./models_time_img_optollm for optollm")
    misc_g.add_argument("--log_name", type=str, default=None,
                        help="file under logs/; default loss_log.txt, or loss_log_optollm.txt for optollm")
    add_optollm_args(parser)

    args = parser.parse_args()
    opto = args.data_source == "optollm"
    if args.freq_min_thz is None:
        args.freq_min_thz = OPTO_BAND_THZ[0] if opto else 250.0
    if args.freq_max_thz is None:
        args.freq_max_thz = OPTO_BAND_THZ[1] if opto else 500.0
    if args.save_dir is None:
        args.save_dir = "./models_time_img_optollm" if opto else "./models_time_img"
    if args.log_name is None:
        args.log_name = "loss_log_optollm.txt" if opto else "loss_log.txt"
    set_seed(args.seed)

    pin_memory = torch.cuda.is_available()
    persistent_workers = (args.num_workers > 0)

    base_dir = os.path.dirname(os.path.abspath(__file__))
    mat_path = os.path.abspath(os.path.join(base_dir, args.mat_path))

    logs_dir = os.path.join(base_dir, "logs")
    if not os.path.exists(logs_dir):
        os.makedirs(logs_dir)
    file_path = os.path.join(logs_dir, args.log_name)

    DATASET = "Freeform"
    if opto:
        # images are already binary {0,1}, i.e. what minmax gives for every non-constant image
        opto_ds, opto_cfg = build_optollm_datasets(args, with_img=True)
        train_ds, val_ds = opto_ds["train"], opto_ds["val"]
        print(f"[OptoLLM] {opto_cfg.describe()} | train={len(train_ds)} val={len(val_ds)} "
              f"test={len(opto_ds['test'])} | {args.opto_root}")
    else:
        m = loadmat(mat_path)
        if "img_train" not in m or "img_test" not in m:
            raise RuntimeError("freeform_data.mat missing img_train/img_test. Please regenerate dataset with images saved.")
        img_train = np.asarray(m["img_train"])
        img_test = np.asarray(m["img_test"])

        # 若 MATLAB 存成 (H, W, N)，numpy 得到 (H, W, N)，需转为 (N, H, W)
        if img_train.ndim == 3 and img_train.shape[2] in (50000, 10000) and img_train.shape[0] not in (50000, 10000):
            img_train = np.transpose(img_train, (2, 0, 1))
        if img_test.ndim == 3 and img_test.shape[2] == 10000 and img_test.shape[0] != 10000:
            img_test = np.transpose(img_test, (2, 0, 1))

        full_time_ds = EMDataset(mat_path, args.train_key, 'train', transform=transforms.ToTensor(), dataset=DATASET)
        n_time = len(full_time_ds)
        if img_train.shape[0] != n_time:
            raise ValueError(
                f"Image/train size mismatch: img_train.shape[0]={img_train.shape[0]} vs time train size={n_time}. "
                "Ensure .mat stores images as (N, H, W) or (H, W, N) with N matching time samples."
            )
        full_ds = TimeImgWrapper(full_time_ds, img_train, img_norm=args.img_norm)

        train_size = int(args.train_ratio * len(full_ds))
        val_size = len(full_ds) - train_size
        train_ds, val_ds = random_split(full_ds, [train_size, val_size], generator=torch.Generator().manual_seed(args.seed))

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True,
                              num_workers=args.num_workers, pin_memory=pin_memory, persistent_workers=persistent_workers)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False,
                            num_workers=args.num_workers, pin_memory=pin_memory, persistent_workers=persistent_workers)

    shared = StagewiseTimeImgModel(d_model=args.d_model).to(device)

    windows = [(400, 200), (600, 200), (800, 200), (1000, 200)]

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
    film_h = args.film_num_heads if args.film_num_heads is not None else args.num_heads
    print(f"[Model] Image-time fusion: MultiHeadFiLM (γ*x+β), film_num_heads={film_h}")

    # criterion = nn.MSELoss()
    criterion = nn.L1Loss()
    MSE = nn.MSELoss()

    if args.joint_lrs is None or str(args.joint_lrs).strip() == "":
        joint_lrs = [args.joint_lr] * 4
    else:
        joint_lrs = _parse_float_list(args.joint_lrs)
        if len(joint_lrs) < 4:
            joint_lrs = (joint_lrs + [joint_lrs[-1]] * (4 - len(joint_lrs)))[:4]

    optimizer_img = torch.optim.AdamW(shared.get_encoder_parameters(), lr=args.joint_lr, weight_decay=args.weight_decay)
    optimizer1 = torch.optim.AdamW(model1.parameters(), lr=joint_lrs[0], weight_decay=args.weight_decay)
    optimizer2 = torch.optim.AdamW(model2.parameters(), lr=joint_lrs[1], weight_decay=args.weight_decay)
    optimizer3 = torch.optim.AdamW(model3.parameters(), lr=joint_lrs[2], weight_decay=args.weight_decay)
    optimizer4 = torch.optim.AdamW(model4.parameters(), lr=joint_lrs[3], weight_decay=args.weight_decay)

    scheduler_img = scheduler1 = scheduler2 = scheduler3 = scheduler4 = None
    detach_stage_schedulers = None

    detach_stage_epochs = _parse_int_list(args.detach_stage_epochs)
    if len(detach_stage_epochs) < 4:
        detach_stage_epochs = (detach_stage_epochs + [detach_stage_epochs[-1]] * (4 - len(detach_stage_epochs)))[:4]
    detach_stage_lrs = _parse_float_list(args.detach_stage_lrs)
    if len(detach_stage_lrs) < 4:
        detach_stage_lrs = (detach_stage_lrs + [detach_stage_lrs[-1]] * (4 - len(detach_stage_lrs)))[:4]

    b1 = detach_stage_epochs[0]
    b2 = b1 + detach_stage_epochs[1]
    b3 = b2 + detach_stage_epochs[2]
    b4 = b3 + detach_stage_epochs[3]

    if args.mode == "joint":
        epochs = int(args.joint_epochs)
        steps_per_epoch = len(train_loader)

        # scheduler_img = torch.optim.lr_scheduler.OneCycleLR(
        #     optimizer_img, max_lr=args.joint_lr, steps_per_epoch=steps_per_epoch, epochs=epochs
        # )
        # scheduler1 = torch.optim.lr_scheduler.OneCycleLR(
        #     optimizer1, max_lr=joint_lrs[0], steps_per_epoch=steps_per_epoch, epochs=epochs
        # )
        # scheduler2 = torch.optim.lr_scheduler.OneCycleLR(
        #     optimizer2, max_lr=joint_lrs[1], steps_per_epoch=steps_per_epoch, epochs=epochs
        # )
        # scheduler3 = torch.optim.lr_scheduler.OneCycleLR(
        #     optimizer3, max_lr=joint_lrs[2], steps_per_epoch=steps_per_epoch, epochs=epochs
        # )
        # scheduler4 = torch.optim.lr_scheduler.OneCycleLR(
        #     optimizer4, max_lr=joint_lrs[3], steps_per_epoch=steps_per_epoch, epochs=epochs
        # )
        # The schedulers are stepped once per batch. The mat path keeps its original
        # epoch-count lengths (so the cosine restarts every 2*(epochs-warm) batches, which old
        # runs were trained with); optollm counts in batches, giving one warm-up + one cosine.
        sched_len = epochs * steps_per_epoch if opto else epochs
        warm_steps = max(1, int(sched_len * 0.05)) if opto else int(epochs * 0.05)
        warm_up_scheduler = torch.optim.lr_scheduler.LinearLR(optimizer_img, start_factor=0.01, end_factor=1.0, total_iters=warm_steps)
        warm_up_scheduler1 = torch.optim.lr_scheduler.LinearLR(optimizer1, start_factor=0.01, end_factor=1.0, total_iters=warm_steps)
        warm_up_scheduler2 = torch.optim.lr_scheduler.LinearLR(optimizer2, start_factor=0.01, end_factor=1.0, total_iters=warm_steps)
        warm_up_scheduler3 = torch.optim.lr_scheduler.LinearLR(optimizer3, start_factor=0.01, end_factor=1.0, total_iters=warm_steps)
        warm_up_scheduler4 = torch.optim.lr_scheduler.LinearLR(optimizer4, start_factor=0.01, end_factor=1.0, total_iters=warm_steps)
        cosine_scheduler_img = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer_img, T_max=sched_len - warm_steps, eta_min=1e-6)
        cosine_scheduler1 = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer1, T_max=sched_len - warm_steps, eta_min=1e-6)
        cosine_scheduler2 = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer2, T_max=sched_len - warm_steps, eta_min=1e-6)
        cosine_scheduler3 = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer3, T_max=sched_len - warm_steps, eta_min=1e-6)
        cosine_scheduler4 = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer4, T_max=sched_len - warm_steps, eta_min=1e-6)
        scheduler_img = torch.optim.lr_scheduler.SequentialLR(optimizer_img, schedulers=[warm_up_scheduler, cosine_scheduler_img], milestones=[warm_steps])
        scheduler1 = torch.optim.lr_scheduler.SequentialLR(optimizer1, schedulers=[warm_up_scheduler1, cosine_scheduler1], milestones=[warm_steps])
        scheduler2 = torch.optim.lr_scheduler.SequentialLR(optimizer2, schedulers=[warm_up_scheduler2, cosine_scheduler2], milestones=[warm_steps])
        scheduler3 = torch.optim.lr_scheduler.SequentialLR(optimizer3, schedulers=[warm_up_scheduler3, cosine_scheduler3], milestones=[warm_steps])
        scheduler4 = torch.optim.lr_scheduler.SequentialLR(optimizer4, schedulers=[warm_up_scheduler4, cosine_scheduler4], milestones=[warm_steps])
    else:
        epochs = int(b4)
        steps_per_epoch = len(train_loader)
        detach_stage_schedulers = [
            torch.optim.lr_scheduler.OneCycleLR(optimizer1, max_lr=detach_stage_lrs[0], steps_per_epoch=steps_per_epoch, epochs=detach_stage_epochs[0]),
            torch.optim.lr_scheduler.OneCycleLR(optimizer2, max_lr=detach_stage_lrs[1], steps_per_epoch=steps_per_epoch, epochs=detach_stage_epochs[1]),
            torch.optim.lr_scheduler.OneCycleLR(optimizer3, max_lr=detach_stage_lrs[2], steps_per_epoch=steps_per_epoch, epochs=detach_stage_epochs[2]),
            torch.optim.lr_scheduler.OneCycleLR(optimizer4, max_lr=detach_stage_lrs[3], steps_per_epoch=steps_per_epoch, epochs=detach_stage_epochs[3]),
        ]
        scheduler_img = torch.optim.lr_scheduler.OneCycleLR(
            optimizer_img, max_lr=args.joint_lr, steps_per_epoch=steps_per_epoch, epochs=epochs
        )

    freeform_loss_mode = args.freeform_loss
    seg_w = tuple(float(x) for x in args.seg_w)
    l1_boost = float(args.l1_boost)
    l1_extra_steps = max(0, int(args.l1_extra_steps))
    concat_l1_lambda = float(args.concat_l1_lambda)
    rfft_lambda = float(args.rfft_lambda)
    phase_lambda = float(args.phase_lambda)
    loss_domain = str(args.loss_domain)
    save_metric = str(args.save_metric)
    tf_ratio = float(args.tf_ratio)
    tf_start = tf_ratio if args.tf_start is None else float(args.tf_start)
    tf_end = tf_start if args.tf_end is None else float(args.tf_end)
    tf_start = max(0.0, min(1.0, tf_start))
    tf_end = max(0.0, min(1.0, tf_end))
    tqdm_every = max(1, int(args.tqdm_every))
    dt_fs = float(args.dt_fs)
    freq_min_thz = float(args.freq_min_thz)
    freq_max_thz = float(args.freq_max_thz)
    log_mag = bool(args.log_mag)
    phase_mag_weighted = bool(args.phase_mag_weighted)
    phase_min_mag_ratio = float(args.phase_min_mag_ratio)
    amp_normalize = not getattr(args, "no_amp_normalize", False)

    os.makedirs(args.save_dir, exist_ok=True)

    in_s, in_e, tg_s, tg_e = (0, 400, 400, 1200)

    print(
        f"[Train] mode={args.mode}, freeform_loss={freeform_loss_mode}, epochs={epochs}, "
        f"batch_size={args.batch_size}, tf={tf_start:.3f}->{tf_end:.3f}, "
        f"loss_domain={loss_domain}, save_metric={save_metric}, "
        f"rfft_lambda={rfft_lambda}, phase_lambda={phase_lambda}"
    )
    print(
        f"[FreqLoss] dt_fs={dt_fs}, band=[{freq_min_thz}, {freq_max_thz}] THz, "
        f"log_mag={log_mag}, amp_normalize={amp_normalize}, phase_mag_weighted={phase_mag_weighted}, "
        f"phase_min_mag_ratio={phase_min_mag_ratio}"
    )
    ch_pred = getattr(args, "channel_prediction", 0)  # 0: all channels; 1/2/3: only that channel (1-indexed)

    def _pred_tgt(pred, tgt):
        if ch_pred == 0:
            return pred, tgt
        return pred[:, :, ch_pred - 1 : ch_pred], tgt[:, :, ch_pred - 1 : ch_pred]

    def _tf_ratio_at_epoch(epoch_idx: int) -> float:
        if epochs <= 1:
            return tf_end
        k = float(epoch_idx) / float(epochs - 1)
        return tf_start + (tf_end - tf_start) * k

    def _tf_mix(pred: torch.Tensor, tgt: torch.Tensor, tf_ratio_now: float, detach_pred: bool = True) -> torch.Tensor:
        pred_used = pred.detach() if detach_pred else pred
        if tf_ratio_now <= 0.0:
            return pred_used
        if tf_ratio_now >= 1.0:
            return tgt.detach()
        mask = (torch.rand(pred.shape[0], 1, 1, device=pred.device) < tf_ratio_now).to(pred.dtype)
        return mask * tgt.detach() + (1.0 - mask) * pred_used

    def _concat_input_with_history(
        base: torch.Tensor,
        *segments: torch.Tensor,
    ) -> torch.Tensor:
        """
        拼接输入历史：以最初的 base（0:400）为开头，再按顺序拼接若干阶段输出/GT 段，
        使序列长度依次为 400, 600, 800, 1000，对应四个 stage 的 seq_len。
        """
        return torch.cat((base, *segments), dim=1)

    def _compose_objective(loss_time: torch.Tensor, loss_amp: torch.Tensor, loss_phase: torch.Tensor) -> torch.Tensor:
        loss_freq = rfft_lambda * loss_amp + phase_lambda * loss_phase
        if loss_domain == "time":
            return loss_time
        if loss_domain == "freq":
            return loss_freq
        return loss_time + loss_freq

    def _scalar_val_by_mode(loss_time: float, loss_amp: float, loss_phase: float, mode_name: str) -> float:
        loss_freq = rfft_lambda * loss_amp + phase_lambda * loss_phase
        if mode_name == "time":
            return loss_time
        if mode_name == "freq":
            return loss_freq
        return loss_time + loss_freq

    print(f"[Data] in=[{in_s}:{in_e}], target=[{tg_s}:{tg_e}]; stages: 400->200, 200->200, 200->200, 200->200")
    print(f"[Channel] predict={'all' if ch_pred == 0 else f'ch{ch_pred}'}")
    print("[Encoder] per-stage (4 independent CNNs)")

    total_loss = []
    total_rfft_loss = []
    total_phase_loss = []
    val_total_loss = []
    freeform_val_segments = []

    best_val = float("inf")

    for epoch in range(epochs):
        tf_ratio_now = _tf_ratio_at_epoch(epoch)
        if args.mode == "detach":
            if epoch < b1:
                active_k = 1
            elif epoch < b2:
                active_k = 2
            elif epoch < b3:
                active_k = 3
            else:
                active_k = 4

            _set_trainable(model1, active_k == 1)
            _set_trainable(model2, active_k == 2)
            _set_trainable(model3, active_k == 3)
            _set_trainable(model4, active_k == 4)
            for k in range(1, 5):
                _set_trainable(shared.get_encoder_module(k), active_k == k)

            opt_stage = [optimizer1, optimizer2, optimizer3, optimizer4][active_k - 1]
            sch_stage = detach_stage_schedulers[active_k - 1]

            loss_sum = 0.0
            rfft_sum = 0.0
            phase_sum = 0.0
            pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{epochs} [Train] detach->m{active_k}")
            for batch_idx, (ori_data, img) in enumerate(pbar):
                ori_data = ori_data.to(device)
                img = img.to(device)

                data = ori_data[:, :, in_s:in_e].permute(0, 2, 1)
                targets = ori_data[:, :, tg_s:tg_e].permute(0, 2, 1)
                if ch_pred != 0:
                    data = data[:, :, ch_pred - 1 : ch_pred]
                    targets = targets[:, :, ch_pred - 1 : ch_pred]
                t1 = targets[:, 0:200, :]
                t2 = targets[:, 200:400, :]
                t3 = targets[:, 400:600, :]
                t4 = targets[:, 600:800, :]

                optimizer_img.zero_grad(set_to_none=True)
                opt_stage.zero_grad(set_to_none=True)

                img_tok1, img_tok2, img_tok3, img_tok4 = (shared.encode_img(img, k) for k in range(1, 5))

                loss_rfft_item = 0.0
                loss_phase_item = 0.0

                if active_k == 1:
                    out1 = model1(data, img_tok1)
                    o1, t1c = _pred_tgt(out1, t1)
                    loss_time = criterion(o1, t1c)

                    lrfft = rfft_magnitude_band_loss(
                        o1/10, t1c/10, criterion,
                        dt_fs=dt_fs,
                        fmin_thz=freq_min_thz,
                        fmax_thz=freq_max_thz,
                        time_dim=1,
                        log_mag=log_mag,
                        normalize_by_target=amp_normalize,
                    )
                    loss_rfft_item = lrfft.item()
                    rfft_sum += loss_rfft_item
                    lphase = rfft_phase_band_loss_cos_sin(
                        o1/10, t1c/10, criterion,
                        dt_fs=dt_fs,
                        fmin_thz=freq_min_thz,
                        fmax_thz=freq_max_thz,
                        time_dim=1,
                        eps=1e-8,
                        mag_weighted=phase_mag_weighted,
                        min_mag_ratio=phase_min_mag_ratio,
                    )
                    loss_phase_item = lphase.item()
                    phase_sum += loss_phase_item
                    loss = _compose_objective(loss_time, lrfft, lphase)

                    lr = sch_stage.get_last_lr()[0]

                elif active_k == 2:
                    with torch.no_grad():
                        out1 = model1(data, img_tok1)
                    inp2 = _tf_mix(out1, t1, tf_ratio_now, detach_pred=True)
                    x2 = _concat_input_with_history(data, inp2)
                    out2 = model2(x2, img_tok2)
                    o2, t2c = _pred_tgt(out2, t2)
                    loss_time = criterion(o2, t2c)

                    lrfft = rfft_magnitude_band_loss(
                        o2/10, t2c/10, criterion,
                        dt_fs=dt_fs,
                        fmin_thz=freq_min_thz,
                        fmax_thz=freq_max_thz,
                        time_dim=1,
                        log_mag=log_mag,
                        normalize_by_target=amp_normalize,
                    )
                    loss_rfft_item = lrfft.item()
                    rfft_sum += loss_rfft_item
                    lphase = rfft_phase_band_loss_cos_sin(
                        out2/10, t2/10, criterion,
                        dt_fs=dt_fs,
                        fmin_thz=freq_min_thz,
                        fmax_thz=freq_max_thz,
                        time_dim=1,
                        eps=1e-8,
                        mag_weighted=phase_mag_weighted,
                        min_mag_ratio=phase_min_mag_ratio,
                    )
                    loss_phase_item = lphase.item()
                    phase_sum += loss_phase_item
                    loss = _compose_objective(loss_time, lrfft, lphase)

                    lr = sch_stage.get_last_lr()[0]

                elif active_k == 3:
                    with torch.no_grad():
                        out1 = model1(data, img_tok1)
                        inp2 = _tf_mix(out1, t1, tf_ratio_now, detach_pred=True)
                        x2 = _concat_input_with_history(data, inp2)
                        out2 = model2(x2, img_tok2)
                    inp3 = _tf_mix(out2, t2, tf_ratio_now, detach_pred=True)
                    x3 = _concat_input_with_history(data, inp2, inp3)
                    out3 = model3(x3, img_tok3)
                    o3, t3c = _pred_tgt(out3, t3)
                    loss_time = criterion(o3, t3c)

                    lrfft = rfft_magnitude_band_loss(
                        o3/10, t3c/10, criterion,
                        dt_fs=dt_fs,
                        fmin_thz=freq_min_thz,
                        fmax_thz=freq_max_thz,
                        time_dim=1,
                        log_mag=log_mag,
                        normalize_by_target=amp_normalize,
                    )
                    loss_rfft_item = lrfft.item()
                    rfft_sum += loss_rfft_item
                    lphase = rfft_phase_band_loss_cos_sin(
                        o3/10, t3c/10, criterion,
                        dt_fs=dt_fs,
                        fmin_thz=freq_min_thz,
                        fmax_thz=freq_max_thz,
                        time_dim=1,
                        eps=1e-8,
                        mag_weighted=phase_mag_weighted,
                        min_mag_ratio=phase_min_mag_ratio,
                    )
                    loss_phase_item = lphase.item()
                    phase_sum += loss_phase_item
                    loss = _compose_objective(loss_time, lrfft, lphase)

                    lr = sch_stage.get_last_lr()[0]

                else:
                    with torch.no_grad():
                        out1 = model1(data, img_tok1)
                        inp2 = _tf_mix(out1, t1, tf_ratio_now, detach_pred=True)
                        x2 = _concat_input_with_history(data, inp2)
                        out2 = model2(x2, img_tok2)
                        inp3 = _tf_mix(out2, t2, tf_ratio_now, detach_pred=True)
                        x3 = _concat_input_with_history(data, inp2, inp3)
                        out3 = model3(x3, img_tok3)
                    inp4 = _tf_mix(out3, t3, tf_ratio_now, detach_pred=True)
                    x4 = _concat_input_with_history(data, inp2, inp3, inp4)
                    out4 = model4(x4, img_tok4)
                    o4, t4c = _pred_tgt(out4, t4)
                    loss_time = criterion(o4, t4c)

                    lrfft = rfft_magnitude_band_loss(
                        out4/10, t4/10, criterion,
                        dt_fs=dt_fs,
                        fmin_thz=freq_min_thz,
                        fmax_thz=freq_max_thz,
                        time_dim=1,
                        log_mag=log_mag,
                        normalize_by_target=amp_normalize,
                    )
                    loss_rfft_item = lrfft.item()
                    rfft_sum += loss_rfft_item
                    lphase = rfft_phase_band_loss_cos_sin(
                        o4/10, t4c/10, criterion,
                        dt_fs=dt_fs,
                        fmin_thz=freq_min_thz,
                        fmax_thz=freq_max_thz,
                        time_dim=1,
                        eps=1e-8,
                        mag_weighted=phase_mag_weighted,
                        min_mag_ratio=phase_min_mag_ratio,
                    )
                    loss_phase_item = lphase.item()
                    phase_sum += loss_phase_item
                    loss = _compose_objective(loss_time, lrfft, lphase)

                    lr = sch_stage.get_last_lr()[0]

                loss.backward()
                optimizer_img.step()
                opt_stage.step()
                scheduler_img.step()
                sch_stage.step()

                loss_sum += loss.item()
                if (batch_idx % tqdm_every == 0) or (batch_idx + 1 == len(train_loader)):
                    postfix = dict(loss=float(loss.item()), lr=lr)
                    postfix["amp"] = loss_rfft_item
                    postfix["phase"] = loss_phase_item
                    postfix["tf"] = tf_ratio_now
                    pbar.set_postfix(postfix)
            # scheduler_img.step()
            # sch_stage.step()

            total_loss.append(loss_sum / (batch_idx + 1))
            total_rfft_loss.append(rfft_sum / (batch_idx + 1))
            total_phase_loss.append(phase_sum / (batch_idx + 1))

        else:
            model1.train(); model2.train(); model3.train(); model4.train()
            # joint 时也只训 encoder1，与 detach 一致
            _set_trainable(shared.get_encoder_module(1), True)
            for k in range(2, 5):
                _set_trainable(shared.get_encoder_module(k), False)

            loss_sum = 0.0
            rfft_sum = 0.0
            phase_sum = 0.0
            seg1_sum = seg2_sum = seg3_sum = seg4_sum = 0.0

            pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{epochs} [Train] joint")
            for batch_idx, (ori_data, img) in enumerate(pbar):
                ori_data = ori_data.to(device)
                img = img.to(device)

                data = ori_data[:, :, in_s:in_e].permute(0, 2, 1)
                targets = ori_data[:, :, tg_s:tg_e].permute(0, 2, 1)
                if ch_pred != 0:
                    data = data[:, :, ch_pred - 1 : ch_pred]
                    targets = targets[:, :, ch_pred - 1 : ch_pred]
                t1 = targets[:, 0:200, :]
                t2 = targets[:, 200:400, :]
                t3 = targets[:, 400:600, :]
                t4 = targets[:, 600:800, :]

                img_tok1, img_tok2, img_tok3, img_tok4 = (shared.encode_img(img, k) for k in range(1, 5))

                if freeform_loss_mode == "concat":
                    # stage1: 仅用最初输入 data，长度 400
                    out1 = model1(data, img_tok1)
                    # stage2: 输入 = 最初 data (0:400) + 第 1 段预测/GT 混合 (0:200)，长度 600
                    inp2 = _tf_mix(out1, t1, tf_ratio_now, detach_pred=True)
                    x2 = _concat_input_with_history(data, inp2)
                    out2 = model2(x2, img_tok2)
                    # stage3: 输入 = data + 段1 + 段2，长度 800
                    inp3 = _tf_mix(out2, t2, tf_ratio_now, detach_pred=True)
                    x3 = _concat_input_with_history(data, inp2, inp3)
                    out3 = model3(x3, img_tok3)
                    # stage4: 输入 = data + 段1 + 段2 + 段3，长度 1000
                    inp4 = _tf_mix(out3, t3, tf_ratio_now, detach_pred=True)
                    x4 = _concat_input_with_history(data, inp2, inp3, inp4)
                    out4 = model4(x4, img_tok4)
                    out = torch.cat((out1, out2, out3, out4), dim=1)
                    out_c, tgt_c = _pred_tgt(out, targets)

                    loss_concat = criterion(out_c, tgt_c)
                    loss_rfft_item = 0.0
                    loss_phase_item = 0.0

                    if concat_l1_lambda > 0:
                        loss_concat = loss_concat + concat_l1_lambda * F.l1_loss(out_c, tgt_c)

                    lrfft = rfft_magnitude_band_loss(
                        out_c/10, tgt_c/10, criterion,
                        dt_fs=dt_fs,
                        fmin_thz=freq_min_thz,
                        fmax_thz=freq_max_thz,
                        time_dim=1,
                        log_mag=log_mag,
                        normalize_by_target=amp_normalize,
                    )
                    loss_rfft_item = lrfft.item()
                    rfft_sum += loss_rfft_item
                    lphase = rfft_phase_band_loss_cos_sin(
                        out_c/10, tgt_c/10, criterion,
                        dt_fs=dt_fs,
                        fmin_thz=freq_min_thz,
                        fmax_thz=freq_max_thz,
                        time_dim=1,
                        eps=1e-8,
                        mag_weighted=phase_mag_weighted,
                        min_mag_ratio=phase_min_mag_ratio,
                    )
                    loss_phase_item = lphase.item()
                    phase_sum += loss_phase_item
                    loss = _compose_objective(loss_concat, lrfft, lphase)

                    optimizer_img.zero_grad(set_to_none=True)
                    optimizer1.zero_grad(set_to_none=True)
                    optimizer2.zero_grad(set_to_none=True)
                    optimizer3.zero_grad(set_to_none=True)
                    optimizer4.zero_grad(set_to_none=True)

                    loss.backward()

                    optimizer_img.step()
                    optimizer1.step(); optimizer2.step(); optimizer3.step(); optimizer4.step()
                    scheduler_img.step()
                    scheduler1.step(); scheduler2.step(); scheduler3.step(); scheduler4.step()

                else:
                    w1 = float(seg_w[0]) * float(args.l1_boost)
                    w2, w3, w4 = float(seg_w[1]), float(seg_w[2]), float(seg_w[3])
                    wsum = (w1 + w2 + w3 + w4) if (w1 + w2 + w3 + w4) != 0 else 1.0

                    out1 = None
                    optimizer_img.zero_grad(set_to_none=True)
                    optimizer1.zero_grad(set_to_none=True)
                    for _ in range(1 + l1_extra_steps):
                        out1 = model1(data, img_tok1)
                        o1, t1c = _pred_tgt(out1, t1)
                        l1 = criterion(o1, t1c)
                        ((w1) * l1).backward()
                    optimizer_img.step()
                    optimizer1.step()
                    scheduler_img.step()
                    scheduler1.step()
                    out1_det = out1.detach()
                    img_tok2_det = img_tok2.detach()
                    lr1 = scheduler1.get_last_lr()[0]

                    optimizer2.zero_grad(set_to_none=True)
                    inp2 = _tf_mix(out1_det, t1, tf_ratio_now, detach_pred=True)
                    x2 = _concat_input_with_history(data, inp2)
                    out2 = model2(x2, img_tok2_det)
                    o2, t2c = _pred_tgt(out2, t2)
                    l2 = criterion(o2, t2c)
                    ((w2) * l2).backward()
                    optimizer2.step()
                    scheduler2.step()
                    out2_det = out2.detach()
                    lr2 = scheduler2.get_last_lr()[0]

                    optimizer3.zero_grad(set_to_none=True)
                    inp3 = _tf_mix(out2_det, t2, tf_ratio_now, detach_pred=True)
                    x3 = _concat_input_with_history(data, inp2, inp3)
                    out3 = model3(x3, img_tok3.detach())
                    o3, t3c = _pred_tgt(out3, t3)
                    l3 = criterion(o3, t3c)
                    ((w3) * l3).backward()
                    optimizer3.step()
                    scheduler3.step()
                    out3_det = out3.detach()
                    lr3 = scheduler3.get_last_lr()[0]

                    optimizer4.zero_grad(set_to_none=True)
                    inp4 = _tf_mix(out3_det, t3, tf_ratio_now, detach_pred=True)
                    x4 = _concat_input_with_history(data, inp2, inp3, inp4)
                    out4 = model4(x4, img_tok4.detach())
                    o4, t4c = _pred_tgt(out4, t4)
                    l4 = criterion(o4, t4c)
                    ((w4) * l4).backward()
                    optimizer4.step()
                    scheduler4.step()
                    lr4 = scheduler4.get_last_lr()[0]

                    loss_time = (w1 * l1 + w2 * l2 + w3 * l3 + w4 * l4) / wsum
                    if loss_domain in ("freq", "hybrid"):
                        optimizer_img.zero_grad(set_to_none=True)
                        optimizer1.zero_grad(set_to_none=True)
                        optimizer2.zero_grad(set_to_none=True)
                        optimizer3.zero_grad(set_to_none=True)
                        optimizer4.zero_grad(set_to_none=True)

                        out1_joint = model1(data, img_tok1)
                        inp2_joint = _tf_mix(out1_joint, t1, tf_ratio_now, detach_pred=False)
                        x2_joint = _concat_input_with_history(data, inp2_joint)
                        out2_joint = model2(x2_joint, img_tok2)
                        inp3_joint = _tf_mix(out2_joint, t2, tf_ratio_now, detach_pred=False)
                        x3_joint = _concat_input_with_history(data, inp2_joint, inp3_joint)
                        out3_joint = model3(x3_joint, img_tok3)
                        inp4_joint = _tf_mix(out3_joint, t3, tf_ratio_now, detach_pred=False)
                        x4_joint = _concat_input_with_history(data, inp2_joint, inp3_joint, inp4_joint)
                        out4_joint = model4(x4_joint, img_tok4)
                        out_joint = torch.cat((out1_joint, out2_joint, out3_joint, out4_joint), dim=1)
                        out_c_joint, tgt_c_joint = _pred_tgt(out_joint, targets)

                        lrfft = rfft_magnitude_band_loss(
                            out_c_joint/10, tgt_c_joint/10, criterion,
                            dt_fs=dt_fs,
                            fmin_thz=freq_min_thz,
                            fmax_thz=freq_max_thz,
                            time_dim=1,
                            log_mag=log_mag,
                            normalize_by_target=amp_normalize,
                        )
                        lphase = rfft_phase_band_loss_cos_sin(
                            out_c_joint/10, tgt_c_joint/10, criterion,
                            dt_fs=dt_fs,
                            fmin_thz=freq_min_thz,
                            fmax_thz=freq_max_thz,
                            time_dim=1,
                            eps=1e-8,
                            mag_weighted=phase_mag_weighted,
                            min_mag_ratio=phase_min_mag_ratio,
                        )
                        loss_freq = _compose_objective(torch.zeros_like(lrfft), lrfft, lphase)
                        loss_freq.backward()

                        optimizer_img.step()
                        optimizer1.step(); optimizer2.step(); optimizer3.step(); optimizer4.step()
                        scheduler_img.step()
                        scheduler1.step(); scheduler2.step(); scheduler3.step(); scheduler4.step()

                        loss_rfft_item = lrfft.item()
                        loss_phase_item = lphase.item()
                        rfft_sum += loss_rfft_item
                        phase_sum += loss_phase_item
                    else:
                        lrfft = torch.zeros((), device=device)
                        lphase = torch.zeros((), device=device)
                        loss_rfft_item = 0.0
                        loss_phase_item = 0.0

                    loss = _compose_objective(loss_time, lrfft, lphase)

                o1, t1c = _pred_tgt(out1, t1)
                o2, t2c = _pred_tgt(out2, t2)
                o3, t3c = _pred_tgt(out3, t3)
                o4, t4c = _pred_tgt(out4, t4)
                seg1_sum += criterion(o1, t1c).item()
                seg2_sum += criterion(o2, t2c).item()
                seg3_sum += criterion(o3, t3c).item()
                seg4_sum += criterion(o4, t4c).item()
                loss_sum += loss.item()

                if ('segment' in freeform_loss_mode) and ((batch_idx % tqdm_every == 0) or (batch_idx + 1 == len(train_loader))):
                    postfix = dict(
                        loss=float(loss.item()),
                        l1=float(criterion(o1, t1c).item()),
                        L1_MSE=float(MSE(o1, t1c).item()),
                        l2=float(criterion(o2, t2c).item()),
                        L2_MSE=float(MSE(o2, t2c).item()),
                        l3=float(criterion(o3, t3c).item()),
                        L3_MSE=float(MSE(o3, t3c).item()),
                        l4=float(criterion(o4, t4c).item()),
                        L4_MSE=float(MSE(o4, t4c).item()),
                        amp=float(loss_rfft_item),
                        phase=float(loss_phase_item),
                        lr1=lr1, lr2=lr2, lr3=lr3, lr4=lr4, tf=float(tf_ratio_now)
                    )
                    pbar.set_postfix(postfix)
                elif ('concat' in freeform_loss_mode) and ((batch_idx % tqdm_every == 0) or (batch_idx + 1 == len(train_loader))):
                    postfix = dict(
                        loss=float(loss.item()),
                        l1=float(criterion(o1, t1c).item()),
                        L1_MSE=float(MSE(o1, t1c).item()),
                        l2=float(criterion(o2, t2c).item()),
                        L2_MSE=float(MSE(o2, t2c).item()),
                        l3=float(criterion(o3, t3c).item()),
                        L3_MSE=float(MSE(o3, t3c).item()),
                        l4=float(criterion(o4, t4c).item()),
                        L4_MSE=float(MSE(o4, t4c).item()),
                        lr=scheduler_img.get_last_lr()[0],
                        tf=float(tf_ratio_now)
                    )
                    postfix["amp"] = loss_rfft_item
                    postfix["phase"] = loss_phase_item
                    pbar.set_postfix(postfix)

            total_loss.append(loss_sum / (batch_idx + 1))
            total_rfft_loss.append(rfft_sum / (batch_idx + 1))
            total_phase_loss.append(phase_sum / (batch_idx + 1))

        model1.eval(); model2.eval(); model3.eval(); model4.eval()
        for e in shared.img_encoders:
            e.eval()

        v_l1_sum = v_l2_sum = v_l3_sum = v_l4_sum = v_concat_sum = v_rfft_sum = v_phase_sum = 0.0

        with torch.no_grad():
            for val_batch_idx, (ori_data, img) in enumerate(tqdm(val_loader, desc=f"Epoch {epoch+1}/{epochs} [Val]")):
                ori_data = ori_data.to(device)
                img = img.to(device)

                data = ori_data[:, :, in_s:in_e].permute(0, 2, 1)
                targets = ori_data[:, :, tg_s:tg_e].permute(0, 2, 1)
                if ch_pred != 0:
                    data = data[:, :, ch_pred - 1 : ch_pred]
                    targets = targets[:, :, ch_pred - 1 : ch_pred]
                t1 = targets[:, 0:200, :]
                t2 = targets[:, 200:400, :]
                t3 = targets[:, 400:600, :]
                t4 = targets[:, 600:800, :]

                img_tok1, img_tok2, img_tok3, img_tok4 = (shared.encode_img(img, k) for k in range(1, 5))

                # Test/Val 时，阶段输入同样使用「最初输入 + 历史预测」的拼接
                out1 = model1(data, img_tok1)  # 长度 400
                x2 = _concat_input_with_history(data, out1)  # 400 + 200 = 600
                out2 = model2(x2, img_tok2)
                x3 = _concat_input_with_history(data, out1, out2)  # 400 + 200 + 200 = 800
                out3 = model3(x3, img_tok3)
                x4 = _concat_input_with_history(data, out1, out2, out3)  # 400 + 200 + 200 + 200 = 1000
                out4 = model4(x4, img_tok4)
                out = torch.cat((out1, out2, out3, out4), dim=1)
                o1, t1c = _pred_tgt(out1, t1)
                o2, t2c = _pred_tgt(out2, t2)
                o3, t3c = _pred_tgt(out3, t3)
                o4, t4c = _pred_tgt(out4, t4)
                out_c, tgt_c = _pred_tgt(out, targets)

                v_l1_sum += criterion(o1, t1c).item()
                v_l2_sum += criterion(o2, t2c).item()
                v_l3_sum += criterion(o3, t3c).item()
                v_l4_sum += criterion(o4, t4c).item()
                v_concat_sum += criterion(out_c, tgt_c).item()

                v_rfft_sum += rfft_magnitude_band_loss(
                    out_c/10, tgt_c/10, criterion,
                    dt_fs=dt_fs,
                    fmin_thz=freq_min_thz,
                    fmax_thz=freq_max_thz,
                    time_dim=1,
                    log_mag=log_mag,
                    normalize_by_target=amp_normalize,
                ).item()

                v_phase_sum += rfft_phase_band_loss_cos_sin(
                    out_c/10, tgt_c/10, criterion,
                    dt_fs=dt_fs,
                    fmin_thz=freq_min_thz,
                    fmax_thz=freq_max_thz,
                    time_dim=1,
                    eps=1e-8,
                    mag_weighted=phase_mag_weighted,
                    min_mag_ratio=phase_min_mag_ratio,
                ).item()

        n = (val_batch_idx + 1)
        v_l1 = v_l1_sum / n
        v_l2 = v_l2_sum / n
        v_l3 = v_l3_sum / n
        v_l4 = v_l4_sum / n
        v_concat = v_concat_sum / n
        v_rfft = v_rfft_sum / n
        v_phase = v_phase_sum / n

        val_metric = _scalar_val_by_mode(v_concat, v_rfft, v_phase, save_metric)
        val_total_loss.append(val_metric)
        freeform_val_segments.append({
            "L1": v_l1, "L2": v_l2, "L3": v_l3, "L4": v_l4,
            "concat": v_concat, "rfft": v_rfft, "phase": v_phase, "metric": val_metric
        })

        print(
            f"Epoch [{epoch+1}/{epochs}] Train={total_loss[-1]:.4f} | "
            f"Val {save_metric}={val_metric:.4f} "
            f"(Time={v_concat:.4f} L1={v_l1:.4f} L2={v_l2:.4f} L3={v_l3:.4f} L4={v_l4:.4f} Amp={v_rfft:.4f} Phase={v_phase:.4f})"
        )

        if val_metric < best_val:
            best_val = val_metric
            for k in range(1, 5):
                torch.save(shared.get_encoder_module(k).state_dict(), os.path.join(args.save_dir, f"stage_img_encoder{k}.ckpt"))
            torch.save(model1.state_dict(), os.path.join(args.save_dir, "stage1.ckpt"))
            torch.save(model2.state_dict(), os.path.join(args.save_dir, "stage2.ckpt"))
            torch.save(model3.state_dict(), os.path.join(args.save_dir, "stage3.ckpt"))
            torch.save(model4.state_dict(), os.path.join(args.save_dir, "stage4.ckpt"))
            print(f"[Saved best] val_{save_metric}={best_val:.6f} -> {args.save_dir}")

    with open(file_path, "w") as f:
        for i in range(len(total_loss)):
            seg = freeform_val_segments[i]
            line = (
                f"Epoch {i+1}, TrainLossUsed={total_loss[i]:.6f}, ValMetric={seg['metric']:.6f}, ValConcat={seg['concat']:.6f}, "
                f"ValL1={seg['L1']:.6f}, ValL2={seg['L2']:.6f}, ValL3={seg['L3']:.6f}, ValL4={seg['L4']:.6f}"
            )
            line += f", TrainAmp={total_rfft_loss[i]:.6f}, ValAmp={seg['rfft']:.6f}"
            line += f", TrainPhase={total_phase_loss[i]:.6f}, ValPhase={seg['phase']:.6f}"
            f.write(line + "\n")

    plt.figure()
    plt.plot(total_loss, label='Train (loss_used)')
    plt.plot(val_total_loss, label='Val (concat)')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.title('Training and Validation Loss (Per-stage img encoders)')
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    # named after the log so runs with different --log_name keep their own curve
    plot_path = os.path.join(logs_dir, os.path.splitext(args.log_name)[0].replace("loss_log", "loss_curve") + ".png")
    plt.savefig(plot_path, dpi=150)
    if args.show_plot:
        plt.show()
    plt.close()
    print(f"[Done] Loss curve: {plot_path}")

    if args.skip_test:
        return

    if opto:
        test_ds = opto_ds["test"]
    else:
        test_time_ds = EMDataset(mat_path, args.test_key, 'test', transform=transforms.ToTensor(), dataset=DATASET)
        test_ds = TimeImgWrapper(test_time_ds, img_test, img_norm=args.img_norm)
    test_loader = DataLoader(test_ds, batch_size=64, shuffle=False,
                             num_workers=args.num_workers, pin_memory=pin_memory, persistent_workers=persistent_workers)

    def _load_ckpt(module, path):
        try:
            ckpt = torch.load(path, map_location=device, weights_only=True)
        except TypeError:
            ckpt = torch.load(path, map_location=device)
        ret = module.load_state_dict(ckpt, strict=False)
        if ret.missing_keys or ret.unexpected_keys:
            print(f"  [Load] {os.path.basename(path)}: missing={len(ret.missing_keys)}, unexpected={len(ret.unexpected_keys)}")
        return ret

    for k in range(1, 5):
        _load_ckpt(shared.get_encoder_module(k), os.path.join(args.save_dir, f"stage_img_encoder{k}.ckpt"))
    _load_ckpt(model1, os.path.join(args.save_dir, "stage1.ckpt"))
    _load_ckpt(model2, os.path.join(args.save_dir, "stage2.ckpt"))
    _load_ckpt(model3, os.path.join(args.save_dir, "stage3.ckpt"))
    _load_ckpt(model4, os.path.join(args.save_dir, "stage4.ckpt"))

    for e in shared.img_encoders:
        e.eval()
    model1.eval(); model2.eval(); model3.eval(); model4.eval()

    t_l1_sum = t_l2_sum = t_l3_sum = t_l4_sum = t_concat_sum = 0.0
    t_rfft_sum = 0.0
    t_phase_sum = 0.0

    with torch.no_grad():
        for batch_idx, (ori_data, img) in enumerate(tqdm(test_loader, desc="[Test]")):
            ori_data = ori_data.to(device)
            img = img.to(device)

            data = ori_data[:, :, in_s:in_e].permute(0, 2, 1)
            targets = ori_data[:, :, tg_s:tg_e].permute(0, 2, 1)
            if ch_pred != 0:
                data = data[:, :, ch_pred - 1 : ch_pred]
                targets = targets[:, :, ch_pred - 1 : ch_pred]
            t1 = targets[:, 0:200, :]
            t2 = targets[:, 200:400, :]
            t3 = targets[:, 400:600, :]
            t4 = targets[:, 600:800, :]

            img_tok1, img_tok2, img_tok3, img_tok4 = (shared.encode_img(img, k) for k in range(1, 5))

            out1 = model1(data, img_tok1)
            x2 = _concat_input_with_history(data, out1)
            out2 = model2(x2, img_tok2)
            x3 = _concat_input_with_history(data, out1, out2)
            out3 = model3(x3, img_tok3)
            x4 = _concat_input_with_history(data, out1, out2, out3)
            out4 = model4(x4, img_tok4)
            out = torch.cat((out1, out2, out3, out4), dim=1)
            o1, t1c = _pred_tgt(out1, t1)
            o2, t2c = _pred_tgt(out2, t2)
            o3, t3c = _pred_tgt(out3, t3)
            o4, t4c = _pred_tgt(out4, t4)
            out_c, tgt_c = _pred_tgt(out, targets)

            t_l1_sum += criterion(o1, t1c).item()
            t_l2_sum += criterion(o2, t2c).item()
            t_l3_sum += criterion(o3, t3c).item()
            t_l4_sum += criterion(o4, t4c).item()
            t_concat_sum += criterion(out_c, tgt_c).item()

            t_rfft_sum += rfft_magnitude_band_loss(
                out_c/10, tgt_c/10, criterion,
                dt_fs=dt_fs,
                fmin_thz=freq_min_thz,
                fmax_thz=freq_max_thz,
                time_dim=1,
                log_mag=log_mag,
                normalize_by_target=amp_normalize,
            ).item()

            t_phase_sum += rfft_phase_band_loss_cos_sin(
                out_c/10, tgt_c/10, criterion,
                dt_fs=dt_fs,
                fmin_thz=freq_min_thz,
                fmax_thz=freq_max_thz,
                time_dim=1,
                eps=1e-8,
                mag_weighted=phase_mag_weighted,
                min_mag_ratio=phase_min_mag_ratio,
            ).item()

    n = batch_idx + 1
    msg = (
        f"[Test] concat={t_concat_sum/n:.4f} "
        f"(L1={t_l1_sum/n:.4f}, L2={t_l2_sum/n:.4f}, L3={t_l3_sum/n:.4f}, L4={t_l4_sum/n:.4f})"
    )
    msg += f" | Amp={t_rfft_sum/n:.4f}"
    msg += f" | Phase={t_phase_sum/n:.4f}"
    print(msg)

    with open(file_path, "a") as f:
        f.write(msg + "\n")


if __name__ == "__main__":
    main()
