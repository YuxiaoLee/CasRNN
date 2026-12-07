import os
import sys
import faulthandler
faulthandler.enable()

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..','..')))
import torch.onnx
from torchvision import transforms
from torch import nn
import torch.nn.init as init
from dataset_process.dataset_full_test_1 import EMDataset
from dataset_process.optollm_freeform import (
    add_optollm_args, build_optollm_datasets, OPTO_BAND_THZ, OPTO_BAND_EDGES_THZ)
import matplotlib.pyplot as plt
from model import PatchTST_CA, PatchTST, BA_PatchTST_CA
from utils.fft_sparam import (
    load_x_uniform_from_file,
    build_sparam_from_data,
    recover_sparam_torch,
    sparam_supervised_loss,
)
from scipy.io import loadmat
import random
import numpy as np
from tqdm import tqdm
import argparse

device = 'cuda' if torch.cuda.is_available() else 'cpu'

def set_seed(seed=42):
    random.seed(seed)         # Python 内置 random 生成器
    np.random.seed(seed)      # Numpy 随机数生成器
    torch.manual_seed(seed)   # PyTorch CPU 随机种子
    torch.cuda.manual_seed(seed)  # PyTorch GPU 随机种子（单个 GPU）
    torch.cuda.manual_seed_all(seed)  # PyTorch 多 GPU（如果有的话）

    # 保证 cudNN 计算确定性
    torch.backends.cudnn.deterministic = True  
    torch.backends.cudnn.benchmark = False  


# ---------------------------------------------------------------------------
# Spectral helpers: the freeform response only carries physics in ~250-500 THz
# (600-1200 nm). Everything the model emits above that band is pure artefact.
# ---------------------------------------------------------------------------
def rfft_bin_freqs_thz(n_out, dt_fs):
    """Frequency of each rfft bin, in THz (1 cycle/fs = 1000 THz)."""
    return np.fft.rfftfreq(n_out, d=dt_fs) * 1000.0


def parseval_weights(n_out, device):
    """w_k such that mean_t y_t^2 = (1/N^2) * sum_k w_k |Y_k|^2 for a real rfft."""
    w = torch.full((n_out // 2 + 1,), 2.0, device=device)
    w[0] = 1.0
    if n_out % 2 == 0:
        w[-1] = 1.0
    return w


def out_of_band_energy(y, oob_mask, pars_w):
    """Out-of-band mean-square of y [B, T, C], in the same units as the time MSE."""
    n_out = y.shape[1]
    Y = torch.fft.rfft(y, dim=1)                       # [B, F, C]
    p = (Y.real ** 2 + Y.imag ** 2) * pars_w[None, :, None]
    return p[:, oob_mask, :].sum(dim=1).mean() / (n_out ** 2)


BAND_EDGES_THZ = [(0.0, 250.0), (250.0, 425.0), (425.0, 500.0),
                  (500.0, 1000.0), (1000.0, 2500.0), (2500.0, np.inf)]

# The physical band is 600-1200 nm = 250-500 THz. The 425 THz edge inside
# BAND_EDGES_THZ is only a reporting subdivision (705 nm) with no physical meaning,
# and the response is badly lopsided across it -- on the test split 250-425 carries
# 94.3% of the target power and 425-500 only 1.9% -- so the two bins have to be
# recombined by power before any "in-band" number means anything.
IN_BAND_THZ = (250.0, 500.0)


def in_band_rel_resid(Pe, Pt, freqs_thz, band=IN_BAND_THZ):
    """Relative residual over the physical band: sum(Pe)/sum(Pt) across the band,
    NOT the mean of the per-bin ratios (which would weight the near-empty 425-500
    bin the same as the one holding all the power). Returns (rel_resid, power_frac)."""
    m = (freqs_thz >= band[0]) & (freqs_thz < band[1])
    if not m.any():
        return float("nan"), 0.0
    e, t = float(Pe[m].sum()), float(Pt[m].sum())
    return e / max(t, 1e-30), t / max(float(Pt.sum()), 1e-30)


def power_envelope_weights(dataset, tg_s, tg_e, floor, device, mode="envelope", max_samples=8000):
    """Dataset-level loss weights w[t, c].

    'envelope': w = Pbar / (E_n[y(t,c)^2] + floor*Pbar)  -- equalises time and channel
    'channel' : w = Pbar / E_n,t[y(.,c)^2]               -- equalises channels only,
                                                            leaves the time envelope alone

    Scaled so a predict-zero model gets the same loss value as under a plain MSE,
    which keeps the number comparable across --loss_weighting settings.
    """
    base = dataset
    while hasattr(base, "dataset"):
        base = base.dataset
    if hasattr(base, "head_waveforms"):         # OptoLLM: traces are generated, not stored
        y = base.head_waveforms(max_samples)[:, :, tg_s:tg_e].to(torch.float64)
    else:
        data = base.input_data                      # [N, C, T]
        n = min(max_samples, data.shape[0])
        y = data[:n, :, tg_s:tg_e].to(torch.float64)   # [n, C, T]
    P = (y ** 2).mean(dim=0).transpose(0, 1)       # [T, C]
    Pbar = P.mean()
    if mode == "channel":
        Pc = P.mean(dim=0, keepdim=True)           # [1, C]
        w = (Pbar / (Pc + floor * Pbar)).expand_as(P).contiguous()
    else:
        w = Pbar / (P + floor * Pbar)
    return w.to(device=device, dtype=torch.float32), P.numpy(), float(Pbar)


def weighted_mse(pred, tgt, w):
    """w: [T, C] broadcast over the batch."""
    return (((pred - tgt) ** 2) * w[None, :, :]).mean()


def block_report(pred, tgt, n_blocks=4):
    """Per-cascade-block relative residual; this is what a plain MSE hides."""
    T = tgt.shape[1] // n_blocks
    out = []
    for k in range(n_blocks):
        a, b = k * T, (k + 1) * T
        e = float(((pred[:, a:b] - tgt[:, a:b]) ** 2).sum())
        t = float((tgt[:, a:b] ** 2).sum())
        out.append(e / max(t, 1e-30))
    return out


def band_residual_report(pred, tgt, freqs_thz):
    """Relative residual power per frequency band; the per-epoch spectral read-out."""
    Fp = torch.fft.rfft(pred, dim=1)
    Ft = torch.fft.rfft(tgt, dim=1)
    Pe = ((Fp - Ft).abs() ** 2).mean(dim=(0, 2))
    Pt = (Ft.abs() ** 2).mean(dim=(0, 2))
    out = []
    for lo, hi in BAND_EDGES_THZ:
        m = (freqs_thz >= lo) & (freqs_thz < hi)
        if not m.any():
            continue
        e, t = float(Pe[m].sum()), float(Pt[m].sum())
        out.append((f"{lo:g}-{hi:g}", e / max(t, 1e-30), e))
    return out


def main():
    # argparse 配置（不使用全局 config）
    parser = argparse.ArgumentParser(description="Freeform PatchTST Training")
    parser.add_argument("--dataset", type=str, choices=["New_Dielectric", "Dielectric", "Freeform", "OptoLLM"], default="Freeform",
                        help="OptoLLM = the 1M OpotLLM spectra as on-the-fly traces (dataset_process/optollm_freeform.py)")
    parser.add_argument("--model_type", type=str, choices=["PatchTST", "PatchTST_CA"], default="PatchTST")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--batch_size", type=int, default=128)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--lr", type=float, default=5e-4) 
    parser.add_argument("--num_workers", type=int, default=0)
    pin = parser.add_mutually_exclusive_group()
    pin.add_argument("--pin_memory", dest="pin_memory", action="store_true")
    pin.add_argument("--no_pin_memory", dest="pin_memory", action="store_false")
    parser.set_defaults(pin_memory=None)
    # model hyperparams
    parser.add_argument("--input_dim", type=int, default=None)
    parser.add_argument("--patch_len", type=int, default=24)
    parser.add_argument("--d_model", type=int, default=256)
    parser.add_argument("--num_heads", type=int, default=8)
    parser.add_argument("--ff_dim", type=int, default=512)
    parser.add_argument("--num_layers", type=int, default=4)
    parser.add_argument("--weight_decay", type=float, default=1e-5)
    # frequency-domain supervised loss options
    parser.add_argument("--use_freq_loss", action="store_true", default=True, help="Enable FFT-domain supervised loss")
    parser.add_argument("--freq_loss_weight", type=float, default = 0, help="Weight for FFT-domain loss")
    parser.add_argument("--x_fs_file", type=str, default="../../dataset/input_fs.txt", help="Reference input signal file (fs units)")
    parser.add_argument("--gt_mat_file", type=str, default="././dataset/raw_data/raw_data/raw_data.mat", help="GT S-parameters .mat file")
    parser.add_argument("--gt_data_var", type=str, default="data", help="If present, use data[N,366] to build S(f)")
    parser.add_argument("--gt_amp_var", type=str, default="amplitude")
    parser.add_argument("--gt_phase_var", type=str, default="phase")
    parser.add_argument("--gt_freq_var", type=str, default="frequencies_thz")
    parser.add_argument("--wl_min_nm", type=float, default=600.0)
    parser.add_argument("--wl_max_nm", type=float, default=1200.0)
    parser.add_argument("--n_wl", type=int, default=61)
    parser.add_argument("--freq_loss_chan_idx", type=int, default=0, help="Channel index for freq loss (0/1/2)")
    parser.add_argument("--align_by_order", action="store_true", default=True, help="Align GT by sample order; set train shuffle False for correctness")
    # out-of-band spectral penalty (the model emits ~30% of its MSE as junk above the physical band)
    parser.add_argument("--oob_loss_weight", type=float, default=0.0,
                        help="Weight on out-of-band output energy, in time-MSE units. Default 0: with the "
                             "shuffle bug fixed the model no longer emits much out-of-band junk, so this is "
                             "an A/B knob rather than a fix. Try 1-10 if the band report shows otherwise.")
    parser.add_argument("--band_lo_thz", type=float, default=None,
                        help="Lower edge of the physical band; content below it is penalised (0 = no low-side penalty). "
                             "Default 0 for Freeform, 176.35 THz (1700 nm) for OptoLLM")
    parser.add_argument("--band_hi_thz", type=float, default=None,
                        help="Upper edge of the physical band, 500 THz = 600 nm = wl_min_nm; "
                             "content above it is penalised. Was 550 THz (545 nm), which let "
                             "500-550 THz through unpenalised even though it is out of band. "
                             "Default 500 for Freeform, 428.27 THz (700 nm) for OptoLLM")
    parser.add_argument("--dt_fs", type=float, default=None,
                        help="Sample spacing in fs; read from the .mat 't' variable when omitted")
    # geometry conditioning (off by default, for A/B against the baseline)
    parser.add_argument("--use_geom", action="store_true", default=False,
                        help="Feed the 64x64 freeform geometry image into every cascade stage")
    parser.add_argument("--grad_clip", type=float, default=1.0,
                        help="Global grad-norm clip over all four models (0 disables)")
    # Measured MSE budget over the 800-step target: y[400:600]=88.8%, y[600:800]=9.6%,
    # y[800:1000]=1.4%, y[1000:1200]=0.3%; and per channel xx=43.8% xy=12.8% yy=43.4%.
    #   'none'     - plain MSE. Block 1 dominates, which is what we want when only the
    #                first cascade block matters. Measured best on block 1.
    #   'channel'  - equalise the three channels but keep the time envelope, so block 1
    #                still dominates. Aimed at xy, which is 2x worse than xx/yy.
    #   'envelope' - equalise over time AND channel. Rescues blocks 2-4 in principle but
    #                measurably HURTS block 1 (ch0 in-band 0.252 vs 0.156 for 'none' at a
    #                comparable point); only use it if the decaying tail matters to you.
    parser.add_argument("--loss_weighting", type=str, choices=["none", "channel", "envelope"],
                        default="none", help="See the comment above the flag for measured trade-offs.")
    parser.add_argument("--loss_weight_floor", type=float, default=0.01,
                        help="Relative floor on the power envelope; caps the max weight at 1/floor")
    parser.add_argument("--run_name", type=str, default=None,
                        help="Write checkpoints to models/<run_name>/ and logs/loss_log_<run_name>.txt "
                             "so A/B runs do not clobber each other")
    add_optollm_args(parser)
    args = parser.parse_args()
    if args.band_lo_thz is None:
        args.band_lo_thz = OPTO_BAND_THZ[0] if args.dataset == "OptoLLM" else 0.0
    if args.band_hi_thz is None:
        args.band_hi_thz = OPTO_BAND_THZ[1] if args.dataset == "OptoLLM" else 500.0
    if args.dataset == "OptoLLM" and not args.run_name:
        args.run_name = "optollm"   # never overwrite the Freeform FF_model*.ckpt in ./models

    # 解析参数
    DATASET = args.dataset
    MODEL_TYPE = args.model_type
    wd = args.weight_decay
    seed = args.seed
    eval_batch_size = args.batch_size
    epochs = args.epochs 
    lr = args.lr
    num_workers = args.num_workers
    pin_memory = torch.cuda.is_available() if args.pin_memory is None else args.pin_memory
    persistent_workers = True if (num_workers and num_workers > 0) else False

    input_dim = args.input_dim if args.input_dim is not None else (3 if DATASET in ("Freeform", "OptoLLM") else 1)
    patch_len = args.patch_len
    d_model = args.d_model
    num_heads = args.num_heads
    ff_dim = args.ff_dim
    num_layers = args.num_layers

    # 固定随机种子
    set_seed(seed)

    cwd = os.getcwd()

    if DATASET == 'New_Dielectric':
        filename = './dataset/dataset.mat'  ##load the .mat file to the current directory and change the name here
        HV_input1 = 'train_data'  # 新数据的变量名
    elif DATASET == 'Dielectric':
        filename = './dataset/Ex_data_average_final_set.mat'
        HV_input1 = 'Ex_train_a'
    elif DATASET == 'Freeform':
        filename = '../../dataset/freeform_data.mat'
        HV_input1 = 'train'
    elif DATASET == 'OptoLLM':
        filename = None  # traces come from build_optollm_datasets below

    dir = os.path.join(cwd,filename) if filename else None

    # band edges for the spectral read-outs
    if DATASET == 'OptoLLM':
        in_band, band_edges, band_label = OPTO_BAND_THZ, OPTO_BAND_EDGES_THZ, "700-1700 nm"
    else:
        in_band, band_edges, band_label = IN_BAND_THZ, BAND_EDGES_THZ, "600-1200 nm"

    if DATASET == 'OptoLLM' and args.use_freq_loss and args.freq_loss_weight > 0:
        raise ValueError("--freq_loss_weight > 0 aligns against the Cas raw_data.mat ground truth by index; "
                         "it is not wired for --dataset OptoLLM")

    # ==== Prepare resources for FFT-domain loss (optional) ====
    # NOTE: this must run *before* the DataLoader is built, because whether the
    # S-parameter loss is really active decides whether the train loader may
    # shuffle. Previously the loader was built first and always ended up with
    # shuffle=False even though the GT file was missing and the loss was off.
    x_uniform_t = None
    dt_seconds = None
    gt_mat = None
    if DATASET == 'Freeform' and args.use_freq_loss and args.freq_loss_weight > 0:
        try:
            x_uniform_np, t_seconds_np = load_x_uniform_from_file(args.x_fs_file, target_len=2500, max_time=None)
            x_uniform_t = torch.from_numpy(x_uniform_np.astype(np.float32)).to(device)  # [T]
            dt_seconds = float(np.mean(np.diff(t_seconds_np)))
            print(f"[FreqLoss] Loaded x_uniform '{args.x_fs_file}': len={len(x_uniform_np)}, dt={dt_seconds:.3e}s")
        except Exception as e:
            print(f"[FreqLoss][WARN] Failed to load '{args.x_fs_file}': {e}. Disabling freq loss.")
            args.use_freq_loss = False
        if args.use_freq_loss:
            try:
                gt_mat = loadmat(args.gt_mat_file)
                print(f"[FreqLoss] Loaded GT MAT: {args.gt_mat_file}; keys={[k for k in gt_mat.keys() if not k.startswith('__')]}")
            except Exception as e:
                print(f"[FreqLoss][WARN] Failed to load GT mat: {e}. Disabling freq loss.")
                args.use_freq_loss = False
    else:
        if args.use_freq_loss and args.freq_loss_weight <= 0:
            print("[FreqLoss] freq_loss_weight=0 -> S-parameter loss skipped entirely "
                  "(it used to be recomputed every batch for a printout only).")
        args.use_freq_loss = False
    freq_active = bool(args.use_freq_loss)

    with_img = bool(args.use_geom and DATASET in ('Freeform', 'OptoLLM'))
    loader_kw = {}
    if DATASET == 'OptoLLM':
        # 1M OpotLLM spectra turned into traces per batch; OpotLLM's own train/val/test split
        opto_ds, opto_cfg = build_optollm_datasets(args, with_img)
        train_dataset, val_dataset = opto_ds['train'], opto_ds['val']
        loader_kw = dict(num_workers=num_workers, pin_memory=pin_memory,
                         persistent_workers=persistent_workers)
        print(f"[OptoLLM] {opto_cfg.describe()} | train={len(train_dataset)} val={len(val_dataset)} "
              f"test={len(opto_ds['test'])} | {args.opto_root}")
    else:
        full_dataset = EMDataset(dir, HV_input1, 'train', transform=transforms.ToTensor(),
                                 dataset=DATASET, with_img=with_img)
        train_size = int(0.8 * len(full_dataset))
        val_size = len(full_dataset) - train_size
        train_dataset, val_dataset = torch.utils.data.random_split(full_dataset, [train_size, val_size], generator=torch.Generator().manual_seed(seed))

    # only the order-aligned S-parameter loss needs a deterministic sample order
    train_shuffle = not (freq_active and args.align_by_order)
    train_loader = torch.utils.data.DataLoader(
        train_dataset,
        batch_size=eval_batch_size,
        shuffle=train_shuffle,
        **loader_kw,
    )
    val_loader = torch.utils.data.DataLoader(
        val_dataset,
        batch_size=eval_batch_size,
        shuffle=False,
        **loader_kw,
    )

    # 打印关键信息，便于确认配置
    print(f"[Args] dataset={DATASET}, model_type={MODEL_TYPE}, batch_size={eval_batch_size}, "
          f"workers={num_workers}, pin_memory={pin_memory}")
    print(f"[Args] train_shuffle={train_shuffle}, freq_loss={freq_active}, "
          f"oob_weight={args.oob_loss_weight}, band=[{args.band_lo_thz},{args.band_hi_thz}] THz, "
          f"use_geom={args.use_geom}, grad_clip={args.grad_clip}")

    if DATASET == 'New_Dielectric':
        model1 = PatchTST.Patchtst(input_dim, patch_len, d_model, num_heads, ff_dim, num_layers, 400, 400).to(device)
        model2 = PatchTST.Patchtst(input_dim, patch_len, d_model, num_heads, ff_dim, num_layers, 400, 400).to(device)
        model3 = PatchTST.Patchtst(input_dim, patch_len, d_model, num_heads, ff_dim, num_layers, 400, 400).to(device)
        model4 = PatchTST.Patchtst(input_dim, patch_len, d_model, num_heads, ff_dim, num_layers, 800, 800).to(device)
    elif DATASET == 'Dielectric':
        model1 = PatchTST.Patchtst(input_dim, patch_len, d_model, num_heads, ff_dim, num_layers, 200, 200).to(device)
        model2 = PatchTST.Patchtst(input_dim, patch_len, d_model, num_heads, ff_dim, num_layers, 400, 400).to(device)
        model3 = PatchTST.Patchtst(input_dim, patch_len, d_model, num_heads, ff_dim, num_layers, 800, 800).to(device)
    elif DATASET in ('Freeform', 'OptoLLM'):
        windows = [(400, 200), (200, 200), (200, 200), (200, 200)]
        if MODEL_TYPE == "BA_PatchTST_CA":
            builders = [lambda seq_len, tw: BA_PatchTST_CA.Patchtst(
                input_dim, patch_len, d_model, num_heads, ff_dim, num_layers, tw, seq_len,).to(device)]
        elif MODEL_TYPE == "PatchTST_CA":
            builders = [lambda seq_len, tw: PatchTST_CA.Patchtst(input_dim, patch_len, d_model, num_heads, ff_dim, num_layers, tw, seq_len).to(device)]
        else:
            builders = [lambda seq_len, tw: PatchTST.Patchtst(input_dim, patch_len, d_model, num_heads, ff_dim, num_layers, tw, seq_len, use_geom=args.use_geom).to(device)]
        if args.use_geom and MODEL_TYPE != "PatchTST":
            raise NotImplementedError(f"--use_geom is only wired for MODEL_TYPE=PatchTST, got {MODEL_TYPE}")
        model1, model2, model3, model4 = [builders[0](seq_len, tw) for (seq_len, tw) in windows]

    # model1.apply(init_weights)
    # model2.apply(init_weights)
    # model3.apply(init_weights)

    criterion = nn.MSELoss()
    if DATASET == 'New_Dielectric':

        optimizer1 = torch.optim.Adam(model1.parameters(), lr=lr,weight_decay=1e-4)
        optimizer2 = torch.optim.Adam(model2.parameters(), lr=lr,weight_decay=1e-4)
        optimizer3 = torch.optim.Adam(model3.parameters(), lr=lr,weight_decay=1e-4)
        optimizer4 = torch.optim.Adam(model4.parameters(), lr=lr,weight_decay=1e-4)
        scheduler1 = torch.optim.lr_scheduler.OneCycleLR(optimizer1, max_lr=lr, steps_per_epoch=len(train_loader), epochs=epochs)
        scheduler2 = torch.optim.lr_scheduler.OneCycleLR(optimizer2, max_lr=lr, steps_per_epoch=len(train_loader), epochs=epochs)
        scheduler3 = torch.optim.lr_scheduler.OneCycleLR(optimizer3, max_lr=lr, steps_per_epoch=len(train_loader), epochs=epochs)
        scheduler4 = torch.optim.lr_scheduler.OneCycleLR(optimizer4, max_lr=lr, steps_per_epoch=len(train_loader), epochs=epochs)

    elif DATASET == 'Dielectric':
        optimizer1 = torch.optim.Adam(model1.parameters(), lr=lr,weight_decay=1e-4)
        optimizer2 = torch.optim.Adam(model2.parameters(), lr=lr,weight_decay=1e-4)
        optimizer3 = torch.optim.Adam(model3.parameters(), lr=lr,weight_decay=1e-4)
        scheduler1 = torch.optim.lr_scheduler.OneCycleLR(optimizer1, max_lr=lr, steps_per_epoch=len(train_loader), epochs=epochs)
        scheduler2 = torch.optim.lr_scheduler.OneCycleLR(optimizer2, max_lr=lr, steps_per_epoch=len(train_loader), epochs=epochs)
        scheduler3 = torch.optim.lr_scheduler.OneCycleLR(optimizer3, max_lr=lr, steps_per_epoch=len(train_loader), epochs=epochs)
    elif DATASET in ('Freeform', 'OptoLLM'):
        optimizer1 = torch.optim.Adam(model1.parameters(), lr=lr,weight_decay=wd)
        optimizer2 = torch.optim.Adam(model2.parameters(), lr=lr,weight_decay=wd)
        optimizer3 = torch.optim.Adam(model3.parameters(), lr=lr,weight_decay=wd)
        optimizer4 = torch.optim.Adam(model4.parameters(), lr=lr,weight_decay=wd)
        scheduler1 = torch.optim.lr_scheduler.OneCycleLR(optimizer1, max_lr=lr, steps_per_epoch=len(train_loader), epochs=epochs)
        scheduler2 = torch.optim.lr_scheduler.OneCycleLR(optimizer2, max_lr=lr, steps_per_epoch=len(train_loader), epochs=epochs)
        scheduler3 = torch.optim.lr_scheduler.OneCycleLR(optimizer3, max_lr=lr, steps_per_epoch=len(train_loader), epochs=epochs)
        scheduler4 = torch.optim.lr_scheduler.OneCycleLR(optimizer4, max_lr=lr, steps_per_epoch=len(train_loader), epochs=epochs)

    # ==== Out-of-band spectral penalty setup (Freeform / OptoLLM only) ====
    oob_mask = None
    band_freqs_thz = None
    if DATASET in ('Freeform', 'OptoLLM'):
        dt_fs = args.dt_fs
        if dt_fs is None and DATASET == 'OptoLLM':
            dt_fs = opto_cfg.dt_fs
        elif dt_fs is None:
            try:
                t_axis = np.asarray(loadmat(dir, variable_names=['t'])['t']).squeeze()
                dt_fs = float(np.mean(np.diff(t_axis)))
            except Exception as e:
                dt_fs = 0.10002434689024012
                print(f"[Band][WARN] could not read 't' from the .mat ({e}); using dt={dt_fs} fs")
        n_out = 800  # target window 400:1200
        band_freqs_thz = rfft_bin_freqs_thz(n_out, dt_fs)
        oob_np = (band_freqs_thz < args.band_lo_thz) | (band_freqs_thz > args.band_hi_thz)
        oob_mask = torch.from_numpy(oob_np).to(device)
        pars_w = parseval_weights(n_out, device)
        band_freqs_t = torch.from_numpy(band_freqs_thz).to(device)
        print(f"[Band] dt={dt_fs:.5f} fs, bin={band_freqs_thz[1]:.2f} THz, "
              f"Nyquist={band_freqs_thz[-1]:.0f} THz, "
              f"{int(oob_np.sum())}/{oob_np.size} bins penalised as out-of-band")
        cascade_params = [p for m in (model1, model2, model3, model4) for p in m.parameters()]

        # ==== loss weighting over the decaying ringdown ====
        if args.loss_weighting != "none":
            loss_w, P_prof, Pbar = power_envelope_weights(
                train_dataset, 400, 1200, args.loss_weight_floor, device, mode=args.loss_weighting)
            blk = [P_prof[200*k:200*(k+1)].mean() for k in range(4)]
            chp = P_prof.mean(axis=0)
            print(f"[LossW] '{args.loss_weighting}' weighting on, range "
                  f"{float(loss_w.min()):.2f} - {float(loss_w.max()):.2f}")
        else:
            loss_w = None
            _, P_prof, _ = power_envelope_weights(train_dataset, 400, 1200, 1.0, device)
            blk = [P_prof[200*k:200*(k+1)].mean() for k in range(4)]
            chp = P_prof.mean(axis=0)
            print("[LossW] plain unweighted MSE")
        print("[LossW] MSE budget per block: " +
              ", ".join(f"y[{400+200*k}:{600+200*k}]={100*b/sum(blk):.1f}%" for k, b in enumerate(blk)))
        print("[LossW] MSE budget per channel: " +
              ", ".join(f"{n}={100*p/chp.sum():.1f}%" for n, p in zip(("xx", "xy", "yy"), chp)))

    ckpt_dir = os.path.join("./models", args.run_name) if args.run_name else "./models"
    os.makedirs(ckpt_dir, exist_ok=True)
    log_name = f"loss_log_{args.run_name}.txt" if args.run_name else "loss_log.txt"
    print(f"[Out] checkpoints -> {ckpt_dir}, log -> logs/{log_name}")

    total_loss = []
    val_total_loss = []
    for epoch in range(epochs):
        if DATASET == 'New_Dielectric':
            model1.train()
            model2.train()
            model3.train()
            model4.train()
            loss_sum = 0
            lr1 = scheduler1.get_last_lr()[0]
            # epoch-level freq accumulators
            train_amp_sum_epoch = 0.0
            train_phase_sum_epoch = 0.0
            train_batches_with_freq = 0
            pbar = tqdm(train_loader, desc=f"Epoch {epoch + 1}/{epochs} [Train]")
            for batch_idx, (ori_data) in enumerate(pbar):
                # data = ori_data[:, :, 100:300]
                # targets = ori_data[:, :, 300:1700]
                data = ori_data[:, :, 100:500]
                targets = ori_data[:, :, 500:2500]
                data = data.permute(0,2,1)
                targets = targets.permute(0,2,1)
                #print(data.shape) [128, 200, ,1] [batch_size, seq, value]
                data = data.to(device)
                targets = targets.to(device)
                batch_size = targets.shape[1]
                outputs1 = model1(data)
                data1 = torch.cat((data,outputs1),dim=1)
                # outputs2 = model2(data1)
                # data2 = torch.cat((data1,outputs2),dim=1)
                # outputs3 = model3(data2)
                # output = torch.cat((outputs1, outputs2, outputs3), dim=1)
                outputs2 = model2(outputs1)
                outputs3 = model3(outputs2)
                data1 = torch.cat((outputs2,outputs3),dim=1)
                outputs4 = model4(data1)
                output = torch.cat((outputs1,outputs2,outputs3,outputs4),dim=1)
                loss = criterion(output, targets)
                #print(device)
                #print(f'epoch{epoch}, loss:{loss}')

                optimizer1.zero_grad()
                optimizer2.zero_grad()
                optimizer3.zero_grad()
                optimizer4.zero_grad()
                loss.backward()
                optimizer1.step()
                optimizer2.step()
                optimizer3.step()
                optimizer4.step()
                loss_sum += loss.detach()
                scheduler1.step()
                scheduler2.step()
                scheduler3.step()
                scheduler4.step()


            train_loss = loss_sum.item() / (batch_idx + 1)
            total_loss.append(train_loss)

            # 验证
            model1.eval()
            model2.eval()
            model3.eval()
            model4.eval()
            val_loss_sum = 0.
            with torch.no_grad():
                for val_batch_idx, (ori_data) in enumerate(tqdm(val_loader, desc=f"Epoch {epoch + 1}/{epochs} [Val]")):
                    data = ori_data[:, :, 100:500]
                    targets = ori_data[:, :, 500:2500]
                    data = data.permute(0, 2, 1).to(device)
                    targets = targets.permute(0, 2, 1).to(device)

                    output1 = model1(data)
                    output2 = model2(output1)
                    output3 = model3(output2)
                    data1 = torch.cat((output2, output3), dim=1)
                    output4 = model4(data1)
                    output = torch.cat((output1, output2, output3, output4), dim=1)
                    val_loss_sum += criterion(output, targets).item()

            val_loss = val_loss_sum / (val_batch_idx + 1)
            val_total_loss.append(val_loss)
            print(f"Epoch [{epoch + 1}/50], lr:{lr1}, Train Loss: {train_loss:.4f}, Val Loss: {val_loss:.4f}")
            folder_name = './models'
            if not os.path.exists(folder_name):
                os.makedirs(folder_name)

            torch.save(model1.state_dict(), './models/ND_model1.ckpt')
            torch.save(model2.state_dict(), './models/ND_model2.ckpt')
            torch.save(model3.state_dict(), './models/ND_model3.ckpt')
            torch.save(model4.state_dict(), './models/ND_model4.ckpt')
        elif DATASET == 'Dielectric':
            model1.train()
            model2.train()
            model3.train()
            loss_sum = 0
            lr1 = scheduler1.get_last_lr()[0]
            for batch_idx, (ori_data) in enumerate(tqdm(train_loader, desc=f"Epoch {epoch + 1}/{epochs} [Train]")):
                data = ori_data[:, :, 100:300]
                targets = ori_data[:, :, 300:1700]
                data = data.permute(0,2,1)
                targets = targets.permute(0,2,1)
                #print(data.shape) [128, 200, ,1] [batch_size, seq, value]
                data = data.to(device)
                targets = targets.to(device)
                batch_size = targets.shape[1]
                outputs1 = model1(data)
                data1 = torch.cat((data,outputs1),dim=1)
                outputs2 = model2(data1)
                data2 = torch.cat((data1,outputs2),dim=1)
                
                outputs3 = model3(data2)
                output = torch.cat((outputs1, outputs2, outputs3), dim=1)
                loss = criterion(output, targets)
                #print(device)
                #print(f'epoch{epoch}, loss:{loss}')

                optimizer1.zero_grad()
                optimizer2.zero_grad()
                optimizer3.zero_grad()
                loss.backward()
                optimizer1.step()
                optimizer2.step()
                optimizer3.step()
                loss_sum += loss.detach()
                scheduler1.step()
                scheduler2.step()
                scheduler3.step()
            train_loss = loss_sum.item() / (batch_idx + 1)
            total_loss.append(train_loss)
            # 验证

            model1.eval()
            model2.eval()
            model3.eval()
            val_loss_sum = 0.
            with torch.no_grad():
                for val_batch_idx, (ori_data) in enumerate(tqdm(val_loader, desc=f"Epoch {epoch + 1}/{epochs} [Val]")):
                    data = ori_data[:, :, 100:300]
                    targets = ori_data[:, :, 300:1700]
                    data = data.permute(0, 2, 1).to(device)
                    targets = targets.permute(0, 2, 1).to(device)

                    output1 = model1(data)
                    data1 = torch.cat((data,output1),dim=1)
                    output2 = model2(data1)
                    data2 = torch.cat((data1,output2),dim=1)
                    output3 = model3(data2)
                    output = torch.cat((output1, output2, output3), dim=1)
                    val_loss_sum += criterion(output, targets).item()
            val_loss = val_loss_sum / (val_batch_idx + 1)
            val_total_loss.append(val_loss)
            print(f"Epoch [{epoch + 1}/50], lr:{lr1}, Train Loss: {train_loss:.4f}, Val Loss: {val_loss:.4f}")
            folder_name = './models'
            if not os.path.exists(folder_name):
                os.makedirs(folder_name)

            torch.save(model1.state_dict(), './models/model1.ckpt')
            torch.save(model2.state_dict(), './models/model2.ckpt')
            torch.save(model3.state_dict(), './models/model3.ckpt')
        elif DATASET in ('Freeform', 'OptoLLM'):
            model1.train()
            model2.train()
            model3.train()
            model4.train()
            loss_sum = 0
            lr1 = scheduler1.get_last_lr()[0]
            in_s, in_e, tg_s, tg_e = (0, 400, 400, 1200)
            # epoch-level freq accumulators
            train_amp_sum_epoch = 0.0
            train_phase_sum_epoch = 0.0
            train_batches_with_freq = 0
            train_oob_sum_epoch = 0.0
            loss_time_sum = 0.0   # reported separately so it stays comparable across configs
            pbar = tqdm(train_loader, desc=f"Epoch {epoch + 1}/{epochs} [Train]")
            for batch_idx, (batch) in enumerate(pbar):
                if with_img:
                    ori_data, img = batch
                    img = img.to(device)
                else:
                    ori_data, img = batch, None
                data = ori_data[:, :, in_s:in_e]
                targets = ori_data[:, :, tg_s:tg_e]
                data = data.permute(0,2,1)
                targets = targets.permute(0,2,1)
                data = data.to(device)
                targets = targets.to(device)
                output1 = model1(data, img) if with_img else model1(data)
                output2 = model2(output1, img) if with_img else model2(output1)
                output3 = model3(output2, img) if with_img else model3(output2)
                output4 = model4(output3, img) if with_img else model4(output3)
                output = torch.cat((output1, output2, output3, output4), dim=1)
                loss_time = criterion(output, targets)          # reported, always plain MSE
                loss_fit = loss_time if loss_w is None else weighted_mse(output, targets, loss_w)

                # Penalise energy the model emits outside the physical band. This is
                # not covered by the time MSE in any useful way: it is spread over
                # ~360 bins there and the optimiser never removes it.
                if args.oob_loss_weight > 0:
                    loss_oob = out_of_band_energy(output, oob_mask, pars_w)
                    train_oob_sum_epoch += float(loss_oob.detach())
                else:
                    loss_oob = torch.tensor(0.0, device=device)

                # Optional FFT-domain supervised loss (align by order)
                if freq_active:
                    # y_time: [B, 2500, C] -> pick channel
                    y_head = ori_data[:, :, :400].permute(0, 2, 1).to(device)  # [B, 400, C]
                    y_full = torch.cat([y_head, output], dim=1) / 100  # [B, 2500, C]
                    ch = max(0, min(args.freq_loss_chan_idx, y_full.shape[-1]-1))
                    y_ch = y_full[:, :, ch]  # [B, 2500]
                    # recover S
                    freq_pos_thz, S_rec_pos = recover_sparam_torch(y_ch, x_uniform_t, dt_seconds)  # [F], [B,F]
                    # build GT for these batch indices (align-by-order requires shuffle=False)
                    if args.align_by_order:
                        batch_start = batch_idx * eval_batch_size
                        sidx_base = 0  # 0 for Freeform train split
                        # Map batch samples to original dataset indices to align with GT order
                        if hasattr(train_dataset, "indices"):
                            idx_slice = train_dataset.indices[batch_start: batch_start + y_ch.shape[0]]
                            idxs = np.array(idx_slice, dtype=np.int64)
                        else:
                            idxs = np.arange(batch_start, batch_start + y_ch.shape[0], dtype=np.int64)
                        if args.gt_data_var in gt_mat:
                            data_raw = gt_mat[args.gt_data_var]
                            gt_freqs_thz, _ = build_sparam_from_data(data_raw, 0, ch, args.wl_min_nm, args.wl_max_nm, args.n_wl)
                            gt_S_batch = []
                            for si in idxs:
                                _, s_ci = build_sparam_from_data(data_raw, int(si + sidx_base), ch,
                                                                 args.wl_min_nm, args.wl_max_nm, args.n_wl)
                                gt_S_batch.append(s_ci)
                            gt_S_batch = np.stack(gt_S_batch, axis=0)  # [B, n_wl]
                        else:
                            amp_gt = gt_mat[args.gt_amp_var]
                            phase_gt = gt_mat[args.gt_phase_var]
                            gt_freqs_thz = gt_mat[args.gt_freq_var].squeeze()
                            gt_S_batch = []
                            for si in idxs:
                                if amp_gt.ndim == 3:
                                    s_ci = amp_gt[int(si), ch] * np.exp(1j * phase_gt[int(si), ch])
                                else:
                                    s_ci = amp_gt[int(si)] * np.exp(1j * phase_gt[int(si)])
                                gt_S_batch.append(s_ci)
                            gt_S_batch = np.stack(gt_S_batch, axis=0)  # [B, n_wl]
                    else:
                        gt_freqs_thz = None
                        gt_S_batch = None

                    if gt_freqs_thz is not None:
                        # compute supervised loss per batch (mean over batch)
                        total_loss_batch = torch.tensor(0.0, device=device)
                        amp_sum = 0.0
                        phase_sum = 0.0
                        for bi in range(y_ch.shape[0]):
                            loss_f, amp_mse_bi, phase_mse_bi = sparam_supervised_loss(
                                S_rec_pos[bi:bi+1, :], freq_pos_thz,
                                gt_freqs_thz, gt_S_batch[bi],
                                amp_weight=1.0, phase_weight=1.0
                            )
                            total_loss_batch = total_loss_batch + loss_f
                            amp_sum += float(amp_mse_bi.item())
                            phase_sum += float(phase_mse_bi.item())
                        loss_freq = total_loss_batch / y_ch.shape[0]
                        amp_avg = amp_sum / max(1, y_ch.shape[0])
                        phase_avg = phase_sum / max(1, y_ch.shape[0])
                        # print without breaking progress bar
                        pbar.set_postfix_str(f"amp={amp_avg:.3e} | phase={phase_avg:.3e}")
                        train_amp_sum_epoch += amp_avg
                        train_phase_sum_epoch += phase_avg
                        train_batches_with_freq += 1
                    else:
                        loss_freq = torch.tensor(0.0, device=device)
                    loss = loss_fit + args.freq_loss_weight * loss_freq
                else:
                    loss = loss_fit
                loss = loss + args.oob_loss_weight * loss_oob

                optimizer1.zero_grad()
                optimizer2.zero_grad()
                optimizer3.zero_grad()
                optimizer4.zero_grad()
                loss.backward()
                if args.grad_clip > 0:
                    # one global norm over the whole cascade: the four models are
                    # trained as a single chained graph
                    torch.nn.utils.clip_grad_norm_(cascade_params, args.grad_clip)
                optimizer1.step()
                optimizer2.step()
                optimizer3.step()
                optimizer4.step()
                loss_sum += loss.detach()
                loss_time_sum += float(loss_time.detach())
                scheduler1.step()
                scheduler2.step()
                scheduler3.step()
                scheduler4.step()

            # the logged train loss is the plain time MSE, not the full objective,
            # so it stays comparable across --oob_loss_weight / --use_geom settings
            train_loss = loss_time_sum / (batch_idx + 1)
            train_objective = loss_sum.item() / (batch_idx + 1)
            total_loss.append(train_loss)
            train_oob = train_oob_sum_epoch / (batch_idx + 1)

            # 验证
            model1.eval()
            model2.eval()
            model3.eval()
            model4.eval()
            val_loss_sum = 0.
            val_amp_sum = 0.0
            val_phase_sum = 0.0
            val_batches_with_freq = 0
            val_oob_sum = 0.0
            val_Pe = torch.zeros(oob_mask.numel(), device=device)
            val_Pt = torch.zeros(oob_mask.numel(), device=device)
            val_blk_e = [0.0] * 4
            val_blk_t = [0.0] * 4
            with torch.no_grad():
                in_s, in_e, tg_s, tg_e = (0, 400, 400, 1200)
                for val_batch_idx, (batch) in enumerate(tqdm(val_loader, desc=f"Epoch {epoch + 1}/{epochs} [Val]")):
                    if with_img:
                        ori_data, img = batch
                        img = img.to(device)
                    else:
                        ori_data, img = batch, None
                    data = ori_data[:, :, in_s:in_e]
                    targets = ori_data[:, :, tg_s:tg_e]
                    data = data.permute(0, 2, 1).to(device)
                    targets = targets.permute(0, 2, 1).to(device)

                    output1 = model1(data, img) if with_img else model1(data)
                    output2 = model2(output1, img) if with_img else model2(output1)
                    output3 = model3(output2, img) if with_img else model3(output2)
                    output4 = model4(output3, img) if with_img else model4(output3)
                    output = torch.cat((output1, output2, output3, output4), dim=1)
                    loss_time_val = criterion(output, targets)
                    val_oob_sum += float(out_of_band_energy(output, oob_mask, pars_w))

                    # accumulate the spectral read-out
                    Fp = torch.fft.rfft(output, dim=1)
                    Ft = torch.fft.rfft(targets, dim=1)
                    val_Pe += ((Fp - Ft).abs() ** 2).mean(dim=2).sum(dim=0)
                    val_Pt += (Ft.abs() ** 2).mean(dim=2).sum(dim=0)
                    for _k in range(4):
                        _a, _b = 200 * _k, 200 * (_k + 1)
                        val_blk_e[_k] += float(((output[:, _a:_b] - targets[:, _a:_b]) ** 2).sum())
                        val_blk_t[_k] += float((targets[:, _a:_b] ** 2).sum())

                    if freq_active:
                        # build y_full for validation and compute recovered S
                        y_head = ori_data[:, :, :400].permute(0, 2, 1).to(device)
                        y_full = torch.cat([y_head, output], dim=1) / 100  # no scaling change here
                        ch = max(0, min(args.freq_loss_chan_idx, y_full.shape[-1]-1))
                        y_ch = y_full[:, :, ch]
                        freq_pos_thz, S_rec_pos = recover_sparam_torch(y_ch, x_uniform_t, dt_seconds)
                        # map to original indices from val_dataset
                        batch_start = val_batch_idx * eval_batch_size
                        if hasattr(val_dataset, "indices"):
                            idx_slice = val_dataset.indices[batch_start: batch_start + y_ch.shape[0]]
                            idxs = np.array(idx_slice, dtype=np.int64)
                        else:
                            idxs = np.arange(batch_start, batch_start + y_ch.shape[0], dtype=np.int64)
                        # build GT
                        if args.gt_data_var in gt_mat:
                            data_raw = gt_mat[args.gt_data_var]
                            gt_freqs_thz, _ = build_sparam_from_data(data_raw, 0, ch, args.wl_min_nm, args.wl_max_nm, args.n_wl)
                            gt_S_batch = []
                            for si in idxs:
                                _, s_ci = build_sparam_from_data(data_raw, int(si), ch,
                                                                 args.wl_min_nm, args.wl_max_nm, args.n_wl)
                                gt_S_batch.append(s_ci)
                            gt_S_batch = np.stack(gt_S_batch, axis=0)
                        else:
                            amp_gt = gt_mat[args.gt_amp_var]
                            phase_gt = gt_mat[args.gt_phase_var]
                            gt_freqs_thz = gt_mat[args.gt_freq_var].squeeze()
                            gt_S_batch = []
                            for si in idxs:
                                if amp_gt.ndim == 3:
                                    s_ci = amp_gt[int(si), ch] * np.exp(1j * phase_gt[int(si), ch])
                                else:
                                    s_ci = amp_gt[int(si)] * np.exp(1j * phase_gt[int(si)])
                                gt_S_batch.append(s_ci)
                            gt_S_batch = np.stack(gt_S_batch, axis=0)
                        # compute batch mean freq loss and stats
                        total_loss_batch = torch.tensor(0.0, device=device)
                        amp_sum_b = 0.0
                        phase_sum_b = 0.0
                        for bi in range(y_ch.shape[0]):
                            loss_f, amp_mse_bi, phase_mse_bi = sparam_supervised_loss(
                                S_rec_pos[bi:bi+1, :], freq_pos_thz,
                                gt_freqs_thz, gt_S_batch[bi],
                                amp_weight=1.0, phase_weight=1.0
                            )
                            total_loss_batch = total_loss_batch + loss_f
                            amp_sum_b += float(amp_mse_bi.item())
                            phase_sum_b += float(phase_mse_bi.item())
                        loss_freq_val = total_loss_batch / y_ch.shape[0]
                        val_loss_sum += loss_time_val + args.freq_loss_weight * loss_freq_val
                        val_amp_sum += (amp_sum_b / max(1, y_ch.shape[0]))
                        val_phase_sum += (phase_sum_b / max(1, y_ch.shape[0]))
                        val_batches_with_freq += 1
                    else:
                        val_loss_sum += loss_time_val

            val_loss = val_loss_sum.item() / (val_batch_idx + 1)
            val_total_loss.append(val_loss)

            # epoch summary print
            if freq_active and train_batches_with_freq > 0:
                train_amp_epoch = train_amp_sum_epoch / train_batches_with_freq
                train_phase_epoch = train_phase_sum_epoch / train_batches_with_freq
                train_amp_str = f"{train_amp_epoch:.6e}"
                train_phase_str = f"{train_phase_epoch:.6e}"
            else:
                train_amp_str = "-"
                train_phase_str = "-"
            if freq_active and val_batches_with_freq > 0:
                val_amp_epoch = val_amp_sum / val_batches_with_freq
                val_phase_epoch = val_phase_sum / val_batches_with_freq
                val_amp_str = f"{val_amp_epoch:.6e}"
                val_phase_str = f"{val_phase_epoch:.6e}"
            else:
                val_amp_str = "-"
                val_phase_str = "-"
            val_oob = val_oob_sum / (val_batch_idx + 1)
            print(
                f"Epoch [{epoch + 1}/{epochs}], lr:{lr1} | "
                f"Train: time={train_loss:.4f}, obj={train_objective:.4f}, oob={train_oob:.4f}, "
                f"amp={train_amp_str}, phase={train_phase_str} | "
                f"Val: time={val_loss:.4f}, oob={val_oob:.4f}, amp={val_amp_str}, phase={val_phase_str}"
            )
            # per-band relative residual on the validation split
            Pe_np = (val_Pe / max(1, val_batch_idx + 1)).cpu().numpy()
            Pt_np = (val_Pt / max(1, val_batch_idx + 1)).cpu().numpy()
            parts = []
            for lo, hi in band_edges:
                m = (band_freqs_thz >= lo) & (band_freqs_thz < hi)
                if not m.any():
                    continue
                e, t = float(Pe_np[m].sum()), float(Pt_np[m].sum())
                hi_s = "inf" if not np.isfinite(hi) else f"{hi:g}"
                parts.append(f"{lo:g}-{hi_s}:{e/max(t,1e-30):.3f}"
                             f"({100*e/max(Pe_np.sum(),1e-30):.0f}%)")
            print(f"  [Val band  rel-resid(%of MSE)]  " + "  ".join(parts))
            ib_r, ib_p = in_band_rel_resid(Pe_np, Pt_np, band_freqs_thz, band=in_band)
            print(f"  [Val in-band {in_band[0]:g}-{in_band[1]:g} THz]  "
                  f"rel-resid={ib_r:.3f}   ({100*ib_p:.1f}% of target power)")
            print("  [Val block rel-resid]  " + "  ".join(
                f"y[{400+200*k}:{600+200*k}]={val_blk_e[k]/max(val_blk_t[k],1e-30):.3f}"
                for k in range(4)) + "   (1.0 = no better than predicting zero)")
            folder_name = ckpt_dir

            if torch.cuda.is_available():
                torch.cuda.synchronize()
            def _cpu_sd(m):
                return {k: v.detach().cpu().clone().contiguous() for k, v in m.state_dict().items()}
            torch.save(_cpu_sd(model1), os.path.join(folder_name, 'FF_model1.ckpt'))
            torch.save(_cpu_sd(model2), os.path.join(folder_name, 'FF_model2.ckpt'))
            torch.save(_cpu_sd(model3), os.path.join(folder_name, 'FF_model3.ckpt'))
            torch.save(_cpu_sd(model4), os.path.join(folder_name, 'FF_model4.ckpt'))

    base_dir = os.path.dirname(os.path.abspath(__file__))
    logs_dir = os.path.join(base_dir, "logs")

    # 创建日志目录
    os.makedirs(logs_dir, exist_ok=True)

    # 生成保存文件的路径
    file_path = os.path.join(logs_dir, log_name)

    # 保存文件
    with open(file_path, "w") as file:
        # config header so A/B runs stay identifiable in the log
        file.write(f"# dataset={DATASET} model={MODEL_TYPE} epochs={epochs} bs={eval_batch_size} lr={lr} wd={wd} "
                   f"seed={seed} use_geom={args.use_geom} oob_w={args.oob_loss_weight} "
                   f"band=[{args.band_lo_thz},{args.band_hi_thz}] grad_clip={args.grad_clip} "
                   f"freq_loss={args.use_freq_loss}\n")
        if DATASET == 'OptoLLM':
            file.write(f"# optollm: {opto_cfg.describe()} train={len(train_dataset)} val={len(val_dataset)}\n")
        for epoch, (train_l, val_l) in enumerate(zip(total_loss, val_total_loss), 1):
            file.write(f"Epoch {epoch}, Train Loss: {train_l:.4f}, Val Loss: {val_l:.4f}")
            file.write("\n")

    plt.figure()
    plt.plot(total_loss, label='Training Loss')
    plt.plot(val_total_loss, label='Validation Loss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.title('Training and Validation Loss')
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.show()

    folder_name = './models'
    if not os.path.exists(folder_name):
        os.makedirs(folder_name)

    # test
    cwd = os.getcwd()
    if DATASET == 'New_Dielectric':
        filename = './dataset/dataset.mat'  ##load the .mat file to the current directory and change the name here
        HV_input1 = 'test_data'  ##variable name for the HV in the .mat.file

    elif DATASET == 'Dielectric':
        filename = './dataset/Ex_data_average_final_set.mat'  ##load the .mat file to the current directory and change the name here
        HV_input1 = 'Ex_test_a'  ##variable name for the HV in the .mat.file

    elif DATASET == 'Freeform':
        filename = '../../dataset/freeform_data.mat'
        HV_input1 = 'test'

    if DATASET == 'OptoLLM':
        test = opto_ds['test']
    else:
        dir = os.path.join(cwd, filename)
        test = EMDataset(dir, HV_input1, 'test', transform=transforms.ToTensor(), dataset=DATASET,
                         with_img=with_img)
    dataloader = torch.utils.data.DataLoader(
        test,
        num_workers=num_workers,
        batch_size=64,
        pin_memory=pin_memory,
        persistent_workers=persistent_workers
    )
    if DATASET == 'New_Dielectric':
        model1.load_state_dict(torch.load('./models/ND_model1.ckpt', weights_only=True))
        model2.load_state_dict(torch.load('./models/ND_model2.ckpt', weights_only=True))
        model3.load_state_dict(torch.load('./models/ND_model3.ckpt', weights_only=True))
        model4.load_state_dict(torch.load('./models/ND_model4.ckpt', weights_only=True))
        model1.eval()
        model2.eval()
        model3.eval()
        model4.eval()
        total_loss = 0.
        with torch.no_grad():
            for batch_idx, (ori_data) in enumerate(dataloader):
                # data = ori_data[:, :,100:300]
                # targets = ori_data[:, :, 300:1700]
                data = ori_data[:, :,100:500]
                targets = ori_data[:, :, 500:2500]
                data = data.permute(0,2, 1)
                targets = targets.permute(0,2,1)
                data = data.to(device)
                targets = targets.to(device)
                batch_size = targets.shape[1]
                output1 = model1(data) #0:125 -> 125:250
                data1 = torch.cat((data,output1),dim=1)
                # output2 = model2(data1) #0:250 -> 250:500
                # data2 = torch.cat((data1,output2),dim=1)
                # output3 = model3(data2) #0:500 -> 500:1000
                # output = torch.cat((output1, output2, output3), dim=1)
                # total_loss += criterion(output, targets)
                output2 = model2(output1)
                output3 = model3(output2)
                data1 = torch.cat((output2,output3),dim=1)
                output4 = model4(data1)
                output = torch.cat((output1,output2,output3,output4),dim=1)
                total_loss += criterion(output, targets)
            #print(total_loss, batch_idx)
            print(f"Test Loss: {total_loss.item()/(batch_idx+1):.4f}")
    elif DATASET == 'Dielectric':
        model1.load_state_dict(torch.load('./models/model1.ckpt', weights_only=True))
        model2.load_state_dict(torch.load('./models/model2.ckpt', weights_only=True))
        model3.load_state_dict(torch.load('./models/model3.ckpt', weights_only=True))
        model1.eval()
        model2.eval()
        model3.eval()
        total_loss = 0.
        with torch.no_grad():
            for batch_idx, (ori_data) in enumerate(dataloader):
                data = ori_data[:, :,100:300]
                targets = ori_data[:, :, 300:1700]
                data = data.permute(0,2, 1)
                targets = targets.permute(0,2,1)
                data = data.to(device)
                targets = targets.to(device)
                batch_size = targets.shape[1]
                output1 = model1(data)
                data1 = torch.cat((data,output1),dim=1)
                output2 = model2(data1)
                data2 = torch.cat((data1,output2),dim=1)
                output3 = model3(data2)
                output = torch.cat((output1, output2, output3), dim=1)
                total_loss += criterion(output, targets)
            print(f"Test Loss: {total_loss.item()/(batch_idx+1):.4f}")
    elif DATASET in ('Freeform', 'OptoLLM'):
        folder_name = ckpt_dir
        model1.load_state_dict(torch.load(os.path.join(folder_name, 'FF_model1.ckpt'), weights_only=True))
        model2.load_state_dict(torch.load(os.path.join(folder_name, 'FF_model2.ckpt'), weights_only=True))
        model3.load_state_dict(torch.load(os.path.join(folder_name, 'FF_model3.ckpt'), weights_only=True))
        model4.load_state_dict(torch.load(os.path.join(folder_name, 'FF_model4.ckpt'), weights_only=True))
        model1.eval()
        model2.eval()
        model3.eval()
        model4.eval()
        total_loss = 0.
        # Prepare FFT evaluation resources (same method as test.py original). It looks the
        # GT up in the Cas raw_data.mat by test index, so it only applies to Freeform.
        fft_eval_enabled = DATASET == 'Freeform'
        if fft_eval_enabled:
            try:
                x_uniform_np_eval, t_seconds_np_eval = load_x_uniform_from_file(args.x_fs_file, target_len=2500, max_time=None)
                dt_s_eval = float(np.mean(np.diff(t_seconds_np_eval)))
                gt_mat_eval = loadmat(args.gt_mat_file)
                use_data366_eval = args.gt_data_var in gt_mat_eval
                print(f"[Test][FFT] x_uniform len={len(x_uniform_np_eval)}, dt={dt_s_eval:.3e}s, GT keys={[k for k in gt_mat_eval.keys() if not k.startswith('__')]}")
            except Exception as e:
                print(f"[Test][FFT][WARN] FFT evaluation disabled: {e}")
                fft_eval_enabled = False
        amp_mse_sum = 0.0
        phase_mse_sum = 0.0
        n_eval = 0
        test_Pe = torch.zeros(oob_mask.numel(), device=device)
        test_Pt = torch.zeros(oob_mask.numel(), device=device)
        test_blk_e = [0.0] * 4
        test_blk_t = [0.0] * 4
        n_test = 0
        with torch.no_grad():
            for batch_idx, (batch) in enumerate(dataloader):
                if with_img:
                    ori_data, img = batch
                    img = img.to(device)
                else:
                    ori_data, img = batch, None
                data = ori_data[:, :, 0:400]
                targets = ori_data[:, :, 400:1200]
                data = data.permute(0, 2, 1)
                targets = targets.permute(0,2,1)
                data = data.to(device)
                targets = targets.to(device)
                output1 = model1(data, img) if with_img else model1(data)
                output2 = model2(output1, img) if with_img else model2(output1)
                output3 = model3(output2, img) if with_img else model3(output2)
                output4 = model4(output3, img) if with_img else model4(output3)
                output = torch.cat((output1, output2, output3, output4), dim=1)

                total_loss += criterion(output, targets).item()
                Fp = torch.fft.rfft(output, dim=1)
                Ft = torch.fft.rfft(targets, dim=1)
                test_Pe += ((Fp - Ft).abs() ** 2).mean(dim=2).sum(dim=0)
                test_Pt += (Ft.abs() ** 2).mean(dim=2).sum(dim=0)
                n_test += output.shape[0]
                for _k in range(4):
                    _a, _b = 200 * _k, 200 * (_k + 1)
                    test_blk_e[_k] += float(((output[:, _a:_b] - targets[:, _a:_b]) ** 2).sum())
                    test_blk_t[_k] += float((targets[:, _a:_b] ** 2).sum())

                # FFT-based evaluation (amplitude/phase MSE) using original method
                if fft_eval_enabled:
                    ch = max(0, min(args.freq_loss_chan_idx, output.shape[-1]-1))
                    B = output.shape[0]
                    for bi in range(B):
                        # y(t) = 500 真值 + 2000 预测（保持与 test.py 一致可选缩放）
                        y_head = ori_data[bi, ch, :400].detach().cpu().numpy()
                        y_tail = output[bi, :, ch].detach().cpu().numpy()
                        y_time = np.concatenate([y_head, y_tail], axis=0) / 100
                        # 频率轴
                        N = y_time.shape[0]
                        freq_axis_THz = np.fft.fftfreq(N, d=dt_s_eval) / 1e12
                        # GT S(f)
                        sidx = 50000 + (batch_idx * dataloader.batch_size + bi)
                        if use_data366_eval:
                            data_raw = np.asarray(gt_mat_eval[args.gt_data_var])
                            frequencies_thz, s_complex = build_sparam_from_data(
                                data=data_raw, sample_idx=int(sidx), chan_idx=ch,
                                wl_min_nm=args.wl_min_nm, wl_max_nm=args.wl_max_nm, n_wl=args.n_wl
                            )
                        else:
                            amp_gt = np.asarray(gt_mat_eval[args.gt_amp_var])
                            phase_gt = np.asarray(gt_mat_eval[args.gt_phase_var])
                            frequencies_thz = np.asarray(gt_mat_eval[args.gt_freq_var]).squeeze()
                            if amp_gt.ndim == 3:
                                s_complex = amp_gt[int(sidx), ch] * np.exp(1j * phase_gt[int(sidx), ch])
                            else:
                                s_complex = amp_gt[int(sidx)] * np.exp(1j * phase_gt[int(sidx)])
                        # 原方法：带内阈值 + 直接比值
                        y_c = (y_time.astype(np.complex128))
                        x_c = (x_uniform_np_eval.astype(np.complex128))
                        Y_rec = np.fft.fftshift(np.fft.fft(y_c))
                        X_full = np.fft.fftshift(np.fft.fft(x_c))
                        S_rec = np.zeros_like(Y_rec, dtype=np.complex128)
                        freq_shifted = np.fft.fftshift(freq_axis_THz)
                        fmin_meas = float(np.min(frequencies_thz))
                        fmax_meas = float(np.max(frequencies_thz))
                        mask_band = (np.abs(freq_shifted) >= fmin_meas) & (np.abs(freq_shifted) <= fmax_meas)
                        X_in_band = np.abs(X_full[mask_band])
                        X_total = np.abs(X_full)
                        X_max_in_band = np.max(X_in_band) if X_in_band.size > 0 else np.max(X_total)
                        thresh = 0.01 * X_max_in_band
                        valid_mask = np.abs(X_full) > thresh
                        S_rec[valid_mask] = Y_rec[valid_mask] / X_full[valid_mask]
                        # 正频 + 带内 + 有效
                        mask_pos = freq_shifted >= 0
                        freq_fft = freq_shifted[mask_pos]
                        S_fft = S_rec[mask_pos]
                        X_pos = X_full[mask_pos]
                        in_band = (freq_fft >= fmin_meas) & (freq_fft <= fmax_meas)
                        amp_X = np.abs(X_pos)
                        mask_valid = amp_X > thresh
                        mask = in_band & mask_valid
                        if np.any(mask):
                            f_v = freq_fft[mask]
                            S_v = S_fft[mask]
                            # 插值 GT
                            from scipy.interpolate import interp1d
                            f_real = interp1d(frequencies_thz, s_complex.real, kind='linear', fill_value="extrapolate", bounds_error=False)
                            f_imag = interp1d(frequencies_thz, s_complex.imag, kind='linear', fill_value="extrapolate", bounds_error=False)
                            S_th = f_real(f_v) + 1j * f_imag(f_v)
                            # 误差
                            amp_mse = float(np.mean((np.abs(S_v) - np.abs(S_th))**2))
                            dphi = np.angle(S_v * np.conj(S_th))
                            phase_mse = float(np.mean(dphi**2))
                            amp_mse_sum += amp_mse
                            phase_mse_sum += phase_mse
                            n_eval += 1
        print(f"Test Loss: {total_loss/(batch_idx+1):.4f}")
        if fft_eval_enabled and n_eval > 0:
            print(f"[Test][FFT] amp MSE: {amp_mse_sum/n_eval:.6e}, phase MSE: {phase_mse_sum/n_eval:.6e} (rad^2)")
        Pe_np = (test_Pe / max(1, n_test)).cpu().numpy()
        Pt_np = (test_Pt / max(1, n_test)).cpu().numpy()
        print("[Test][band]  band[THz]              %of target power   %of MSE   rel resid")
        for lo, hi in band_edges:
            m = (band_freqs_thz >= lo) & (band_freqs_thz < hi)
            if not m.any():
                continue
            e, t = float(Pe_np[m].sum()), float(Pt_np[m].sum())
            hi_s = "inf" if not np.isfinite(hi) else f"{hi:g}"
            print(f"              {lo:>8g}-{hi_s:<10s} {100*t/max(Pt_np.sum(),1e-30):14.2f} "
                  f"{100*e/max(Pe_np.sum(),1e-30):9.2f} {e/max(t,1e-30):11.3f}")
        ib_r, ib_p = in_band_rel_resid(Pe_np, Pt_np, band_freqs_thz, band=in_band)
        print(f"[Test][in-band] {in_band[0]:g}-{in_band[1]:g} THz ({band_label}): "
              f"rel resid {ib_r:.3f} over {100*ib_p:.1f}% of the target power "
              f"-- this is the number to quote, not the per-bin ones above")
        # NMSE over the whole target and per cascade block; utils/optollm_baselines.py
        # reports OLS and predict-zero in exactly these units
        test_nmse = sum(test_blk_e) / max(sum(test_blk_t), 1e-30)
        blk_str = "  ".join(f"y[{400+200*k}:{600+200*k}]={test_blk_e[k]/max(test_blk_t[k],1e-30):.4f}"
                            for k in range(4))
        print(f"[Test][NMSE] {test_nmse:.4f}   blocks: {blk_str}   (1.0 = predicting zero)")
        with open(file_path, "a") as f_band:
            f_band.write(f"Test in-band [{in_band[0]:g}-{in_band[1]:g} THz]: "
                         f"rel_resid={ib_r:.4f} power_frac={ib_p:.4f}\n")
            f_band.write("Test band [THz]: " + "  ".join(
                f"{lo:g}-{'inf' if not np.isfinite(hi) else f'{hi:g}'}="
                f"{float(Pe_np[(band_freqs_thz >= lo) & (band_freqs_thz < hi)].sum()) / max(float(Pt_np[(band_freqs_thz >= lo) & (band_freqs_thz < hi)].sum()), 1e-30):.3f}"
                for lo, hi in band_edges) + "\n")
            f_band.write(f"Test NMSE: {test_nmse:.4f}  {blk_str}\n")

    with open(file_path, "a") as file:
        file.write(f"Test Loss: {total_loss/(batch_idx+1):.4f}\n")


if __name__ == "__main__":
    main()




