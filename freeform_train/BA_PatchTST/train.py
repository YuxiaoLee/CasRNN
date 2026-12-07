import os
import sys
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..','..')))

import torch
import torch.nn.functional as F
from torchvision import transforms
from torch import nn
from dataset_process.dataset_full_test_1 import EMDataset
import matplotlib.pyplot as plt
from model import BA_PatchTST_CA, PatchTST_CA, PatchTST, BA_PatchTST, BA_Patch_dual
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


def _parse_int_list(s: str):
    return [int(x.strip()) for x in s.split(",") if x.strip() != ""]


def _parse_float_list(s: str):
    return [float(x.strip()) for x in s.split(",") if x.strip() != ""]


def _set_trainable(m: nn.Module, trainable: bool):
    for p in m.parameters():
        p.requires_grad = trainable
    m.train(trainable)


def fft_logmag_loss(pred, gt, eps=1e-6):
    """
    pred/gt: [B, T, C]
    log(|rfft|) MSE, stable for wide dynamic range.
    """
    Yp = torch.fft.rfft(pred, dim=1)
    Yg = torch.fft.rfft(gt, dim=1)
    mp = torch.log(torch.abs(Yp) + eps)
    mg = torch.log(torch.abs(Yg) + eps)
    return F.mse_loss(mp, mg)


def add_spec_loss(loss_time, pred, gt, spec_lambda: float):
    if spec_lambda and spec_lambda > 0:
        return loss_time + spec_lambda * fft_logmag_loss(pred, gt)
    return loss_time


def main():
    parser = argparse.ArgumentParser(description="PatchTST Training (Freeform only)")

    basic = parser.add_argument_group("basic")
    basic.add_argument(
        "--model_type",
        type=str,
        choices=[
            "PatchTST", "PatchTST_CA", "BA_PatchTST_CA", "BA_PatchTST",
            "BA_Patch_dual"
        ],
        default="BA_Patch_dual"
    )
    basic.add_argument("--use_inter_batch_attn", action="store_true", default=False,
                        help="Enable inter-batch attention inside time tokens (usually keep False) for BA_Patch_dual.")
    basic.add_argument("--seed", type=int, default=42)
    basic.add_argument("--batch_size", type=int, default=128)
    basic.add_argument("--weight_decay", type=float, default=1e-7)
    basic.add_argument("--num_workers", type=int, default=0)

    mode_g = parser.add_argument_group("mode")
    mode_g.add_argument("--mode", type=str, choices=["detach", "joint"], default="joint",
                        help="detach = strict stage-wise; joint = end-to-end (or joint-segment).")

    joint_g = parser.add_argument_group("joint schedule")
    joint_g.add_argument("--joint_epochs", type=int, default=50,
                         help="Total epochs for joint training.")
    joint_g.add_argument("--joint_lr", type=float, default=5e-5,
                         help="Default max_lr for joint training when --joint_lrs is not provided.")
    joint_g.add_argument("--joint_lrs", type=str, default=None,
                         help="Per-stage max_lr list for joint OneCycleLR, e.g. '3e-4,3e-4,3e-4,3e-4'. "
                              "If omitted, uses --joint_lr for all 4 stages.")

    pin = parser.add_mutually_exclusive_group()
    pin.add_argument("--pin_memory", dest="pin_memory", action="store_true")
    pin.add_argument("--no_pin_memory", dest="pin_memory", action="store_false")
    parser.set_defaults(pin_memory=None)

    detach_g = parser.add_argument_group("detach schedule")
    detach_g.add_argument("--detach_stage_epochs",
                          type=str, default="50,50,50,50",
                          help="epochs per stage for detach(stage-wise), e.g. 50,50,50,50")
    detach_g.add_argument("--detach_stage_lrs",
                          type=str, default="1e-4,5e-5,5e-5,5e-5",
                          help="max_lr per stage for detach(stage-wise) OneCycleLR, e.g. 1e-4,5e-5,5e-5,3e-5")

    model_g = parser.add_argument_group("model")
    model_g.add_argument("--input_dim", type=int, default=None)
    model_g.add_argument("--patch_len", type=int, default=25)
    model_g.add_argument("--d_model", type=int, default=256)
    model_g.add_argument("--num_heads", type=int, default=8)
    model_g.add_argument("--ff_dim", type=int, default=512)
    model_g.add_argument("--num_layers", type=int, default=4)

    feat_g = parser.add_argument_group("features (legacy BA_PatchTST_CA only)")
    feat_g.add_argument("--use_freq", action="store_true", default=False)
    feat_g.add_argument("--freq_feature", type=str, choices=["logmag", "mag"], default="logmag")

    # ✅ NEW: dual-branch options
    dual_g = parser.add_argument_group("dual-branch (time + spectrum)")
    dual_g.add_argument("--f_patch_size", type=int, default=8)
    dual_g.add_argument("--f_stride", type=int, default=4)
    dual_g.add_argument("--spec_use_power", action="store_true", default=False)
    dual_g.add_argument("--spec_lambda", type=float, default=0.0,
                        help="Add FFT log-mag loss to time MSE. 0=disabled. Try 0.1~0.5.")

    loss_g = parser.add_argument_group("loss")
    loss_g.add_argument("--freeform_loss", type=str, choices=["concat", "segment"], default="concat",
                        help="Used in joint mode. concat=loss on concat; segment=weighted mean of L1..L4 (stage-wise updates).")
    loss_g.add_argument("--seg_w", type=float, nargs=4, default=[1.0, 1.0, 1.0, 1.0])
    loss_g.add_argument("--l1_boost", type=float, default=1.0,
                        help="Extra boost for L1 weight when freeform_loss=segment.")
    loss_g.add_argument("--l1_extra_steps", type=int, default=0,
                        help="For joint+segment: extra optimizer steps on stage-1 (L1) per batch (0=disabled).")
    loss_g.add_argument("--concat_l1_lambda", type=float, default=0.0,
                        help="For joint+concat: optimize loss = concat + lambda*L1 (0=concat only).")

    misc_g = parser.add_argument_group("misc")
    misc_g.add_argument("--check_shapes", action="store_true", default=False)
    misc_g.add_argument("--tqdm_every", type=int, default=20)
    misc_g.add_argument("--train_concat_every", type=int, default=0)
    misc_g.add_argument("--show_plot", action="store_true", default=False)
    misc_g.add_argument("--skip_test", action="store_true", default=False)

    args = parser.parse_args()

    DATASET = "Freeform"
    MODEL_TYPE = args.model_type
    seed = args.seed
    joint_epochs = int(args.joint_epochs)
    joint_lr = float(args.joint_lr)
    wd = args.weight_decay
    num_workers = args.num_workers
    pin_memory = torch.cuda.is_available() if args.pin_memory is None else args.pin_memory
    persistent_workers = True if (num_workers and num_workers > 0) else False

    # legacy flags used only by BA_PatchTST_CA
    use_freq = args.use_freq
    freq_feature = args.freq_feature

    # dual branch flags
    f_patch_size = int(args.f_patch_size)
    f_stride = int(args.f_stride)
    spec_use_power = bool(args.spec_use_power)
    use_inter_batch_attn = bool(args.use_inter_batch_attn)
    spec_lambda = float(args.spec_lambda)

    mode = args.mode
    freeform_loss_mode = args.freeform_loss
    seg_w = tuple(float(x) for x in args.seg_w)
    l1_boost = float(args.l1_boost)
    l1_extra_steps = max(0, int(args.l1_extra_steps))
    concat_l1_lambda = float(args.concat_l1_lambda)
    tqdm_every = max(1, int(args.tqdm_every))
    train_concat_every = max(0, int(args.train_concat_every))

    input_dim = args.input_dim if args.input_dim is not None else 3
    patch_len = args.patch_len
    d_model = args.d_model
    num_heads = args.num_heads
    ff_dim = args.ff_dim
    num_layers = args.num_layers

    set_seed(seed)

    # ---------------- dataset path ----------------
    filename = '../../dataset/freeform_data.mat'
    HV_input1 = 'train'

    base_dir = os.path.dirname(os.path.abspath(__file__))
    dir_path = os.path.abspath(os.path.join(base_dir, filename))

    full_dataset = EMDataset(dir_path, HV_input1, 'train', transform=transforms.ToTensor(), dataset=DATASET)
    train_size = int(0.9 * len(full_dataset))
    val_size = len(full_dataset) - train_size
    train_dataset, val_dataset = torch.utils.data.random_split(
        full_dataset, [train_size, val_size],
        generator=torch.Generator().manual_seed(seed)
    )

    train_loader = torch.utils.data.DataLoader(
        train_dataset, batch_size=args.batch_size, num_workers=num_workers,
        shuffle=True, pin_memory=pin_memory, persistent_workers=persistent_workers
    )
    val_loader = torch.utils.data.DataLoader(
        val_dataset, batch_size=args.batch_size, num_workers=num_workers,
        shuffle=False, pin_memory=pin_memory, persistent_workers=persistent_workers
    )

    # ---------------- build models (Freeform) ----------------
    windows = [(400, 200), (200, 200), (200, 200), (200, 200)]  # (seq_len, target_window)

    if MODEL_TYPE == "BA_Patch_dual":
        def build(seq_len, tw):
            # NOTE: Patchtst_DualBranch expects patch_size argument; here reuse patch_len.
            return BA_Patch_dual.Patchtst_DualBranch(
                input_dim=input_dim,
                patch_size=patch_len,
                d_model=d_model,
                num_heads=num_heads,
                ff_dim=ff_dim,
                num_layers=num_layers,
                target_window=tw,
                seq_len=seq_len,
                dropout=0.1,
                head_dropout=0.1,
                individual=True,
                f_patch_size=f_patch_size,
                f_stride=f_stride,
                spec_use_power=spec_use_power,
                use_inter_batch_attn=use_inter_batch_attn,
            ).to(device)

    elif MODEL_TYPE == "BA_PatchTST_CA":
        def build(seq_len, tw):
            return BA_PatchTST_CA.Patchtst(
                input_dim, patch_len, d_model, num_heads, ff_dim, num_layers, tw, seq_len,
                use_freq=use_freq, freq_feature=freq_feature
            ).to(device)
    elif MODEL_TYPE == "PatchTST_CA":
        def build(seq_len, tw):
            return PatchTST_CA.Patchtst(input_dim, patch_len, d_model, num_heads, ff_dim, num_layers, tw, seq_len).to(device)
    elif MODEL_TYPE == "BA_PatchTST":
        def build(seq_len, tw):
            return BA_PatchTST.Patchtst(input_dim, patch_len, d_model, num_heads, ff_dim, num_layers, tw, seq_len).to(device)
    else:
        def build(seq_len, tw):
            return PatchTST.Patchtst(input_dim, patch_len, d_model, num_heads, ff_dim, num_layers, tw, seq_len).to(device)

    model1, model2, model3, model4 = [build(seq_len, tw) for (seq_len, tw) in windows]

    # ---------------- optimizers/schedulers ----------------
    criterion = nn.MSELoss()
    optimizer1 = torch.optim.AdamW(model1.parameters(), lr=joint_lr, weight_decay=wd)
    optimizer2 = torch.optim.AdamW(model2.parameters(), lr=joint_lr, weight_decay=wd)
    optimizer3 = torch.optim.AdamW(model3.parameters(), lr=joint_lr, weight_decay=wd)
    optimizer4 = torch.optim.AdamW(model4.parameters(), lr=joint_lr, weight_decay=wd)

    scheduler1 = scheduler2 = scheduler3 = scheduler4 = None
    detach_stage_schedulers = None

    # ---- detach schedule ----
    detach_stage_epochs = _parse_int_list(args.detach_stage_epochs)
    if len(detach_stage_epochs) == 0:
        detach_stage_epochs = [50, 50, 50, 50]
    if len(detach_stage_epochs) < 4:
        detach_stage_epochs = (detach_stage_epochs + [detach_stage_epochs[-1]] * (4 - len(detach_stage_epochs)))[:4]

    detach_stage_lrs = _parse_float_list(args.detach_stage_lrs)
    if len(detach_stage_lrs) == 0:
        detach_stage_lrs = [1e-4, 5e-5, 5e-5, 3e-5]
    if len(detach_stage_lrs) < 4:
        detach_stage_lrs = (detach_stage_lrs + [detach_stage_lrs[-1]] * (4 - len(detach_stage_lrs)))[:4]

    # ---- joint schedule ----
    if args.joint_lrs is None or str(args.joint_lrs).strip() == "":
        joint_lrs = [joint_lr, joint_lr, joint_lr, joint_lr]
    else:
        joint_lrs = _parse_float_list(args.joint_lrs)
        if len(joint_lrs) == 0:
            joint_lrs = [joint_lr, joint_lr, joint_lr, joint_lr]
        if len(joint_lrs) < 4:
            joint_lrs = (joint_lrs + [joint_lrs[-1]] * (4 - len(joint_lrs)))[:4]

    # boundaries for active stage in detach
    b1 = detach_stage_epochs[0]
    b2 = b1 + detach_stage_epochs[1]
    b3 = b2 + detach_stage_epochs[2]
    b4 = b3 + detach_stage_epochs[3]

    if mode == "detach":
        epochs = b4
    else:
        epochs = joint_epochs

    print(
        f"[Args] dataset={DATASET}, model_type={MODEL_TYPE}, mode={mode}, epochs={epochs}, "
        f"batch_size={args.batch_size}, workers={num_workers}, pin_memory={pin_memory}, "
        f"tqdm_every={tqdm_every}, train_concat_every={train_concat_every}"
    )
    print(f"[Args] freeform_loss={freeform_loss_mode}, seg_w={seg_w}, "
          f"l1_boost={l1_boost}, l1_extra_steps={l1_extra_steps}, concat_l1_lambda={concat_l1_lambda}")
    if MODEL_TYPE == "Dual_PatchTST":
        print(f"[Args] dual: f_patch_size={f_patch_size}, f_stride={f_stride}, spec_use_power={spec_use_power}, "
              f"use_inter_batch_attn={use_inter_batch_attn}, spec_lambda={spec_lambda}")

    if mode == "joint":
        steps_per_epoch = len(train_loader)
        scheduler1 = torch.optim.lr_scheduler.OneCycleLR(
            optimizer1, max_lr=joint_lrs[0], steps_per_epoch=steps_per_epoch, epochs=joint_epochs
        )
        scheduler2 = torch.optim.lr_scheduler.OneCycleLR(
            optimizer2, max_lr=joint_lrs[1], steps_per_epoch=steps_per_epoch, epochs=joint_epochs
        )
        scheduler3 = torch.optim.lr_scheduler.OneCycleLR(
            optimizer3, max_lr=joint_lrs[2], steps_per_epoch=steps_per_epoch, epochs=joint_epochs
        )
        scheduler4 = torch.optim.lr_scheduler.OneCycleLR(
            optimizer4, max_lr=joint_lrs[3], steps_per_epoch=steps_per_epoch, epochs=joint_epochs
        )

    if mode == "detach":
        steps_per_epoch = len(train_loader)
        detach_stage_schedulers = [
            torch.optim.lr_scheduler.OneCycleLR(
                optimizer1, max_lr=detach_stage_lrs[0], steps_per_epoch=steps_per_epoch, epochs=detach_stage_epochs[0]
            ),
            torch.optim.lr_scheduler.OneCycleLR(
                optimizer2, max_lr=detach_stage_lrs[1], steps_per_epoch=steps_per_epoch, epochs=detach_stage_epochs[1]
            ),
            torch.optim.lr_scheduler.OneCycleLR(
                optimizer3, max_lr=detach_stage_lrs[2], steps_per_epoch=steps_per_epoch, epochs=detach_stage_epochs[2]
            ),
            torch.optim.lr_scheduler.OneCycleLR(
                optimizer4, max_lr=detach_stage_lrs[3], steps_per_epoch=steps_per_epoch, epochs=detach_stage_epochs[3]
            ),
        ]

    # ---------------- logs ----------------
    total_loss = []
    val_total_loss = []
    freeform_val_segments = []
    stage_scheduler = None

    # ---------------- training loop ----------------
    for epoch in range(epochs):
        # slicing (fixed)
        in_s, in_e, tg_s, tg_e = (0, 400, 400, 1200)

        # -------- detach => strict stage-wise --------
        if mode == "detach":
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

            stage_lr = detach_stage_lrs[active_k - 1]
            if active_k == 1:
                opt = optimizer1
            elif active_k == 2:
                opt = optimizer2
            elif active_k == 3:
                opt = optimizer3
            else:
                opt = optimizer4
            stage_scheduler = detach_stage_schedulers[active_k - 1]

            loss_sum = 0.0
            pbar = tqdm(
                train_loader,
                desc=f"Epoch {epoch+1}/{epochs} [Train] detach->m{active_k} OneCycle max_lr={stage_lr:g}",
            )
            for batch_idx, (ori_data) in enumerate(pbar):
                data = ori_data[:, :, in_s:in_e].permute(0, 2, 1).to(device)       # [B,400,C]
                targets = ori_data[:, :, tg_s:tg_e].permute(0, 2, 1).to(device)    # [B,800,C] (your code uses 0:800)
                t1 = targets[:, 0:200, :]
                t2 = targets[:, 200:400, :]
                t3 = targets[:, 400:600, :]
                t4 = targets[:, 600:800, :]

                opt.zero_grad(set_to_none=True)

                if active_k == 1:
                    out1 = model1(data)
                    loss_time = criterion(out1, t1)
                    loss = add_spec_loss(loss_time, out1, t1, spec_lambda)
                elif active_k == 2:
                    with torch.no_grad():
                        out1 = model1(data)
                    out2 = model2(out1)
                    loss_time = criterion(out2, t2)
                    loss = add_spec_loss(loss_time, out2, t2, spec_lambda)
                elif active_k == 3:
                    with torch.no_grad():
                        out1 = model1(data)
                        out2 = model2(out1)
                    out3 = model3(out2)
                    loss_time = criterion(out3, t3)
                    loss = add_spec_loss(loss_time, out3, t3, spec_lambda)
                else:
                    with torch.no_grad():
                        out1 = model1(data)
                        out2 = model2(out1)
                        out3 = model3(out2)
                    out4 = model4(out3)
                    loss_time = criterion(out4, t4)
                    loss = add_spec_loss(loss_time, out4, t4, spec_lambda)

                loss.backward()
                opt.step()
                stage_scheduler.step()

                loss_sum += loss.item()
                if (batch_idx % tqdm_every == 0) or (batch_idx + 1 == len(train_loader)):
                    pbar.set_postfix(loss=loss.item())

            train_loss_used = loss_sum / (batch_idx + 1)
            total_loss.append(train_loss_used)

        # -------- joint => end-to-end / stage-wise updates --------
        else:
            model1.train(); model2.train(); model3.train(); model4.train()

            loss_sum = 0.0
            seg1_sum = seg2_sum = seg3_sum = seg4_sum = 0.0
            concat_sum = 0.0
            train_l1 = train_l2 = train_l3 = train_l4 = None

            pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{epochs} [Train] joint")
            for batch_idx, (ori_data) in enumerate(pbar):
                data = ori_data[:, :, in_s:in_e].permute(0, 2, 1).to(device)       # [B,400,C]
                targets = ori_data[:, :, tg_s:tg_e].permute(0, 2, 1).to(device)    # [B,800,C] in your segment usage
                t1 = targets[:, 0:200, :]
                t2 = targets[:, 200:400, :]
                t3 = targets[:, 400:600, :]
                t4 = targets[:, 600:800, :]

                if freeform_loss_mode == "concat":
                    out1 = model1(data)
                    out2 = model2(out1)
                    out3 = model3(out2)
                    out4 = model4(out3)
                    out = torch.cat((out1, out2, out3, out4), dim=1)

                    l1 = add_spec_loss(criterion(out1, t1), out1, t1, spec_lambda)
                    l2 = add_spec_loss(criterion(out2, t2), out2, t2, spec_lambda)
                    l3 = add_spec_loss(criterion(out3, t3), out3, t3, spec_lambda)
                    l4 = add_spec_loss(criterion(out4, t4), out4, t4, spec_lambda)

                    l_concat = criterion(out, targets)
                    loss = l_concat + (concat_l1_lambda * (criterion(out1, t1)))

                    optimizer1.zero_grad(set_to_none=True)
                    optimizer2.zero_grad(set_to_none=True)
                    optimizer3.zero_grad(set_to_none=True)
                    optimizer4.zero_grad(set_to_none=True)
                    loss.backward()
                    optimizer1.step(); optimizer2.step(); optimizer3.step(); optimizer4.step()
                    if scheduler1 is not None:
                        scheduler1.step(); scheduler2.step(); scheduler3.step(); scheduler4.step()

                else:
                    # segment/weighted + strict detach stage-wise updates
                    base_seg_w = (float(seg_w[0]) * l1_boost, float(seg_w[1]), float(seg_w[2]), float(seg_w[3]))
                    w1, w2, w3, w4 = base_seg_w
                    wsum = (w1 + w2 + w3 + w4) if (w1 + w2 + w3 + w4) != 0 else 1.0

                    # stage 1 update (model1 only)
                    out1 = None
                    l1_raw = None
                    for _ in range(1 + l1_extra_steps):
                        optimizer1.zero_grad(set_to_none=True)
                        out1 = model1(data)
                        l1_raw = criterion(out1, t1)
                        l1 = add_spec_loss(l1_raw, out1, t1, spec_lambda)
                        ((w1 / wsum) * l1).backward()
                        optimizer1.step()
                    if scheduler1 is not None:
                        scheduler1.step()

                    out1_det = out1.detach()

                    # stage 2 update (model2 only)
                    optimizer2.zero_grad(set_to_none=True)
                    out2 = model2(out1_det)
                    l2_raw = criterion(out2, t2)
                    l2 = add_spec_loss(l2_raw, out2, t2, spec_lambda)
                    ((w2 / wsum) * l2).backward()
                    optimizer2.step()
                    if scheduler2 is not None:
                        scheduler2.step()
                    out2_det = out2.detach()

                    # stage 3 update (model3 only)
                    optimizer3.zero_grad(set_to_none=True)
                    out3 = model3(out2_det)
                    l3_raw = criterion(out3, t3)
                    l3 = add_spec_loss(l3_raw, out3, t3, spec_lambda)
                    ((w3 / wsum) * l3).backward()
                    optimizer3.step()
                    if scheduler3 is not None:
                        scheduler3.step()
                    out3_det = out3.detach()

                    # stage 4 update (model4 only)
                    optimizer4.zero_grad(set_to_none=True)
                    out4 = model4(out3_det)
                    l4_raw = criterion(out4, t4)
                    l4 = add_spec_loss(l4_raw, out4, t4, spec_lambda)
                    ((w4 / wsum) * l4).backward()
                    optimizer4.step()
                    if scheduler4 is not None:
                        scheduler4.step()
                    out4_det = out4.detach()

                    l_concat = None
                    if train_concat_every > 0 and ((batch_idx % train_concat_every == 0) or (batch_idx + 1 == len(train_loader))):
                        with torch.no_grad():
                            out_det = torch.cat((out1_det, out2_det, out3_det, out4_det), dim=1)
                            l_concat = criterion(out_det, targets)

                    loss = (w1 * l1 + w2 * l2 + w3 * l3 + w4 * l4) / wsum

                seg1_sum += criterion(out1, t1).item()
                seg2_sum += criterion(out2, t2).item()
                seg3_sum += criterion(out3, t3).item()
                seg4_sum += criterion(out4, t4).item()
                if l_concat is not None:
                    concat_sum += l_concat.item()

                loss_sum += loss.item()
                if (batch_idx % tqdm_every == 0) or (batch_idx + 1 == len(train_loader)):
                    post = {"loss": loss.item()}
                    if freeform_loss_mode == "concat":
                        post.update({"l1": float(criterion(out1, t1).item()),
                                     "l2": float(criterion(out2, t2).item()),
                                     "l3": float(criterion(out3, t3).item()),
                                     "l4": float(criterion(out4, t4).item())})
                    else:
                        post.update({"l1": float(l1_raw.item()), "l2": float(l2_raw.item()),
                                     "l3": float(l3_raw.item()), "l4": float(l4_raw.item())})
                        if l1_extra_steps > 0:
                            post["l1x"] = int(1 + l1_extra_steps)
                        if l_concat is not None:
                            post["concat"] = l_concat.item()
                    pbar.set_postfix(**post)

            train_loss_used = loss_sum / (batch_idx + 1)
            total_loss.append(train_loss_used)
            train_l1 = seg1_sum / (batch_idx + 1)
            train_l2 = seg2_sum / (batch_idx + 1)
            train_l3 = seg3_sum / (batch_idx + 1)
            train_l4 = seg4_sum / (batch_idx + 1)

        # ========================= Val =========================
        model1.eval(); model2.eval(); model3.eval(); model4.eval()
        v_l1_sum = v_l2_sum = v_l3_sum = v_l4_sum = 0.0
        v_concat_sum = 0.0

        with torch.no_grad():
            for val_batch_idx, (ori_data) in enumerate(tqdm(val_loader, desc=f"Epoch {epoch+1}/{epochs} [Val]")):
                data = ori_data[:, :, in_s:in_e].permute(0, 2, 1).to(device)
                targets = ori_data[:, :, tg_s:tg_e].permute(0, 2, 1).to(device)
                t1 = targets[:, 0:200, :]
                t2 = targets[:, 200:400, :]
                t3 = targets[:, 400:600, :]
                t4 = targets[:, 600:800, :]

                out1 = model1(data)
                out2 = model2(out1)
                out3 = model3(out2)
                out4 = model4(out3)
                out = torch.cat((out1, out2, out3, out4), dim=1)

                if args.check_shapes:
                    B = data.shape[0]
                    C = data.shape[-1]
                    assert data.shape == (B, 400, C)
                    assert targets.shape == (B, 800, C)
                    assert out1.shape == (B, 200, C)
                    assert out2.shape == (B, 200, C)
                    assert out3.shape == (B, 200, C)
                    assert out4.shape == (B, 200, C)
                    assert out.shape == (B, 800, C)

                v_l1_sum += criterion(out1, t1).item()
                v_l2_sum += criterion(out2, t2).item()
                v_l3_sum += criterion(out3, t3).item()
                v_l4_sum += criterion(out4, t4).item()
                v_concat_sum += criterion(out, targets).item()

        v_l1 = v_l1_sum / (val_batch_idx + 1)
        v_l2 = v_l2_sum / (val_batch_idx + 1)
        v_l3 = v_l3_sum / (val_batch_idx + 1)
        v_l4 = v_l4_sum / (val_batch_idx + 1)
        v_concat = v_concat_sum / (val_batch_idx + 1)

        val_total_loss.append(v_concat)
        freeform_val_segments.append({"L1": v_l1, "L2": v_l2, "L3": v_l3, "L4": v_l4, "concat": v_concat})

        if mode == "detach":
            if epoch < b1:
                active_k = 1
            elif epoch < b2:
                active_k = 2
            elif epoch < b3:
                active_k = 3
            else:
                active_k = 4
            opt_print = [optimizer1, optimizer2, optimizer3, optimizer4][active_k - 1]
            active_lr = opt_print.param_groups[0]["lr"]
            print(
                f"Epoch [{epoch+1}/{epochs}] lr={active_lr:g} mode=detach(m{active_k}) "
                f"Train(stage_loss)={total_loss[-1]:.4f} | "
                f"Val concat={v_concat:.4f} (L1={v_l1:.4f} L2={v_l2:.4f} L3={v_l3:.4f} L4={v_l4:.4f})"
            )
        else:
            lr_now = optimizer1.param_groups[0]["lr"]
            print(
                f"Epoch [{epoch+1}/{epochs}] lr={lr_now:g} mode=joint "
                f"TrainW={total_loss[-1]:.4f} (L1={train_l1:.4f} L2={train_l2:.4f} L3={train_l3:.4f} L4={train_l4:.4f}) | "
                f"Val concat={v_concat:.4f} (L1={v_l1:.4f} L2={v_l2:.4f} L3={v_l3:.4f} L4={v_l4:.4f})"
            )

            os.makedirs("./models", exist_ok=True)
            torch.save(model1.state_dict(), "./models/FF_model1.ckpt")
            torch.save(model2.state_dict(), "./models/FF_model2.ckpt")
            torch.save(model3.state_dict(), "./models/FF_model3.ckpt")
            torch.save(model4.state_dict(), "./models/FF_model4.ckpt")

    # ========================= logging + plot =========================
    logs_dir = os.path.join(base_dir, "logs")
    os.makedirs(logs_dir, exist_ok=True)
    file_path = os.path.join(logs_dir, "loss_log.txt")

    with open(file_path, "w") as f:
        f.write(f"# dataset={DATASET}, model_type={MODEL_TYPE}\n")
        f.write(f"# mode={mode}, freeform_loss={freeform_loss_mode}, seg_w={seg_w}\n")
        f.write(f"# spec_lambda={spec_lambda}\n")
        if mode == "detach":
            f.write(f"# detach_stage_epochs={args.detach_stage_epochs}, detach_stage_lrs={args.detach_stage_lrs}\n")
        else:
            f.write(f"# joint_epochs={args.joint_epochs}, joint_lrs={args.joint_lrs or joint_lr}\n")
        for i in range(len(total_loss)):
            seg = freeform_val_segments[i]
            f.write(
                f"Epoch {i+1}, TrainLossUsed={total_loss[i]:.6f}, "
                f"ValConcat={seg['concat']:.6f}, ValL1={seg['L1']:.6f}, ValL2={seg['L2']:.6f}, "
                f"ValL3={seg['L3']:.6f}, ValL4={seg['L4']:.6f}\n"
            )

    plt.figure()
    plt.plot(total_loss, label='Train (loss_used)')
    plt.plot(val_total_loss, label='Val (concat for Freeform)')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.title('Training and Validation Loss')
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plot_path = os.path.join(logs_dir, "loss_curve.png")
    plt.savefig(plot_path, dpi=150)
    if args.show_plot:
        plt.show()
    plt.close()

    if args.skip_test:
        print(f"[Done] Logs saved to: {file_path}")
        print(f"[Done] Loss curve saved to: {plot_path}")
        return

    # ========================= test =========================
    test_filename = '../../dataset/freeform_data.mat'
    test_key = 'test'
    test_dir = os.path.abspath(os.path.join(base_dir, test_filename))
    test_ds = EMDataset(test_dir, test_key, 'test', transform=transforms.ToTensor(), dataset=DATASET)
    test_loader = torch.utils.data.DataLoader(
        test_ds, batch_size=64, num_workers=num_workers,
        pin_memory=pin_memory, persistent_workers=persistent_workers
    )

    os.makedirs("./models", exist_ok=True)

    model1.load_state_dict(torch.load("./models/FF_model1.ckpt", weights_only=True))
    model2.load_state_dict(torch.load("./models/FF_model2.ckpt", weights_only=True))
    model3.load_state_dict(torch.load("./models/FF_model3.ckpt", weights_only=True))
    model4.load_state_dict(torch.load("./models/FF_model4.ckpt", weights_only=True))

    model1.eval(); model2.eval(); model3.eval(); model4.eval()

    in_s, in_e, tg_s, tg_e = (0, 400, 400, 1200)
    t_l1_sum = t_l2_sum = t_l3_sum = t_l4_sum = 0.0
    t_concat_sum = 0.0

    with torch.no_grad():
        for batch_idx, (ori_data) in enumerate(tqdm(test_loader, desc="[Test]")):
            data = ori_data[:, :, in_s:in_e].permute(0, 2, 1).to(device)
            targets = ori_data[:, :, tg_s:tg_e].permute(0, 2, 1).to(device)

            t1 = targets[:, 0:200, :]
            t2 = targets[:, 200:400, :]
            t3 = targets[:, 400:600, :]
            t4 = targets[:, 600:800, :]

            out1 = model1(data)
            out2 = model2(out1)
            out3 = model3(out2)
            out4 = model4(out3)
            out = torch.cat((out1, out2, out3, out4), dim=1)

            t_l1_sum += criterion(out1, t1).item()
            t_l2_sum += criterion(out2, t2).item()
            t_l3_sum += criterion(out3, t3).item()
            t_l4_sum += criterion(out4, t4).item()
            t_concat_sum += criterion(out, targets).item()

    n = (batch_idx + 1)
    test_l1 = t_l1_sum / n
    test_l2 = t_l2_sum / n
    test_l3 = t_l3_sum / n
    test_l4 = t_l4_sum / n
    test_concat = t_concat_sum / n

    print(f"[Test] concat={test_concat:.4f} (L1={test_l1:.4f}, L2={test_l2:.4f}, L3={test_l3:.4f}, L4={test_l4:.4f})")

    with open(file_path, "a") as f:
        f.write(f"Test: concat={test_concat:.6f}, L1={test_l1:.6f}, L2={test_l2:.6f}, L3={test_l3:.6f}, L4={test_l4:.6f}\n")

    print(f"[Done] Logs saved to: {file_path}")
    print(f"[Done] Loss curve saved to: {plot_path}")


if __name__ == "__main__":
    import multiprocessing as mp
    try:
        mp.set_start_method("spawn", force=True)
    except RuntimeError:
        pass
    main()