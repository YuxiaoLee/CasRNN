import json
import os
import sys
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')))

import argparse
import random
import numpy as np
import torch
import matplotlib.pyplot as plt
from scipy.io import loadmat
from torch import nn
from torch.utils.data import Dataset, DataLoader, random_split
from tqdm import tqdm

from dataset_process.dataset_full_test_1 import EMDataset
from model.Dual_patchtst import ImageEncoderToken


device = 'cuda' if torch.cuda.is_available() else 'cpu'

IN_S, IN_E = 0, 400
TG_S, TG_E = 400, 1200
INPUT_LEN = IN_E - IN_S
TARGET_LEN = TG_E - TG_S
STAGE_LEN = 200
NUM_STAGES = 4


def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def _parse_int_list(s: str):
    return [int(x.strip()) for x in s.split(',') if x.strip()]


def _parse_float_list(s: str):
    return [float(x.strip()) for x in s.split(',') if x.strip()]


def _pad_list(values, length):
    if len(values) >= length:
        return values[:length]
    return values + [values[-1]] * (length - len(values))


class WeightedMSE(nn.Module):
    def __init__(self, exp: float = 1.0, eps: float = 1e-6):
        super().__init__()
        self.exp = exp
        self.eps = eps

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        mse = (pred - target).pow(2)
        weight = (target.detach().abs() + self.eps).pow(self.exp)
        return (weight * mse).mean()


class FreeformTimesFMTimeImgDataset(Dataset):
    def __init__(
        self,
        time_dataset: Dataset,
        img_array: np.ndarray,
        channel: int = 0,
        use_mean: bool = False,
        img_norm: str = 'minmax',
    ):
        super().__init__()
        self.time_ds = time_dataset
        self.channel = channel
        self.use_mean = use_mean

        img = np.asarray(img_array, dtype=np.float32)
        n_samples = len(time_dataset)

        if img.ndim == 3:
            img = img[:, None, :, :]
        elif img.ndim == 4:
            if img.shape[0] == img.shape[1]:
                n = img.shape[0]
                img = img[np.arange(n), np.arange(n), :, :].copy()
                img = img[:, None, :, :]
            elif img.shape[0] == 1 and img.shape[1] == n_samples:
                img = img[0, :, :, :]
                img = img[:, None, :, :]
        else:
            raise ValueError(f'Unexpected img shape: {img.shape}')

        if img_norm == 'minmax':
            flat = img.reshape(img.shape[0], -1)
            mn = flat.min(axis=1, keepdims=True)
            mx = flat.max(axis=1, keepdims=True)
            denom = mx - mn
            denom[denom < 1e-6] = 1.0
            img = (img - mn.reshape(-1, 1, 1, 1)) / denom.reshape(-1, 1, 1, 1)
        elif img_norm != 'none':
            raise ValueError("img_norm must be 'none' or 'minmax'")

        self.img = torch.from_numpy(img)
        if len(self.time_ds) != self.img.shape[0]:
            raise ValueError(f'Length mismatch: time_ds={len(self.time_ds)} vs img={self.img.shape[0]}')

    def __len__(self):
        return len(self.time_ds)

    def __getitem__(self, idx):
        x = self.time_ds[idx]
        if isinstance(x, np.ndarray):
            x = torch.from_numpy(x).float()

        if self.use_mean:
            x = x.mean(dim=0, keepdim=True)
        else:
            x = x[self.channel:self.channel + 1, :]

        inp = x[:, IN_S:IN_E].flatten()
        tgt = x[:, TG_S:TG_E].flatten()
        return inp, tgt, self.img[idx]


class StagewiseTimesFMTimeImgForecaster(nn.Module):
    def __init__(
        self,
        backbone: nn.Module,
        head_dropout: float = 0.1,
        img_dropout: float = 0.0,
        stage_pred_len: int = STAGE_LEN,
        num_stages: int = NUM_STAGES,
        max_context_len: int = 512,
        freq_id: int = 0,
        pool_mode: str = "last",
    ):
        super().__init__()
        self.backbone = backbone
        self.stage_pred_len = stage_pred_len
        self.num_stages = num_stages
        self.max_context_len = max_context_len
        self.freq_id = freq_id
        self.pool_mode = pool_mode

        if not hasattr(backbone.config, "hidden_size"):
            raise RuntimeError("TimesFM backbone.config.hidden_size not found.")

        self.embed_dim = int(backbone.config.hidden_size)

        self.img_encoder = ImageEncoderToken(
            d_model=self.embed_dim,
            dropout=img_dropout
        )

        self.stage_heads = nn.ModuleList([
            nn.Sequential(
                nn.LayerNorm(self.embed_dim * 2),
                nn.Linear(self.embed_dim * 2, self.embed_dim * 2),
                nn.GELU(),
                nn.Dropout(head_dropout),
                nn.Linear(self.embed_dim * 2, stage_pred_len),
            )
            for _ in range(num_stages)
        ])

    def prepare_timesfm_input(self, x: torch.Tensor):
        """
        x: [B, L]
        Returns:
            past_values: [B, max_context_len]
            past_values_padding: [B, max_context_len]
            freq: [B, 1]
        """
        bsz, seq_len = x.shape

        if seq_len > self.max_context_len:
            x = x[:, -self.max_context_len:]
            seq_len = self.max_context_len

        past_values = torch.zeros(
            bsz, self.max_context_len,
            device=x.device, dtype=x.dtype
        )
        past_values[:, :seq_len] = x

        # 0 = valid, 1 = padded
        past_values_padding = torch.ones(
            bsz, self.max_context_len,
            device=x.device, dtype=torch.long
        )
        past_values_padding[:, :seq_len] = 0

        freq = torch.full(
            (bsz, 1),
            fill_value=self.freq_id,
            device=x.device,
            dtype=torch.long
        )
        return past_values, past_values_padding, freq

    def encode_time(self, x: torch.Tensor) -> torch.Tensor:
        past_values, past_values_padding, freq = self.prepare_timesfm_input(x)

        outputs = self.backbone(
            past_values=past_values,
            past_values_padding=past_values_padding,
            freq=freq,
            output_hidden_states=False,
            return_dict=True,
        )

        h = outputs.last_hidden_state  # [B, T', D]
        if h.dim() != 3:
            raise RuntimeError(f"Unexpected last_hidden_state shape: {h.shape}")

        if self.pool_mode == "mean":
            return h.mean(dim=1)
        elif self.pool_mode == "last":
            return h[:, -1, :]
        else:
            raise ValueError("pool_mode must be 'last' or 'mean'")

    def encode_img(self, img: torch.Tensor) -> torch.Tensor:
        return self.img_encoder(img).squeeze(1)

    def forward_stage(self, stage_idx: int, x: torch.Tensor, img_or_feat: torch.Tensor, img_is_feat: bool = False):
        time_feat = self.encode_time(x)
        img_feat = img_or_feat if img_is_feat else self.encode_img(img_or_feat)
        feat = torch.cat([time_feat, img_feat], dim=-1)
        return self.stage_heads[stage_idx](feat)

    def rollout(self, x0: torch.Tensor, img: torch.Tensor):
        img_feat = self.encode_img(img)
        out1 = self.forward_stage(0, x0, img_feat, img_is_feat=True)
        out2 = self.forward_stage(1, out1, img_feat, img_is_feat=True)
        out3 = self.forward_stage(2, out2, img_feat, img_is_feat=True)
        out4 = self.forward_stage(3, out3, img_feat, img_is_feat=True)
        return out1, out2, out3, out4


def build_backbone(args):
    try:
        from transformers import TimesFmModelForPrediction
    except ImportError:
        raise ImportError(
            "Cannot import TimesFmModelForPrediction. Please upgrade transformers to a version that supports TimesFM."
        )

    dtype = torch.float32
    if torch.cuda.is_available() and args.use_bf16:
        dtype = torch.bfloat16
    elif torch.cuda.is_available() and args.use_fp16:
        dtype = torch.float16

    predictor = TimesFmModelForPrediction.from_pretrained(
        args.model_name,
        torch_dtype=dtype,
    )
    backbone = predictor.decoder.to(device)

    if args.use_lora:
        try:
            from peft import LoraConfig, TaskType, get_peft_model

            if args.lora_target is None or args.lora_target.strip() == '':
                target_modules = ['q_proj', 'k_proj', 'v_proj', 'o_proj']
            else:
                target_modules = [s.strip() for s in args.lora_target.split(',') if s.strip()]

            lora_config = LoraConfig(
                r=args.lora_r,
                lora_alpha=args.lora_alpha,
                lora_dropout=args.lora_dropout,
                target_modules=target_modules,
                bias='none',
                task_type=TaskType.FEATURE_EXTRACTION,
            )
            backbone = get_peft_model(backbone, lora_config)
            backbone.print_trainable_parameters()
            print(f'[LoRA] r={args.lora_r}, alpha={args.lora_alpha}, targets={target_modules}')
        except Exception as exc:
            print(f'[Warn] LoRA unavailable or target module mismatch, fallback to full fine-tune: {exc}')
    else:
        print('[Training] Full fine-tune (no LoRA)')

    return backbone


def save_checkpoint(model: StagewiseTimesFMTimeImgForecaster, save_dir: str, meta: dict):
    os.makedirs(save_dir, exist_ok=True)
    torch.save(model.state_dict(), os.path.join(save_dir, 'model.pt'))
    with open(os.path.join(save_dir, 'meta.json'), 'w', encoding='utf-8') as f:
        json.dump(meta, f, indent=2)


@torch.no_grad()
def evaluate_rollout(model: StagewiseTimesFMTimeImgForecaster, loader, criterion):
    model.eval()
    l1_sum = l2_sum = l3_sum = l4_sum = concat_sum = 0.0
    num_batches = 0

    for inp, tgt, img in loader:
        inp = inp.to(device)
        tgt = tgt.to(device)
        img = img.to(device)

        t1 = tgt[:, 0:200]
        t2 = tgt[:, 200:400]
        t3 = tgt[:, 400:600]
        t4 = tgt[:, 600:800]

        out1, out2, out3, out4 = model.rollout(inp, img)
        out = torch.cat([out1, out2, out3, out4], dim=1)

        l1_sum += criterion(out1, t1).item()
        l2_sum += criterion(out2, t2).item()
        l3_sum += criterion(out3, t3).item()
        l4_sum += criterion(out4, t4).item()
        concat_sum += criterion(out, tgt).item()
        num_batches += 1

    num_batches = max(num_batches, 1)
    return {
        'L1': l1_sum / num_batches,
        'L2': l2_sum / num_batches,
        'L3': l3_sum / num_batches,
        'L4': l4_sum / num_batches,
        'concat': concat_sum / num_batches,
    }


def main():
    parser = argparse.ArgumentParser(description='Stagewise TimesFM + structure image forecasting')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--mat_path', type=str, default='../../dataset/freeform_data.mat')
    parser.add_argument('--train_ratio', type=float, default=0.8)
    parser.add_argument('--batch_size', type=int, default=128)
    parser.add_argument('--channel', type=int, default=0)
    parser.add_argument('--use_mean', action='store_true')
    parser.add_argument('--img_norm', type=str, choices=['none', 'minmax'], default='minmax')

    parser.add_argument('--stage_epochs', type=str, default='50,50,50,50')
    parser.add_argument('--stage_lrs', type=str, default='5e-4,5e-4,5e-4,5e-4')
    parser.add_argument('--img_lr', type=float, default=5e-4)
    parser.add_argument('--backbone_lr', type=float, default=1e-5)
    parser.add_argument('--weight_decay', type=float, default=1e-6)
    parser.add_argument('--tf_ratio', type=float, default=0.7)
    parser.add_argument('--scheduler', type=str, default='cosine', choices=['none', 'cosine'])
    parser.add_argument('--min_lr', type=float, default=1e-6)

    parser.add_argument('--save_dir', type=str, default='./models_timesfm_time_img_stagewise')
    parser.add_argument('--model_name', type=str, default='google/timesfm-2.0-500m-pytorch')
    parser.add_argument('--head_dropout', type=float, default=0.3)
    parser.add_argument('--img_dropout', type=float, default=0.0)

    parser.add_argument('--max_context_len', type=int, default=512)
    parser.add_argument('--freq_id', type=int, default=0)
    parser.add_argument('--pool_mode', type=str, default='last', choices=['last', 'mean'])

    parser.add_argument('--use_bf16', action='store_true')
    parser.add_argument('--use_fp16', action='store_true')

    parser.add_argument('--tqdm_every', type=int, default=20)
    parser.add_argument('--skip_test', action='store_true')

    parser.add_argument('--no_lora', action='store_true')
    parser.add_argument('--full_finetune', action='store_true')
    parser.add_argument('--lora_r', type=int, default=16)
    parser.add_argument('--lora_alpha', type=int, default=32)
    parser.add_argument('--lora_dropout', type=float, default=0.1)
    parser.add_argument('--lora_target', type=str, default=None)

    args = parser.parse_args()
    args.use_lora = not (args.no_lora or args.full_finetune)

    set_seed(args.seed)

    base_dir = os.path.dirname(os.path.abspath(__file__))
    mat_path = os.path.abspath(os.path.join(base_dir, args.mat_path))
    save_dir = os.path.abspath(os.path.join(base_dir, args.save_dir))
    os.makedirs(save_dir, exist_ok=True)
    log_path = os.path.join(save_dir, 'loss_log.txt')

    stage_epochs = _pad_list(_parse_int_list(args.stage_epochs), NUM_STAGES)
    stage_lrs = _pad_list(_parse_float_list(args.stage_lrs), NUM_STAGES)
    total_epochs = sum(stage_epochs)
    boundaries = np.cumsum(stage_epochs).tolist()

    mat = loadmat(mat_path)
    if 'img_train' not in mat or 'img_test' not in mat:
        raise RuntimeError('freeform_data.mat missing img_train/img_test.')

    full_time_ds = EMDataset(mat_path, 'train', 'train', transform=None, dataset='Freeform')
    full_ds = FreeformTimesFMTimeImgDataset(
        full_time_ds,
        mat['img_train'],
        channel=args.channel,
        use_mean=args.use_mean,
        img_norm=args.img_norm,
    )

    train_n = int(args.train_ratio * len(full_ds))
    val_n = len(full_ds) - train_n
    train_ds, val_ds = random_split(
        full_ds, [train_n, val_n],
        generator=torch.Generator().manual_seed(args.seed)
    )

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=0)

    print(f'Loading TimesFM backbone: {args.model_name}')
    backbone = build_backbone(args)

    model = StagewiseTimesFMTimeImgForecaster(
        backbone=backbone,
        head_dropout=args.head_dropout,
        img_dropout=args.img_dropout,
        max_context_len=args.max_context_len,
        freq_id=args.freq_id,
        pool_mode=args.pool_mode,
    ).to(device)

    criterion = WeightedMSE(exp=1.0)
    mse = nn.MSELoss()

    optimizer_backbone = torch.optim.AdamW(
        model.backbone.parameters(),
        lr=args.backbone_lr,
        weight_decay=args.weight_decay
    )
    optimizer_img = torch.optim.AdamW(
        model.img_encoder.parameters(),
        lr=args.img_lr,
        weight_decay=args.weight_decay
    )
    optimizer_heads = [
        torch.optim.AdamW(
            model.stage_heads[i].parameters(),
            lr=stage_lrs[i],
            weight_decay=args.weight_decay
        )
        for i in range(NUM_STAGES)
    ]

    scheduler_backbone = None
    scheduler_img = None
    scheduler_heads = [None] * NUM_STAGES
    if args.scheduler == 'cosine':
        scheduler_backbone = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer_backbone, T_max=max(total_epochs, 1), eta_min=args.min_lr
        )
        scheduler_img = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer_img, T_max=max(total_epochs, 1), eta_min=args.min_lr
        )
        scheduler_heads = [
            torch.optim.lr_scheduler.CosineAnnealingLR(
                optimizer_heads[i], T_max=max(stage_epochs[i], 1), eta_min=args.min_lr
            )
            for i in range(NUM_STAGES)
        ]

    actual_use_lora = hasattr(model.backbone, 'peft_config')
    meta = {
        'model_name': args.model_name,
        'use_lora': actual_use_lora,
        'channel': args.channel,
        'use_mean': args.use_mean,
        'img_norm': args.img_norm,
        'head_dropout': args.head_dropout,
        'img_dropout': args.img_dropout,
        'stage_epochs': stage_epochs,
        'stage_lrs': stage_lrs,
        'tf_ratio': args.tf_ratio,
        'max_context_len': args.max_context_len,
        'freq_id': args.freq_id,
        'pool_mode': args.pool_mode,
        'use_bf16': args.use_bf16,
        'use_fp16': args.use_fp16,
        'lora_r': args.lora_r,
        'lora_alpha': args.lora_alpha,
        'lora_dropout': args.lora_dropout,
        'lora_target': args.lora_target,
    }

    print(
        f'[Train] stagewise TimesFM + img, epochs={total_epochs}, '
        f'stage_epochs={stage_epochs}, stage_lrs={stage_lrs}, tf_ratio={args.tf_ratio}'
    )

    train_history = []
    val_history = []
    best_val = float('inf')

    try:
        for epoch in range(total_epochs):
            if epoch < boundaries[0]:
                active_stage = 0
            elif epoch < boundaries[1]:
                active_stage = 1
            elif epoch < boundaries[2]:
                active_stage = 2
            else:
                active_stage = 3

            model.train()
            loss_sum = 0.0

            pbar = tqdm(train_loader, desc=f'Epoch {epoch+1}/{total_epochs} stage={active_stage+1}')
            for batch_idx, (inp, tgt, img) in enumerate(pbar):
                inp = inp.to(device)
                tgt = tgt.to(device)
                img = img.to(device)

                t1 = tgt[:, 0:200]
                t2 = tgt[:, 200:400]
                t3 = tgt[:, 400:600]
                t4 = tgt[:, 600:800]

                optimizer_backbone.zero_grad(set_to_none=True)
                optimizer_img.zero_grad(set_to_none=True)
                optimizer_heads[active_stage].zero_grad(set_to_none=True)

                img_feat = model.encode_img(img)

                if active_stage == 0:
                    pred = model.forward_stage(0, inp, img_feat, img_is_feat=True)
                    target = t1

                elif active_stage == 1:
                    with torch.no_grad():
                        out1 = model.forward_stage(0, inp, img_feat.detach(), img_is_feat=True)
                    stage_inp = t1 if (args.tf_ratio > 0 and random.random() < args.tf_ratio) else out1
                    pred = model.forward_stage(1, stage_inp, img_feat, img_is_feat=True)
                    target = t2

                elif active_stage == 2:
                    with torch.no_grad():
                        out1 = model.forward_stage(0, inp, img_feat.detach(), img_is_feat=True)
                        out2 = model.forward_stage(
                            1,
                            t1 if (args.tf_ratio > 0 and random.random() < args.tf_ratio) else out1,
                            img_feat.detach(),
                            img_is_feat=True,
                        )
                    stage_inp = t2 if (args.tf_ratio > 0 and random.random() < args.tf_ratio) else out2
                    pred = model.forward_stage(2, stage_inp, img_feat, img_is_feat=True)
                    target = t3

                else:
                    with torch.no_grad():
                        out1 = model.forward_stage(0, inp, img_feat.detach(), img_is_feat=True)
                        out2 = model.forward_stage(
                            1,
                            t1 if (args.tf_ratio > 0 and random.random() < args.tf_ratio) else out1,
                            img_feat.detach(),
                            img_is_feat=True,
                        )
                        out3 = model.forward_stage(
                            2,
                            t2 if (args.tf_ratio > 0 and random.random() < args.tf_ratio) else out2,
                            img_feat.detach(),
                            img_is_feat=True,
                        )
                    stage_inp = t3 if (args.tf_ratio > 0 and random.random() < args.tf_ratio) else out3
                    pred = model.forward_stage(3, stage_inp, img_feat, img_is_feat=True)
                    target = t4

                loss = criterion(pred, target)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)

                optimizer_backbone.step()
                optimizer_img.step()
                optimizer_heads[active_stage].step()

                loss_sum += loss.item()

                if (batch_idx % max(1, args.tqdm_every) == 0) or (batch_idx + 1 == len(train_loader)):
                    pbar.set_postfix(
                        loss=float(loss.item()),
                        mse=float(mse(pred, target).item()),
                        lr=float(optimizer_heads[active_stage].param_groups[0]['lr']),
                    )

            if scheduler_backbone is not None:
                scheduler_backbone.step()
            if scheduler_img is not None:
                scheduler_img.step()
            if scheduler_heads[active_stage] is not None:
                scheduler_heads[active_stage].step()

            train_loss = loss_sum / max(len(train_loader), 1)
            val_metrics = evaluate_rollout(model, val_loader, criterion)
            train_history.append(train_loss)
            val_history.append(val_metrics['concat'])

            msg = (
                f"Epoch {epoch+1}/{total_epochs} Stage {active_stage+1}/4 "
                f"Train={train_loss:.4f} | Val concat={val_metrics['concat']:.4f} "
                f"(L1={val_metrics['L1']:.4f} L2={val_metrics['L2']:.4f} "
                f"L3={val_metrics['L3']:.4f} L4={val_metrics['L4']:.4f})"
            )
            print(msg)
            with open(log_path, 'a', encoding='utf-8') as f:
                f.write(msg + '\n')

            if val_metrics['concat'] < best_val:
                best_val = val_metrics['concat']
                save_checkpoint(model, save_dir, meta)
                print(f'[Saved best] val_concat={best_val:.6f} -> {save_dir}')

    except KeyboardInterrupt:
        save_checkpoint(model, save_dir, meta)
        print(f'\n[Interrupted] Saved current model to: {save_dir}')
        return

    plt.figure()
    plt.plot(train_history, label='Train (active stage loss)')
    plt.plot(val_history, label='Val (concat rollout)')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.title('Stagewise TimesFM + Image Loss')
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plot_path = os.path.join(save_dir, 'loss_curve.png')
    plt.savefig(plot_path, dpi=150)
    plt.close()
    print(f'[Done] Loss curve: {plot_path}')

    if args.skip_test:
        return

    best_model_path = os.path.join(save_dir, 'model.pt')
    if os.path.exists(best_model_path):
        model.load_state_dict(torch.load(best_model_path, map_location=device))
        print(f'[Load best] {best_model_path}')

    test_time_ds = EMDataset(mat_path, 'test', 'test', transform=None, dataset='Freeform')
    test_ds = FreeformTimesFMTimeImgDataset(
        test_time_ds,
        mat['img_test'],
        channel=args.channel,
        use_mean=args.use_mean,
        img_norm=args.img_norm,
    )
    test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False, num_workers=0)
    metrics = evaluate_rollout(model, test_loader, criterion)

    test_msg = (
        f"[Test] concat={metrics['concat']:.4f} "
        f"(L1={metrics['L1']:.4f}, L2={metrics['L2']:.4f}, "
        f"L3={metrics['L3']:.4f}, L4={metrics['L4']:.4f})"
    )
    print(test_msg)
    with open(log_path, 'a', encoding='utf-8') as f:
        f.write(test_msg + '\n')


if __name__ == '__main__':
    main()