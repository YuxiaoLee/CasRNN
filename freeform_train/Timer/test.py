import os
import sys
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')))

import argparse
import json
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader
import matplotlib.pyplot as plt

from scipy.io import loadmat

from dataset_process.dataset_full_test_1 import EMDataset
from train import FreeformMomentTimeImgDataset, StagewiseMOMENTTimeImgForecaster, build_backbone, set_seed


device = 'cuda' if torch.cuda.is_available() else 'cpu'


def plot_sample(input_seq, pred, target, save_path: str, title: str):
    input_seq = np.asarray(input_seq, dtype=np.float32).reshape(-1)
    pred = np.asarray(pred, dtype=np.float32).reshape(-1)
    target = np.asarray(target, dtype=np.float32).reshape(-1)

    x_in = np.arange(len(input_seq))
    x_tg = np.arange(len(input_seq), len(input_seq) + len(target))

    fig, axes = plt.subplots(2, 1, figsize=(12, 7), sharex=False)
    axes[0].plot(x_in, input_seq, label='Input', color='tab:green', linewidth=1.2)
    axes[0].plot(x_tg, target, label='Target', color='tab:blue', linewidth=1.2)
    axes[0].plot(x_tg, pred, label='Pred', color='tab:orange', linewidth=1.2, alpha=0.9)
    axes[0].set_title(title)
    axes[0].set_ylabel('value')
    axes[0].grid(True, alpha=0.3)
    axes[0].legend(loc='upper right')

    axes[1].plot(np.arange(len(target)), target, label='Target', color='tab:blue', linewidth=1.2)
    axes[1].plot(np.arange(len(pred)), pred, label='Pred', color='tab:orange', linewidth=1.2, alpha=0.9)
    axes[1].set_title('Target Horizon Only')
    axes[1].set_xlabel('forecast step')
    axes[1].set_ylabel('value')
    axes[1].grid(True, alpha=0.3)
    axes[1].legend(loc='upper right')

    fig.tight_layout()
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    fig.savefig(save_path, dpi=150)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description='Stagewise MOMENT + structure image test')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--mat_path', type=str, default='../../dataset/freeform_data.mat')
    parser.add_argument('--split', type=str, choices=['train', 'test'], default='test')
    parser.add_argument('--batch_size', type=int, default=128)
    parser.add_argument('--model_name', type=str, default='AutonLab/MOMENT-1-large')
    parser.add_argument('--weights_dir', type=str, default='./models_moment_time_img_stagewise')
    parser.add_argument('--sample_index', type=int, default=0)
    parser.add_argument('--save_path', type=str, default='./figs/sample_pred_moment_time_img_stagewise.png')
    args = parser.parse_args()

    set_seed(args.seed)
    base_dir = os.path.dirname(os.path.abspath(__file__))
    mat_path = os.path.abspath(os.path.join(base_dir, args.mat_path))
    weights_dir = os.path.abspath(os.path.join(base_dir, args.weights_dir))
    save_path = os.path.abspath(os.path.join(base_dir, args.save_path))

    meta_path = os.path.join(weights_dir, 'meta.json')
    if not os.path.exists(meta_path):
        raise FileNotFoundError(f'Missing meta.json in {weights_dir}')
    with open(meta_path, 'r', encoding='utf-8') as f:
        meta = json.load(f)

    channel = int(meta.get('channel', 0))
    use_mean = bool(meta.get('use_mean', False))
    img_norm = str(meta.get('img_norm', 'minmax'))

    mat = loadmat(mat_path)
    img_key = 'img_train' if args.split == 'train' else 'img_test'
    if img_key not in mat:
        raise RuntimeError(f'freeform_data.mat missing {img_key}.')
    time_ds = EMDataset(mat_path, args.split, args.split, transform=None, dataset='Freeform')
    ds = FreeformMomentTimeImgDataset(
        time_ds,
        mat[img_key],
        channel=channel,
        use_mean=use_mean,
        img_norm=img_norm,
    )
    dl = DataLoader(ds, batch_size=args.batch_size, shuffle=False, num_workers=0)

    model_name = meta.get('model_name', args.model_name)
    print(f'Loading MOMENT encoder: {model_name}')

    class _Args:
        pass

    build_args = _Args()
    build_args.model_name = model_name
    build_args.use_lora = bool(meta.get('use_lora', True))
    build_args.lora_r = int(meta.get('lora_r', 16))
    build_args.lora_alpha = int(meta.get('lora_alpha', 32))
    build_args.lora_dropout = float(meta.get('lora_dropout', 0.1))
    build_args.lora_target = meta.get('lora_target', None)

    backbone = build_backbone(build_args)
    model = StagewiseMOMENTTimeImgForecaster(
        backbone=backbone,
        head_dropout=float(meta.get('head_dropout', 0.1)),
        img_dropout=float(meta.get('img_dropout', 0.0)),
    )
    state_dict = torch.load(os.path.join(weights_dir, 'model.pt'), map_location='cpu')
    model.load_state_dict(state_dict)
    model = model.to(device)
    model.eval()

    mse = nn.MSELoss()
    l1_sum = l2_sum = l3_sum = l4_sum = concat_sum = 0.0
    sample_pack = None
    num_batches = 0

    with torch.no_grad():
        for batch_idx, (inp, tgt, img) in enumerate(dl):
            inp = inp.to(device)
            tgt = tgt.to(device)
            img = img.to(device)
            t1 = tgt[:, 0:200]
            t2 = tgt[:, 200:400]
            t3 = tgt[:, 400:600]
            t4 = tgt[:, 600:800]

            out1, out2, out3, out4 = model.rollout(inp, img)
            pred = torch.cat([out1, out2, out3, out4], dim=1)
            l1_sum += mse(out1, t1).item()
            l2_sum += mse(out2, t2).item()
            l3_sum += mse(out3, t3).item()
            l4_sum += mse(out4, t4).item()
            concat_sum += mse(pred, tgt).item()
            num_batches += 1

            start = batch_idx * args.batch_size
            end = start + inp.size(0)
            if sample_pack is None and start <= args.sample_index < end:
                local_idx = args.sample_index - start
                sample_pack = (
                    inp[local_idx].detach().cpu().numpy(),
                    pred[local_idx].detach().cpu().numpy(),
                    tgt[local_idx].detach().cpu().numpy(),
                )

    num_batches = max(num_batches, 1)
    print(f'Test split: {args.split}')
    print(
        f"Test concat MSE: {concat_sum / num_batches:.6f} "
        f"(L1={l1_sum / num_batches:.6f}, L2={l2_sum / num_batches:.6f}, "
        f"L3={l3_sum / num_batches:.6f}, L4={l4_sum / num_batches:.6f})"
    )

    if sample_pack is None:
        sample_idx = int(np.clip(args.sample_index, 0, len(ds) - 1))
        inp, tgt, img = ds[sample_idx]
        with torch.no_grad():
            out1, out2, out3, out4 = model.rollout(inp.unsqueeze(0).to(device), img.unsqueeze(0).to(device))
            pred = torch.cat([out1, out2, out3, out4], dim=1)[0]
        sample_pack = (
            inp.numpy(),
            pred.detach().cpu().numpy(),
            tgt.numpy(),
        )

    plot_sample(
        sample_pack[0],
        sample_pack[1],
        sample_pack[2],
        save_path=save_path,
        title=f'Stagewise MOMENT + Image Prediction on {args.split} split (idx={args.sample_index})',
    )
    print(f'Saved figure to: {save_path}')


if __name__ == '__main__':
    main()
