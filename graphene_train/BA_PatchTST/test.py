import os
import sys

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

import random
import numpy as np
import torch
from torch import nn
from torchvision import transforms
import matplotlib.pyplot as plt

from graphene_train.data_process.dataprocess import EMDataset
from model import BA_PatchTST


device = "cuda" if torch.cuda.is_available() else "cpu"


def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def build_dataloader(batch_size: int = 64) -> torch.utils.data.DataLoader:
    cwd = os.getcwd()
    filename = "../data_process/dataset_app3_new_5_diff.mat"
    mat_path = os.path.join(cwd, filename)
    hv_var = "test_m5"

    dataset = EMDataset(mat_path, hv_var, transform=transforms.ToTensor())
    dataloader = torch.utils.data.DataLoader(dataset, batch_size=batch_size, shuffle=False)
    return dataloader


def build_models():
    input_dim = 1
    patch_len = 16
    d_model = 256
    num_heads = 16
    ff_dim = 512
    num_layers = 4

    model1 = BA_PatchTST.Patchtst(
        input_dim,
        patch_len,
        d_model,
        num_heads,
        ff_dim,
        num_layers,
        150,
        150,
    ).to(device)
    model2 = BA_PatchTST.Patchtst(
        input_dim,
        patch_len,
        d_model,
        num_heads,
        ff_dim,
        num_layers,
        300,
        300,
    ).to(device)

    base_dir = os.path.dirname(os.path.abspath(__file__))
    models_dir = os.path.join(base_dir, "models")

    ckpt1 = os.path.join(models_dir, "model1.ckpt")
    ckpt2 = os.path.join(models_dir, "model2.ckpt")

    state_dict1 = torch.load(ckpt1, weights_only=True)
    state_dict2 = torch.load(ckpt2, weights_only=True)

    model1.load_state_dict(state_dict1)
    model2.load_state_dict(state_dict2)

    model1.eval()
    model2.eval()

    return model1, model2


def plot_sample_pred_target(pred, target, save_path, sample_idx=0):
    """Plot one sample: predicted vs target. pred/target shape [B, T, C]."""
    pred_np = pred[sample_idx].detach().cpu().numpy()
    target_np = target[sample_idx].detach().cpu().numpy()
    T = pred_np.shape[0]
    x = np.arange(T)
    fig, ax = plt.subplots(1, 1, figsize=(12, 4))
    ax.plot(x, target_np[:, 0], label="Target", color="tab:blue", linewidth=1.2)
    ax.plot(x, pred_np[:, 0], label="Pred", color="tab:orange", linewidth=1.2, alpha=0.9)
    ax.set_xlabel("time")
    ax.set_ylabel("value")
    ax.set_title("Prediction vs Target (one sample)")
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    fig.savefig(save_path, dpi=150)
    plt.close(fig)
    print(f"Saved sample plot: {save_path}")


def evaluate(save_plot_path=None):
    if save_plot_path is None:
        base_dir = os.path.dirname(os.path.abspath(__file__))
        save_plot_path = os.path.join(base_dir, "figs", "sample_pred.png")

    dataloader = build_dataloader()
    model1, model2 = build_models()
    criterion = nn.MSELoss()

    total_loss = 0.0
    num_batches = 0
    sample_output = None
    sample_targets = None

    with torch.no_grad():
        for batch_idx, ori_data in enumerate(dataloader):
            data = ori_data[:, :, :150]
            targets = ori_data[:, :, 150:]

            data = data.permute(0, 2, 1).to(device)
            targets = targets.permute(0, 2, 1).to(device)

            output1 = model1(data)
            data1 = torch.cat((data, output1), dim=1)
            output2 = model2(data1)

            output = torch.cat((output1, output2), dim=1)
            loss = criterion(output, targets)

            total_loss += loss.item()
            num_batches = batch_idx + 1

            if batch_idx == 0:
                sample_output = output
                sample_targets = targets

    avg_loss = total_loss / max(1, num_batches)
    print(f"Test Loss: {avg_loss:.4f}")

    if sample_output is not None and sample_targets is not None:
        plot_sample_pred_target(sample_output, sample_targets, save_plot_path)

    return avg_loss


if __name__ == "__main__":
    set_seed(42)
    evaluate()

