import argparse
import json
import os
import sys

import matplotlib.pyplot as plt
import numpy as np
import torch

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

from dataset_process.dataset_full_test_1 import EMDataset
from freeform_train.Timer.train_sundial_hf import INPUT_LEN, TARGET_LEN, normalize_for_forecast, resolve_path, rollout_forecast, select_series


def plot_sample(context: np.ndarray, pred: np.ndarray, target: np.ndarray, save_path: str, title: str) -> None:
    x_in = np.arange(len(context))
    x_tg = np.arange(len(context), len(context) + len(target))

    fig, axes = plt.subplots(2, 1, figsize=(12, 7), sharex=False)
    axes[0].plot(x_in, context, label="Input", color="tab:green", linewidth=1.2)
    axes[0].plot(x_tg, target, label="Target", color="tab:blue", linewidth=1.2)
    axes[0].plot(x_tg, pred, label="Pred", color="tab:orange", linewidth=1.2, alpha=0.9)
    axes[0].set_title(title)
    axes[0].grid(True, alpha=0.3)
    axes[0].legend(loc="upper right")

    axes[1].plot(np.arange(len(target)), target, label="Target", color="tab:blue", linewidth=1.2)
    axes[1].plot(np.arange(len(pred)), pred, label="Pred", color="tab:orange", linewidth=1.2, alpha=0.9)
    axes[1].set_title("Forecast Horizon")
    axes[1].grid(True, alpha=0.3)
    axes[1].legend(loc="upper right")

    fig.tight_layout()
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    fig.savefig(save_path, dpi=150)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Test Sundial HF fine-tuned model on Freeform time signal")
    parser.add_argument("--model_dir", type=str, default="./models_sundial_hf")
    parser.add_argument("--mat_path", type=str, default="../../dataset/freeform_data.mat")
    parser.add_argument("--split", type=str, choices=["train", "test"], default="test")
    parser.add_argument("--sample_index", type=int, default=0)
    parser.add_argument("--save_path", type=str, default="./figs/sample_pred_sundial_hf.png")
    args = parser.parse_args()

    from transformers import AutoModelForCausalLM

    base_dir = os.path.dirname(os.path.abspath(__file__))
    model_dir = resolve_path(base_dir, args.model_dir)
    mat_path = resolve_path(base_dir, args.mat_path)
    save_path = resolve_path(base_dir, args.save_path)

    meta_path = os.path.join(model_dir, "run_meta.json")
    if not os.path.exists(meta_path):
        raise FileNotFoundError(f"Missing run_meta.json in {model_dir}")

    with open(meta_path, "r", encoding="utf-8") as f:
        meta = json.load(f)

    channel = int(meta.get("channel", 0))
    use_mean = bool(meta.get("use_mean", False))

    dataset = EMDataset(mat_path, args.split, args.split, transform=None, dataset="Freeform")
    sample_idx = int(np.clip(args.sample_index, 0, len(dataset) - 1))
    series = select_series(dataset[sample_idx], channel=channel, use_mean=use_mean).astype(np.float32)
    series = series[: INPUT_LEN + TARGET_LEN]

    normed, _, _ = normalize_for_forecast(series)
    context = series[:INPUT_LEN]
    target = series[INPUT_LEN : INPUT_LEN + TARGET_LEN]

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = AutoModelForCausalLM.from_pretrained(model_dir, trust_remote_code=True).to(device)
    model.eval()

    with torch.no_grad():
        pred = rollout_forecast(
            model,
            torch.tensor(normed[:INPUT_LEN], dtype=torch.float32, device=device).unsqueeze(0),
        )[0].detach().cpu().numpy()

    mse = float(np.mean((pred - target) ** 2))
    mae = float(np.mean(np.abs(pred - target)))

    plot_sample(
        context=context,
        pred=pred,
        target=target,
        save_path=save_path,
        title=f"Sundial Freeform {args.split} sample idx={sample_idx}",
    )

    print(f"sample_index={sample_idx}")
    print(f"MSE={mse:.6f}")
    print(f"MAE={mae:.6f}")
    print(f"saved_figure={save_path}")


if __name__ == "__main__":
    main()
