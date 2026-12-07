import numpy as np
import matplotlib.pyplot as plt
from typing import Optional, Sequence, Tuple
import os
import sys

# make project root importable when running this file directly
from data_process.dataprocess import EMDataset


def _to_numpy(x) -> np.ndarray:
    try:
        import torch
        if isinstance(x, torch.Tensor):
            return x.detach().cpu().numpy()
    except Exception:
        pass
    return np.asarray(x)


def plot_dataset_sample(
    dataset,
    index: int = 0,
    channels: Optional[Sequence[int]] = None,
    figsize: Tuple[int, int] = (12, 4),
    title: Optional[str] = None,
    save_path: Optional[str] = None,
    show: bool = True,
):
    """
    Plot a single sample from a dataset that returns arrays shaped as [channels, seq_len].

    Args:
        dataset: Dataset object supporting __getitem__(index) -> array-like [C, T] or [T].
        index: Sample index to visualize.
        channels: Optional subset of channel indices to plot. Defaults to all channels.
        figsize: Figure size.
        title: Optional title; default shows index and shape.
        save_path: Optional path to save the figure.
        show: Whether to call plt.show(). If False, returns (fig, ax).

    Returns:
        (fig, ax) if show is False; otherwise None.
    """
    sample = dataset[index]
    x = _to_numpy(sample)

    if x.ndim == 1:  # [T] -> [1, T]
        x = x[None, :]
    elif x.ndim != 2:
        raise ValueError(f"Expected sample with 1 or 2 dims, got shape {x.shape}")

    num_channels, seq_len = x.shape

    if channels is None:
        channels = list(range(num_channels))
    else:
        channels = [c for c in channels if 0 <= c < num_channels]
        if not channels:
            raise ValueError("No valid channels to plot after filtering.")

    fig, ax = plt.subplots(1, 1, figsize=figsize)
    time = np.arange(seq_len)

    for c in channels:
        ax.plot(time[150:2500], x[c][150:2500], label=f"ch{c}")

    ax.set_xlabel("time")
    ax.set_ylabel("value")
    if title is None:
        title = f"Sample #{index} | shape: {x.shape}"
    ax.set_title(title)
    if len(channels) > 1:
        ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()

    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        fig.savefig(save_path, dpi=150)

    if show:
        plt.show()
        return None
    return fig, ax


def _parse_channels(s: Optional[str]) -> Optional[Sequence[int]]:
    if s is None or s == "":
        return None
    parts = [p.strip() for p in s.split(',') if p.strip() != ""]
    return [int(p) for p in parts]


def main():
    # 选择要展示的数据集：'New_Dielectric' | 'Dielectric' | 'Freeform' | 'All'
    SELECTED_DATASET = 'graphene'

    configs = {
        "graphene": {
            "file_path": "./data_process/dataset_app3_new_5_diff.mat",
            "var_name": "train_m5",
            "dataset": "graphene",
            "index": 0,
            "channels": None,
        },
    }

    if SELECTED_DATASET == 'All':
        for name, cfg in configs.items():
            ds = EMDataset(cfg["file_path"], cfg["var_name"], dataset=cfg["dataset"])
            plot_dataset_sample(
                ds,
                index=cfg["index"],
                channels=cfg["channels"],
                title=f"{cfg['dataset']} | {cfg['var_name']} | idx={cfg['index']}",
                save_path=None,
                show=False,
            )
        plt.show()
    else:
        cfg = configs[SELECTED_DATASET]
        ds = EMDataset(cfg["file_path"], cfg["var_name"])
        plot_dataset_sample(
            ds,
            index=cfg["index"],
            channels=cfg["channels"],
            title=f"{cfg['var_name']} | idx={cfg['index']}",
            save_path="./plot/graphene.png",
            show=True,
        )


if __name__ == "__main__":
    main()


