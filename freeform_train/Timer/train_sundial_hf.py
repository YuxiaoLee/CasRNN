import argparse
import faulthandler
import inspect
import json
import math
import os
import random
import shutil
import sys
import tempfile
from dataclasses import asdict, dataclass
from typing import Any, Dict, Tuple

import numpy as np
import torch
from torch.utils.data import Dataset, random_split
from transformers import (
    AutoConfig,
    AutoModelForCausalLM,
    EarlyStoppingCallback,
    Trainer,
    TrainingArguments,
)

faulthandler.enable(all_threads=True)

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

from dataset_process.dataset_full_test_1 import EMDataset


INPUT_LEN = 400
TARGET_LEN = 800
FULL_LEN = INPUT_LEN + TARGET_LEN
STAGE_LEN = 200
NUM_STAGES = 4
DEFAULT_OUTPUT_TOKEN_LEN = STAGE_LEN
DEFAULT_INPUT_TOKEN_LEN = 16


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def resolve_path(base_dir: str, path: str) -> str:
    if os.path.isabs(path):
        return path
    return os.path.abspath(os.path.join(base_dir, path))


def select_series(sample: np.ndarray, channel: int, use_mean: bool) -> np.ndarray:
    sample = np.asarray(sample, dtype=np.float32)
    if use_mean:
        return sample.mean(axis=0)
    return sample[int(channel)]


def normalize_for_train(full_series: np.ndarray, method: str) -> np.ndarray:
    if method == "none":
        return full_series
    if method != "zero":
        raise ValueError("normalization_method must be 'zero' or 'none'")
    mean = float(full_series.mean())
    std = float(full_series.std())
    if std < 1e-6:
        std = 1.0
    return (full_series - mean) / std


def normalize_for_forecast(full_series: np.ndarray) -> Tuple[np.ndarray, float, float]:
    context = full_series[:INPUT_LEN]
    mean = float(context.mean())
    std = float(context.std())
    if std < 1e-6:
        std = 1.0
    return (full_series - mean) / std, mean, std


class FreeformSundialTrainDataset(Dataset):
    def __init__(
        self,
        base_dataset: Dataset,
        output_token_len: int,
        input_token_len: int,
        channel: int = 0,
        use_mean: bool = False,
        normalization_method: str = "zero",
    ):
        self.base_dataset = base_dataset
        self.output_token_len = int(output_token_len)
        self.input_token_len = int(input_token_len)
        self.channel = channel
        self.use_mean = use_mean
        self.normalization_method = normalization_method
        self.label_len = INPUT_LEN - self.input_token_len + self.output_token_len
        self.num_loss_steps = math.ceil(INPUT_LEN / self.input_token_len)
        self.num_stages = NUM_STAGES

    def __len__(self) -> int:
        return len(self.base_dataset) * self.num_stages

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        sample_idx = idx // self.num_stages
        stage_idx = idx % self.num_stages
        start = stage_idx * STAGE_LEN

        sample = self.base_dataset[sample_idx]
        series = select_series(sample, channel=self.channel, use_mean=self.use_mean)
        series = np.asarray(series[:FULL_LEN], dtype=np.float32)
        window = series[start : start + INPUT_LEN + self.output_token_len]
        window = normalize_for_train(window, self.normalization_method)

        input_ids = torch.tensor(window[:INPUT_LEN], dtype=torch.float32)
        labels = torch.tensor(window[: self.label_len], dtype=torch.float32)
        loss_masks = torch.ones(self.num_loss_steps, dtype=torch.float32)
        mask_y = torch.ones(self.output_token_len, dtype=torch.float32)

        return {
            "input_ids": input_ids,
            "labels": labels,
            "loss_masks": loss_masks,
            "mask_y": mask_y,
        }


class FreeformSundialForecastDataset(Dataset):
    def __init__(self, base_dataset: Dataset, channel: int = 0, use_mean: bool = False):
        self.base_dataset = base_dataset
        self.channel = channel
        self.use_mean = use_mean

    def __len__(self) -> int:
        return len(self.base_dataset)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        sample = self.base_dataset[idx]
        series = select_series(sample, channel=self.channel, use_mean=self.use_mean)
        series = np.asarray(series[:FULL_LEN], dtype=np.float32)
        normed, mean, std = normalize_for_forecast(series)
        return {
            "context": torch.tensor(normed[:INPUT_LEN], dtype=torch.float32),
            "target": torch.tensor(series[INPUT_LEN:FULL_LEN], dtype=torch.float32),
            "mean": torch.tensor(mean, dtype=torch.float32),
            "std": torch.tensor(std, dtype=torch.float32),
        }


@dataclass
class EvalSummary:
    mse: float
    mae: float
    rmse: float


def rollout_forecast(model, context: torch.Tensor) -> torch.Tensor:
    preds = []
    cur = context
    keep_len = INPUT_LEN - STAGE_LEN

    for _ in range(NUM_STAGES):
        stage_pred = model.generate(
            cur,
            max_length=INPUT_LEN + STAGE_LEN,
            revin=False,
            num_samples=1,
        )[:, 0, :STAGE_LEN]
        preds.append(stage_pred)
        cur = torch.cat([cur[:, -keep_len:], stage_pred], dim=-1)

    return torch.cat(preds, dim=-1)


def evaluate_forecast(model, dataset: Dataset, batch_size: int) -> EvalSummary:
    device = next(model.parameters()).device
    model.eval()

    total_sq = 0.0
    total_abs = 0.0
    total_count = 0

    for start in range(0, len(dataset), batch_size):
        items = [dataset[i] for i in range(start, min(start + batch_size, len(dataset)))]
        context = torch.stack([x["context"] for x in items], dim=0).to(device)
        target = torch.stack([x["target"] for x in items], dim=0).to(device)

        with torch.no_grad():
            pred = rollout_forecast(model, context)

        diff = pred - target
        total_sq += float(diff.pow(2).sum().item())
        total_abs += float(diff.abs().sum().item())
        total_count += int(diff.numel())

    mse = total_sq / max(total_count, 1)
    mae = total_abs / max(total_count, 1)
    return EvalSummary(mse=mse, mae=mae, rmse=math.sqrt(mse))


def load_model_without_adapters(model_name_or_path: str) -> "AutoModelForCausalLM":
    """Load model base weights, skipping adapter files to avoid LoRA segfault on PyTorch 2.10."""
    adapter_config_path = os.path.join(model_name_or_path, "adapter_config.json")
    if not os.path.exists(adapter_config_path):
        return AutoModelForCausalLM.from_pretrained(model_name_or_path, trust_remote_code=True)

    with tempfile.TemporaryDirectory() as tmp_dir:
        for fn in os.listdir(model_name_or_path):
            if "adapter" not in fn:
                src = os.path.join(model_name_or_path, fn)
                dst = os.path.join(tmp_dir, fn)
                if os.path.isfile(src):
                    os.link(src, dst)
        return AutoModelForCausalLM.from_pretrained(tmp_dir, trust_remote_code=True)


def build_training_args(
    output_dir: str,
    args: argparse.Namespace,
    eval_during_train: bool,
    bf16: bool,
    fp16: bool,
) -> TrainingArguments:
    strategy = "epoch" if eval_during_train else "no"

    # Support both old (evaluation_strategy) and new (eval_strategy) transformers API
    eval_strategy_key = (
        "eval_strategy"
        if hasattr(TrainingArguments, "eval_strategy")
        else "evaluation_strategy"
    )

    kwargs: Dict[str, Any] = {
        "output_dir": output_dir,
        "num_train_epochs": args.epochs,
        "per_device_train_batch_size": args.batch_size,
        "per_device_eval_batch_size": args.eval_batch_size,
        "learning_rate": args.learning_rate,
        "weight_decay": args.weight_decay,
        "warmup_ratio": args.warmup_ratio,
        "max_grad_norm": args.max_grad_norm,
        "save_strategy": strategy,
        eval_strategy_key: strategy,
        "load_best_model_at_end": eval_during_train,
        "metric_for_best_model": "eval_loss",
        "greater_is_better": False,
        "logging_strategy": "epoch",
        "save_total_limit": args.save_total_limit,
        "dataloader_num_workers": args.num_workers,
        "dataloader_pin_memory": False,
        "dataloader_persistent_workers": False,
        "remove_unused_columns": False,
        "report_to": "none",
        "logging_nan_inf_filter": False,
        "bf16": bf16,
        "fp16": fp16,
        "label_names": ["labels", "loss_masks", "mask_y"],
    }
    # transformers v5.0+ removed overwrite_output_dir from TrainingArguments
    if "overwrite_output_dir" in inspect.signature(TrainingArguments.__init__).parameters:
        kwargs["overwrite_output_dir"] = True
    return TrainingArguments(**kwargs)


def save_run_meta(
    output_dir: str,
    args: argparse.Namespace,
    train_size: int,
    val_size: int,
    output_token_len: int,
    input_token_len: int,
) -> None:
    meta = {
        "base_model": "thuml/sundial-base-128m",
        "model_name_or_path": args.model_name_or_path,
        "mat_path": args.mat_path,
        "channel": args.channel,
        "use_mean": args.use_mean,
        "normalization_method": args.normalization_method,
        "input_len": INPUT_LEN,
        "target_len": TARGET_LEN,
        "stage_len": STAGE_LEN,
        "num_stages": NUM_STAGES,
        "output_token_len": output_token_len,
        "input_token_len": input_token_len,
        "train_size": train_size,
        "val_size": val_size,
        "seed": args.seed,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "learning_rate": args.learning_rate,
        "weight_decay": args.weight_decay,
    }
    with open(os.path.join(output_dir, "run_meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)


def main() -> None:
    parser = argparse.ArgumentParser(description="HF Trainer fine-tuning for Freeform time signal with Sundial")
    parser.add_argument("--model_name_or_path", type=str, default="./models_timer_direct/backbone")
    parser.add_argument("--mat_path", type=str, default="../../dataset/freeform_data.mat")
    parser.add_argument("--output_dir", type=str, default="./models_sundial_hf")
    parser.add_argument("--channel", type=int, default=0, choices=[0, 1, 2])
    parser.add_argument("--use_mean", action="store_true", default=False)
    parser.add_argument("--normalization_method", type=str, default="zero", choices=["zero", "none"])
    parser.add_argument("--train_ratio", type=float, default=0.9)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--eval_batch_size", type=int, default=8)
    parser.add_argument("--learning_rate", type=float, default=1e-5)
    parser.add_argument("--weight_decay", type=float, default=1e-2)
    parser.add_argument("--warmup_ratio", type=float, default=0.0)
    parser.add_argument("--max_grad_norm", type=float, default=1.0)
    parser.add_argument("--save_total_limit", type=int, default=2)
    parser.add_argument("--num_workers", type=int, default=0)
    parser.add_argument("--eval_on_test", action="store_true", default=False)
    parser.add_argument("--eval_during_train", action="store_true", default=False)
    parser.add_argument("--bf16", action="store_true", default=False)
    parser.add_argument("--fp16", action="store_true", default=False)
    parser.add_argument("--resume_from_checkpoint", type=str, default=None)
    args = parser.parse_args()

    set_seed(args.seed)

    base_dir = os.path.dirname(os.path.abspath(__file__))
    model_name_or_path = resolve_path(base_dir, args.model_name_or_path)
    mat_path = resolve_path(base_dir, args.mat_path)
    output_dir = resolve_path(base_dir, args.output_dir)
    resume_from_checkpoint = (
        resolve_path(base_dir, args.resume_from_checkpoint) if args.resume_from_checkpoint else None
    )
    os.makedirs(output_dir, exist_ok=True)

    config = AutoConfig.from_pretrained(model_name_or_path, trust_remote_code=True)
    output_token_len = DEFAULT_OUTPUT_TOKEN_LEN
    input_token_len = int(getattr(config, "input_token_len", DEFAULT_INPUT_TOKEN_LEN))

    full_train_ds = EMDataset(mat_path, "train", "train", transform=None, dataset="Freeform")
    train_size = int(len(full_train_ds) * args.train_ratio)
    val_size = len(full_train_ds) - train_size
    train_subset, val_subset = random_split(
        full_train_ds,
        [train_size, val_size],
        generator=torch.Generator().manual_seed(args.seed),
    )

    dataset_kwargs = dict(
        output_token_len=output_token_len,
        input_token_len=input_token_len,
        channel=args.channel,
        use_mean=args.use_mean,
        normalization_method=args.normalization_method,
    )
    train_dataset = FreeformSundialTrainDataset(train_subset, **dataset_kwargs)
    val_dataset = FreeformSundialTrainDataset(val_subset, **dataset_kwargs)
    forecast_val_dataset = FreeformSundialForecastDataset(
        val_subset, channel=args.channel, use_mean=args.use_mean
    )

    model = load_model_without_adapters(model_name_or_path)
    model.config.use_cache = False
    model.config.output_token_lens = [output_token_len]
    if hasattr(model, "flow_loss"):
        from freeform_train.Timer.models_timer_direct.backbone.flow_loss import FlowLoss

        model.flow_loss = FlowLoss(
            output_token_len,
            model.config.hidden_size,
            model.config.flow_loss_depth,
            model.config.hidden_size,
            model.config.num_sampling_steps,
        )

    # Freeze base transformer, only train flow_loss (avoids LoRA segfault on PyTorch 2.10)
    for name, param in model.named_parameters():
        if "flow_loss" not in name:
            param.requires_grad = False
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    print(f"Trainable: {trainable:,} / {total:,} ({100 * trainable / total:.2f}%)")

    bf16 = bool(args.bf16 and torch.cuda.is_available() and torch.cuda.is_bf16_supported())
    fp16 = bool(args.fp16 and torch.cuda.is_available() and not bf16)
    eval_during_train = bool(args.eval_during_train)

    training_args = build_training_args(output_dir, args, eval_during_train, bf16, fp16)
    callbacks = [EarlyStoppingCallback(early_stopping_patience=3)] if eval_during_train else []
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=val_dataset if eval_during_train else None,
        callbacks=callbacks,
    )
    torch.autograd.set_detect_anomaly(True)
    trainer.train(resume_from_checkpoint=resume_from_checkpoint)

    trainer.train(resume_from_checkpoint=resume_from_checkpoint)
    trainer.save_model(output_dir)
    save_run_meta(
        output_dir,
        args,
        train_size=train_size,
        val_size=val_size,
        output_token_len=output_token_len,
        input_token_len=input_token_len,
    )

    val_summary = evaluate_forecast(trainer.model, forecast_val_dataset, batch_size=args.eval_batch_size)
    metrics = {"val_forecast": asdict(val_summary)}

    if args.eval_on_test:
        test_base_ds = EMDataset(mat_path, "test", "test", transform=None, dataset="Freeform")
        forecast_test_dataset = FreeformSundialForecastDataset(
            test_base_ds, channel=args.channel, use_mean=args.use_mean
        )
        metrics["test_forecast"] = asdict(
            evaluate_forecast(trainer.model, forecast_test_dataset, batch_size=args.eval_batch_size)
        )

    with open(os.path.join(output_dir, "forecast_metrics.json"), "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
