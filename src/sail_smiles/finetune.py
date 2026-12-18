"""Paired LoRA, full adaptation, and scratch training with validation-only selection."""

from __future__ import annotations

import argparse
import copy
import json
import math
import random
from functools import partial
from pathlib import Path
from typing import TypedDict, cast

import numpy as np
import torch
from rdkit import rdBase
from sklearn.metrics import auc as curve_auc
from sklearn.metrics import average_precision_score, precision_recall_curve
from torch import nn
from torch.utils.data import DataLoader, Subset

from .encode import get_encoder, vocabulary
from .files import atomic_json
from .labeled import (
    FloatArray,
    LabeledSmilesDataset,
    SplitIndices,
    collate_labeled,
    compute_regression_label_stats,
)
from .lora import add_lora_to_attention_qv, freeze_for_lora_finetuning, trainable_parameter_summary
from .model import SmilesTransformerEncoder
from .protocol import ARCH, ARMS, SEEDS


class ParameterGroupSummary(TypedDict):
    name: str
    lr: float
    parameter_count: int


class SeedRunResult(TypedDict):
    seed: int
    best_epoch: int
    checkpoint_path: str
    best_val_metrics: dict[str, float]
    test_metrics: dict[str, float]
    train_size: int
    valid_size: int
    test_size: int
    split_indices: SplitIndices


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    seed_rdkit = getattr(rdBase, "SeedRandomNumberGenerator", None)
    if callable(seed_rdkit):
        seed_rdkit(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class PropertyPredictionModel(nn.Module):
    def __init__(
        self,
        encoder: SmilesTransformerEncoder,
        d_model: int,
        num_tasks: int,
        head_hidden_dim: int,
        dropout: float,
    ):
        super().__init__()
        self.encoder = encoder
        if head_hidden_dim > 0:
            self.head = nn.Sequential(
                nn.Linear(d_model, head_hidden_dim),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(head_hidden_dim, num_tasks),
            )
        else:
            self.head = nn.Sequential(
                nn.Dropout(dropout),
                nn.Linear(d_model, num_tasks),
            )

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        pooled = self.encoder.encode(input_ids, attention_mask)
        return self.head(pooled)


def masked_loss(
    logits: torch.Tensor, labels: torch.Tensor, mask: torch.Tensor, task_type: str
) -> torch.Tensor:
    if task_type == "regression":
        loss = (logits - labels).pow(2)
    else:
        loss = nn.functional.binary_cross_entropy_with_logits(logits, labels, reduction="none")
    return (loss * mask).sum() / mask.sum().clamp(min=1.0)


def masked_probability_loss(
    probabilities: torch.Tensor, labels: torch.Tensor, mask: torch.Tensor
) -> torch.Tensor:
    probabilities = probabilities.clamp(min=1e-7, max=1.0 - 1e-7)
    loss = nn.functional.binary_cross_entropy(probabilities, labels, reduction="none")
    return (loss * mask).sum() / mask.sum().clamp(min=1.0)


def normalize_labels(labels: torch.Tensor, mean: torch.Tensor, std: torch.Tensor) -> torch.Tensor:
    return (labels - mean) / std


def binary_auc(labels: FloatArray, scores: FloatArray) -> float:
    labels_array = np.asarray(labels, dtype=np.float64)
    scores_array = np.asarray(scores, dtype=np.float64)
    positives = np.equal(labels_array, 1.0)
    negatives = np.equal(labels_array, 0.0)
    n_pos = int(np.count_nonzero(positives))
    n_neg = int(np.count_nonzero(negatives))
    if n_pos == 0 or n_neg == 0:
        return float("nan")

    order = np.asarray(np.argsort(scores_array), dtype=np.int64)
    score_count = int(np.size(scores_array))
    ranks = np.empty(score_count, dtype=np.float64)
    sorted_scores = np.take(scores_array, order)
    start = 0
    while start < score_count:
        end = start + 1
        while end < score_count and sorted_scores.item(end) == sorted_scores.item(start):
            end += 1
        np.put(ranks, order[start:end], (start + end + 1) / 2.0)
        start = end

    rank_sum_pos = float(np.sum(np.compress(positives, ranks)))
    return float((rank_sum_pos - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def binary_prc_auc(labels: FloatArray, scores: FloatArray) -> float:
    if set(np.asarray(labels).tolist()) != {0.0, 1.0}:
        return float("nan")
    precision, recall, _ = precision_recall_curve(labels, scores)
    return float(curve_auc(recall, precision))


@torch.no_grad()
def evaluate(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    task_type: str,
    label_mean: torch.Tensor,
    label_std: torch.Tensor,
    metric_task_indices: list[int] | None = None,
    predictions_path: Path | None = None,
) -> dict[str, float]:
    model.eval()
    losses = []
    all_predictions = []
    all_labels = []
    all_masks = []
    rows = []

    for batch in loader:
        labels = cast(torch.Tensor, batch["labels"]).to(device)
        mask = cast(torch.Tensor, batch["label_mask"]).to(device)
        logits = model(batch["input_ids"].to(device), batch["attention_mask"].to(device))
        rows.extend(batch["row_indices"])
        if task_type == "classification":
            probabilities = torch.sigmoid(logits)
            losses.append(float(masked_probability_loss(probabilities, labels, mask).detach().cpu()))
            predictions = probabilities
        else:
            normalized_predictions = logits
            normalized_labels = normalize_labels(labels, label_mean, label_std)
            losses.append(
                float(
                    masked_loss(normalized_predictions, normalized_labels, mask, task_type).detach().cpu()
                )
            )
            predictions = normalized_predictions * label_std + label_mean

        all_predictions.append(predictions.detach().cpu().numpy())
        all_labels.append(labels.detach().cpu().numpy())
        all_masks.append(mask.detach().cpu().numpy())

    if not all_predictions:
        if task_type == "classification":
            return {"loss": 0.0, "roc_auc": float("nan")}
        return {"loss": 0.0, "rmse": float("nan"), "mae": float("nan")}

    predictions_np = np.asarray(np.concatenate(all_predictions, axis=0), dtype=np.float32)
    labels_np = np.asarray(np.concatenate(all_labels, axis=0), dtype=np.float32)
    masks_np = np.asarray(np.concatenate(all_masks, axis=0), dtype=np.bool_)
    if not np.isfinite(predictions_np).all():
        raise FloatingPointError("Nonfinite evaluation predictions")
    if predictions_path is not None:
        np.savez_compressed(
            predictions_path,
            predictions=predictions_np,
            labels=labels_np,
            masks=masks_np,
            indices=np.asarray(rows),
        )
    metrics = {"loss": float(np.mean(losses)) if losses else 0.0}

    if task_type == "regression":
        flat_mask = np.reshape(masks_np, -1)
        flat_diff = np.reshape(predictions_np - labels_np, -1)
        diff = np.asarray(np.compress(flat_mask, flat_diff), dtype=np.float32)
        diff_count = int(np.size(diff))
        metrics["rmse"] = float(np.sqrt(np.mean(diff * diff))) if diff_count else 0.0
        metrics["mae"] = float(np.mean(np.abs(diff))) if diff_count else 0.0
        standardized = []
        stds = label_std.detach().cpu().numpy().reshape(-1)
        for index in range(labels_np.shape[1]):
            errors = (predictions_np[:, index] - labels_np[:, index])[masks_np[:, index]]
            value = float(np.mean(np.abs(errors))) if len(errors) else float("nan")
            metrics[f"mae_task_{index}"] = value
            metrics[f"rmse_task_{index}"] = (
                float(np.sqrt(np.mean(errors**2))) if len(errors) else float("nan")
            )
            standardized.append(value / float(stds[index]))
        metrics["standardized_mae"] = float(np.mean(standardized))
    else:
        aucs = []
        prcs = []
        row_count = int(np.size(labels_np, 0))
        task_count = int(np.size(labels_np, 1)) if row_count else 0
        for task_idx in range(task_count):
            valid = np.asarray(np.take(masks_np, task_idx, axis=1), dtype=np.bool_)
            if bool(np.any(valid)):
                label_column = np.take(labels_np, task_idx, axis=1)
                prob_column = np.take(predictions_np, task_idx, axis=1)
                task_labels = np.asarray(np.compress(valid, label_column), dtype=np.float32)
                task_probs = np.asarray(np.compress(valid, prob_column), dtype=np.float32)
                auc = binary_auc(task_labels, task_probs)
                prc = binary_prc_auc(task_labels, task_probs)
            else:
                auc = float("nan")
                prc = float("nan")
            metrics[f"roc_auc_task_{task_idx}"] = auc
            metrics[f"prc_auc_task_{task_idx}"] = prc
            aucs.append(auc)
            prcs.append(prc)
        selected = (
            metric_task_indices
            if metric_task_indices is not None
            else [i for i, a in enumerate(aucs) if math.isfinite(a)]
        )
        if metric_task_indices is not None and (
            not selected or any(not math.isfinite(aucs[i]) for i in selected)
        ):
            raise ValueError("A predeclared metric task has undefined AUC")
        valid_aucs = [aucs[i] for i in selected]
        metrics["roc_auc"] = float(np.mean(valid_aucs)) if valid_aucs else float("nan")
        metrics["prc_auc"] = float(np.mean([prcs[i] for i in selected])) if selected else float("nan")
        metrics["metric_task_count"] = len(selected)
        if predictions_path is not None:
            for i in selected:
                mask = masks_np[:, i]
                metrics[f"ap_task_{i}"] = float(
                    average_precision_score(labels_np[mask, i], predictions_np[mask, i])
                )
            metrics["ap"] = float(np.mean([metrics[f"ap_task_{i}"] for i in selected]))
    return metrics


def build_optimizer(
    model: nn.Module,
    args: argparse.Namespace,
) -> tuple[torch.optim.Optimizer, list[ParameterGroupSummary]]:
    lora_params: list[nn.Parameter] = []
    norm_params: list[nn.Parameter] = []
    head_params: list[nn.Parameter] = []
    other_params: list[nn.Parameter] = []

    for name, parameter in model.named_parameters():
        if not parameter.requires_grad:
            continue
        if ".q_lora_" in name or ".v_lora_" in name:
            lora_params.append(parameter)
        elif name.startswith("encoder.final_norm"):
            norm_params.append(parameter)
        elif name.startswith("head."):
            head_params.append(parameter)
        else:
            other_params.append(parameter)

    groups: list[dict[str, object]] = []
    summaries: list[ParameterGroupSummary] = []
    for group_name, lr, params in (
        ("lora", float(args.lora_lr), lora_params),
        ("final_norm", float(args.norm_lr), norm_params),
        ("prediction_head", float(args.head_lr), head_params),
        ("encoder", float(args.encoder_lr), other_params),
    ):
        if not params:
            continue
        parameter_count = sum(parameter.numel() for parameter in params)
        groups.append(
            {
                "params": params,
                "lr": lr,
                "weight_decay": float(args.weight_decay),
                "name": group_name,
            }
        )
        summaries.append({"name": group_name, "lr": lr, "parameter_count": parameter_count})

    return torch.optim.AdamW(groups), summaries


def format_metrics(prefix: str, metrics: dict[str, float]) -> str:
    parts = []
    for key, value in metrics.items():
        if "_task_" in key:
            continue
        if isinstance(value, float) and math.isnan(value):
            parts.append(f"{prefix}_{key}=nan")
        else:
            parts.append(f"{prefix}_{key}={value:.4f}")
    return " ".join(parts)


def is_better_metric(
    task_type: str, metrics: dict[str, float], best_metric: float, selection_metric: str | None = None
) -> tuple[bool, float]:
    if selection_metric is not None:
        monitor = metrics[selection_metric]
        if not math.isfinite(monitor):
            raise ValueError(f"Undefined selection metric: {selection_metric}")
        return (monitor > best_metric if task_type == "classification" else monitor < best_metric), monitor
    if task_type == "classification":
        monitor = metrics["roc_auc"]
        if math.isnan(monitor):
            monitor = -metrics["loss"]
        return monitor > best_metric, monitor
    monitor = metrics["rmse"]
    return monitor < best_metric, monitor


def train_one_seed(
    seed: int,
    args: argparse.Namespace,
    dataset: LabeledSmilesDataset,
    label_cols: list[str],
    split_indices: dict,
    metric_tasks: list[int] | None,
    device: torch.device,
    run_dir: Path,
) -> SeedRunResult:
    seed_everything(seed)
    checkpoint_path = run_dir / f"seed_{seed}.pt"
    metrics_path = run_dir / f"seed_{seed}.metrics.jsonl"
    if checkpoint_path.exists() or metrics_path.exists():
        raise FileExistsError(f"Fine-tuning outputs already exist for seed {seed}: {run_dir}")
    vocab = vocabulary()
    train_indices = split_indices["train"]
    valid_indices = split_indices["valid"]
    test_indices = split_indices["test"]
    generator = torch.Generator().manual_seed(seed)
    collator = partial(collate_labeled, dynamic_padding=args.dynamic_padding)
    train_loader = DataLoader(
        Subset(dataset, train_indices),
        batch_size=args.batch_size,
        shuffle=True,
        generator=generator,
        num_workers=args.num_workers,
        collate_fn=collator,
    )
    valid_loader = DataLoader(
        Subset(dataset, valid_indices),
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        collate_fn=collator,
    )
    test_loader = DataLoader(
        Subset(dataset, test_indices),
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        collate_fn=collator,
    )

    model, lora_layers = adapt_model(args.arm, args.mode, args.checkpoint, len(label_cols))
    model = model.to(device)
    optimizer, group_summaries = build_optimizer(model, args)
    trainable, total = trainable_parameter_summary(model)
    trainable_ratio = trainable / total if total else 0.0

    if args.task_type == "regression":
        label_mean_np, label_std_np = compute_regression_label_stats(
            dataset, train_indices, len(label_cols)
        )
    else:
        label_mean_np = np.zeros(len(label_cols), dtype=np.float32)
        label_std_np = np.ones(len(label_cols), dtype=np.float32)

    label_mean = torch.tensor(label_mean_np, dtype=torch.float32, device=device).view(1, -1)
    label_std = torch.tensor(label_std_np, dtype=torch.float32, device=device).view(1, -1)

    print(
        f"seed={seed} train={len(train_indices)} valid={len(valid_indices)} test={len(test_indices)} "
        f"lora_layers={lora_layers} trainable_params={trainable}/{total} "
        f"trainable_ratio={trainable_ratio:.6f}",
        flush=True,
    )
    for summary in group_summaries:
        print(
            f"optimizer_group={summary['name']} lr={summary['lr']} params={summary['parameter_count']}",
            flush=True,
        )

    best_metric = -float("inf") if args.task_type == "classification" else float("inf")
    best_state: dict[str, torch.Tensor] | None = None
    best_val_metrics: dict[str, float] = {}
    best_epoch = 0
    epochs_without_improvement = 0
    global_step = 0

    for epoch in range(1, args.epochs + 1):
        model.train()
        epoch_losses = []

        for batch in train_loader:
            global_step += 1
            labels = cast(torch.Tensor, batch["labels"]).to(device)
            mask = cast(torch.Tensor, batch["label_mask"]).to(device)
            if args.task_type == "regression":
                supervised_labels = normalize_labels(labels, label_mean, label_std)
            else:
                supervised_labels = labels

            logits = model(batch["input_ids"].to(device), batch["attention_mask"].to(device))
            loss = masked_loss(logits, supervised_labels, mask, args.task_type)

            optimizer.zero_grad(set_to_none=True)
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Non-finite fine-tuning loss at step {global_step}")
            loss.backward()
            if args.grad_clip > 0:
                nn.utils.clip_grad_norm_(
                    [parameter for parameter in model.parameters() if parameter.requires_grad],
                    args.grad_clip,
                    error_if_nonfinite=True,
                )
            optimizer.step()
            epoch_losses.append(float(loss.detach().cpu()))

        train_metrics = {"loss": float(np.mean(epoch_losses)) if epoch_losses else 0.0}
        val_metrics = evaluate(
            model=model,
            loader=valid_loader,
            device=device,
            task_type=args.task_type,
            label_mean=label_mean,
            label_std=label_std,
            metric_task_indices=metric_tasks,
        )

        improved, monitor = is_better_metric(
            args.task_type, val_metrics, best_metric, getattr(args, "selection_metric", None)
        )
        if improved:
            best_metric = monitor
            best_val_metrics = val_metrics
            best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
            best_epoch = epoch
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1

        with metrics_path.open("a", encoding="utf-8") as handle:
            handle.write(
                json.dumps(
                    {
                        "epoch": epoch,
                        "step": global_step,
                        "train": train_metrics,
                        "valid": finite_metrics(val_metrics),
                        "best_epoch": best_epoch,
                    },
                    allow_nan=False,
                )
                + "\n"
            )

        if epoch == 1 or epoch % args.log_every == 0 or epoch == args.epochs:
            print(
                f"seed={seed} epoch={epoch} step={global_step} "
                f"{format_metrics('train', train_metrics)} {format_metrics('valid', val_metrics)}",
                flush=True,
            )

        if args.patience <= 0:
            continue
        if epochs_without_improvement >= args.patience:
            print(
                f"seed={seed} early_stopping epoch={epoch} "
                f"patience={args.patience} best_monitor={best_metric:.6f}",
                flush=True,
            )
            break

    if best_state is None:
        raise RuntimeError("No valid checkpoint")
    model.load_state_dict(best_state)
    test_metrics = evaluate(
        model=model,
        loader=test_loader,
        device=device,
        task_type=args.task_type,
        label_mean=label_mean,
        label_std=label_std,
        metric_task_indices=metric_tasks,
        predictions_path=run_dir / f"seed_{seed}.predictions.npz",
    )

    torch.save(
        {
            "model_state_dict": best_state,
            "args": {**vars(args), "active_seed": seed},
            "pretrained_args": ARCH,
            "label_cols": label_cols,
            "vocab": vocab.to_dict(),
            "best_val_metrics": best_val_metrics,
            "best_epoch": best_epoch,
            "test_metrics": test_metrics,
            "label_mean": label_mean_np.tolist(),
            "label_std": label_std_np.tolist(),
            "split_indices": split_indices,
            "optimizer_groups": group_summaries,
        },
        checkpoint_path,
    )
    print(f"seed={seed} saved_checkpoint={checkpoint_path}", flush=True)
    print(f"seed={seed} {format_metrics('best_valid', best_val_metrics)}", flush=True)
    print(f"seed={seed} {format_metrics('test', test_metrics)}", flush=True)

    return {
        "seed": seed,
        "best_epoch": best_epoch,
        "checkpoint_path": str(checkpoint_path),
        "best_val_metrics": best_val_metrics,
        "test_metrics": test_metrics,
        "train_size": len(train_indices),
        "valid_size": len(valid_indices),
        "test_size": len(test_indices),
        "split_indices": split_indices,
    }


def finite_metrics(values):
    return {k: v if math.isfinite(v) else None for k, v in values.items()}


def adapt_model(arm, mode, checkpoint, tasks):
    if arm == "R" or mode not in ("lora", "full") or (arm == "G" and mode != "full"):
        raise ValueError("G is scratch-only; R is not a supervised model")
    encoder = get_encoder(arm, checkpoint)
    lora_layers = 0
    if mode == "lora":
        lora_layers = add_lora_to_attention_qv(encoder, r=64, alpha=16, num_lora_layers=0)
        freeze_for_lora_finetuning(encoder, train_final_norm=True)
    else:
        if arm != "G":
            # Match the archived rank-64 CPU initialization stream without installing adapters.
            probe = copy.deepcopy(encoder)
            add_lora_to_attention_qv(probe, r=64, alpha=16, num_lora_layers=0)
            del probe
        for name, param in encoder.named_parameters():
            param.requires_grad_(not name.startswith("projection."))
    return PropertyPredictionModel(encoder, 512, tasks, 256, 0.1), lora_layers


def fit(dataset, split, selected, labels, task, metric, arm, mode, checkpoint, seed, device, run_dir):
    from .indexed_corpus import sha256
    from .prepare import digest

    args = argparse.Namespace(
        arm=arm,
        mode=mode,
        checkpoint=str(checkpoint) if checkpoint else None,
        task_type=task,
        selection_metric=metric,
        batch_size=32,
        dynamic_padding=True,
        num_workers=0,
        lora_lr=1e-4,
        norm_lr=1e-4,
        encoder_lr=1e-4,
        head_lr=1e-3,
        weight_decay=1e-4,
        grad_clip=1.0,
        epochs=100,
        patience=20,
        log_every=10,
    )
    run_dir.mkdir(parents=True, exist_ok=False)
    config = {
        **vars(args),
        "seed": seed,
        "metric_tasks": selected,
        "labels": labels,
        "split_sha256": {k: digest(v) for k, v in split.items()},
        "input_sha256": sha256(checkpoint) if checkpoint else None,
    }
    atomic_json(run_dir / "config.json", config)
    result = train_one_seed(seed, args, dataset, labels, split, selected, torch.device(device), run_dir)
    summary = dict(
        seed=seed,
        model=arm,
        mode="scratch" if arm == "G" else mode,
        metric=metric,
        score=result["test_metrics"][metric],
        best_epoch=result["best_epoch"],
        checkpoint_sha256=sha256(result["checkpoint_path"]),
        validation=finite_metrics(result["best_val_metrics"]),
        test=finite_metrics(result["test_metrics"]),
    )
    atomic_json(run_dir / "result.json", summary)
    return summary


def main():
    from .budgets import PERCENTAGES
    from .prepare import CURVES, DATASETS, prepared

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("arm", choices=(*ARMS, "G"))
    p.add_argument("dataset", choices=DATASETS)
    p.add_argument("--mode", choices=["full", "lora"], required=True)
    p.add_argument("--seed", type=int, choices=SEEDS, required=True)
    p.add_argument("--percent", type=int, choices=PERCENTAGES, default=100)
    p.add_argument("--data", required=True, type=Path)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--checkpoint", type=Path)
    p.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    args = p.parse_args()
    if (args.arm == "G" and (args.mode != "full" or args.checkpoint)) or (
        args.arm != "G" and not args.checkpoint
    ):
        p.error("G requires full with no checkpoint; pretrained arms require --checkpoint")
    if args.percent != 100 and args.dataset not in CURVES:
        p.error("This cohort was not part of the learning curves")
    spec = DATASETS[args.dataset]
    dataset, split, selected = prepared(args.data, args.dataset, args.seed, args.percent)
    folder = args.output / args.dataset / str(args.percent) / f"{args.arm}-{args.mode}" / str(args.seed)
    fit(
        dataset,
        split,
        selected,
        spec["labels"],
        spec["task"],
        spec["metric"],
        args.arm,
        args.mode,
        args.checkpoint,
        args.seed,
        args.device,
        folder,
    )


if __name__ == "__main__":
    main()
