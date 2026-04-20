"""
Evaluate a trained TEP model on the held-out test set.

Usage:
    python -m src.evaluation.evaluate --checkpoint checkpoints/bilstm_20260101_120000/best.pt

Produces in results/<run_name>/:
    metrics.json              — overall and per-class metrics
    confusion_matrix.png      — raw counts and normalized
    per_fault_f1.png          — bar chart of F1 per fault
    training_curves.png       — loss & accuracy curves (if history.json exists)
    predictions.csv           — per-window y_true, y_pred, probabilities
    classification_report.txt — sklearn-style text report
"""
from __future__ import annotations

import argparse
import json
import pickle
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # headless — must be set before pyplot
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import torch
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
)
from torch.utils.data import DataLoader

from src.data import TEPWindowDataset, fault_name
from src.models import build_model


# ---------------------------------------------------------------------------
def load_checkpoint(path: Path, device: torch.device):
    """Load checkpoint, scaler, and rebuild the model ready for inference."""
    ckpt = torch.load(path, map_location=device, weights_only=False)
    scaler_path = path.parent / "scaler.pkl"
    with open(scaler_path, "rb") as f:
        scaler = pickle.load(f)

    cfg = ckpt["config"]
    model = build_model(
        cfg["model"]["type"],
        n_features=cfg["preprocessing"]["n_features"],
        n_classes=ckpt["n_classes"],
        hidden_size=cfg["model"]["hidden_size"],
        num_layers=cfg["model"]["num_layers"],
        dropout=cfg["model"]["dropout"],
    ).to(device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()
    return model, scaler, ckpt, cfg


# ---------------------------------------------------------------------------
@torch.no_grad()
def predict_all(model, loader, device):
    """Return arrays of (y_true, y_pred, y_prob)."""
    y_true, y_pred, y_prob = [], [], []
    for x, y in loader:
        x = x.to(device)
        logits = model(x)
        probs = torch.softmax(logits, dim=1).cpu().numpy()
        preds = probs.argmax(axis=1)
        y_true.append(y.numpy())
        y_pred.append(preds)
        y_prob.append(probs)
    return np.concatenate(y_true), np.concatenate(y_pred), np.concatenate(y_prob)


# ---------------------------------------------------------------------------
def plot_confusion_matrix(cm: np.ndarray, class_to_fault: dict, out_path: Path) -> None:
    """Two heatmaps side by side: raw counts and row-normalized."""
    labels = [f"F{class_to_fault[i]}" for i in range(len(class_to_fault))]

    # Row-normalize (guard against empty rows from absent classes)
    row_sums = cm.sum(axis=1, keepdims=True)
    cm_norm = np.divide(cm, row_sums, where=row_sums != 0)

    fig, axes = plt.subplots(1, 2, figsize=(24, 10))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=labels, yticklabels=labels,
                cbar_kws={"label": "count"}, ax=axes[0])
    axes[0].set_title("Confusion matrix (counts)")
    axes[0].set_xlabel("Predicted"); axes[0].set_ylabel("True")

    sns.heatmap(cm_norm, annot=True, fmt=".2f", cmap="Blues", vmin=0, vmax=1,
                xticklabels=labels, yticklabels=labels,
                cbar_kws={"label": "proportion"}, ax=axes[1])
    axes[1].set_title("Confusion matrix (row-normalized recall)")
    axes[1].set_xlabel("Predicted"); axes[1].set_ylabel("True")

    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close()


def plot_per_fault_f1(y_true, y_pred, class_to_fault: dict, out_path: Path) -> None:
    prec, rec, f1, support = precision_recall_fscore_support(
        y_true, y_pred, labels=list(range(len(class_to_fault))), zero_division=0
    )
    fault_labels = [class_to_fault[i] for i in range(len(class_to_fault))]
    df = pd.DataFrame({"fault": fault_labels, "precision": prec, "recall": rec,
                       "f1": f1, "support": support}).sort_values("fault")

    fig, ax = plt.subplots(figsize=(14, 6))
    x = np.arange(len(df))
    w = 0.27
    ax.bar(x - w, df["precision"], w, label="Precision")
    ax.bar(x,     df["recall"],    w, label="Recall")
    ax.bar(x + w, df["f1"],        w, label="F1")
    ax.set_xticks(x)
    ax.set_xticklabels([f"F{f}" for f in df["fault"]], rotation=45)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Score")
    ax.set_title("Per-fault performance")
    ax.legend()
    ax.grid(True, alpha=0.3, axis="y")
    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close()


def plot_training_curves(history_path: Path, out_path: Path) -> None:
    if not history_path.exists():
        return
    with open(history_path) as f:
        h = json.load(f)

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    epochs = range(1, len(h["train_loss"]) + 1)
    axes[0].plot(epochs, h["train_loss"], label="train")
    axes[0].plot(epochs, h["val_loss"],   label="val")
    axes[0].set_xlabel("Epoch"); axes[0].set_ylabel("Loss")
    axes[0].set_title("Loss"); axes[0].legend(); axes[0].grid(True, alpha=0.3)

    axes[1].plot(epochs, h["train_acc"], label="train")
    axes[1].plot(epochs, h["val_acc"],   label="val")
    axes[1].set_xlabel("Epoch"); axes[1].set_ylabel("Accuracy")
    axes[1].set_title("Accuracy"); axes[1].legend(); axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close()


# ---------------------------------------------------------------------------
def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate a TEP fault-detection model")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--results-dir", type=Path, default=None,
                        help="Defaults to results/<run_name>")
    parser.add_argument("--batch-size", type=int, default=256)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    print(f"Loading checkpoint: {args.checkpoint}")
    model, scaler, ckpt, cfg = load_checkpoint(args.checkpoint, device)

    run_name = args.checkpoint.parent.name
    results_dir = args.results_dir or Path(cfg["paths"]["results"]) / run_name
    results_dir.mkdir(parents=True, exist_ok=True)

    # --- Build test dataset with SAME scaler and fault list ---------------
    processed = Path(cfg["data"]["processed_dir"])
    test_paths = [
        processed / "TEP_FaultFree_Testing.parquet",
        processed / "TEP_Faulty_Testing.parquet",
    ]
    for p in test_paths:
        if not p.exists():
            print(f"Missing {p}", file=sys.stderr)
            return 1

    print("Loading test data...")
    test_ds = TEPWindowDataset(
        parquet_paths=test_paths,
        window_size=cfg["preprocessing"]["window_size"],
        stride=cfg["preprocessing"]["stride"],
        split="test",
        scaler=scaler,
        included_faults=cfg["preprocessing"].get("included_faults"),
        max_samples_per_class=None,  # use all test windows
        seed=cfg["training"]["seed"],
    )
    # Align class mapping with the training run so class IDs correspond 1:1
    test_ds.fault_to_class = ckpt["fault_to_class"]
    test_ds.class_to_fault = ckpt["class_to_fault"]
    test_ds.n_classes = ckpt["n_classes"]

    print(f"Test windows: {len(test_ds):,}")
    loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False, num_workers=0)

    # --- Predict ----------------------------------------------------------
    print("Predicting...")
    y_true, y_pred, y_prob = predict_all(model, loader, device)

    # --- Metrics ----------------------------------------------------------
    overall = {
        "accuracy": float((y_true == y_pred).mean()),
        "macro_f1":    float(f1_score(y_true, y_pred, average="macro",    zero_division=0)),
        "weighted_f1": float(f1_score(y_true, y_pred, average="weighted", zero_division=0)),
        "n_test_windows": int(len(y_true)),
    }

    labels = list(range(ckpt["n_classes"]))
    target_names = [fault_name(ckpt["class_to_fault"][i], short=True) for i in labels]
    report = classification_report(y_true, y_pred, labels=labels,
                                   target_names=target_names, zero_division=0, digits=4)

    print("\n" + "=" * 70)
    print(f"Accuracy   : {overall['accuracy']:.4f}")
    print(f"Macro F1   : {overall['macro_f1']:.4f}")
    print(f"Weighted F1: {overall['weighted_f1']:.4f}")
    print("=" * 70)
    print(report)

    # --- Save outputs -----------------------------------------------------
    with open(results_dir / "metrics.json", "w") as f:
        json.dump(overall, f, indent=2)
    with open(results_dir / "classification_report.txt", "w") as f:
        f.write(report)

    cm = confusion_matrix(y_true, y_pred, labels=labels)
    plot_confusion_matrix(cm, ckpt["class_to_fault"], results_dir / "confusion_matrix.png")
    plot_per_fault_f1(y_true, y_pred, ckpt["class_to_fault"], results_dir / "per_fault_f1.png")
    plot_training_curves(Path(cfg["paths"]["logs"]) / run_name / "history.json",
                         results_dir / "training_curves.png")

    # Per-window predictions (top probability only — full array is big)
    df = pd.DataFrame({
        "y_true_class": y_true,
        "y_pred_class": y_pred,
        "y_true_fault": [ckpt["class_to_fault"][c] for c in y_true],
        "y_pred_fault": [ckpt["class_to_fault"][c] for c in y_pred],
        "confidence":   y_prob.max(axis=1),
        "correct":      (y_true == y_pred).astype(int),
    })
    df.to_csv(results_dir / "predictions.csv", index=False)

    print(f"\nArtifacts saved to {results_dir.resolve()}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
