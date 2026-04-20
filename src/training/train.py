"""
Training entry point for TEP fault detection.

Usage:
    python -m src.training.train                       # uses configs/config.yaml
    python -m src.training.train --config my_cfg.yaml
    python -m src.training.train --model gru --epochs 20

Outputs:
    checkpoints/<run_name>/best.pt     — best model weights + scaler + metadata
    checkpoints/<run_name>/last.pt     — last-epoch weights (for resuming)
    logs/<run_name>/train.log          — plain-text training log
    logs/<run_name>/history.json       — per-epoch metrics for plotting
"""
from __future__ import annotations

import argparse
import json
import logging
import pickle
import random
import sys
import time
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch
import torch.nn as nn
import yaml
from torch.optim import Adam
from torch.optim.lr_scheduler import ReduceLROnPlateau
from torch.utils.data import DataLoader, Subset

from src.data import TEPWindowDataset
from src.models import build_model, count_parameters


# ---------------------------------------------------------------------------
# Utilities
# ---------------------------------------------------------------------------
def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def resolve_device(requested: str) -> torch.device:
    if requested == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(requested)


def setup_logger(log_file: Path) -> logging.Logger:
    log_file.parent.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger("tep-train")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    fmt = logging.Formatter("%(asctime)s  %(levelname)-7s  %(message)s",
                            datefmt="%Y-%m-%d %H:%M:%S")
    fh = logging.FileHandler(log_file)
    fh.setFormatter(fmt)
    sh = logging.StreamHandler(sys.stdout)
    sh.setFormatter(fmt)
    logger.addHandler(fh)
    logger.addHandler(sh)
    return logger


# ---------------------------------------------------------------------------
# History tracking
# ---------------------------------------------------------------------------
@dataclass
class History:
    train_loss: List[float] = field(default_factory=list)
    train_acc:  List[float] = field(default_factory=list)
    val_loss:   List[float] = field(default_factory=list)
    val_acc:    List[float] = field(default_factory=list)
    lr:         List[float] = field(default_factory=list)

    def to_dict(self) -> Dict:
        return self.__dict__


# ---------------------------------------------------------------------------
# Train / eval steps
# ---------------------------------------------------------------------------
def run_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    optimizer=None,
    grad_clip: float = 0.0,
) -> tuple[float, float]:
    """One pass over the loader. Training if optimizer is given, else eval."""
    is_train = optimizer is not None
    model.train(is_train)

    total_loss = 0.0
    total_correct = 0
    total_seen = 0

    ctx = torch.enable_grad() if is_train else torch.no_grad()
    with ctx:
        for x, y in loader:
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)

            logits = model(x)
            loss = criterion(logits, y)

            if is_train:
                optimizer.zero_grad()
                loss.backward()
                if grad_clip > 0:
                    nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
                optimizer.step()

            total_loss += loss.item() * x.size(0)
            total_correct += (logits.argmax(dim=1) == y).sum().item()
            total_seen += x.size(0)

    return total_loss / total_seen, total_correct / total_seen


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main() -> int:
    parser = argparse.ArgumentParser(description="Train a TEP fault-detection model")
    parser.add_argument("--config", type=Path, default=Path("configs/config.yaml"))
    parser.add_argument("--model", choices=["lstm", "gru", "bilstm"],
                        help="Override model type from config")
    parser.add_argument("--epochs", type=int, help="Override epochs from config")
    parser.add_argument("--run-name", type=str, default=None,
                        help="Checkpoint directory name (default: model + timestamp)")
    args = parser.parse_args()

    # --- Config -----------------------------------------------------------
    with open(args.config) as f:
        cfg = yaml.safe_load(f)
    if args.model:
        cfg["model"]["type"] = args.model
    if args.epochs:
        cfg["training"]["epochs"] = args.epochs

    set_seed(cfg["training"]["seed"])
    device = resolve_device(cfg["training"]["device"])

    run_name = args.run_name or f"{cfg['model']['type']}_{datetime.now():%Y%m%d_%H%M%S}"
    ckpt_dir = Path(cfg["paths"]["checkpoints"]) / run_name
    log_dir = Path(cfg["paths"]["logs"]) / run_name
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    log_dir.mkdir(parents=True, exist_ok=True)

    logger = setup_logger(log_dir / "train.log")
    logger.info(f"Run: {run_name}")
    logger.info(f"Device: {device}")
    logger.info(f"Config:\n{yaml.dump(cfg, sort_keys=False)}")

    # --- Dataset ----------------------------------------------------------
    processed = Path(cfg["data"]["processed_dir"])
    train_paths = [
        processed / "TEP_FaultFree_Training.parquet",
        processed / "TEP_Faulty_Training.parquet",
    ]
    for p in train_paths:
        if not p.exists():
            logger.error(f"Missing {p}. Run `python -m src.data.download` "
                         f"then `python -m src.data.convert`.")
            return 1

    logger.info("Loading training data...")
    full_ds = TEPWindowDataset(
        parquet_paths=train_paths,
        window_size=cfg["preprocessing"]["window_size"],
        stride=cfg["preprocessing"]["stride"],
        split="train",
        scaler_kind=cfg["preprocessing"]["scaler"],
        included_faults=cfg["preprocessing"].get("included_faults"),
        max_samples_per_class=cfg["training"].get("max_samples_per_class"),
        seed=cfg["training"]["seed"],
    )
    logger.info(f"Loaded {len(full_ds):,} windows, {full_ds.n_classes} classes")
    logger.info(f"Class distribution: {full_ds.class_distribution()}")

    # Train/val split (stratified by class)
    val_frac = cfg["training"]["val_split"]
    labels = np.array([w.label for w in full_ds.windows])
    rng = np.random.default_rng(cfg["training"]["seed"])
    train_idx: list[int] = []
    val_idx:   list[int] = []
    for lbl in np.unique(labels):
        class_idx = np.where(labels == lbl)[0]
        rng.shuffle(class_idx)
        n_val = max(1, int(len(class_idx) * val_frac))
        val_idx.extend(class_idx[:n_val].tolist())
        train_idx.extend(class_idx[n_val:].tolist())
    logger.info(f"Split: train={len(train_idx):,}  val={len(val_idx):,}")

    train_loader = DataLoader(Subset(full_ds, train_idx),
                              batch_size=cfg["training"]["batch_size"],
                              shuffle=True, num_workers=2, pin_memory=(device.type == "cuda"))
    val_loader   = DataLoader(Subset(full_ds, val_idx),
                              batch_size=cfg["training"]["batch_size"],
                              shuffle=False, num_workers=2, pin_memory=(device.type == "cuda"))

    # --- Model ------------------------------------------------------------
    model = build_model(
        cfg["model"]["type"],
        n_features=cfg["preprocessing"]["n_features"],
        n_classes=full_ds.n_classes,
        hidden_size=cfg["model"]["hidden_size"],
        num_layers=cfg["model"]["num_layers"],
        dropout=cfg["model"]["dropout"],
    ).to(device)
    logger.info(f"Model: {cfg['model']['type']}  params={count_parameters(model):,}")

    criterion = nn.CrossEntropyLoss()
    optimizer = Adam(model.parameters(),
                     lr=cfg["training"]["learning_rate"],
                     weight_decay=cfg["training"]["weight_decay"])
    scheduler = ReduceLROnPlateau(
        optimizer, mode="min",
        factor=cfg["training"]["lr_scheduler"]["factor"],
        patience=cfg["training"]["lr_scheduler"]["patience"],
    )

    # --- Training loop ----------------------------------------------------
    history = History()
    best_val_loss = float("inf")
    epochs_since_improve = 0
    patience = cfg["training"]["patience"]
    epochs = cfg["training"]["epochs"]
    grad_clip = cfg["training"]["gradient_clip"]

    logger.info("Starting training")
    for epoch in range(1, epochs + 1):
        t0 = time.time()
        tr_loss, tr_acc = run_epoch(model, train_loader, criterion, device, optimizer, grad_clip)
        va_loss, va_acc = run_epoch(model, val_loader,   criterion, device)
        scheduler.step(va_loss)
        current_lr = optimizer.param_groups[0]["lr"]

        history.train_loss.append(tr_loss); history.train_acc.append(tr_acc)
        history.val_loss.append(va_loss);   history.val_acc.append(va_acc)
        history.lr.append(current_lr)

        improved = va_loss < best_val_loss
        tag = "  *" if improved else ""
        logger.info(
            f"Epoch {epoch:3d}/{epochs} | "
            f"train loss {tr_loss:.4f} acc {tr_acc:.4f} | "
            f"val loss {va_loss:.4f} acc {va_acc:.4f} | "
            f"lr {current_lr:.2e} | {time.time() - t0:.1f}s{tag}"
        )

        # Save checkpoints
        ckpt = {
            "epoch": epoch,
            "model_state": model.state_dict(),
            "optimizer_state": optimizer.state_dict(),
            "config": cfg,
            "fault_to_class": full_ds.fault_to_class,
            "class_to_fault": full_ds.class_to_fault,
            "n_classes": full_ds.n_classes,
            "sensor_cols": full_ds.sensor_cols,
            "val_loss": va_loss,
            "val_acc": va_acc,
        }
        torch.save(ckpt, ckpt_dir / "last.pt")
        if improved:
            torch.save(ckpt, ckpt_dir / "best.pt")
            best_val_loss = va_loss
            epochs_since_improve = 0
        else:
            epochs_since_improve += 1
            if epochs_since_improve >= patience:
                logger.info(f"Early stopping: no improvement in {patience} epochs")
                break

    # Scaler is persisted separately (not a torch tensor)
    with open(ckpt_dir / "scaler.pkl", "wb") as f:
        pickle.dump(full_ds.scaler, f)

    with open(log_dir / "history.json", "w") as f:
        json.dump(history.to_dict(), f, indent=2)

    logger.info(f"Done. Best val_loss={best_val_loss:.4f}")
    logger.info(f"Checkpoints: {ckpt_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
