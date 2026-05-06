"""Generic training loop driven by a YAML config.

Usage:
    python -m src.training.train --config configs/default.yaml
"""

from __future__ import annotations

import argparse
import json
import math
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml
from torch import nn
from torch.utils.data import DataLoader
from tqdm import tqdm

from src.data.dataset import stratified_splits
from src.data.transforms import build_eval_transform, build_train_transform
from src.utils.seed import set_seed


@dataclass
class EpochStats:
    epoch: int
    train_loss: float
    train_acc: float
    val_loss: float
    val_acc: float
    lr: float
    seconds: float


@dataclass
class History:
    epochs: list[EpochStats] = field(default_factory=list)

    def append(self, s: EpochStats) -> None:
        self.epochs.append(s)

    def to_list(self) -> list[dict[str, Any]]:
        return [asdict(e) for e in self.epochs]


def _build_model(cfg: dict, num_classes: int) -> nn.Module:
    name = cfg["model"]["name"]
    if name == "cnn_scratch":
        from src.models.cnn_scratch import build_model

        return build_model(num_classes=num_classes)
    if name == "transfer":
        from src.models.transfer import build_model

        return build_model(
            num_classes=num_classes,
            pretrained=cfg["model"].get("pretrained", True),
            freeze_backbone=cfg["model"].get("freeze_backbone", True),
        )
    raise ValueError(f"Unsupported model name: {name!r} (use 'cnn_scratch' or 'transfer')")


def _class_weights(labels: np.ndarray, num_classes: int, device: torch.device) -> torch.Tensor:
    counts = np.bincount(labels, minlength=num_classes).astype(np.float64)
    counts[counts == 0] = 1.0
    weights = counts.sum() / (len(counts) * counts)
    return torch.tensor(weights, dtype=torch.float32, device=device)


def _run_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    optimizer: torch.optim.Optimizer | None = None,
    desc: str = "",
) -> tuple[float, float]:
    train_mode = optimizer is not None
    model.train(train_mode)

    total_loss = 0.0
    total_correct = 0
    total_samples = 0

    iterator = tqdm(loader, desc=desc, leave=False)
    with torch.set_grad_enabled(train_mode):
        for x, y in iterator:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            logits = model(x)
            loss = criterion(logits, y)

            if train_mode:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

            total_loss += loss.item() * x.size(0)
            total_correct += (logits.argmax(dim=1) == y).sum().item()
            total_samples += x.size(0)
            iterator.set_postfix(loss=total_loss / total_samples, acc=total_correct / total_samples)

    return total_loss / total_samples, total_correct / total_samples


def train(cfg: dict) -> History:
    set_seed(cfg.get("seed", 42))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[train] device={device}")

    image_size = cfg["data"]["image_size"]
    train_ds, val_ds, _ = stratified_splits(
        cfg["data"]["root"],
        val_size=cfg["data"]["val_size"],
        test_size=cfg["data"]["test_size"],
        seed=cfg.get("seed", 42),
        train_transform=build_train_transform(image_size),
        eval_transform=build_eval_transform(image_size),
    )
    num_classes = len(train_ds.classes)
    cfg["model"]["num_classes"] = num_classes

    train_loader = DataLoader(
        train_ds,
        batch_size=cfg["data"]["batch_size"],
        shuffle=True,
        num_workers=cfg["data"]["num_workers"],
        pin_memory=device.type == "cuda",
        drop_last=True,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=cfg["data"]["batch_size"],
        shuffle=False,
        num_workers=cfg["data"]["num_workers"],
        pin_memory=device.type == "cuda",
    )

    model = _build_model(cfg, num_classes).to(device)
    n_trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"[train] model={cfg['model']['name']}  classes={num_classes}  trainable_params={n_trainable:,}")

    if cfg["data"].get("use_class_weights", True):
        weights = _class_weights(train_ds.labels, num_classes, device)
        criterion = nn.CrossEntropyLoss(weight=weights)
    else:
        criterion = nn.CrossEntropyLoss()

    trainable = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(
        trainable,
        lr=cfg["training"]["lr"],
        weight_decay=cfg["training"]["weight_decay"],
    )

    epochs = cfg["training"]["epochs"]
    warmup = cfg["training"].get("warmup_epochs", 0)

    def lr_lambda(epoch: int) -> float:
        if epoch < warmup:
            return float(epoch + 1) / max(1, warmup)
        progress = (epoch - warmup) / max(1, epochs - warmup)
        return 0.5 * (1.0 + math.cos(math.pi * progress))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    ckpt_dir = Path(cfg["training"]["checkpoint_dir"])
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    best_path = ckpt_dir / f"{cfg['logging']['experiment_name']}_best.pt"
    log_path = Path(cfg["logging"]["out_dir"]) / cfg["logging"]["experiment_name"]
    log_path.mkdir(parents=True, exist_ok=True)

    history = History()
    best_val_acc = -1.0
    epochs_no_improve = 0
    patience = cfg["training"]["early_stopping_patience"]

    for epoch in range(1, epochs + 1):
        t0 = time.time()
        tr_loss, tr_acc = _run_epoch(model, train_loader, criterion, device, optimizer, desc=f"train e{epoch}")
        va_loss, va_acc = _run_epoch(model, val_loader, criterion, device, None, desc=f"val   e{epoch}")
        scheduler.step()

        stats = EpochStats(
            epoch=epoch,
            train_loss=tr_loss,
            train_acc=tr_acc,
            val_loss=va_loss,
            val_acc=va_acc,
            lr=optimizer.param_groups[0]["lr"],
            seconds=time.time() - t0,
        )
        history.append(stats)
        print(
            f"[epoch {epoch:3d}/{epochs}] "
            f"train loss={tr_loss:.4f} acc={tr_acc:.4f} | "
            f"val loss={va_loss:.4f} acc={va_acc:.4f} | "
            f"lr={stats.lr:.5f} | {stats.seconds:.1f}s"
        )

        if va_acc > best_val_acc:
            best_val_acc = va_acc
            epochs_no_improve = 0
            torch.save(
                {
                    "model_state": model.state_dict(),
                    "classes": train_ds.classes,
                    "config": cfg,
                    "epoch": epoch,
                    "val_acc": va_acc,
                },
                best_path,
            )
            print(f"  -> new best val_acc={va_acc:.4f}, checkpoint saved to {best_path}")
        else:
            epochs_no_improve += 1
            if epochs_no_improve >= patience:
                print(f"[train] early stopping after {patience} epochs without improvement")
                break

    with (log_path / "history.json").open("w") as f:
        json.dump(history.to_list(), f, indent=2)
    print(f"[train] best val_acc={best_val_acc:.4f} | history -> {log_path / 'history.json'}")
    return history


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=Path("configs/default.yaml"))
    args = parser.parse_args()
    with args.config.open() as f:
        cfg = yaml.safe_load(f)
    train(cfg)


if __name__ == "__main__":
    main()
