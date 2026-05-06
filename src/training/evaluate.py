"""Evaluate a trained checkpoint on the test split.

Computes accuracy, macro-F1, per-class precision/recall/F1, and saves a
confusion matrix plot.

Usage:
    python -m src.training.evaluate --checkpoint checkpoints/plant_disease_best.pt
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import torch
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)
from torch.utils.data import DataLoader
from tqdm import tqdm

from src.data.dataset import stratified_splits
from src.data.transforms import build_eval_transform, build_train_transform


def _build_model_from_cfg(cfg: dict, num_classes: int):
    name = cfg["model"]["name"]
    if name == "cnn_scratch":
        from src.models.cnn_scratch import build_model

        return build_model(num_classes=num_classes)
    if name == "transfer":
        from src.models.transfer import build_model

        return build_model(
            num_classes=num_classes,
            pretrained=False,
            freeze_backbone=False,
        )
    raise ValueError(f"Unsupported model: {name!r}")


@torch.no_grad()
def predict(model, loader, device) -> tuple[np.ndarray, np.ndarray]:
    model.eval()
    preds, targets = [], []
    for x, y in tqdm(loader, desc="evaluate", leave=False):
        x = x.to(device, non_blocking=True)
        logits = model(x)
        preds.append(logits.argmax(dim=1).cpu().numpy())
        targets.append(y.numpy())
    return np.concatenate(preds), np.concatenate(targets)


def plot_confusion_matrix(cm: np.ndarray, classes: list[str], out: Path) -> None:
    n = len(classes)
    fig_w = max(8, int(n * 0.35))
    fig, ax = plt.subplots(figsize=(fig_w, fig_w))
    sns.heatmap(
        cm,
        annot=False,
        fmt="d",
        cmap="Blues",
        xticklabels=classes,
        yticklabels=classes,
        cbar=True,
        ax=ax,
    )
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title("Confusion matrix (test set)")
    plt.setp(ax.get_xticklabels(), rotation=90, fontsize=7)
    plt.setp(ax.get_yticklabels(), rotation=0, fontsize=7)
    plt.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)


def evaluate(checkpoint_path: Path, out_dir: Path) -> dict:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
    cfg = ckpt["config"]
    classes: list[str] = ckpt["classes"]

    image_size = cfg["data"]["image_size"]
    _, _, test_ds = stratified_splits(
        cfg["data"]["root"],
        val_size=cfg["data"]["val_size"],
        test_size=cfg["data"]["test_size"],
        seed=cfg.get("seed", 42),
        train_transform=build_train_transform(image_size),
        eval_transform=build_eval_transform(image_size),
    )
    test_loader = DataLoader(
        test_ds,
        batch_size=cfg["data"]["batch_size"],
        shuffle=False,
        num_workers=cfg["data"]["num_workers"],
        pin_memory=device.type == "cuda",
    )

    model = _build_model_from_cfg(cfg, num_classes=len(classes)).to(device)
    model.load_state_dict(ckpt["model_state"])

    preds, targets = predict(model, test_loader, device)

    acc = float(accuracy_score(targets, preds))
    macro_f1 = float(f1_score(targets, preds, average="macro", zero_division=0))
    report = classification_report(
        targets, preds, target_names=classes, zero_division=0, output_dict=True
    )
    cm = confusion_matrix(targets, preds, labels=list(range(len(classes))))

    out_dir.mkdir(parents=True, exist_ok=True)
    plot_confusion_matrix(cm, classes, out_dir / "confusion_matrix.png")

    summary = {
        "accuracy": acc,
        "macro_f1": macro_f1,
        "per_class": report,
        "checkpoint": str(checkpoint_path),
    }
    with (out_dir / "test_metrics.json").open("w") as f:
        json.dump(summary, f, indent=2)

    print(f"Accuracy : {acc:.4f}")
    print(f"Macro F1 : {macro_f1:.4f}")
    print(classification_report(targets, preds, target_names=classes, zero_division=0))
    print(f"Saved metrics + confusion matrix to {out_dir}")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=Path("runs/eval"))
    args = parser.parse_args()
    evaluate(args.checkpoint, args.out)


if __name__ == "__main__":
    main()
