"""Logistic-regression baseline on flattened 32x32 grayscale images.

Run as a script:
    python -m src.models.baseline --data-root data/raw --out checkpoints/baseline.joblib
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Iterable

import numpy as np
from PIL import Image
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from tqdm import tqdm

from src.data.dataset import PlantVillageDataset, stratified_splits

IMAGE_SIZE = 32


def _flatten(samples: Iterable, size: int = IMAGE_SIZE) -> np.ndarray:
    out = []
    for s in tqdm(samples, desc="flatten", leave=False):
        img = Image.open(s.path).convert("L").resize((size, size))
        out.append(np.asarray(img, dtype=np.float32).reshape(-1) / 255.0)
    return np.stack(out, axis=0)


def build_baseline(max_iter: int = 1000, C: float = 1.0) -> Pipeline:
    return Pipeline(
        [
            ("scaler", StandardScaler(with_mean=True, with_std=True)),
            (
                "clf",
                LogisticRegression(
                    max_iter=max_iter,
                    C=C,
                    multi_class="multinomial",
                    n_jobs=-1,
                    solver="lbfgs",
                    class_weight="balanced",
                ),
            ),
        ]
    )


def featurize_dataset(ds: PlantVillageDataset) -> tuple[np.ndarray, np.ndarray]:
    return _flatten(ds.samples), ds.labels


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=Path, default=Path("data/raw"))
    parser.add_argument("--out", type=Path, default=Path("checkpoints/baseline.joblib"))
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    train_ds, val_ds, test_ds = stratified_splits(args.data_root, seed=args.seed)
    print(f"Train: {len(train_ds)}  Val: {len(val_ds)}  Test: {len(test_ds)}")

    X_train, y_train = featurize_dataset(train_ds)
    X_val, y_val = featurize_dataset(val_ds)
    X_test, y_test = featurize_dataset(test_ds)

    model = build_baseline()
    print("Fitting logistic regression...")
    model.fit(X_train, y_train)

    for name, X, y in [("val", X_val, y_val), ("test", X_test, y_test)]:
        pred = model.predict(X)
        print(f"[{name}] accuracy = {accuracy_score(y, pred):.4f}")
        if name == "test":
            print(classification_report(y, pred, target_names=train_ds.classes, zero_division=0))

    args.out.parent.mkdir(parents=True, exist_ok=True)
    import joblib

    joblib.dump({"model": model, "classes": train_ds.classes}, args.out)
    print(f"Saved baseline to {args.out}")


if __name__ == "__main__":
    main()
