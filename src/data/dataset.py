"""PyTorch Dataset for PlantVillage with stratified train/val/test splits."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Optional, Sequence

import numpy as np
from PIL import Image
from sklearn.model_selection import train_test_split
from torch.utils.data import Dataset

IMAGE_EXTS = {".jpg", ".jpeg", ".png"}


@dataclass
class Sample:
    path: Path
    label: int


class PlantVillageDataset(Dataset):
    """Image-folder dataset where each subdirectory of ``root`` is a class."""

    def __init__(
        self,
        root: str | Path,
        samples: Optional[Sequence[Sample]] = None,
        classes: Optional[Sequence[str]] = None,
        transform: Optional[Callable] = None,
    ) -> None:
        self.root = Path(root)
        self.transform = transform

        if samples is None or classes is None:
            self.classes, self.samples = self._scan(self.root)
        else:
            self.classes = list(classes)
            self.samples = list(samples)

        self.class_to_idx = {c: i for i, c in enumerate(self.classes)}

    @staticmethod
    def _scan(root: Path) -> tuple[list[str], list[Sample]]:
        if not root.exists():
            raise FileNotFoundError(
                f"Dataset root not found: {root}. Did you run src/data/download.py?"
            )
        classes = sorted(p.name for p in root.iterdir() if p.is_dir())
        if not classes:
            raise RuntimeError(f"No class subdirectories found under {root}")
        samples: list[Sample] = []
        for label_idx, cls in enumerate(classes):
            for p in (root / cls).iterdir():
                if p.is_file() and p.suffix.lower() in IMAGE_EXTS:
                    samples.append(Sample(p, label_idx))
        return classes, samples

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int):
        s = self.samples[idx]
        img = Image.open(s.path).convert("RGB")
        if self.transform is not None:
            img = self.transform(img)
        return img, s.label

    @property
    def labels(self) -> np.ndarray:
        return np.array([s.label for s in self.samples], dtype=np.int64)

    def class_counts(self) -> np.ndarray:
        counts = np.zeros(len(self.classes), dtype=np.int64)
        for s in self.samples:
            counts[s.label] += 1
        return counts


def stratified_splits(
    root: str | Path,
    val_size: float = 0.15,
    test_size: float = 0.15,
    seed: int = 42,
    train_transform: Optional[Callable] = None,
    eval_transform: Optional[Callable] = None,
) -> tuple[PlantVillageDataset, PlantVillageDataset, PlantVillageDataset]:
    """Split the dataset into stratified train/val/test partitions.

    Returns three ``PlantVillageDataset`` instances sharing the same class list.
    """
    full = PlantVillageDataset(root)
    indices = np.arange(len(full))
    labels = full.labels

    train_idx, temp_idx, _, temp_labels = train_test_split(
        indices,
        labels,
        test_size=val_size + test_size,
        stratify=labels,
        random_state=seed,
    )
    rel_test = test_size / (val_size + test_size)
    val_idx, test_idx = train_test_split(
        temp_idx,
        test_size=rel_test,
        stratify=temp_labels,
        random_state=seed,
    )

    def subset(idx: np.ndarray, transform: Optional[Callable]) -> PlantVillageDataset:
        return PlantVillageDataset(
            root=full.root,
            samples=[full.samples[i] for i in idx],
            classes=full.classes,
            transform=transform,
        )

    return (
        subset(train_idx, train_transform),
        subset(val_idx, eval_transform),
        subset(test_idx, eval_transform),
    )
