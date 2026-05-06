"""Smoke tests for the dataset module.

These tests build a tiny synthetic image folder so they do not require the real
PlantVillage download.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image
from torchvision import transforms

from src.data.dataset import PlantVillageDataset, stratified_splits


def _make_fake_dataset(root: Path, classes: list[str], per_class: int = 20, size: int = 64) -> None:
    rng = np.random.default_rng(0)
    for cls in classes:
        (root / cls).mkdir(parents=True, exist_ok=True)
        for i in range(per_class):
            arr = rng.integers(0, 256, size=(size, size, 3), dtype=np.uint8)
            Image.fromarray(arr).save(root / cls / f"img_{i:03d}.jpg")


@pytest.fixture
def fake_root(tmp_path: Path) -> Path:
    classes = ["healthy", "rust", "scab", "mildew"]
    root = tmp_path / "raw"
    _make_fake_dataset(root, classes, per_class=20)
    return root


def test_length_and_class_count(fake_root: Path) -> None:
    ds = PlantVillageDataset(fake_root)
    assert len(ds) == 4 * 20
    assert len(ds.classes) == 4
    assert ds.classes == sorted(ds.classes)
    counts = ds.class_counts()
    assert counts.tolist() == [20, 20, 20, 20]


def test_getitem_shape_no_transform(fake_root: Path) -> None:
    ds = PlantVillageDataset(fake_root)
    img, label = ds[0]
    assert isinstance(img, Image.Image)
    assert img.mode == "RGB"
    assert isinstance(label, int)
    assert 0 <= label < len(ds.classes)


def test_getitem_shape_with_transform(fake_root: Path) -> None:
    transform = transforms.Compose([transforms.Resize((96, 96)), transforms.ToTensor()])
    ds = PlantVillageDataset(fake_root, transform=transform)
    tensor, label = ds[0]
    assert isinstance(tensor, torch.Tensor)
    assert tensor.shape == (3, 96, 96)
    assert tensor.dtype == torch.float32
    assert isinstance(label, int)


def test_stratified_splits_reproducible_and_disjoint(fake_root: Path) -> None:
    train, val, test = stratified_splits(fake_root, val_size=0.2, test_size=0.2, seed=42)
    total = len(train) + len(val) + len(test)
    assert total == 4 * 20
    assert train.classes == val.classes == test.classes

    paths_train = {s.path for s in train.samples}
    paths_val = {s.path for s in val.samples}
    paths_test = {s.path for s in test.samples}
    assert paths_train.isdisjoint(paths_val)
    assert paths_train.isdisjoint(paths_test)
    assert paths_val.isdisjoint(paths_test)

    train2, _, _ = stratified_splits(fake_root, val_size=0.2, test_size=0.2, seed=42)
    assert {s.path for s in train.samples} == {s.path for s in train2.samples}


def test_missing_root_raises(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        PlantVillageDataset(tmp_path / "does_not_exist")
