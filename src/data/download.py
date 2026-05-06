"""Download the PlantVillage dataset via kagglehub and stage it under data/raw/."""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

import kagglehub

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_RAW_DIR = PROJECT_ROOT / "data" / "raw"
DATASET_HANDLE = "abdallahalidev/plantvillage-dataset"


def _find_image_root(path: Path) -> Path:
    """Return the directory whose immediate children are the class folders.

    kagglehub may return a wrapper directory (e.g. .../plantvillage dataset/color).
    Walk down single-child folders to find the first one whose children look like
    class directories (each containing image files).
    """
    current = path
    for _ in range(6):
        children = [c for c in current.iterdir() if c.is_dir() and not c.name.startswith(".")]
        if not children:
            break
        # If any child contains an image, this is the class-root directory.
        for child in children:
            if any(p.suffix.lower() in {".jpg", ".jpeg", ".png"} for p in child.iterdir() if p.is_file()):
                return current
        # Prefer a "color" subfolder if present (PlantVillage has color/grayscale/segmented).
        color = next((c for c in children if c.name.lower() == "color"), None)
        current = color if color is not None else children[0]
    return current


def download(target: Path = DEFAULT_RAW_DIR, force: bool = False) -> Path:
    target = Path(target)
    target.mkdir(parents=True, exist_ok=True)

    if any(target.iterdir()) and not force:
        print(f"[download] {target} is non-empty; skipping. Use --force to redownload.")
        return target

    print(f"[download] Pulling {DATASET_HANDLE} via kagglehub...")
    cache_path = Path(kagglehub.dataset_download(DATASET_HANDLE))
    image_root = _find_image_root(cache_path)
    print(f"[download] Cached at: {cache_path}")
    print(f"[download] Class root: {image_root}")

    for class_dir in image_root.iterdir():
        if not class_dir.is_dir():
            continue
        dest = target / class_dir.name
        if dest.exists():
            if force:
                shutil.rmtree(dest)
            else:
                continue
        shutil.copytree(class_dir, dest)

    n_classes = sum(1 for p in target.iterdir() if p.is_dir())
    print(f"[download] Done. {n_classes} class folders under {target}")
    return target


def main() -> None:
    parser = argparse.ArgumentParser(description="Download PlantVillage to data/raw/")
    parser.add_argument("--target", type=Path, default=DEFAULT_RAW_DIR)
    parser.add_argument("--force", action="store_true", help="Redownload even if target exists")
    args = parser.parse_args()
    download(args.target, force=args.force)


if __name__ == "__main__":
    main()
