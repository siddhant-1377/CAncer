"""Turn the raw BUSI download into a train/val/test folder layout that torchvision's ImageFolder reads.

BUSI (Kaggle: "Breast Ultrasound Images Dataset") unzips to:
    Dataset_BUSI_with_GT/{benign,malignant,normal}/*.png   (also contains *_mask.png files)

Usage:
    python -m ml.prepare_busi --src path/to/Dataset_BUSI_with_GT --dst data/images
"""
import argparse
import random
import shutil
from pathlib import Path

SPLITS = {"train": 0.70, "val": 0.15, "test": 0.15}
SEED = 42


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True, type=Path)
    ap.add_argument("--dst", default=Path("data/images"), type=Path)
    args = ap.parse_args()

    rng = random.Random(SEED)
    for class_dir in sorted(p for p in args.src.iterdir() if p.is_dir()):
        # Segmentation masks sit beside the scans; they are NOT training images.
        files = sorted(f for f in class_dir.glob("*.png") if "_mask" not in f.name)
        rng.shuffle(files)
        n = len(files)
        cut1, cut2 = int(n * SPLITS["train"]), int(n * (SPLITS["train"] + SPLITS["val"]))
        parts = {"train": files[:cut1], "val": files[cut1:cut2], "test": files[cut2:]}
        for split, items in parts.items():
            out = args.dst / split / class_dir.name
            out.mkdir(parents=True, exist_ok=True)
            for f in items:
                shutil.copy2(f, out / f.name)
        print(f"{class_dir.name}: {n} images -> " + ", ".join(f"{k}={len(v)}" for k, v in parts.items()))


if __name__ == "__main__":
    main()
