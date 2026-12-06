"""Copy a fixed random sample of TrashNet photos into data/raw/<class>/.

Usage: python scripts/make_sample.py ~/Downloads/trashnet/dataset-resized --per-class 80
"""
import argparse
import random
import re
import shutil
from pathlib import Path

CLASSES = ["cardboard", "glass", "metal", "paper", "plastic"]


def number(path):
    """glass12.jpg -> 12, so files sort 1, 2, ..., 10 instead of 1, 10, 100."""
    return int(re.search(r"(\d+)", path.stem).group(1))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path, help="the unzipped dataset-resized folder")
    parser.add_argument("--per-class", type=int, default=80)
    parser.add_argument("--out", type=Path, default=Path("data/raw"))
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    rng = random.Random(args.seed)
    for name in CLASSES:
        files = sorted((args.source / name).glob("*.jpg"), key=number)
        chosen = rng.sample(files, args.per_class)
        target = args.out / name
        target.mkdir(parents=True, exist_ok=True)
        for f in chosen:
            shutil.copy2(f, target / f.name)
        print(f"{name:10s} {len(files):4d} available -> {len(chosen)} copied")


if __name__ == "__main__":
    main()
