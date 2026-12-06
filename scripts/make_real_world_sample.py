"""Copy a fixed random sample of RealWaste photos into data/real_world/<class>/.

RealWaste (Single, Iranmanesh and Raad, 2023, CC BY-NC-SA 4.0) shows waste photographed on a
landfill's concrete floor: a different place, camera and background from TrashNet's white poster
board, so it works as a real-world test set.

Usage: python scripts/make_real_world_sample.py ~/Downloads/realwaste/RealWaste --per-class 20
"""
import argparse
import random
import re
import shutil
from pathlib import Path

CLASSES = {"Cardboard": "cardboard", "Glass": "glass", "Metal": "metal", "Paper": "paper", "Plastic": "plastic"}


def number(path):
    """Glass_12.jpg -> 12, so files sort 1, 2, ..., 10 instead of 1, 10, 100."""
    return int(re.search(r"(\d+)$", path.stem).group(1))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path, help="the RealWaste folder that contains Cardboard/, Glass/, ...")
    parser.add_argument("--per-class", type=int, default=20)
    parser.add_argument("--out", type=Path, default=Path("data/real_world"))
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    rng = random.Random(args.seed)
    for src_name, label in CLASSES.items():
        files = sorted((args.source / src_name).glob("*.jpg"), key=number)
        chosen = rng.sample(files, args.per_class)
        target = args.out / label
        target.mkdir(parents=True, exist_ok=True)
        for f in chosen:
            shutil.copy2(f, target / f.name)
        print(f"{label:10s} {len(files):4d} available -> {len(chosen)} copied")


if __name__ == "__main__":
    main()
