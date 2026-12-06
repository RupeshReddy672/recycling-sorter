"""Find the photos, split them once, and turn them into tensors."""
from pathlib import Path

import pandas as pd
import torch
from PIL import Image, ImageOps
from torch.utils.data import Dataset
from torchvision.transforms import v2

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp"}
IMG_SIZE = 224
# ImageNet statistics: the pretrained model saw its training photos normalized this way,
# so your photos must be normalized the same way.
MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)


def scan_folder(root):
    """One row per image in root/<class>/<file>. The folder name is the label."""
    root = Path(root)
    rows = [{"path": str(p), "label": p.parent.name}
            for p in sorted(root.glob("*/*")) if p.suffix.lower() in IMAGE_EXTS]
    return pd.DataFrame(rows)


def make_splits(df, val_size=0.2, test_size=0.2, seed=42):
    """Stratified train/val/test split. Returns df with a new 'split' column."""
    from sklearn.model_selection import train_test_split  # imported here so the app does not need scikit-learn

    train_val, test = train_test_split(df, test_size=test_size, stratify=df["label"], random_state=seed)
    rel_val = val_size / (1 - test_size)  # 0.2 of the whole = 0.25 of what is left
    train, val = train_test_split(train_val, test_size=rel_val, stratify=train_val["label"], random_state=seed)
    out = pd.concat([train.assign(split="train"), val.assign(split="val"), test.assign(split="test")])
    return out.sort_values(["split", "label", "path"]).reset_index(drop=True)


def load_image(path):
    """Open any photo as RGB, rotated the way the phone held it."""
    image = Image.open(path)
    image = ImageOps.exif_transpose(image)  # phone photos store rotation in EXIF
    return image.convert("RGB")


def train_transform():
    return v2.Compose([
        v2.RandomResizedCrop(IMG_SIZE, scale=(0.6, 1.0)),
        v2.RandomHorizontalFlip(),
        v2.RandomRotation(15),
        v2.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.3),
        v2.PILToTensor(),
        v2.ToDtype(torch.float32, scale=True),
        v2.Normalize(MEAN, STD),
    ])


def eval_transform():
    return v2.Compose([
        v2.Resize(IMG_SIZE),       # shorter side -> 224
        v2.CenterCrop(IMG_SIZE),   # then the middle 224 x 224 square
        v2.PILToTensor(),
        v2.ToDtype(torch.float32, scale=True),
        v2.Normalize(MEAN, STD),
    ])


class PhotoDataset(Dataset):
    """Reads photos from disk on demand. Labels are integers in the order of `classes`."""

    def __init__(self, df, classes, transform):
        self.paths = df["path"].tolist()
        self.labels = [classes.index(c) for c in df["label"]]
        self.transform = transform

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        image = load_image(self.paths[i])
        return self.transform(image), self.labels[i]
