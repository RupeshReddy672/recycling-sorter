"""The models: a small CNN from scratch (Project 11 style) and pretrained timm models."""
import timm
import torch
from torch import nn


def conv_block(in_ch, out_ch):
    return nn.Sequential(
        nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1, bias=False),
        nn.BatchNorm2d(out_ch),
        nn.ReLU(inplace=True),
        nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1, bias=False),
        nn.BatchNorm2d(out_ch),
        nn.ReLU(inplace=True),
        nn.MaxPool2d(2),
    )


class SmallCNN(nn.Module):
    """Project 11's CNN with one more block and global average pooling, so it accepts 224 x 224."""

    def __init__(self, num_classes, dropout=0.3):
        super().__init__()
        self.features = nn.Sequential(
            conv_block(3, 32), conv_block(32, 64), conv_block(64, 128), conv_block(128, 256))
        self.classifier = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),  # average each of the 256 maps to one number
            nn.Flatten(),
            nn.Dropout(dropout),
            nn.Linear(256, num_classes),
        )

    def forward(self, x):
        return self.classifier(self.features(x))


def build_pretrained(arch, num_classes, pretrained=True, weights_file=None, drop_rate=0.2):
    """A timm model pretrained on ImageNet, with a new final layer for our classes.

    arch: a timm name with a weights tag, e.g. "efficientnet_b0.ra_in1k".
    num_classes=0 returns the backbone only (it outputs embeddings instead of class scores).
    weights_file: optional path to a downloaded .pth instead of fetching from the Hugging Face Hub.
    drop_rate: dropout just before the head, a little extra protection against overfitting.
    """
    kwargs = {"drop_rate": drop_rate}
    if pretrained and weights_file:
        kwargs["pretrained_cfg_overlay"] = {"file": str(weights_file)}
    # num_classes replaces the 1,000-class ImageNet head with a fresh nn.Linear(features, num_classes)
    return timm.create_model(arch, pretrained=pretrained, num_classes=num_classes, **kwargs)


def count_params(model):
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, trainable


def param_groups(model, backbone_lr, head_lr):
    """Discriminative learning rates: small steps for pretrained layers, big steps for the new head."""
    head = list(model.get_classifier().parameters())
    head_ids = {id(p) for p in head}
    backbone = [p for p in model.parameters() if id(p) not in head_ids and p.requires_grad]
    return [{"params": backbone, "lr": backbone_lr}, {"params": head, "lr": head_lr}]


@torch.no_grad()
def embed(backbone, loader, device):
    """Run a backbone built with num_classes=0 over a loader: one embedding row per image."""
    backbone.to(device).eval()
    feats, labels = [], []
    for images, y in loader:
        feats.append(backbone(images.to(device)).cpu())
        labels.append(y)
    return torch.cat(feats).numpy(), torch.cat(labels).numpy()
