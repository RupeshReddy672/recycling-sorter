"""Grad-CAM: which part of the photo pushed the model toward its answer?"""
import numpy as np
import torch
import torch.nn.functional as F


def grad_cam(model, x, target_layer, class_idx=None):
    """Return a heatmap (H x W, values 0 to 1) for one image tensor x of shape (1, 3, H, W).

    1. Record the target layer's output (its feature maps) on the forward pass.
    2. Record the gradient of the class score with respect to those maps on the backward pass.
    3. Weight each map by its average gradient, add them up, keep the positive part.
    """
    store = {}
    fwd = target_layer.register_forward_hook(lambda m, i, o: store.update(maps=o))
    bwd = target_layer.register_full_backward_hook(lambda m, gi, go: store.update(grads=go[0]))
    try:
        model.eval()
        x = x.clone().requires_grad_(True)  # lets gradients flow even if the backbone is frozen
        logits = model(x)
        if class_idx is None:
            class_idx = logits.argmax(dim=1).item()
        model.zero_grad()
        logits[0, class_idx].backward()
    finally:
        fwd.remove()
        bwd.remove()

    weights = store["grads"].mean(dim=(2, 3), keepdim=True)        # (1, C, 1, 1): importance of each map
    cam = F.relu((weights * store["maps"]).sum(dim=1, keepdim=True))  # (1, 1, h, w)
    cam = F.interpolate(cam, size=x.shape[2:], mode="bilinear", align_corners=False)[0, 0]
    cam = cam.detach().cpu().numpy()
    return cam / cam.max() if cam.max() > 0 else cam


def jet(x):
    """The classic blue -> cyan -> yellow -> red heatmap colors for values 0 to 1, using only NumPy."""
    r = np.clip(1.5 - np.abs(4 * x - 3), 0, 1)
    g = np.clip(1.5 - np.abs(4 * x - 2), 0, 1)
    b = np.clip(1.5 - np.abs(4 * x - 1), 0, 1)
    return np.stack([r, g, b], axis=-1)


def overlay(image_rgb, cam, alpha=0.45):
    """Blend a heatmap (0 to 1) on top of an RGB uint8 image of the same size."""
    return ((1 - alpha) * image_rgb / 255.0 + alpha * jet(cam)).clip(0, 1)
