"""The training loop from Project 11, extended with parameter groups and best-epoch saving."""
import copy
import time

import torch
from torch import nn


def get_device():
    """Use an NVIDIA GPU (Colab), then Apple Silicon (MPS), then the CPU."""
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def train_one_epoch(model, loader, loss_fn, optimizer, device, scheduler=None):
    model.train()
    total_loss, correct, n = 0.0, 0, 0
    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)
        logits = model(images)
        loss = loss_fn(logits, labels)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        if scheduler is not None:
            scheduler.step()
        total_loss += loss.item() * labels.size(0)
        correct += (logits.argmax(dim=1) == labels).sum().item()
        n += labels.size(0)
    return total_loss / n, correct / n


@torch.no_grad()
def evaluate(model, loader, loss_fn, device):
    model.eval()
    total_loss, correct, n = 0.0, 0, 0
    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)
        logits = model(images)
        total_loss += loss_fn(logits, labels).item() * labels.size(0)
        correct += (logits.argmax(dim=1) == labels).sum().item()
        n += labels.size(0)
    return total_loss / n, correct / n


def fit(model, train_loader, val_loader, epochs, device, param_groups=None, lr=1e-3,
        weight_decay=1e-4, label_smoothing=0.1, verbose=True):
    """AdamW + one-cycle schedule. Keeps the weights from the epoch with the best validation accuracy.

    param_groups: list of {"params", "lr"} dicts for different learning rates per part of the model.
    Only parameters with requires_grad=True are trained.
    """
    model.to(device)
    loss_fn = nn.CrossEntropyLoss(label_smoothing=label_smoothing)
    if param_groups is None:
        param_groups = [{"params": [p for p in model.parameters() if p.requires_grad], "lr": lr}]
    optimizer = torch.optim.AdamW(param_groups, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=[g["lr"] for g in param_groups], epochs=epochs, steps_per_epoch=len(train_loader))

    eval_loss_fn = nn.CrossEntropyLoss()  # plain loss for reporting
    history = {"epoch": [], "train_loss": [], "train_acc": [], "val_loss": [], "val_acc": [], "seconds": []}
    best_acc, best_state = -1.0, None
    for epoch in range(1, epochs + 1):
        start = time.time()
        train_loss, train_acc = train_one_epoch(model, train_loader, loss_fn, optimizer, device, scheduler)
        val_loss, val_acc = evaluate(model, val_loader, eval_loss_fn, device)
        secs = time.time() - start
        for key, value in zip(history, [epoch, train_loss, train_acc, val_loss, val_acc, secs]):
            history[key].append(value)
        if val_acc > best_acc:  # ">" keeps the earliest epoch among ties
            best_acc, best_state = val_acc, copy.deepcopy(model.state_dict())
        if verbose:
            print(f"epoch {epoch:2d} | train loss {train_loss:.3f} acc {train_acc:.3f} | "
                  f"val loss {val_loss:.3f} acc {val_acc:.3f} | {secs:.0f}s", flush=True)
    model.load_state_dict(best_state)
    return history


@torch.no_grad()
def predict(model, loader, device):
    """Return (predicted labels, true labels, probabilities)."""
    model.eval()
    preds, trues, probs = [], [], []
    for images, labels in loader:
        p = torch.softmax(model(images.to(device)), dim=1).cpu()
        probs.append(p)
        preds.append(p.argmax(dim=1))
        trues.append(labels)
    return torch.cat(preds).numpy(), torch.cat(trues).numpy(), torch.cat(probs).numpy()
