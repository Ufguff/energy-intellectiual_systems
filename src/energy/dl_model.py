"""MLP с двумя головками, обучение и ранняя остановка."""

from __future__ import annotations

import copy
import os
import random

import numpy as np
import torch
from torch import nn

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")


def seed_everything(seed: int, deterministic: bool) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    if deterministic:
        torch.use_deterministic_algorithms(True)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def resolve_device(name: str) -> torch.device:
    if name == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("device=cuda задан, но CUDA недоступна")
        return torch.device("cuda")
    if name == "cpu":
        return torch.device("cpu")
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def device_label(device: torch.device) -> str:
    if device.type == "cuda":
        index = device.index or 0
        return f"cuda:{index} {torch.cuda.get_device_name(index)}"
    return "cpu"


class TwoHeadMLP(nn.Module):
    def __init__(self, n_features: int, hidden: list[int], dropout: float):
        super().__init__()
        layers = []
        width = n_features
        for layer_width in hidden:
            layers += [nn.Linear(width, layer_width), nn.ReLU(), nn.Dropout(dropout)]
            width = layer_width
        self.trunk = nn.Sequential(*layers)
        self.heads = nn.ModuleList([nn.Linear(width, 1), nn.Linear(width, 1)])

    def forward(self, x):
        z = self.trunk(x)
        return torch.cat([head(z) for head in self.heads], dim=1)


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


@torch.no_grad()
def predict(
    model: nn.Module, loader, device: torch.device
) -> tuple[np.ndarray, np.ndarray]:
    model.eval()
    predictions, targets = [], []
    for xb, yb in loader:
        predictions.append(model(xb.to(device)).cpu().numpy())
        targets.append(yb.numpy())
    return np.vstack(predictions), np.vstack(targets)


def train_model(
    model, train_loader, val_loader, cfg, device: torch.device
) -> tuple[dict, dict]:
    model.to(device)
    optimizer = torch.optim.Adam(
        model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay
    )
    loss_fn = nn.MSELoss()
    history = {"epoch": [], "train_loss": [], "val_rmse": []}
    best = {"val_rmse": float("inf"), "epoch": 0, "state": None}
    patience_left = cfg.patience

    for epoch in range(1, cfg.epochs + 1):
        model.train()
        total, count = 0.0, 0
        for xb, yb in train_loader:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad()
            loss = loss_fn(model(xb), yb)
            loss.backward()
            optimizer.step()
            total += float(loss.item()) * len(xb)
            count += len(xb)

        val_pred, val_true = predict(model, val_loader, device)
        val_rmse = float(np.sqrt(np.mean((val_true - val_pred) ** 2)))
        history["epoch"].append(epoch)
        history["train_loss"].append(total / count)
        history["val_rmse"].append(val_rmse)

        if val_rmse < best["val_rmse"] - cfg.min_delta:
            best = {
                "val_rmse": val_rmse,
                "epoch": epoch,
                "state": copy.deepcopy(model.state_dict()),
            }
            patience_left = cfg.patience
        else:
            patience_left -= 1
            if patience_left <= 0:
                break

    if best["state"] is not None:
        model.load_state_dict(best["state"])
    return history, best
