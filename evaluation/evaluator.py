from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from federated.losses import compute_task_loss, build_loss_fn

from .metrics import EvaluationResult, compute_metrics


@torch.no_grad()
def evaluate_global_model(
    model: nn.Module,
    loader: DataLoader,
    *,
    task_type: str,
    threshold: float,
    device: torch.device,
    label_names: list[str],
) -> EvaluationResult:
    model.eval()
    loss_fn = build_loss_fn(task_type)
    all_preds = []
    all_targets = []
    total_loss = 0.0
    total_count = 0
    for x, y in loader:
        x = x.to(device)
        y = y.to(device)
        logits = model(x)
        loss = compute_task_loss(task_type, logits, y, loss_fn)
        batch = x.size(0)
        total_loss += float(loss.item()) * batch
        total_count += batch
        if task_type == "multiclass":
            pred = torch.argmax(logits, dim=1)
            all_preds.append(pred.cpu().numpy())
            all_targets.append(y.cpu().numpy())
        elif task_type == "binary":
            logit = logits.view(-1) if logits.dim() == 1 else logits[:, 0]
            pred = (torch.sigmoid(logit) >= threshold).long()
            all_preds.append(pred.cpu().numpy())
            all_targets.append(y.long().cpu().numpy())
        else:
            pred = (torch.sigmoid(logits) >= threshold).int()
            all_preds.append(pred.cpu().numpy())
            all_targets.append(y.int().cpu().numpy())
    y_pred = np.concatenate(all_preds, axis=0)
    y_true = np.concatenate(all_targets, axis=0)
    return compute_metrics(y_true, y_pred, loss=total_loss / max(1, total_count), label_names=label_names, task_type=task_type)

