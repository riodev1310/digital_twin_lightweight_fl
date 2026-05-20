from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


def build_loss_fn(task_type: str) -> nn.Module:
    if task_type in {"multilabel", "binary"}:
        return nn.BCEWithLogitsLoss()
    return nn.CrossEntropyLoss()


def compute_task_loss(task_type: str, logits: torch.Tensor, y: torch.Tensor, loss_fn: nn.Module) -> torch.Tensor:
    if task_type == "multilabel":
        return loss_fn(logits, y.float())
    if task_type == "binary":
        target = y.float().view(-1, 1)
        if logits.dim() == 1:
            logits = logits.view(-1, 1)
        elif logits.size(-1) != 1:
            logits = logits[:, :1]
        return loss_fn(logits, target)
    return loss_fn(logits, y.long())


def distillation_loss(
    task_type: str,
    student_logits: torch.Tensor,
    teacher_logits: torch.Tensor,
    temperature: float = 2.0,
) -> torch.Tensor:
    temp = float(max(temperature, 1e-6))
    if task_type == "multiclass" and student_logits.size(-1) > 1:
        student = F.log_softmax(student_logits / temp, dim=-1)
        teacher = F.softmax(teacher_logits / temp, dim=-1)
        return F.kl_div(student, teacher, reduction="batchmean") * (temp**2)
    return F.binary_cross_entropy_with_logits(student_logits / temp, torch.sigmoid(teacher_logits / temp)) * (temp**2)
