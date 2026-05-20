from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.nn.utils.prune as prune

from models.generator import ConditionalFeatureGenerator, FeatureDiscriminator


def build_optimizer(model: nn.Module, cfg: Any) -> torch.optim.Optimizer:
    name = str(cfg.training.optimizer).lower()
    if name == "sgd":
        return torch.optim.SGD(
            model.parameters(),
            lr=float(cfg.training.learning_rate),
            momentum=0.9,
            weight_decay=float(cfg.training.weight_decay),
        )
    return torch.optim.Adam(
        model.parameters(),
        lr=float(cfg.training.learning_rate),
        weight_decay=float(cfg.training.weight_decay),
    )


def apply_pruning_inplace(model: nn.Module, amount: float = 0.15) -> None:
    amount = float(amount)
    if amount <= 0:
        return
    for module in model.modules():
        if isinstance(module, (nn.Conv1d, nn.Linear)):
            prune.l1_unstructured(module, name="weight", amount=amount)
            prune.remove(module, "weight")


def pruning_regularizer(model: nn.Module) -> torch.Tensor:
    reg = torch.tensor(0.0, device=next(model.parameters()).device)
    for param in model.parameters():
        reg = reg + param.abs().mean()
    return reg


def train_local_generator_one_step(
    generator: ConditionalFeatureGenerator,
    discriminator: FeatureDiscriminator,
    real_x: torch.Tensor,
    condition_labels: torch.Tensor,
    generator_optimizer: torch.optim.Optimizer,
    discriminator_optimizer: torch.optim.Optimizer,
    latent_dim: int,
) -> dict[str, float]:
    batch_size = real_x.size(0)
    device = real_x.device
    condition_labels = condition_labels.long().view(-1)

    discriminator_optimizer.zero_grad(set_to_none=True)
    z = torch.randn(batch_size, int(latent_dim), device=device)
    fake_x = generator(z, condition_labels)
    real_score = discriminator(real_x)
    fake_score = discriminator(fake_x.detach())
    d_loss = F.binary_cross_entropy_with_logits(real_score, torch.ones_like(real_score))
    d_loss = d_loss + F.binary_cross_entropy_with_logits(fake_score, torch.zeros_like(fake_score))
    d_loss.backward()
    discriminator_optimizer.step()

    generator_optimizer.zero_grad(set_to_none=True)
    z = torch.randn(batch_size, int(latent_dim), device=device)
    fake_x = generator(z, condition_labels)
    fake_score = discriminator(fake_x)
    g_loss = F.binary_cross_entropy_with_logits(fake_score, torch.ones_like(fake_score))
    g_loss.backward()
    generator_optimizer.step()

    return {"generator_loss": float(g_loss.item()), "discriminator_loss": float(d_loss.item())}
