from __future__ import annotations

import torch
import torch.nn as nn


class ConditionalFeatureGenerator(nn.Module):
    def __init__(self, num_labels: int, feature_dim: int, latent_dim: int = 32, hidden_dim: int = 128) -> None:
        super().__init__()
        self.num_labels = int(max(1, num_labels))
        self.feature_dim = int(feature_dim)
        self.latent_dim = int(latent_dim)
        self.emb = nn.Embedding(self.num_labels, hidden_dim)
        self.net = nn.Sequential(
            nn.Linear(latent_dim + hidden_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, feature_dim),
        )

    def forward(self, noise: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        labels = labels.long().clamp(min=0, max=self.num_labels - 1)
        return self.net(torch.cat([noise, self.emb(labels)], dim=-1))


class FeatureDiscriminator(nn.Module):
    def __init__(self, feature_dim: int, hidden_dim: int = 128) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(feature_dim, hidden_dim),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)

