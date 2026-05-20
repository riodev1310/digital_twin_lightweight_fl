from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
import torch.nn as nn


@dataclass
class ClientTwinState:
    client_id: int
    num_samples: int
    label_coverage_ratio: float
    moving_local_loss: float
    estimated_bandwidth: float
    estimated_compute_score: float

    def as_vector(self) -> np.ndarray:
        return np.array(
            [
                float(self.num_samples),
                float(self.label_coverage_ratio),
                float(self.moving_local_loss),
                float(self.estimated_bandwidth),
                float(self.estimated_compute_score),
            ],
            dtype=np.float32,
        )


class ReplayBuffer:
    def __init__(self, capacity: int) -> None:
        self.buf = deque(maxlen=int(capacity))

    def push(self, item: dict[str, Any]) -> None:
        self.buf.append(item)

    def __len__(self) -> int:
        return len(self.buf)


class DQNClientSelector(nn.Module):
    def __init__(self, state_dim: int = 5, hidden_dim: int = 128) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, state_matrix: torch.Tensor) -> torch.Tensor:
        return self.net(state_matrix).squeeze(-1)

    @torch.no_grad()
    def select_clients(self, state_matrix: np.ndarray, num_select: int, epsilon: float, rng: np.random.Generator) -> list[int]:
        n = state_matrix.shape[0]
        k = max(1, min(num_select, n))
        if float(rng.random()) < epsilon:
            return sorted(rng.choice(np.arange(n), size=k, replace=False).astype(int).tolist())
        q = self.forward(torch.from_numpy(state_matrix).float())
        return sorted(torch.topk(q, k=k).indices.cpu().numpy().astype(int).tolist())


class DDPGActor(nn.Module):
    def __init__(self, state_dim: int = 5, hidden_dim: int = 128) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, 1),
            nn.Tanh(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class DDPGAggregationController:
    def __init__(self, cfg) -> None:
        self.cfg = cfg
        self.actor = DDPGActor()

    @torch.no_grad()
    def select_window(self, selected_states: np.ndarray) -> int:
        if selected_states.shape[0] == 0:
            return self.cfg.training.local_epochs_base
        s = torch.from_numpy(selected_states).float().mean(dim=0, keepdim=True)
        action = self.actor(s).item()
        lo = self.cfg.digital_twin.ddpg_window_min
        hi = self.cfg.digital_twin.ddpg_window_max
        window = (action + 1.0) * 0.5 * (hi - lo) + lo
        return int(max(lo, min(hi, round(window))))


class DigitalTwinOrchestrator:
    def __init__(self, cfg, seed: int) -> None:
        self.cfg = cfg
        self.selector = DQNClientSelector(state_dim=5, hidden_dim=128)
        self.controller = DDPGAggregationController(cfg)
        self.replay = ReplayBuffer(cfg.digital_twin.replay_buffer_size)
        self.rng = np.random.default_rng(seed)

    @staticmethod
    def build_state_matrix(client_states: list[ClientTwinState]) -> np.ndarray:
        mat = np.stack([s.as_vector() for s in client_states], axis=0)
        mat = (mat - mat.mean(axis=0, keepdims=True)) / (mat.std(axis=0, keepdims=True) + 1e-6)
        return mat.astype(np.float32)

    def select_clients_and_window(self, client_states: list[ClientTwinState]) -> tuple[list[int], int]:
        state_matrix = self.build_state_matrix(client_states)
        k = max(1, int(round(self.cfg.digital_twin.selection_fraction * len(client_states))))
        local_indices = self.selector.select_clients(state_matrix, k, self.cfg.digital_twin.epsilon_greedy, self.rng)
        selected_ids = [client_states[i].client_id for i in local_indices]
        window = self.controller.select_window(state_matrix[local_indices])
        return selected_ids, window

    def push_transition(self, transition: dict[str, Any]) -> None:
        self.replay.push(transition)

