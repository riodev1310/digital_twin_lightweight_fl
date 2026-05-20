from __future__ import annotations

import copy
import time
from pathlib import Path
from typing import Any

import torch

from utils.serialization import to_jsonable


class CheckpointManager:
    def __init__(self, output_dir: str | Path) -> None:
        self.output_dir = Path(output_dir)

    def server_checkpoint_path(self, num_clients: int, round_idx: int) -> Path:
        return self.output_dir / "checkpoints" / f"clients_{num_clients}" / f"round_{round_idx:03d}_server.pt"

    def save_server_checkpoint(
        self,
        *,
        round_idx: int,
        server: Any,
        metrics: Any,
        config: Any,
        client_runtime_states: dict[int, dict[str, Any]],
        aggregation: dict[str, Any],
    ) -> Path:
        path = self.server_checkpoint_path(config.experiment.num_clients, round_idx)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "round_idx": int(round_idx),
            "num_clients": int(config.experiment.num_clients),
            "batch_size": int(config.training.batch_size),
            "model_state_dict": copy.deepcopy(server.global_model.state_dict()),
            "generator_state_dict": copy.deepcopy(server.global_generator.state_dict()),
            "client_runtime_states": copy.deepcopy(client_runtime_states),
            "aggregation": to_jsonable(aggregation),
            "data_protocol": "global_train_test_before_partition_v1",
            "method": "digital_twin_frl_dual_rl_bidistillation_split_aggregation",
            "metrics": metrics.scalar_dict() if hasattr(metrics, "scalar_dict") else to_jsonable(metrics),
            "config_snapshot": to_jsonable(config),
            "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
            "random_seed": int(config.experiment.seed),
        }
        torch.save(payload, path)
        return path

    def load_server_checkpoint(self, num_clients: int, round_idx: int, *, map_location: str = "cpu") -> dict[str, Any]:
        path = self.server_checkpoint_path(num_clients, round_idx)
        if not path.exists():
            raise FileNotFoundError(path)
        try:
            return torch.load(path, map_location=map_location, weights_only=False)
        except TypeError:
            return torch.load(path, map_location=map_location)
