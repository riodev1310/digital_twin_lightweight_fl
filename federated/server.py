from __future__ import annotations

import copy
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from models.generator import ConditionalFeatureGenerator
from models.lcsmc_net import LCSMCNetClassifier


class FLServer:
    def __init__(
        self,
        *,
        global_model: LCSMCNetClassifier,
        num_generator_labels: int,
        feature_dim: int,
        task_type: str,
        cfg: Any,
        device: torch.device,
    ) -> None:
        self.global_model = global_model.to(device)
        self.num_generator_labels = int(max(1, num_generator_labels))
        self.feature_dim = int(feature_dim)
        self.task_type = task_type
        self.cfg = cfg
        self.device = device
        self.global_generator = ConditionalFeatureGenerator(
            self.num_generator_labels,
            self.feature_dim,
            cfg.generator.latent_dim,
            cfg.generator.hidden_dim,
        ).to(device)
        self.last_aggregation: dict[str, Any] = {}

    def get_global_state(self) -> dict[str, torch.Tensor]:
        return copy.deepcopy(self.global_model.state_dict())

    def get_global_generator_state(self) -> dict[str, torch.Tensor]:
        return copy.deepcopy(self.global_generator.state_dict())

    def load_checkpoint_state(self, checkpoint: dict[str, Any]) -> None:
        self.global_model.load_state_dict(checkpoint["model_state_dict"], strict=True)
        if isinstance(checkpoint.get("generator_state_dict"), dict):
            self.global_generator.load_state_dict(checkpoint["generator_state_dict"], strict=True)
        self.last_aggregation = {
            "round_idx": int(checkpoint.get("round_idx", 0)),
            "restored_from_server_checkpoint": True,
        }

    @staticmethod
    def _weighted_average_state_dict(states: list[dict[str, torch.Tensor]], weights: np.ndarray) -> dict[str, torch.Tensor]:
        normalized = weights.astype(np.float64) / (weights.sum() + 1e-12)
        out: dict[str, torch.Tensor] = {}
        for key in states[0].keys():
            first = states[0][key].detach().clone()
            if not torch.is_floating_point(first):
                out[key] = first
                continue
            merged = torch.zeros_like(first)
            for state, weight in zip(states, normalized):
                merged = merged + state[key].detach().clone().to(dtype=first.dtype, device=first.device) * float(weight)
            out[key] = merged
        return out

    def aggregate(self, payloads: list[dict[str, Any]], round_idx: int) -> dict[str, Any]:
        if not payloads:
            raise ValueError("No client payloads were provided for aggregation.")
        self._aggregate_generators(payloads)
        encoder_weights, classifier_weights = self._module_weight_calibration(payloads)
        encoder_states = [payload["encoder_state"] for payload in payloads]
        classifier_states = [payload["classifier_state"] for payload in payloads]
        aggregated_encoder = self._weighted_average_state_dict(encoder_states, encoder_weights)
        aggregated_classifier = self._weighted_average_state_dict(classifier_states, classifier_weights)
        self.global_model.load_split_state_dicts(aggregated_encoder, aggregated_classifier)
        self.last_aggregation = {
            "round_idx": int(round_idx),
            "num_clients_aggregated": int(len(payloads)),
            "selected_clients": [int(p["client_id"]) for p in payloads],
            "encoder_weights": encoder_weights.tolist(),
            "classifier_weights": classifier_weights.tolist(),
        }
        return copy.deepcopy(self.last_aggregation)

    def _aggregate_generators(self, payloads: list[dict[str, Any]]) -> None:
        weights = np.array([p["num_samples"] for p in payloads], dtype=np.float64)
        states = [p["generator_state"] for p in payloads]
        merged = self._weighted_average_state_dict(states, weights)
        self.global_generator.load_state_dict(merged, strict=True)

    def _module_weight_calibration(self, payloads: list[dict[str, Any]]) -> tuple[np.ndarray, np.ndarray]:
        batch_size = int(self.cfg.generator.synthetic_batch_size)
        labels = torch.randint(0, self.num_generator_labels, (batch_size,), device=self.device)
        noise = torch.randn(batch_size, int(self.cfg.generator.latent_dim), device=self.device)
        with torch.no_grad():
            synthetic_x = self.global_generator(noise, labels)
            reference_features = self.global_model.forward_features(synthetic_x)

        encoder_scores = []
        classifier_scores = []
        for payload in payloads:
            tmp = copy.deepcopy(self.global_model).to(self.device)
            tmp.load_split_state_dicts(payload["encoder_state"], payload["classifier_state"])
            tmp.eval()
            with torch.no_grad():
                features = tmp.forward_features(synthetic_x)
                logits = tmp.forward_head(features)
                feature_mse = F.mse_loss(features, reference_features)
                encoder_score = 1.0 / (float(feature_mse.item()) + 1e-6)
                classifier_loss = self._synthetic_classifier_loss(logits, labels)
                classifier_score = 1.0 / (float(classifier_loss.item()) + 1e-6)
            reliability = float(payload["num_samples"]) / max(1.0, float(payload.get("moving_loss", 1.0)))
            encoder_scores.append(encoder_score * reliability)
            classifier_scores.append(classifier_score * reliability)

        encoder_weights = np.maximum(np.asarray(encoder_scores, dtype=np.float64), 1e-9)
        classifier_weights = np.maximum(np.asarray(classifier_scores, dtype=np.float64), 1e-9)
        return encoder_weights / encoder_weights.sum(), classifier_weights / classifier_weights.sum()

    def _synthetic_classifier_loss(self, logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        if self.task_type == "multiclass":
            return F.cross_entropy(logits, labels.clamp(max=logits.size(-1) - 1))
        if self.task_type == "binary":
            target = (labels > 0).float().view(-1, 1)
            logit = logits.view(-1, 1) if logits.dim() == 1 else logits[:, :1]
            return F.binary_cross_entropy_with_logits(logit, target)
        target = F.one_hot(labels, num_classes=self.num_generator_labels).float()
        if target.size(1) != logits.size(1):
            target = target[:, : logits.size(1)]
        return F.binary_cross_entropy_with_logits(logits, target)
