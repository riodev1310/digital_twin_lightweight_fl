from __future__ import annotations

import copy
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader

from federated.losses import build_loss_fn, compute_task_loss, distillation_loss
from federated.trainer import apply_pruning_inplace, build_optimizer, pruning_regularizer, train_local_generator_one_step
from models.generator import ConditionalFeatureGenerator, FeatureDiscriminator
from models.lcsmc_net import LCSMCNetClassifier


class FLClient:
    def __init__(
        self,
        *,
        client_id: int,
        model_template: LCSMCNetClassifier,
        loader: DataLoader,
        task_type: str,
        num_generator_labels: int,
        cfg: Any,
        device: torch.device,
        label_hist: np.ndarray,
        label_coverage: list[int],
    ) -> None:
        self.client_id = int(client_id)
        self.loader = loader
        self.task_type = task_type
        self.num_generator_labels = int(max(1, num_generator_labels))
        self.cfg = cfg
        self.device = device
        self.label_hist = label_hist.astype(np.float64)
        self.label_coverage = sorted(int(x) for x in label_coverage)
        self.num_samples = int(len(loader.dataset))

        self.model = copy.deepcopy(model_template).to(device)
        self.student_model = copy.deepcopy(model_template).to(device)
        self.generator = ConditionalFeatureGenerator(
            self.num_generator_labels,
            model_template.num_features,
            cfg.generator.latent_dim,
            cfg.generator.hidden_dim,
        ).to(device)
        self.discriminator = FeatureDiscriminator(model_template.num_features, cfg.generator.hidden_dim).to(device)
        self.generator_optimizer = torch.optim.Adam(self.generator.parameters(), lr=float(cfg.training.learning_rate))
        self.discriminator_optimizer = torch.optim.Adam(self.discriminator.parameters(), lr=float(cfg.training.learning_rate))
        self.moving_loss = 1.0

    def set_global_weights(self, state_dict: dict[str, torch.Tensor]) -> None:
        state = copy.deepcopy(state_dict)
        self.model.load_state_dict(state, strict=True)
        self.student_model.load_state_dict(copy.deepcopy(state), strict=True)

    def set_global_generator(self, state_dict: dict[str, torch.Tensor]) -> None:
        self.generator.load_state_dict(copy.deepcopy(state_dict), strict=True)

    def local_train(self, local_epochs: int) -> dict[str, Any]:
        teacher = copy.deepcopy(self.model).to(self.device)
        teacher.eval()
        apply_pruning_inplace(self.model, amount=self.cfg.training.prune_amount)

        self.student_model.train()
        optimizer = build_optimizer(self.student_model, self.cfg)
        loss_fn = build_loss_fn(self.task_type)
        total_loss = 0.0
        num_batches = 0

        for _ in range(int(local_epochs)):
            for x, y in self.loader:
                x = x.to(self.device)
                y = y.to(self.device)
                condition_y = self._condition_labels(y)
                train_local_generator_one_step(
                    self.generator,
                    self.discriminator,
                    x,
                    condition_y,
                    self.generator_optimizer,
                    self.discriminator_optimizer,
                    self.cfg.generator.latent_dim,
                )
                with torch.no_grad():
                    teacher_logits = teacher(x)

                optimizer.zero_grad(set_to_none=True)
                student_logits = self.student_model(x)
                task_loss = compute_task_loss(self.task_type, student_logits, y, loss_fn)
                kd_loss = distillation_loss(self.task_type, student_logits, teacher_logits, self.cfg.training.distill_temperature)
                reg = pruning_regularizer(self.model)
                loss = (
                    float(self.cfg.training.forward_alpha) * task_loss
                    + (1.0 - float(self.cfg.training.forward_alpha)) * kd_loss
                    + float(self.cfg.training.prune_lambda) * reg
                )
                loss.backward()
                optimizer.step()
                total_loss += float(loss.item())
                num_batches += 1

        self._reverse_distill(loss_fn)
        avg_loss = total_loss / max(1, num_batches)
        self.moving_loss = 0.9 * float(self.moving_loss) + 0.1 * float(avg_loss)
        return self.build_payload(local_loss=avg_loss)

    def build_payload(self, local_loss: float) -> dict[str, Any]:
        return {
            "client_id": self.client_id,
            "num_samples": self.num_samples,
            "moving_loss": float(self.moving_loss),
            "local_loss": float(local_loss),
            "label_hist": self.label_hist.copy(),
            "label_coverage": list(self.label_coverage),
            "full_state": copy.deepcopy(self.model.state_dict()),
            "encoder_state": self.model.get_encoder_state_dict(),
            "classifier_state": self.model.get_classifier_state_dict(),
            "generator_state": copy.deepcopy(self.generator.state_dict()),
        }

    def runtime_state(self) -> dict[str, Any]:
        return {
            "client_id": self.client_id,
            "moving_loss": float(self.moving_loss),
            "generator_state_dict": copy.deepcopy(self.generator.state_dict()),
            "discriminator_state_dict": copy.deepcopy(self.discriminator.state_dict()),
        }

    def restore_runtime_state(self, state: dict[str, Any]) -> None:
        self.moving_loss = float(state.get("moving_loss", self.moving_loss))
        if isinstance(state.get("generator_state_dict"), dict):
            self.generator.load_state_dict(state["generator_state_dict"], strict=True)
        if isinstance(state.get("discriminator_state_dict"), dict):
            self.discriminator.load_state_dict(state["discriminator_state_dict"], strict=True)

    def _reverse_distill(self, loss_fn: torch.nn.Module) -> None:
        self.model.train()
        optimizer = build_optimizer(self.model, self.cfg)
        for x, y in self.loader:
            x = x.to(self.device)
            y = y.to(self.device)
            with torch.no_grad():
                teacher_logits = self.student_model(x)
            optimizer.zero_grad(set_to_none=True)
            logits = self.model(x)
            task_loss = compute_task_loss(self.task_type, logits, y, loss_fn)
            kd_loss = distillation_loss(self.task_type, logits, teacher_logits, self.cfg.training.distill_temperature)
            loss = float(self.cfg.training.reverse_beta) * task_loss + (1.0 - float(self.cfg.training.reverse_beta)) * kd_loss
            loss.backward()
            optimizer.step()

    def _condition_labels(self, y: torch.Tensor) -> torch.Tensor:
        if self.task_type == "multilabel":
            return torch.argmax(y.float(), dim=1).long().clamp(max=self.num_generator_labels - 1)
        return y.long().view(-1).clamp(min=0, max=self.num_generator_labels - 1)
