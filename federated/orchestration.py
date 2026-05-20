from __future__ import annotations

import copy
import math
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch

from checkpointing import CheckpointManager
from config.default_config import DigitalTwinConfig
from config.paths import resolve_project_path
from data import build_client_dataloaders, build_global_eval_dataloader, prepare_tabular_data
from digital_twin import ClientTwinState, DigitalTwinOrchestrator
from evaluation import evaluate_global_model
from federated.client import FLClient
from federated.server import FLServer
from models import build_lcsmc_net
from partition import build_partition_with_retry, compute_partition_integrity, label_coverage, partition_stats
from reporting import MetricsRecorder, save_results_summary
from utils import configure_logging, resolve_device, set_seed
from utils.serialization import to_jsonable


class DigitalTwinFederatedOrchestrator:
    def __init__(self, config: DigitalTwinConfig) -> None:
        self.config = config
        self.output_dir = Path(config.outputs.output_dir)
        self.device = resolve_device(config.experiment.device)
        self.logger = configure_logging(self.output_dir / "logs")
        self.checkpoints = CheckpointManager(self.output_dir)
        self.metrics = MetricsRecorder(
            self.output_dir,
            num_clients=config.experiment.num_clients,
            overwrite=config.outputs.overwrite_metrics and config.experiment.resume_from_round is None,
        )
        self.data_bundle = None
        self.partition_pack: dict[str, Any] | None = None
        self.clients: dict[int, FLClient] = {}
        self.server: FLServer | None = None
        self.dt_orchestrator: DigitalTwinOrchestrator | None = None
        self.eval_loader = None
        self.round_rows: list[dict[str, Any]] = []
        self.resume_checkpoint: dict[str, Any] | None = None

    def setup(self) -> None:
        cfg = self.config
        set_seed(cfg.experiment.seed)
        if cfg.experiment.resume_from_round is not None:
            self.resume_checkpoint = self._load_resume_checkpoint()
            self.metrics.prune_after_round(cfg.experiment.resume_from_round)

        self.logger.info("Preparing Digital Twin data from %s", cfg.data.data_path)
        self.data_bundle = prepare_tabular_data(
            cfg.data.data_path,
            max_samples=cfg.data.max_samples,
            test_ratio=cfg.data.test_ratio,
            seed=cfg.experiment.seed,
            standardize_features=cfg.data.standardize_features,
            distribution_dir=cfg.data.distribution_dir,
        )
        self.logger.info(
            "Dataset prepared: train=%d test=%d split_source=%s task=%s outputs=%d",
            len(self.data_bundle.train_x),
            len(self.data_bundle.test_x),
            self.data_bundle.split_source,
            self.data_bundle.target.task_type,
            self.data_bundle.target.output_dim,
        )

        self.partition_pack = self._load_partition_from_distribution_dir()
        if self.partition_pack is None:
            self.partition_pack = build_partition_with_retry(
                self.data_bundle.train_partition_labels,
                cfg.experiment.num_clients,
                cfg,
                cfg.experiment.seed,
            )
        partition = self.partition_pack["partition"]
        self._save_partition_artifacts(partition)

        model_template = build_lcsmc_net(self.data_bundle.train_x.shape[1], self.data_bundle.target.output_dim, cfg)
        self.server = FLServer(
            global_model=copy.deepcopy(model_template),
            num_generator_labels=self._num_generator_labels(),
            feature_dim=self.data_bundle.train_x.shape[1],
            task_type=self.data_bundle.target.task_type,
            cfg=cfg,
            device=self.device,
        )

        loaders = build_client_dataloaders(
            self.data_bundle.train_dataset,
            partition,
            cfg.training.batch_size,
            cfg.data.num_workers,
            cfg.data.pin_memory and self.device.type == "cuda",
            shuffle=True,
        )
        self.clients = {}
        for cid, loader in loaders.items():
            hist = self._label_hist_for_client(partition[cid])
            coverage = label_coverage(partition[cid], self.data_bundle.train_partition_labels)
            self.clients[cid] = FLClient(
                client_id=cid,
                model_template=model_template,
                loader=loader,
                task_type=self.data_bundle.target.task_type,
                num_generator_labels=self._num_generator_labels(),
                cfg=cfg,
                device=self.device,
                label_hist=hist,
                label_coverage=coverage,
            )

        self.eval_loader = build_global_eval_dataloader(
            self.data_bundle.test_dataset,
            cfg.training.eval_batch_size,
            cfg.data.num_workers,
            cfg.data.pin_memory and self.device.type == "cuda",
        )
        self.dt_orchestrator = DigitalTwinOrchestrator(cfg, seed=cfg.experiment.seed + cfg.experiment.num_clients)
        if self.resume_checkpoint is not None:
            self._restore_from_checkpoint(self.resume_checkpoint)

    def run(self) -> dict[str, Any]:
        if self.server is None:
            self.setup()
        assert self.server is not None
        assert self.dt_orchestrator is not None
        assert self.data_bundle is not None
        assert self.eval_loader is not None

        start_time = time.time()
        start_round = (self.config.experiment.resume_from_round or 0) + 1
        for round_idx in range(start_round, self.config.experiment.rounds + 1):
            self.logger.info("Starting round %03d/%03d", round_idx, self.config.experiment.rounds)
            round_start = time.time()
            client_states = self._build_client_twin_states()
            selected_client_ids, aggregation_window = self.dt_orchestrator.select_clients_and_window(client_states)
            local_epochs = self._local_epochs_for_window(aggregation_window)
            payloads = self._train_selected_clients(selected_client_ids, local_epochs)
            aggregation = self.server.aggregate(payloads, round_idx)

            if self.config.evaluation.eval_every_round:
                metrics = evaluate_global_model(
                    self.server.global_model,
                    self.eval_loader,
                    task_type=self.data_bundle.target.task_type,
                    threshold=self.config.evaluation.threshold,
                    device=self.device,
                    label_names=self.data_bundle.target.label_names,
                )
                reward = self._reward(metrics.f1_macro)
                self.dt_orchestrator.push_transition(
                    {
                        "round_idx": int(round_idx),
                        "selected_clients": selected_client_ids,
                        "aggregation_window": int(aggregation_window),
                        "f1_macro": float(metrics.f1_macro),
                        "reward": float(reward),
                    }
                )
                extra = {
                    "selected_clients": selected_client_ids,
                    "num_selected_clients": int(len(selected_client_ids)),
                    "aggregation_window": int(aggregation_window),
                    "local_epochs": int(local_epochs),
                    "mean_local_loss": float(np.mean([p["local_loss"] for p in payloads])) if payloads else 0.0,
                    "round_time_actual_seconds": time.time() - round_start,
                    "eval_scope": "global_test",
                    "eval_samples": int(len(self.data_bundle.test_dataset)),
                    "encoder_weights": aggregation.get("encoder_weights", []),
                    "classifier_weights": aggregation.get("classifier_weights", []),
                    "reward": float(reward),
                }
                self.metrics.log_round_metrics(round_idx, metrics, extra=extra)
                if self.config.evaluation.save_classification_report:
                    self.metrics.save_classification_report(round_idx, metrics)
                if self.config.evaluation.save_confusion_matrix:
                    self.metrics.save_confusion_matrix(round_idx, metrics)
                if self._should_checkpoint():
                    self.checkpoints.save_server_checkpoint(
                        round_idx=round_idx,
                        server=self.server,
                        metrics=metrics,
                        config=self.config,
                        client_runtime_states=self._client_runtime_states(),
                        aggregation=aggregation,
                    )
                self.round_rows.append({"round_idx": round_idx, **metrics.scalar_dict(), **to_jsonable(extra)})
                self.logger.info(
                    "Finished round %03d | test_loss=%.6f | macro_f1=%.6f | selected=%s",
                    round_idx,
                    metrics.loss,
                    metrics.f1_macro,
                    ",".join(map(str, selected_client_ids)),
                )
            else:
                self.logger.info("Finished round %03d | evaluation skipped", round_idx)

        final_metrics = evaluate_global_model(
            self.server.global_model,
            self.eval_loader,
            task_type=self.data_bundle.target.task_type,
            threshold=self.config.evaluation.threshold,
            device=self.device,
            label_names=self.data_bundle.target.label_names,
        )
        summary = {
            "experiment": self.config.experiment.name,
            "method": "digital_twin_frl",
            "num_clients": self.config.experiment.num_clients,
            "rounds": self.config.experiment.rounds,
            "evaluation_records": self._count_evaluation_records(),
            "resumed_from_round": self.config.experiment.resume_from_round,
            "device": str(self.device),
            "elapsed_sec": time.time() - start_time,
            "output_dir": str(self.output_dir),
            "data_protocol": "global_train_test_before_partition_v1",
            "test_metrics": final_metrics.scalar_dict(),
            "distribution_dir": str(self._distribution_dir()),
        }
        if self.round_rows:
            summary.update(self.round_rows[-1])
        save_results_summary(summary, self.output_dir)
        if self.config.outputs.save_plots:
            from reporting.plots import plot_round_metrics

            plot_round_metrics(self.metrics.round_csv, self.output_dir / "plots" / f"clients_{self.config.experiment.num_clients}")
        return summary

    def _train_selected_clients(self, selected_client_ids: list[int], local_epochs: int) -> list[dict[str, Any]]:
        assert self.server is not None
        global_state = self.server.get_global_state()
        global_generator = self.server.get_global_generator_state()
        payloads = []
        for cid in selected_client_ids:
            client = self.clients[int(cid)]
            client.set_global_weights(global_state)
            client.set_global_generator(global_generator)
            payloads.append(client.local_train(local_epochs=local_epochs))
        return payloads

    def _build_client_twin_states(self) -> list[ClientTwinState]:
        assert self.data_bundle is not None
        global_label_count = max(1, len(np.unique(self.data_bundle.train_partition_labels)))
        states = []
        for cid, client in self.clients.items():
            coverage_ratio = len(client.label_coverage) / global_label_count
            estimated_bandwidth = 1.0 / (1.0 + math.log1p(max(1, client.num_samples)))
            estimated_compute = 1.0 / (1.0 + float(client.moving_loss))
            states.append(
                ClientTwinState(
                    client_id=int(cid),
                    num_samples=int(client.num_samples),
                    label_coverage_ratio=float(coverage_ratio),
                    moving_local_loss=float(client.moving_loss),
                    estimated_bandwidth=float(estimated_bandwidth),
                    estimated_compute_score=float(estimated_compute),
                )
            )
        return states

    def _label_hist_for_client(self, indices: np.ndarray) -> np.ndarray:
        assert self.data_bundle is not None
        if self.data_bundle.target.task_type == "multilabel":
            return self.data_bundle.train_y[indices].sum(axis=0).astype(np.float64)
        return np.bincount(
            self.data_bundle.train_y[indices].astype(int),
            minlength=self._num_generator_labels(),
        ).astype(np.float64)

    def _num_generator_labels(self) -> int:
        assert self.data_bundle is not None
        if self.data_bundle.target.task_type == "binary":
            return max(2, self.data_bundle.target.num_classes)
        return max(1, self.data_bundle.target.num_classes)

    def _local_epochs_for_window(self, aggregation_window: int) -> int:
        return max(1, min(int(aggregation_window), int(self.config.training.local_epochs_base) + 2))

    def _reward(self, f1_macro: float) -> float:
        cfg = self.config.digital_twin
        return float(cfg.reward_lambda * (cfg.reward_base ** (float(f1_macro) - cfg.target_accuracy_for_reward)) - 1.0)

    def _should_checkpoint(self) -> bool:
        return bool(self.config.outputs.save_checkpoints and self.config.evaluation.checkpoint_every_round)

    def _client_runtime_states(self) -> dict[int, dict[str, Any]]:
        return {cid: client.runtime_state() for cid, client in self.clients.items()}

    def _load_resume_checkpoint(self) -> dict[str, Any]:
        resume_round = self.config.experiment.resume_from_round
        assert resume_round is not None
        checkpoint = self.checkpoints.load_server_checkpoint(
            self.config.experiment.num_clients,
            resume_round,
            map_location="cpu",
        )
        self._validate_resume_checkpoint(checkpoint)
        self.logger.info("Loaded Digital Twin checkpoint from round %03d.", resume_round)
        return checkpoint

    def _validate_resume_checkpoint(self, checkpoint: dict[str, Any]) -> None:
        resume_round = self.config.experiment.resume_from_round
        if int(checkpoint.get("round_idx", -1)) != int(resume_round):
            raise ValueError(f"Checkpoint round mismatch: {checkpoint.get('round_idx')} != {resume_round}")
        if int(checkpoint.get("num_clients", -1)) != int(self.config.experiment.num_clients):
            raise ValueError("Checkpoint num_clients does not match current config.")
        if int(checkpoint.get("random_seed", -1)) != int(self.config.experiment.seed):
            raise ValueError("Checkpoint random_seed does not match current config.")
        if checkpoint.get("data_protocol") != "global_train_test_before_partition_v1":
            raise ValueError("Checkpoint was not created with the current train/test-before-partition protocol.")
        snapshot = checkpoint.get("config_snapshot", {})
        self._require_snapshot_value(snapshot, ("training", "batch_size"), self.config.training.batch_size)
        self._require_snapshot_value(snapshot, ("training", "local_epochs_base"), self.config.training.local_epochs_base)
        self._require_snapshot_value(snapshot, ("data", "test_ratio"), self.config.data.test_ratio)
        self._require_snapshot_value(snapshot, ("data", "max_samples"), self.config.data.max_samples)
        self._require_snapshot_value(snapshot, ("partition", "dirichlet_alpha"), self.config.partition.dirichlet_alpha)
        self._require_snapshot_value(snapshot, ("partition", "min_client_samples"), self.config.partition.min_client_samples)
        self._require_snapshot_value(snapshot, ("model", "base_channels"), self.config.model.base_channels)
        self._require_snapshot_value(snapshot, ("model", "dropout"), self.config.model.dropout)

    @staticmethod
    def _require_snapshot_value(snapshot: dict[str, Any], path: tuple[str, ...], expected: Any) -> None:
        current: Any = snapshot
        for key in path:
            if not isinstance(current, dict) or key not in current:
                return
            current = current[key]
        if current != expected:
            dotted = ".".join(path)
            raise ValueError(f"Checkpoint config mismatch for {dotted}: {current!r} != {expected!r}")

    def _restore_from_checkpoint(self, checkpoint: dict[str, Any]) -> None:
        assert self.server is not None
        self.server.load_checkpoint_state(checkpoint)
        raw_states = checkpoint.get("client_runtime_states") or {}
        for key, state in raw_states.items():
            cid = int(key)
            if cid in self.clients and isinstance(state, dict):
                self.clients[cid].restore_runtime_state(state)
        self.logger.info("Restored server and %d client runtime states from checkpoint.", len(raw_states))

    def _distribution_dir(self) -> Path:
        if self.config.data.distribution_dir:
            root = resolve_project_path(self.config.data.distribution_dir)
            scenario = root / f"clients_{self.config.experiment.num_clients}"
            if (scenario / "client_train_indices.npz").exists() or (not (root / "client_train_indices.npz").exists() and scenario.exists()):
                return scenario
            return root
        return (
            self.output_dir
            / "distribution"
            / f"seed_{self.config.experiment.seed}"
            / f"test_ratio_{self.config.data.test_ratio:.2f}"
            / f"dirichlet_alpha_{self.config.partition.dirichlet_alpha}"
            / f"clients_{self.config.experiment.num_clients}"
        )

    def _load_partition_from_distribution_dir(self) -> dict[str, Any] | None:
        if not self.config.data.distribution_dir:
            return None
        assert self.data_bundle is not None
        root = self._distribution_dir()
        partition_path = root / "client_train_indices.npz"
        if not partition_path.exists():
            return None
        loaded = np.load(partition_path)
        partition = [
            loaded[f"client_{cid:03d}"].astype(np.int64)
            for cid in range(self.config.experiment.num_clients)
            if f"client_{cid:03d}" in loaded.files
        ]
        if len(partition) != self.config.experiment.num_clients:
            raise ValueError(f"Distribution partition has {len(partition)} clients; expected {self.config.experiment.num_clients}.")
        flat = np.concatenate(partition) if partition else np.array([], dtype=np.int64)
        if len(flat) == 0 or flat.min() < 0 or flat.max() >= len(self.data_bundle.train_x):
            raise ValueError(f"Distribution partition at {partition_path} has indices outside train dataset.")
        integrity = compute_partition_integrity(partition, len(self.data_bundle.train_x))
        if not integrity["covers_all"] or integrity["duplicate_count"] != 0:
            raise ValueError(f"Invalid distribution partition at {partition_path}: {integrity}")
        self.logger.info("Loaded train partition from shared distribution artifact: %s", partition_path)
        return {
            "partition": partition,
            "integrity": integrity,
            "repaired_clients": [],
            "seed": self.config.experiment.seed,
            "attempt": -1,
            "source": "loaded_distribution",
        }

    def _save_partition_artifacts(self, partition: list[np.ndarray]) -> None:
        assert self.data_bundle is not None
        assert self.partition_pack is not None
        metrics_root = self.output_dir / "metrics" / f"clients_{self.config.experiment.num_clients}"
        metrics_root.mkdir(parents=True, exist_ok=True)
        pd.DataFrame([self.partition_pack["integrity"]]).to_csv(metrics_root / "partition_integrity.csv", index=False)
        partition_stats(partition, self.data_bundle.train_partition_labels).to_csv(metrics_root / "client_split_summary.csv", index=False)
        pd.DataFrame(
            [
                {
                    "split": "train",
                    "num_samples": int(len(self.data_bundle.train_x)),
                    "source": self.data_bundle.split_source,
                    "test_ratio": float(self.config.data.test_ratio),
                    "seed": int(self.config.experiment.seed),
                },
                {
                    "split": "test",
                    "num_samples": int(len(self.data_bundle.test_x)),
                    "source": self.data_bundle.split_source,
                    "test_ratio": float(self.config.data.test_ratio),
                    "seed": int(self.config.experiment.seed),
                },
            ]
        ).to_csv(metrics_root / "global_train_test_split_summary.csv", index=False)

        distribution_dir = self._distribution_dir()
        distribution_dir.mkdir(parents=True, exist_ok=True)
        np.save(distribution_dir / "global_train_indices.npy", self.data_bundle.train_indices)
        np.save(distribution_dir / "global_test_indices.npy", self.data_bundle.test_indices)
        np.savez_compressed(distribution_dir / "client_train_indices.npz", **{f"client_{cid:03d}": idx for cid, idx in enumerate(partition)})
        partition_stats(partition, self.data_bundle.train_partition_labels).to_csv(distribution_dir / "client_train_split_summary.csv", index=False)
        pd.DataFrame([self.partition_pack["integrity"]]).to_csv(distribution_dir / "partition_integrity.csv", index=False)
        pd.DataFrame(
            [
                {
                    "data_path": self.config.data.data_path,
                    "num_clients": int(self.config.experiment.num_clients),
                    "train_samples": int(len(self.data_bundle.train_x)),
                    "test_samples": int(len(self.data_bundle.test_x)),
                    "test_ratio": float(self.config.data.test_ratio),
                    "seed": int(self.config.experiment.seed),
                    "partition_seed": int(self.partition_pack.get("seed", self.config.experiment.seed)),
                    "partition_attempt": int(self.partition_pack.get("attempt", 0)),
                    "dirichlet_alpha": float(self.config.partition.dirichlet_alpha),
                    "split_source": self.data_bundle.split_source,
                    "data_protocol": "global_train_test_before_partition_v1",
                }
            ]
        ).to_csv(distribution_dir / "metadata.csv", index=False)

    def _count_evaluation_records(self) -> int:
        if self.metrics.round_csv.exists():
            return int(len(pd.read_csv(self.metrics.round_csv)))
        return len(self.round_rows)


class DigitalTwinExperiment:
    def __init__(self, config: DigitalTwinConfig) -> None:
        self.config = config

    def run(self) -> dict[str, Any]:
        return DigitalTwinFederatedOrchestrator(self.config).run()
