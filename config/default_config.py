from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any


@dataclass
class ExperimentConfig:
    name: str = "digital_twin_frl_lcsmc"
    num_clients: int = 10
    rounds: int = 100
    seed: int = 42
    device: str = "auto"
    resume_from_round: int | None = None


@dataclass
class DataConfig:
    data_path: str = "./datasets/road_multi_label.csv"
    test_ratio: float = 0.2
    distribution_dir: str | None = None
    num_workers: int = 0
    pin_memory: bool = True
    max_samples: int | None = None
    standardize_features: bool = True


@dataclass
class PartitionConfig:
    strategy: str = "dirichlet"
    dirichlet_alpha: float = 0.5
    min_client_samples: int = 1
    partition_retry_attempts: int = 30
    rebalance_tolerance_ratio: float = 0.20


@dataclass
class ModelConfig:
    classifier: str = "LCSMCNet"
    base_channels: int = 32
    dropout: float = 0.2


@dataclass
class TrainingConfig:
    batch_size: int = 256
    eval_batch_size: int = 2048
    local_epochs_base: int = 1
    learning_rate: float = 0.001
    optimizer: str = "adam"
    weight_decay: float = 0.0
    prune_amount: float = 0.15
    prune_lambda: float = 1e-5
    forward_alpha: float = 0.7
    reverse_beta: float = 0.7
    distill_temperature: float = 2.0


@dataclass
class DigitalTwinRLConfig:
    selection_fraction: float = 0.5
    epsilon_greedy: float = 0.1
    ddpg_window_min: int = 2
    ddpg_window_max: int = 10
    replay_buffer_size: int = 10000
    target_accuracy_for_reward: float = 0.99
    reward_lambda: float = 1.05
    reward_base: float = 1.05
    discount_gamma: float = 0.8


@dataclass
class GeneratorConfig:
    latent_dim: int = 32
    hidden_dim: int = 128
    synthetic_batch_size: int = 256


@dataclass
class EvaluationConfig:
    threshold: float = 0.5
    eval_every_round: bool = True
    checkpoint_every_round: bool = True
    save_confusion_matrix: bool = True
    save_classification_report: bool = True


@dataclass
class OutputsConfig:
    output_dir: str = "./outputs/digital_twin"
    save_checkpoints: bool = True
    save_metrics: bool = True
    save_plots: bool = True
    overwrite_metrics: bool = True


@dataclass
class DigitalTwinConfig:
    experiment: ExperimentConfig = field(default_factory=ExperimentConfig)
    data: DataConfig = field(default_factory=DataConfig)
    partition: PartitionConfig = field(default_factory=PartitionConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)
    digital_twin: DigitalTwinRLConfig = field(default_factory=DigitalTwinRLConfig)
    generator: GeneratorConfig = field(default_factory=GeneratorConfig)
    evaluation: EvaluationConfig = field(default_factory=EvaluationConfig)
    outputs: OutputsConfig = field(default_factory=OutputsConfig)

    def validate(self) -> None:
        if self.experiment.num_clients not in {10, 20, 50}:
            raise ValueError("experiment.num_clients must be one of {10, 20, 50}")
        if self.experiment.rounds < 1:
            raise ValueError("experiment.rounds must be >= 1")
        if self.experiment.resume_from_round is not None:
            if self.experiment.resume_from_round < 1:
                raise ValueError("experiment.resume_from_round must be >= 1")
            if self.experiment.resume_from_round >= self.experiment.rounds:
                raise ValueError("experiment.resume_from_round must be smaller than experiment.rounds")
        if not (0.0 < float(self.data.test_ratio) < 1.0):
            raise ValueError("data.test_ratio must be in (0, 1)")
        if self.training.local_epochs_base < 1:
            raise ValueError("training.local_epochs_base must be >= 1")
        if self.training.batch_size < 1 or self.training.eval_batch_size < 1:
            raise ValueError("batch sizes must be >= 1")
        if not (0.0 < self.digital_twin.selection_fraction <= 1.0):
            raise ValueError("digital_twin.selection_fraction must be in (0, 1]")
        if self.digital_twin.ddpg_window_min < 1 or self.digital_twin.ddpg_window_max < self.digital_twin.ddpg_window_min:
            raise ValueError("invalid DDPG aggregation window range")

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)

    def output_root(self) -> Path:
        return Path(self.outputs.output_dir)

