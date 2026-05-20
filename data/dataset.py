from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from torch.utils.data import Dataset

from config.paths import resolve_project_path

from .preprocessing import load_dataframe
from .schema import TargetBundle, build_targets, infer_label_columns, numeric_feature_columns


class RoadFLDataset(Dataset):
    def __init__(self, x: np.ndarray, y: np.ndarray, task_type: str) -> None:
        self.x = x.astype(np.float32)
        self.y = y
        self.task_type = task_type

    def __len__(self) -> int:
        return len(self.x)

    def __getitem__(self, idx: int):
        x = torch.from_numpy(self.x[idx]).float()
        if self.task_type == "multilabel":
            y = torch.from_numpy(self.y[idx].astype(np.float32)).float()
        elif self.task_type == "binary":
            y = torch.tensor(float(self.y[idx]), dtype=torch.float32)
        else:
            y = torch.tensor(int(self.y[idx]), dtype=torch.long)
        return x, y


@dataclass
class TabularDataBundle:
    train_dataset: RoadFLDataset
    test_dataset: RoadFLDataset
    train_x: np.ndarray
    test_x: np.ndarray
    train_y: np.ndarray
    test_y: np.ndarray
    train_partition_labels: np.ndarray
    test_partition_labels: np.ndarray
    train_indices: np.ndarray
    test_indices: np.ndarray
    target: TargetBundle
    feature_columns: list[str]
    scaler: StandardScaler | None
    split_source: str
    summary: dict[str, Any]


def _split_indices(labels: np.ndarray, *, test_ratio: float, seed: int) -> tuple[np.ndarray, np.ndarray]:
    idx = np.arange(len(labels), dtype=np.int64)
    counts = pd.Series(labels).value_counts()
    n_classes = int(len(counts))
    n_test = int(np.ceil(len(idx) * float(test_ratio)))
    n_train = int(len(idx) - n_test)
    can_stratify = len(counts) > 0 and counts.min() >= 2 and n_test >= n_classes and n_train >= n_classes
    stratify = labels if can_stratify else None
    train_idx, test_idx = train_test_split(idx, test_size=float(test_ratio), random_state=int(seed), shuffle=True, stratify=stratify)
    if set(train_idx.tolist()) & set(test_idx.tolist()):
        raise RuntimeError("Leakage detected in global train/test split.")
    return np.sort(train_idx.astype(np.int64)), np.sort(test_idx.astype(np.int64))


def _load_split_indices(distribution_dir: str | Path | None, n_samples: int) -> tuple[np.ndarray, np.ndarray] | None:
    if distribution_dir is None:
        return None
    root = resolve_project_path(distribution_dir)
    train_path = root / "global_train_indices.npy"
    test_path = root / "global_test_indices.npy"
    if not train_path.exists() or not test_path.exists():
        return None
    train_idx = np.load(train_path).astype(np.int64)
    test_idx = np.load(test_path).astype(np.int64)
    if len(train_idx) == 0 or len(test_idx) == 0:
        raise ValueError(f"Distribution split at {root} has empty train/test indices.")
    if train_idx.min() < 0 or test_idx.min() < 0 or train_idx.max() >= n_samples or test_idx.max() >= n_samples:
        raise ValueError(f"Distribution split at {root} does not match loaded dataset size {n_samples}.")
    train_set = set(train_idx.tolist())
    test_set = set(test_idx.tolist())
    if train_set & test_set:
        raise ValueError(f"Distribution split at {root} has train/test overlap.")
    if len(train_set) + len(test_set) != n_samples:
        raise ValueError(f"Distribution split at {root} does not cover all loaded samples exactly once.")
    return np.sort(train_idx), np.sort(test_idx)


def _label_distribution(target: TargetBundle, y: np.ndarray) -> dict[str, int]:
    if target.task_type == "multilabel":
        counts = y.sum(axis=0).astype(np.int64)
        return {target.label_names[i]: int(counts[i]) for i in range(len(target.label_names))}
    counts = pd.Series(y.astype(int)).value_counts().sort_index()
    return {str(k): int(v) for k, v in counts.items()}


def prepare_tabular_data(
    data_path: str,
    *,
    max_samples: int | None,
    test_ratio: float,
    seed: int,
    standardize_features: bool,
    distribution_dir: str | Path | None = None,
) -> TabularDataBundle:
    df = load_dataframe(resolve_project_path(data_path), max_samples=max_samples)
    schema = infer_label_columns(df)
    target = build_targets(df, schema)
    loaded_split = _load_split_indices(distribution_dir, len(df))
    if loaded_split is None:
        train_idx, test_idx = _split_indices(target.partition_labels, test_ratio=test_ratio, seed=seed)
        split_source = "generated"
    else:
        train_idx, test_idx = loaded_split
        split_source = "loaded_distribution"

    feature_columns = numeric_feature_columns(df, target.label_columns)
    raw_x = df[feature_columns].apply(pd.to_numeric, errors="coerce").fillna(0.0).to_numpy(dtype=np.float32)
    scaler = StandardScaler() if standardize_features else None
    if scaler is not None:
        train_x = scaler.fit_transform(raw_x[train_idx]).astype(np.float32)
        test_x = scaler.transform(raw_x[test_idx]).astype(np.float32)
    else:
        train_x = raw_x[train_idx].astype(np.float32)
        test_x = raw_x[test_idx].astype(np.float32)

    train_y = target.y[train_idx]
    test_y = target.y[test_idx]
    train_partition_labels = target.partition_labels[train_idx]
    test_partition_labels = target.partition_labels[test_idx]
    summary = {
        "num_samples": int(len(df)),
        "train_samples": int(len(train_idx)),
        "test_samples": int(len(test_idx)),
        "test_ratio": float(test_ratio),
        "seed": int(seed),
        "split_source": split_source,
        "task_type": target.task_type,
        "num_features": int(train_x.shape[1]),
        "num_outputs": int(target.output_dim),
        "num_classes": int(target.num_classes),
        "label_names": target.label_names,
        "train_label_distribution": _label_distribution(target, train_y),
        "test_label_distribution": _label_distribution(target, test_y),
    }
    return TabularDataBundle(
        train_dataset=RoadFLDataset(train_x, train_y, target.task_type),
        test_dataset=RoadFLDataset(test_x, test_y, target.task_type),
        train_x=train_x,
        test_x=test_x,
        train_y=train_y,
        test_y=test_y,
        train_partition_labels=train_partition_labels,
        test_partition_labels=test_partition_labels,
        train_indices=train_idx,
        test_indices=test_idx,
        target=target,
        feature_columns=feature_columns,
        scaler=scaler,
        split_source=split_source,
        summary=summary,
    )

