from __future__ import annotations

import numpy as np
from torch.utils.data import DataLoader, Subset

from .dataset import RoadFLDataset


def build_client_dataloaders(
    dataset: RoadFLDataset,
    partition: list[np.ndarray],
    batch_size: int,
    num_workers: int,
    pin_memory: bool,
    *,
    shuffle: bool = True,
) -> dict[int, DataLoader]:
    return {
        cid: DataLoader(
            Subset(dataset, idx.astype(int).tolist()),
            batch_size=batch_size,
            shuffle=shuffle,
            num_workers=num_workers,
            pin_memory=pin_memory,
            drop_last=False,
        )
        for cid, idx in enumerate(partition)
    }


def build_global_eval_dataloader(
    dataset: RoadFLDataset,
    batch_size: int,
    num_workers: int,
    pin_memory: bool,
) -> DataLoader:
    return DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=pin_memory, drop_last=False)

