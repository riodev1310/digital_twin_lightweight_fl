from __future__ import annotations

import numpy as np
import pandas as pd


def label_coverage(indices: np.ndarray, labels: np.ndarray) -> list[int]:
    idx = np.asarray(indices, dtype=np.int64)
    if len(idx) == 0:
        return []
    return sorted(np.unique(labels[idx]).astype(int).tolist())


def partition_stats(partition: list[np.ndarray], labels: np.ndarray) -> pd.DataFrame:
    global_labels = set(np.unique(labels).astype(int).tolist())
    rows = []
    for cid, idx in enumerate(partition):
        local = set(np.unique(labels[idx]).astype(int).tolist()) if len(idx) else set()
        missing = sorted(global_labels - local)
        rows.append(
            {
                "client_id": int(cid),
                "num_samples": int(len(idx)),
                "num_labels_present": int(len(local)),
                "coverage_ratio": float(len(local) / max(1, len(global_labels))),
                "missing_labels": ",".join(map(str, missing)),
            }
        )
    return pd.DataFrame(rows)

