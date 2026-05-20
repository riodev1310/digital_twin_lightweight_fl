from __future__ import annotations

from typing import Any

import numpy as np


def dirichlet_partition_indices(labels: np.ndarray, num_clients: int, alpha: float = 0.5, random_state: int = 42) -> list[np.ndarray]:
    rng = np.random.default_rng(random_state)
    labels = np.asarray(labels)
    clients: list[list[int]] = [[] for _ in range(num_clients)]
    for label in np.unique(labels):
        idx = np.where(labels == label)[0]
        rng.shuffle(idx)
        proportions = rng.dirichlet(np.repeat(alpha, num_clients))
        cuts = (np.cumsum(proportions) * len(idx)).astype(int)[:-1]
        for cid, split in enumerate(np.split(idx, cuts)):
            clients[cid].extend(split.astype(int).tolist())
    out = [np.array(c, dtype=np.int64) for c in clients]
    for arr in out:
        rng.shuffle(arr)
    return out


def compute_partition_integrity(partition: list[np.ndarray], n_total: int) -> dict[str, int | bool]:
    flat = np.concatenate(partition) if partition else np.array([], dtype=np.int64)
    uniq = np.unique(flat)
    return {
        "total_indices": int(len(flat)),
        "unique_indices": int(len(uniq)),
        "covers_all": bool(len(flat) == n_total and len(uniq) == n_total),
        "duplicate_count": int(len(flat) - len(uniq)),
    }


def _enforce_min_samples(partition: list[np.ndarray], min_samples: int, random_state: int) -> tuple[list[np.ndarray], list[int]]:
    rng = np.random.default_rng(random_state)
    buckets = [arr.astype(np.int64).tolist() for arr in partition]
    repaired: list[int] = []
    for cid, bucket in enumerate(buckets):
        while len(bucket) < min_samples:
            sizes = np.array([len(x) for x in buckets], dtype=np.int64)
            donors = np.where(sizes > min_samples)[0]
            if len(donors) == 0:
                raise ValueError("Not enough samples to satisfy min_client_samples for all clients.")
            donor = int(donors[np.argmax(sizes[donors])])
            pos = int(rng.integers(0, len(buckets[donor])))
            bucket.append(int(buckets[donor].pop(pos)))
            if cid not in repaired:
                repaired.append(cid)
    out = [np.array(c, dtype=np.int64) for c in buckets]
    for arr in out:
        rng.shuffle(arr)
    return out, repaired


def _rebalance(partition: list[np.ndarray], tolerance_ratio: float, random_state: int, max_moves: int = 200000) -> list[np.ndarray]:
    rng = np.random.default_rng(random_state)
    buckets = [arr.astype(np.int64).tolist() for arr in partition]
    total = sum(len(b) for b in buckets)
    target = total / max(1, len(buckets))
    moves = 0
    while moves < max_moves:
        sizes = np.array([len(b) for b in buckets], dtype=np.int64)
        hi = int(np.argmax(sizes))
        lo = int(np.argmin(sizes))
        if sizes[hi] - sizes[lo] <= max(1, int(tolerance_ratio * target)):
            break
        buckets[lo].append(int(buckets[hi].pop()))
        moves += 1
    out = [np.array(c, dtype=np.int64) for c in buckets]
    for arr in out:
        rng.shuffle(arr)
    return out


def build_partition_with_retry(labels: np.ndarray, num_clients: int, cfg, seed: int) -> dict[str, Any]:
    best: dict[str, Any] | None = None
    best_score = -1e18
    n_total = len(labels)
    for attempt in range(cfg.partition.partition_retry_attempts):
        attempt_seed = int(seed + num_clients * 1000 + attempt)
        raw = dirichlet_partition_indices(labels, num_clients, cfg.partition.dirichlet_alpha, attempt_seed)
        try:
            valid, repaired = _enforce_min_samples(raw, cfg.partition.min_client_samples, attempt_seed)
        except ValueError:
            continue
        balanced = _rebalance(valid, cfg.partition.rebalance_tolerance_ratio, attempt_seed)
        integrity = compute_partition_integrity(balanced, n_total)
        if not integrity["covers_all"] or integrity["duplicate_count"] != 0:
            continue
        sizes = np.array([len(x) for x in balanced], dtype=np.float64)
        spread = float((sizes.max() - sizes.min()) / max(sizes.mean(), 1.0))
        score = 1.0 - spread - 0.02 * len(repaired)
        if score > best_score:
            best_score = score
            best = {
                "partition": balanced,
                "integrity": integrity,
                "repaired_clients": repaired,
                "seed": attempt_seed,
                "attempt": attempt,
                "score": score,
                "source": "generated",
            }
            if spread <= cfg.partition.rebalance_tolerance_ratio:
                break
    if best is None:
        raise RuntimeError(f"Cannot produce valid partition for {num_clients} clients")
    return best

