import numpy as np

from config.default_config import DigitalTwinConfig
from partition import build_partition_with_retry, compute_partition_integrity


def test_partition_has_no_loss_or_duplicates() -> None:
    cfg = DigitalTwinConfig()
    cfg.experiment.num_clients = 10
    cfg.partition.min_client_samples = 1
    labels = np.tile(np.arange(5), 40)
    pack = build_partition_with_retry(labels, 10, cfg, seed=42)
    integrity = compute_partition_integrity(pack["partition"], len(labels))
    assert integrity["covers_all"] is True
    assert integrity["duplicate_count"] == 0
    assert all(len(idx) > 0 for idx in pack["partition"])
