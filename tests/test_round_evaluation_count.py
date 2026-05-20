from pathlib import Path

import pandas as pd

from evaluation.metrics import EvaluationResult
from reporting import MetricsRecorder


def test_two_rounds_produce_two_evaluation_records(tmp_path: Path) -> None:
    recorder = MetricsRecorder(tmp_path, num_clients=10, overwrite=True)
    metrics = EvaluationResult(
        loss=0.1,
        accuracy=1.0,
        precision=1.0,
        recall=1.0,
        f1=1.0,
        precision_macro=1.0,
        recall_macro=1.0,
        f1_macro=1.0,
        precision_micro=1.0,
        recall_micro=1.0,
        f1_micro=1.0,
        weighted_f1=1.0,
        classification_report={},
        confusion_matrix=__import__("numpy").eye(2),
    )
    recorder.log_round_metrics(1, metrics)
    recorder.log_round_metrics(2, metrics)
    df = pd.read_csv(tmp_path / "metrics" / "clients_10" / "round_metrics.csv")
    assert len(df) == 2
