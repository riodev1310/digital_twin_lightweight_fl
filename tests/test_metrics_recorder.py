import numpy as np

from evaluation.metrics import EvaluationResult
from reporting import MetricsRecorder


def test_metrics_recorder_writes_csv_jsonl_report_and_confusion_matrix(tmp_path) -> None:
    metrics = EvaluationResult(
        loss=0.1,
        accuracy=0.9,
        precision=0.8,
        recall=0.7,
        f1=0.75,
        precision_macro=0.8,
        recall_macro=0.7,
        f1_macro=0.75,
        precision_micro=0.9,
        recall_micro=0.9,
        f1_micro=0.9,
        weighted_f1=0.85,
        classification_report={"accuracy": 0.9},
        confusion_matrix=np.array([[8, 1], [1, 10]]),
    )
    recorder = MetricsRecorder(tmp_path, num_clients=10, overwrite=True)
    recorder.log_round_metrics(1, metrics, extra={"eval_scope": "global_test"})
    recorder.save_classification_report(1, metrics)
    recorder.save_confusion_matrix(1, metrics)
    root = tmp_path / "metrics" / "clients_10"
    assert (root / "round_metrics.csv").exists()
    assert (root / "round_metrics.jsonl").exists()
    assert (root / "classification_reports" / "round_001.json").exists()
    assert (root / "confusion_matrices" / "round_001.npy").exists()
    assert (root / "confusion_matrices" / "round_001.csv").exists()
    assert (root / "confusion_matrices" / "round_001.png").exists()
