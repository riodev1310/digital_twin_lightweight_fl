from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, precision_recall_fscore_support


@dataclass
class EvaluationResult:
    loss: float
    accuracy: float
    precision: float
    recall: float
    f1: float
    precision_macro: float
    recall_macro: float
    f1_macro: float
    precision_micro: float
    recall_micro: float
    f1_micro: float
    weighted_f1: float
    classification_report: dict[str, Any]
    confusion_matrix: np.ndarray

    def scalar_dict(self) -> dict[str, float]:
        return {
            "loss": float(self.loss),
            "accuracy": float(self.accuracy),
            "precision": float(self.precision),
            "recall": float(self.recall),
            "f1": float(self.f1),
            "precision_macro": float(self.precision_macro),
            "recall_macro": float(self.recall_macro),
            "f1_macro": float(self.f1_macro),
            "precision_micro": float(self.precision_micro),
            "recall_micro": float(self.recall_micro),
            "f1_micro": float(self.f1_micro),
            "weighted_f1": float(self.weighted_f1),
        }


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray, *, loss: float, label_names: list[str], task_type: str) -> EvaluationResult:
    if task_type == "multilabel":
        p_macro, r_macro, f_macro, _ = precision_recall_fscore_support(y_true, y_pred, average="macro", zero_division=0)
        p_micro, r_micro, f_micro, _ = precision_recall_fscore_support(y_true, y_pred, average="micro", zero_division=0)
        _, _, weighted_f1, _ = precision_recall_fscore_support(y_true, y_pred, average="weighted", zero_division=0)
        acc = float((y_true == y_pred).mean())
        report = classification_report(y_true, y_pred, target_names=label_names, output_dict=True, zero_division=0)
        matrices = np.array([confusion_matrix(y_true[:, i], y_pred[:, i], labels=[0, 1]) for i in range(y_true.shape[1])])
    else:
        if task_type == "binary":
            labels = [0, 1]
            names = ["0", "1"]
        else:
            labels = list(range(len(label_names))) if label_names else sorted(np.unique(np.concatenate([y_true, y_pred])).astype(int).tolist())
            names = label_names[: len(labels)] if label_names else [str(x) for x in labels]
        p_macro, r_macro, f_macro, _ = precision_recall_fscore_support(y_true, y_pred, average="macro", labels=labels, zero_division=0)
        p_micro, r_micro, f_micro, _ = precision_recall_fscore_support(y_true, y_pred, average="micro", labels=labels, zero_division=0)
        _, _, weighted_f1, _ = precision_recall_fscore_support(y_true, y_pred, average="weighted", labels=labels, zero_division=0)
        acc = float(accuracy_score(y_true, y_pred))
        report = classification_report(y_true, y_pred, labels=labels, target_names=names, output_dict=True, zero_division=0)
        matrices = confusion_matrix(y_true, y_pred, labels=labels)
    return EvaluationResult(
        loss=float(loss),
        accuracy=acc,
        precision=float(p_macro),
        recall=float(r_macro),
        f1=float(f_macro),
        precision_macro=float(p_macro),
        recall_macro=float(r_macro),
        f1_macro=float(f_macro),
        precision_micro=float(p_micro),
        recall_micro=float(r_micro),
        f1_micro=float(f_micro),
        weighted_f1=float(weighted_f1),
        classification_report=report,
        confusion_matrix=matrices,
    )
