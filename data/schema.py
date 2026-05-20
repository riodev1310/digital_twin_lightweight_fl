from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from sklearn.preprocessing import MultiLabelBinarizer


@dataclass
class TargetBundle:
    task_type: str
    label_columns: list[str]
    label_names: list[str]
    num_classes: int
    output_dim: int
    y: np.ndarray
    partition_labels: np.ndarray
    class_to_idx: dict[Any, int] | None = None


def infer_label_columns(df: pd.DataFrame) -> dict[str, Any]:
    cols = list(df.columns)
    lower_map = {c.lower(): c for c in cols}
    one_hot = [
        c for c in cols
        if c.lower().startswith(("label_", "y_", "target_"))
    ]
    if one_hot:
        ok = True
        for c in one_hot:
            vals = pd.to_numeric(df[c], errors="coerce").dropna().unique()
            if len(vals) > 0 and not set(np.unique(vals)).issubset({0, 1}):
                ok = False
                break
        if ok:
            return {"task_type": "multilabel", "label_columns": one_hot, "label_source": "one_hot_columns"}

    if "label" in lower_map:
        label_col = lower_map["label"]
        s = df[label_col]
        if s.dtype == object:
            probe = s.dropna().astype(str).head(500)
            if probe.str.contains(r"\[|\]|,|;").any():
                return {"task_type": "multilabel", "label_columns": [label_col], "label_source": "string_list"}
        num = pd.to_numeric(s, errors="coerce")
        uniq = sorted(num.dropna().unique().tolist())
        if len(uniq) <= 2 and set(uniq).issubset({0, 1}):
            return {"task_type": "binary", "label_columns": [label_col], "label_source": "single_column"}
        return {"task_type": "multiclass", "label_columns": [label_col], "label_source": "single_column"}

    return {"task_type": "multiclass", "label_columns": [cols[-1]], "label_source": "fallback_last_col"}


def parse_multilabel_string(value: str) -> list[str]:
    cleaned = str(value).strip().replace("[", "").replace("]", "")
    cleaned = cleaned.replace(";", ",").replace("|", ",")
    return [x.strip() for x in cleaned.split(",") if x.strip()]


def build_targets(df: pd.DataFrame, schema: dict[str, Any]) -> TargetBundle:
    task_type = schema["task_type"]
    label_cols = list(schema["label_columns"])
    source = schema["label_source"]

    if task_type == "multilabel":
        if source == "one_hot_columns":
            y = df[label_cols].fillna(0).astype(np.float32).to_numpy()
            label_names = [str(c) for c in label_cols]
        else:
            parsed = df[label_cols[0]].fillna("").astype(str).map(parse_multilabel_string).tolist()
            mlb = MultiLabelBinarizer()
            y = mlb.fit_transform(parsed).astype(np.float32)
            label_names = [str(c) for c in mlb.classes_]
        row_sum = y.sum(axis=1)
        partition_labels = y.argmax(axis=1).astype(np.int64)
        partition_labels[row_sum == 0] = 0
        return TargetBundle(
            task_type="multilabel",
            label_columns=label_cols,
            label_names=label_names,
            num_classes=len(label_names),
            output_dim=len(label_names),
            y=y,
            partition_labels=partition_labels,
        )

    col = label_cols[0]
    raw = pd.to_numeric(df[col], errors="coerce").fillna(0).astype(int).to_numpy()
    classes = sorted(np.unique(raw).tolist())
    class_to_idx = {c: i for i, c in enumerate(classes)}
    y_idx = np.array([class_to_idx[v] for v in raw], dtype=np.int64)
    if task_type == "binary":
        y = y_idx.astype(np.float32)
        output_dim = 1
    else:
        y = y_idx
        output_dim = max(1, len(classes))
    return TargetBundle(
        task_type=task_type,
        label_columns=label_cols,
        label_names=[str(c) for c in classes],
        num_classes=max(1, len(classes)),
        output_dim=output_dim,
        y=y,
        partition_labels=y_idx,
        class_to_idx=class_to_idx,
    )


def numeric_feature_columns(df: pd.DataFrame, label_columns: list[str]) -> list[str]:
    cols = [c for c in df.columns if c not in set(label_columns)]
    numeric = [c for c in cols if pd.api.types.is_numeric_dtype(df[c])]
    if not numeric:
        raise ValueError("No numeric feature columns available.")
    return numeric

