from __future__ import annotations

from pathlib import Path
import os
import tempfile

os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "digital_twin_matplotlib"))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd


def plot_round_metrics(metrics_csv: str | Path, output_dir: str | Path) -> dict[str, str]:
    metrics_csv = Path(metrics_csv)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    if not metrics_csv.exists():
        return {}
    df = pd.read_csv(metrics_csv)
    saved: dict[str, str] = {}
    x = df["round_idx"] if "round_idx" in df.columns else range(1, len(df) + 1)
    for metric in ["loss", "accuracy", "f1", "f1_macro", "f1_micro", "weighted_f1"]:
        if metric not in df.columns:
            continue
        out = output_dir / f"curve_{metric}.png"
        plt.figure(figsize=(8, 4))
        plt.plot(x, df[metric], marker="o", linewidth=1.5)
        plt.xlabel("round")
        plt.ylabel(metric)
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig(out, dpi=140)
        plt.close()
        saved[metric] = str(out)
    return saved
