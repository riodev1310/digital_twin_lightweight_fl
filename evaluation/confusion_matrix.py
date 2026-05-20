from __future__ import annotations

from pathlib import Path
import os
import tempfile

os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "digital_twin_matplotlib"))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def save_confusion_matrix_artifacts(matrix: np.ndarray, base_path: str | Path) -> dict[str, str]:
    base = Path(base_path)
    base.parent.mkdir(parents=True, exist_ok=True)
    npy = base.with_suffix(".npy")
    csv = base.with_suffix(".csv")
    png = base.with_suffix(".png")
    np.save(npy, matrix)
    flat = matrix.reshape(matrix.shape[0], -1) if matrix.ndim == 3 else matrix
    pd.DataFrame(flat).to_csv(csv, index=False)
    view = matrix.sum(axis=0) if matrix.ndim == 3 else matrix
    plt.figure(figsize=(5, 4))
    plt.imshow(view, cmap="Blues")
    plt.colorbar()
    plt.tight_layout()
    plt.savefig(png, dpi=120)
    plt.close()
    return {"npy": str(npy), "csv": str(csv), "png": str(png)}
