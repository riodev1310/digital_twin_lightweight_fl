from __future__ import annotations

from pathlib import Path

import pandas as pd


ROAD_DTYPE_MAP = {
    "timestamp": "float32",
    "ID": "int32",
    **{f"DATA{i}": "int16" for i in range(8)},
    "label": "int16",
}


def load_dataframe(data_path: str | Path, max_samples: int | None = None) -> pd.DataFrame:
    path = Path(data_path)
    if not path.exists():
        raise FileNotFoundError(path)
    header = pd.read_csv(path, nrows=0)
    dtype = {k: v for k, v in ROAD_DTYPE_MAP.items() if k in header.columns}
    kwargs = {"nrows": int(max_samples)} if max_samples else {}
    df = pd.read_csv(path, dtype=dtype, low_memory=False, **kwargs)
    return df.dropna().reset_index(drop=True)

