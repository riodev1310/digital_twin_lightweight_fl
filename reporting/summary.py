from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from utils.serialization import to_jsonable


def save_results_summary(summary: dict[str, Any], output_dir: str | Path) -> Path:
    path = Path(output_dir) / "summaries" / "summary.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(to_jsonable(summary), indent=2, ensure_ascii=False), encoding="utf-8")
    return path
