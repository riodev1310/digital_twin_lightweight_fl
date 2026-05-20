from __future__ import annotations

import argparse
import json
from pathlib import Path

from ._bootstrap import ensure_project_imports

ensure_project_imports()

from config.runtime_config import build_config_from_args, str_to_bool
from federated import DigitalTwinExperiment
from utils.serialization import to_jsonable


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run Digital Twin FRL for 10, 20, and 50 clients.")
    parser.add_argument("--config", default=None)
    parser.add_argument("--rounds", type=int, default=None)
    parser.add_argument("--resume-from-round", type=int, default=None)
    parser.add_argument("--local-epochs", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--eval-batch-size", type=int, default=None)
    parser.add_argument("--selection-fraction", type=float, default=None)
    parser.add_argument("--save-every-round", type=str_to_bool, default=None)
    parser.add_argument("--eval-every-round", type=str_to_bool, default=None)
    parser.add_argument("--data-path", default=None)
    parser.add_argument("--test-ratio", type=float, default=None)
    parser.add_argument("--distribution-dir", default=None, help="Base distribution directory or a scenario directory.")
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--device", default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--max-samples", type=int, default=None)
    parser.add_argument("--num-workers", type=int, default=None)
    parser.add_argument("--min-client-samples", type=int, default=None)
    parser.add_argument("--prune-amount", type=float, default=None)
    parser.add_argument("--standardize-features", type=str_to_bool, default=None)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    results = {}
    for num_clients in [10, 20, 50]:
        cfg = build_config_from_args(args)
        cfg.experiment.num_clients = num_clients
        if args.distribution_dir is not None:
            base = Path(args.distribution_dir)
            scenario = base / f"clients_{num_clients}"
            cfg.data.distribution_dir = str(scenario if scenario.exists() else base)
        cfg.validate()
        results[f"clients_{num_clients}"] = DigitalTwinExperiment(cfg).run()
    print(json.dumps(to_jsonable(results), indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
