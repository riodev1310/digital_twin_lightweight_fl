#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
python -m runner.run_experiment --num-clients 20 --rounds 100
