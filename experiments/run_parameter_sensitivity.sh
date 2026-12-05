#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
python experiments/parameter_sensitivity.py --config config_final_clean.yaml --seed 42
python experiments/collect_parameter_sensitivity.py
