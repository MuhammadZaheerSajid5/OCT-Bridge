#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
python verify_clean_data.py --config config_final_clean.yaml
python run_experiment.py --config config_final_clean.yaml --seed 42 --ablation full
