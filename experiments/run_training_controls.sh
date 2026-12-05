#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
python experiments/brem_directional_retraining.py --config config_final_clean.yaml --seed 42 --variants full forward_only reverse_only
python experiments/single_dataset_training.py --config config_final_clean.yaml --seed 42 --datasets oct2017 octc8
python experiments/collect_training_comparisons.py --joint-run runs/OCTBridge_clean_joint_full_seed42
