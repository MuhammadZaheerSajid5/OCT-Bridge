#!/usr/bin/env bash
set -e
for SEED in 11 22 33 44 55
do
  python run_experiment.py --config config.yaml --seed "$SEED" --ablation full
done
