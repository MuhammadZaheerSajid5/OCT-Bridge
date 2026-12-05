#!/usr/bin/env bash
set -e
python3 check_datasets.py --config config.yaml
python3 run_experiment.py --config config.yaml
