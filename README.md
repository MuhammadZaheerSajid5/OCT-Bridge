# OCT-Bridge

**OCT-Bridge: Anatomy-Residual and Heterogeneous Prototype Learning for Leakage-Aware Multi-Dataset Retinal OCT Classification**

Research implementation for joint OCT2017 and OCT-C8 classification with heterogeneous label spaces. The repository contains the original model, training, integrity auditing, dataset preparation, evaluation and visualization code, plus controlled retraining and parameter-sensitivity experiments used in the revised manuscript. It is a research-stage system, not a clinically validated diagnostic device.

## Repository layout

```text
src/                         Model, losses, datasets, training and evaluation
config_final_clean.yaml      Exact primary-run configuration from saved experiment
config.yaml                  Raw-data configuration for preparation / historical experiments
prepare_clean_datasets.py    Decontamination and patient-token-aware partitioning
verify_clean_data.py         Independent verification of prepared folders
run_experiment.py            Joint training and final evaluation
ablation_no_retrain.py       Inference-time module bypass (not retrained ablation)
experiments/                 Directional retraining, single-dataset training, sensitivity
scripts/                     Training launchers
results/                     Archived aggregate metrics and logged experiment results
docs/                        Historical technical notes and provenance
```

## Setup

Use a Python environment with compatible PyTorch and torchvision for your platform. Install the original declared dependencies plus the optional Markdown table dependency:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-reporting.txt
```

For Windows, activate `.venv` using your shell's activation command. Device selection is automatic: CUDA, Apple MPS, then CPU. The original clean run used seed 42 and Apple MPS. Exact installed package versions were not recorded in the supplied archive; numerical equality across environments is not guaranteed. Pretrained ConvNeXt V2 weights are loaded through `timm` and may require network access.

## 1. Obtain the datasets

Acquire the original OCT2017 and OCT-C8 releases independently, in accordance with their applicable data-use terms. No datasets are redistributed here. Use these exact directory names from the original project:

```text
OCT2017/
  train/{CNV,DME,DRUSEN,NORMAL}/
  val/{CNV,DME,DRUSEN,NORMAL}/
  test/{CNV,DME,DRUSEN,NORMAL}/
RetinalOCT_Dataset/
  train/{AMD,CNV,CSR,DME,DR,DRUSEN,MH,NORMAL}/
  val/{AMD,CNV,CSR,DME,DR,DRUSEN,MH,NORMAL}/
  test/{AMD,CNV,CSR,DME,DR,DRUSEN,MH,NORMAL}/
```

The source OCT2017 layout used in the study has 32 validation and 968 test images; preparation reunites them into the protected 1,000-image test pool. OCT-C8 uses its supplied 2,800-image test pool. The cleaned training and validation partitions depend on the original release contents and filename-derived patient tokens. Do not assume an alternative download is identical.

## 2. Audit, prepare and verify

Run from the repository root. The original source files are never modified by the preparation script. It creates separate clean folders (hard links where supported).

```bash
python duplicate_leakage_audit.py --config config.yaml
python prepare_clean_datasets.py --config config.yaml --seed 42 --output-config config_prepared.yaml
python verify_clean_data.py --config config_final_clean.yaml
```

The separate `config_prepared.yaml` avoids overwriting the archived exact training configuration. If dataset locations are customized, update both configs accordingly. The verification must return `STATUS: PASS` before training. The archived verification summary is in `results/data_integrity/`. The checks cover exact duplicates, same-class identical dHash collision candidates, recognized patient tokens and training label conflicts. Full patient-level independence is not established for OCT-C8 because patient metadata is incomplete. The integrity markers apply to the actual local dataset, not to this archive; never reuse the archived summary as a local pass marker.

## 3. Main reported training

```bash
bash scripts/run_clean_training.sh
```

Equivalent command after successful verification:

```bash
python run_experiment.py --config config_final_clean.yaml --seed 42 --ablation full
```

The primary configuration uses 256×256 inputs, 16 images per domain per optimization step, 600 steps per epoch, up to 25 epochs, patience 7, 384-dimensional embeddings, 8 normal prototypes, prototype-transport weight 0.03, and counterfactual-consistency weight 0.05. The checkpoint selection score weights OCT2017 validation macro-F1 at 0.25 and OCT-C8 validation macro-F1 at 0.75. The original training implementation and configuration are retained without algorithmic changes.

The primary run writes `runs/OCTBridge_clean_joint_full_seed42/`, including `best_model.pt`, metrics, per-class results, calibration, plots, predictions and history. Original aggregate primary results (not the checkpoint or individual predictions) are archived in `results/primary/`.

## 4. Post-hoc inference ablation

After completing the main run:

```bash
python ablation_no_retrain.py --config config_final_clean.yaml \
  --checkpoint runs/OCTBridge_clean_joint_full_seed42/best_model.pt \
  --out runs/OCTBridge_clean_joint_full_seed42/posthoc_ablation_clean
```

This bypasses NAR and/or BREM at inference without retraining. It does not establish the effects of retraining without the training-only loss terms.

## 5. Controlled training comparisons

```bash
bash experiments/run_training_controls.sh
```

This launcher runs the three reported directional variants and the two reported single-dataset controls. The original directional implementation also supports row-only and column-only modes; these additional modes are not part of the reported comparison and are not launched here.

To run separately:

```bash
python experiments/brem_directional_retraining.py --variants full forward_only reverse_only
python experiments/single_dataset_training.py --datasets oct2017 octc8
python experiments/collect_training_comparisons.py
```

Directional runs are written to `runs/brem_directional/`; independent training runs are written to `runs/single_dataset_controls/`. Run all three directional variants together to avoid overwriting the summary CSV with a subset. The collector preserves its original comparison behavior: its joint-vs-single table uses the original primary checkpoint metrics, not the newly retrained directional full control. For the matched comparisons in the revised paper, use the `full` row of `directional_retraining_summary.csv` and the single-dataset results. The archived primary run and the matched retraining are distinct experiments.

## 6. Parameter sensitivity

```bash
bash experiments/run_parameter_sensitivity.sh
```

Six one-factor-at-a-time variants: normal prototypes 4/16, transport weights 0.015/0.060, and counterfactual weights 0.025/0.100. The default setting is 8, 0.030, 0.050. All variants use the same original training procedure and seed 42. To explicitly retrain the default with the sensitivity driver:

```bash
python experiments/parameter_sensitivity.py --variants baseline
```

The six-variant launcher does not repeat the default. Outputs: `runs/parameter_sensitivity/parameter_sensitivity_summary.csv`. The original resume behavior skips completed variants for the same run directory; use a separate `--output-root` for a different seed or config to avoid mixing runs. The original training budget is retained; experiments can be computationally expensive. These are single-seed sensitivity measurements, not evidence of statistical significance or a reason to select a new model using the protected test sets.

## 7. Evaluation and additional utilities

```bash
python evaluate_checkpoint.py --config config_final_clean.yaml \
  --checkpoint runs/OCTBridge_clean_joint_full_seed42/best_model.pt --out evaluation
python make_paper_diagrams.py
```

The original `run_ablations.py` and `cross_domain_experiment.py` are included for additional research; they are not evidence that every optional experiment was completed. `config.yaml`, `config_debug.yaml`, `config_paper.yaml`, `run_mac.sh`, `run_debug.sh` and `scripts/run_5seeds.sh` are retained historical utilities and may use raw data by default. **Do not use those defaults as the final reported clean-data protocol.** Use `config_final_clean.yaml` explicitly for final clean-data studies where compatible. Original notes in `docs/` are historical; this README supersedes their commands for the final clean-data workflow.

## Archived results and reproducibility

- `results/primary/`: original aggregate primary experiment outputs, including the saved configuration and training history.
- `results/data_integrity/`: original clean-data verification summary.
- `results/controls/`: rows recovered from completed directional and single-dataset training logs. The full bidirectional retraining reference is transcribed at the precision reported in the revised manuscript, because its raw log was not supplied with the available project archive.
- `results/sensitivity/`: all six machine-emitted sensitivity rows from completed training logs.

Results are not generated by this packaging step. The original primary model achieved 91.70% and 94.64% accuracy on the respective clean test sets. The alternative sensitivity settings and controlled experiments are reported separately. The repository does not imply that a fresh run will be numerically identical. Dataset images, individual prediction paths, manifests, trained model weights and local logs are omitted from this public code release. The original checkpoint exceeds GitHub's ordinary file-size limit; if the authors decide to distribute weights, use an appropriate separate release or hosting mechanism and review data-use restrictions first.

## Citation and use

Please cite the OCT-Bridge manuscript using its final publication details when available. No DOI or publication status is asserted here. No license has been assigned by this packaging process; the repository owner should confirm rights and select a license before permitting reuse.
