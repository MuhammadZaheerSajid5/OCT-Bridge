# FINAL LEAKAGE-SAFE WORKFLOW

Do not train on the raw `config.yaml` for final paper results.

## Why this version exists
The duplicate audit on the raw OCT2017 + OCT-C8 folders found substantial exact
cross-split and cross-dataset overlap. OCT-C8 is reported in the literature as
being assembled from public sources and augmented before release, so overlap
with other public OCT corpora must be handled explicitly.

## Scientifically conservative cleaning policy
1. Originals are NEVER modified.
2. OCT2017's current 32-image `val` plus 968-image `test` are reunited into the
   original protected 1,000-image test pool.
3. A new OCT2017 validation set is selected from TRAIN using whole randomized
   patient IDs, not individual images.
4. OCT-C8's official test set is protected.
5. Priority is TEST > VAL > TRAIN across BOTH datasets.
6. Any exact MD5 duplicate in train that appears in validation/test is removed
   from the lower-priority split.
7. Same-class exact dHash collisions are used conservatively to remove likely
   near-duplicate train/evaluation overlap.
8. OCT2017 patient IDs are propagated into matching OCT-C8 shared-class content
   when possible; train/evaluation patient overlap is removed.
9. Exact cross-dataset duplicates that remain only in training are represented
   once (OCT-C8 copy preferred because OCT-C8 is the smaller dataset).
10. Test images are not deduplicated merely to improve performance. The released
    evaluation pools remain protected.

## Three commands

### 1. Prepare clean folders
```bash
python3 prepare_clean_datasets.py --config config.yaml --overwrite
```

This makes:
- `OCT2017_clean/`
- `RetinalOCT_Dataset_clean/`
- `config_final_clean.yaml`

Hard links are used by default, so the clean dataset usually consumes very
little extra disk space. If hard links are unavailable, the script falls back
to copying.

### 2. VERIFY BEFORE TRAINING
```bash
python3 verify_clean_data.py --config config_final_clean.yaml
```

You MUST see:
`STATUS: PASS`

The verifier re-hashes the actual clean folders. It checks:
- exact MD5 overlap across ANY train/validation/test split;
- same-class dHash overlap across ANY split;
- recognized OCT2017 patient overlap across ANY split;
- exact conflicting-label images involving training;
- all required class folders.

### 3. Train only after PASS
```bash
python3 run_experiment.py --config config_final_clean.yaml
```

The training script contains an integrity lock. It refuses to start unless both
clean dataset markers say `PASS`.

## Important
The previous raw-data 99.90% / 98.50% results are preliminary benchmark results
and should not be reported as the final leakage-safe results. Use the clean-run
outputs for the paper.
