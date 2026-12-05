from pathlib import Path
import argparse
import csv
import json
import shutil
import yaml

from src.integrity import (
    scan_dataset, propagate_oct2017_patient_ids, enforce_split_separation,
    select_oct2017_validation_patients, remove_train_exact_label_conflicts,
    remove_cross_dataset_exact_train_duplicates, remove_within_training_exact_duplicates,
    link_or_copy, counts_table,
    audit_kept_rows, resolve_root, CLEAN_MARKER
)
from src.utils import KERMANY_CLASSES, OCTC8_CLASSES


def main():
    ap = argparse.ArgumentParser(
        description="Create leakage-safe OCT2017 + OCT-C8 datasets without altering originals."
    )
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--oct2017-out", default="./OCT2017_clean")
    ap.add_argument("--octc8-out", default="./RetinalOCT_Dataset_clean")
    ap.add_argument("--output-config", default="config_final_clean.yaml")
    ap.add_argument("--val-fraction", type=float, default=0.05)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--mode", choices=["hardlink", "copy"], default="hardlink")
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    project = Path(args.config).resolve().parent
    source17 = resolve_root(args.config, cfg["data"]["oct2017_root"])
    sourcec8 = resolve_root(args.config, cfg["data"]["octc8_root"])
    out17 = resolve_root(args.config, args.oct2017_out)
    outc8 = resolve_root(args.config, args.octc8_out)

    for p in (out17, outc8):
        if p.exists():
            if not args.overwrite:
                raise FileExistsError(
                    f"{p} already exists. Delete it or rerun with --overwrite."
                )
            shutil.rmtree(p)

    print("Source OCT2017:", source17)
    print("Source OCT-C8:  ", sourcec8)
    print("\nStep 1/7: Hashing and indexing the original datasets...")
    rows = []
    rows += scan_dataset(source17, "OCT2017", KERMANY_CLASSES, oct2017_mode=True)
    rows += scan_dataset(sourcec8, "OCT-C8", OCTC8_CLASSES, oct2017_mode=False)

    # Record the protected benchmark size BEFORE any lower-priority training/
    # validation copies are removed. Test records themselves are never pruned.
    expected_test_counts = {}
    for r in rows:
        if r["split"] == "test":
            key = f"{r['dataset']}/{r['class']}"
            expected_test_counts[key] = expected_test_counts.get(key, 0) + 1

    print("\nStep 2/7: Propagating OCT2017 patient IDs into overlapping OCT-C8 content...")
    propagate_oct2017_patient_ids(rows)

    print("\nStep 3/7: Protecting test/validation content from training leakage...")
    removed_initial = enforce_split_separation(rows)

    print("\nStep 4/7: Creating OCT2017 validation from whole training patients...")
    selected = select_oct2017_validation_patients(
        rows, fraction=args.val_fraction, seed=args.seed
    )

    # Newly selected OCT2017 validation patients/images must also be protected
    # from OCT-C8 training.
    removed_second = enforce_split_separation(rows)

    print("\nStep 5/7: Removing ambiguous labels and repeated exact content from training...")
    conflict_groups_removed, conflict_images_removed = remove_train_exact_label_conflicts(rows)
    removed_cross_train = remove_cross_dataset_exact_train_duplicates(rows)
    removed_within_train = remove_within_training_exact_duplicates(rows)

    violations = audit_kept_rows(rows)
    if violations:
        print("\nIntegrity violations remain. No cleaned dataset will be declared ready.")
        for v in violations[:10]:
            print(v)
        raise RuntimeError(
            f"{len(violations)} integrity violations remain after cleaning."
        )

    print("\nStep 6/7: Materializing leakage-safe folders...")
    # Create all class folders even when a class has zero exclusions.
    for dataset, root, classes in [
        ("OCT2017", out17, KERMANY_CLASSES),
        ("OCT-C8", outc8, OCTC8_CLASSES),
    ]:
        for split in ("train", "val", "test"):
            for cls in classes:
                (root / split / cls).mkdir(parents=True, exist_ok=True)

    output_roots = {"OCT2017": out17, "OCT-C8": outc8}
    materialization_counts = {"hardlink": 0, "copy": 0}

    for r in rows:
        if not r["keep"]:
            continue
        root = output_roots[r["dataset"]]
        dst = root / r["split"] / r["class"] / r["filename"]
        if dst.exists():
            dst = dst.with_name(f"{dst.stem}__{r['md5'][:8]}{dst.suffix}")
        how = link_or_copy(r["source_path"], dst, mode=args.mode)
        materialization_counts[how] += 1
        r["clean_path"] = str(dst)

    print("\nStep 7/7: Writing manifests and final clean configuration...")
    audit_dir = project / "runs" / "clean_dataset_audit"
    audit_dir.mkdir(parents=True, exist_ok=True)

    fieldnames = [
        "dataset", "source_split", "split", "class", "source_path", "filename",
        "md5", "dhash64", "patient_id", "keep", "reason", "clean_path"
    ]
    with open(audit_dir / "clean_manifest.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        for r in rows:
            writer.writerow(r)

    counts = counts_table(rows)
    counts_serialized = {
        f"{d}/{s}/{c}": int(n) for (d, s, c), n in sorted(counts.items())
    }
    removal_reasons = {}
    for r in rows:
        if not r["keep"]:
            removal_reasons[r["reason"]] = removal_reasons.get(r["reason"], 0) + 1

    summary = {
        "status": "PREPARED_NOT_YET_VERIFIED",
        "policy": {
            "OCT2017_test": "original val(32)+test(968) reunited as protected test pool",
            "OCT2017_validation": (
                f"whole-patient validation sampled from eligible training data, "
                f"target fraction={args.val_fraction}"
            ),
            "OCT-C8": "official train/val/test preserved except lower-priority leakage copies removed",
            "split_priority": "test > val > train",
            "exact_cross_dataset_train_duplicates": "prefer OCT-C8 copy",
            "same_class_dhash": "used conservatively only to prevent cross-split leakage",
            "test_sets": "not deduplicated or pruned merely for within-test repetition",
        },
        "selected_oct2017_validation": selected,
        "removals": removal_reasons,
        "removed_initial_split_conflicts": removed_initial,
        "removed_after_oct2017_val_selection": removed_second,
        "removed_train_exact_label_conflict_groups": conflict_groups_removed,
        "removed_train_exact_label_conflict_images": conflict_images_removed,
        "removed_cross_dataset_train_exact": removed_cross_train,
        "removed_within_train_exact": removed_within_train,
        "materialization": materialization_counts,
        "kept_counts": counts_serialized,
        "remaining_integrity_violations": len(violations),
        "clean_roots": {
            "OCT2017": str(out17),
            "OCT-C8": str(outc8),
        },
    }

    with open(audit_dir / "clean_preparation_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    # PREPARED markers are intentionally not sufficient for training.
    for dataset, root in [("OCT2017", out17), ("OCT-C8", outc8)]:
        with open(root / CLEAN_MARKER, "w", encoding="utf-8") as f:
            json.dump({
                "status": "PREPARED_NOT_YET_VERIFIED",
                "dataset": dataset,
                "seed": args.seed,
            }, f, indent=2)

    clean_cfg = cfg.copy()
    clean_cfg["experiment_name"] = "OCTBridge_clean_joint"
    clean_cfg["seed"] = args.seed
    clean_cfg["data"] = dict(cfg["data"])
    clean_cfg["data"]["oct2017_root"] = str(Path(args.oct2017_out))
    clean_cfg["data"]["octc8_root"] = str(Path(args.octc8_out))
    clean_cfg["data"]["oct2017_stratified_val_from_train"] = False
    clean_cfg["data"]["num_workers"] = 0
    clean_cfg["data"]["pin_memory"] = False
    clean_cfg["integrity"] = {
        "require_clean_marker": True,
        "marker_name": CLEAN_MARKER,
        "expected_test_counts": expected_test_counts,
    }

    with open(project / args.output_config, "w", encoding="utf-8") as f:
        yaml.safe_dump(clean_cfg, f, sort_keys=False)

    print("\nPrepared clean datasets successfully.")
    print(
        f"Removed {conflict_groups_removed} exact conflicting-label training groups "
        f"({conflict_images_removed} images)."
    )
    print("IMPORTANT: training is still locked until verify_clean_data.py passes.")
    print("Next command:")
    print(f"  python3 verify_clean_data.py --config {args.output_config}")


if __name__ == "__main__":
    main()
