from pathlib import Path
import argparse
import json
import yaml
from collections import defaultdict, Counter

from src.integrity import (
    md5_file, dhash64, parse_kermany_patient_id, resolve_root,
    resolve_split_dir, CLEAN_MARKER, IMG_EXTS, SHARED_CLASSES
)
from src.utils import KERMANY_CLASSES, OCTC8_CLASSES


def scan_clean(root, dataset, classes):
    rows = []
    root = Path(root)
    for split in ("train", "val", "test"):
        split_dir = resolve_split_dir(root, split)
        actual = {p.name.upper(): p for p in split_dir.iterdir() if p.is_dir()}
        missing = [c for c in classes if c.upper() not in actual]
        if missing:
            raise ValueError(f"{dataset}/{split} missing {missing}")

        for cls in classes:
            files = sorted(
                p for p in actual[cls.upper()].rglob("*")
                if p.is_file() and p.suffix.lower() in IMG_EXTS
            )
            if not files:
                raise ValueError(f"{dataset}/{split}/{cls} has no images.")
            for i, p in enumerate(files, 1):
                pid = None
                if dataset == "OCT2017":
                    pid = parse_kermany_patient_id(p.name, cls)
                rows.append({
                    "dataset": dataset,
                    "split": split,
                    "class": cls,
                    "path": str(p),
                    "md5": md5_file(p),
                    "dhash64": dhash64(p),
                    "patient_id": pid,
                })
                if i % 5000 == 0:
                    print(f"  {dataset}/{split}/{cls}: verified {i:,}")
    return rows


def propagate_patient_ids(rows):
    oct_ids = {
        r["patient_id"] for r in rows
        if r["dataset"] == "OCT2017" and r["patient_id"]
    }
    md5_to_pid = defaultdict(set)
    for r in rows:
        if r["dataset"] == "OCT2017" and r["patient_id"]:
            md5_to_pid[r["md5"]].add(r["patient_id"])

    for r in rows:
        if r["dataset"] == "OCT-C8" and r["class"] in SHARED_CLASSES:
            exact = md5_to_pid.get(r["md5"], set())
            if len(exact) == 1:
                r["patient_id"] = next(iter(exact))
                continue
            candidate = parse_kermany_patient_id(Path(r["path"]).name, r["class"])
            if candidate in oct_ids:
                r["patient_id"] = candidate


def leakage_groups(rows, key, same_class=False):
    groups = defaultdict(list)
    for r in rows:
        v = r.get(key)
        if not v:
            continue
        k = (v, r["class"]) if same_class else v
        groups[k].append(r)

    # Any identity/near-identity/patient group spanning multiple splits is
    # rejected, including val<->test, because validation is used for
    # checkpoint selection and must be independent from the final test set.
    bad = []
    for k, g in groups.items():
        splits = {x["split"] for x in g}
        if len(splits) > 1:
            bad.append((k, g))
    return bad


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config_final_clean.yaml")
    args = ap.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    root17 = resolve_root(args.config, cfg["data"]["oct2017_root"])
    rootc8 = resolve_root(args.config, cfg["data"]["octc8_root"])

    print("Verifying CLEAN OCT2017:", root17)
    rows = scan_clean(root17, "OCT2017", KERMANY_CLASSES)
    print("Verifying CLEAN OCT-C8:", rootc8)
    rows += scan_clean(rootc8, "OCT-C8", OCTC8_CLASSES)
    propagate_patient_ids(rows)

    md5_bad = leakage_groups(rows, "md5", same_class=False)
    dhash_bad = leakage_groups(rows, "dhash64", same_class=True)
    patient_bad = leakage_groups(rows, "patient_id", same_class=False)

    # Exact duplicates with conflicting labels in training are also unsafe.
    md5_groups = defaultdict(list)
    for r in rows:
        md5_groups[r["md5"]].append(r)
    label_conflict_train = []
    for h, g in md5_groups.items():
        if "train" in {x["split"] for x in g} and len({x["class"] for x in g}) > 1:
            label_conflict_train.append((h, g))

    counts = Counter((r["dataset"], r["split"], r["class"]) for r in rows)

    # Benchmark-preservation checks.
    oct2017_test_n = sum(
        n for (d, s, _), n in counts.items() if d == "OCT2017" and s == "test"
    )
    octc8_test_n = sum(
        n for (d, s, _), n in counts.items() if d == "OCT-C8" and s == "test"
    )

    expected_test_counts = cfg.get("integrity", {}).get("expected_test_counts", {})
    test_count_mismatches = []
    for key, expected in sorted(expected_test_counts.items()):
        dataset, cls = key.split("/", 1)
        actual = int(counts.get((dataset, "test", cls), 0))
        if actual != int(expected):
            test_count_mismatches.append({
                "dataset": dataset,
                "class": cls,
                "expected": int(expected),
                "actual": actual,
            })

    failed = bool(
        md5_bad or dhash_bad or patient_bad or label_conflict_train
        or test_count_mismatches
    )

    summary = {
        "status": "FAIL" if failed else "PASS",
        "total_images": len(rows),
        "exact_cross_split_leakage_groups": len(md5_bad),
        "sameclass_dhash_cross_split_groups": len(dhash_bad),
        "patient_cross_split_leakage_groups": len(patient_bad),
        "train_exact_label_conflict_groups": len(label_conflict_train),
        "oct2017_test_images": oct2017_test_n,
        "octc8_test_images": octc8_test_n,
        "test_count_mismatches": test_count_mismatches,
        "counts": {
            f"{d}/{s}/{c}": int(n) for (d, s, c), n in sorted(counts.items())
        },
    }

    project = Path(args.config).resolve().parent
    audit_dir = project / "runs" / "clean_dataset_audit"
    audit_dir.mkdir(parents=True, exist_ok=True)
    with open(audit_dir / "clean_verification_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print("\n" + "=" * 78)
    print("CLEAN DATA VERIFICATION")
    print("=" * 78)
    print("Exact MD5 cross-split groups:         ", len(md5_bad))
    print("Same-class dHash cross-split groups:  ", len(dhash_bad))
    print("Patient cross-split groups:           ", len(patient_bad))
    print("Train exact label-conflict groups:    ", len(label_conflict_train))
    print("OCT2017 protected test images:        ", oct2017_test_n)
    print("OCT-C8 protected test images:         ", octc8_test_n)
    if expected_test_counts:
        print("Protected per-class test counts:      ", "PASS" if not test_count_mismatches else "FAIL")
        for item in test_count_mismatches:
            print(
                f"  {item['dataset']}/{item['class']}: "
                f"expected={item['expected']} actual={item['actual']}"
            )

    if summary["status"] != "PASS":
        print("\nSTATUS: FAIL — training remains locked.")
        examples = (md5_bad + dhash_bad + patient_bad + label_conflict_train)[:5]
        for key, group in examples:
            print("\nViolation:", key)
            for r in group[:4]:
                print(" ", r["dataset"], r["split"], r["class"], r["path"])
        raise SystemExit(2)

    # Mark both roots verified. Training checks these markers.
    for dataset, root in [("OCT2017", root17), ("OCT-C8", rootc8)]:
        with open(root / CLEAN_MARKER, "w", encoding="utf-8") as f:
            json.dump({
                "status": "PASS",
                "dataset": dataset,
                "verification_summary": str(
                    audit_dir / "clean_verification_summary.json"
                ),
            }, f, indent=2)

    print("\nSTATUS: PASS")
    print("Training is now unlocked.")
    print(f"Run: python3 run_experiment.py --config {Path(args.config).name}")


if __name__ == "__main__":
    main()
