from pathlib import Path
import argparse
import hashlib
import json
from collections import defaultdict

import pandas as pd
import yaml
from PIL import Image

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}

DATASETS = {
    "OCT2017": {
        "config_key": "oct2017_root",
        "classes": ["CNV", "DME", "DRUSEN", "NORMAL"],
    },
    "OCT-C8": {
        "config_key": "octc8_root",
        "classes": ["AMD", "CNV", "CSR", "DME", "DR", "DRUSEN", "MH", "NORMAL"],
    },
}

SPLITS = ["train", "val", "test"]


def md5_file(path, chunk_size=1024 * 1024):
    h = hashlib.md5()
    with open(path, "rb") as f:
        while True:
            chunk = f.read(chunk_size)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def dhash64(path):
    """
    64-bit difference hash.
    This is NOT proof of identity. It is only a screening signal for
    visually near-identical/re-encoded images.
    """
    with Image.open(path) as im:
        im = im.convert("L").resize((9, 8))
        pixels = list(im.getdata())

    bits = 0
    bit_index = 0
    for y in range(8):
        row = pixels[y * 9:(y + 1) * 9]
        for x in range(8):
            if row[x] > row[x + 1]:
                bits |= (1 << bit_index)
            bit_index += 1
    return f"{bits:016x}"


def resolve_root(config_path, raw_root):
    p = Path(raw_root).expanduser()
    if p.is_absolute():
        return p
    # Match the way the experiment is normally run: relative paths are
    # resolved from the directory containing config.yaml.
    return (Path(config_path).resolve().parent / p).resolve()


def scan_dataset(dataset_name, root, expected_classes, use_dhash=True):
    rows = []
    root = Path(root)

    if not root.exists():
        raise FileNotFoundError(f"{dataset_name} root not found: {root}")

    for split in SPLITS:
        split_dir = root / split
        if not split_dir.exists():
            raise FileNotFoundError(f"Missing split folder: {split_dir}")

        actual = {p.name.upper(): p for p in split_dir.iterdir() if p.is_dir()}
        missing = [c for c in expected_classes if c.upper() not in actual]
        if missing:
            raise ValueError(
                f"{dataset_name}/{split} missing classes {missing}. "
                f"Found: {sorted(actual.keys())}"
            )

        for cls in expected_classes:
            cls_dir = actual[cls.upper()]
            paths = sorted(
                p for p in cls_dir.rglob("*")
                if p.is_file() and p.suffix.lower() in IMG_EXTS
            )

            for i, path in enumerate(paths, 1):
                try:
                    md5 = md5_file(path)
                    dh = dhash64(path) if use_dhash else None
                    size = path.stat().st_size
                    rows.append({
                        "dataset": dataset_name,
                        "split": split,
                        "class": cls,
                        "path": str(path),
                        "filename": path.name,
                        "bytes": size,
                        "md5": md5,
                        "dhash64": dh,
                    })
                except Exception as e:
                    rows.append({
                        "dataset": dataset_name,
                        "split": split,
                        "class": cls,
                        "path": str(path),
                        "filename": path.name,
                        "bytes": None,
                        "md5": None,
                        "dhash64": None,
                        "read_error": str(e),
                    })

                if i % 5000 == 0:
                    print(f"  {dataset_name}/{split}/{cls}: hashed {i:,} images")

    return pd.DataFrame(rows)


def duplicate_groups(df, key):
    valid = df[df[key].notna()].copy()
    counts = valid[key].value_counts()
    dup_keys = set(counts[counts > 1].index)

    groups = []
    members = []

    for gid, dup_key in enumerate(sorted(dup_keys), 1):
        g = valid[valid[key] == dup_key].copy()

        datasets = sorted(g["dataset"].unique().tolist())
        splits = sorted(g["split"].unique().tolist())
        classes = sorted(g["class"].unique().tolist())

        cross_dataset = len(datasets) > 1
        cross_split = len(splits) > 1
        label_conflict = len(classes) > 1

        group_id = f"{key.upper()}_{gid:06d}"

        groups.append({
            "group_id": group_id,
            "hash_type": key,
            "hash": dup_key,
            "n_images": len(g),
            "datasets": "|".join(datasets),
            "splits": "|".join(splits),
            "classes": "|".join(classes),
            "cross_dataset": cross_dataset,
            "cross_split": cross_split,
            "label_conflict": label_conflict,
            "contains_train": "train" in splits,
            "contains_val": "val" in splits,
            "contains_test": "test" in splits,
            "train_test_leakage": ("train" in splits and "test" in splits),
            "train_val_leakage": ("train" in splits and "val" in splits),
            "val_test_leakage": ("val" in splits and "test" in splits),
        })

        for _, row in g.iterrows():
            members.append({
                "group_id": group_id,
                "hash_type": key,
                "hash": dup_key,
                "dataset": row["dataset"],
                "split": row["split"],
                "class": row["class"],
                "path": row["path"],
                "filename": row["filename"],
            })

    return pd.DataFrame(groups), pd.DataFrame(members)


def summarize(df, md5_groups, dhash_groups):
    summary = {
        "total_images_scanned": int(len(df)),
        "read_errors": int(df["md5"].isna().sum()),
        "datasets": {},
        "exact_md5": {},
        "perceptual_dhash_screen": {},
    }

    for dataset in sorted(df["dataset"].unique()):
        d = df[df["dataset"] == dataset]
        summary["datasets"][dataset] = {
            "total": int(len(d)),
            "train": int((d["split"] == "train").sum()),
            "val": int((d["split"] == "val").sum()),
            "test": int((d["split"] == "test").sum()),
        }

    def group_summary(g):
        if len(g) == 0:
            return {
                "duplicate_groups": 0,
                "duplicate_images_in_groups": 0,
                "cross_split_groups": 0,
                "train_test_leakage_groups": 0,
                "train_val_leakage_groups": 0,
                "val_test_leakage_groups": 0,
                "cross_dataset_groups": 0,
                "label_conflict_groups": 0,
            }
        return {
            "duplicate_groups": int(len(g)),
            "duplicate_images_in_groups": int(g["n_images"].sum()),
            "cross_split_groups": int(g["cross_split"].sum()),
            "train_test_leakage_groups": int(g["train_test_leakage"].sum()),
            "train_val_leakage_groups": int(g["train_val_leakage"].sum()),
            "val_test_leakage_groups": int(g["val_test_leakage"].sum()),
            "cross_dataset_groups": int(g["cross_dataset"].sum()),
            "label_conflict_groups": int(g["label_conflict"].sum()),
        }

    summary["exact_md5"] = group_summary(md5_groups)
    summary["perceptual_dhash_screen"] = group_summary(dhash_groups)

    return summary


def print_summary(summary):
    print("\n" + "=" * 78)
    print("DUPLICATE / LEAKAGE AUDIT SUMMARY")
    print("=" * 78)
    print(f"Images scanned: {summary['total_images_scanned']:,}")
    print(f"Read errors:    {summary['read_errors']:,}")

    for name, vals in summary["datasets"].items():
        print(
            f"{name}: total={vals['total']:,} | "
            f"train={vals['train']:,} | val={vals['val']:,} | test={vals['test']:,}"
        )

    print("\nEXACT BYTE DUPLICATES (MD5)")
    e = summary["exact_md5"]
    print(f"  duplicate groups:          {e['duplicate_groups']:,}")
    print(f"  cross-split groups:        {e['cross_split_groups']:,}")
    print(f"  TRAIN ↔ TEST leakage:      {e['train_test_leakage_groups']:,}")
    print(f"  TRAIN ↔ VAL leakage:       {e['train_val_leakage_groups']:,}")
    print(f"  VAL ↔ TEST leakage:        {e['val_test_leakage_groups']:,}")
    print(f"  cross-dataset duplicates:  {e['cross_dataset_groups']:,}")
    print(f"  label-conflict groups:     {e['label_conflict_groups']:,}")

    print("\nPERCEPTUAL dHash COLLISIONS (SCREENING ONLY)")
    p = summary["perceptual_dhash_screen"]
    print(f"  collision groups:          {p['duplicate_groups']:,}")
    print(f"  cross-split groups:        {p['cross_split_groups']:,}")
    print(f"  TRAIN ↔ TEST groups:       {p['train_test_leakage_groups']:,}")
    print(f"  cross-dataset groups:      {p['cross_dataset_groups']:,}")
    print(
        "\nInterpretation: MD5 matches are exact duplicate files. "
        "dHash matches are only candidates for visual review and are NOT proof "
        "that two files are identical."
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument(
        "--out",
        default="runs/leakage_audit",
        help="Output directory",
    )
    parser.add_argument(
        "--skip-dhash",
        action="store_true",
        help="Only compute exact MD5 duplicates (faster).",
    )
    args = parser.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    all_frames = []

    for dataset_name, meta in DATASETS.items():
        raw_root = cfg["data"][meta["config_key"]]
        root = resolve_root(args.config, raw_root)

        print(f"\nScanning {dataset_name}: {root}")
        frame = scan_dataset(
            dataset_name,
            root,
            meta["classes"],
            use_dhash=not args.skip_dhash,
        )
        all_frames.append(frame)

    df = pd.concat(all_frames, ignore_index=True)
    inventory_path = out_dir / "image_hash_inventory.csv"
    df.to_csv(inventory_path, index=False)

    md5_groups, md5_members = duplicate_groups(df, "md5")
    md5_groups.to_csv(out_dir / "exact_md5_duplicate_groups.csv", index=False)
    md5_members.to_csv(out_dir / "exact_md5_duplicate_members.csv", index=False)

    if args.skip_dhash:
        dhash_groups = pd.DataFrame()
        dhash_members = pd.DataFrame()
    else:
        dhash_groups, dhash_members = duplicate_groups(df, "dhash64")
        dhash_groups.to_csv(out_dir / "dhash_candidate_groups.csv", index=False)
        dhash_members.to_csv(out_dir / "dhash_candidate_members.csv", index=False)

    summary = summarize(df, md5_groups, dhash_groups)

    with open(out_dir / "leakage_audit_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    # A compact paper-ready text summary.
    e = summary["exact_md5"]
    with open(out_dir / "paper_leakage_statement.txt", "w", encoding="utf-8") as f:
        f.write(
            "Duplicate/leakage audit: "
            f"{summary['total_images_scanned']:,} OCT images were scanned using "
            "MD5 hashing for exact duplicate detection"
        )
        if not args.skip_dhash:
            f.write(" and 64-bit dHash for perceptual duplicate screening")
        f.write(
            ". Exact hashing identified "
            f"{e['train_test_leakage_groups']} train-test duplicate groups, "
            f"{e['cross_dataset_groups']} cross-dataset duplicate groups, and "
            f"{e['label_conflict_groups']} label-conflict groups. "
            "Perceptual-hash collisions, when present, should be manually reviewed "
            "before being described as duplicates.\n"
        )

    print_summary(summary)

    print("\nSaved files:")
    print(f"  {inventory_path}")
    print(f"  {out_dir / 'exact_md5_duplicate_groups.csv'}")
    print(f"  {out_dir / 'exact_md5_duplicate_members.csv'}")
    if not args.skip_dhash:
        print(f"  {out_dir / 'dhash_candidate_groups.csv'}")
        print(f"  {out_dir / 'dhash_candidate_members.csv'}")
    print(f"  {out_dir / 'leakage_audit_summary.json'}")
    print(f"  {out_dir / 'paper_leakage_statement.txt'}")


if __name__ == "__main__":
    main()
