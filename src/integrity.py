from pathlib import Path
import hashlib
import json
import os
import re
import shutil
from collections import Counter, defaultdict

import yaml
from PIL import Image

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}
SHARED_CLASSES = {"CNV", "DME", "DRUSEN", "NORMAL"}
SPLIT_PRIORITY = {"train": 1, "val": 2, "test": 3}
CLEAN_MARKER = ".OCTBRIDGE_CLEAN_READY.json"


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
    with Image.open(path) as im:
        im = im.convert("L").resize((9, 8))
        pix = list(im.getdata())
    bits = 0
    bit = 0
    for y in range(8):
        row = pix[y * 9:(y + 1) * 9]
        for x in range(8):
            if row[x] > row[x + 1]:
                bits |= (1 << bit)
            bit += 1
    return f"{bits:016x}"


def resolve_root(config_path, raw_root):
    p = Path(raw_root).expanduser()
    if p.is_absolute():
        return p
    return (Path(config_path).resolve().parent / p).resolve()


def resolve_split_dir(root, split):
    root = Path(root)
    candidates = [split]
    if split == "val":
        candidates += ["validation", "valid"]
    for name in candidates:
        p = root / name
        if p.is_dir():
            return p
    raise FileNotFoundError(
        f"Could not find {split!r} under {root}. Tried: {candidates}"
    )


def parse_kermany_patient_id(filename, class_name=None):
    """
    OCT2017 filenames are documented as:
    (disease)-(randomized patient ID)-(image number by this patient).
    Return the randomized patient ID when the pattern is compatible.
    """
    stem = Path(filename).stem
    parts = stem.split("-")
    if len(parts) < 3:
        return None
    disease = parts[0].upper()
    if class_name and disease != str(class_name).upper():
        return None
    patient = parts[1].strip()
    if not patient:
        return None
    return patient


def scan_dataset(root, dataset, classes, oct2017_mode=False):
    rows = []
    root = Path(root)

    for source_split in ("train", "val", "test"):
        split_dir = resolve_split_dir(root, source_split)
        actual = {p.name.upper(): p for p in split_dir.iterdir() if p.is_dir()}
        missing = [c for c in classes if c.upper() not in actual]
        if missing:
            raise ValueError(
                f"{dataset}/{source_split} is missing {missing}. "
                f"Found {sorted(actual.keys())}"
            )

        for cls in classes:
            cls_dir = actual[cls.upper()]
            files = sorted(
                p for p in cls_dir.rglob("*")
                if p.is_file() and p.suffix.lower() in IMG_EXTS
            )
            for i, path in enumerate(files, 1):
                # OCT2017 public release has no true validation split. The common
                # 32-image val + 968-image test layout is the original 1000-image
                # protected test set split into two folders. Reunite them.
                if oct2017_mode and source_split in {"val", "test"}:
                    candidate_split = "test"
                else:
                    candidate_split = source_split

                pid = (
                    parse_kermany_patient_id(path.name, cls)
                    if oct2017_mode else None
                )
                rows.append({
                    "dataset": dataset,
                    "source_split": source_split,
                    "split": candidate_split,
                    "class": cls,
                    "source_path": str(path),
                    "filename": path.name,
                    "md5": md5_file(path),
                    "dhash64": dhash64(path),
                    "patient_id": pid,
                    "keep": True,
                    "reason": "",
                })
                if i % 5000 == 0:
                    print(f"  {dataset}/{source_split}/{cls}: scanned {i:,}")

    return rows


def propagate_oct2017_patient_ids(rows):
    """
    Link OCT-C8 shared-class samples to OCT2017 patient IDs when:
    1) an exact duplicate has an OCT2017 patient ID, or
    2) its Kermany-style filename contains a patient ID that exists in OCT2017.
    """
    oct_ids = {
        r["patient_id"]
        for r in rows
        if r["dataset"] == "OCT2017" and r["patient_id"]
    }

    md5_to_pid = defaultdict(set)
    for r in rows:
        if r["dataset"] == "OCT2017" and r["patient_id"]:
            md5_to_pid[r["md5"]].add(r["patient_id"])

    for r in rows:
        if r["dataset"] != "OCT-C8" or r["class"] not in SHARED_CLASSES:
            continue

        exact_ids = md5_to_pid.get(r["md5"], set())
        if len(exact_ids) == 1:
            r["patient_id"] = next(iter(exact_ids))
            continue

        candidate = parse_kermany_patient_id(r["filename"], r["class"])
        if candidate in oct_ids:
            r["patient_id"] = candidate


def _mark_lower_priority(rows, key, reason, same_class_only=False):
    groups = defaultdict(list)
    for i, r in enumerate(rows):
        if not r["keep"]:
            continue
        value = r.get(key)
        if value:
            groups[value].append(i)

    changed = 0
    for _, idxs in groups.items():
        if len(idxs) < 2:
            continue

        if same_class_only:
            by_class = defaultdict(list)
            for i in idxs:
                by_class[rows[i]["class"]].append(i)
            subgroups = by_class.values()
        else:
            subgroups = [idxs]

        for group in subgroups:
            if len(group) < 2:
                continue
            best = max(SPLIT_PRIORITY[rows[i]["split"]] for i in group)
            for i in group:
                if SPLIT_PRIORITY[rows[i]["split"]] < best and rows[i]["keep"]:
                    rows[i]["keep"] = False
                    rows[i]["reason"] = reason
                    changed += 1
    return changed


def enforce_split_separation(rows):
    """
    Test > validation > train. Lower-priority copies are excluded.
    - MD5: exact identity, regardless of class.
    - dHash: conservative near-duplicate screen; only same-class matches.
    - patient ID: patient-level protection where OCT2017 identity is available.
    """
    total = 0
    total += _mark_lower_priority(rows, "md5", "lower_priority_exact_md5")
    total += _mark_lower_priority(
        rows, "dhash64", "lower_priority_sameclass_dhash", same_class_only=True
    )
    total += _mark_lower_priority(rows, "patient_id", "lower_priority_patient")
    return total


def select_oct2017_validation_patients(rows, fraction=0.05, seed=42):
    import random

    # Work only with currently eligible OCT2017 training records.
    by_class_patient = defaultdict(lambda: defaultdict(list))
    for i, r in enumerate(rows):
        if (
            r["keep"]
            and r["dataset"] == "OCT2017"
            and r["split"] == "train"
        ):
            pid = r["patient_id"] or f"UNPARSED::{r['md5']}"
            by_class_patient[r["class"]][pid].append(i)

    rng = random.Random(seed)
    selected = {}

    for cls, patients in sorted(by_class_patient.items()):
        items = list(patients.items())
        rng.shuffle(items)
        total_images = sum(len(v) for _, v in items)
        target = max(1, int(round(total_images * fraction)))

        chosen = []
        count = 0
        # Select whole patients until approximately target image count is reached.
        for pid, idxs in items:
            if count >= target and chosen:
                break
            chosen.append(pid)
            count += len(idxs)

        selected[cls] = {
            "patients": chosen,
            "images": count,
            "target_images": target,
        }

        chosen_set = set(chosen)
        for pid, idxs in patients.items():
            if pid in chosen_set:
                for i in idxs:
                    rows[i]["split"] = "val"

    return selected



def remove_train_exact_label_conflicts(rows):
    """
    Remove ALL training copies of an exact byte-identical image when that image
    is assigned to more than one class.

    These are ambiguous/mislabeled training records, not merely duplicate
    weighting. Keeping one arbitrary label would inject label noise, so the
    conservative publication-safe policy is to exclude the whole conflicting
    MD5 group from training.
    """
    groups = defaultdict(list)
    for i, r in enumerate(rows):
        if r["keep"] and r["split"] == "train":
            groups[r["md5"]].append(i)

    removed_images = 0
    conflict_groups = 0

    for idxs in groups.values():
        classes = {rows[i]["class"] for i in idxs}
        if len(classes) <= 1:
            continue

        conflict_groups += 1
        for i in idxs:
            if rows[i]["keep"]:
                rows[i]["keep"] = False
                rows[i]["reason"] = "train_exact_label_conflict"
                removed_images += 1

    return conflict_groups, removed_images

def remove_cross_dataset_exact_train_duplicates(rows):
    """
    Exact duplicates that remain only in TRAIN across both datasets are not
    leakage, but they overweight identical content and weaken the domain-shift
    claim. Keep OCT-C8's copy (the smaller dataset) and drop OCT2017's copy.
    """
    groups = defaultdict(list)
    for i, r in enumerate(rows):
        if r["keep"] and r["split"] == "train":
            groups[r["md5"]].append(i)

    removed = 0
    for idxs in groups.values():
        datasets = {rows[i]["dataset"] for i in idxs}
        if len(datasets) < 2:
            continue
        # Exact same bytes with different labels are ambiguous; drop train copies.
        classes = {rows[i]["class"] for i in idxs}
        if len(classes) > 1:
            for i in idxs:
                rows[i]["keep"] = False
                rows[i]["reason"] = "cross_dataset_train_label_conflict"
                removed += 1
            continue

        # Prefer the smaller OCT-C8 pool for shared content.
        kept_one = False
        for i in sorted(
            idxs,
            key=lambda j: (0 if rows[j]["dataset"] == "OCT-C8" else 1, rows[j]["source_path"])
        ):
            if not kept_one:
                kept_one = True
            else:
                rows[i]["keep"] = False
                rows[i]["reason"] = "cross_dataset_train_exact_duplicate"
                removed += 1
    return removed


def remove_within_training_exact_duplicates(rows):
    """
    Collapse repeated byte-identical copies inside each dataset's training split.
    Test sets are intentionally preserved exactly for benchmark comparability.
    """
    seen = {}
    removed = 0
    for i, r in enumerate(rows):
        if not r["keep"] or r["split"] != "train":
            continue
        key = (r["dataset"], r["class"], r["md5"])
        if key in seen:
            r["keep"] = False
            r["reason"] = "within_train_exact_duplicate"
            removed += 1
        else:
            seen[key] = i
    return removed


def ensure_unique_destination(dest):
    if not dest.exists():
        return dest
    stem, suffix = dest.stem, dest.suffix
    i = 2
    while True:
        candidate = dest.with_name(f"{stem}__{i}{suffix}")
        if not candidate.exists():
            return candidate
        i += 1


def link_or_copy(src, dst, mode="hardlink"):
    src, dst = Path(src), Path(dst)
    dst.parent.mkdir(parents=True, exist_ok=True)
    if mode == "copy":
        shutil.copy2(src, dst)
        return "copy"
    try:
        os.link(src, dst)
        return "hardlink"
    except OSError:
        shutil.copy2(src, dst)
        return "copy"


def counts_table(rows):
    counts = Counter()
    for r in rows:
        if r["keep"]:
            counts[(r["dataset"], r["split"], r["class"])] += 1
    return counts


def audit_kept_rows(rows):
    kept = [r for r in rows if r["keep"]]
    violations = []

    def split_sets(key, same_class=False):
        groups = defaultdict(list)
        for r in kept:
            v = r.get(key)
            if v:
                k = (v, r["class"]) if same_class else v
                groups[k].append(r)
        return groups

    for key, same_class, label in [
        ("md5", False, "exact MD5"),
        ("dhash64", True, "same-class dHash"),
        ("patient_id", False, "patient"),
    ]:
        for k, g in split_sets(key, same_class).items():
            splits = {r["split"] for r in g}
            if "train" in splits and ("val" in splits or "test" in splits):
                violations.append({
                    "type": label,
                    "key": str(k),
                    "splits": sorted(splits),
                    "examples": [r["source_path"] for r in g[:4]],
                })

    # Exact duplicates with conflicting labels that involve training are unsafe.
    for md5, g in split_sets("md5", False).items():
        classes = {r["class"] for r in g}
        splits = {r["split"] for r in g}
        if len(classes) > 1 and "train" in splits:
            violations.append({
                "type": "train exact-label conflict",
                "key": md5,
                "splits": sorted(splits),
                "examples": [r["source_path"] for r in g[:4]],
            })

    return violations
