from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import argparse
import copy
import json
import pandas as pd
import torch
import yaml

from src.utils import (
    load_config, seed_everything, get_device, ensure_dir, save_json,
    KERMANY_CLASSES, OCTC8_CLASSES,
    KERMANY_GLOBAL_INDICES, OCTC8_GLOBAL_INDICES,
)
from src.data import build_datasets_and_loaders
from src.model import OCTBridge
from src.engine import fit, evaluate_loader
from src.integrity import resolve_root, CLEAN_MARKER


def require_verified_clean_data(cfg, config_path):
    integrity = cfg.get("integrity", {})
    if not integrity.get("require_clean_marker", False):
        return
    roots = [
        ("OCT2017", resolve_root(config_path, cfg["data"]["oct2017_root"])),
        ("OCT-C8", resolve_root(config_path, cfg["data"]["octc8_root"])),
    ]
    marker_name = integrity.get("marker_name", CLEAN_MARKER)
    for dataset, root in roots:
        marker = root / marker_name
        if not marker.exists():
            raise RuntimeError(f"{dataset} clean-data marker is missing: {marker}")
        with open(marker, "r", encoding="utf-8") as f:
            status = json.load(f)
        if status.get("status") != "PASS":
            raise RuntimeError(f"{dataset} clean data is not verified: {status.get('status')}")
    print("Clean-data integrity lock: PASS")


def evaluate_model(model, loaders, device):
    k = evaluate_loader(
        model, loaders["oct2017_test"], device,
        KERMANY_GLOBAL_INDICES, KERMANY_CLASSES,
        desc="OCT2017 Test",
    )
    c = evaluate_loader(
        model, loaders["octc8_test"], device,
        OCTC8_GLOBAL_INDICES, OCTC8_CLASSES,
        desc="OCT-C8 Test",
    )
    return k["summary"], c["summary"]


def result_row(name, cfg, ksum, csum, best_epoch):
    return {
        "variant": name,
        "seed": cfg["seed"],
        "best_epoch": best_epoch,
        "num_normal_prototypes": cfg["model"]["num_normal_prototypes"],
        "lambda_prototype_transport": cfg["loss"]["prototype_transport"],
        "lambda_counterfactual": cfg["loss"]["counterfactual"],
        "oct2017_accuracy": ksum["accuracy"],
        "oct2017_macro_f1": ksum["macro_f1"],
        "oct2017_macro_auroc": ksum["macro_auroc_ovr"],
        "octc8_accuracy": csum["accuracy"],
        "octc8_macro_f1": csum["macro_f1"],
        "octc8_macro_auroc": csum["macro_auroc_ovr"],
    }


def main():
    ap = argparse.ArgumentParser(
        description="one-factor-at-a-time OCT-Bridge parameter sensitivity."
    )
    ap.add_argument("--config", default="config_final_clean.yaml")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--output-root", default="runs/parameter_sensitivity")
    ap.add_argument(
        "--variants", nargs="+", default=[
            "nar_k4", "nar_k16", "pt_low", "pt_high", "cf_low", "cf_high"
        ],
        choices=["baseline", "nar_k4", "nar_k16", "pt_low", "pt_high", "cf_low", "cf_high"],
    )
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    base_cfg = load_config(args.config)
    base_cfg["seed"] = args.seed
    require_verified_clean_data(base_cfg, args.config)
    device = get_device()
    print("Device:", device)

    variants = {
        "baseline": {},
        "nar_k4": {("model", "num_normal_prototypes"): 4},
        "nar_k16": {("model", "num_normal_prototypes"): 16},
        "pt_low": {("loss", "prototype_transport"): 0.015},
        "pt_high": {("loss", "prototype_transport"): 0.060},
        "cf_low": {("loss", "counterfactual"): 0.025},
        "cf_high": {("loss", "counterfactual"): 0.100},
    }

    output_root = Path(args.output_root)
    output_root.mkdir(parents=True, exist_ok=True)

    rows = []
    # Preserve prior completed rows if present.
    summary_path = output_root / "parameter_sensitivity_summary.csv"
    if summary_path.exists() and not args.force:
        try:
            old = pd.read_csv(summary_path)
            rows = old.to_dict("records")
        except Exception:
            rows = []

    completed = {str(r.get("variant")) for r in rows}

    for name in args.variants:
        run_dir = ensure_dir(output_root / f"{name}_seed{args.seed}")
        result_json = run_dir / "result.json"
        if name in completed and result_json.exists() and not args.force:
            print(f"Skipping completed variant: {name}")
            continue

        print("\n" + "=" * 80)
        print(f"parameter sensitivity: {name}")
        print("=" * 80)

        cfg = copy.deepcopy(base_cfg)
        cfg["experiment_name"] = f"OCTBridge_sensitivity_{name}"
        for (section, key), value in variants[name].items():
            cfg[section][key] = value

        seed_everything(args.seed)
        with open(run_dir / "resolved_config.yaml", "w", encoding="utf-8") as f:
            yaml.safe_dump(cfg, f, sort_keys=False)

        _, loaders = build_datasets_and_loaders(cfg)
        model = OCTBridge(cfg).to(device)
        best_path = fit(model, loaders, device, cfg, run_dir)
        ckpt = torch.load(best_path, map_location=device)
        model.load_state_dict(ckpt["model"])
        ksum, csum = evaluate_model(model, loaders, device)

        save_json(ksum, run_dir / "oct2017_test_metrics.json")
        save_json(csum, run_dir / "octc8_test_metrics.json")
        row = result_row(name, cfg, ksum, csum, int(ckpt.get("epoch", -1)))
        save_json(row, result_json)

        rows = [r for r in rows if str(r.get("variant")) != name]
        rows.append(row)
        order = ["baseline", "nar_k4", "nar_k16", "pt_low", "pt_high", "cf_low", "cf_high"]
        rows.sort(key=lambda r: order.index(str(r["variant"])) if str(r["variant"]) in order else 99)
        pd.DataFrame(rows).to_csv(summary_path, index=False)
        print("Result:", row)

    print("\nFinished requested parameter sensitivity runs.")
    print("Summary:", summary_path)


if __name__ == "__main__":
    main()
