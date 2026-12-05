from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
import argparse
import copy
import json
import types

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
            raise RuntimeError(
                f"{dataset} clean-data marker is missing: {marker}\n"
                "Run verify_clean_data.py before this experiment."
            )
        with open(marker, "r", encoding="utf-8") as f:
            status = json.load(f)
        if status.get("status") != "PASS":
            raise RuntimeError(
                f"{dataset} clean data is not verified (status={status.get('status')})."
            )
    print("Clean-data integrity lock: PASS")


def _run_bissm(layer, x, scan_mode):
    """Run one trained BiSSM1D layer with a controlled scan direction."""
    residual = x
    x = layer.norm(x)
    u, gate = layer.in_proj(x).chunk(2, dim=-1)
    u = layer.local(u.transpose(1, 2)).transpose(1, 2)

    if scan_mode == "bidirectional":
        y = 0.5 * (layer._scan(u, False) + layer._scan(u, True))
    elif scan_mode == "forward_only":
        y = layer._scan(u, False)
    elif scan_mode == "reverse_only":
        y = layer._scan(u, True)
    else:
        raise ValueError(f"Unknown scan_mode: {scan_mode}")

    y = y * torch.sigmoid(gate)
    y = layer.out_proj(y)
    return residual + layer.dropout(y)


def patch_brem(model, variant):
    """
    Patch only the BREM computation while preserving exactly the same trainable
    parameters and state-dict structure.

    Variants:
      full         : bidirectional row + column (original OCT-Bridge)
      forward_only : forward recurrence only on row + column sequences
      reverse_only : reverse recurrence only on row + column sequences
      row_only     : bidirectional recurrence on rows only
      column_only  : bidirectional recurrence on columns only
    """
    allowed = {"full", "forward_only", "reverse_only", "row_only", "column_only"}
    if variant not in allowed:
        raise ValueError(f"Unknown variant {variant}; choose from {sorted(allowed)}")

    if variant == "full":
        scan_mode = "bidirectional"
        axis_mode = "both"
    elif variant in {"forward_only", "reverse_only"}:
        scan_mode = variant
        axis_mode = "both"
    elif variant == "row_only":
        scan_mode = "bidirectional"
        axis_mode = "row"
    else:
        scan_mode = "bidirectional"
        axis_mode = "column"

    def controlled_forward(self, x):
        B, D, H, W = x.shape
        maps = []

        if axis_mode in {"both", "row"}:
            rows = x.permute(0, 2, 3, 1).reshape(B * H, W, D)
            for layer in self.row_layers:
                rows = _run_bissm(layer, rows, scan_mode)
            row_map = rows.reshape(B, H, W, D).permute(0, 3, 1, 2)
            maps.append(row_map)

        if axis_mode in {"both", "column"}:
            cols = x.permute(0, 3, 2, 1).reshape(B * W, H, D)
            for layer in self.col_layers:
                cols = _run_bissm(layer, cols, scan_mode)
            col_map = cols.reshape(B, W, H, D).permute(0, 3, 2, 1)
            maps.append(col_map)

        mixed = maps[0] if len(maps) == 1 else 0.5 * (maps[0] + maps[1])
        return x + self.fuse(mixed)

    model.brem.forward = types.MethodType(controlled_forward, model.brem)
    return model


def evaluate_and_save(model, loaders, device, out_dir):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    ktest = evaluate_loader(
        model, loaders["oct2017_test"], device,
        KERMANY_GLOBAL_INDICES, KERMANY_CLASSES,
        desc="OCT2017 Test",
    )
    ctest = evaluate_loader(
        model, loaders["octc8_test"], device,
        OCTC8_GLOBAL_INDICES, OCTC8_CLASSES,
        desc="OCT-C8 Test",
    )

    save_json(ktest["summary"], out_dir / "oct2017_test_metrics.json")
    save_json(ctest["summary"], out_dir / "octc8_test_metrics.json")

    pd.DataFrame({
        "path": ktest["paths"],
        "y_true_local": ktest["y_local"],
        "y_pred_local": ktest["probs_local"].argmax(1),
        "confidence": ktest["probs_local"].max(1),
    }).to_csv(out_dir / "oct2017_test_predictions.csv", index=False)

    pd.DataFrame({
        "path": ctest["paths"],
        "y_true_local": ctest["y_local"],
        "y_pred_local": ctest["probs_local"].argmax(1),
        "confidence": ctest["probs_local"].max(1),
    }).to_csv(out_dir / "octc8_test_predictions.csv", index=False)

    return ktest["summary"], ctest["summary"]


def main():
    ap = argparse.ArgumentParser(
        description="controlled retraining of BREM directional variants."
    )
    ap.add_argument("--config", default="config_final_clean.yaml")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument(
        "--variants", nargs="+",
        default=["forward_only", "reverse_only", "row_only", "column_only"],
        choices=["full", "forward_only", "reverse_only", "row_only", "column_only"],
        help="Variants to retrain. The existing full model can remain the baseline.",
    )
    ap.add_argument(
        "--output-root", default="runs/brem_directional",
    )
    args = ap.parse_args()

    base_cfg = load_config(args.config)
    require_verified_clean_data(base_cfg, args.config)
    device = get_device()
    print("Device:", device)

    all_rows = []

    for variant in args.variants:
        print("\n" + "=" * 80)
        print(f"BREM controlled retraining: {variant}")
        print("=" * 80)

        cfg = copy.deepcopy(base_cfg)
        cfg["seed"] = args.seed
        cfg["experiment_name"] = f"OCTBridge_BREM_{variant}"
        seed_everything(args.seed)

        run_dir = ensure_dir(Path(args.output_root) / f"{variant}_seed{args.seed}")
        with open(run_dir / "resolved_config.yaml", "w", encoding="utf-8") as f:
            yaml.safe_dump(cfg, f, sort_keys=False)

        # Rebuild loaders for each variant after resetting the seed so data
        # sampling/augmentation follows the same deterministic initialization.
        _, loaders = build_datasets_and_loaders(cfg)
        model = OCTBridge(cfg).to(device)
        patch_brem(model, variant)

        best_path = fit(model, loaders, device, cfg, run_dir)
        ckpt = torch.load(best_path, map_location=device)
        model.load_state_dict(ckpt["model"])
        patch_brem(model, variant)

        ksum, csum = evaluate_and_save(model, loaders, device, run_dir)

        row = {
            "variant": variant,
            "seed": args.seed,
            "best_epoch": int(ckpt.get("epoch", -1)),
            "oct2017_accuracy": ksum["accuracy"],
            "oct2017_macro_f1": ksum["macro_f1"],
            "oct2017_macro_auroc": ksum["macro_auroc_ovr"],
            "octc8_accuracy": csum["accuracy"],
            "octc8_macro_f1": csum["macro_f1"],
            "octc8_macro_auroc": csum["macro_auroc_ovr"],
        }
        all_rows.append(row)
        pd.DataFrame(all_rows).to_csv(
            Path(args.output_root) / "directional_retraining_summary.csv", index=False
        )
        print("Result:", row)

    print("\nFinished all requested directional variants.")
    print("Summary:", Path(args.output_root) / "directional_retraining_summary.csv")


if __name__ == "__main__":
    main()
