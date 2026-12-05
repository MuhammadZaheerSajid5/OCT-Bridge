from pathlib import Path
import argparse
import copy
import json
import pandas as pd
import torch

from src.utils import (
    load_config,
    seed_everything,
    get_device,
    ensure_dir,
    KERMANY_CLASSES,
    OCTC8_CLASSES,
    KERMANY_GLOBAL_INDICES,
    OCTC8_GLOBAL_INDICES,
)
from src.data import build_datasets_and_loaders
from src.model import OCTBridge
from src.engine import evaluate_loader


def load_trained_model(config_path, checkpoint_path, device):
    cfg = load_config(config_path)
    seed_everything(cfg["seed"])

    # Keep architecture identical to the trained full model.
    cfg["model"]["enable_nar"] = True
    cfg["model"]["enable_brem"] = True
    cfg["model"]["enable_counterfactual_style"] = True
    cfg["model"]["enable_prototype_transport"] = True

    model = OCTBridge(cfg).to(device)

    ckpt = torch.load(checkpoint_path, map_location=device)
    state = ckpt["model"] if isinstance(ckpt, dict) and "model" in ckpt else ckpt
    model.load_state_dict(state, strict=True)
    model.eval()

    return cfg, model


def evaluate_variant(model, loaders, device, name, enable_nar, enable_brem):
    # These two modules physically affect inference, so they can be bypassed
    # without retraining. Counterfactual-style and prototype-transport losses
    # are training-only objectives and cannot be meaningfully removed here.
    model.enable_nar = enable_nar
    model.enable_brem = enable_brem

    print(f"\n{'='*72}")
    print(f"Variant: {name}")
    print(f"NAR={enable_nar} | BREM={enable_brem}")
    print(f"{'='*72}")

    oct2017 = evaluate_loader(
        model,
        loaders["oct2017_test"],
        device,
        KERMANY_GLOBAL_INDICES,
        KERMANY_CLASSES,
        desc=f"{name} [OCT2017 Test]",
    )

    octc8 = evaluate_loader(
        model,
        loaders["octc8_test"],
        device,
        OCTC8_GLOBAL_INDICES,
        OCTC8_CLASSES,
        desc=f"{name} [OCT-C8 Test]",
    )

    return oct2017["summary"], octc8["summary"]


def compact_metrics(summary):
    return {
        "accuracy": float(summary["accuracy"]),
        "macro_f1": float(summary["macro_f1"]),
        "macro_auroc": float(summary["macro_auroc_ovr"]),
        "macro_precision": float(summary["macro_precision"]),
        "macro_recall": float(summary["macro_recall_sensitivity"]),
        "specificity": float(summary["macro_specificity"]),
        "ece": float(summary["ece_15bin"]),
        "nll": float(summary["negative_log_likelihood"]),
    }


def main():
    parser = argparse.ArgumentParser(
        description="Post-hoc OCT-Bridge ablation using the existing trained checkpoint."
    )
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument(
        "--checkpoint",
        default="runs/OCTBridge_joint_full_seed42/best_model.pt",
    )
    parser.add_argument(
        "--out",
        default="runs/OCTBridge_joint_full_seed42/posthoc_ablation",
    )
    args = parser.parse_args()

    checkpoint = Path(args.checkpoint)
    if not checkpoint.exists():
        raise FileNotFoundError(
            f"Checkpoint not found: {checkpoint}\n"
            "Pass the correct file using --checkpoint."
        )

    device = get_device()
    print("Device:", device)
    print("Checkpoint:", checkpoint)

    cfg, model = load_trained_model(args.config, checkpoint, device)

    # For maximum Mac stability during evaluation.
    cfg["data"]["num_workers"] = 0
    cfg["data"]["pin_memory"] = False

    _, loaders = build_datasets_and_loaders(cfg)

    variants = [
        ("Full OCT-Bridge", True, True),
        ("No NAR", False, True),
        ("No BREM", True, False),
        ("No NAR + No BREM", False, False),
    ]

    rows = []
    full_results = None

    for name, use_nar, use_brem in variants:
        r17, rc8 = evaluate_variant(
            model, loaders, device, name, use_nar, use_brem
        )

        m17 = compact_metrics(r17)
        mc8 = compact_metrics(rc8)

        if name == "Full OCT-Bridge":
            full_results = {
                "oct2017_accuracy": m17["accuracy"],
                "oct2017_macro_f1": m17["macro_f1"],
                "octc8_accuracy": mc8["accuracy"],
                "octc8_macro_f1": mc8["macro_f1"],
            }

        row = {
            "variant": name,
            "NAR": use_nar,
            "BREM": use_brem,

            "OCT2017_Accuracy": m17["accuracy"],
            "OCT2017_MacroF1": m17["macro_f1"],
            "OCT2017_AUROC": m17["macro_auroc"],
            "OCT2017_ECE": m17["ece"],

            "OCTC8_Accuracy": mc8["accuracy"],
            "OCTC8_MacroF1": mc8["macro_f1"],
            "OCTC8_AUROC": mc8["macro_auroc"],
            "OCTC8_ECE": mc8["ece"],
        }
        rows.append(row)

    df = pd.DataFrame(rows)

    # Add performance drops relative to the trained full model.
    full_row = df.iloc[0]
    df["Delta_OCT2017_Accuracy"] = (
        df["OCT2017_Accuracy"] - full_row["OCT2017_Accuracy"]
    )
    df["Delta_OCT2017_MacroF1"] = (
        df["OCT2017_MacroF1"] - full_row["OCT2017_MacroF1"]
    )
    df["Delta_OCTC8_Accuracy"] = (
        df["OCTC8_Accuracy"] - full_row["OCTC8_Accuracy"]
    )
    df["Delta_OCTC8_MacroF1"] = (
        df["OCTC8_MacroF1"] - full_row["OCTC8_MacroF1"]
    )

    out_dir = ensure_dir(args.out)
    csv_path = Path(out_dir) / "posthoc_ablation_results.csv"
    json_path = Path(out_dir) / "posthoc_ablation_results.json"
    md_path = Path(out_dir) / "posthoc_ablation_table.md"

    df.to_csv(csv_path, index=False)

    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(df.to_dict(orient="records"), f, indent=2)

    # Paper-friendly compact table.
    paper = df[
        [
            "variant",
            "OCT2017_Accuracy",
            "OCT2017_MacroF1",
            "OCTC8_Accuracy",
            "OCTC8_MacroF1",
        ]
    ].copy()

    for col in paper.columns[1:]:
        paper[col] = (paper[col] * 100).map(lambda x: f"{x:.2f}")

    with open(md_path, "w", encoding="utf-8") as f:
        f.write("# Post-hoc Inference Ablation\n\n")
        f.write(paper.to_markdown(index=False))
        f.write(
            "\n\nNote: This is a no-retraining inference-time necessity test. "
            "NAR and BREM are bypassed after training. It is not equivalent to "
            "training each architectural variant from scratch. Prototype Transport "
            "and Counterfactual Style Intervention are training-only objectives and "
            "cannot be ablated fairly from a fixed checkpoint.\n"
        )

    print("\n\nPOST-HOC ABLATION RESULTS")
    print("=" * 100)
    print(
        df[
            [
                "variant",
                "OCT2017_Accuracy",
                "OCT2017_MacroF1",
                "OCTC8_Accuracy",
                "OCTC8_MacroF1",
                "Delta_OCT2017_Accuracy",
                "Delta_OCTC8_Accuracy",
            ]
        ].to_string(index=False)
    )

    print("\nSaved:")
    print(csv_path)
    print(json_path)
    print(md_path)

    print(
        "\nIMPORTANT: No training was performed. "
        "For a publication-grade ablation of Prototype Transport or "
        "Counterfactual Style Intervention, those variants must be retrained."
    )


if __name__ == "__main__":
    main()
