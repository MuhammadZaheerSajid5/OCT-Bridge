from pathlib import Path
import argparse
import json
import pandas as pd


def load_json(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def pct(x):
    return f"{100.0 * float(x):.2f}"


def main():
    ap = argparse.ArgumentParser(description="Collect controlled experiment results.")
    ap.add_argument(
        "--joint-run", default="runs/OCTBridge_clean_joint_full_seed42",
        help="Existing full joint OCT-Bridge run directory.",
    )
    ap.add_argument(
        "--direction-root", default="runs/brem_directional",
    )
    ap.add_argument(
        "--single-root", default="runs/single_dataset_controls",
    )
    ap.add_argument(
        "--output-dir", default="runs/training_comparisons",
    )
    args = ap.parse_args()

    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)

    joint = Path(args.joint_run)
    k_joint = load_json(joint / "figures" / "oct2017_test_metrics.json")
    c_joint = load_json(joint / "figures" / "octc8_test_metrics.json")

    # ---------------- BREM directional comparison ----------------
    direction_csv = Path(args.direction_root) / "directional_retraining_summary.csv"
    if direction_csv.exists():
        d = pd.read_csv(direction_csv)
        full = pd.DataFrame([{
            "variant": "full_bidirectional",
            "seed": 42,
            "best_epoch": "existing full checkpoint",
            "oct2017_accuracy": k_joint["accuracy"],
            "oct2017_macro_f1": k_joint["macro_f1"],
            "oct2017_macro_auroc": k_joint["macro_auroc_ovr"],
            "octc8_accuracy": c_joint["accuracy"],
            "octc8_macro_f1": c_joint["macro_f1"],
            "octc8_macro_auroc": c_joint["macro_auroc_ovr"],
        }])
        brem = pd.concat([full, d], ignore_index=True)
        brem.to_csv(out / "table_brem_directional.csv", index=False)

        md = [
            "| BREM configuration | OCT2017 Acc. (%) | OCT2017 Macro-F1 (%) | OCT-C8 Acc. (%) | OCT-C8 Macro-F1 (%) |",
            "|---|---:|---:|---:|---:|",
        ]
        for _, r in brem.iterrows():
            md.append(
                f"| {r['variant']} | {pct(r['oct2017_accuracy'])} | "
                f"{pct(r['oct2017_macro_f1'])} | {pct(r['octc8_accuracy'])} | "
                f"{pct(r['octc8_macro_f1'])} |"
            )
        (out / "table_brem_directional.md").write_text("\n".join(md) + "\n")

    # ---------------- Joint vs single-dataset comparison ----------------
    single_csv = Path(args.single_root) / "single_dataset_summary.csv"
    if single_csv.exists():
        s = pd.read_csv(single_csv)
        rows = []
        for dataset, joint_metrics in [("oct2017", k_joint), ("octc8", c_joint)]:
            hit = s[s["training_regime"] == f"{dataset}_only"]
            if hit.empty:
                continue
            r = hit.iloc[0]
            rows.append({
                "dataset": "OCT2017" if dataset == "oct2017" else "OCT-C8",
                "single_accuracy": r["accuracy"],
                "joint_accuracy": joint_metrics["accuracy"],
                "delta_accuracy_pp_joint_minus_single": 100.0 * (joint_metrics["accuracy"] - r["accuracy"]),
                "single_macro_f1": r["macro_f1"],
                "joint_macro_f1": joint_metrics["macro_f1"],
                "delta_macro_f1_pp_joint_minus_single": 100.0 * (joint_metrics["macro_f1"] - r["macro_f1"]),
                "single_macro_auroc": r["macro_auroc"],
                "joint_macro_auroc": joint_metrics["macro_auroc_ovr"],
            })
        comp = pd.DataFrame(rows)
        comp.to_csv(out / "table_joint_vs_single.csv", index=False)

        md = [
            "| Dataset | Single-dataset Acc. (%) | Joint Acc. (%) | Δ Acc. (pp) | Single Macro-F1 (%) | Joint Macro-F1 (%) | Δ F1 (pp) |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ]
        for _, r in comp.iterrows():
            md.append(
                f"| {r['dataset']} | {pct(r['single_accuracy'])} | {pct(r['joint_accuracy'])} | "
                f"{r['delta_accuracy_pp_joint_minus_single']:.2f} | "
                f"{pct(r['single_macro_f1'])} | {pct(r['joint_macro_f1'])} | "
                f"{r['delta_macro_f1_pp_joint_minus_single']:.2f} |"
            )
        (out / "table_joint_vs_single.md").write_text("\n".join(md) + "\n")

    print("summary files written to:", out)


if __name__ == "__main__":
    main()
