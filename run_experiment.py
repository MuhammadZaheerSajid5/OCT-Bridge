from pathlib import Path
import argparse
import shutil
import torch
import yaml

from src.utils import load_config, seed_everything, get_device, ensure_dir, save_json
from src.integrity import resolve_root, CLEAN_MARKER
from src.data import build_datasets_and_loaders
from src.model import OCTBridge
from src.engine import fit, evaluate_loader
from src.complexity import measure_complexity
from src.explainability import save_gradcam_examples
from src.reporting import (
    dataset_distribution_table, save_domain_results, save_prototype_plot,
    save_shared_cross_dataset_embedding
)
from src.plots import plot_history
from src.utils import (
    KERMANY_CLASSES, OCTC8_CLASSES,
    KERMANY_GLOBAL_INDICES, OCTC8_GLOBAL_INDICES
)


def require_verified_clean_data(cfg, config_path):
    integrity = cfg.get("integrity", {})
    if not integrity.get("require_clean_marker", False):
        return

    roots = [
        ("OCT2017", resolve_root(config_path, cfg["data"]["oct2017_root"])),
        ("OCT-C8", resolve_root(config_path, cfg["data"]["octc8_root"])),
    ]
    import json
    for dataset, root in roots:
        marker = root / integrity.get("marker_name", CLEAN_MARKER)
        if not marker.exists():
            raise RuntimeError(
                f"{dataset} clean-data marker is missing: {marker}\n"
                "Run verify_clean_data.py before training."
            )
        with open(marker, "r", encoding="utf-8") as f:
            status = json.load(f)
        if status.get("status") != "PASS":
            raise RuntimeError(
                f"{dataset} clean data is not verified (status={status.get('status')}).\n"
                "Run verify_clean_data.py before training."
            )
    print("Clean-data integrity lock: PASS")

def apply_ablation(cfg, name):
    if name == "full":
        return
    if name == "backbone":
        cfg["model"]["enable_nar"] = False
        cfg["model"]["enable_brem"] = False
        cfg["model"]["enable_counterfactual_style"] = False
        cfg["model"]["enable_prototype_transport"] = False
        cfg["loss"]["contrastive"] = 0.0
    elif name == "nar":
        cfg["model"]["enable_nar"] = True
        cfg["model"]["enable_brem"] = False
        cfg["model"]["enable_counterfactual_style"] = False
        cfg["model"]["enable_prototype_transport"] = False
        cfg["loss"]["contrastive"] = 0.0
    elif name == "nar_brem":
        cfg["model"]["enable_nar"] = True
        cfg["model"]["enable_brem"] = True
        cfg["model"]["enable_counterfactual_style"] = False
        cfg["model"]["enable_prototype_transport"] = False
        cfg["loss"]["contrastive"] = 0.0
    elif name == "nar_brem_pt":
        cfg["model"]["enable_nar"] = True
        cfg["model"]["enable_brem"] = True
        cfg["model"]["enable_counterfactual_style"] = False
        cfg["model"]["enable_prototype_transport"] = True
    else:
        raise ValueError(f"Unknown ablation: {name}")

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument(
        "--ablation",
        choices=["full", "backbone", "nar", "nar_brem", "nar_brem_pt"],
        default="full",
    )
    args = ap.parse_args()

    cfg = load_config(args.config)
    require_verified_clean_data(cfg, args.config)
    if args.seed is not None:
        cfg["seed"] = args.seed
    apply_ablation(cfg, args.ablation)
    seed_everything(cfg["seed"])

    run_name = f'{cfg["experiment_name"]}_{args.ablation}_seed{cfg["seed"]}'
    run_dir = ensure_dir(Path(cfg["output_dir"]) / run_name)
    with open(run_dir / "resolved_config.yaml", "w") as f:
        yaml.safe_dump(cfg, f, sort_keys=False)

    device = get_device()
    print("Device:", device)
    datasets, loaders = build_datasets_and_loaders(cfg)
    dataset_distribution_table(datasets, run_dir)

    model = OCTBridge(cfg).to(device)
    measure_complexity(
        model, device, cfg["data"]["image_size"],
        run_dir / "computational_complexity.json",
        cfg["evaluation"]["latency_warmup"],
        cfg["evaluation"]["latency_runs"],
    )

    best_path = fit(model, loaders, device, cfg, run_dir)
    ckpt = torch.load(best_path, map_location=device)
    model.load_state_dict(ckpt["model"])

    plot_history(run_dir / "history.csv", run_dir / "figures")

    ktest = evaluate_loader(
        model, loaders["oct2017_test"], device,
        KERMANY_GLOBAL_INDICES, KERMANY_CLASSES
    )
    ctest = evaluate_loader(
        model, loaders["octc8_test"], device,
        OCTC8_GLOBAL_INDICES, OCTC8_CLASSES
    )
    save_domain_results(
        ktest, KERMANY_CLASSES, run_dir / "figures", cfg, "oct2017_test"
    )
    save_domain_results(
        ctest, OCTC8_CLASSES, run_dir / "figures", cfg, "octc8_test"
    )
    save_prototype_plot(model, run_dir / "figures")
    save_shared_cross_dataset_embedding(
        ktest, ctest, run_dir / "figures", cfg
    )

    save_gradcam_examples(
        model, datasets["oct2017_test"], device,
        run_dir / "figures" / "gradcam_oct2017",
        cfg["evaluation"]["gradcam_examples_per_class"],
    )
    save_gradcam_examples(
        model, datasets["octc8_test"], device,
        run_dir / "figures" / "gradcam_octc8",
        cfg["evaluation"]["gradcam_examples_per_class"],
    )

    print("\nFinished.")
    print("Best checkpoint:", best_path)
    print("OCT2017 test:", ktest["summary"])
    print("OCT-C8 test:", ctest["summary"])
    print("All paper figures:", run_dir / "figures")

if __name__ == "__main__":
    main()
