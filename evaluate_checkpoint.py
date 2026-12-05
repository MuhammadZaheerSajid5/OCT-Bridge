from pathlib import Path
import argparse
import torch
from src.utils import load_config, seed_everything, get_device
from src.data import build_datasets_and_loaders
from src.model import OCTBridge
from src.engine import evaluate_loader
from src.reporting import save_domain_results, save_prototype_plot
from src.explainability import save_gradcam_examples
from src.utils import (
    KERMANY_CLASSES, OCTC8_CLASSES,
    KERMANY_GLOBAL_INDICES, OCTC8_GLOBAL_INDICES
)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--out", default="evaluation")
    args = ap.parse_args()

    cfg = load_config(args.config)
    seed_everything(cfg["seed"])
    device = get_device()
    datasets, loaders = build_datasets_and_loaders(cfg)
    model = OCTBridge(cfg).to(device)
    ckpt = torch.load(args.checkpoint, map_location=device)
    model.load_state_dict(ckpt["model"])
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    k = evaluate_loader(
        model, loaders["oct2017_test"], device,
        KERMANY_GLOBAL_INDICES, KERMANY_CLASSES
    )
    c = evaluate_loader(
        model, loaders["octc8_test"], device,
        OCTC8_GLOBAL_INDICES, OCTC8_CLASSES
    )
    save_domain_results(k, KERMANY_CLASSES, out, cfg, "oct2017_test")
    save_domain_results(c, OCTC8_CLASSES, out, cfg, "octc8_test")
    save_prototype_plot(model, out)
    save_gradcam_examples(
        model, datasets["oct2017_test"], device, out/"gradcam_oct2017",
        cfg["evaluation"]["gradcam_examples_per_class"]
    )
    save_gradcam_examples(
        model, datasets["octc8_test"], device, out/"gradcam_octc8",
        cfg["evaluation"]["gradcam_examples_per_class"]
    )

if __name__ == "__main__":
    main()
