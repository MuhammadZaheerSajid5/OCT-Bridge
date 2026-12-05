from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
import argparse
import copy
import json
import math

import pandas as pd
import torch
import yaml
from torch.optim import AdamW
from tqdm import tqdm

from src.utils import (
    load_config, seed_everything, get_device, ensure_dir, save_json,
    KERMANY_CLASSES, OCTC8_CLASSES,
    KERMANY_GLOBAL_INDICES, OCTC8_GLOBAL_INDICES,
    DOMAIN_KERMANY, DOMAIN_OCTC8,
)
from src.data import build_datasets_and_loaders
from src.model import OCTBridge
from src.engine import evaluate_loader
from src.integrity import resolve_root, CLEAN_MARKER
from src.losses import (
    heterogeneous_cross_entropy,
    supervised_contrastive_loss,
    diversity_loss,
    normal_relative_residual_loss,
)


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


def make_optimizer(model, cfg):
    backbone_ids = {id(p) for p in model.backbone.parameters()}
    backbone_params, head_params = [], []
    for p in model.parameters():
        if not p.requires_grad:
            continue
        (backbone_params if id(p) in backbone_ids else head_params).append(p)
    return AdamW([
        {"params": backbone_params, "lr": cfg["train"]["lr_backbone"]},
        {"params": head_params, "lr": cfg["train"]["lr_head"]},
    ], weight_decay=cfg["train"]["weight_decay"])


def make_scheduler(optimizer, cfg):
    epochs = int(cfg["train"]["epochs"])
    warm = int(cfg["train"].get("warmup_epochs", 3))

    def lr_lambda(epoch):
        if epoch < warm:
            return max(1e-3, (epoch + 1) / max(1, warm))
        progress = (epoch - warm) / max(1, epochs - warm)
        return 0.5 * (1.0 + math.cos(math.pi * progress))

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


def aux_scale(epoch, cfg):
    start = int(cfg["train"].get("aux_start_epoch", 1))
    ramp = max(1, int(cfg["train"].get("aux_ramp_epochs", 4)))
    if epoch <= start:
        return 0.0
    return min(1.0, (epoch - start) / ramp)


def next_or_reset(iterator, loader):
    try:
        return next(iterator), iterator
    except StopIteration:
        iterator = iter(loader)
        return next(iterator), iterator


def single_domain_loss(model, outputs, labels, domains, cfg, scale, dataset_name):
    """
    Same within-dataset objectives as OCT-Bridge, while removing objectives that
    mathematically require two repositories (cross-dataset prototype transport
    and counterfactual cross-domain style exchange).
    """
    lcfg = cfg["loss"]
    cls = heterogeneous_cross_entropy(
        outputs["logits"], labels, domains,
        label_smoothing=cfg["train"].get("label_smoothing", 0.0),
    )
    total = lcfg["cls"] * cls

    con = supervised_contrastive_loss(
        outputs["embedding"], labels, lcfg["contrastive_temperature"]
    )
    total = total + scale * lcfg["contrastive"] * con

    if cfg["model"].get("enable_nar", True):
        nar = normal_relative_residual_loss(outputs, labels).to(cls.dtype)
    else:
        nar = cls.new_tensor(0.0)
    total = total + scale * lcfg["normal_residual"] * nar

    if dataset_name == "oct2017":
        active_proto = model.bridge.kermany_prototypes
    else:
        active_proto = model.bridge.octc8_prototypes

    div = diversity_loss(active_proto)
    if cfg["model"].get("enable_nar", True):
        div = div + diversity_loss(model.nar.prototypes)
    total = total + scale * lcfg["prototype_diversity"] * div

    zero = cls.new_tensor(0.0)
    return total, {
        "total": total,
        "cls": cls,
        "contrastive": con,
        "normal_residual": nar,
        "prototype_diversity": div,
        "prototype_transport": zero,
        "counterfactual": zero,
        "aux_scale": cls.new_tensor(float(scale)),
    }


def train_one_epoch_single(model, loader, optimizer, device, cfg, scaler, epoch, dataset_name):
    model.train()
    iterator = iter(loader)
    requested_steps = int(cfg["train"].get("steps_per_epoch", len(loader)))
    steps = requested_steps  # cycle loader to match the joint per-dataset optimization budget
    scale = aux_scale(epoch, cfg)
    totals = {}
    correct = 0
    seen = 0

    domain_id = DOMAIN_KERMANY if dataset_name == "oct2017" else DOMAIN_OCTC8
    pbar = tqdm(
        range(steps),
        desc=f"Epoch {epoch}/{cfg['train']['epochs']} [{dataset_name} only]",
        dynamic_ncols=True,
    )

    for _ in pbar:
        batch, iterator = next_or_reset(iterator, loader)
        images = batch["image"].to(device, non_blocking=True)
        labels = batch["label"].to(device, non_blocking=True)
        domains = torch.full_like(labels, domain_id)

        optimizer.zero_grad(set_to_none=True)
        use_amp = cfg["train"].get("amp", True) and device.type == "cuda"
        with torch.autocast(device_type=device.type, enabled=use_amp):
            # No cf_permutation: cross-domain style exchange is unavailable in a
            # true single-repository control.
            outputs = model(images, domains, cf_permutation=None)
            loss, parts = single_domain_loss(
                model, outputs, labels, domains, cfg, scale, dataset_name
            )

        if not torch.isfinite(loss):
            raise FloatingPointError(
                f"Non-finite loss at epoch {epoch}: {float(loss.detach())}"
            )

        if scaler is not None:
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg["train"]["grad_clip"])
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg["train"]["grad_clip"])
            optimizer.step()

        bs = labels.numel()
        seen += bs
        correct += (outputs["logits"].argmax(1) == labels).sum().item()
        for k, v in parts.items():
            totals[k] = totals.get(k, 0.0) + float(v.detach()) * bs

        pbar.set_postfix(
            loss=f"{float(parts['total'].detach()):.3f}",
            acc=f"{correct/max(seen,1):.3f}",
            aux=f"{scale:.2f}",
        )

    out = {f"train_{k}": v / seen for k, v in totals.items()}
    out["train_accuracy"] = correct / max(seen, 1)
    out["train_steps"] = steps
    return out


def fit_single(model, train_loader, val_loader, device, cfg, run_dir,
               dataset_name, valid_indices, class_names):
    optimizer = make_optimizer(model, cfg)
    scheduler = make_scheduler(optimizer, cfg)
    scaler = (
        torch.cuda.amp.GradScaler(enabled=cfg["train"].get("amp", True))
        if device.type == "cuda" else None
    )

    best = -1.0
    bad_epochs = 0
    history = []
    best_path = Path(run_dir) / "best_model.pt"

    for epoch in range(1, int(cfg["train"]["epochs"]) + 1):
        tr = train_one_epoch_single(
            model, train_loader, optimizer, device, cfg, scaler, epoch, dataset_name
        )
        val = evaluate_loader(
            model, val_loader, device, valid_indices, class_names,
            desc=f"Epoch {epoch}/{cfg['train']['epochs']} [{dataset_name} Val]",
        )
        selection = val["summary"]["macro_f1"]

        row = {
            "epoch": epoch,
            "train_loss": tr["train_total"],
            "train_accuracy": tr["train_accuracy"],
            "train_steps": tr["train_steps"],
            "train_aux_scale": tr["train_aux_scale"],
            "val_loss": val["summary"]["loss"],
            "val_accuracy": val["summary"]["accuracy"],
            "val_macro_f1": val["summary"]["macro_f1"],
            "val_macro_auroc": val["summary"]["macro_auroc_ovr"],
            "learning_rate_backbone": optimizer.param_groups[0]["lr"],
            "learning_rate_head": optimizer.param_groups[-1]["lr"],
        }
        history.append(row)
        pd.DataFrame(history).to_csv(Path(run_dir) / "history.csv", index=False)

        print(
            f"Epoch {epoch:02d}: train loss={tr['train_total']:.4f}, "
            f"train acc={tr['train_accuracy']:.4f}, val acc={val['summary']['accuracy']:.4f}, "
            f"val F1={selection:.4f}"
        )

        if selection > best:
            best = selection
            bad_epochs = 0
            torch.save({
                "model": model.state_dict(),
                "epoch": epoch,
                "val_selection_score": selection,
                "dataset": dataset_name,
                "config": cfg,
            }, best_path)
            print("Saved:", best_path)
        else:
            bad_epochs += 1
            if bad_epochs >= int(cfg["train"]["patience"]):
                print("Early stopping.")
                break

        scheduler.step()

    return best_path


def run_dataset(base_cfg, loaders, device, dataset_name, seed, output_root):
    cfg = copy.deepcopy(base_cfg)
    cfg["seed"] = seed
    cfg["model"]["enable_counterfactual_style"] = False
    cfg["model"]["enable_prototype_transport"] = False

    if dataset_name == "oct2017":
        train_loader = loaders["oct2017_train"]
        val_loader = loaders["oct2017_val"]
        test_loader = loaders["oct2017_test"]
        valid_indices = KERMANY_GLOBAL_INDICES
        class_names = KERMANY_CLASSES
    elif dataset_name == "octc8":
        train_loader = loaders["octc8_train"]
        val_loader = loaders["octc8_val"]
        test_loader = loaders["octc8_test"]
        valid_indices = OCTC8_GLOBAL_INDICES
        class_names = OCTC8_CLASSES
    else:
        raise ValueError(dataset_name)

    seed_everything(seed)
    run_dir = ensure_dir(Path(output_root) / f"{dataset_name}_only_seed{seed}")
    with open(run_dir / "resolved_config.yaml", "w", encoding="utf-8") as f:
        yaml.safe_dump(cfg, f, sort_keys=False)

    model = OCTBridge(cfg).to(device)
    best_path = fit_single(
        model, train_loader, val_loader, device, cfg, run_dir,
        dataset_name, valid_indices, class_names,
    )

    ckpt = torch.load(best_path, map_location=device)
    model.load_state_dict(ckpt["model"])
    test = evaluate_loader(
        model, test_loader, device, valid_indices, class_names,
        desc=f"{dataset_name} Test",
    )

    save_json(test["summary"], run_dir / "test_metrics.json")
    pd.DataFrame({
        "path": test["paths"],
        "y_true_local": test["y_local"],
        "y_pred_local": test["probs_local"].argmax(1),
        "confidence": test["probs_local"].max(1),
    }).to_csv(run_dir / "test_predictions.csv", index=False)

    return {
        "training_regime": f"{dataset_name}_only",
        "seed": seed,
        "best_epoch": int(ckpt.get("epoch", -1)),
        "accuracy": test["summary"]["accuracy"],
        "macro_f1": test["summary"]["macro_f1"],
        "macro_auroc": test["summary"]["macro_auroc_ovr"],
        "test_loss": test["summary"]["loss"],
    }


def main():
    ap = argparse.ArgumentParser(
        description="single-dataset controls for OCT-Bridge."
    )
    ap.add_argument("--config", default="config_final_clean.yaml")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument(
        "--datasets", nargs="+", default=["oct2017", "octc8"],
        choices=["oct2017", "octc8"],
    )
    ap.add_argument(
        "--output-root", default="runs/single_dataset_controls"
    )
    args = ap.parse_args()

    base_cfg = load_config(args.config)
    require_verified_clean_data(base_cfg, args.config)
    seed_everything(args.seed)
    device = get_device()
    print("Device:", device)

    # Build once from the exact same leakage-safe folders and transforms used by
    # the joint model. Training samplers are class-balanced as in the main run.
    _, loaders = build_datasets_and_loaders(base_cfg)

    rows = []
    for dataset_name in args.datasets:
        print("\n" + "=" * 80)
        print(f"Single-dataset controlled training: {dataset_name}")
        print("=" * 80)
        rows.append(
            run_dataset(base_cfg, loaders, device, dataset_name,
                        args.seed, args.output_root)
        )
        pd.DataFrame(rows).to_csv(
            Path(args.output_root) / "single_dataset_summary.csv", index=False
        )
        print("Result:", rows[-1])

    print("\nFinished single-dataset controls.")
    print("Summary:", Path(args.output_root) / "single_dataset_summary.csv")


if __name__ == "__main__":
    main()
