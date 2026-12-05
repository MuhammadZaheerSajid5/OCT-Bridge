from pathlib import Path
import math
import numpy as np
import pandas as pd
import torch
from torch.optim import AdamW
from tqdm import tqdm
from .losses import compute_losses
from .metrics import localize_targets_and_probs, compute_metrics
from .utils import (
    KERMANY_GLOBAL_INDICES, OCTC8_GLOBAL_INDICES,
    KERMANY_CLASSES, OCTC8_CLASSES,
    DOMAIN_KERMANY, DOMAIN_OCTC8,
)

def _next_or_reset(iterator, loader):
    try:
        return next(iterator), iterator
    except StopIteration:
        iterator = iter(loader)
        return next(iterator), iterator

def _cross_domain_permutation(domains):
    perm = torch.arange(len(domains), device=domains.device)
    k = torch.where(domains == 0)[0]
    c = torch.where(domains == 1)[0]
    if len(k) and len(c):
        perm[k] = c[torch.randint(0, len(c), (len(k),), device=domains.device)]
        perm[c] = k[torch.randint(0, len(k), (len(c),), device=domains.device)]
    return perm

def _cat_batches(a, b, device):
    """
    Join one OCT2017 batch and one OCT-C8 batch.

    Domain IDs are created explicitly here rather than inherited from dataset
    metadata. This makes the heterogeneous loss invariant to stale/corrupt
    domain fields and is safer across DataLoader/MPS combinations.
    """
    k_images = a["image"].to(device, non_blocking=True)
    c_images = b["image"].to(device, non_blocking=True)
    k_labels = a["label"].to(device, non_blocking=True)
    c_labels = b["label"].to(device, non_blocking=True)

    images = torch.cat([k_images, c_images], dim=0)
    labels = torch.cat([k_labels, c_labels], dim=0)

    k_domains = torch.full_like(k_labels, DOMAIN_KERMANY)
    c_domains = torch.full_like(c_labels, DOMAIN_OCTC8)
    domains = torch.cat([k_domains, c_domains], dim=0)

    return images, labels, domains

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
    epochs = cfg["train"]["epochs"]
    warm = cfg["train"].get("warmup_epochs", 3)
    def lr_lambda(epoch):
        if epoch < warm:
            return max(1e-3, (epoch + 1) / max(1, warm))
        progress = (epoch - warm) / max(1, epochs - warm)
        return 0.5 * (1.0 + math.cos(math.pi * progress))
    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

def _aux_scale(epoch, cfg):
    start = int(cfg["train"].get("aux_start_epoch", 1))
    ramp = max(1, int(cfg["train"].get("aux_ramp_epochs", 4)))
    if epoch <= start:
        return 0.0
    return min(1.0, (epoch - start) / ramp)

def train_one_epoch(model, oct2017_loader, c8_loader, optimizer, device, cfg, scaler, epoch):
    model.train()
    k_it, c_it = iter(oct2017_loader), iter(c8_loader)
    max_steps = max(len(oct2017_loader), len(c8_loader))
    steps = min(int(cfg["train"].get("steps_per_epoch", max_steps)), max_steps)
    aux_scale = _aux_scale(epoch, cfg)
    totals = {}
    correct = 0
    seen = 0
    total_epochs = cfg["train"]["epochs"]

    pbar = tqdm(
        range(steps),
        desc=f"Epoch {epoch}/{total_epochs} [Train]",
        leave=True,
        dynamic_ncols=True,
    )
    for _ in pbar:
        kb, k_it = _next_or_reset(k_it, oct2017_loader)
        cb, c_it = _next_or_reset(c_it, c8_loader)
        images, labels, domains = _cat_batches(kb, cb, device)
        perm = _cross_domain_permutation(domains)

        optimizer.zero_grad(set_to_none=True)
        use_amp = cfg["train"].get("amp", True) and device.type == "cuda"
        with torch.autocast(device_type=device.type, enabled=use_amp):
            outputs = model(images, domains, cf_permutation=perm)
            loss, parts = compute_losses(
                model, outputs, labels, domains, cfg, aux_scale=aux_scale
            )

        if not torch.isfinite(loss):
            raise FloatingPointError(
                f"Non-finite loss detected at epoch {epoch}: {float(loss.detach())}"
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
            total=f"{float(parts['total'].detach()):.3f}",
            cls=f"{float(parts['cls'].detach()):.3f}",
            pt=f"{float(parts['prototype_transport'].detach()):.3f}",
            cf=f"{float(parts['counterfactual'].detach()):.3f}",
            con=f"{float(parts['contrastive'].detach()):.3f}",
            nar=f"{float(parts['normal_residual'].detach()):.3f}",
            aux=f"{aux_scale:.2f}",
            acc=f"{correct/max(seen,1):.3f}",
        )

    out = {f"train_{k}": v / seen for k, v in totals.items()}
    out["train_accuracy"] = correct / seen
    out["train_steps"] = steps
    return out

@torch.no_grad()
def evaluate_loader(model, loader, device, valid_indices, class_names, desc="Evaluate"):
    model.eval()
    probs_all, y_all, emb_all, dom_all, paths_all = [], [], [], [], []
    ce_total = 0.0
    n = 0
    for batch in tqdm(loader, desc=desc, leave=False, dynamic_ncols=True):
        images = batch["image"].to(device, non_blocking=True)
        labels = batch["label"].to(device, non_blocking=True)
        domains = batch["domain"].to(device, non_blocking=True)
        out = model(images, domains)
        # Evaluation has no label smoothing, so masked global logits do not create
        # the training bug. We still normalize probabilities to valid classes below.
        loss = torch.nn.functional.cross_entropy(out["logits"], labels)
        p = torch.softmax(out["logits"], dim=1)
        bs = len(labels)
        ce_total += float(loss) * bs
        n += bs
        probs_all.append(p.cpu().numpy())
        y_all.append(labels.cpu().numpy())
        emb_all.append(out["embedding"].cpu().numpy())
        dom_all.append(domains.cpu().numpy())
        paths_all.extend(batch["path"])

    probs_g = np.concatenate(probs_all)
    y_g = np.concatenate(y_all)
    emb = np.concatenate(emb_all)
    dom = np.concatenate(dom_all)
    y_local, probs_local = localize_targets_and_probs(y_g, probs_g, valid_indices)
    summary, per_class, cm = compute_metrics(y_local, probs_local, class_names)
    summary["loss"] = ce_total / n
    return {
        "summary": summary,
        "per_class": per_class,
        "cm": cm,
        "y_local": y_local,
        "probs_local": probs_local,
        "y_global": y_g,
        "probs_global": probs_g,
        "embeddings": emb,
        "domains": dom,
        "paths": paths_all,
    }

def fit(model, loaders, device, cfg, run_dir):
    optimizer = make_optimizer(model, cfg)
    scheduler = make_scheduler(optimizer, cfg)
    scaler = torch.cuda.amp.GradScaler(
        enabled=(cfg["train"].get("amp", True) and device.type == "cuda")
    ) if device.type == "cuda" else None

    best = -1.0
    bad_epochs = 0
    history = []
    best_path = Path(run_dir) / "best_model.pt"
    w17 = float(cfg["train"].get("checkpoint_weight_oct2017", 0.5))
    wc8 = float(cfg["train"].get("checkpoint_weight_octc8", 0.5))
    denom = max(w17 + wc8, 1e-12)
    w17, wc8 = w17/denom, wc8/denom

    for epoch in range(1, cfg["train"]["epochs"] + 1):
        tr = train_one_epoch(
            model, loaders["oct2017_train"], loaders["octc8_train"],
            optimizer, device, cfg, scaler, epoch
        )
        v17 = evaluate_loader(
            model, loaders["oct2017_val"], device,
            KERMANY_GLOBAL_INDICES, KERMANY_CLASSES,
            desc=f"Epoch {epoch}/{cfg['train']['epochs']} [OCT2017 Val]"
        )
        vc8 = evaluate_loader(
            model, loaders["octc8_val"], device,
            OCTC8_GLOBAL_INDICES, OCTC8_CLASSES,
            desc=f"Epoch {epoch}/{cfg['train']['epochs']} [OCT-C8 Val]"
        )
        selection_score = (
            w17 * v17["summary"]["macro_f1"] +
            wc8 * vc8["summary"]["macro_f1"]
        )

        row = {
            "epoch": epoch,
            "train_loss": tr["train_total"],
            "train_cls_loss": tr["train_cls"],
            "train_accuracy": tr["train_accuracy"],
            "train_aux_scale": tr["train_aux_scale"],
            "train_steps": tr["train_steps"],
            "val_oct2017_loss": v17["summary"]["loss"],
            "val_octc8_loss": vc8["summary"]["loss"],
            "val_oct2017_accuracy": v17["summary"]["accuracy"],
            "val_octc8_accuracy": vc8["summary"]["accuracy"],
            "val_oct2017_macro_f1": v17["summary"]["macro_f1"],
            "val_octc8_macro_f1": vc8["summary"]["macro_f1"],
            "val_selection_score": selection_score,
            "val_oct2017_auroc": v17["summary"]["macro_auroc_ovr"],
            "val_octc8_auroc": vc8["summary"]["macro_auroc_ovr"],
            "learning_rate_head": optimizer.param_groups[-1]["lr"],
            "learning_rate_backbone": optimizer.param_groups[0]["lr"],
        }
        for k, v in tr.items():
            if k not in row:
                row[k] = v
        history.append(row)
        pd.DataFrame(history).to_csv(Path(run_dir) / "history.csv", index=False)

        print(
            f"\nEpoch {epoch:02d}/{cfg['train']['epochs']} | "
            f"train loss={tr['train_total']:.4f} cls={tr['train_cls']:.4f} "
            f"acc={tr['train_accuracy']:.4f} | "
            f"OCT2017 val acc={v17['summary']['accuracy']:.4f} "
            f"F1={v17['summary']['macro_f1']:.4f} | "
            f"OCT-C8 val acc={vc8['summary']['accuracy']:.4f} "
            f"F1={vc8['summary']['macro_f1']:.4f} | "
            f"selection={selection_score:.4f}\n"
        )

        if selection_score > best:
            best = selection_score
            bad_epochs = 0
            torch.save({
                "model": model.state_dict(),
                "epoch": epoch,
                "val_selection_score": selection_score,
                "config": cfg,
            }, best_path)
            print(f"Saved new best checkpoint: {best_path}")
        else:
            bad_epochs += 1
            print(f"No improvement: {bad_epochs}/{cfg['train']['patience']} patience epochs")
            if bad_epochs >= cfg["train"]["patience"]:
                print("Early stopping.")
                break

        scheduler.step()

    return best_path
