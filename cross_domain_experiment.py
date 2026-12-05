from pathlib import Path
import argparse
import copy
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Subset, WeightedRandomSampler
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix
import matplotlib.pyplot as plt
from sklearn.metrics import ConfusionMatrixDisplay

from src.utils import (
    load_config, seed_everything, get_device, ensure_dir, save_json,
    GLOBAL_TO_IDX, KERMANY_CLASSES,
    DOMAIN_KERMANY, DOMAIN_OCTC8
)
from src.data import build_datasets_and_loaders
from src.model import OCTBridge

SHARED = ["CNV", "DME", "DRUSEN", "NORMAL"]
SHARED_GLOBAL = [GLOBAL_TO_IDX[x] for x in SHARED]

class FilteredShared(torch.utils.data.Dataset):
    def __init__(self, base):
        self.base = base
        self.indices = [
            i for i, (_, g, _) in enumerate(base.samples) if g in SHARED_GLOBAL
        ]
    def __len__(self):
        return len(self.indices)
    def __getitem__(self, i):
        return self.base[self.indices[i]]

def loader_for(ds, batch, workers, train):
    if train:
        targets = [int(ds[i]["label"]) for i in range(len(ds))]
        counts = {t: targets.count(t) for t in set(targets)}
        weights = [1.0 / counts[t] for t in targets]
        sampler = WeightedRandomSampler(weights, len(weights), replacement=True)
        return DataLoader(
            ds, batch_size=batch, sampler=sampler, num_workers=workers,
            drop_last=True, persistent_workers=(workers > 0)
        )
    return DataLoader(
        ds, batch_size=batch, shuffle=False, num_workers=workers,
        persistent_workers=(workers > 0)
    )

def force_source_domain(batch, source_domain, device):
    x = batch["image"].to(device)
    y = batch["label"].to(device)
    d = torch.full_like(y, source_domain)
    return x, y, d

def shared_logits(logits):
    return logits[:, SHARED_GLOBAL]

def global_to_shared(y):
    mapping = {g:i for i,g in enumerate(SHARED_GLOBAL)}
    return torch.tensor(
        [mapping[int(v)] for v in y.detach().cpu().tolist()],
        dtype=torch.long, device=y.device
    )

@torch.no_grad()
def evaluate(model, loader, source_domain, device):
    model.eval()
    ys, ps = [], []
    for batch in loader:
        x, y, d = force_source_domain(batch, source_domain, device)
        out = model(x, d)
        p = torch.softmax(shared_logits(out["logits"]), dim=1)
        ys.append(global_to_shared(y).cpu().numpy())
        ps.append(p.cpu().numpy())
    y = np.concatenate(ys)
    p = np.concatenate(ps)
    pred = p.argmax(1)
    return {
        "y": y,
        "p": p,
        "accuracy": float(accuracy_score(y, pred)),
        "macro_f1": float(f1_score(y, pred, average="macro")),
        "cm": confusion_matrix(y, pred, labels=np.arange(4)),
    }

def save_cm(cm, path, title):
    fig, ax = plt.subplots(figsize=(6,6))
    ConfusionMatrixDisplay(cm, display_labels=SHARED).plot(
        ax=ax, cmap="Blues", colorbar=True
    )
    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(path, dpi=300, bbox_inches="tight")
    fig.savefig(Path(path).with_suffix(".pdf"), bbox_inches="tight")
    plt.close(fig)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--source", choices=["oct2017", "kermany", "octc8"], required=True)
    ap.add_argument("--epochs", type=int, default=50)
    args = ap.parse_args()

    cfg = load_config(args.config)
    cfg = copy.deepcopy(cfg)
    # Source-only transfer cannot learn cross-dataset PT/CF because target labels
    # are not used in training. Keep the source pathology representation modules.
    cfg["model"]["enable_counterfactual_style"] = False
    cfg["model"]["enable_prototype_transport"] = False
    cfg["loss"]["counterfactual"] = 0.0
    cfg["loss"]["prototype_transport"] = 0.0
    cfg["train"]["epochs"] = args.epochs

    seed_everything(cfg["seed"])
    device = get_device()
    datasets, _ = build_datasets_and_loaders(cfg)

    if args.source in {"oct2017", "kermany"}:
        source_domain = DOMAIN_KERMANY
        src_prefix, tgt_prefix = "oct2017", "octc8"
    else:
        source_domain = DOMAIN_OCTC8
        src_prefix, tgt_prefix = "octc8", "oct2017"

    src_train = FilteredShared(datasets[f"{src_prefix}_train"])
    src_val = FilteredShared(datasets[f"{src_prefix}_val"])
    src_test = FilteredShared(datasets[f"{src_prefix}_test"])
    tgt_test = FilteredShared(datasets[f"{tgt_prefix}_test"])

    batch = cfg["data"]["batch_size_per_domain"] * 2
    workers = cfg["data"]["num_workers"]
    tr_loader = loader_for(src_train, batch, workers, True)
    va_loader = loader_for(src_val, batch, workers, False)
    src_te_loader = loader_for(src_test, batch, workers, False)
    tgt_te_loader = loader_for(tgt_test, batch, workers, False)

    model = OCTBridge(cfg).to(device)
    backbone_ids = {id(p) for p in model.backbone.parameters()}
    bp, hp = [], []
    for p in model.parameters():
        if id(p) in backbone_ids:
            bp.append(p)
        else:
            hp.append(p)
    opt = torch.optim.AdamW([
        {"params": bp, "lr": cfg["train"]["lr_backbone"]},
        {"params": hp, "lr": cfg["train"]["lr_head"]},
    ], weight_decay=cfg["train"]["weight_decay"])

    best_f1 = -1
    out_dir = ensure_dir(
        Path(cfg["output_dir"]) /
        f"cross_domain_{args.source}_to_{tgt_prefix}_seed{cfg['seed']}"
    )
    history = []

    for epoch in range(1, args.epochs + 1):
        model.train()
        total, correct, n = 0.0, 0, 0
        for batch_data in tr_loader:
            x, y, d = force_source_domain(batch_data, source_domain, device)
            y4 = global_to_shared(y)
            out = model(x, d)
            logits4 = shared_logits(out["logits"])
            loss = torch.nn.functional.cross_entropy(
                logits4, y4, label_smoothing=cfg["train"]["label_smoothing"]
            )
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg["train"]["grad_clip"])
            opt.step()
            total += float(loss.detach()) * len(y)
            correct += (logits4.argmax(1) == y4).sum().item()
            n += len(y)

        val = evaluate(model, va_loader, source_domain, device)
        row = {
            "epoch": epoch,
            "train_loss": total/n,
            "train_accuracy": correct/n,
            "source_val_accuracy": val["accuracy"],
            "source_val_macro_f1": val["macro_f1"],
        }
        history.append(row)
        pd.DataFrame(history).to_csv(out_dir/"history.csv", index=False)
        print(row)
        if val["macro_f1"] > best_f1:
            best_f1 = val["macro_f1"]
            torch.save({"model": model.state_dict(), "config": cfg}, out_dir/"best_model.pt")

    ckpt = torch.load(out_dir/"best_model.pt", map_location=device)
    model.load_state_dict(ckpt["model"])
    src_res = evaluate(model, src_te_loader, source_domain, device)
    tgt_res = evaluate(model, tgt_te_loader, source_domain, device)

    save_json(
        {
            "source_dataset": src_prefix,
            "target_dataset": tgt_prefix,
            "classes": SHARED,
            "source_test_accuracy": src_res["accuracy"],
            "source_test_macro_f1": src_res["macro_f1"],
            "target_cross_dataset_accuracy": tgt_res["accuracy"],
            "target_cross_dataset_macro_f1": tgt_res["macro_f1"],
        },
        out_dir/"cross_domain_metrics.json"
    )
    save_cm(
        src_res["cm"], out_dir/"source_test_confusion.png",
        f"{src_prefix} source test"
    )
    save_cm(
        tgt_res["cm"], out_dir/"target_cross_dataset_confusion.png",
        f"{src_prefix} → {tgt_prefix} shared-4"
    )
    np.savez_compressed(
        out_dir/"cross_domain_predictions.npz",
        source_y=src_res["y"], source_p=src_res["p"],
        target_y=tgt_res["y"], target_p=tgt_res["p"]
    )
    print("Saved:", out_dir)

if __name__ == "__main__":
    main()
