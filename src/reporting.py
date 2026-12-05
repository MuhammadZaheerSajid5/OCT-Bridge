from pathlib import Path
from collections import Counter
import numpy as np
import pandas as pd
import torch
from .utils import (
    save_json, KERMANY_CLASSES, OCTC8_CLASSES,
    KERMANY_GLOBAL_INDICES, OCTC8_GLOBAL_INDICES
)
from .metrics import bootstrap_confidence_intervals
from .plots import (
    plot_confusion_matrix, plot_multiclass_roc, plot_multiclass_pr,
    plot_calibration, plot_confidence_histogram, plot_per_class_metrics,
    plot_umap, plot_tsne, plot_prototype_similarity, plot_dataset_distribution,
    plot_shared_domain_umap
)

def dataset_distribution_table(datasets, out_dir):
    rows = []
    for dataset_name, prefix in [("OCT2017", "oct2017"), ("OCT-C8", "octc8")]:
        for split in ("train", "val", "test"):
            ds = datasets[f"{prefix}_{split}"]
            counts = Counter(cls for _, _, cls in ds.samples)
            for cls, count in sorted(counts.items()):
                rows.append({
                    "dataset": dataset_name,
                    "split": split,
                    "class": cls,
                    "count": count,
                })
    df = pd.DataFrame(rows)
    out_dir = Path(out_dir)
    df.to_csv(out_dir / "dataset_distribution.csv", index=False)
    plot_dataset_distribution(df, out_dir / "dataset_distribution.png")
    return df

def save_domain_results(result, class_names, out_dir, cfg, prefix):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    save_json(result["summary"], out_dir / f"{prefix}_metrics.json")
    result["per_class"].to_csv(out_dir / f"{prefix}_per_class_metrics.csv", index=False)

    cis = bootstrap_confidence_intervals(
        result["y_local"], result["probs_local"],
        n_boot=cfg["evaluation"]["bootstrap_samples"],
        seed=cfg["seed"],
    )
    save_json(cis, out_dir / f"{prefix}_bootstrap_95ci.json")

    np.savez_compressed(
        out_dir / f"{prefix}_predictions.npz",
        y_true=result["y_local"],
        probs=result["probs_local"],
        embeddings=result["embeddings"],
        domains=result["domains"],
    )
    pd.DataFrame({
        "path": result["paths"],
        "y_true_local": result["y_local"],
        "y_pred_local": result["probs_local"].argmax(1),
        "confidence": result["probs_local"].max(1),
    }).to_csv(out_dir / f"{prefix}_predictions.csv", index=False)

    plot_confusion_matrix(
        result["cm"], class_names, out_dir / f"{prefix}_confusion_matrix.png", False
    )
    plot_confusion_matrix(
        result["cm"], class_names, out_dir / f"{prefix}_confusion_matrix_normalized.png", True
    )
    plot_multiclass_roc(
        result["y_local"], result["probs_local"], class_names,
        out_dir / f"{prefix}_roc.png"
    )
    plot_multiclass_pr(
        result["y_local"], result["probs_local"], class_names,
        out_dir / f"{prefix}_pr.png"
    )
    plot_calibration(
        result["y_local"], result["probs_local"],
        out_dir / f"{prefix}_calibration.png"
    )
    plot_confidence_histogram(
        result["y_local"], result["probs_local"],
        out_dir / f"{prefix}_confidence_histogram.png"
    )
    plot_per_class_metrics(
        result["per_class"], out_dir / f"{prefix}_per_class_metrics.png"
    )

    max_points = cfg["evaluation"]["embedding_max_points"]
    if len(result["embeddings"]) > max_points:
        rng = np.random.default_rng(cfg["seed"])
        idx = rng.choice(len(result["embeddings"]), max_points, replace=False)
    else:
        idx = np.arange(len(result["embeddings"]))
    if cfg.get("evaluation", {}).get("enable_umap", False):
        plot_umap(
            result["embeddings"][idx], result["y_local"][idx], class_names,
            out_dir / f"{prefix}_umap.png", cfg["seed"]
        )

    if cfg.get("evaluation", {}).get("enable_tsne", False):
        # t-SNE can be slower; use at most 3000 points.
        tidx = idx[:min(len(idx), 3000)]
        plot_tsne(
            result["embeddings"][tidx], result["y_local"][tidx], class_names,
            out_dir / f"{prefix}_tsne.png", cfg["seed"]
        )

def save_prototype_plot(model, out_dir):
    kp, cp = model.bridge.shared_prototypes()
    kp = kp.detach().cpu().numpy()
    cp = cp.detach().cpu().numpy()
    plot_prototype_similarity(
        kp, cp, ["CNV", "DME", "DRUSEN", "NORMAL"],
        Path(out_dir) / "shared_prototype_similarity.png"
    )


def save_shared_cross_dataset_embedding(k_result, c8_result, out_dir, cfg):
    """
    Combines OCT2017 and OCT-C8 test embeddings for the four shared classes:
    CNV, DME, DRUSEN, NORMAL. This is a direct visual diagnostic of whether
    the learned pathology space clusters by disease rather than dataset.
    """
    shared_names = ["CNV", "DME", "DRUSEN", "NORMAL"]

    # OCT2017 local labels are already [CNV,DME,DRUSEN,NORMAL] = [0,1,2,3].
    k_emb = k_result["embeddings"]
    k_y = k_result["y_local"]
    k_d = np.zeros(len(k_y), dtype=int)

    # OCT-C8 local indices for CNV,DME,DRUSEN,NORMAL are 1,3,5,7.
    c8_pos_to_shared = {1: 0, 3: 1, 5: 2, 7: 3}
    keep = np.isin(c8_result["y_local"], list(c8_pos_to_shared.keys()))
    c_emb = c8_result["embeddings"][keep]
    c_y = np.array([c8_pos_to_shared[int(y)] for y in c8_result["y_local"][keep]])
    c_d = np.ones(len(c_y), dtype=int)

    emb = np.concatenate([k_emb, c_emb], axis=0)
    y = np.concatenate([k_y, c_y], axis=0)
    d = np.concatenate([k_d, c_d], axis=0)

    max_points = cfg["evaluation"]["embedding_max_points"]
    if len(emb) > max_points:
        rng = np.random.default_rng(cfg["seed"])
        idx = rng.choice(len(emb), max_points, replace=False)
        emb, y, d = emb[idx], y[idx], d[idx]

    out_dir = Path(out_dir)
    if cfg.get("evaluation", {}).get("enable_umap", False):
        plot_shared_domain_umap(
            emb, y, d, shared_names,
            out_dir / "shared_classes_cross_dataset_umap.png",
            cfg["seed"]
        )

    # Disease-wise centroid cosine similarities across the two datasets.
    rows = []
    for i, name in enumerate(shared_names):
        a = k_emb[k_y == i]
        b = c_emb[c_y == i]
        if len(a) and len(b):
            ca = a.mean(axis=0)
            cb = b.mean(axis=0)
            cos = float(
                np.dot(ca, cb) /
                ((np.linalg.norm(ca) + 1e-12) * (np.linalg.norm(cb) + 1e-12))
            )
            rows.append({
                "class": name,
                "cross_dataset_centroid_cosine_similarity": cos,
                "oct2017_n": len(a),
                "octc8_n": len(b),
            })
    pd.DataFrame(rows).to_csv(
        out_dir / "shared_class_cross_dataset_alignment.csv", index=False
    )
