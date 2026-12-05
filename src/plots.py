from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import (
    ConfusionMatrixDisplay, RocCurveDisplay, PrecisionRecallDisplay,
    roc_curve, auc, precision_recall_curve
)
from sklearn.preprocessing import label_binarize
from sklearn.manifold import TSNE

def _save(fig, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=300, bbox_inches="tight")
    fig.savefig(path.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(fig)

def plot_history(history_csv, out_dir):
    df = pd.read_csv(history_csv)
    out_dir = Path(out_dir)
    groups = {
        "loss_curves": ["train_loss", "val_oct2017_loss", "val_octc8_loss"],
        "accuracy_curves": ["train_accuracy", "val_oct2017_accuracy", "val_octc8_accuracy"],
        "macro_f1_curves": ["val_oct2017_macro_f1", "val_octc8_macro_f1", "val_selection_score"],
        "auroc_curves": ["val_oct2017_auroc", "val_octc8_auroc"],
        "learning_rate_head": ["learning_rate_head"],
    }
    for fname, cols in groups.items():
        fig, ax = plt.subplots()
        for c in cols:
            if c in df.columns:
                ax.plot(df["epoch"], df[c], label=c.replace("_", " "))
        ax.set_xlabel("Epoch")
        ax.set_ylabel(fname.replace("_", " ").title())
        ax.grid(alpha=0.25)
        ax.legend()
        _save(fig, out_dir / f"{fname}.png")

def plot_confusion_matrix(cm, class_names, path, normalize=False):
    cm_show = cm.copy()
    if normalize:
        cm_show = cm.astype(float)
        cm_show = cm_show / (cm_show.sum(axis=1, keepdims=True) + 1e-12)
    fig, ax = plt.subplots(figsize=(8, 7))
    disp = ConfusionMatrixDisplay(cm_show, display_labels=class_names)
    disp.plot(ax=ax, values_format=".2f" if normalize else "d", cmap="Blues", colorbar=True)
    ax.set_title("Normalized Confusion Matrix" if normalize else "Confusion Matrix")
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right")
    _save(fig, path)

def plot_multiclass_roc(y_true, probs, class_names, path):
    n = len(class_names)
    y_bin = label_binarize(y_true, classes=np.arange(n))
    fig, ax = plt.subplots(figsize=(8, 7))
    for i, name in enumerate(class_names):
        fpr, tpr, _ = roc_curve(y_bin[:, i], probs[:, i])
        ax.plot(fpr, tpr, label=f"{name} (AUC={auc(fpr,tpr):.3f})")
    fpr_micro, tpr_micro, _ = roc_curve(y_bin.ravel(), probs.ravel())
    ax.plot(
        fpr_micro, tpr_micro, linestyle="--",
        label=f"Micro-average (AUC={auc(fpr_micro,tpr_micro):.3f})"
    )
    ax.plot([0,1], [0,1], linestyle=":")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("One-vs-Rest ROC Curves")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.25)
    _save(fig, path)

def plot_multiclass_pr(y_true, probs, class_names, path):
    n = len(class_names)
    y_bin = label_binarize(y_true, classes=np.arange(n))
    fig, ax = plt.subplots(figsize=(8, 7))
    for i, name in enumerate(class_names):
        precision, recall, _ = precision_recall_curve(y_bin[:, i], probs[:, i])
        ax.plot(recall, precision, label=name)
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_title("One-vs-Rest Precision-Recall Curves")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.25)
    _save(fig, path)

def plot_calibration(y_true, probs, path, n_bins=15):
    conf = probs.max(axis=1)
    pred = probs.argmax(axis=1)
    correct = (pred == y_true).astype(float)
    edges = np.linspace(0, 1, n_bins + 1)
    xs, ys = [], []
    for i in range(n_bins):
        mask = (conf >= edges[i]) & (conf < edges[i+1] if i < n_bins-1 else conf <= edges[i+1])
        if mask.any():
            xs.append(conf[mask].mean())
            ys.append(correct[mask].mean())
    fig, ax = plt.subplots(figsize=(7,7))
    ax.plot([0,1], [0,1], linestyle="--", label="Perfect calibration")
    ax.plot(xs, ys, marker="o", label="Model")
    ax.set_xlabel("Mean Confidence")
    ax.set_ylabel("Empirical Accuracy")
    ax.set_title("Reliability Diagram")
    ax.legend()
    ax.grid(alpha=0.25)
    _save(fig, path)

def plot_confidence_histogram(y_true, probs, path):
    conf = probs.max(axis=1)
    pred = probs.argmax(axis=1)
    correct = pred == y_true
    fig, ax = plt.subplots()
    ax.hist(conf[correct], bins=20, alpha=0.6, label="Correct")
    ax.hist(conf[~correct], bins=20, alpha=0.6, label="Incorrect")
    ax.set_xlabel("Prediction Confidence")
    ax.set_ylabel("Count")
    ax.set_title("Confidence Distribution")
    ax.legend()
    _save(fig, path)

def plot_per_class_metrics(per_class_df, path):
    df = per_class_df.set_index("class")
    fig, ax = plt.subplots(figsize=(10,6))
    df[["precision", "recall_sensitivity", "f1"]].plot(kind="bar", ax=ax)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Score")
    ax.set_title("Per-Class Classification Metrics")
    ax.grid(axis="y", alpha=0.25)
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right")
    _save(fig, path)

def plot_dataset_distribution(records_df, path):
    pivot = records_df.pivot_table(
        index="class", columns=["dataset", "split"], values="count", fill_value=0
    )
    fig, ax = plt.subplots(figsize=(12,6))
    pivot.plot(kind="bar", ax=ax)
    ax.set_ylabel("Number of Images")
    ax.set_title("Dataset Class Distribution")
    ax.grid(axis="y", alpha=0.25)
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right")
    _save(fig, path)

def plot_umap(embeddings, labels, class_names, path, seed=42):
    try:
        import umap
    except ImportError:
        return
    reducer = umap.UMAP(n_neighbors=20, min_dist=0.1, random_state=seed, n_jobs=1)
    z = reducer.fit_transform(embeddings)
    fig, ax = plt.subplots(figsize=(8,7))
    for i, name in enumerate(class_names):
        m = labels == i
        if m.any():
            ax.scatter(z[m,0], z[m,1], s=8, alpha=0.65, label=name)
    ax.set_title("UMAP of Pathology Embeddings")
    ax.set_xlabel("UMAP-1")
    ax.set_ylabel("UMAP-2")
    ax.legend(fontsize=8, markerscale=2)
    _save(fig, path)

def plot_tsne(embeddings, labels, class_names, path, seed=42):
    n = len(embeddings)
    if n < 5:
        return
    perplexity = min(30, max(5, (n - 1) // 10))
    z = TSNE(
        n_components=2, random_state=seed, init="pca",
        learning_rate="auto", perplexity=perplexity
    ).fit_transform(embeddings)
    fig, ax = plt.subplots(figsize=(8,7))
    for i, name in enumerate(class_names):
        m = labels == i
        if m.any():
            ax.scatter(z[m,0], z[m,1], s=8, alpha=0.65, label=name)
    ax.set_title("t-SNE of Pathology Embeddings")
    ax.set_xlabel("t-SNE-1")
    ax.set_ylabel("t-SNE-2")
    ax.legend(fontsize=8, markerscale=2)
    _save(fig, path)

def plot_shared_domain_umap(embeddings, labels, domains, shared_local_names, path, seed=42):
    try:
        import umap
    except ImportError:
        return
    z = umap.UMAP(n_neighbors=20, min_dist=0.1, random_state=seed, n_jobs=1).fit_transform(embeddings)
    fig, ax = plt.subplots(figsize=(8,7))
    markers = {0: "o", 1: "^"}
    for cls_i, cls_name in enumerate(shared_local_names):
        for domain_id, domain_name in [(0, "Kermany"), (1, "OCT-C8")]:
            m = (labels == cls_i) & (domains == domain_id)
            if m.any():
                ax.scatter(
                    z[m,0], z[m,1], s=10, alpha=0.65,
                    marker=markers[domain_id],
                    label=f"{cls_name}-{domain_name}"
                )
    ax.set_title("Cross-Dataset UMAP for Shared OCT Classes")
    ax.set_xlabel("UMAP-1")
    ax.set_ylabel("UMAP-2")
    ax.legend(fontsize=7, ncol=2)
    _save(fig, path)

def plot_prototype_similarity(k_proto, c8_proto_shared, shared_names, path):
    a = k_proto / (np.linalg.norm(k_proto, axis=1, keepdims=True) + 1e-12)
    b = c8_proto_shared / (np.linalg.norm(c8_proto_shared, axis=1, keepdims=True) + 1e-12)
    sim = a @ b.T
    fig, ax = plt.subplots(figsize=(7,6))
    im = ax.imshow(sim, vmin=-1, vmax=1, cmap="coolwarm")
    ax.set_xticks(range(len(shared_names)), shared_names, rotation=45, ha="right")
    ax.set_yticks(range(len(shared_names)), shared_names)
    ax.set_xlabel("OCT-C8 Shared Prototypes")
    ax.set_ylabel("Kermany Shared Prototypes")
    ax.set_title("Cross-Dataset Prototype Cosine Similarity")
    for i in range(sim.shape[0]):
        for j in range(sim.shape[1]):
            ax.text(j, i, f"{sim[i,j]:.2f}", ha="center", va="center")
    fig.colorbar(im, ax=ax)
    _save(fig, path)
