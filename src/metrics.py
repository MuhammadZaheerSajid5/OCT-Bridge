import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score, balanced_accuracy_score, precision_recall_fscore_support,
    confusion_matrix, roc_auc_score, log_loss, average_precision_score
)
from sklearn.preprocessing import label_binarize

def expected_calibration_error(y_true, probs, n_bins=15):
    conf = probs.max(axis=1)
    pred = probs.argmax(axis=1)
    correct = (pred == y_true).astype(float)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for i in range(n_bins):
        lo, hi = edges[i], edges[i+1]
        if i == n_bins - 1:
            mask = (conf >= lo) & (conf <= hi)
        else:
            mask = (conf >= lo) & (conf < hi)
        if mask.any():
            ece += mask.mean() * abs(correct[mask].mean() - conf[mask].mean())
    return float(ece)

def multiclass_specificity(cm):
    specs = []
    total = cm.sum()
    for i in range(cm.shape[0]):
        tp = cm[i, i]
        fn = cm[i, :].sum() - tp
        fp = cm[:, i].sum() - tp
        tn = total - tp - fn - fp
        specs.append(tn / (tn + fp + 1e-12))
    return float(np.mean(specs))

def localize_targets_and_probs(y_global, probs_global, valid_global_indices):
    valid = list(valid_global_indices)
    mapping = {g: i for i, g in enumerate(valid)}
    y_local = np.array([mapping[int(y)] for y in y_global], dtype=int)
    probs_local = probs_global[:, valid]
    probs_local = probs_local / (probs_local.sum(axis=1, keepdims=True) + 1e-12)
    return y_local, probs_local

def compute_metrics(y_true, probs, class_names):
    pred = probs.argmax(axis=1)
    n_classes = len(class_names)
    cm = confusion_matrix(y_true, pred, labels=np.arange(n_classes))
    p, r, f1, support = precision_recall_fscore_support(
        y_true, pred, labels=np.arange(n_classes), zero_division=0
    )
    pm, rm, f1m, _ = precision_recall_fscore_support(
        y_true, pred, average="macro", zero_division=0
    )
    weighted_f1 = precision_recall_fscore_support(
        y_true, pred, average="weighted", zero_division=0
    )[2]
    y_bin = label_binarize(y_true, classes=np.arange(n_classes))
    try:
        auroc = roc_auc_score(
            y_bin, probs, average="macro", multi_class="ovr"
        )
    except ValueError:
        auroc = float("nan")
    try:
        ap = average_precision_score(y_bin, probs, average="macro")
    except ValueError:
        ap = float("nan")
    onehot = np.eye(n_classes)[y_true]
    brier = np.mean(np.sum((probs - onehot) ** 2, axis=1))

    summary = {
        "accuracy": accuracy_score(y_true, pred),
        "balanced_accuracy": balanced_accuracy_score(y_true, pred),
        "macro_precision": pm,
        "macro_recall_sensitivity": rm,
        "macro_f1": f1m,
        "weighted_f1": weighted_f1,
        "macro_specificity": multiclass_specificity(cm),
        "macro_auroc_ovr": auroc,
        "macro_average_precision": ap,
        "ece_15bin": expected_calibration_error(y_true, probs, 15),
        "multiclass_brier": brier,
        "negative_log_likelihood": log_loss(
            y_true, probs, labels=np.arange(n_classes)
        ),
    }
    per_class = pd.DataFrame({
        "class": class_names,
        "precision": p,
        "recall_sensitivity": r,
        "f1": f1,
        "support": support,
    })
    return summary, per_class, cm

def bootstrap_confidence_intervals(
    y_true, probs, n_boot=1000, seed=42, alpha=0.95
):
    rng = np.random.default_rng(seed)
    n = len(y_true)
    vals = {"accuracy": [], "macro_f1": [], "macro_auroc_ovr": []}
    n_classes = probs.shape[1]
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        yb = y_true[idx]
        pb = probs[idx]
        pred = pb.argmax(axis=1)
        vals["accuracy"].append(accuracy_score(yb, pred))
        vals["macro_f1"].append(
            precision_recall_fscore_support(
                yb, pred, average="macro", zero_division=0
            )[2]
        )
        try:
            y_bin = label_binarize(yb, classes=np.arange(n_classes))
            vals["macro_auroc_ovr"].append(
                roc_auc_score(y_bin, pb, average="macro", multi_class="ovr")
            )
        except ValueError:
            pass

    lo = (1-alpha)/2 * 100
    hi = (1+alpha)/2 * 100
    out = {}
    for k, arr in vals.items():
        arr = np.asarray(arr, dtype=float)
        arr = arr[np.isfinite(arr)]
        out[k] = {
            "mean": float(arr.mean()) if len(arr) else float("nan"),
            "ci_low": float(np.percentile(arr, lo)) if len(arr) else float("nan"),
            "ci_high": float(np.percentile(arr, hi)) if len(arr) else float("nan"),
        }
    return out
