"""
Strict metric computation and verification utilities with conservation assertions.
"""

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    auc,
)


def compute_binary_metrics(y_true, y_pred, y_prob=None):
    """Compute binary classification metrics with strict sample-conservation checks."""
    y_true = np.asarray(y_true, dtype=int)
    y_pred = np.asarray(y_pred, dtype=int)
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel()
    n_total = len(y_true)
    if tn + fp + fn + tp != n_total:
        raise AssertionError(
            f"Conservation violated: TN+FP+FN+TP={tn+fp+fn+tp} != N={n_total}"
        )

    pos = int(tp + fn)
    neg = int(tn + fp)
    acc = (tp + tn) / n_total if n_total > 0 else np.nan
    prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    rec = tp / pos if pos > 0 else np.nan
    f1 = (2.0 * prec * rec / (prec + rec)) if (pos > 0 and (prec + rec) > 0) else (0.0 if pos > 0 else np.nan)
    fpr = fp / neg if neg > 0 else np.nan
    macro_f1 = f1_score(y_true, y_pred, average="macro", zero_division=0)
    weighted_f1 = f1_score(y_true, y_pred, average="weighted", zero_division=0)
    bal_acc = (
        0.5 * ((rec if not np.isnan(rec) else 0.0) + ((tn / neg) if neg > 0 else 0.0))
        if (pos > 0 and neg > 0)
        else np.nan
    )

    roc_auc = np.nan
    pr_auc_trap = np.nan
    avg_prec = np.nan
    if y_prob is not None and pos > 0 and neg > 0:
        y_prob = np.asarray(y_prob, dtype=float)
        roc_auc = float(roc_auc_score(y_true, y_prob))
        avg_prec = float(average_precision_score(y_true, y_prob))
        p_curve, r_curve, _ = precision_recall_curve(y_true, y_prob)
        pr_auc_trap = float(auc(r_curve, p_curve))

    return {
        "n_total": int(n_total),
        "pos_support": pos,
        "neg_support": neg,
        "tp": int(tp),
        "fp": int(fp),
        "tn": int(tn),
        "fn": int(fn),
        "accuracy": float(acc),
        "balanced_accuracy": float(bal_acc) if not np.isnan(bal_acc) else None,
        "precision": float(prec),
        "recall": float(rec) if not np.isnan(rec) else None,
        "attack_f1": float(f1) if not np.isnan(f1) else None,
        "macro_f1": float(macro_f1),
        "weighted_f1": float(weighted_f1),
        "fpr": float(fpr) if not np.isnan(fpr) else None,
        "roc_auc": roc_auc if not np.isnan(roc_auc) else None,
        "average_precision": avg_prec if not np.isnan(avg_prec) else None,
        "pr_auc_trapezoid": pr_auc_trap if not np.isnan(pr_auc_trap) else None,
    }


def harmonic_mean(a, b):
    """Harmonic mean of two non-negative scalars."""
    if a is None or b is None or (a + b) == 0:
        return 0.0
    return float(2.0 * a * b / (a + b))


def bootstrap_binary_metric(y_true, y_pred, groups=None, n_boot=500, seed=42):
    """
    Compute empirical bootstrap 95% confidence intervals for Attack F1 and Recall.
    If groups is provided, performs cluster/group-level block bootstrap.
    """
    rng = np.random.RandomState(seed)
    y_true = np.asarray(y_true, dtype=int)
    y_pred = np.asarray(y_pred, dtype=int)

    f1_boots = []
    rec_boots = []
    fpr_boots = []

    if groups is None:
        n = len(y_true)
        for _ in range(n_boot):
            idx = rng.randint(0, n, size=n)
            yt = y_true[idx]
            yp = y_pred[idx]
            if yt.sum() == 0 or (len(yt) - yt.sum()) == 0:
                continue
            tp = int(((yt == 1) & (yp == 1)).sum())
            fp = int(((yt == 0) & (yp == 1)).sum())
            fn = int(((yt == 1) & (yp == 0)).sum())
            tn = int(((yt == 0) & (yp == 0)).sum())
            prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
            rec = tp / (tp + fn)
            f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
            fpr = fp / (fp + tn)
            f1_boots.append(f1)
            rec_boots.append(rec)
            fpr_boots.append(fpr)
    else:
        groups = np.asarray(groups)
        uniq_groups, inv = np.unique(groups, return_inverse=True)
        n_g = len(uniq_groups)
        # Precompute per-group confusion counts for O(n_boot * n_g) speed
        g_tp = np.bincount(inv, weights=((y_true == 1) & (y_pred == 1)).astype(float), minlength=n_g)
        g_fp = np.bincount(inv, weights=((y_true == 0) & (y_pred == 1)).astype(float), minlength=n_g)
        g_fn = np.bincount(inv, weights=((y_true == 1) & (y_pred == 0)).astype(float), minlength=n_g)
        g_tn = np.bincount(inv, weights=((y_true == 0) & (y_pred == 0)).astype(float), minlength=n_g)

        for _ in range(n_boot):
            chosen = rng.randint(0, n_g, size=n_g)
            tp = g_tp[chosen].sum()
            fp = g_fp[chosen].sum()
            fn = g_fn[chosen].sum()
            tn = g_tn[chosen].sum()
            if (tp + fn) == 0 or (fp + tn) == 0:
                continue
            prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
            rec = tp / (tp + fn)
            f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
            fpr = fp / (fp + tn)
            f1_boots.append(f1)
            rec_boots.append(rec)
            fpr_boots.append(fpr)

    def summarize(arr):
        if len(arr) == 0:
            return {"mean": None, "std": None, "ci_low": None, "ci_high": None}
        a = np.asarray(arr, dtype=float)
        return {
            "mean": float(a.mean()),
            "std": float(a.std(ddof=1)),
            "ci_low": float(np.percentile(a, 2.5)),
            "ci_high": float(np.percentile(a, 97.5)),
        }

    return {
        "n_valid_bootstraps": len(f1_boots),
        "f1": summarize(f1_boots),
        "recall": summarize(rec_boots),
        "fpr": summarize(fpr_boots),
    }
