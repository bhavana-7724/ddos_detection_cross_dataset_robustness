"""
Shared utilities, immutable output paths, canonical metric computation,
high-precision formatting, and master experiment registry helpers
for the JNCA research revision (reports/JNCA_REVISION/).
"""

import hashlib
import json
import os
import sys
import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    auc,
    balanced_accuracy_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    log_loss,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)

REV_DIR = os.path.join("reports", "JNCA_REVISION")
SUBDIRS = [
    "00_audit",
    "01_auc_investigation",
    "02_reproducibility",
    "03_feature_harmonisation",
    "04_split_analysis",
    "05_domain_shift",
    "06_calibration",
    "07_model_benchmarks",
    "08_robustness",
    "09_statistics",
    "10_literature",
    "11_manuscript",
    "12_reviewer_response",
    "13_tests",
    "14_reproduction_package",
    "15_final_validation",
    "figures/pdf",
    "figures/png",
    "figures/svg",
    "tables",
    "models",
    "predictions",
    "configurations",
    "logs",
]

MASTER_REGISTRY_COLUMNS = [
    "Experiment_ID",
    "Status_Tag",
    "Category",
    "Model",
    "Checkpoint_ID",
    "Training_Dataset",
    "Validation_Dataset",
    "Test_Dataset",
    "Classification_Task",
    "Label_Mapping",
    "Feature_Representation",
    "Num_Features",
    "Outer_Split_Protocol",
    "Inner_CV_Protocol",
    "Train_Size",
    "Val_Size",
    "Test_Size",
    "Test_Population_Description",
    "Threshold",
    "Calibration_Method",
    "Random_Seed",
    "Accuracy",
    "Attack_Precision",
    "Attack_Recall",
    "Attack_F1",
    "Macro_F1",
    "Balanced_Accuracy",
    "FPR",
    "ROC_AUC",
    "Average_Precision",
    "Feature_Vector_Overlap_Pct",
    "Host_Pair_Overlap_Pct",
    "Source_Artifact",
    "Reproducibility_Status",
    "Notes",
]


def ensure_revision_dirs():
    """Create the complete reports/JNCA_REVISION directory hierarchy."""
    os.makedirs(REV_DIR, exist_ok=True)
    for sd in SUBDIRS:
        os.makedirs(os.path.join(REV_DIR, sd), exist_ok=True)


def rev_path(*parts):
    """Build path inside reports/JNCA_REVISION/."""
    return os.path.join(REV_DIR, *parts)


def is_cloud_placeholder(path):
    """Detect Windows OneDrive cloud-only stub without triggering network recall."""
    try:
        attrs = getattr(os.stat(path), "st_file_attributes", 0)
        return bool(attrs & (0x00001000 | 0x00400000 | 0x00040000))
    except OSError:
        return True


def file_sha256(path):
    """Compute SHA-256 hex digest; return structured error string if inaccessible or cloud-only."""
    if is_cloud_placeholder(path):
        return "UNAVAILABLE_ONEDRIVE_CLOUD_PLACEHOLDER"
    h = hashlib.sha256()
    try:
        with open(path, "rb") as f:
            for chunk in iter(lambda: f.read(1048576), b""):
                h.update(chunk)
        return h.hexdigest()
    except OSError as e:
        return f"UNAVAILABLE_OSERROR_{e.errno}"


def row_hashes(df):
    """Deterministic 64-bit canonical row hash array for exact feature-vector matching."""
    return pd.util.hash_pandas_object(df.reset_index(drop=True), index=False).values


def harmonic_f1(f1_a, f1_b):
    """Harmonic mean of two domain positive-class F1 scores with explicit zero guard."""
    if f1_a is None or f1_b is None or np.isnan(f1_a) or np.isnan(f1_b):
        return np.nan
    denom = f1_a + f1_b
    if denom <= 0.0:
        return 0.0
    return float(2.0 * f1_a * f1_b / denom)


def expected_calibration_error(y_true, y_prob, n_bins=15):
    """Compute uniform-width Expected Calibration Error (ECE) in probability space."""
    y_true = np.asarray(y_true, dtype=float)
    y_prob = np.clip(np.asarray(y_prob, dtype=float), 0.0, 1.0)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y_true)
    if n == 0:
        return np.nan
    for b in range(n_bins):
        lo, hi = bins[b], bins[b + 1]
        if b == n_bins - 1:
            mask = (y_prob >= lo) & (y_prob <= hi)
        else:
            mask = (y_prob >= lo) & (y_prob < hi)
        cnt = int(mask.sum())
        if cnt > 0:
            acc_b = float(y_true[mask].mean())
            conf_b = float(y_prob[mask].mean())
            ece += (cnt / n) * abs(acc_b - conf_b)
    return float(ece)


def compute_all_binary_metrics(y_true, y_pred, y_prob=None):
    """
    Compute full-precision binary metrics with explicit zero-denominator / single-class guards.
    Positive class is 1, Benign is 0.
    """
    y_true = np.asarray(y_true, dtype=int)
    y_pred = np.asarray(y_pred, dtype=int)
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = int(cm[0, 0]), int(cm[0, 1]), int(cm[1, 0]), int(cm[1, 1])
    n_tot = int(len(y_true))
    pos_sup = tp + fn
    neg_sup = tn + fp

    acc = float((tp + tn) / n_tot) if n_tot > 0 else np.nan
    prec = float(tp / (tp + fp)) if (tp + fp) > 0 else 0.0
    rec = float(tp / pos_sup) if pos_sup > 0 else np.nan
    f1_pos = float(2 * tp / (2 * tp + fp + fn)) if (2 * tp + fp + fn) > 0 else 0.0
    tnr = float(tn / neg_sup) if neg_sup > 0 else np.nan
    fpr = float(fp / neg_sup) if neg_sup > 0 else np.nan
    f1_neg = float(2 * tn / (2 * tn + fp + fn)) if (2 * tn + fp + fn) > 0 else 0.0
    macro_f1 = float(0.5 * (f1_pos + f1_neg))
    bal_acc = float(0.5 * (rec + tnr)) if (not np.isnan(rec) and not np.isnan(tnr)) else np.nan

    roc = np.nan
    ap = np.nan
    pr_trap = np.nan
    brier = np.nan
    ll = np.nan
    ece = np.nan
    if y_prob is not None:
        yp = np.asarray(y_prob, dtype=float)
        yp_clip = np.clip(yp, 1e-15, 1.0 - 1e-15)
        brier = float(brier_score_loss(y_true, np.clip(yp, 0.0, 1.0)))
        if len(np.unique(y_true)) == 2:
            roc = float(roc_auc_score(y_true, yp))
            ap = float(average_precision_score(y_true, yp))
            p_arr, r_arr, _ = precision_recall_curve(y_true, yp)
            pr_trap = float(auc(r_arr, p_arr))
            ll = float(log_loss(y_true, yp_clip, labels=[0, 1]))
            ece = expected_calibration_error(y_true, yp, n_bins=15)

    return {
        "n_total": n_tot,
        "pos_support": pos_sup,
        "neg_support": neg_sup,
        "tp": tp,
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "accuracy": acc,
        "precision": prec,
        "recall": rec,
        "attack_f1": f1_pos,
        "benign_f1": f1_neg,
        "macro_f1": macro_f1,
        "specificity": tnr,
        "fpr": fpr,
        "balanced_accuracy": bal_acc,
        "roc_auc": roc,
        "average_precision": ap,
        "pr_auc_trapezoid": pr_trap,
        "brier_score": brier,
        "log_loss": ll,
        "ece_15bins": ece,
    }


def make_canonical_host_pair(src_series, dst_series):
    """Order-invariant undirected endpoint pair '<min_ip>__<max_ip>'."""
    s1 = src_series.fillna("MISSING").astype(str).str.strip().values
    s2 = dst_series.fillna("MISSING").astype(str).str.strip().values
    lo = np.where(s1 <= s2, s1, s2)
    hi = np.where(s1 <= s2, s2, s1)
    return pd.Series(lo + "__" + hi, index=src_series.index)


def load_bccc_dataframe(extra_cols=None):
    """Load merged_CSVs.csv filtering literal duplicate header rows cleanly."""
    from src.jnca_validation.features import BCCC_REQUIRED_COLS
    cols = list(dict.fromkeys(BCCC_REQUIRED_COLS + ["label"] + (extra_cols or [])))
    df = pd.read_csv("merged_CSVs.csv", usecols=cols, low_memory=False)
    df = df[df["label"] != "label"].copy().reset_index(drop=True)
    return df


def register_jnca_wrappers():
    """Ensure joblib checkpoints referencing __main__ wrappers unpickle cleanly."""
    from src.jnca_validation.exp2_model_selection import SoftVotingWrapper, StackingWrapper
    sys.modules["__main__"].SoftVotingWrapper = SoftVotingWrapper
    sys.modules["__main__"].StackingWrapper = StackingWrapper


def save_fig_multi(fig, basename):
    """Save figure in PDF, PNG (300 DPI), and SVG into reports/JNCA_REVISION/figures/."""
    ensure_revision_dirs()
    for fmt in ("pdf", "png", "svg"):
        out_f = rev_path("figures", fmt, f"{basename}.{fmt}")
        fig.savefig(out_f, dpi=300 if fmt == "png" else None, bbox_inches="tight")


def append_registry_rows(rows):
    """Append or update rows (keyed by Experiment_ID) in MASTER_EXPERIMENT_REGISTRY.csv & .json."""
    ensure_revision_dirs()
    csv_p = rev_path("MASTER_EXPERIMENT_REGISTRY.csv")
    json_p = rev_path("MASTER_EXPERIMENT_REGISTRY.json")
    new_df = pd.DataFrame(rows)
    for c in MASTER_REGISTRY_COLUMNS:
        if c not in new_df.columns:
            new_df[c] = ""
    new_df = new_df[MASTER_REGISTRY_COLUMNS]

    if os.path.exists(csv_p):
        cur = pd.read_csv(csv_p, dtype=str)
        cur = cur[~cur["Experiment_ID"].isin(new_df["Experiment_ID"].astype(str))]
        merged = pd.concat([cur, new_df.astype(str)], ignore_index=True)
    else:
        merged = new_df
    merged.to_csv(csv_p, index=False)
    merged.to_json(json_p, orient="records", indent=2)
    return merged


def df_to_md(df):
    """Render a pandas DataFrame to a GitHub-flavored Markdown table without requiring tabulate."""
    cols = [str(c) for c in df.columns]
    lines = ["| " + " | ".join(cols) + " |", "| " + " | ".join(["---"] * len(cols)) + " |"]
    for _, row in df.iterrows():
        vals = [str(row[c]).replace("|", "\\|").replace("\n", " ") for c in df.columns]
        lines.append("| " + " | ".join(vals) + " |")
    return "\n".join(lines)
