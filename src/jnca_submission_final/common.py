"""
Shared paths, hashing, unpickling, and high-precision metric utilities
for reports/JNCA_SUBMISSION_FINAL/.
"""

import hashlib
import json
import os
import sys
import joblib
import numpy as np
import pandas as pd

from src.jnca_validation.metrics_utils import compute_binary_metrics, harmonic_mean
from src.jnca_validation.exp2_model_selection import SoftVotingWrapper, StackingWrapper

OUT_DIR = os.path.join("reports", "JNCA_SUBMISSION_FINAL")
SUBDIRS = [
    "metrics",
    "manifests",
    "audits",
    os.path.join("audits", "predictions"),
    "figures",
    os.path.join("figures", "pdf"),
    os.path.join("figures", "png"),
    os.path.join("figures", "svg"),
    "tables",
    "paper_ready",
    "overleaf_ready",
    os.path.join("overleaf_ready", "figures"),
    os.path.join("overleaf_ready", "tables"),
    os.path.join("overleaf_ready", "sections"),
    "reproducibility",
]


def ensure_dirs():
    """Create the complete JNCA_SUBMISSION_FINAL directory tree."""
    os.makedirs(OUT_DIR, exist_ok=True)
    for sd in SUBDIRS:
        os.makedirs(os.path.join(OUT_DIR, sd), exist_ok=True)


def out_path(*parts):
    """Join relative path parts inside reports/JNCA_SUBMISSION_FINAL."""
    return os.path.join(OUT_DIR, *parts)


def file_sha256(path):
    """Compute SHA-256 hex digest of a file."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def row_hashes(df):
    """Deterministic 64-bit canonical tuple hash per DataFrame row."""
    return pd.util.hash_pandas_object(df.reset_index(drop=True), index=False).values


def register_wrappers():
    """Register wrapper classes into __main__ for joblib checkpoint loading."""
    sys.modules["__main__"].SoftVotingWrapper = SoftVotingWrapper
    sys.modules["__main__"].StackingWrapper = StackingWrapper


def load_frozen_m3_stacking():
    """Load the frozen validation-selected M3 Stacking model and verify its SHA-256."""
    register_wrappers()
    cfg_path = os.path.join("reports", "JNCA_FINAL_VALIDATION", "manifests", "02_FINAL_MODEL_CONFIG.json")
    with open(cfg_path, "r", encoding="utf-8") as f:
        cfg = json.load(f)
    ckpt_path = cfg["checkpoint_path"]
    actual_sha = file_sha256(ckpt_path)
    expected_sha = cfg["checkpoint_sha256"]
    if actual_sha != expected_sha:
        raise AssertionError(
            f"Frozen checkpoint SHA-256 mismatch: expected {expected_sha}, got {actual_sha}"
        )
    model = joblib.load(ckpt_path)
    return model, cfg, actual_sha


def full_metric_record(y_true, y_pred, y_prob=None):
    """Compute full-precision binary metrics including both AP and trapezoidal PR-AUC."""
    return compute_binary_metrics(y_true, y_pred, y_prob=y_prob)


def latex_escape(s):
    """Escape common LaTeX special characters inside table text cells."""
    if not isinstance(s, str):
        return str(s)
    return (
        s.replace("\\", "\\textbackslash{}")
        .replace("_", "\\_")
        .replace("%", "\\%")
        .replace("&", "\\&")
        .replace("#", "\\#")
    )
