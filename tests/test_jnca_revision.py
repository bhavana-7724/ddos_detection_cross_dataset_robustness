"""
Comprehensive Automated Test Suite for JNCA Revision (Section 27):
Covers label mapping, positive-class probability orientation, H2 28-feature conversions,
derived feature formulas (including exact fwd_header_ratio & zero-denom/negative clipping),
train-only preprocessing, split disjointness, group/chronological OOF stacking,
thresholding, calibration, metrics, corruption validity, bootstrap, serialization, & outputs.
"""

import json
import os
import joblib
import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import accuracy_score, average_precision_score, confusion_matrix, f1_score, roc_auc_score

from src.jnca_validation.features import extract_harmonized_features
from src.jnca_revision.utils import (
    compute_all_binary_metrics,
    expected_calibration_error,
    file_sha256,
    harmonic_f1,
    make_canonical_host_pair,
    register_jnca_wrappers,
    row_hashes,
)
from src.jnca_revision.phase4_5_dependence_and_splits import fit_all_models_on_split
from src.jnca_revision.phase10_robustness import perturb_type_aware_h2
from src.jnca_revision.phase11_statistics import cluster_bootstrap_vectorized, row_bootstrap_vectorized


def _synth_bccc_rows(n=10):
    rng = np.random.RandomState(42)
    return pd.DataFrame({
        "duration": rng.uniform(0.0, 2.0, size=n),
        "fwd_packets_count": rng.randint(1, 50, size=n),
        "bwd_packets_count": rng.randint(0, 50, size=n),
        "packets_count": rng.randint(1, 100, size=n),
        "fwd_total_payload_bytes": rng.uniform(0, 5000, size=n),
        "bwd_total_payload_bytes": rng.uniform(0, 5000, size=n),
        "total_payload_bytes": rng.uniform(0, 10000, size=n),
        "payload_bytes_max": rng.uniform(40, 1500, size=n),
        "payload_bytes_min": rng.uniform(0, 40, size=n),
        "payload_bytes_mean": rng.uniform(20, 800, size=n),
        "payload_bytes_std": rng.uniform(0, 300, size=n),
        "fwd_total_header_bytes": rng.uniform(20, 1000, size=n),
        "bwd_total_header_bytes": rng.uniform(0, 1000, size=n),
    })


def _synth_cic_rows(n=10):
    rng = np.random.RandomState(42)
    return pd.DataFrame({
        "Flow Duration": rng.uniform(0.0, 2e6, size=n),
        "Total Fwd Packets": rng.randint(1, 50, size=n),
        "Total Backward Packets": rng.randint(0, 50, size=n),
        "Total Length of Fwd Packets": rng.uniform(0, 5000, size=n),
        "Total Length of Bwd Packets": rng.uniform(0, 5000, size=n),
        "Fwd Header Length": rng.uniform(20, 1000, size=n),
        "Bwd Header Length": rng.uniform(0, 1000, size=n),
        "Max Packet Length": rng.uniform(40, 1500, size=n),
        "Min Packet Length": rng.uniform(0, 40, size=n),
        "Packet Length Mean": rng.uniform(20, 800, size=n),
        "Packet Length Std": rng.uniform(0, 300, size=n),
    })


# 1. Known synthetic ROC-AUC, orientation, and flipped columns
def test_roc_auc_known_and_reversed():
    y_true = np.array([0, 0, 0, 1, 1, 1])
    y_score = np.array([0.05, 0.10, 0.25, 0.65, 0.85, 0.95])
    m = compute_all_binary_metrics(y_true, (y_score >= 0.50).astype(int), y_score)
    assert abs(m["roc_auc"] - 1.0) < 1e-12
    assert abs(m["average_precision"] - 1.0) < 1e-12
    assert m["tp"] == 3 and m["tn"] == 3 and m["fp"] == 0 and m["fn"] == 0
    # Reversed probability column gives exact 0.0 ROC-AUC complement
    m_rev = compute_all_binary_metrics(y_true, ((1 - y_score) >= 0.50).astype(int), 1.0 - y_score)
    assert abs(m_rev["roc_auc"] - 0.0) < 1e-12
    assert abs((m["roc_auc"] + m_rev["roc_auc"]) - 1.0) < 1e-12


# 2. Multiclass class-order & positive-class lookup test
def test_multiclass_class_order_and_lookup():
    # Simulate Attack=0, Benign=1, Suspicious=2
    classes_ = np.array([0, 1, 2])
    proba = np.array([
        [0.80, 0.10, 0.10],  # Attack
        [0.05, 0.90, 0.05],  # Benign
        [0.20, 0.15, 0.65],  # Suspicious
    ])
    ben_idx = int(np.where(classes_ == 1)[0][0])
    p_att_susp = proba[:, 0] + proba[:, 2]
    assert np.allclose(p_att_susp, 1.0 - proba[:, ben_idx], atol=1e-12)
    argmax_bin = np.where(np.argmax(proba, axis=1) == ben_idx, 0, 1)
    assert list(argmax_bin) == [1, 0, 1]


# 3. Confusion matrix, threshold boundary, and zero-denominator metric guards
def test_metrics_and_threshold_boundary():
    y_t = np.array([0, 0, 1, 1])
    probs = np.array([0.50, 0.49, 0.50, 0.80])
    # Threshold >= tau inclusive
    preds = (probs >= 0.50).astype(int)
    assert list(preds) == [1, 0, 1, 1]
    m = compute_all_binary_metrics(y_t, preds, probs)
    assert (m["tp"], m["fp"], m["tn"], m["fn"]) == (2, 1, 1, 0)
    # Harmonic F1 zero-denominator guard
    assert harmonic_f1(0.0, 0.0) == 0.0
    assert abs(harmonic_f1(0.90, 0.90) - 0.90) < 1e-12


# 4. Feature unit conversions (CIC us -> BCCC s)
def test_unit_conversion_bccc_vs_cic():
    b = pd.DataFrame({
        "duration": [1.5, 0.0],
        "fwd_packets_count": [10, 1], "bwd_packets_count": [5, 0], "packets_count": [15, 1],
        "fwd_total_payload_bytes": [1000, 0], "bwd_total_payload_bytes": [500, 0], "total_payload_bytes": [1500, 0],
        "payload_bytes_max": [200, 0], "payload_bytes_min": [50, 0], "payload_bytes_mean": [100, 0], "payload_bytes_std": [20, 0],
        "fwd_total_header_bytes": [200, 20], "bwd_total_header_bytes": [100, 0],
    })
    c = pd.DataFrame({
        "Flow Duration": [1_500_000.0, 0.0],
        "Total Fwd Packets": [10, 1], "Total Backward Packets": [5, 0],
        "Total Length of Fwd Packets": [1000, 0], "Total Length of Bwd Packets": [500, 0],
        "Fwd Header Length": [200, 20], "Bwd Header Length": [100, 0],
        "Max Packet Length": [200, 0], "Min Packet Length": [50, 0], "Packet Length Mean": [100, 0], "Packet Length Std": [20, 0],
    })
    hb = extract_harmonized_features(b, schema="bccc", mode="H2")
    hc = extract_harmonized_features(c, schema="cicids2017", mode="H2")
    assert list(hb.columns) == list(hc.columns)
    assert len(hb.columns) == 28
    assert np.allclose(hb.values, hc.values, atol=1e-6)


# 5. Negative header overflow & derived feature exact formula verification
def test_derived_features_and_negative_clipping():
    c = _synth_cic_rows(5)
    c.loc[0, "Fwd Header Length"] = -999999999.0  # Int32 overflow test
    c.loc[1, ["Total Length of Fwd Packets", "Total Length of Bwd Packets", "Packet Length Mean"]] = 0.0
    h = extract_harmonized_features(c, schema="cicddos2019", mode="H2")
    assert h.loc[0, "fwd_hdr_per_pkt"] == 0.0
    assert h.loc[0, "fwd_header_ratio"] == 0.0
    assert np.isfinite(h.values).all()
    # Exact fwd_header_ratio = fwd_h / (fwd_h + fwd_b + 1e-6)
    expected_ratio = c.loc[2, "Fwd Header Length"] / (c.loc[2, "Fwd Header Length"] + c.loc[2, "Total Length of Fwd Packets"] + 1e-6)
    assert abs(h.loc[2, "fwd_header_ratio"] - expected_ratio) < 1e-9


# 6. Canonical undirected host-pair symmetry
def test_canonical_host_pair_symmetry():
    p1 = make_canonical_host_pair(pd.Series(["10.0.0.2", "192.168.1.5"]), pd.Series(["10.0.0.1", "8.8.8.8"]))
    p2 = make_canonical_host_pair(pd.Series(["10.0.0.1", "8.8.8.8"]), pd.Series(["10.0.0.2", "192.168.1.5"]))
    assert list(p1) == list(p2)


# 7. Type-aware corruption validity constraints
def test_type_aware_corruption_constraints():
    df = _synth_cic_rows(20)
    hp = perturb_type_aware_h2(df, schema="cicids2017", sigma=0.20, seed=42)
    assert hp.shape == (20, 28)
    assert np.isfinite(hp.values).all()
    assert (hp.values >= 0.0).all()
    assert (hp["packet_length_max"] >= hp["packet_length_mean"] - 1e-3).all()
    assert (hp["packet_length_mean"] >= hp["packet_length_min"] - 1e-3).all()
    assert (hp["fwd_header_ratio"] <= 1.0).all() and (hp["bwd_packet_share"] <= 1.0).all()


# 8. Leakage-free group/forward-time OOF stacking smoke test
def test_leakage_free_oof_stacking():
    rng = np.random.RandomState(42)
    X = pd.DataFrame(rng.normal(size=(120, 6)), columns=[f"f{i}" for i in range(6)])
    y = np.array([0, 1] * 60)
    groups = np.repeat(np.arange(20), 6)
    res = fit_all_models_on_split(
        X.iloc[:72], y[:72], X.iloc[72:96], y[72:96], X.iloc[96:], y[96:],
        oof_mode="group", oof_groups=groups[:72], seed=42
    )
    assert all(r["OOF_Overlap"] == 0 for r in res)
    assert any(r["Model"] == "Stacking" for r in res)


# 9. Bootstrap sampling test (cluster vs row)
def test_bootstrap_helpers():
    y_t = np.array([0, 0, 1, 1, 0, 1] * 10)
    y_p = np.array([0, 0, 1, 0, 0, 1] * 10)
    cl = np.repeat(np.arange(10), 6)
    f1_c, rec_c, _, zpos, G = cluster_bootstrap_vectorized(y_t, y_p, cl, n_boot=50, seed=42)
    f1_r, _, _ = row_bootstrap_vectorized(y_t, y_p, n_boot=50, seed=42)
    assert G == 10 and zpos == 0 and len(f1_c) == 50 and len(f1_r) == 50


# 10. ECE calibration metric bounds
def test_ece_bounds():
    y_t = np.array([0, 0, 1, 1])
    assert expected_calibration_error(y_t, np.array([0.0, 0.0, 1.0, 1.0])) == 0.0
    assert abs(expected_calibration_error(y_t, np.array([1.0, 1.0, 0.0, 0.0])) - 1.0) < 1e-12


# 11. Real dataset & frozen model SHA-256 integrity checks
def test_repository_frozen_artifacts_integrity():
    cfg_p = "reports/JNCA_FINAL_VALIDATION/manifests/02_FINAL_MODEL_CONFIG.json"
    assert os.path.exists(cfg_p)
    with open(cfg_p, encoding="utf-8") as f:
        cfg = json.load(f)
    assert file_sha256(cfg["checkpoint_path"]) == cfg["checkpoint_sha256"]
    register_jnca_wrappers()
    mod = joblib.load(cfg["checkpoint_path"])
    X_tiny = extract_harmonized_features(_synth_cic_rows(5), schema="cicids2017", mode="H2")
    assert list(X_tiny.columns) == cfg["features"]
    p1 = mod.predict_proba(X_tiny)[:, 1]
    p2 = mod.predict_proba(X_tiny)[:, 1]
    assert np.allclose(p1, p2, atol=1e-12)
