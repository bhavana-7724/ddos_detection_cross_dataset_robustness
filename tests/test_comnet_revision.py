"""Automated regression & integrity tests for Computer Networks revision deliverables."""

import json
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import joblib
import numpy as np
import pandas as pd
import pytest
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score

from src.jnca_validation.features import CIC_REQUIRED_COLS, extract_harmonized_features

COMNET = ROOT / "reports/COMPUTER_NETWORKS_REVISION"


def test_phase0_audit_artifacts_present():
    audit_dir = COMNET / "00_AUDIT"
    for fn in [
        "INITIAL_RESEARCH_AUDIT.md",
        "PROFESSOR_CORRECTION_TRACKER.csv",
        "EXTERNAL_DATA_EXPOSURE_REGISTRY.csv",
        "HISTORICAL_ARTIFACT_INVENTORY.csv",
        "COMPUTER_NETWORKS_REVISION_PLAN.md",
    ]:
        assert (audit_dir / fn).exists(), f"Missing {fn}"
    tracker = pd.read_csv(audit_dir / "PROFESSOR_CORRECTION_TRACKER.csv")
    assert len(tracker) >= 5


def test_pre_blind_manifest_and_protocol_hashes():
    ext_dir = COMNET / "01_EXTERNAL_VALIDATION"
    mf_path = ext_dir / "FROZEN_MODEL_MANIFEST.json"
    proto_path = ext_dir / "BLIND_EVALUATION_PROTOCOL.md"
    assert mf_path.exists() and proto_path.exists()
    mf = json.loads(mf_path.read_text(encoding="utf-8"))
    assert len(mf["models"]) == 12
    assert mf["protocol_version"] == "COMNET_BLIND_FREEZE_V1"
    assert mf["freeze_timestamp_utc"] < "2026-12-12T17:00:00Z"
    assert mf["n_features"] == 28
    for r in mf["models"]:
        if r.get("checkpoint_path"):
            assert Path(r["checkpoint_path"]).exists()


def test_h2_negative_header_clipping_and_invariants():
    df = pd.DataFrame({
        "Flow Duration": [1000.0, 0.0],
        "Total Fwd Packets": [5.0, 1.0],
        "Total Backward Packets": [3.0, 0.0],
        "Total Length of Fwd Packets": [320.0, 0.0],
        "Total Length of Bwd Packets": [160.0, 0.0],
        "Fwd Header Length": [-2147483648.0, 20.0],
        "Bwd Header Length": [60.0, -40.0],
        "Max Packet Length": [128.0, 0.0],
        "Min Packet Length": [0.0, 0.0],
        "Packet Length Mean": [60.0, 0.0],
        "Packet Length Std": [12.0, 0.0],
    })
    feats = extract_harmonized_features(df, schema="cic", mode="H2")
    assert feats.shape == (2, 28)
    assert np.isfinite(feats.values).all()
    assert (feats["fwd_hdr_per_pkt"] >= 0.0).all()
    assert (feats["bwd_hdr_per_pkt"] >= 0.0).all()
    assert np.allclose(feats["fwd_packet_share"] + feats["bwd_packet_share"], 1.0)


def test_mann_whitney_auc_symmetry():
    rng = np.random.default_rng(7)
    y = rng.integers(0, 2, size=500)
    s = rng.random(size=500)
    ranks = rankdata(s, method="average")
    n1 = int((y == 1).sum())
    n0 = int((y == 0).sum())
    mw = float((ranks[y == 1].sum() - n1 * (n1 + 1) / 2.0) / (n1 * n0))
    sk = float(roc_auc_score(y, s))
    sk_inv = float(roc_auc_score(y, 1.0 - s))
    assert abs(mw - sk) < 1e-12
    assert abs(sk + sk_inv - 1.0) < 1e-12


def test_hydrated_historical_stacking_checkpoint_present():
    ckpt = ROOT / "checkpoints/stacking_model.pkl"
    proc = ROOT / "checkpoints/processed_data.pkl"
    assert ckpt.exists() and ckpt.stat().st_size > 10_000_000
    assert proc.exists() and proc.stat().st_size > 10_000_000


def test_comnet_deliverables_when_generated():
    """Verify completed external, extractor, AUC, checkpoint, reproduction, and manuscript outputs."""
    expected_csvs = [
        COMNET / "01_EXTERNAL_VALIDATION/EXPANDED_EXTERNAL_RESULTS.csv",
        COMNET / "01_EXTERNAL_VALIDATION/PER_CAPTURE_RESULTS.csv",
        COMNET / "02_FEATURE_EXTRACTOR_ANALYSIS/H2_SEMANTIC_EQUIVALENCE_TABLE.csv",
        COMNET / "02_FEATURE_EXTRACTOR_ANALYSIS/FEATURE_AGREEMENT_RESULTS.csv",
        COMNET / "02_FEATURE_EXTRACTOR_ANALYSIS/CROSS_EXTRACTOR_TRANSFER_RESULTS.csv",
        COMNET / "03_BELOW_CHANCE_AUC/INDEPENDENT_AUC_RECALCULATION.csv",
        COMNET / "03_BELOW_CHANCE_AUC/BASE_LEARNER_ABLATION.csv",
        COMNET / "04_CHECKPOINT_REPRODUCIBILITY/MODEL_REPRODUCTION_COMPARISON.csv",
        COMNET / "05_INDEPENDENT_REPRODUCTION/EVALUATOR_RESULT_TEMPLATE.csv",
        COMNET / "07_MASTER_RESULTS/G5_GROUPED_OOF_SENSITIVITY.csv",
        COMNET / "07_MASTER_RESULTS/MASTER_EXPERIMENT_REGISTRY.csv",
    ]
    for p in expected_csvs:
        assert p.exists(), f"Missing deliverable CSV: {p}"
        df = pd.read_csv(p)
        assert len(df) > 0, f"Empty deliverable CSV: {p}"

    pkg = COMNET / "08_MANUSCRIPT/Computer_Networks_Overleaf_Package.zip"
    assert pkg.exists()
    with zipfile.ZipFile(pkg) as zf:
        names = set(zf.namelist())
        assert "Computer_Networks_Manuscript.tex" in names
        assert "references.bib" in names
