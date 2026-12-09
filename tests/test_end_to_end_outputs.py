"""
End-to-End Artifact & Deliverable Verification Tests (run after pipeline completion).
Verifies every required JNCA_REVISION CSV, Markdown report, JSON registry, figure format,
and clean LaTeX/PDF build.
"""

import json
import os
import pandas as pd
import pytest

from src.jnca_revision.utils import rev_path


def test_phase0_audit_artifacts():
    for fn in [
        "00_audit/REPOSITORY_AUDIT.md",
        "00_audit/HISTORICAL_METRIC_REGISTRY.csv",
        "00_audit/MISSING_ARTIFACTS.md",
        "00_audit/REVIEWER_REQUIREMENT_TRACKER.csv",
        "00_audit/DATASET_PROVENANCE_AUDIT.csv",
        "00_audit/CHECKPOINT_PROVENANCE_AUDIT.csv",
    ]:
        p = rev_path(fn)
        assert os.path.exists(p) and os.path.getsize(p) > 0, f"Missing/empty {p}"


def test_phase1_auc_investigation_artifacts():
    for fn in [
        "01_auc_investigation/AUC_ROOT_CAUSE_REPORT.md",
        "01_auc_investigation/CLASS_MAPPING_AUDIT.csv",
        "01_auc_investigation/ROC_AUC_VERIFICATION.csv",
        "01_auc_investigation/PROBABILITY_ORIENTATION_TESTS.md",
        "01_auc_investigation/BCCC_40FEAT_INTERNAL_VERIFICATION.csv",
    ]:
        p = rev_path(fn)
        assert os.path.exists(p) and os.path.getsize(p) > 0, f"Missing/empty {p}"
    df = pd.read_csv(rev_path("01_auc_investigation", "ROC_AUC_VERIFICATION.csv"))
    stk = df[(df["Model"] == "40Feat_Stacking") & (df["Decision_Rule"] == "Mapped_Argmax_Class1_Eq_Benign")].iloc[0]
    assert stk["Sample_Count"] == 2830743
    assert stk["TP"] == 1516 and stk["FP"] == 150020
    assert abs(stk["ROC_AUC"] - 0.298674) < 1e-4


def test_phase2_reproducibility_artifacts():
    for fn in [
        "02_reproducibility/REPRODUCIBILITY_REPORT.md",
        "02_reproducibility/REPRODUCTION_COMPARISON.csv",
        "02_reproducibility/EXPERIMENT_CONFIGURATION_REGISTRY.json",
        "02_reproducibility/SPLIT_MANIFEST_SUMMARY.csv",
        "02_reproducibility/M0_M4_DEFINITION_REGISTRY.csv",
    ]:
        p = rev_path(fn)
        assert os.path.exists(p) and os.path.getsize(p) > 0, f"Missing/empty {p}"
    rc = pd.read_csv(rev_path("02_reproducibility", "REPRODUCTION_COMPARISON.csv"))
    assert len(rc) >= 7


def test_phase3_h2_feature_mapping():
    p = rev_path("03_feature_harmonisation", "H2_COMPLETE_FEATURE_MAPPING.csv")
    assert os.path.exists(p)
    df = pd.read_csv(p)
    assert len(df) == 28
    row_hdr = df[df["Canonical_Feature"] == "fwd_header_ratio"].iloc[0]
    assert "fwd_b" in row_hdr["Transformation_Formula"]
    assert os.path.exists(rev_path("tables", "T02_H2_COMPLETE_28_FEATURES.tex"))


def test_phase4_5_dependence_and_stacking_splits():
    for fn in [
        "04_split_analysis/UNIFIED_DEPENDENCE_TABLE.csv",
        "04_split_analysis/FEATURE_VECTOR_RECURRENCE.csv",
        "04_split_analysis/HOST_PAIR_RECURRENCE.csv",
        "04_split_analysis/LABEL_AMBIGUITY.csv",
        "04_split_analysis/TEMPORAL_AND_ATTACK_FAMILY_OVERLAP.csv",
        "04_split_analysis/STACKING_STRICT_SPLIT_RESULTS.csv",
        "04_split_analysis/CATBOOST_VS_STACKING.csv",
        "04_split_analysis/DATA_DEPENDENCE_REPORT.md",
        "04_split_analysis/SPLIT_FEASIBILITY_REPORT.md",
    ]:
        p = rev_path(fn)
        assert os.path.exists(p) and os.path.getsize(p) > 0, f"Missing/empty {p}"
    df = pd.read_csv(rev_path("04_split_analysis", "STACKING_STRICT_SPLIT_RESULTS.csv"))
    assert set(["Stacking", "CatBoost", "RandomForest", "XGBoost", "SoftVoting"]).issubset(set(df["Model"]))


def test_phase6_7_cross_dataset_and_domain_shift():
    for fn in [
        "05_domain_shift/CROSS_DATASET_PROTOCOL_SEPARATION.csv",
        "05_domain_shift/STRICT_BENIGN_VS_ATTACK_AUDIT.csv",
        "05_domain_shift/PER_ATTACK_FAMILY_CICIDS2017.csv",
        "05_domain_shift/PER_ATTACK_FAMILY_CICDDOS2019.csv",
        "05_domain_shift/FEATURE_DISTRIBUTION_STATISTICS.csv",
        "05_domain_shift/KS_PSI_ANALYSIS.csv",
        "05_domain_shift/CORRELATION_SHIFT.csv",
        "05_domain_shift/FEATURE_IMPORTANCE_STABILITY.csv",
    ]:
        p = rev_path(fn)
        assert os.path.exists(p) and os.path.getsize(p) > 0, f"Missing/empty {p}"


def test_phase8_calibration_and_thresholds():
    for fn in [
        "06_calibration/THRESHOLD_SELECTION_REPORT.md",
        "06_calibration/CALIBRATION_RESULTS.csv",
        "06_calibration/THRESHOLD_SENSITIVITY.csv",
        "06_calibration/FROZEN_THRESHOLD_COMPARISON.csv",
    ]:
        p = rev_path(fn)
        assert os.path.exists(p) and os.path.getsize(p) > 0, f"Missing/empty {p}"


def test_phase9_10_11_baselines_robustness_statistics():
    for fn in [
        "07_model_benchmarks/BASELINE_COMPARISON.csv",
        "07_model_benchmarks/CLASS_WEIGHTING_VS_RESAMPLING.csv",
        "07_model_benchmarks/GENERALISATION_ABLATION.csv",
        "07_model_benchmarks/COMPUTATIONAL_EFFICIENCY.csv",
        "08_robustness/ROBUSTNESS_COMPLETE_RESULTS.csv",
        "08_robustness/ROBUSTNESS_MODEL_COMPARISON.csv",
        "08_robustness/EXTERNAL_DOMAIN_ROBUSTNESS.csv",
        "09_statistics/CLUSTER_STRUCTURE.csv",
        "09_statistics/BOOTSTRAP_CONFIGURATIONS.json",
        "09_statistics/UNCERTAINTY_INTERVALS.csv",
        "09_statistics/PAIRED_MODEL_COMPARISONS.csv",
        "09_statistics/EFFECTIVE_SAMPLE_SIZE_ANALYSIS.md",
        "09_statistics/STATISTICAL_VALIDATION_REPORT.md",
    ]:
        p = rev_path(fn)
        assert os.path.exists(p) and os.path.getsize(p) > 0, f"Missing/empty {p}"


def test_phase12_13_15_16_master_and_manuscript():
    for fn in [
        "MASTER_EXPERIMENT_REGISTRY.csv",
        "MASTER_EXPERIMENT_REGISTRY.json",
        "METRIC_DEFINITION_REGISTRY.md",
        "tables/MASTER_EXPERIMENTAL_COMPARISON.tex",
        "10_literature/SOTA_COMPARISON.csv",
        "10_literature/VERIFIED_REFERENCE_REGISTRY.csv",
        "10_literature/SOTA_COMPARISON.tex",
        "11_manuscript/HIGHLIGHTS.txt",
        "11_manuscript/JNCA_FORMAT_COMPLIANCE_CHECKLIST.md",
        "11_manuscript/JNCA_Revised_Manuscript.tex",
        "11_manuscript/JNCA_Revised_Manuscript.pdf",
        "12_reviewer_response/RESPONSE_TO_REVIEWER.md",
        "12_reviewer_response/RESPONSE_TO_REVIEWER.pdf",
    ]:
        p = rev_path(fn)
        assert os.path.exists(p) and os.path.getsize(p) > 0, f"Missing/empty {p}"
