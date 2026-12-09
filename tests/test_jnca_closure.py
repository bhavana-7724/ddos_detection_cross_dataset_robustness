"""
Comprehensive Scientific Verification & Closure Test Suite (tests/test_jnca_closure.py).
Covers Section 20 requirements: dataset integrity, 3-class float64 exact reproduction,
M3 frozen vs refit bounds, 40-feature ablation & complementarity, S1/S3 split assertions,
CIC-DDoS2019 overflow sensitivity, threshold/calibration validation isolation,
clean timing benchmark, Section 15 multi-seed robustness verification, statistical ESS,
canonical 30+-field registry consistency, and PDF deliverables.
"""

import json
from pathlib import Path
import fitz
import numpy as np
import pandas as pd
import pytest

BASE = Path("reports/JNCA_FINAL_REVIEWER_CLOSURE")


def test_required_closure_structure_exists():
    required_files = [
        "00_MASTER_REVIEWER_TRACKER.csv",
        "00_ADDITIONAL_EXPERIMENTS_TRACKER.csv",
        "ENVIRONMENT_AND_PROVENANCE_AUDIT.json",
        "ISSUE_01_REPRODUCIBILITY_CLOSURE.md",
        "ISSUE_02_GENERALISATION_CLOSURE.md",
        "ISSUE_03_AUC_CLOSURE.md",
        "ISSUE_04_DATA_DEPENDENCE_CLOSURE.md",
        "ISSUE_05_PROTOCOL_CONSISTENCY_CLOSURE.md",
        "ISSUE_06_FEATURE_HARMONISATION_CLOSURE.md",
        "ISSUE_07_THRESHOLD_CALIBRATION_CLOSURE.md",
        "ISSUE_08_STATISTICAL_UNCERTAINTY_CLOSURE.md",
        "ISSUE_09_BASELINE_AND_TIMING_CLOSURE.md",
        "ISSUE_10_NOVELTY_POSITIONING_CLOSURE.md",
        "11_ROBUSTNESS_VERIFICATION/FINAL_ROBUSTNESS_VERIFICATION.md",
        "12_FINAL_MANUSCRIPT/JNCA_Final_Manuscript.pdf",
        "12_FINAL_MANUSCRIPT/HIGHLIGHTS.txt",
        "13_SUPPLEMENTARY_MATERIAL/Supplementary_Material.pdf",
        "14_REVIEWER_RESPONSE/RESPONSE_TO_REVIEWER.pdf",
        "14_REVIEWER_RESPONSE/RESPONSE_TO_REVIEWER.md",
        "15_REPRODUCIBILITY_PACKAGE/README_REPRODUCIBILITY.md",
        "15_REPRODUCIBILITY_PACKAGE/requirements_pinned.txt",
        "15_REPRODUCIBILITY_PACKAGE/run_isolated_repro_check.py",
    ]
    for rel in required_files:
        p = BASE / rel
        assert p.exists() and p.stat().st_size > 0, f"Missing or empty deliverable: {p}"


def test_master_trackers_closed():
    mt = pd.read_csv(BASE / "00_MASTER_REVIEWER_TRACKER.csv")
    et = pd.read_csv(BASE / "00_ADDITIONAL_EXPERIMENTS_TRACKER.csv")
    assert len(mt) >= 30
    assert len(et) == 10
    assert (mt["Verification_Status"].isin(["CLOSED_VERIFIED", "READY_FOR_MANUSCRIPT"])).all()
    assert (et[et["Exp_ID"] != "E10"]["Status"] == "CLOSED_VERIFIED").all()
    assert et.loc[et["Exp_ID"] == "E10", "Status"].iloc[0] == "SELF_CHECK_PASS_EXT_PENDING_PUSH"


def test_issue1_3class_and_m3_forensics():
    df3 = pd.read_csv(BASE / "01_REPRODUCIBILITY/THREE_CLASS_DIFF_DIAGNOSIS.csv")
    stk = df3[df3["Model"] == "Stacking_LR_maxiter500"].iloc[0]
    assert abs(stk["Acc"] - stk["Historical_Acc"]) < 1e-12
    assert abs(stk["Macro_F1"] - 0.8774766694718558) < 1e-12

    dfm = pd.read_csv(BASE / "01_REPRODUCIBILITY/M3_PROB_DIFF_FORENSICS.csv")
    rf_b = dfm[(dfm["Dataset"] == "BCCC_Test") & (dfm["Component"] == "Base_RF")].iloc[0]
    cat_b = dfm[(dfm["Dataset"] == "BCCC_Test") & (dfm["Component"] == "Base_CatBoost")].iloc[0]
    xgb_b = dfm[(dfm["Dataset"] == "BCCC_Test") & (dfm["Component"] == "Base_XGB")].iloc[0]
    assert rf_b["Max_Abs_dP"] == 0.0 and cat_b["Max_Abs_dP"] == 0.0
    assert xgb_b["Max_Abs_dP"] > 0.1
    assert (BASE / "01_REPRODUCIBILITY/GIT_TREE_AUDIT.csv").exists()


def test_issue2_per_family_cm_identities():
    df = pd.read_csv(BASE / "02_GENERALISATION/CICDDOS2019_PER_FAMILY_CM.csv")
    for tau in [0.50, 0.80]:
        sub = df[df["Threshold"] == tau]
        assert len(sub) == 4
        assert sub["Attack_Records"].sum() == 908057
        assert (sub["TP"] + sub["FN"] == sub["Attack_Records"]).all()
        assert (sub["FP_On_BenignRef"] + sub["TN_On_BenignRef"] == sub["Benign_Ref_Records"]).all()
    sub80 = df[df["Threshold"] == 0.80]
    assert sub80["TP"].sum() == 15301
    assert (sub80["FP_On_BenignRef"] == 33).all()

    df17 = pd.read_csv(BASE / "02_GENERALISATION/CICIDS2017_PER_FAMILY_CM.csv")
    assert not df17["Attack_Family"].astype(str).str.contains("\ufffd|ï¿½").any()


def test_issue3_40feat_controlled_ablation():
    df = pd.read_csv(BASE / "03_AUC_VERIFICATION/STACKING_ABLATION_40FEAT.csv")
    nox = df[df["Model_Config"] == "Ablation_NoXGB_Stacking_RF+CAT"].iloc[0]
    sv_nox = df[df["Model_Config"] == "Ablation_NoXGB_SoftVoting_RF+CAT"].iloc[0]
    full = df[df["Model_Config"] == "Full_Frozen_common_stacking_pkl"].iloc[0]
    assert 0.45 < nox["CICIDS_2.83M_ROC_AUC"] < 0.50
    assert sv_nox["CICIDS_2.83M_ROC_AUC"] > 0.50
    assert abs(full["CICIDS_2.83M_ROC_AUC"] - 0.298674) < 1e-4


def test_issue4_split_disjointness_and_s1_s3_forensics():
    sp = np.load("reports/JNCA_FINAL_VALIDATION/manifests/clean_split_indices.npz")
    for k1, k2 in [("b_orig_tr80k", "b_orig_te"), ("b_grp_tr", "b_grp_te"), ("b_day4_tr", "b_day4_te"), ("c_orig_tr80k", "c_orig_te")]:
        assert len(set(sp[k1].tolist()) & set(sp[k2].tolist())) == 0
    df = pd.read_csv(BASE / "04_DATA_DEPENDENCE/S1_S3_DEEP_FORENSICS.csv")
    s1_stk = df[(df["Scenario"] == "S1_Full") & (df["Eval_Split"] == "Test") & (df["Model"] == "Stacking")].iloc[0]
    s1_cat = df[(df["Scenario"] == "S1_Full") & (df["Eval_Split"] == "Test") & (df["Model"] == "CatBoost")].iloc[0]
    assert s1_stk["F1_at_0.20"] == 0.0 and s1_cat["F1_at_0.20"] > 0.99
    s3_stk = df[(df["Scenario"] == "S3_BCCC_Chrono_Full") & (df["Eval_Split"] == "Test") & (df["Model"] == "Stacking")].iloc[0]
    assert s3_stk["Meta_Intercept"] > 0.5


def test_issue5_master_registry_consistency():
    df = pd.read_csv(BASE / "05_PROTOCOL_CONSISTENCY/MASTER_REGISTRY_30FIELDS.csv")
    assert len(df) >= 70 and df.shape[1] >= 35
    # Verify TP+FP+TN+FN == Test_Size wherever all 4 confusion counts are populated
    mask = df[["TP", "TN", "FP", "FN"]].notna().all(axis=1)
    assert mask.sum() >= 30
    totals = df.loc[mask, ["TP", "TN", "FP", "FN"]].sum(axis=1).astype(int)
    assert (totals == df.loc[mask, "Test_Size"].astype(int)).all()


def test_issue6_h2_schema_and_overflow_invariance():
    h2 = pd.read_csv(BASE / "06_FEATURE_HARMONISATION/H2_COMPLETE_FEATURE_MAPPING.csv")
    assert len(h2) == 28
    neg = pd.read_csv(BASE / "06_FEATURE_HARMONISATION/NEG_HEADER_SENSITIVITY.csv")
    c80 = neg[(neg["Variant"].str.startswith("Baseline")) & (neg["Threshold"] == 0.80)].iloc[0]
    m80 = neg[(neg["Variant"].str.startswith("Negative_As")) & (neg["Threshold"] == 0.80)].iloc[0]
    assert int(c80["TP"]) == int(m80["TP"]) == 15301
    assert int(c80["FP"]) == int(m80["FP"]) == 33


def test_issue7_validation_threshold_provenance():
    vg = pd.read_csv(BASE / "07_THRESHOLD_CALIBRATION/VALIDATION_THRESHOLD_GRID.csv")
    elig = vg[vg["Satisfies_FPR_Le_0.05"]]
    best = elig.sort_values("Val_Harmonic_F1", ascending=False).iloc[0]
    assert float(best["Threshold"]) == pytest.approx(0.80)


def test_issue8_uncertainty_and_ess():
    cl = pd.read_csv(BASE / "08_STATISTICAL_UNCERTAINTY/CLUSTER_STRUCTURE.csv").set_index("Domain")
    assert abs(cl.loc["BCCC_2024_Test", "Cluster_Size_Equiv_Count_1_Over_HHI"] - 21.62) < 0.05
    ui = pd.read_csv(BASE / "08_STATISTICAL_UNCERTAINTY/UNCERTAINTY_INTERVALS.csv")
    cic = ui[(ui["Domain"] == "CICIDS_Fri_Test") & (ui["Resampling_Method"] == "HostPair_Cluster_Bootstrap") & (ui["Threshold"] == 0.5)]
    assert int(cic["Zero_Pos_Skipped"].iloc[0]) == 347


def test_issue9_clean_timing_no_sleep_inflation():
    df_t = pd.read_csv(BASE / "09_BASELINES_AND_TIMING/CLEAN_TIMING_BENCHMARK.csv")
    assert len(df_t) == 9
    assert (df_t["Train_Time_s"] < 60.0).all()


def test_section15_robustness_suite():
    df_s = pd.read_csv(BASE / "11_ROBUSTNESS_VERIFICATION/SEC15_SUMMARY_TABLE.csv")
    assert set(df_s["Model"]) == {"Frozen_M3_Stacking", "G1_MixedM3_Stacking", "G5_JitterAug_Stacking", "G7_RobustnessBlend", "M3_RF"}
    g5 = df_s[df_s["Model"] == "G5_JitterAug_Stacking"].iloc[0]
    fm3 = df_s[df_s["Model"] == "Frozen_M3_Stacking"].iloc[0]
    assert g5["Gauss_s05_H_F1"] > 0.94
    assert fm3["Gauss_s05_H_F1"] < 0.45
    assert g5["External_Clean_Recall_Pct"] < 2.0


def test_highlights_length_and_pdfs_valid():
    lines = [l.strip() for l in (BASE / "12_FINAL_MANUSCRIPT/HIGHLIGHTS.txt").read_text(encoding="utf-8").splitlines() if l.strip()]
    assert 3 <= len(lines) <= 5
    assert all(len(l) <= 85 for l in lines)
    for rel, min_p in [
        ("12_FINAL_MANUSCRIPT/JNCA_Final_Manuscript.pdf", 18),
        ("13_SUPPLEMENTARY_MATERIAL/Supplementary_Material.pdf", 5),
        ("14_REVIEWER_RESPONSE/RESPONSE_TO_REVIEWER.pdf", 2),
    ]:
        doc = fitz.open(BASE / rel)
        assert len(doc) >= min_p, f"{rel} has only {len(doc)} pages"
        full_txt = "\n".join(p.get_text() for p in doc)
        assert "??" not in full_txt and "p. ?" not in full_txt, f"Unresolved ref in {rel}"
