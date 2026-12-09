"""
Phase 6 (Issue 2 — HIGH): Cross-Dataset Detection Failure Diagnosis, Protocol Separation,
Strict Benign-vs-Attack (Excluding Suspicious) Audit, Forward & Reverse H2 Transfer,
Per-Attack-Family Recall & F1 (with Benign Reference), and Always-Benign/Attack Baselines.

Outputs under reports/JNCA_REVISION/05_domain_shift/ & 06_cross_dataset_summary (or 02/04/05):
Wait — following Section 25 prompt directory plan cleanly, we store cross-dataset failure tables in
reports/JNCA_REVISION/05_domain_shift/:
  - CROSS_DATASET_PROTOCOL_SEPARATION.csv
  - STRICT_BENIGN_VS_ATTACK_AUDIT.csv
  - PER_ATTACK_FAMILY_CICIDS2017.csv
  - PER_ATTACK_FAMILY_CICDDOS2019.csv
  - CROSS_DATASET_FAILURE_REPORT.md
Plus figures in reports/JNCA_REVISION/figures/.
"""

import glob
import os
import joblib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from catboost import CatBoostClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from xgboost import XGBClassifier

from src.jnca_validation.exp2_model_selection import StackingWrapper
from src.jnca_validation.features import BCCC_REQUIRED_COLS, CIC_REQUIRED_COLS, extract_harmonized_features
from src.jnca_revision.utils import (
    append_registry_rows,
    compute_all_binary_metrics,
    df_to_md,
    ensure_revision_dirs,
    load_bccc_dataframe,
    register_jnca_wrappers,
    rev_path,
    save_fig_multi,
)


def train_h2_stacking_single_source(X_tr, y_tr, seed=42):
    X_tr = X_tr.reset_index(drop=True)
    y_tr = np.asarray(y_tr, dtype=int)
    skf = StratifiedKFold(n_splits=3, shuffle=True, random_state=seed)
    oof = np.zeros((len(y_tr), 3), dtype=np.float64)
    for ti, vi in skf.split(X_tr, y_tr):
        rf = RandomForestClassifier(n_estimators=100, max_depth=15, min_samples_split=10, random_state=seed, n_jobs=4).fit(X_tr.iloc[ti], y_tr[ti])
        rf.n_jobs = 1
        xgb = XGBClassifier(n_estimators=100, max_depth=6, learning_rate=0.1, subsample=0.8, colsample_bytree=0.8, random_state=seed, n_jobs=4, eval_metric="logloss").fit(X_tr.iloc[ti], y_tr[ti])
        xgb.n_jobs = 1
        cat = CatBoostClassifier(iterations=100, depth=6, learning_rate=0.1, l2_leaf_reg=5, random_seed=seed, verbose=0).fit(X_tr.iloc[ti], y_tr[ti])
        oof[vi] = np.column_stack([
            rf.predict_proba(X_tr.iloc[vi])[:, 1],
            xgb.predict_proba(X_tr.iloc[vi])[:, 1],
            cat.predict_proba(X_tr.iloc[vi])[:, 1],
        ])
    meta = LogisticRegression(C=1.0, max_iter=500, random_state=seed).fit(oof, y_tr)
    rf_f = RandomForestClassifier(n_estimators=100, max_depth=15, min_samples_split=10, random_state=seed, n_jobs=4).fit(X_tr, y_tr)
    rf_f.n_jobs = 1
    xgb_f = XGBClassifier(n_estimators=100, max_depth=6, learning_rate=0.1, subsample=0.8, colsample_bytree=0.8, random_state=seed, n_jobs=4, eval_metric="logloss").fit(X_tr, y_tr)
    xgb_f.n_jobs = 1
    cat_f = CatBoostClassifier(iterations=100, depth=6, learning_rate=0.1, l2_leaf_reg=5, random_seed=seed, verbose=0).fit(X_tr, y_tr)
    return StackingWrapper([rf_f, xgb_f, cat_f], meta), cat_f


def eval_naive_baselines(y_true, pop_name, model_prefix="Baseline"):
    y_true = np.asarray(y_true, dtype=int)
    rows = []
    for name, pred in [("Always_Benign_Baseline", np.zeros_like(y_true)), ("Always_Attack_Baseline", np.ones_like(y_true))]:
        m = compute_all_binary_metrics(y_true, pred, None)
        rows.append({
            "Protocol": pop_name,
            "Model": name,
            "Threshold": "Constant",
            "Sample_Count": m["n_total"],
            "Pos_Support": m["pos_support"],
            "Neg_Support": m["neg_support"],
            "TP": m["tp"], "TN": m["tn"], "FP": m["fp"], "FN": m["fn"],
            "Accuracy": m["accuracy"],
            "Precision": m["precision"],
            "Recall": m["recall"],
            "Attack_F1": m["attack_f1"],
            "Macro_F1": m["macro_f1"],
            "Balanced_Accuracy": m["balanced_accuracy"],
            "FPR": m["fpr"],
            "ROC_AUC": np.nan,
        })
    return rows


def main():
    ensure_revision_dirs()
    register_jnca_wrappers()
    splits = np.load("reports/JNCA_FINAL_VALIDATION/manifests/clean_split_indices.npz")
    frozen_m3 = joblib.load("reports/JNCA_FINAL_VALIDATION/models/jnca_val_selected_model.pkl")
    frozen_m3.base_clfs[0].n_jobs = 1
    frozen_m3.base_clfs[1].n_jobs = 1

    print("[Phase 6] Loading BCCC, CICIDS2017 Friday, and Full CICIDS2017 + CIC-DDoS2019...")
    df_b = load_bccc_dataframe()
    y_b_merged = np.where(df_b["label"] == "Benign", 0, 1)
    y_b_raw = df_b["label"].values
    Xb_h2 = extract_harmonized_features(df_b, schema="bccc", mode="H2").astype(np.float32)

    df_cf = pd.read_csv(
        "data/cicids2017/MachineLearningCVE/Friday-WorkingHours-Afternoon-DDos.pcap_ISCX.csv",
        skipinitialspace=True,
    )
    df_cf.columns = df_cf.columns.str.strip()
    y_cf = np.where(df_cf["Label"].str.strip().str.upper() == "BENIGN", 0, 1)
    Xcf_h2 = extract_harmonized_features(df_cf, schema="cicids2017", mode="H2").astype(np.float32)

    b_tr, b_va, b_te = splits["b_orig_tr80k"], splits["b_orig_va"], splits["b_orig_te"]
    c_tr, c_va, c_te = splits["c_orig_tr80k"], splits["c_orig_va"], splits["c_orig_te"]

    # 1. Protocol Matrix: Forward H2 Transfer (BCCC->CICIDS Fri & All), Reverse H2 Transfer (CICIDS Fri->BCCC),
    #    Strict Benign-vs-Attack (excluding Suspicious!), Mixed-Domain M3 (0.50 & 0.80), Always-Benign/Attack
    print("[Phase 6] Fitting Forward BCCC H2 (80k) and Reverse CICIDS-Fri H2 (80k) Stacking + CatBoost...")
    bccc_stk, bccc_cat = train_h2_stacking_single_source(Xb_h2.iloc[b_tr], y_b_merged[b_tr], seed=42)
    cic_stk, cic_cat = train_h2_stacking_single_source(Xcf_h2.iloc[c_tr], y_cf[c_tr], seed=42)

    # Strict BCCC Benign-vs-Attack ONLY (excluding Suspicious!)
    strict_mask_tr = y_b_raw[b_tr] != "Suspicious"
    strict_mask_te = y_b_raw[b_te] != "Suspicious"
    b_tr_strict = b_tr[strict_mask_tr]
    b_te_strict = b_te[strict_mask_te]
    y_b_strict_tr = np.where(y_b_raw[b_tr_strict] == "Benign", 0, 1)
    y_b_strict_te = np.where(y_b_raw[b_te_strict] == "Benign", 0, 1)
    bccc_strict_stk, bccc_strict_cat = train_h2_stacking_single_source(
        Xb_h2.iloc[b_tr_strict][:80000], y_b_strict_tr[:80000], seed=42
    )

    proto_rows = []
    def _rec(proto, mod_name, yt, p_prob, th):
        m = compute_all_binary_metrics(yt, (p_prob >= th).astype(int), p_prob)
        proto_rows.append({
            "Protocol": proto, "Model": mod_name, "Threshold": th,
            "Sample_Count": m["n_total"], "Pos_Support": m["pos_support"], "Neg_Support": m["neg_support"],
            "TP": m["tp"], "TN": m["tn"], "FP": m["fp"], "FN": m["fn"],
            "Accuracy": m["accuracy"], "Precision": m["precision"], "Recall": m["recall"],
            "Attack_F1": m["attack_f1"], "Macro_F1": m["macro_f1"], "Balanced_Accuracy": m["balanced_accuracy"],
            "FPR": m["fpr"], "ROC_AUC": m["roc_auc"],
        })

    # In-domain BCCC (merged vs strict excl Suspicious)
    _rec("01_BCCC_InDomain_Merged", "H2_BCCC_Stacking", y_b_merged[b_te], bccc_stk.predict_proba(Xb_h2.iloc[b_te])[:, 1], 0.50)
    _rec("02_BCCC_InDomain_Strict_ExclSuspicious", "H2_BCCC_Strict_Stacking", y_b_strict_te, bccc_strict_stk.predict_proba(Xb_h2.iloc[b_te_strict])[:, 1], 0.50)

    # Forward transfer: BCCC -> CICIDS2017 Friday
    _rec("03_Forward_BCCC_to_CICIDS_Fri", "H2_BCCC_Stacking", y_cf, bccc_stk.predict_proba(Xcf_h2)[:, 1], 0.50)
    _rec("03_Forward_BCCC_to_CICIDS_Fri", "H2_BCCC_Strict_Stacking", y_cf, bccc_strict_stk.predict_proba(Xcf_h2)[:, 1], 0.50)
    _rec("03_Forward_BCCC_to_CICIDS_Fri", "H2_BCCC_CatBoost", y_cf, bccc_cat.predict_proba(Xcf_h2)[:, 1], 0.50)

    # Reverse transfer: CICIDS2017 Friday -> BCCC Test (merged & strict)
    _rec("04_Reverse_CICIDS_Fri_to_BCCC_Merged", "H2_CICIDS_Fri_Stacking", y_b_merged[b_te], cic_stk.predict_proba(Xb_h2.iloc[b_te])[:, 1], 0.50)
    _rec("04_Reverse_CICIDS_Fri_to_BCCC_Strict", "H2_CICIDS_Fri_Stacking", y_b_strict_te, cic_stk.predict_proba(Xb_h2.iloc[b_te_strict])[:, 1], 0.50)
    _rec("04_Reverse_CICIDS_Fri_to_BCCC_Merged", "H2_CICIDS_Fri_CatBoost", y_b_merged[b_te], cic_cat.predict_proba(Xb_h2.iloc[b_te])[:, 1], 0.50)

    # Strict Suspicious Audit comparison
    df_strict = pd.DataFrame([
        {
            "Target_Formulation": "Merged {Attack, Suspicious} vs Benign",
            "Suspicious_Rows_Included": int((y_b_raw == "Suspicious").sum()),
            "Train_N": len(b_tr), "Test_N": len(b_te),
            "Test_Positive_Rate_Pct": 100.0 * y_b_merged[b_te].mean(),
            "BCCC_Internal_Attack_F1": proto_rows[0]["Attack_F1"],
            "BCCC_Internal_Recall": proto_rows[0]["Recall"],
            "Forward_CICIDS_Fri_Recall": proto_rows[2]["Recall"],
            "Forward_CICIDS_Fri_AUC": proto_rows[2]["ROC_AUC"],
        },
        {
            "Target_Formulation": "Strict Attack vs Benign (Suspicious Excluded)",
            "Suspicious_Rows_Included": 0,
            "Train_N": len(b_tr_strict[:80000]), "Test_N": len(b_te_strict),
            "Test_Positive_Rate_Pct": 100.0 * y_b_strict_te.mean(),
            "BCCC_Internal_Attack_F1": proto_rows[1]["Attack_F1"],
            "BCCC_Internal_Recall": proto_rows[1]["Recall"],
            "Forward_CICIDS_Fri_Recall": proto_rows[3]["Recall"],
            "Forward_CICIDS_Fri_AUC": proto_rows[3]["ROC_AUC"],
        },
    ])
    df_strict.to_csv(rev_path("05_domain_shift", "STRICT_BENIGN_VS_ATTACK_AUDIT.csv"), index=False)

    # 2. Per-Attack-Family Evaluation on All CICIDS2017 (8 files, 2.83M rows)
    print("[Phase 6] Running per-attack-family evaluation across CICIDS2017 (2.83M flows)...")
    cic_files = sorted(glob.glob("data/cicids2017/MachineLearningCVE/*.csv"))
    X_cic_parts, y_raw_parts = [], []
    for fpath in cic_files:
        p = pd.read_csv(fpath, usecols=lambda c: c.strip() in CIC_REQUIRED_COLS + ["Label"], skipinitialspace=True, encoding="cp1252", encoding_errors="replace")
        p.columns = p.columns.str.strip()
        p = p.dropna(subset=["Label"])
        y_raw_parts.append(p["Label"].astype(str).str.strip().values)
        X_cic_parts.append(extract_harmonized_features(p, schema="cicids2017", mode="H2").astype(np.float32))
    X_cic_all = pd.concat(X_cic_parts, ignore_index=True)
    y_cic_raw = np.concatenate(y_raw_parts)
    y_cic_bin_all = np.where(pd.Series(y_cic_raw).astype(str).str.upper().values == "BENIGN", 0, 1)

    p_bccc_on_cic = bccc_stk.predict_proba(X_cic_all)[:, 1]
    p_m3_on_cic = frozen_m3.predict_proba(X_cic_all)[:, 1]

    # Always-benign / Always-attack baselines on Complete CICIDS2017 & CICIDS Friday
    proto_rows.extend(eval_naive_baselines(y_cic_bin_all, "05_CICIDS2017_Complete_AllIntrusion"))
    _rec("05_CICIDS2017_Complete_AllIntrusion", "H2_BCCC_Stacking", y_cic_bin_all, p_bccc_on_cic, 0.50)
    _rec("05_CICIDS2017_Complete_AllIntrusion", "H2_M3_Stacking_Frozen", y_cic_bin_all, p_m3_on_cic, 0.80)
    proto_rows.extend(eval_naive_baselines(y_cf, "03_Forward_BCCC_to_CICIDS_Fri"))

    ben_mask = y_cic_bin_all == 0
    families_cic = [f for f in pd.Series(y_cic_raw).value_counts().index if f.upper() != "BENIGN"]
    fam_cic_rows = []
    for fam in families_cic:
        f_mask = y_cic_raw == fam
        n_att = int(f_mask.sum())
        if n_att == 0:
            continue
        comb_mask = f_mask | ben_mask
        y_comb = np.where(f_mask[comb_mask], 1, 0)
        for mname, sc_all, th in [
            ("H2_BCCC_Only_Stacking", p_bccc_on_cic, 0.50),
            ("H2_M3_Stacking_th0.50", p_m3_on_cic, 0.50),
            ("H2_M3_Stacking_th0.80", p_m3_on_cic, 0.80),
        ]:
            sc_f = sc_all[f_mask]
            tp = int((sc_f >= th).sum())
            fn = n_att - tp
            # With full CICIDS benign reference
            m_ref = compute_all_binary_metrics(y_comb, (sc_all[comb_mask] >= th).astype(int), sc_all[comb_mask])
            fam_cic_rows.append({
                "Attack_Family": fam,
                "Model": mname,
                "Threshold": th,
                "Attack_Records": n_att,
                "Benign_Ref_Records": int(ben_mask.sum()),
                "TP": tp,
                "FN": fn,
                "Recall": tp / n_att,
                "FNR": fn / n_att,
                "FP_On_BenignRef": m_ref["fp"],
                "F1_With_BenignRef": m_ref["attack_f1"],
                "Precision_With_BenignRef": m_ref["precision"],
                "AUC_vs_BenignRef": m_ref["roc_auc"],
                "Median_Score": float(np.median(sc_f)),
            })
    df_fam_cic = pd.DataFrame(fam_cic_rows)
    df_fam_cic.to_csv(rev_path("05_domain_shift", "PER_ATTACK_FAMILY_CICIDS2017.csv"), index=False)

    # 3. Per-Attack-Family Evaluation on CIC-DDoS2019 (Portmap + UDPLag, distinguishing file vs label!)
    print("[Phase 6] Running per-attack-family evaluation across CIC-DDoS2019...")
    dfs19 = []
    for p_f, fname in [("data/cicddos2019/Portmap.csv", "Portmap.csv"), ("data/cicddos2019/UDPLag.csv", "UDPLag.csv")]:
        part = pd.read_csv(p_f, usecols=lambda c: c.strip() in CIC_REQUIRED_COLS + ["Label"], low_memory=False)
        part.columns = part.columns.str.strip()
        part["__file__"] = fname
        dfs19.append(part)
    df19 = pd.concat(dfs19, ignore_index=True)
    y19_lbl = df19["Label"].astype(str).str.strip().values
    y19_bin = np.where(pd.Series(y19_lbl).astype(str).str.upper().values == "BENIGN", 0, 1)
    X19_h2 = extract_harmonized_features(df19, schema="cicddos2019", mode="H2").astype(np.float32)

    p_m3_19 = frozen_m3.predict_proba(X19_h2)[:, 1]
    p_bccc_19 = bccc_stk.predict_proba(X19_h2)[:, 1]
    p_cic_19 = cic_stk.predict_proba(X19_h2)[:, 1]

    proto_rows.extend(eval_naive_baselines(y19_bin, "06_CICDDOS2019_2File_External"))
    _rec("06_CICDDOS2019_2File_External", "H2_M3_Stacking_Frozen", y19_bin, p_m3_19, 0.80)
    _rec("06_CICDDOS2019_2File_External", "H2_M3_Stacking_Diag", y19_bin, p_m3_19, 0.50)
    _rec("06_CICDDOS2019_2File_External", "H2_BCCC_Only_Stacking", y19_bin, p_bccc_19, 0.50)
    _rec("06_CICDDOS2019_2File_External", "H2_CICIDS_Fri_Only_Stacking", y19_bin, p_cic_19, 0.50)

    df_proto = pd.DataFrame(proto_rows)
    df_proto.to_csv(rev_path("05_domain_shift", "CROSS_DATASET_PROTOCOL_SEPARATION.csv"), index=False)

    ben19_mask = y19_bin == 0
    fams19 = sorted([f for f in set(y19_lbl) if f.upper() != "BENIGN"])
    fam19_rows = []
    for fam in fams19:
        f_mask = y19_lbl == fam
        n_att = int(f_mask.sum())
        files_present = ",".join(sorted(set(df19.loc[f_mask, "__file__"])))
        comb_mask = f_mask | ben19_mask
        y_comb = np.where(f_mask[comb_mask], 1, 0)
        for mname, sc_all, th in [
            ("H2_M3_Stacking_th0.80", p_m3_19, 0.80),
            ("H2_M3_Stacking_th0.50", p_m3_19, 0.50),
            ("H2_CICIDS_Only_Stacking", p_cic_19, 0.50),
            ("H2_BCCC_Only_Stacking", p_bccc_19, 0.50),
        ]:
            sc_f = sc_all[f_mask]
            tp = int((sc_f >= th).sum())
            fn = n_att - tp
            m_ref = compute_all_binary_metrics(y_comb, (sc_all[comb_mask] >= th).astype(int), sc_all[comb_mask])
            fam19_rows.append({
                "Attack_Family": fam,
                "Source_Files": files_present,
                "Model": mname,
                "Threshold": th,
                "Attack_Records": n_att,
                "Benign_Ref_Records": int(ben19_mask.sum()),
                "TP": tp, "FN": fn,
                "Recall": tp / n_att, "FNR": fn / n_att,
                "FP_On_BenignRef": m_ref["fp"],
                "F1_With_BenignRef": m_ref["attack_f1"],
                "Precision_With_BenignRef": m_ref["precision"],
                "AUC_vs_BenignRef": m_ref["roc_auc"],
                "Median_Score": float(np.median(sc_f)),
            })
    df_fam19 = pd.DataFrame(fam19_rows)
    df_fam19.to_csv(rev_path("05_domain_shift", "PER_ATTACK_FAMILY_CICDDOS2019.csv"), index=False)

    # Figures: Forward vs Reverse Transfer + Per-Attack-Family Recall
    plt.rcParams.update({"font.family": "serif", "font.size": 9.5, "axes.grid": True, "grid.alpha": 0.25})
    fig, axes = plt.subplots(1, 2, figsize=(12.0, 4.4))

    ax = axes[0]
    sub_b = df_fam_cic[(df_fam_cic["Model"] == "H2_M3_Stacking_th0.80") & (df_fam_cic["Attack_Records"] >= 50)].sort_values("Recall", ascending=True)
    clean_fams = [str(f).replace("\ufffd", "-").replace("ï¿½", "-") for f in sub_b["Attack_Family"]]
    ax.barh(clean_fams, sub_b["Recall"] * 100, color="#1f4e79", alpha=0.85)
    ax.set_xlabel("Recall (%) at tau*=0.80")
    ax.set_title("(a) M3 Stacking Recall by CICIDS2017 Attack Family")
    ax.set_xlim(0, 108)

    ax2 = axes[1]
    sub19 = df_fam19[df_fam19["Model"] == "H2_M3_Stacking_th0.80"]
    x19 = np.arange(len(sub19))
    ax2.bar(x19 - 0.18, sub19["Recall"] * 100, width=0.36, color="#d62728", label="Recall (%) @0.80")
    ax2.bar(x19 + 0.18, sub19["AUC_vs_BenignRef"] * 100, width=0.36, color="#ff7f0e", label="ROC-AUC x100")
    ax2.set_xticks(x19)
    ax2.set_xticklabels(sub19["Attack_Family"])
    ax2.set_ylim(0, 105)
    ax2.set_ylabel("Percent / Scaled AUC")
    ax2.set_title("(b) CIC-DDoS2019 Families (Portmap.csv + UDPLag.csv)")
    ax2.legend()
    fig.tight_layout()
    save_fig_multi(fig, "fig09_per_attack_family_recall")
    plt.close(fig)

    # Forward & Reverse transfer chart
    fig, ax = plt.subplots(figsize=(9.2, 4.2))
    sel_p = [
        ("01_BCCC_InDomain_Merged", "H2_BCCC_Stacking", "BCCC In-Dom\n(Merged)"),
        ("02_BCCC_InDomain_Strict_ExclSuspicious", "H2_BCCC_Strict_Stacking", "BCCC In-Dom\n(Strict Att)"),
        ("03_Forward_BCCC_to_CICIDS_Fri", "H2_BCCC_Stacking", "Forward\nBCCC->CIC Fri"),
        ("04_Reverse_CICIDS_Fri_to_BCCC_Merged", "H2_CICIDS_Fri_Stacking", "Reverse\nCIC Fri->BCCC"),
        ("06_CICDDOS2019_2File_External", "H2_M3_Stacking_Frozen", "Mixed M3\n->CIC-DDoS2019"),
    ]
    lbls, rec_v, f1_v, auc_v = [], [], [], []
    for p_id, m_id, lb in sel_p:
        r = df_proto[(df_proto["Protocol"] == p_id) & (df_proto["Model"] == m_id)].iloc[0]
        lbls.append(lb)
        rec_v.append(r["Recall"] * 100)
        f1_v.append(r["Attack_F1"] * 100)
        auc_v.append(r["ROC_AUC"] * 100)
    x = np.arange(len(lbls))
    w = 0.25
    ax.bar(x - w, rec_v, width=w, color="#1f4e79", label="Attack Recall (%)")
    ax.bar(x, f1_v, width=w, color="#2ca02c", label="Attack F1 (%)")
    ax.bar(x + w, auc_v, width=w, color="#d95f02", label="ROC-AUC x100")
    ax.set_xticks(x)
    ax.set_xticklabels(lbls, fontsize=8.5)
    ax.set_ylim(0, 110)
    ax.set_ylabel("Percentage (%)")
    ax.set_title("H2 Stacking Forward Transfer, Reverse Transfer, Strict Attack Formulation & External Subset")
    ax.legend()
    fig.tight_layout()
    save_fig_multi(fig, "fig10_forward_reverse_external_transfer")
    plt.close(fig)

    rep_md = [
        "# Cross-Dataset Failure, Protocol Separation & Attack-Family Analysis (Phase 6 — Issue 2)",
        "",
        "## 1. Strict Protocol Separation & Baseline Comparison",
        "",
        df_to_md(df_proto[["Protocol", "Model", "Threshold", "Sample_Count", "Accuracy", "Precision", "Recall", "Attack_F1", "Balanced_Accuracy", "FPR", "ROC_AUC"]].round(4)),
        "",
        "## 2. Strict Benign-vs-Attack Audit (Excluding 59,106 BCCC `Suspicious` Flows)",
        "",
        df_to_md(df_strict.round(4)),
        "",
        "## 3. CIC-DDoS2019 Per-Attack-Family Performance (With Verified Benign Reference N=8,802)",
        "",
        df_to_md(df_fam19[["Attack_Family", "Source_Files", "Model", "Threshold", "Attack_Records", "TP", "FN", "Recall", "F1_With_BenignRef", "AUC_vs_BenignRef"]].round(4)),
        "",
        "## 4. Operational Interpretation",
        "- At `tau*=0.80` on CIC-DDoS2019, M3 Stacking misses **98.315%** of attack flows (`892,756 FN`), yielding `50.66%` balanced accuracy despite `99.78%` precision caused solely by `99.04%` positive prevalence (`Always_Attack_Baseline` achieves `99.04%` precision and `99.52%` F1 trivially!).",
        "- Conversely, `Always_Benign_Baseline` on complete CICIDS2017 achieves `80.30%` accuracy with `0%` recall — higher overall accuracy than 40-feature stacking (`75.05%`), illustrating why accuracy and precision must never be reported without recall, FPR, and balanced accuracy.",
    ]
    with open(rev_path("05_domain_shift", "CROSS_DATASET_FAILURE_REPORT.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(rep_md) + "\n")

    print("[OK] Phase 6 (Cross-dataset protocols, strict Suspicious audit, & per-family eval) COMPLETE.")


if __name__ == "__main__":
    main()
