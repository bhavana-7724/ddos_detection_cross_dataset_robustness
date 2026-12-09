"""
Issue 4 & Issue 6 Deep Forensic Diagnostics:
- Issue 4:
  * Exact feature-recurrence pipeline stage & rounding reconciliation (77,887/105,117 = 74.0955% -> 74.10%).
  * Deep investigation of S1_BCCC_FeatDisjoint (Full vs Match80k: AUC=0.9924, 0%@0.50, 99.71%@0.20 vs Full Stacking 0%).
  * Deep investigation of S3_BCCC_Chrono_Full (forward-time OOF class prior shift -> meta-LR intercept -> 100% FPR at 0.50).
- Issue 6:
  * Raw CIC-DDoS2019 Fwd Header Length anomaly audit (min value, int32 overflow pattern, per-family breakdown).
  * Preprocessing sensitivity analysis: clip(>=0) vs NaN+train-median-impute vs drop-negative on frozen M3_Stacking.
"""

import json
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold, train_test_split
from xgboost import XGBClassifier

from src.jnca_validation.features import BCCC_REQUIRED_COLS, CIC_REQUIRED_COLS, extract_harmonized_features
from src.jnca_revision.utils import (
    compute_all_binary_metrics,
    df_to_md,
    harmonic_f1,
    load_bccc_dataframe,
    register_jnca_wrappers,
    row_hashes,
)

OUT4 = Path("reports/JNCA_FINAL_REVIEWER_CLOSURE/04_DATA_DEPENDENCE")
OUT6 = Path("reports/JNCA_FINAL_REVIEWER_CLOSURE/06_FEATURE_HARMONISATION")
OUT4.mkdir(parents=True, exist_ok=True)
OUT6.mkdir(parents=True, exist_ok=True)


def run_issue4_s1_s3_forensics():
    print("[Issue 4] Running S1_BCCC_FeatDisjoint & S3_BCCC_Chrono_Full deep forensics...", flush=True)
    df_b = load_bccc_dataframe(extra_cols=["timestamp"])
    y_b = np.where(df_b["label"] == "Benign", 0, 1)
    Xb_h2 = extract_harmonized_features(df_b, schema="bccc", mode="H2").astype(np.float32)

    # 1. Exact recurrence stage verification on S0_Full (70/15/15) & S0_Match80k
    sp = np.load("reports/JNCA_FINAL_VALIDATION/manifests/clean_split_indices.npz")
    h_all = row_hashes(Xb_h2)
    b_idx = np.arange(len(df_b))
    s0_tr, s0_tmp = train_test_split(b_idx, test_size=0.30, stratify=y_b, random_state=42)
    _, s0_te = train_test_split(s0_tmp, test_size=0.50, stratify=y_b[s0_tmp], random_state=42)
    n_match_full = int(pd.Series(h_all[s0_te]).isin(set(h_all[s0_tr])).sum())
    n_match_80k = int(pd.Series(h_all[sp["b_orig_te"]]).isin(set(h_all[sp["b_orig_tr80k"]])).sum())
    print(f"  Exact post-H2 S0_Full Test match: {n_match_full}/{len(s0_te)} = {100.0*n_match_full/len(s0_te):.6f}% (trunc 74.09%, round 74.10%)")
    print(f"  Exact post-H2 S0_Match80k Test match: {n_match_80k}/{len(sp['b_orig_te'])} = {100.0*n_match_80k/len(sp['b_orig_te']):.6f}%")

    # 2. Rebuild S1_BCCC_FeatDisjoint bit-for-bit identical to phase4_5_dependence_and_splits.py
    sgkf_outer = StratifiedGroupKFold(n_splits=5)
    outer_folds = list(sgkf_outer.split(Xb_h2, y_b, groups=h_all))
    prev_s = pd.read_csv("reports/JNCA_REVISION/04_split_analysis/STACKING_STRICT_SPLIT_RESULTS.csv")
    s1_prev = prev_s[prev_s["Protocol_ID"].isin(["S1_BCCC_FeatDisjoint_Full", "S1_BCCC_FeatDisjoint_Match80k"])]
    print("  Historical S1 sample counts:\n" + s1_prev[["Protocol_ID", "Model", "Threshold_Mode", "Threshold", "pos_support", "neg_support", "tp", "fp", "attack_f1", "roc_auc"]].head(8).to_string(index=False))

    records = []
    te_idx = outer_folds[0][1]
    va_idx = outer_folds[1][1]
    tr_idx = np.concatenate([outer_folds[2][1], outer_folds[3][1], outer_folds[4][1]])
    assert len(set(h_all[tr_idx]) & set(h_all[va_idx])) == 0
    assert len(set(h_all[va_idx]) & set(h_all[te_idx])) == 0
    assert len(set(h_all[tr_idx]) & set(h_all[te_idx])) == 0

    for label_s1, use_tr, use_va in [
        ("S1_Full", tr_idx, va_idx),
        ("S1_Match80k", np.random.RandomState(42).choice(tr_idx, size=min(80000, len(tr_idx)), replace=False), va_idx),
    ]:
        Xtr, ytr, gtr = Xb_h2.iloc[use_tr].reset_index(drop=True), y_b[use_tr], h_all[use_tr]
        Xva, yva = Xb_h2.iloc[use_va].reset_index(drop=True), y_b[use_va]
        Xte, yte = Xb_h2.iloc[te_idx].reset_index(drop=True), y_b[te_idx]

        # Inner 3-fold StratifiedGroupKFold
        inner = StratifiedGroupKFold(n_splits=3)
        oof_z, oof_y = [], []
        fold_prevs = []
        for fi, (ti, vi) in enumerate(inner.split(Xtr, ytr, groups=gtr), 1):
            assert len(set(gtr[ti]) & set(gtr[vi])) == 0
            fold_prevs.append(f"f{fi}:tr={ytr[ti].mean():.3f}/va={ytr[vi].mean():.3f}(n={len(ti)}/{len(vi)})")
            rf = RandomForestClassifier(n_estimators=100, max_depth=15, min_samples_split=10, random_state=42, n_jobs=4).fit(Xtr.iloc[ti], ytr[ti]); rf.n_jobs = 1
            xgb = XGBClassifier(n_estimators=100, max_depth=6, learning_rate=0.1, subsample=0.8, colsample_bytree=0.8, random_state=42, n_jobs=4, eval_metric="logloss").fit(Xtr.iloc[ti], ytr[ti]); xgb.n_jobs = 1
            cat = CatBoostClassifier(iterations=100, depth=6, learning_rate=0.1, l2_leaf_reg=5, random_seed=42, verbose=0).fit(Xtr.iloc[ti], ytr[ti])
            oof_z.append(np.column_stack([rf.predict_proba(Xtr.iloc[vi])[:, 1], xgb.predict_proba(Xtr.iloc[vi])[:, 1], cat.predict_proba(Xtr.iloc[vi])[:, 1]]))
            oof_y.append(ytr[vi])
        oof_Z = np.vstack(oof_z)
        oof_Y = np.concatenate(oof_y)
        meta = LogisticRegression(C=1.0, max_iter=500, random_state=42).fit(oof_Z, oof_Y)

        rf_f = RandomForestClassifier(n_estimators=100, max_depth=15, min_samples_split=10, random_state=42, n_jobs=4).fit(Xtr, ytr); rf_f.n_jobs = 1
        xgb_f = XGBClassifier(n_estimators=100, max_depth=6, learning_rate=0.1, subsample=0.8, colsample_bytree=0.8, random_state=42, n_jobs=4, eval_metric="logloss").fit(Xtr, ytr); xgb_f.n_jobs = 1
        cat_f = CatBoostClassifier(iterations=100, depth=6, learning_rate=0.1, l2_leaf_reg=5, random_seed=42, verbose=0).fit(Xtr, ytr)

        for target_name, Xe, ye in [("Val", Xva, yva), ("Test", Xte, yte)]:
            pr_rf = rf_f.predict_proba(Xe)[:, 1]
            pr_xgb = xgb_f.predict_proba(Xe)[:, 1]
            pr_cat = cat_f.predict_proba(Xe)[:, 1]
            Z_e = np.column_stack([pr_rf, pr_xgb, pr_cat])
            pr_stk = meta.predict_proba(Z_e)[:, 1]
            for mname, probs in [("CatBoost", pr_cat), ("Stacking", pr_stk), ("RF", pr_rf), ("XGB", pr_xgb)]:
                pos_p = probs[ye == 1]
                neg_p = probs[ye == 0]
                m50 = compute_all_binary_metrics(ye, (probs >= 0.50).astype(int), probs)
                m20 = compute_all_binary_metrics(ye, (probs >= 0.20).astype(int), probs)
                records.append({
                    "Scenario": label_s1,
                    "Eval_Split": target_name,
                    "Model": mname,
                    "N": len(ye),
                    "Pos_Prev": float(ye.mean()),
                    "Train_Pos_Prev": float(ytr.mean()),
                    "OOF_Pos_Prev": float(oof_Y.mean()),
                    "Meta_Coef_RF_XGB_CAT": json.dumps([round(float(x), 4) for x in meta.coef_[0]]),
                    "Meta_Intercept": round(float(meta.intercept_[0]), 4),
                    "Inner_Folds": "; ".join(fold_prevs),
                    "Pos_Score_P10_P50_P90_Max": f"{np.percentile(pos_p,10):.4f}/{np.median(pos_p):.4f}/{np.percentile(pos_p,90):.4f}/{np.max(pos_p):.4f}",
                    "Neg_Score_P10_P50_P90_Max": f"{np.percentile(neg_p,10):.4f}/{np.median(neg_p):.4f}/{np.percentile(neg_p,90):.4f}/{np.max(neg_p):.4f}",
                    "ROC_AUC": m50["roc_auc"],
                    "F1_at_0.50": m50["attack_f1"],
                    "F1_at_0.20": m20["attack_f1"],
                    "Rec_at_0.20": m20["recall"],
                    "FPR_at_0.20": m20["fpr"],
                })

    # 3. Also audit S3_BCCC_Chrono_Full expanding-window OOF class prevalence
    print("[Issue 4] Auditing S3_BCCC_Chrono_Full expanding-window forward-time OOF...", flush=True)
    ts = pd.to_datetime(df_b["timestamp"], errors="coerce").fillna(pd.Timestamp("1970-01-01"))
    ord_idx = np.argsort(ts.to_numpy(dtype="datetime64[ns]"), kind="mergesort")
    n_tot = len(ord_idx)
    tr_c, va_c, te_c = ord_idx[:int(0.70 * n_tot)], ord_idx[int(0.70 * n_tot):int(0.85 * n_tot)], ord_idx[int(0.85 * n_tot):]
    Xtr_c, ytr_c = Xb_h2.iloc[tr_c].reset_index(drop=True), y_b[tr_c]
    Xte_c, yte_c = Xb_h2.iloc[te_c].reset_index(drop=True), y_b[te_c]
    pos_pos = np.where(ytr_c == 1)[0]
    min_start = max(int(pos_pos[min(500, len(pos_pos) // 4)]), int(0.45 * len(ytr_c)))
    min_start = min(min_start, int(0.70 * len(ytr_c)))
    rem = len(ytr_c) - min_start
    cuts = [min_start, min_start + rem // 3, min_start + 2 * (rem // 3), len(ytr_c)]
    c_folds = [(np.arange(0, cuts[k]), np.arange(cuts[k], cuts[k + 1])) for k in range(3)]
    c_folds = [(ti, vi) for ti, vi in c_folds if len(np.unique(ytr_c[ti])) == 2 and len(vi) > 0]
    oof_zc, oof_yc, cf_desc = [], [], []
    for fi, (ti, vi) in enumerate(c_folds, 1):
        cf_desc.append(f"f{fi}:tr={ytr_c[ti].mean():.3f}/va={ytr_c[vi].mean():.3f}(n={len(ti)}/{len(vi)})")
        rf = RandomForestClassifier(n_estimators=100, max_depth=15, min_samples_split=10, random_state=42, n_jobs=4).fit(Xtr_c.iloc[ti], ytr_c[ti]); rf.n_jobs = 1
        xgb = XGBClassifier(n_estimators=100, max_depth=6, learning_rate=0.1, subsample=0.8, colsample_bytree=0.8, random_state=42, n_jobs=4, eval_metric="logloss").fit(Xtr_c.iloc[ti], ytr_c[ti]); xgb.n_jobs = 1
        cat = CatBoostClassifier(iterations=100, depth=6, learning_rate=0.1, l2_leaf_reg=5, random_seed=42, verbose=0).fit(Xtr_c.iloc[ti], ytr_c[ti])
        oof_zc.append(np.column_stack([rf.predict_proba(Xtr_c.iloc[vi])[:, 1], xgb.predict_proba(Xtr_c.iloc[vi])[:, 1], cat.predict_proba(Xtr_c.iloc[vi])[:, 1]]))
        oof_yc.append(ytr_c[vi])
    oof_ZC = np.vstack(oof_zc)
    oof_YC = np.concatenate(oof_yc)
    meta_c = LogisticRegression(C=1.0, max_iter=500, random_state=42).fit(oof_ZC, oof_YC)
    rf_cf = RandomForestClassifier(n_estimators=100, max_depth=15, min_samples_split=10, random_state=42, n_jobs=4).fit(Xtr_c, ytr_c); rf_cf.n_jobs = 1
    xgb_cf = XGBClassifier(n_estimators=100, max_depth=6, learning_rate=0.1, subsample=0.8, colsample_bytree=0.8, random_state=42, n_jobs=4, eval_metric="logloss").fit(Xtr_c, ytr_c); xgb_cf.n_jobs = 1
    cat_cf = CatBoostClassifier(iterations=100, depth=6, learning_rate=0.1, l2_leaf_reg=5, random_seed=42, verbose=0).fit(Xtr_c, ytr_c)
    pr_stk_c = meta_c.predict_proba(np.column_stack([rf_cf.predict_proba(Xte_c)[:, 1], xgb_cf.predict_proba(Xte_c)[:, 1], cat_cf.predict_proba(Xte_c)[:, 1]]))[:, 1]
    pr_cat_c = cat_cf.predict_proba(Xte_c)[:, 1]
    for mname, probs in [("CatBoost", pr_cat_c), ("Stacking", pr_stk_c)]:
        m50 = compute_all_binary_metrics(yte_c, (probs >= 0.50).astype(int), probs)
        m75 = compute_all_binary_metrics(yte_c, (probs >= 0.75).astype(int), probs)
        records.append({
            "Scenario": "S3_BCCC_Chrono_Full",
            "Eval_Split": "Test",
            "Model": mname,
            "N": len(yte_c),
            "Pos_Prev": float(yte_c.mean()),
            "Train_Pos_Prev": float(ytr_c.mean()),
            "OOF_Pos_Prev": float(oof_YC.mean()),
            "Meta_Coef_RF_XGB_CAT": json.dumps([round(float(x), 4) for x in meta_c.coef_[0]]),
            "Meta_Intercept": round(float(meta_c.intercept_[0]), 4),
            "Inner_Folds": "; ".join(cf_desc),
            "Pos_Score_P10_P50_P90_Max": f"{np.percentile(probs[yte_c==1],10):.4f}/{np.median(probs[yte_c==1]):.4f}/{np.percentile(probs[yte_c==1],90):.4f}/{np.max(probs[yte_c==1]):.4f}",
            "Neg_Score_P10_P50_P90_Max": f"{np.percentile(probs[yte_c==0],10):.4f}/{np.median(probs[yte_c==0]):.4f}/{np.percentile(probs[yte_c==0],90):.4f}/{np.max(probs[yte_c==0]):.4f}",
            "ROC_AUC": m50["roc_auc"],
            "F1_at_0.50": m50["attack_f1"],
            "F1_at_0.20": m75["attack_f1"],  # stored as val-cal 0.75 note
            "Rec_at_0.20": m75["recall"],
            "FPR_at_0.20": m75["fpr"],
        })

    df_s1s3 = pd.DataFrame(records)
    df_s1s3.to_csv(OUT4 / "S1_S3_DEEP_FORENSICS.csv", index=False)
    print("=== S1 & S3 Deep Forensics ===")
    print(df_to_md(df_s1s3))


def run_issue6_overflow_sensitivity():
    print("[Issue 6] Inspecting raw CIC-DDoS2019 Fwd Header Length negative anomaly & sensitivity...")
    register_jnca_wrappers()
    frozen_m3 = joblib.load("reports/JNCA_FINAL_VALIDATION/models/jnca_val_selected_model.pkl")
    frozen_m3.base_clfs[0].n_jobs = 1
    frozen_m3.base_clfs[1].n_jobs = 1

    # Compute training median for fwd_hdr_per_pkt and fwd_header_ratio strictly on BCCC+CICIDS training rows (no target leakage!)
    sp = np.load("reports/JNCA_FINAL_VALIDATION/manifests/clean_split_indices.npz")
    df_b = load_bccc_dataframe()
    df_c = pd.read_csv(
        "data/cicids2017/MachineLearningCVE/Friday-WorkingHours-Afternoon-DDos.pcap_ISCX.csv",
        skipinitialspace=True,
    )
    df_c.columns = df_c.columns.str.strip()
    Xb_tr = extract_harmonized_features(df_b.iloc[sp["b_orig_tr80k"]], schema="bccc", mode="H2")
    Xc_tr = extract_harmonized_features(df_c.iloc[sp["c_orig_tr80k"]], schema="cicids2017", mode="H2")
    X_tr_m3 = pd.concat([Xb_tr, Xc_tr], ignore_index=True)
    med_fwd_hdr_pkt = float(X_tr_m3["fwd_hdr_per_pkt"].median())
    med_fwd_hdr_ratio = float(X_tr_m3["fwd_header_ratio"].median())
    del df_b, df_c, Xb_tr, Xc_tr, X_tr_m3

    dfs = []
    for p, fname in [("data/cicddos2019/Portmap.csv", "Portmap.csv"), ("data/cicddos2019/UDPLag.csv", "UDPLag.csv")]:
        d = pd.read_csv(p, usecols=lambda c: c.strip() in CIC_REQUIRED_COLS + ["Label"], low_memory=False)
        d.columns = d.columns.str.strip()
        d["Source_File"] = fname
        dfs.append(d)
    df19 = pd.concat(dfs, ignore_index=True)
    del dfs

    raw_fwd_h = pd.to_numeric(df19["Fwd Header Length"], errors="coerce")
    neg_mask = (raw_fwd_h < 0).fillna(False).to_numpy()
    y19 = np.where(df19["Label"].astype(str).str.strip().str.upper() == "BENIGN", 0, 1)

    anomaly_stats = {
        "total_rows": int(len(df19)),
        "neg_fwd_hdr_rows": int(neg_mask.sum()),
        "neg_fwd_hdr_pct": float(neg_mask.mean() * 100.0),
        "raw_dtype": str(df19["Fwd Header Length"].dtype),
        "raw_min": float(raw_fwd_h.min()),
        "raw_neg_median": float(raw_fwd_h[neg_mask].median()),
        "raw_neg_max": float(raw_fwd_h[neg_mask].max()),
        "sample_neg_values": [float(x) for x in raw_fwd_h[neg_mask].head(5).tolist()],
        "neg_by_label": {str(k): int(v) for k, v in df19.loc[neg_mask, "Label"].value_counts().items()},
        "neg_by_file": {str(k): int(v) for k, v in df19.loc[neg_mask, "Source_File"].value_counts().items()},
        "train_median_fwd_hdr_per_pkt": med_fwd_hdr_pkt,
        "train_median_fwd_header_ratio": med_fwd_hdr_ratio,
    }
    import json
    with open(OUT6 / "CICDDOS2019_NEG_HEADER_AUDIT.json", "w", encoding="utf-8") as f:
        json.dump(anomaly_stats, f, indent=2)

    # Sensitivity experiment on M3_Stacking
    X19_clip = extract_harmonized_features(df19, schema="cicddos2019", mode="H2").astype(np.float32)

    # Variant B: treat negative Fwd Header Length derived ratios as train median (no target leakage)
    X19_med = X19_clip.copy()
    X19_med.loc[neg_mask, "fwd_hdr_per_pkt"] = med_fwd_hdr_pkt
    X19_med.loc[neg_mask, "fwd_header_ratio"] = med_fwd_hdr_ratio

    sens_rows = []
    for var_name, Xv, yv in [
        ("Baseline_ClipZero (Current H2)", X19_clip, y19),
        ("Negative_As_TrainMedian (No-Leakage Impute)", X19_med, y19),
        ("Drop_Negative_Header_Rows", X19_clip.loc[~neg_mask], y19[~neg_mask]),
    ]:
        probs = frozen_m3.predict_proba(Xv)[:, 1]
        for tau in [0.50, 0.80]:
            m = compute_all_binary_metrics(yv, (probs >= tau).astype(int), probs)
            sens_rows.append({
                "Variant": var_name,
                "N_Flows": len(yv),
                "Threshold": tau,
                "TP": m["tp"], "FP": m["fp"], "TN": m["tn"], "FN": m["fn"],
                "Recall": m["recall"],
                "FPR": m["fpr"],
                "Balanced_Accuracy": m["balanced_accuracy"],
                "Attack_F1": m["attack_f1"],
                "ROC_AUC": m["roc_auc"],
            })

    df_sens = pd.DataFrame(sens_rows)
    df_sens.to_csv(OUT6 / "NEG_HEADER_SENSITIVITY.csv", index=False)
    print("=== CIC-DDoS2019 Negative Fwd Header Length Sensitivity ===")
    print(df_to_md(df_sens))


if __name__ == "__main__":
    run_issue4_s1_s3_forensics()
    run_issue6_overflow_sensitivity()
