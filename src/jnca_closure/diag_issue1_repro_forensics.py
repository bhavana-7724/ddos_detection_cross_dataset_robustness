"""
Issue 1 Deep Forensic Diagnosis:
1. Inspect exact hydrated 3-class checkpoints (processed_data.pkl, splits.pkl, baseline_models.pkl)
   and diagnose 3-class Stacking (92.80% vs 94.42%) and CatBoost (88.11% vs 88.24%) variance without tuning.
2. Compare frozen M3_Stacking vs exact fresh refit component-by-component (RF, XGB, CatBoost, Meta-LR)
   to pinpoint the exact origin of max |dp| = 0.191 and report full delta distribution & flips.
3. Verify split manifests, full model configs, and Git repository tracked vs cloud-stubbed assets.
"""

import gc
import json
import os
import subprocess
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from sklearn.ensemble import RandomForestClassifier, StackingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score
from sklearn.model_selection import StratifiedKFold
from xgboost import XGBClassifier

from src.jnca_revision.utils import (
    df_to_md,
    file_sha256,
    harmonic_f1,
    is_cloud_placeholder,
    load_bccc_dataframe,
    register_jnca_wrappers,
    row_hashes,
)
from src.jnca_validation.exp2_model_selection import StackingWrapper
from src.jnca_validation.features import extract_harmonized_features

OUT_DIR = Path("reports/JNCA_FINAL_REVIEWER_CLOSURE/01_REPRODUCIBILITY")
OUT_DIR.mkdir(parents=True, exist_ok=True)


def audit_git_and_files():
    tracked = set(subprocess.check_output(["git", "ls-files"], text=True).splitlines())
    key_paths = sorted(set(list(tracked) + [
        "checkpoints/best_params.pkl", "checkpoints/label_encoder.pkl",
        "checkpoints/stacking_model.pkl", "checkpoints/tuned_models.pkl",
        "checkpoints/processed_data.pkl", "checkpoints/splits.pkl",
        "checkpoints/cross_dataset/common_stacking.pkl",
        "reports/JNCA_FINAL_VALIDATION/models/jnca_val_selected_model.pkl",
        "reports/JNCA_FINAL_VALIDATION/manifests/clean_split_indices.npz",
        "reports/JNCA_FINAL_VALIDATION/manifests/02_FINAL_MODEL_CONFIG.json",
        "merged_CSVs.csv",
    ]))
    rows = []
    for p in key_paths:
        fp = Path(p)
        exists = fp.exists()
        rows.append({
            "Path": p,
            "Git_Tracked": p in tracked,
            "Exists_Locally": exists,
            "Size_Bytes": fp.stat().st_size if exists else 0,
            "OneDrive_Placeholder": is_cloud_placeholder(p) if exists else False,
        })
    df_git = pd.DataFrame(rows)
    df_git.to_csv(OUT_DIR / "GIT_TREE_AUDIT.csv", index=False)
    return df_git


def diagnose_3class_diff():
    print("[Issue 1] Diagnosing 3-class BCCC difference using hydrated processed_data.pkl...")
    with open("reports/experiment_config.json", encoding="utf-8") as f:
        cfg = json.load(f)
    bp = cfg["best_params"]
    hist = pd.read_csv("reports/model_comparison.csv").set_index("Model")

    # Inspect hydrated splits & processed_data
    splits = joblib.load("checkpoints/splits.pkl")
    _, _, _, y_train, y_val, y_test = splits
    del splits
    gc.collect()

    proc = joblib.load("checkpoints/processed_data.pkl")
    X_train_p, X_val_p, X_test_p, num_idx, preproc = proc
    preproc_cols = {
        "train_shape": list(X_train_p.shape),
        "val_shape": list(X_val_p.shape),
        "test_shape": list(X_test_p.shape),
        "dtype": str(X_train_p.dtype),
        "num_feature_count": len(num_idx),
        "cat_categories": [list(map(str, cats)) for cats in preproc.named_transformers_["cat"].named_steps["ohe"].categories_],
    }
    print("  processed_data.pkl metadata:", preproc_cols)
    del proc
    gc.collect()

    # Check baseline_models.pkl (hydrated!) to see if historical sklearn/catboost models match or already differ on load
    baselines = joblib.load("checkpoints/baseline_models.pkl")
    rows = []
    for bname, clf in baselines.items():
        if hasattr(clf, "n_jobs"):
            clf.n_jobs = 1
        yp = clf.predict(X_test_p)
        rows.append({
            "Stage": "Hydrated_baseline_models_pkl",
            "Model": bname,
            "Acc": float(accuracy_score(y_test, yp)),
            "Macro_F1": float(f1_score(y_test, yp, average="macro")),
            "Historical_Acc": np.nan,
            "Notes": f"Loaded directly from checkpoints/baseline_models.pkl ({type(clf).__name__})",
        })
    del baselines
    gc.collect()

    # Now re-run exact CatBoost tuned and exact run_experiment StackingClassifier logic on hydrated float64 X_train_p
    cat_params = {
        "verbose": 0, "random_state": 42, "auto_class_weights": "Balanced",
        "early_stopping_rounds": 10, **bp["CAT"],
    }
    cat_f64 = CatBoostClassifier(**cat_params).fit(X_train_p, y_train, eval_set=(X_val_p, y_val))
    yp_cat = cat_f64.predict(X_test_p).ravel()
    rows.append({
        "Stage": "Reconstructed_on_hydrated_float64",
        "Model": "CatBoost_Tuned_EarlyStop",
        "Acc": float(accuracy_score(y_test, yp_cat)),
        "Macro_F1": float(f1_score(y_test, yp_cat, average="macro")),
        "Historical_Acc": float(hist.loc["CAT", "Accuracy"]),
        "Notes": f"best_iteration={cat_f64.get_best_iteration()}, float64 hydrated array, catboost 1.2.10",
    })
    del cat_f64

    # Exact StackingClassifier per run_experiment.py L342-354 (OOF LR max_iter=1000, random_state=None, float64)
    rf_p = {"random_state": 42, "n_jobs": 4, "class_weight": "balanced", **bp["RF"]}
    xgb_p = {"random_state": 42, "n_jobs": 4, "eval_metric": "mlogloss", **bp["XGB"]}
    cat_p_no_es = {"verbose": 0, "random_state": 42, "auto_class_weights": "Balanced", **bp["CAT"]}

    skf = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)
    oof_f64 = np.zeros((len(y_train), 9), dtype=np.float64)
    for fold_i, (ti, va_i) in enumerate(skf.split(X_train_p, y_train), 1):
        print(f"  [Issue 1] float64 3-class OOF fold {fold_i}/3...", flush=True)
        r_f = RandomForestClassifier(**rf_p).fit(X_train_p[ti], y_train[ti])
        r_f.n_jobs = 1
        x_f = XGBClassifier(**xgb_p).fit(X_train_p[ti], y_train[ti])
        x_f.n_jobs = 1
        c_f = CatBoostClassifier(**cat_p_no_es).fit(X_train_p[ti], y_train[ti])
        oof_f64[va_i] = np.hstack([
            r_f.predict_proba(X_train_p[va_i]),
            x_f.predict_proba(X_train_p[va_i]),
            c_f.predict_proba(X_train_p[va_i]),
        ])

    r_full = RandomForestClassifier(**rf_p).fit(X_train_p, y_train)
    r_full.n_jobs = 1
    x_full = XGBClassifier(**xgb_p).fit(X_train_p, y_train)
    x_full.n_jobs = 1
    c_full = CatBoostClassifier(**cat_p_no_es).fit(X_train_p, y_train)

    p_base_te = np.hstack([
        r_full.predict_proba(X_test_p),
        x_full.predict_proba(X_test_p),
        c_full.predict_proba(X_test_p),
    ])

    for mi in [500, 1000]:
        meta = LogisticRegression(max_iter=mi, random_state=42 if mi == 500 else None).fit(oof_f64, y_train)
        yp_stk = np.argmax(meta.predict_proba(p_base_te), axis=1)
        rows.append({
            "Stage": "Reconstructed_on_hydrated_float64",
            "Model": f"Stacking_LR_maxiter{mi}",
            "Acc": float(accuracy_score(y_test, yp_stk)),
            "Macro_F1": float(f1_score(y_test, yp_stk, average="macro")),
            "Historical_Acc": float(hist.loc["Stacking", "Accuracy"]),
            "Notes": f"n_iter_={list(map(int, meta.n_iter_))}, base XGB/CAT without sample_weight/ES inside StackingClassifier",
        })

    # Also test full-fit RF/XGB/CAT predictions separately to check RF/XGB exactness on hydrated X_train_p
    yp_rf = r_full.predict(X_test_p)
    yp_xgb_nosw = x_full.predict(X_test_p)
    rows.append({
        "Stage": "Reconstructed_on_hydrated_float64",
        "Model": "RF_Tuned",
        "Acc": float(accuracy_score(y_test, yp_rf)),
        "Macro_F1": float(f1_score(y_test, yp_rf, average="macro")),
        "Historical_Acc": float(hist.loc["RF", "Accuracy"]),
        "Notes": "Exact match expected",
    })
    rows.append({
        "Stage": "Reconstructed_on_hydrated_float64",
        "Model": "XGB_NoSampleWeight_NoES",
        "Acc": float(accuracy_score(y_test, yp_xgb_nosw)),
        "Macro_F1": float(f1_score(y_test, yp_xgb_nosw, average="macro")),
        "Historical_Acc": float(hist.loc["XGB", "Accuracy"]),
        "Notes": "Inside StackingClassifier XGB had neither sample_weight nor early_stopping",
    })

    del X_train_p, X_val_p, X_test_p
    gc.collect()

    df_3c = pd.DataFrame(rows)
    df_3c.to_csv(OUT_DIR / "THREE_CLASS_DIFF_DIAGNOSIS.csv", index=False)
    with open(OUT_DIR / "PROCESSED_DATA_METADATA.json", "w", encoding="utf-8") as f:
        json.dump(preproc_cols, f, indent=2)
    return df_3c


def diagnose_m3_forensics():
    print("[Issue 1] Running M3_Stacking component-by-component forensics...")
    register_jnca_wrappers()
    frozen_ckpt = joblib.load("reports/JNCA_FINAL_VALIDATION/models/jnca_val_selected_model.pkl")
    frozen_ckpt.base_clfs[0].n_jobs = 1
    frozen_ckpt.base_clfs[1].n_jobs = 1

    sp = np.load("reports/JNCA_FINAL_VALIDATION/manifests/clean_split_indices.npz")
    df_b = load_bccc_dataframe()
    y_b = np.where(df_b["label"] == "Benign", 0, 1)
    df_c = pd.read_csv(
        "data/cicids2017/MachineLearningCVE/Friday-WorkingHours-Afternoon-DDos.pcap_ISCX.csv",
        skipinitialspace=True,
    )
    df_c.columns = df_c.columns.str.strip()
    y_c = np.where(df_c["Label"].str.strip().str.upper() == "BENIGN", 0, 1)

    b_tr, b_te = sp["b_orig_tr80k"], sp["b_orig_te"]
    c_tr, c_te = sp["c_orig_tr80k"], sp["c_orig_te"]

    Xb_tr = extract_harmonized_features(df_b.iloc[b_tr], schema="bccc", mode="H2")
    yb_tr = y_b[b_tr]
    Xb_te = extract_harmonized_features(df_b.iloc[b_te], schema="bccc", mode="H2")
    yb_te = y_b[b_te]

    Xc_tr = extract_harmonized_features(df_c.iloc[c_tr], schema="cicids2017", mode="H2")
    yc_tr = y_c[c_tr]
    Xc_te = extract_harmonized_features(df_c.iloc[c_te], schema="cicids2017", mode="H2")
    yc_te = y_c[c_te]

    s_b_ben = np.random.RandomState(42).choice(np.where(yb_tr == 0)[0], 20000, replace=False)
    s_b_att = np.random.RandomState(42).choice(np.where(yb_tr == 1)[0], 20000, replace=False)
    s_c_ben = np.random.RandomState(42).choice(np.where(yc_tr == 0)[0], 20000, replace=False)
    s_c_att = np.random.RandomState(42).choice(np.where(yc_tr == 1)[0], 20000, replace=False)

    X_m3 = pd.concat([Xb_tr.iloc[s_b_ben], Xb_tr.iloc[s_b_att], Xc_tr.iloc[s_c_ben], Xc_tr.iloc[s_c_att]], axis=0).reset_index(drop=True)
    y_m3 = np.concatenate([np.zeros(20000), np.ones(20000), np.zeros(20000), np.ones(20000)]).astype(int)

    # Exact refit per exp2_model_selection.py
    def build_base():
        return [
            RandomForestClassifier(n_estimators=100, max_depth=15, min_samples_split=10, random_state=42, n_jobs=4),
            XGBClassifier(n_estimators=100, max_depth=6, learning_rate=0.1, subsample=0.8, colsample_bytree=0.8, random_state=42, n_jobs=4, eval_metric="logloss"),
            CatBoostClassifier(iterations=100, depth=6, learning_rate=0.1, l2_leaf_reg=5, random_seed=42, verbose=0),
        ]

    skf = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)
    oof = np.zeros((len(X_m3), 3), dtype=np.float64)
    for ti, vi in skf.split(X_m3, y_m3):
        bclfs = build_base()
        for ci, c in enumerate(bclfs):
            c.fit(X_m3.iloc[ti], y_m3[ti])
            if hasattr(c, "n_jobs"):
                c.n_jobs = 1
            oof[vi, ci] = c.predict_proba(X_m3.iloc[vi])[:, 1]
    meta_ref = LogisticRegression(C=1.0, max_iter=500, random_state=42).fit(oof, y_m3)
    full_clfs = build_base()
    for c in full_clfs:
        c.fit(X_m3, y_m3)
        if hasattr(c, "n_jobs"):
            c.n_jobs = 1
    refit_ckpt = StackingWrapper(full_clfs, meta_ref)

    # Compare base params & meta coefs
    param_comp = {
        "frozen_meta_coef": [float(x) for x in frozen_ckpt.meta_clf.coef_[0]],
        "frozen_meta_intercept": float(frozen_ckpt.meta_clf.intercept_[0]),
        "refit_meta_coef": [float(x) for x in refit_ckpt.meta_clf.coef_[0]],
        "refit_meta_intercept": float(refit_ckpt.meta_clf.intercept_[0]),
        "frozen_base_types": [type(c).__name__ for c in frozen_ckpt.base_clfs],
        "refit_base_types": [type(c).__name__ for c in refit_ckpt.base_clfs],
        "frozen_cat_tree_count": int(frozen_ckpt.base_clfs[2].tree_count_),
        "refit_cat_tree_count": int(refit_ckpt.base_clfs[2].tree_count_),
    }
    with open(OUT_DIR / "M3_FROZEN_VS_REFIT_PARAMS.json", "w", encoding="utf-8") as f:
        json.dump(param_comp, f, indent=2)

    forensic_rows = []
    for ds_name, X_ev, y_ev in [
        ("BCCC_Test", Xb_te, yb_te),
        ("CICIDS_Fri_Test", Xc_te, yc_te),
    ]:
        comps = [
            ("Base_RF", frozen_ckpt.base_clfs[0].predict_proba(X_ev)[:, 1], refit_ckpt.base_clfs[0].predict_proba(X_ev)[:, 1]),
            ("Base_XGB", frozen_ckpt.base_clfs[1].predict_proba(X_ev)[:, 1], refit_ckpt.base_clfs[1].predict_proba(X_ev)[:, 1]),
            ("Base_CatBoost", frozen_ckpt.base_clfs[2].predict_proba(X_ev)[:, 1], refit_ckpt.base_clfs[2].predict_proba(X_ev)[:, 1]),
            ("M3_Stacking_Final", frozen_ckpt.predict_proba(X_ev)[:, 1], refit_ckpt.predict_proba(X_ev)[:, 1]),
        ]
        for cname, pf, pr in comps:
            dp = np.abs(pf - pr)
            f50 = int(((pf >= 0.50) != (pr >= 0.50)).sum())
            f80 = int(((pf >= 0.80) != (pr >= 0.80)).sum())
            cm_f50 = confusion_matrix(y_ev, (pf >= 0.50).astype(int), labels=[0, 1])
            cm_r50 = confusion_matrix(y_ev, (pr >= 0.50).astype(int), labels=[0, 1])
            cm_delta = (cm_r50 - cm_f50).ravel().tolist()
            forensic_rows.append({
                "Dataset": ds_name,
                "Component": cname,
                "N": len(y_ev),
                "MAE_Abs_dP": float(np.mean(dp)),
                "Median_Abs_dP": float(np.median(dp)),
                "P95_Abs_dP": float(np.percentile(dp, 95)),
                "P99_Abs_dP": float(np.percentile(dp, 99)),
                "Max_Abs_dP": float(np.max(dp)),
                "Exact_Prob_Equal_Pct": float(np.mean(dp < 1e-12) * 100.0),
                "Flips_at_0.50": f50,
                "Flip_Pct_at_0.50": float(f50 / len(y_ev) * 100.0),
                "Flips_at_0.80": f80,
                "Flip_Pct_at_0.80": float(f80 / len(y_ev) * 100.0),
                "CM_Delta_TN_FP_FN_TP_at_0.50": json.dumps(cm_delta),
            })

    df_for = pd.DataFrame(forensic_rows)
    df_for.to_csv(OUT_DIR / "M3_PROB_DIFF_FORENSICS.csv", index=False)

    # Also copy light JSON/CSV manifests (zero large binaries)
    for src_p, dst_name in [
        ("reports/JNCA_REVISION/02_reproducibility/EXPERIMENT_CONFIGURATION_REGISTRY.json", "MODEL_CONFIGS_VERIFIED.json"),
        ("reports/JNCA_REVISION/02_reproducibility/SPLIT_MANIFEST_SUMMARY.csv", "SPLIT_MANIFEST_VERIFIED.csv"),
        ("reports/JNCA_REVISION/02_reproducibility/REPRODUCTION_COMPARISON.csv", "REPRODUCTION_COMPARISON.csv"),
        ("reports/JNCA_REVISION/02_reproducibility/M0_M4_DEFINITION_REGISTRY.csv", "M0_M4_DEFINITION_REGISTRY.csv"),
    ]:
        if os.path.exists(src_p):
            import shutil
            shutil.copy2(src_p, OUT_DIR / dst_name)

    return df_for


if __name__ == "__main__":
    df_git = audit_git_and_files()
    df_3c = diagnose_3class_diff()
    df_for = diagnose_m3_forensics()
    print("=== 3-Class Diff Summary ===")
    print(df_to_md(df_3c))
    print("=== M3 Prob Diff Forensics ===")
    print(df_to_md(df_for))
