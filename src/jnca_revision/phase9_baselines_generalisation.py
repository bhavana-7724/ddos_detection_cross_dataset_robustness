"""
Phase 9 (Issue 9 — HIGH/MEDIUM): Fair Contemporary Baselines Comparison
(Logistic Regression, Random Forest, XGBoost, CatBoost, LightGBM, Isolation Forest,
Class-Weighted Boosting, Soft Voting, Stacking), Class Weighting vs Resampling,
and Validation-Only Generalisation Improvement Ablations (G0-G7).

Note: Never selects models or thresholds using CIC-DDoS2019 external labels.
Outputs under reports/JNCA_REVISION/07_model_benchmarks/:
  - BASELINE_COMPARISON.csv
  - CLASS_WEIGHTING_VS_RESAMPLING.csv
  - GENERALISATION_ABLATION.csv
  - COMPUTATIONAL_EFFICIENCY.csv
  - BASELINE_AND_IMPROVEMENT_REPORT.md
Plus figures in reports/JNCA_REVISION/figures/.
"""

import os
import pickle
import time
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from catboost import CatBoostClassifier
from lightgbm import LGBMClassifier
from sklearn.calibration import IsotonicRegression
from sklearn.ensemble import IsolationForest, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.utils.class_weight import compute_sample_weight
from xgboost import XGBClassifier

from src.jnca_validation.exp2_model_selection import SoftVotingWrapper, StackingWrapper
from src.jnca_validation.features import CIC_REQUIRED_COLS, extract_harmonized_features
from src.jnca_revision.utils import (
    append_registry_rows,
    compute_all_binary_metrics,
    df_to_md,
    ensure_revision_dirs,
    harmonic_f1,
    load_bccc_dataframe,
    rev_path,
    save_fig_multi,
)


def fit_eval_model_suite(X_tr, y_tr, X_b_va, y_b_va, X_c_va, y_c_va, X_b_te, y_b_te, X_c_te, y_c_te, X_19, y_19, X_tr_b_only, y_tr_b_only):
    """Fit all 9 contemporary baselines on identical M3 H2 data (IsolationForest benign-only)."""
    models_out = []

    # Define shared calibration helper strictly on Val (maximizing H-F1 subject to Val mean FPR <= 0.05)
    def eval_and_record(mid, desc, fit_t, size_kb, pred_fn, train_pop="M3 (80k)"):
        t_inf0 = time.perf_counter()
        _ = pred_fn(X_b_va.iloc[:10000])
        lat_us = (time.perf_counter() - t_inf0) * 1e6 / 10000.0

        pb_v = pred_fn(X_b_va)
        pc_v = pred_fn(X_c_va)
        best_th, best_hv = 0.50, -1.0
        for th in np.round(np.arange(0.10, 0.91, 0.05), 2):
            mb = compute_all_binary_metrics(y_b_va, (pb_v >= th).astype(int))
            mc = compute_all_binary_metrics(y_c_va, (pc_v >= th).astype(int))
            mfpr = 0.5 * (mb["fpr"] + mc["fpr"])
            hv = harmonic_f1(mb["attack_f1"], mc["attack_f1"])
            if mfpr <= 0.05 and hv > best_hv:
                best_hv = hv
                best_th = float(th)
        if best_hv < 0:
            for th in np.round(np.arange(0.10, 0.91, 0.05), 2):
                mb = compute_all_binary_metrics(y_b_va, (pb_v >= th).astype(int))
                mc = compute_all_binary_metrics(y_c_va, (pc_v >= th).astype(int))
                hv = harmonic_f1(mb["attack_f1"], mc["attack_f1"])
                if hv > best_hv:
                    best_hv = hv
                    best_th = float(th)

        pb_t = pred_fn(X_b_te)
        pc_t = pred_fn(X_c_te)
        p19 = pred_fn(X_19)

        for th_lbl, th in [("Default_0.50", 0.50), ("Val_Selected", best_th)]:
            mb_t = compute_all_binary_metrics(y_b_te, (pb_t >= th).astype(int), pb_t)
            mc_t = compute_all_binary_metrics(y_c_te, (pc_t >= th).astype(int), pc_t)
            m19 = compute_all_binary_metrics(y_19, (p19 >= th).astype(int), p19)
            models_out.append({
                "Model_ID": mid,
                "Description": desc,
                "Train_Pop": train_pop,
                "Threshold_Mode": th_lbl,
                "Threshold": th,
                "Train_Time_s": round(fit_t, 2),
                "Inf_Latency_us_per_flow": round(lat_us, 2),
                "Model_Size_KB": round(size_kb, 1),
                "BCCC_F1": mb_t["attack_f1"],
                "BCCC_Recall": mb_t["recall"],
                "BCCC_AUC": mb_t["roc_auc"],
                "BCCC_FPR": mb_t["fpr"],
                "CICIDS_Fri_F1": mc_t["attack_f1"],
                "CICIDS_Fri_Recall": mc_t["recall"],
                "CICIDS_Fri_AUC": mc_t["roc_auc"],
                "CICIDS_Fri_FPR": mc_t["fpr"],
                "Rep_Harmonic_F1": harmonic_f1(mb_t["attack_f1"], mc_t["attack_f1"]),
                "Ext19_Recall": m19["recall"],
                "Ext19_Precision": m19["precision"],
                "Ext19_F1": m19["attack_f1"],
                "Ext19_BalAcc": m19["balanced_accuracy"],
                "Ext19_FPR": m19["fpr"],
                "Ext19_AUC": m19["roc_auc"],
                "Ext19_AP": m19["average_precision"],
            })

    # 1. Logistic Regression (StandardScaler fitted on M3 Train ONLY)
    t0 = time.perf_counter()
    sc = StandardScaler().fit(X_tr)
    lr = LogisticRegression(C=1.0, solver="lbfgs", max_iter=1000, random_state=42).fit(sc.transform(X_tr), y_tr)
    t_lr = time.perf_counter() - t0
    eval_and_record("01_LogisticRegression", "Scaled Linear (C=1.0, lbfgs, converged)", t_lr, len(pickle.dumps((sc, lr))) / 1024, lambda X: lr.predict_proba(sc.transform(X))[:, 1])

    # 2. Random Forest
    t0 = time.perf_counter()
    rf = RandomForestClassifier(n_estimators=100, max_depth=15, min_samples_split=10, random_state=42, n_jobs=4).fit(X_tr, y_tr)
    rf.n_jobs = 1
    t_rf = time.perf_counter() - t0
    eval_and_record("02_RandomForest", "RF (100 trees, max_depth=15, min_samples_split=10)", t_rf, len(pickle.dumps(rf)) / 1024, lambda X: rf.predict_proba(X)[:, 1])

    # 3. XGBoost
    t0 = time.perf_counter()
    xgb = XGBClassifier(n_estimators=100, max_depth=6, learning_rate=0.1, subsample=0.8, colsample_bytree=0.8, random_state=42, n_jobs=4, eval_metric="logloss").fit(X_tr, y_tr)
    xgb.n_jobs = 1
    t_xgb = time.perf_counter() - t0
    eval_and_record("03_XGBoost", "XGB (100 est, depth=6, lr=0.1, subsample=0.8)", t_xgb, len(pickle.dumps(xgb)) / 1024, lambda X: xgb.predict_proba(X)[:, 1])

    # 4. CatBoost
    t0 = time.perf_counter()
    cat = CatBoostClassifier(iterations=100, depth=6, learning_rate=0.1, l2_leaf_reg=5, random_seed=42, verbose=0).fit(X_tr, y_tr)
    t_cat = time.perf_counter() - t0
    eval_and_record("04_CatBoost", "CatBoost (100 iters, depth=6, lr=0.1, l2=5)", t_cat, len(pickle.dumps(cat)) / 1024, lambda X: cat.predict_proba(X)[:, 1])

    # 5. LightGBM
    t0 = time.perf_counter()
    lgb = LGBMClassifier(n_estimators=100, max_depth=6, num_leaves=31, learning_rate=0.1, min_child_samples=20, reg_lambda=5.0, random_state=42, n_jobs=4, verbose=-1).fit(X_tr, y_tr)
    lgb.set_params(n_jobs=1)
    t_lgb = time.perf_counter() - t0
    eval_and_record("05_LightGBM", "LightGBM (100 est, num_leaves=31, depth=6, lr=0.1)", t_lgb, len(pickle.dumps(lgb)) / 1024, lambda X: lgb.predict_proba(X)[:, 1])

    # 6. Isolation Forest (Benign-only mixed-domain training -> scaled anomaly score into [0,1] via train Benign ECDF / rank!)
    # Note: explicitly non-probabilistic uncalibrated anomaly rank normalized on benign score quantiles (NOT calibrated probability)
    t0 = time.perf_counter()
    X_ben_m3 = X_tr[y_tr == 0]
    sc_if = StandardScaler().fit(X_ben_m3)
    iso = IsolationForest(n_estimators=100, contamination=0.05, max_samples=min(10000, len(X_ben_m3)), random_state=42, n_jobs=4).fit(sc_if.transform(X_ben_m3))
    iso.n_jobs = 1
    # Map decision_function: negative = anomaly -> flip sign so higher = more anomalous, min-max normalized using train quantiles
    raw_anom_tr = -iso.score_samples(sc_if.transform(X_tr))
    lo_a, hi_a = float(np.quantile(raw_anom_tr, 0.01)), float(np.quantile(raw_anom_tr, 0.99))
    t_iso = time.perf_counter() - t0
    eval_and_record(
        "06_IsolationForest_BenignOnly",
        "IsolationForest (Benign-only fit, 100 trees, contam=0.05; uncalibrated rank score)",
        t_iso, len(pickle.dumps((sc_if, iso))) / 1024,
        lambda X: np.clip((-iso.score_samples(sc_if.transform(X)) - lo_a) / max(hi_a - lo_a, 1e-6), 0.0, 1.0),
        train_pop="M3 Benign-Only (40k)",
    )

    # 7. Class-Weighted Boosting (XGBoost + balanced sample weights on natural BCCC 80k)
    t0 = time.perf_counter()
    sw_bal = compute_sample_weight("balanced", y_tr_b_only)
    xgb_cw = XGBClassifier(n_estimators=100, max_depth=6, learning_rate=0.1, subsample=0.8, colsample_bytree=0.8, random_state=42, n_jobs=4, eval_metric="logloss").fit(X_tr_b_only, y_tr_b_only, sample_weight=sw_bal)
    xgb_cw.n_jobs = 1
    t_cw = time.perf_counter() - t0
    eval_and_record("07_ClassWeighted_XGB_BCCC", "Class-Weighted XGBoost on BCCC 80k", t_cw, len(pickle.dumps(xgb_cw)) / 1024, lambda X: xgb_cw.predict_proba(X)[:, 1], train_pop="BCCC-Only (80k)")

    # 8. Soft Voting (RF+XGB+Cat)
    sv = SoftVotingWrapper([rf, xgb, cat])
    eval_and_record("08_SoftVoting", "Equal Soft Voting (RF+XGB+CatBoost)", t_rf + t_xgb + t_cat, len(pickle.dumps(sv)) / 1024, lambda X: sv.predict_proba(X)[:, 1])

    # 9. Stacking (RF+XGB+Cat -> LogisticRegression OOF)
    t0 = time.perf_counter()
    skf = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)
    oof = np.zeros((len(X_tr), 3))
    for ti, vi in skf.split(X_tr, y_tr):
        r1 = RandomForestClassifier(n_estimators=100, max_depth=15, min_samples_split=10, random_state=42, n_jobs=4).fit(X_tr.iloc[ti], y_tr[ti])
        r1.n_jobs = 1
        x1 = XGBClassifier(n_estimators=100, max_depth=6, learning_rate=0.1, subsample=0.8, colsample_bytree=0.8, random_state=42, n_jobs=4, eval_metric="logloss").fit(X_tr.iloc[ti], y_tr[ti])
        x1.n_jobs = 1
        c1 = CatBoostClassifier(iterations=100, depth=6, learning_rate=0.1, l2_leaf_reg=5, random_seed=42, verbose=0).fit(X_tr.iloc[ti], y_tr[ti])
        oof[vi] = np.column_stack([r1.predict_proba(X_tr.iloc[vi])[:, 1], x1.predict_proba(X_tr.iloc[vi])[:, 1], c1.predict_proba(X_tr.iloc[vi])[:, 1]])
    meta = LogisticRegression(C=1.0, max_iter=500, random_state=42).fit(oof, y_tr)
    rf.n_jobs = 1
    xgb.n_jobs = 1
    stk = StackingWrapper([rf, xgb, cat], meta)
    t_stk = (time.perf_counter() - t0) + t_rf + t_xgb + t_cat
    eval_and_record("09_Stacking", "M3 Stacking (RF+XGB+CatBoost -> OOF LR)", t_stk, len(pickle.dumps(stk)) / 1024, lambda X: stk.predict_proba(X)[:, 1])

    return pd.DataFrame(models_out), (rf, xgb, cat, lgb, stk)


def run_imbalance_comparison(X_b_tr, y_b_tr, X_b_va, y_b_va, X_b_te, y_b_te, X_c_tr, y_c_tr, X_c_te, y_c_te, X_19, y_19):
    """Class weighting vs resampling (inside training only) on BCCC natural imbalance + mixed-domain."""
    rng = np.random.RandomState(42)
    rows = []

    def eval_cfg(strategy_id, desc, X_fit, y_fit, sample_weight=None):
        clf = CatBoostClassifier(iterations=100, depth=6, learning_rate=0.1, l2_leaf_reg=5, random_seed=42, verbose=0)
        clf.fit(X_fit, y_fit, sample_weight=sample_weight)
        pb = clf.predict_proba(X_b_te)[:, 1]
        pc = clf.predict_proba(X_c_te)[:, 1]
        p19 = clf.predict_proba(X_19)[:, 1]
        mb = compute_all_binary_metrics(y_b_te, (pb >= 0.50).astype(int), pb)
        mc = compute_all_binary_metrics(y_c_te, (pc >= 0.50).astype(int), pc)
        m19 = compute_all_binary_metrics(y_19, (p19 >= 0.50).astype(int), p19)
        rows.append({
            "Strategy_ID": strategy_id,
            "Description": desc,
            "Train_N": len(y_fit),
            "Train_Pos_Pct": 100.0 * float(np.mean(y_fit)),
            "BCCC_F1": mb["attack_f1"],
            "BCCC_Recall": mb["recall"],
            "BCCC_FPR": mb["fpr"],
            "BCCC_AUC": mb["roc_auc"],
            "CICIDS_Fri_F1": mc["attack_f1"],
            "CICIDS_Fri_AUC": mc["roc_auc"],
            "Ext19_Recall": m19["recall"],
            "Ext19_AUC": m19["roc_auc"],
        })

    # BCCC-only natural vs class-weighted vs undersampled vs oversampled (all fit ONLY inside Train)
    eval_cfg("IMB_01_NoCorrection_BCCC", "BCCC 80k natural prevalence (unweighted)", X_b_tr, y_b_tr, None)
    eval_cfg("IMB_02_ClassWeighted_BCCC", "BCCC 80k inverse-prevalence sample weights", X_b_tr, y_b_tr, compute_sample_weight("balanced", y_b_tr))

    pos_i = np.where(y_b_tr == 1)[0]
    neg_i = np.where(y_b_tr == 0)[0]
    n_min = min(len(pos_i), len(neg_i))
    und_i = np.concatenate([rng.choice(pos_i, n_min, replace=False), rng.choice(neg_i, n_min, replace=False)])
    eval_cfg("IMB_03_Undersampled_BCCC", "Random undersampling 1:1 inside BCCC Train", X_b_tr.iloc[und_i], y_b_tr[und_i])

    n_maj = max(len(pos_i), len(neg_i))
    ovr_pos = rng.choice(pos_i, n_maj, replace=True) if len(pos_i) < n_maj else pos_i
    ovr_neg = rng.choice(neg_i, n_maj, replace=True) if len(neg_i) < n_maj else neg_i
    ovr_i = np.concatenate([ovr_pos, ovr_neg])
    eval_cfg("IMB_04_Oversampled_BCCC", "Random oversampling 1:1 inside BCCC Train", X_b_tr.iloc[ovr_i], y_b_tr[ovr_i])

    # Domain-balanced Mixed (40k BCCC + 40k CICIDS natural vs M3 20k x 4)
    idx_m2_b = rng.choice(len(X_b_tr), 40000, replace=False)
    idx_m2_c = rng.choice(len(X_c_tr), 40000, replace=False)
    X_m2 = pd.concat([X_b_tr.iloc[idx_m2_b], X_c_tr.iloc[idx_m2_c]], axis=0).reset_index(drop=True)
    y_m2 = np.concatenate([y_b_tr[idx_m2_b], y_c_tr[idx_m2_c]])
    eval_cfg("IMB_05_Mixed_Uniform_M2", "M2 Mixed (40k BCCC + 40k CICIDS uniform)", X_m2, y_m2)

    s_bb = rng.choice(np.where(y_b_tr == 0)[0], 20000, replace=False)
    s_ba = rng.choice(np.where(y_b_tr == 1)[0], 20000, replace=False)
    s_cb = rng.choice(np.where(y_c_tr == 0)[0], 20000, replace=False)
    s_ca = rng.choice(np.where(y_c_tr == 1)[0], 20000, replace=False)
    X_m3 = pd.concat([X_b_tr.iloc[s_bb], X_b_tr.iloc[s_ba], X_c_tr.iloc[s_cb], X_c_tr.iloc[s_ca]], axis=0).reset_index(drop=True)
    y_m3 = np.concatenate([np.zeros(20000), np.ones(20000), np.zeros(20000), np.ones(20000)]).astype(int)
    eval_cfg("IMB_06_DomainClassBalanced_M3", "M3 Mixed Domain x Class Balanced (20k x 4)", X_m3, y_m3)

    return pd.DataFrame(rows)


def run_generalisation_candidates_g0_g7(X_m3, y_m3, X_b_tr, y_b_tr, X_b_va, y_b_va, X_c_va, y_c_va, X_b_te, y_b_te, X_c_te, y_c_te, X_19, y_19):
    """
    Evaluate lightweight generalisation candidates G0-G7 strictly validated on Validation
    (never selecting on CIC-DDoS2019; external evaluations tagged EXPLORATORY_REPEATED_EXTERNAL).
    New unique experiment IDs REV_GEN_G0 .. REV_GEN_G7.
    """
    rows = []
    # Header-drop / extractor-sensitive drop set for G2 stable features (exclude header-overflow & unverified moment diffs)
    header_sensitive = {"fwd_hdr_per_pkt", "bwd_hdr_per_pkt", "fwd_header_ratio"}
    stable_cols = [c for c in X_m3.columns if c not in header_sensitive]

    bccc_stds = X_b_tr.std().replace(0, 1.0).values
    rng_aug = np.random.RandomState(77)

    # Precompute validation corrupted H-F1 at sigma=0.05 to match validation selection score
    rng_v = np.random.RandomState(999)
    X_b_va_cor = (X_b_va + rng_v.normal(0, 0.05 * bccc_stds, size=X_b_va.shape)).clip(lower=0.0)
    X_c_va_cor = (X_c_va + rng_v.normal(0, 0.05 * bccc_stds, size=X_c_va.shape)).clip(lower=0.0)

    def _fit_stack_generic(Xtr_f, ytr_f, depth=6, l2=5, c_meta=1.0, sample_weight=None):
        skf = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)
        oof = np.zeros((len(ytr_f), 3))
        for ti, vi in skf.split(Xtr_f, ytr_f):
            sw_i = sample_weight[ti] if sample_weight is not None else None
            r = RandomForestClassifier(n_estimators=100, max_depth=min(15, depth + 7), min_samples_split=10, random_state=42, n_jobs=4).fit(Xtr_f.iloc[ti], ytr_f[ti], sample_weight=sw_i)
            r.n_jobs = 1
            x = XGBClassifier(n_estimators=100, max_depth=depth, learning_rate=0.1, reg_lambda=l2, subsample=0.8, colsample_bytree=0.8, random_state=42, n_jobs=4, eval_metric="logloss").fit(Xtr_f.iloc[ti], ytr_f[ti], sample_weight=sw_i)
            x.n_jobs = 1
            c = CatBoostClassifier(iterations=100, depth=depth, learning_rate=0.1, l2_leaf_reg=l2, random_seed=42, verbose=0).fit(Xtr_f.iloc[ti], ytr_f[ti], sample_weight=sw_i)
            oof[vi] = np.column_stack([r.predict_proba(Xtr_f.iloc[vi])[:, 1], x.predict_proba(Xtr_f.iloc[vi])[:, 1], c.predict_proba(Xtr_f.iloc[vi])[:, 1]])
        meta = LogisticRegression(C=c_meta, max_iter=500, random_state=42).fit(oof, ytr_f)
        rf = RandomForestClassifier(n_estimators=100, max_depth=min(15, depth + 7), min_samples_split=10, random_state=42, n_jobs=4).fit(Xtr_f, ytr_f, sample_weight=sample_weight)
        rf.n_jobs = 1
        xf = XGBClassifier(n_estimators=100, max_depth=depth, learning_rate=0.1, reg_lambda=l2, subsample=0.8, colsample_bytree=0.8, random_state=42, n_jobs=4, eval_metric="logloss").fit(Xtr_f, ytr_f, sample_weight=sample_weight)
        xf.n_jobs = 1
        cf = CatBoostClassifier(iterations=100, depth=depth, learning_rate=0.1, l2_leaf_reg=l2, random_seed=42, verbose=0).fit(Xtr_f, ytr_f, sample_weight=sample_weight)
        return StackingWrapper([rf, xf, cf], meta)

    # G0: BCCC-only uncalibrated baseline (single-source BCCC 80k)
    # G1: Verified H2 Mixed M3 Stacking (baseline reference)
    # G2: Stable feature subset (removing header-overflow sensitive cols)
    # G3: Stronger regularisation (depth=4, l2=15, meta C=0.25)
    # G4: Domain-balanced weighting explicitly downweighting duplicated rows
    # G5: Plausible source-side type-consistent Gaussian jitter augmentation (sigma=0.05 on positive-support copy appended strictly to Train)
    # G6: G1 + Isotonic probability calibration fitted on Validation
    # G7: Robustness-aware ensemble combining G1 (50%) + G5 jitter-augmented (50%)

    g1_mod = _fit_stack_generic(X_m3, y_m3)
    g2_mod = _fit_stack_generic(X_m3[stable_cols], y_m3)
    g3_mod = _fit_stack_generic(X_m3, y_m3, depth=4, l2=15, c_meta=0.25)

    # G4: inverse duplicate weight capped at 1.0 (reduces duplicate memorization)
    hashes_m3 = pd.util.hash_pandas_object(X_m3, index=False)
    freq = pd.Series(hashes_m3).map(pd.Series(hashes_m3).value_counts()).values
    sw_g4 = 1.0 / np.sqrt(freq)
    sw_g4 = sw_g4 / sw_g4.mean()
    g4_mod = _fit_stack_generic(X_m3, y_m3, sample_weight=sw_g4)

    # G5: Source-side jitter augmentation (double Train with sigma=0.05 Gaussian on continuous + clip >= 0)
    X_aug = pd.concat([X_m3, (X_m3 + rng_aug.normal(0, 0.05 * bccc_stds, size=X_m3.shape)).clip(lower=0.0)], axis=0).reset_index(drop=True)
    y_aug = np.concatenate([y_m3, y_m3])
    g5_mod = _fit_stack_generic(X_aug, y_aug)

    # G6: Isotonic calibrated G1 on Validation
    iso = IsotonicRegression(out_of_bounds="clip").fit(
        np.concatenate([g1_mod.predict_proba(X_b_va.iloc[:len(X_c_va)])[:, 1], g1_mod.predict_proba(X_c_va)[:, 1]]),
        np.concatenate([y_b_va[:len(X_c_va)], y_c_va]),
    )

    g0_mod = _fit_stack_generic(X_b_tr, y_b_tr)

    candidates = [
        ("REV_GEN_G0", "G0: Source-Only BCCC H2 Stacking", lambda X: g0_mod.predict_proba(X)[:, 1]),
        ("REV_GEN_G1", "G1: Verified Mixed M3 H2 Stacking", lambda X: g1_mod.predict_proba(X)[:, 1]),
        ("REV_GEN_G2", "G2: Header-Dropped Stable Features (25 feats)", lambda X: g2_mod.predict_proba(X[stable_cols])[:, 1]),
        ("REV_GEN_G3", "G3: Regularised Stacking (depth=4, l2=15, C=0.25)", lambda X: g3_mod.predict_proba(X)[:, 1]),
        ("REV_GEN_G4", "G4: Inverse-Duplicate Weighted M3 Stacking", lambda X: g4_mod.predict_proba(X)[:, 1]),
        ("REV_GEN_G5", "G5: Train-Time Jitter Augmentation (sigma=0.05)", lambda X: g5_mod.predict_proba(X)[:, 1]),
        ("REV_GEN_G6", "G6: G1 + Validation Isotonic Calibration", lambda X: np.clip(iso.transform(g1_mod.predict_proba(X)[:, 1]), 0, 1)),
        ("REV_GEN_G7", "G7: Robustness Blend (0.5 G1 + 0.5 G5)", lambda X: 0.5 * g1_mod.predict_proba(X)[:, 1] + 0.5 * g5_mod.predict_proba(X)[:, 1]),
    ]

    for gid, desc, fn in candidates:
        pb_v = fn(X_b_va)
        pc_v = fn(X_c_va)
        pb_vc = fn(X_b_va_cor)
        pc_vc = fn(X_c_va_cor)

        mb_v = compute_all_binary_metrics(y_b_va, (pb_v >= 0.50).astype(int), pb_v)
        mc_v = compute_all_binary_metrics(y_c_va, (pc_v >= 0.50).astype(int), pc_v)
        mb_vc = compute_all_binary_metrics(y_b_va, (pb_vc >= 0.50).astype(int), pb_vc)
        mc_vc = compute_all_binary_metrics(y_c_va, (pc_vc >= 0.50).astype(int), pc_vc)

        val_h_clean = harmonic_f1(mb_v["attack_f1"], mc_v["attack_f1"])
        val_h_corrupt = harmonic_f1(mb_vc["attack_f1"], mc_vc["attack_f1"])

        pb_t = fn(X_b_te)
        pc_t = fn(X_c_te)
        p19 = fn(X_19)
        mb_t = compute_all_binary_metrics(y_b_te, (pb_t >= 0.50).astype(int), pb_t)
        mc_t = compute_all_binary_metrics(y_c_te, (pc_t >= 0.50).astype(int), pc_t)
        m19 = compute_all_binary_metrics(y_19, (p19 >= 0.50).astype(int), p19)

        rows.append({
            "Experiment_ID": gid,
            "Description": desc,
            "Val_Harmonic_F1_Clean": val_h_clean,
            "Val_Harmonic_F1_Corrupt_s05": val_h_corrupt,
            "BCCC_Test_F1_th0.50": mb_t["attack_f1"],
            "CICIDS_Fri_F1_th0.50": mc_t["attack_f1"],
            "Ext19_Recall_th0.50_Exploratory": m19["recall"],
            "Ext19_F1_th0.50_Exploratory": m19["attack_f1"],
            "Ext19_AUC_Exploratory": m19["roc_auc"],
            "Ext19_AP_Exploratory": m19["average_precision"],
        })
    return pd.DataFrame(rows)


def main():
    ensure_revision_dirs()
    splits = np.load("reports/JNCA_FINAL_VALIDATION/manifests/clean_split_indices.npz")

    print("[Phase 9] Loading H2 features for BCCC, CICIDS2017 Friday, and CIC-DDoS2019...")
    df_b = load_bccc_dataframe()
    yb = np.where(df_b["label"] == "Benign", 0, 1)
    Xb = extract_harmonized_features(df_b, schema="bccc", mode="H2").astype(np.float32)

    df_cf = pd.read_csv(
        "data/cicids2017/MachineLearningCVE/Friday-WorkingHours-Afternoon-DDos.pcap_ISCX.csv",
        skipinitialspace=True,
    )
    df_cf.columns = df_cf.columns.str.strip()
    ycf = np.where(df_cf["Label"].str.strip().str.upper() == "BENIGN", 0, 1)
    Xcf = extract_harmonized_features(df_cf, schema="cicids2017", mode="H2").astype(np.float32)

    dfs19 = []
    for fp in ["data/cicddos2019/Portmap.csv", "data/cicddos2019/UDPLag.csv"]:
        p = pd.read_csv(fp, usecols=lambda c: c.strip() in CIC_REQUIRED_COLS + ["Label"], low_memory=False)
        p.columns = p.columns.str.strip()
        dfs19.append(p)
    df19 = pd.concat(dfs19, ignore_index=True)
    y19 = np.where(df19["Label"].astype(str).str.strip().str.upper() == "BENIGN", 0, 1)
    X19 = extract_harmonized_features(df19, schema="cicddos2019", mode="H2").astype(np.float32)

    b_tr, b_va, b_te = splits["b_orig_tr80k"], splits["b_orig_va"], splits["b_orig_te"]
    c_tr, c_va, c_te = splits["c_orig_tr80k"], splits["c_orig_va"], splits["c_orig_te"]

    rng = np.random.RandomState(42)
    s_bb = rng.choice(np.where(yb[b_tr] == 0)[0], 20000, replace=False)
    s_ba = rng.choice(np.where(yb[b_tr] == 1)[0], 20000, replace=False)
    s_cb = rng.choice(np.where(ycf[c_tr] == 0)[0], 20000, replace=False)
    s_ca = rng.choice(np.where(ycf[c_tr] == 1)[0], 20000, replace=False)
    X_m3 = pd.concat([Xb.iloc[b_tr].iloc[s_bb], Xb.iloc[b_tr].iloc[s_ba], Xcf.iloc[c_tr].iloc[s_cb], Xcf.iloc[c_tr].iloc[s_ca]], axis=0).reset_index(drop=True)
    y_m3 = np.concatenate([np.zeros(20000), np.ones(20000), np.zeros(20000), np.ones(20000)]).astype(int)

    print("[Phase 9] Fitting 9 contemporary baselines on identical M3 H2 data...")
    df_base, _ = fit_eval_model_suite(
        X_m3, y_m3,
        Xb.iloc[b_va], yb[b_va],
        Xcf.iloc[c_va], ycf[c_va],
        Xb.iloc[b_te], yb[b_te],
        Xcf.iloc[c_te], ycf[c_te],
        X19, y19,
        Xb.iloc[b_tr], yb[b_tr],
    )
    df_base.to_csv(rev_path("07_model_benchmarks", "BASELINE_COMPARISON.csv"), index=False)
    df_base[df_base["Threshold_Mode"] == "Default_0.50"][["Model_ID", "Train_Time_s", "Inf_Latency_us_per_flow", "Model_Size_KB"]].to_csv(
        rev_path("07_model_benchmarks", "COMPUTATIONAL_EFFICIENCY.csv"), index=False
    )

    print("[Phase 9] Evaluating Class Weighting vs Resampling...")
    df_imb = run_imbalance_comparison(
        Xb.iloc[b_tr], yb[b_tr], Xb.iloc[b_va], yb[b_va], Xb.iloc[b_te], yb[b_te],
        Xcf.iloc[c_tr], ycf[c_tr], Xcf.iloc[c_te], ycf[c_te], X19, y19,
    )
    df_imb.to_csv(rev_path("07_model_benchmarks", "CLASS_WEIGHTING_VS_RESAMPLING.csv"), index=False)

    print("[Phase 9] Running Validation-Only Generalisation Candidates G0-G7...")
    df_gen = run_generalisation_candidates_g0_g7(
        X_m3, y_m3, Xb.iloc[b_tr], yb[b_tr],
        Xb.iloc[b_va], yb[b_va], Xcf.iloc[c_va], ycf[c_va],
        Xb.iloc[b_te], yb[b_te], Xcf.iloc[c_te], ycf[c_te], X19, y19,
    )
    df_gen.to_csv(rev_path("07_model_benchmarks", "GENERALISATION_ABLATION.csv"), index=False)

    # Figures
    plt.rcParams.update({"font.family": "serif", "font.size": 8.8, "axes.grid": True, "grid.alpha": 0.25})
    sub_val = df_base[df_base["Threshold_Mode"] == "Default_0.50"]
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.4))
    x = np.arange(len(sub_val))
    w = 0.25
    axes[0].bar(x - w, sub_val["BCCC_F1"] * 100, width=w, color="#1f4e79", label="BCCC F1 (%)")
    axes[0].bar(x, sub_val["CICIDS_Fri_F1"] * 100, width=w, color="#2ca02c", label="CICIDS Fri F1 (%)")
    axes[0].bar(x + w, sub_val["Ext19_AUC"] * 100, width=w, color="#d95f02", label="CIC-DDoS2019 AUC x100")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels([m.split("_", 1)[1] for m in sub_val["Model_ID"]], rotation=28, ha="right", fontsize=7.6)
    axes[0].set_ylim(0, 112)
    axes[0].set_title("(a) Contemporary Baselines (tau=0.50)")
    axes[0].legend(fontsize=7.6)

    axes[1].bar(range(len(sub_val)), sub_val["Train_Time_s"], color="#4c72b0")
    axes[1].set_xticks(range(len(sub_val)))
    axes[1].set_xticklabels([m.split("_", 1)[1] for m in sub_val["Model_ID"]], rotation=28, ha="right", fontsize=7.6)
    axes[1].set_ylabel("Training Time (s)")
    axes[1].set_title("(b) Training Computational Cost")
    fig.tight_layout()
    save_fig_multi(fig, "fig18_contemporary_baselines_efficiency")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(9.2, 4.2))
    xg = np.arange(len(df_gen))
    ax.bar(xg - 0.18, df_gen["Val_Harmonic_F1_Clean"] * 100, width=0.36, color="#1f4e79", label="Val Clean H-F1 (%)")
    ax.bar(xg + 0.18, df_gen["Val_Harmonic_F1_Corrupt_s05"] * 100, width=0.36, color="#2ca02c", label="Val Corrupt (sigma=0.05) H-F1 (%)")
    ax.set_xticks(xg)
    ax.set_xticklabels(df_gen["Experiment_ID"], rotation=20, ha="right", fontsize=8.0)
    ax.set_ylim(0, 108)
    ax.set_ylabel("Validation Harmonic F1 (%)")
    ax.set_title("Generalisation Improvement Candidates (G0-G7) on Permitted Validation Data")
    ax.legend()
    fig.tight_layout()
    save_fig_multi(fig, "fig19_generalisation_ablation_g0_g7")
    plt.close(fig)

    rep_md = [
        "# Contemporary Baselines, Class Imbalance & Generalisation Candidates (Phase 9 — Issue 9)",
        "",
        "## 1. Fair Contemporary Baseline Comparison (`BASELINE_COMPARISON.csv`, `tau = 0.50`)",
        "",
        df_to_md(sub_val[["Model_ID", "Train_Time_s", "Inf_Latency_us_per_flow", "BCCC_F1", "CICIDS_Fri_F1", "Rep_Harmonic_F1", "Ext19_Recall", "Ext19_BalAcc", "Ext19_AUC"]].round(4)),
        "",
        "## 2. Class Weighting vs. Resampling (`CLASS_WEIGHTING_VS_RESAMPLING.csv`)",
        "",
        df_to_md(df_imb.round(4)),
        "",
        "## 3. Generalisation Candidates G0-G7 (`GENERALISATION_ABLATION.csv`)",
        "",
        df_to_md(df_gen.round(4)),
    ]
    with open(rev_path("07_model_benchmarks", "BASELINE_AND_IMPROVEMENT_REPORT.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(rep_md) + "\n")

    reg_rows = []
    for _, r in df_base[df_base["Threshold_Mode"] == "Default_0.50"].iterrows():
        reg_rows.append({
            "Experiment_ID": f"REV_BASE_{r['Model_ID']}_TH50",
            "Status_Tag": "Revised_New",
            "Category": "Contemporary_Baseline",
            "Model": r["Model_ID"],
            "Checkpoint_ID": "Fit_In_Phase9 (seed=42)",
            "Training_Dataset": r["Train_Pop"],
            "Validation_Dataset": "BCCC_Val + CICIDS_Fri_Val",
            "Test_Dataset": "BCCC_Test / CICIDS_Fri_Test / CICDDOS2019",
            "Classification_Task": "Binary DDoS Detection",
            "Label_Mapping": "Benign=0, Attack/Suspicious=1",
            "Feature_Representation": "H2",
            "Num_Features": 28,
            "Outer_Split_Protocol": "Canonical 70/15/15 (seed=42)",
            "Inner_CV_Protocol": "3-fold StratifiedCV (Stacking)",
            "Train_Size": 40000 if "BenignOnly" in r["Model_ID"] else 80000,
            "Val_Size": 138978,
            "Test_Size": 916859,
            "Test_Population_Description": "Represented Test + CIC-DDoS2019 2-file",
            "Threshold": "0.50",
            "Calibration_Method": "None",
            "Random_Seed": 42,
            "Accuracy": "",
            "Attack_Precision": f"{r['Ext19_Precision']:.6f}",
            "Attack_Recall": f"{r['Ext19_Recall']:.6f}",
            "Attack_F1": f"{r['BCCC_F1']:.6f}",
            "Macro_F1": "",
            "Balanced_Accuracy": f"{r['Ext19_BalAcc']:.6f}",
            "FPR": f"{r['Ext19_FPR']:.6f}",
            "ROC_AUC": f"{r['Ext19_AUC']:.6f}",
            "Average_Precision": f"{r['Ext19_AP']:.6f}",
            "Feature_Vector_Overlap_Pct": "",
            "Host_Pair_Overlap_Pct": "",
            "Source_Artifact": "reports/JNCA_REVISION/07_model_benchmarks/BASELINE_COMPARISON.csv",
            "Reproducibility_Status": "Executed in revision (seed=42)",
            "Notes": f"Rep_H_F1={r['Rep_Harmonic_F1']:.4f}, Train_s={r['Train_Time_s']}",
        })
    append_registry_rows(reg_rows)
    print("[OK] Phase 9 (Contemporary baselines, weighting/resampling & G0-G7) COMPLETE.")


if __name__ == "__main__":
    main()
