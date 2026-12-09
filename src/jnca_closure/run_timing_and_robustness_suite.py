"""
Step 4: Controlled Timing Benchmark (Issue 9) & Mandatory Section 15 Additional Robustness Suite.
Outputs:
  - reports/JNCA_FINAL_REVIEWER_CLOSURE/09_BASELINES_AND_TIMING/CLEAN_TIMING_BENCHMARK.csv
  - reports/JNCA_FINAL_REVIEWER_CLOSURE/11_ROBUSTNESS_VERIFICATION/SEC15_VALIDATION_THRESHOLDS.csv
  - reports/JNCA_FINAL_REVIEWER_CLOSURE/11_ROBUSTNESS_VERIFICATION/SEC15_ROBUSTNESS_FULL_GRID.csv
  - reports/JNCA_FINAL_REVIEWER_CLOSURE/11_ROBUSTNESS_VERIFICATION/SEC15_SUMMARY_TABLE.csv
  - reports/JNCA_FINAL_REVIEWER_CLOSURE/11_ROBUSTNESS_VERIFICATION/FINAL_ROBUSTNESS_VERIFICATION.md
  - reports/JNCA_FINAL_REVIEWER_CLOSURE/11_ROBUSTNESS_VERIFICATION/figures/fig_sec15_robustness_comparison.*
"""

import json
import pickle
import time
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from catboost import CatBoostClassifier
from lightgbm import LGBMClassifier
from sklearn.ensemble import IsolationForest, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.utils.class_weight import compute_sample_weight
from xgboost import XGBClassifier

from src.jnca_validation.exp2_model_selection import SoftVotingWrapper, StackingWrapper
from src.jnca_validation.features import CIC_REQUIRED_COLS, extract_harmonized_features
from src.jnca_revision.phase10_robustness import perturb_type_aware_h2
from src.jnca_revision.utils import (
    compute_all_binary_metrics,
    df_to_md,
    harmonic_f1,
    load_bccc_dataframe,
    register_jnca_wrappers,
    save_fig_multi,
)

OUT9 = Path("reports/JNCA_FINAL_REVIEWER_CLOSURE/09_BASELINES_AND_TIMING")
OUT11 = Path("reports/JNCA_FINAL_REVIEWER_CLOSURE/11_ROBUSTNESS_VERIFICATION")
FIG11 = OUT11 / "figures"
for d in [OUT9, OUT11, FIG11]:
    d.mkdir(parents=True, exist_ok=True)


def select_val_threshold(pb_va, y_b_va, pc_va, y_c_va):
    """Select tau strictly on Validation maximizing H-F1 subject to Val Mean FPR <= 0.05."""
    best_th, best_hv, best_mfpr = 0.50, -1.0, 1.0
    for th in np.round(np.arange(0.10, 0.91, 0.05), 2):
        mb = compute_all_binary_metrics(y_b_va, (pb_va >= th).astype(int))
        mc = compute_all_binary_metrics(y_c_va, (pc_va >= th).astype(int))
        mfpr = 0.5 * (mb["fpr"] + mc["fpr"])
        hv = harmonic_f1(mb["attack_f1"], mc["attack_f1"])
        if mfpr <= 0.05 and hv > best_hv:
            best_hv = hv
            best_th = float(th)
            best_mfpr = float(mfpr)
    if best_hv < 0:
        for th in np.round(np.arange(0.10, 0.91, 0.05), 2):
            mb = compute_all_binary_metrics(y_b_va, (pb_va >= th).astype(int))
            mc = compute_all_binary_metrics(y_c_va, (pc_va >= th).astype(int))
            mfpr = 0.5 * (mb["fpr"] + mc["fpr"])
            hv = harmonic_f1(mb["attack_f1"], mc["attack_f1"])
            if hv > best_hv:
                best_hv = hv
                best_th = float(th)
                best_mfpr = float(mfpr)
    return float(best_th), float(best_hv), float(best_mfpr)


def fit_stacking_m3(Xtr, ytr, seed=42):
    Xtr = Xtr.reset_index(drop=True)
    ytr = np.asarray(ytr, dtype=int)
    skf = StratifiedKFold(n_splits=3, shuffle=True, random_state=seed)
    oof = np.zeros((len(ytr), 3), dtype=np.float64)
    for ti, vi in skf.split(Xtr, ytr):
        r = RandomForestClassifier(n_estimators=100, max_depth=15, min_samples_split=10, random_state=seed, n_jobs=4).fit(Xtr.iloc[ti], ytr[ti]); r.n_jobs = 1
        x = XGBClassifier(n_estimators=100, max_depth=6, learning_rate=0.1, subsample=0.8, colsample_bytree=0.8, random_state=seed, n_jobs=4, eval_metric="logloss").fit(Xtr.iloc[ti], ytr[ti]); x.n_jobs = 1
        c = CatBoostClassifier(iterations=100, depth=6, learning_rate=0.1, l2_leaf_reg=5, random_seed=seed, verbose=0).fit(Xtr.iloc[ti], ytr[ti])
        oof[vi] = np.column_stack([r.predict_proba(Xtr.iloc[vi])[:, 1], x.predict_proba(Xtr.iloc[vi])[:, 1], c.predict_proba(Xtr.iloc[vi])[:, 1]])
    meta = LogisticRegression(C=1.0, max_iter=500, random_state=seed).fit(oof, ytr)
    rf = RandomForestClassifier(n_estimators=100, max_depth=15, min_samples_split=10, random_state=seed, n_jobs=4).fit(Xtr, ytr); rf.n_jobs = 1
    xf = XGBClassifier(n_estimators=100, max_depth=6, learning_rate=0.1, subsample=0.8, colsample_bytree=0.8, random_state=seed, n_jobs=4, eval_metric="logloss").fit(Xtr, ytr); xf.n_jobs = 1
    cf = CatBoostClassifier(iterations=100, depth=6, learning_rate=0.1, l2_leaf_reg=5, random_seed=seed, verbose=0).fit(Xtr, ytr)
    return StackingWrapper([rf, xf, cf], meta), rf, xf, cf


def main():
    register_jnca_wrappers()
    splits = np.load("reports/JNCA_FINAL_VALIDATION/manifests/clean_split_indices.npz")
    frozen_m3 = joblib.load("reports/JNCA_FINAL_VALIDATION/models/jnca_val_selected_model.pkl")
    frozen_m3.base_clfs[0].n_jobs = 1
    frozen_m3.base_clfs[1].n_jobs = 1

    print("[Step 4] Loading BCCC, CICIDS2017 Friday, and CIC-DDoS2019 H2 features...")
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
    del dfs19
    y19 = np.where(df19["Label"].astype(str).str.strip().str.upper() == "BENIGN", 0, 1)
    X19 = extract_harmonized_features(df19, schema="cicddos2019", mode="H2").astype(np.float32)

    b_tr, b_va, b_te = splits["b_orig_tr80k"], splits["b_orig_va"], splits["b_orig_te"]
    c_tr, c_va, c_te = splits["c_orig_tr80k"], splits["c_orig_va"], splits["c_orig_te"]

    Xb_tr, yb_tr = Xb.iloc[b_tr], yb[b_tr]
    Xb_va, yb_va = Xb.iloc[b_va], yb[b_va]
    Xb_te, yb_te = Xb.iloc[b_te], yb[b_te]
    Xc_va, yc_va = Xcf.iloc[c_va], ycf[c_va]
    Xc_te, yc_te = Xcf.iloc[c_te], ycf[c_te]

    rng = np.random.RandomState(42)
    s_bb = rng.choice(np.where(yb_tr == 0)[0], 20000, replace=False)
    s_ba = rng.choice(np.where(yb_tr == 1)[0], 20000, replace=False)
    s_cb = rng.choice(np.where(ycf[c_tr] == 0)[0], 20000, replace=False)
    s_ca = rng.choice(np.where(ycf[c_tr] == 1)[0], 20000, replace=False)
    X_m3 = pd.concat([Xb_tr.iloc[s_bb], Xb_tr.iloc[s_ba], Xcf.iloc[c_tr].iloc[s_cb], Xcf.iloc[c_tr].iloc[s_ca]], axis=0).reset_index(drop=True)
    y_m3 = np.concatenate([np.zeros(20000), np.ones(20000), np.zeros(20000), np.ones(20000)]).astype(int)

    # =========================================================================
    # PART A: CLEAN UNINTERRUPTED TIMING BENCHMARK (ISSUE 9)
    # =========================================================================
    print("[Part A] Running clean uninterrupted timing benchmark across 9 baselines...", flush=True)
    timing_rows = []

    def measure_model(mid, desc, fit_fn, pred_builder, extra_train_pop="M3 (80k)"):
        t0 = time.perf_counter()
        obj = fit_fn()
        fit_t = time.perf_counter() - t0
        pfn = pred_builder(obj)
        # Measure inference latency across 3 passes on 10,000 validation flows
        X_lat = Xb_va.iloc[:10000]
        _ = pfn(X_lat.iloc[:100])
        lats = []
        for _ in range(3):
            ti0 = time.perf_counter()
            _ = pfn(X_lat)
            lats.append((time.perf_counter() - ti0) * 1e6 / 10000.0)
        lat_us = float(np.median(lats))
        sz_kb = len(pickle.dumps(obj)) / 1024.0

        th_val, val_hf1, val_fpr = select_val_threshold(pfn(Xb_va), yb_va, pfn(Xc_va), yc_va)
        pb_t, pc_t, p19 = pfn(Xb_te), pfn(Xc_te), pfn(X19)
        mb_50 = compute_all_binary_metrics(yb_te, (pb_t >= 0.50).astype(int), pb_t)
        mc_50 = compute_all_binary_metrics(yc_te, (pc_t >= 0.50).astype(int), pc_t)
        m19_50 = compute_all_binary_metrics(y19, (p19 >= 0.50).astype(int), p19)
        mb_v = compute_all_binary_metrics(yb_te, (pb_t >= th_val).astype(int), pb_t)
        mc_v = compute_all_binary_metrics(yc_te, (pc_t >= th_val).astype(int), pc_t)
        m19_v = compute_all_binary_metrics(y19, (p19 >= th_val).astype(int), p19)

        timing_rows.append({
            "Model_ID": mid,
            "Description": desc,
            "Train_Pop": extra_train_pop,
            "Val_Selected_Threshold": th_val,
            "Train_Time_s": round(fit_t, 3),
            "Inf_Latency_us_per_flow": round(lat_us, 2),
            "Model_Size_KB": round(sz_kb, 1),
            "Rep_H_F1_0.50": round(harmonic_f1(mb_50["attack_f1"], mc_50["attack_f1"]), 6),
            "Rep_H_F1_ValSel": round(harmonic_f1(mb_v["attack_f1"], mc_v["attack_f1"]), 6),
            "Ext19_AUC": round(m19_50["roc_auc"], 6),
            "Ext19_Recall_0.50": round(m19_50["recall"], 6),
            "Ext19_Recall_ValSel": round(m19_v["recall"], 6),
            "Ext19_BalAcc_ValSel": round(m19_v["balanced_accuracy"], 6),
        })
        return obj

    measure_model(
        "01_LogisticRegression", "StandardScaler + LR (C=1.0, max_iter=1000)",
        lambda: (lambda sc: (sc, LogisticRegression(C=1.0, solver="lbfgs", max_iter=1000, random_state=42).fit(sc.transform(X_m3), y_m3)))(StandardScaler().fit(X_m3)),
        lambda ob: (lambda X: ob[1].predict_proba(ob[0].transform(X))[:, 1]),
    )
    rf_t = measure_model(
        "02_RandomForest", "RF (100 trees, depth=15, min_samples_split=10)",
        lambda: (lambda m: (setattr(m, "n_jobs", 1) or m))(RandomForestClassifier(n_estimators=100, max_depth=15, min_samples_split=10, random_state=42, n_jobs=4).fit(X_m3, y_m3)),
        lambda ob: (lambda X: ob.predict_proba(X)[:, 1]),
    )
    xgb_t = measure_model(
        "03_XGBoost", "XGBoost (100 trees, depth=6, lr=0.1)",
        lambda: (lambda m: (setattr(m, "n_jobs", 1) or m))(XGBClassifier(n_estimators=100, max_depth=6, learning_rate=0.1, subsample=0.8, colsample_bytree=0.8, random_state=42, n_jobs=4, eval_metric="logloss").fit(X_m3, y_m3)),
        lambda ob: (lambda X: ob.predict_proba(X)[:, 1]),
    )
    cat_t = measure_model(
        "04_CatBoost", "CatBoost (100 iter, depth=6, l2=5)",
        lambda: CatBoostClassifier(iterations=100, depth=6, learning_rate=0.1, l2_leaf_reg=5, random_seed=42, verbose=0).fit(X_m3, y_m3),
        lambda ob: (lambda X: ob.predict_proba(X)[:, 1]),
    )
    measure_model(
        "05_LightGBM", "LightGBM (100 trees, num_leaves=31, lr=0.1)",
        lambda: (lambda m: (setattr(m, "n_jobs", 1) or m))(LGBMClassifier(n_estimators=100, num_leaves=31, learning_rate=0.1, random_state=42, n_jobs=4, verbose=-1).fit(X_m3, y_m3)),
        lambda ob: (lambda X: ob.predict_proba(X)[:, 1]),
    )
    # Isolation Forest benign-only
    X_m3_ben = X_m3.iloc[y_m3 == 0].reset_index(drop=True)
    def fit_if():
        m = IsolationForest(n_estimators=100, contamination=0.05, random_state=42, n_jobs=4).fit(X_m3_ben)
        m.n_jobs = 1
        sc_tr = -m.decision_function(X_m3)
        lo, hi = float(np.percentile(sc_tr, 1)), float(np.percentile(sc_tr, 99))
        return m, lo, max(hi - lo, 1e-6)
    measure_model(
        "06_IsolationForest_BenignOnly", "IsolationForest (100 trees, benign-only 40k)",
        fit_if,
        lambda ob: (lambda X: np.clip((-ob[0].decision_function(X) - ob[1]) / ob[2], 0.0, 1.0)),
        extra_train_pop="M3 Benign Only (40k)",
    )
    sw_m3 = compute_sample_weight("balanced", y_m3)
    measure_model(
        "07_ClassWeighted_XGBoost", "Class-Weighted XGBoost (balanced sample weights)",
        lambda: (lambda m: (setattr(m, "n_jobs", 1) or m))(XGBClassifier(n_estimators=100, max_depth=6, learning_rate=0.1, subsample=0.8, colsample_bytree=0.8, random_state=42, n_jobs=4, eval_metric="logloss").fit(X_m3, y_m3, sample_weight=sw_m3)),
        lambda ob: (lambda X: ob.predict_proba(X)[:, 1]),
    )
    measure_model(
        "08_SoftVoting_RF_XGB_CAT", "Soft Voting (RF+XGB+CatBoost M3)",
        lambda: SoftVotingWrapper([
            (lambda m: (setattr(m, "n_jobs", 1) or m))(RandomForestClassifier(n_estimators=100, max_depth=15, min_samples_split=10, random_state=42, n_jobs=4).fit(X_m3, y_m3)),
            (lambda m: (setattr(m, "n_jobs", 1) or m))(XGBClassifier(n_estimators=100, max_depth=6, learning_rate=0.1, subsample=0.8, colsample_bytree=0.8, random_state=42, n_jobs=4, eval_metric="logloss").fit(X_m3, y_m3)),
            CatBoostClassifier(iterations=100, depth=6, learning_rate=0.1, l2_leaf_reg=5, random_seed=42, verbose=0).fit(X_m3, y_m3),
        ]),
        lambda ob: (lambda X: ob.predict_proba(X)[:, 1]),
    )
    g1_stk, _, _, _ = (lambda res: res)(
        (lambda: (None))() or (lambda res: res)(fit_stacking_m3(X_m3, y_m3, seed=42))
    ) if False else (None, None, None, None)
    # Time full 3-fold OOF Stacking cleanly
    t0_stk = time.perf_counter()
    g1_stk, _, _, _ = fit_stacking_m3(X_m3, y_m3, seed=42)
    t_stk = time.perf_counter() - t0_stk
    _ = g1_stk.predict_proba(Xb_va.iloc[:100])
    lats_stk = []
    for _ in range(3):
        ti0 = time.perf_counter()
        _ = g1_stk.predict_proba(Xb_va.iloc[:10000])
        lats_stk.append((time.perf_counter() - ti0) * 1e6 / 10000.0)
    th_stk, _, _ = select_val_threshold(g1_stk.predict_proba(Xb_va)[:, 1], yb_va, g1_stk.predict_proba(Xc_va)[:, 1], yc_va)
    pb_t, pc_t, p19 = g1_stk.predict_proba(Xb_te)[:, 1], g1_stk.predict_proba(Xc_te)[:, 1], g1_stk.predict_proba(X19)[:, 1]
    mb_50 = compute_all_binary_metrics(yb_te, (pb_t >= 0.50).astype(int), pb_t)
    mc_50 = compute_all_binary_metrics(yc_te, (pc_t >= 0.50).astype(int), pc_t)
    m19_50 = compute_all_binary_metrics(y19, (p19 >= 0.50).astype(int), p19)
    mb_v = compute_all_binary_metrics(yb_te, (pb_t >= th_stk).astype(int), pb_t)
    mc_v = compute_all_binary_metrics(yc_te, (pc_t >= th_stk).astype(int), pc_t)
    m19_v = compute_all_binary_metrics(y19, (p19 >= th_stk).astype(int), p19)
    timing_rows.append({
        "Model_ID": "09_Stacking_3FoldOOF",
        "Description": "Stacking (RF+XGB+CAT + 3-fold OOF LogisticRegression)",
        "Train_Pop": "M3 (80k)",
        "Val_Selected_Threshold": th_stk,
        "Train_Time_s": round(t_stk, 3),
        "Inf_Latency_us_per_flow": round(float(np.median(lats_stk)), 2),
        "Model_Size_KB": round(len(pickle.dumps(g1_stk)) / 1024.0, 1),
        "Rep_H_F1_0.50": round(harmonic_f1(mb_50["attack_f1"], mc_50["attack_f1"]), 6),
        "Rep_H_F1_ValSel": round(harmonic_f1(mb_v["attack_f1"], mc_v["attack_f1"]), 6),
        "Ext19_AUC": round(m19_50["roc_auc"], 6),
        "Ext19_Recall_0.50": round(m19_50["recall"], 6),
        "Ext19_Recall_ValSel": round(m19_v["recall"], 6),
        "Ext19_BalAcc_ValSel": round(m19_v["balanced_accuracy"], 6),
    })

    df_time = pd.DataFrame(timing_rows)
    df_time.to_csv(OUT9 / "CLEAN_TIMING_BENCHMARK.csv", index=False)
    print("=== Clean Uninterrupted Timing Benchmark ===")
    print(df_to_md(df_time))

    # =========================================================================
    # PART B: SECTION 15 MANDATORY ROBUSTNESS VERIFICATION
    # =========================================================================
    print("[Part B] Running Section 15 Held-Out Multi-Seed Robustness Verification...", flush=True)
    bccc_stds = Xb_tr.std().replace(0, 1.0).values
    bccc_medians = Xb_tr.median().values
    bccc_q99 = Xb_tr.quantile(0.99).values

    # Fit G5_JitterAug & G7_RobustnessBlend
    rng_g5 = np.random.RandomState(77)
    X_aug = pd.concat([X_m3, (X_m3 + rng_g5.normal(0, 0.05 * bccc_stds, size=X_m3.shape)).clip(lower=0.0)], axis=0).reset_index(drop=True)
    y_aug = np.concatenate([y_m3, y_m3])
    g5_stk, _, _, _ = fit_stacking_m3(X_aug, y_aug, seed=42)

    # Identify best individual model on Validation (RF, XGB, CatBoost)
    indiv_cands = [
        ("M3_RF", lambda X: rf_t.predict_proba(X)[:, 1]),
        ("M3_XGB", lambda X: xgb_t.predict_proba(X)[:, 1]),
        ("M3_CatBoost", lambda X: cat_t.predict_proba(X)[:, 1]),
    ]
    best_indiv_name, best_indiv_hf1, best_indiv_fn, best_indiv_th = None, -1.0, None, 0.50
    for iname, ifn in indiv_cands:
        th_i, hv_i, _ = select_val_threshold(ifn(Xb_va), yb_va, ifn(Xc_va), yc_va)
        print(f"  Val check individual {iname}: tau_val={th_i:.2f}, Val_HF1={hv_i:.6f}")
        if hv_i > best_indiv_hf1:
            best_indiv_hf1 = hv_i
            best_indiv_name = iname
            best_indiv_fn = ifn
            best_indiv_th = th_i

    sec15_models = [
        ("Frozen_M3_Stacking", lambda X: frozen_m3.predict_proba(X)[:, 1]),
        ("G1_MixedM3_Stacking", lambda X: g1_stk.predict_proba(X)[:, 1]),
        ("G5_JitterAug_Stacking", lambda X: g5_stk.predict_proba(X)[:, 1]),
        ("G7_RobustnessBlend", lambda X: 0.5 * g1_stk.predict_proba(X)[:, 1] + 0.5 * g5_stk.predict_proba(X)[:, 1]),
        (best_indiv_name, best_indiv_fn),
    ]

    val_th_rows = []
    model_val_taus = {}
    for mname, pfn in sec15_models:
        if mname == "Frozen_M3_Stacking":
            th_v, hv_v, mfpr_v = 0.80, harmonic_f1(
                compute_all_binary_metrics(yb_va, (pfn(Xb_va) >= 0.80).astype(int))["attack_f1"],
                compute_all_binary_metrics(yc_va, (pfn(Xc_va) >= 0.80).astype(int))["attack_f1"],
            ), 0.5 * (
                compute_all_binary_metrics(yb_va, (pfn(Xb_va) >= 0.80).astype(int))["fpr"] +
                compute_all_binary_metrics(yc_va, (pfn(Xc_va) >= 0.80).astype(int))["fpr"]
            )
        else:
            th_v, hv_v, mfpr_v = select_val_threshold(pfn(Xb_va), yb_va, pfn(Xc_va), yc_va)
        model_val_taus[mname] = th_v
        val_th_rows.append({"Model": mname, "Val_Selected_Tau": th_v, "Val_Harmonic_F1": hv_v, "Val_Mean_FPR": mfpr_v})

    df_val_th = pd.DataFrame(val_th_rows)
    df_val_th.to_csv(OUT11 / "SEC15_VALIDATION_THRESHOLDS.csv", index=False)
    print("=== Section 15 Validation-Selected Thresholds ===")
    print(df_to_md(df_val_th))

    # Build stratified 100k slice of CIC-DDoS2019 (preserving ALL 8,802 Benign + proportional attack sample) for fast multi-seed corruption eval, PLUS evaluate Full 916,859 clean!
    rng19 = np.random.RandomState(42)
    idx_neg19 = np.where(y19 == 0)[0]
    idx_pos19 = rng19.choice(np.where(y19 == 1)[0], 99120, replace=False)
    idx19_sub = np.sort(np.concatenate([idx_neg19, idx_pos19]))
    df19_sub = df19.iloc[idx19_sub].reset_index(drop=True)
    y19_sub = y19[idx19_sub]
    X19_sub = X19.iloc[idx19_sub].reset_index(drop=True)

    df_b_te_raw = df_b.iloc[b_te].reset_index(drop=True)
    df_c_te_raw = df_cf.iloc[c_te].reset_index(drop=True)

    cols = list(Xb_te.columns)
    rate_idx = [cols.index(c) for c in ["duration_sec", "packets_per_sec", "bytes_per_sec", "fwd_packets_per_sec", "bwd_packets_per_sec"]]
    hdr_idx = [cols.index(c) for c in ["fwd_hdr_per_pkt", "bwd_hdr_per_pkt", "fwd_header_ratio"]]
    len_idx = [cols.index(c) for c in ["packet_length_max", "packet_length_min", "packet_length_mean", "packet_length_std", "packet_length_cv"]]

    dom_specs = [
        ("BCCC_Test", Xb_te, df_b_te_raw, yb_te, "bccc"),
        ("CICIDS_Fri_Test", Xc_te, df_c_te_raw, yc_te, "cicids2017"),
        ("CIC-DDoS2019_ExtSub", X19_sub, df19_sub, y19_sub, "cicddos2019"),
    ]

    # Clean reference (full CIC-DDoS2019 916,859 for Ext Clean metrics + sub for clean baseline comparison)
    clean_metrics = {}
    for mname, pfn in sec15_models:
        tau_v = model_val_taus[mname]
        for th_mode, get_th in [("Val_Selected", lambda m: model_val_taus[m]), ("Diag_0.50", lambda m: 0.50)]:
            th = get_th(mname)
            pb = compute_all_binary_metrics(yb_te, (pfn(Xb_te) >= th).astype(int), pfn(Xb_te))
            pc = compute_all_binary_metrics(yc_te, (pfn(Xc_te) >= th).astype(int), pfn(Xc_te))
            p19f = compute_all_binary_metrics(y19, (pfn(X19) >= th).astype(int), pfn(X19))
            p19s = compute_all_binary_metrics(y19_sub, (pfn(X19_sub) >= th).astype(int), p19_sub := pfn(X19_sub))
            clean_metrics[(mname, th_mode)] = {
                "th": th,
                "bccc_f1": pb["attack_f1"], "cic_f1": pc["attack_f1"],
                "h_f1": harmonic_f1(pb["attack_f1"], pc["attack_f1"]),
                "ext_full_rec": p19f["recall"], "ext_full_balacc": p19f["balanced_accuracy"], "ext_full_auc": p19f["roc_auc"],
                "ext_sub_rec": p19s["recall"], "ext_sub_balacc": p19s["balanced_accuracy"],
            }

    seeds_sec15 = [42, 123, 2026]
    grid_rows = []

    def run_perturbation(pert_name, sev_lbl, sev_val, fn_make_X, include_ext=True):
        # Collect per-(model, th_mode, seed) domain F1s so H-F1 is computed per seed then averaged!
        seed_dom = {(mname, th_mode, sd): {} for mname, _ in sec15_models for th_mode in ["Val_Selected", "Diag_0.50"] for sd in seeds_sec15}
        for dname, Xc, df_r, yt, sch in dom_specs:
            if not include_ext and dname == "CIC-DDoS2019_ExtSub":
                continue
            for sd in seeds_sec15:
                Xp = fn_make_X(Xc, df_r, sch, sev_val, sd)
                for mname, pfn in sec15_models:
                    probs = pfn(Xp)
                    for th_mode, th in [("Val_Selected", model_val_taus[mname]), ("Diag_0.50", 0.50)]:
                        m = compute_all_binary_metrics(yt, (probs >= th).astype(int), probs)
                        seed_dom[(mname, th_mode, sd)][dname] = m

        for mname, _ in sec15_models:
            for th_mode in ["Val_Selected", "Diag_0.50"]:
                th = model_val_taus[mname] if th_mode == "Val_Selected" else 0.50
                hf1s, b_f1s, c_f1s, e_recs, e_bals = [], [], [], [], []
                for sd in seeds_sec15:
                    mb = seed_dom[(mname, th_mode, sd)]["BCCC_Test"]
                    mc = seed_dom[(mname, th_mode, sd)]["CICIDS_Fri_Test"]
                    b_f1s.append(mb["attack_f1"])
                    c_f1s.append(mc["attack_f1"])
                    hf1s.append(harmonic_f1(mb["attack_f1"], mc["attack_f1"]))
                    if include_ext:
                        me = seed_dom[(mname, th_mode, sd)]["CIC-DDoS2019_ExtSub"]
                        e_recs.append(me["recall"])
                        e_bals.append(me["balanced_accuracy"])
                clean_hf1 = clean_metrics[(mname, th_mode)]["h_f1"]
                mean_hf1 = float(np.mean(hf1s))
                grid_rows.append({
                    "Perturbation_Type": pert_name,
                    "Severity": sev_lbl,
                    "Model": mname,
                    "Threshold_Mode": th_mode,
                    "Threshold": th,
                    "Clean_Test_H_F1": clean_hf1,
                    "Noisy_Test_H_F1_Mean": mean_hf1,
                    "Noisy_Test_H_F1_Std": float(np.std(hf1s, ddof=1)),
                    "Degradation_pp": (clean_hf1 - mean_hf1) * 100.0,
                    "BCCC_F1_Mean": float(np.mean(b_f1s)),
                    "CICIDS_Fri_F1_Mean": float(np.mean(c_f1s)),
                    "Ext_Noisy_Recall_Mean": float(np.mean(e_recs)) if include_ext else np.nan,
                    "Ext_Noisy_BalAcc_Mean": float(np.mean(e_bals)) if include_ext else np.nan,
                })

    def make_gauss(Xc, df_r, sch, sigma, sd):
        r = np.random.RandomState(sd)
        return pd.DataFrame(np.clip(Xc.values + r.normal(0, sigma * bccc_stds, size=Xc.shape), 0.0, None), columns=Xc.columns, dtype=np.float32)

    def make_type_aware(Xc, df_r, sch, sigma, sd):
        return perturb_type_aware_h2(df_r, sch, sigma, sd)

    def make_indep_miss(Xc, df_r, sch, rate, sd):
        r = np.random.RandomState(sd)
        arr = Xc.values.copy()
        mask = r.rand(*arr.shape) < rate
        for j in range(arr.shape[1]):
            arr[mask[:, j], j] = bccc_medians[j]
        return pd.DataFrame(arr, columns=Xc.columns, dtype=np.float32)

    def make_group_miss(Xc, df_r, sch, grp_spec, sd):
        r = np.random.RandomState(sd)
        arr = Xc.values.copy()
        grp_name, frac = grp_spec
        idxs = rate_idx if grp_name == "rate" else (hdr_idx if grp_name == "hdr" else len_idx)
        row_mask = r.rand(arr.shape[0]) < frac
        for j in idxs:
            arr[row_mask, j] = bccc_medians[j]
        return pd.DataFrame(arr, columns=Xc.columns, dtype=np.float32)

    def make_outliers(Xc, df_r, sch, frac, sd):
        r = np.random.RandomState(sd)
        arr = Xc.values.copy()
        row_mask = r.rand(arr.shape[0]) < frac
        k_rows = int(row_mask.sum())
        if k_rows > 0:
            col_pick = r.randint(0, arr.shape[1], size=k_rows)
            rows_i = np.where(row_mask)[0]
            arr[rows_i, col_pick] = np.maximum(bccc_q99[col_pick] * 5.0, bccc_stds[col_pick] * 10.0)
        return pd.DataFrame(arr, columns=Xc.columns, dtype=np.float32)

    for s in [0.01, 0.05, 0.10, 0.20]:
        print(f"  -> Gaussian sigma={s}...", flush=True)
        run_perturbation("Gaussian", f"sigma={s}", s, make_gauss, include_ext=(s == 0.05))
    for s in [0.01, 0.05, 0.10, 0.20]:
        print(f"  -> TypeAware sigma={s}...", flush=True)
        run_perturbation("Type_Aware", f"sigma={s}", s, make_type_aware, include_ext=(s == 0.05))
    for mr in [0.05, 0.10, 0.20]:
        print(f"  -> IndepMissing rate={mr}...", flush=True)
        run_perturbation("Indep_Missing", f"rate={mr}", mr, make_indep_miss, include_ext=(mr == 0.10))
    for gname, gf in [("rate", 0.10), ("hdr", 0.10), ("len", 0.10), ("rate", 0.20)]:
        print(f"  -> GroupMissing {gname} frac={gf}...", flush=True)
        run_perturbation("Group_Missing", f"{gname}_frac={gf}", (gname, gf), make_group_miss, include_ext=False)
    for ofrac in [0.01, 0.05, 0.10]:
        print(f"  -> Outliers frac={ofrac}...", flush=True)
        run_perturbation("Outliers", f"frac={ofrac}", ofrac, make_outliers, include_ext=(ofrac == 0.05))

    df_grid = pd.DataFrame(grid_rows)
    df_grid.to_csv(OUT11 / "SEC15_ROBUSTNESS_FULL_GRID.csv", index=False)

    # Build Section 15.6 Required Summary Table (at Val_Selected threshold; macro avg across all 15 non-ext / key corruption stresses + sigma=0.05 Type-Aware & Gaussian)
    sum_rows = []
    for mname, _ in sec15_models:
        cm = clean_metrics[(mname, "Val_Selected")]
        sub_m = df_grid[(df_grid["Model"] == mname) & (df_grid["Threshold_Mode"] == "Val_Selected")]
        mean_noisy = float(sub_m["Noisy_Test_H_F1_Mean"].mean())
        g05 = float(sub_m[(sub_m["Perturbation_Type"] == "Gaussian") & (sub_m["Severity"] == "sigma=0.05")]["Noisy_Test_H_F1_Mean"].iloc[0])
        ta05 = float(sub_m[(sub_m["Perturbation_Type"] == "Type_Aware") & (sub_m["Severity"] == "sigma=0.05")]["Noisy_Test_H_F1_Mean"].iloc[0])
        sum_rows.append({
            "Model": mname,
            "Val_Selected_Threshold": cm["th"],
            "Clean_Test_H_F1": cm["h_f1"],
            "Mean_All_Corrupt_H_F1": mean_noisy,
            "Mean_Degradation_pp": (cm["h_f1"] - mean_noisy) * 100.0,
            "Gauss_s05_H_F1": g05,
            "TypeAware_s05_H_F1": ta05,
            "External_Clean_Recall_Pct": cm["ext_full_rec"] * 100.0,
            "External_Clean_BalAcc_Pct": cm["ext_full_balacc"] * 100.0,
            "External_Clean_ROC_AUC": cm["ext_full_auc"],
        })
    df_sum = pd.DataFrame(sum_rows)
    df_sum.to_csv(OUT11 / "SEC15_SUMMARY_TABLE.csv", index=False)
    print("=== Section 15.6 Required Summary Table ===")
    print(df_to_md(df_sum))

    # Plot Section 15 multi-model robustness comparison figure
    plt.rcParams.update({"font.family": "serif", "font.size": 9.0, "axes.grid": True, "grid.alpha": 0.25})
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.2))
    styles = {
        "Frozen_M3_Stacking": ("Frozen M3 Stacking (tau=0.80)", "#1f77b4", "-o"),
        "G1_MixedM3_Stacking": ("G1 Mixed M3 Stacking", "#17becf", "--s"),
        "G5_JitterAug_Stacking": ("G5 Jitter-Aug Stacking", "#2ca02c", "-^"),
        "G7_RobustnessBlend": ("G7 Blend (G1+G5)", "#ff7f0e", "-D"),
        best_indiv_name: (f"{best_indiv_name} (Best Single)", "#9467bd", ":v"),
    }
    for ax, (ptype, title, xvals, xl) in zip(axes, [
        ("Gaussian", "(a) Post-Feature Gaussian Noise", ["sigma=0.01", "sigma=0.05", "sigma=0.1", "sigma=0.2"], "Gaussian Noise Sigma"),
        ("Type_Aware", "(b) Type-Aware Physical Corruption", ["sigma=0.01", "sigma=0.05", "sigma=0.1", "sigma=0.2"], "Physical Primitive Sigma"),
        ("Indep_Missing", "(c) Independent Feature Missingness", ["rate=0.05", "rate=0.1", "rate=0.2"], "Missingness Rate"),
    ]):
        for mname, (lbl, col, fmt) in styles.items():
            sub = df_grid[(df_grid["Model"] == mname) & (df_grid["Threshold_Mode"] == "Val_Selected") & (df_grid["Perturbation_Type"] == ptype)]
            ys = [float(sub[sub["Severity"] == x]["Noisy_Test_H_F1_Mean"].iloc[0]) * 100.0 for x in xvals]
            ax.plot(range(len(xvals)), ys, fmt, color=col, linewidth=1.7, markersize=4.5, label=lbl)
        ax.set_xticks(range(len(xvals)))
        ax.set_xticklabels([x.split("=")[1] for x in xvals])
        ax.set_xlabel(xl)
        ax.set_ylabel("Represented Test H-F1 (%)")
        ax.set_title(title)
        ax.set_ylim(45, 102)
    axes[0].legend(loc="lower left", fontsize=7.5)
    plt.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(FIG11 / f"fig_sec15_robustness_comparison.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()
