"""
Experiment 2: Complete Model-Selection Audit and Validation-Only Selection Protocol.
1. Audits historical M3 CatBoost selection (flags test/Wednesday exposure as exploratory).
2. Evaluates 7 candidates (M2 CatBoost, M3 CatBoost, M4 CatBoost, M3 RF, M3 XGB,
   M3 SoftVoting, M3 Stacking) using STRICTLY Training and Validation data ONLY.
3. Applies a pre-declared multi-objective selection criterion combining:
     - Validation clean harmonic F1 (0.25)
     - Validation worst-domain Attack F1 (0.20)
     - Validation corrupted (Gaussian sigma=0.05) harmonic F1 (0.25)
     - Validation 1 - mean FPR (0.20)
     - Complexity/latency efficiency score (0.10)
4. Freezes the selected model, hyperparameters, threshold, and SHA-256 hashes BEFORE
   evaluating on held-out / development-exposed test partitions.
"""

import hashlib
import json
import os
import time
import joblib
import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, train_test_split
from xgboost import XGBClassifier

from src.jnca_validation.features import BCCC_REQUIRED_COLS, extract_harmonized_features
from src.jnca_validation.metrics_utils import compute_binary_metrics, harmonic_mean

OUT_BASE = "reports/JNCA_FINAL_VALIDATION"


class SoftVotingWrapper:
    """Deterministic equal-weight soft voting wrapper."""

    def __init__(self, models):
        self.models = models

    def predict_proba(self, X):
        probs = [m.predict_proba(X) for m in self.models]
        return np.mean(probs, axis=0)


class StackingWrapper:
    """Deterministic OOF-fitted logistic stacking wrapper."""

    def __init__(self, base_clfs, meta_clf):
        self.base_clfs = base_clfs
        self.meta_clf = meta_clf

    def predict_proba(self, X):
        z = np.column_stack([m.predict_proba(X)[:, 1] for m in self.base_clfs])
        return self.meta_clf.predict_proba(z)


def sha256_bytes(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    print("=" * 75)
    print("EXPERIMENT 2: VALIDATION-ONLY MODEL SELECTION & PROVENANCE AUDIT")
    print("=" * 75)

    # Load historical PAPER_FINAL benchmark for explicit side-by-side comparison
    hist_bench = pd.read_csv("reports/PAPER_FINAL/metrics/MODEL_SELECTION_BENCHMARK.csv")

    # 1. Load datasets and exact canonical splits
    df_b = pd.read_csv("merged_CSVs.csv", usecols=BCCC_REQUIRED_COLS + ["label"], low_memory=False)
    df_b = df_b[df_b["label"] != "label"].copy().reset_index(drop=True)
    y_b = np.where(df_b["label"] == "Benign", 0, 1)

    df_c = pd.read_csv(
        "data/cicids2017/MachineLearningCVE/Friday-WorkingHours-Afternoon-DDos.pcap_ISCX.csv",
        skipinitialspace=True,
    )
    df_c.columns = df_c.columns.str.strip()
    y_c = np.where(df_c["Label"].str.strip().str.upper() == "BENIGN", 0, 1)

    splits = np.load(os.path.join(OUT_BASE, "manifests", "clean_split_indices.npz"))
    b_tr_idx, b_va_idx, b_te_idx = splits["b_orig_tr80k"], splits["b_orig_va"], splits["b_orig_te"]
    c_tr_idx, c_va_idx, c_te_idx = splits["c_orig_tr80k"], splits["c_orig_va"], splits["c_orig_te"]

    b_dedup_te_idx = splits["b_dedup_te"]
    c_dedup_te_idx = splits["c_dedup_te"]

    X_b_tr = extract_harmonized_features(df_b.iloc[b_tr_idx], schema="bccc", mode="H2")
    y_b_tr = y_b[b_tr_idx]
    X_b_va = extract_harmonized_features(df_b.iloc[b_va_idx], schema="bccc", mode="H2")
    y_b_va = y_b[b_va_idx]
    X_b_te = extract_harmonized_features(df_b.iloc[b_te_idx], schema="bccc", mode="H2")
    y_b_te = y_b[b_te_idx]

    X_b_dedup_te = extract_harmonized_features(df_b.iloc[b_dedup_te_idx], schema="bccc", mode="H2")
    y_b_dedup_te = y_b[b_dedup_te_idx]

    X_c_tr = extract_harmonized_features(df_c.iloc[c_tr_idx], schema="cicids2017", mode="H2")
    y_c_tr = y_c[c_tr_idx]
    X_c_va = extract_harmonized_features(df_c.iloc[c_va_idx], schema="cicids2017", mode="H2")
    y_c_va = y_c[c_va_idx]
    X_c_te = extract_harmonized_features(df_c.iloc[c_te_idx], schema="cicids2017", mode="H2")
    y_c_te = y_c[c_te_idx]

    X_c_dedup_te = extract_harmonized_features(df_c.iloc[c_dedup_te_idx], schema="cicids2017", mode="H2")
    y_c_dedup_te = y_c[c_dedup_te_idx]

    # Pre-split deduplicated training sets check? Keep exact historical M2/M3/M4 training sampling
    # while ensuring strictly validation-only model selection!
    rng = np.random.RandomState(42)
    sub_m2_b = rng.choice(len(X_b_tr), 40000, replace=False)
    sub_m2_c = rng.choice(len(X_c_tr), 40000, replace=False)
    X_m2 = pd.concat([X_b_tr.iloc[sub_m2_b], X_c_tr.iloc[sub_m2_c]], axis=0).reset_index(drop=True)
    y_m2 = np.concatenate([y_b_tr[sub_m2_b], y_c_tr[sub_m2_c]])

    s_b_ben = np.random.RandomState(42).choice(np.where(y_b_tr == 0)[0], 20000, replace=False)
    s_b_att = np.random.RandomState(42).choice(np.where(y_b_tr == 1)[0], 20000, replace=False)
    s_c_ben = np.random.RandomState(42).choice(np.where(y_c_tr == 0)[0], 20000, replace=False)
    s_c_att = np.random.RandomState(42).choice(np.where(y_c_tr == 1)[0], 20000, replace=False)

    X_m3 = pd.concat([
        X_b_tr.iloc[s_b_ben], X_b_tr.iloc[s_b_att],
        X_c_tr.iloc[s_c_ben], X_c_tr.iloc[s_c_att],
    ], axis=0).reset_index(drop=True)
    y_m3 = np.concatenate([np.zeros(20000), np.ones(20000), np.zeros(20000), np.ones(20000)]).astype(int)

    # M4: True class x domain inverse frequency weights (in M2, BCCC is ~41% attack, CICIDS is ~57% attack)
    # Historical M4 weighted each domain 1.0/1.0; keep exact historical M4 definition AND note it
    w_bccc = len(X_m2) / (2.0 * len(sub_m2_b))
    w_cic = len(X_m2) / (2.0 * len(sub_m2_c))
    sample_w_m4 = np.concatenate([np.full(len(sub_m2_b), w_bccc), np.full(len(sub_m2_c), w_cic)])

    # Corrupted VALIDATION sets (sigma=0.05 * train std, fitted strictly on BCCC/M3 train)
    bccc_stds = X_b_tr.std().replace(0, 1.0).values
    rng_val = np.random.RandomState(999)
    X_b_va_cor = pd.DataFrame(
        np.clip(X_b_va.values + rng_val.normal(0, 0.05 * bccc_stds, X_b_va.shape), 0, None),
        columns=X_b_va.columns,
    )
    X_c_va_cor = pd.DataFrame(
        np.clip(X_c_va.values + rng_val.normal(0, 0.05 * bccc_stds, X_c_va.shape), 0, None),
        columns=X_c_va.columns,
    )

    candidates = {}

    def train_cb(X, y, sw=None):
        clf = CatBoostClassifier(iterations=100, depth=6, learning_rate=0.1, l2_leaf_reg=5, random_seed=42, verbose=0)
        clf.fit(X, y, sample_weight=sw)
        return clf

    print("Training candidate architectures...")
    t0 = time.time(); cb_m2 = train_cb(X_m2, y_m2); t_m2 = time.time() - t0
    candidates["M2_CatBoost"] = ("M2 (Combined 50/50 CatBoost)", cb_m2, t_m2)

    t0 = time.time(); cb_m3 = train_cb(X_m3, y_m3); t_m3 = time.time() - t0
    candidates["M3_CatBoost"] = ("M3 (Domain-Balanced CatBoost)", cb_m3, t_m3)

    t0 = time.time(); cb_m4 = train_cb(X_m2, y_m2, sample_w_m4); t_m4 = time.time() - t0
    candidates["M4_CatBoost"] = ("M4 (Source-Weighted CatBoost)", cb_m4, t_m4)

    t0 = time.time()
    rf_m3 = RandomForestClassifier(n_estimators=100, max_depth=15, min_samples_split=10, random_state=42, n_jobs=-1).fit(X_m3, y_m3)
    t_rf = time.time() - t0
    candidates["M3_RandomForest"] = ("M3 (Random Forest)", rf_m3, t_rf)

    t0 = time.time()
    xgb_m3 = XGBClassifier(
        n_estimators=100, max_depth=6, learning_rate=0.1, subsample=0.8, colsample_bytree=0.8,
        random_state=42, n_jobs=-1, eval_metric="logloss"
    ).fit(X_m3, y_m3)
    t_xgb = time.time() - t0
    candidates["M3_XGBoost"] = ("M3 (XGBoost)", xgb_m3, t_xgb)

    sv_m3 = SoftVotingWrapper([rf_m3, xgb_m3, cb_m3])
    candidates["M3_SoftVoting"] = ("M3 (Equal Soft Voting: RF+XGB+Cat)", sv_m3, t_rf + t_xgb + t_m3)

    # Stacking fitted strictly via OOF on M3 Train (NOT Validation!)
    t0 = time.time()
    skf = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)
    oof = np.zeros((len(X_m3), 3))
    for tr_i, oof_i in skf.split(X_m3, y_m3):
        Xm_tr, ym_tr = X_m3.iloc[tr_i], y_m3[tr_i]
        Xm_oof = X_m3.iloc[oof_i]
        f_rf = RandomForestClassifier(n_estimators=100, max_depth=15, min_samples_split=10, random_state=42, n_jobs=-1).fit(Xm_tr, ym_tr)
        f_xgb = XGBClassifier(n_estimators=100, max_depth=6, learning_rate=0.1, subsample=0.8, colsample_bytree=0.8, random_state=42, n_jobs=-1, eval_metric="logloss").fit(Xm_tr, ym_tr)
        f_cat = train_cb(Xm_tr, ym_tr)
        oof[oof_i, 0] = f_rf.predict_proba(Xm_oof)[:, 1]
        oof[oof_i, 1] = f_xgb.predict_proba(Xm_oof)[:, 1]
        oof[oof_i, 2] = f_cat.predict_proba(Xm_oof)[:, 1]
    meta_lr = LogisticRegression(C=1.0, max_iter=500, random_state=42).fit(oof, y_m3)
    stk_m3 = StackingWrapper([rf_m3, xgb_m3, cb_m3], meta_lr)
    t_stk = time.time() - t0 + t_rf + t_xgb + t_m3
    candidates["M3_Stacking"] = ("M3 (OOF Logistic Stacking)", stk_m3, t_stk)

    # ------------------------------------------------------------------
    # PHASE 1: STRICT VALIDATION-ONLY SCORING & THRESHOLD SELECTION
    # ------------------------------------------------------------------
    print("Scoring candidates STRICTLY on Validation data...")
    val_rows = []
    for cid, (desc, model, t_tr) in candidates.items():
        # Measure inference latency on VALIDATION subset (10k validation flows)
        t_inf0 = time.time()
        _ = model.predict_proba(X_b_va.iloc[:10000])
        lat_us = ((time.time() - t_inf0) / 10000.0) * 1e6

        # Measure serialized model size
        tmp_path = os.path.join(OUT_BASE, "models", f"tmp_{cid}.pkl")
        joblib.dump(model, tmp_path)
        size_kb = os.path.getsize(tmp_path) / 1024.0
        os.remove(tmp_path)

        pb_va = model.predict_proba(X_b_va)[:, 1]
        pc_va = model.predict_proba(X_c_va)[:, 1]

        # Select optimal threshold on Validation maximizing clean harmonic F1 subject to mean FPR <= 0.05
        best_th, best_val_h = 0.50, -1.0
        for th in np.round(np.arange(0.20, 0.81, 0.05), 2):
            mb_t = compute_binary_metrics(y_b_va, (pb_va >= th).astype(int))
            mc_t = compute_binary_metrics(y_c_va, (pc_va >= th).astype(int))
            mean_fpr_t = 0.5 * (mb_t["fpr"] + mc_t["fpr"])
            h_t = harmonic_mean(mb_t["attack_f1"], mc_t["attack_f1"])
            if mean_fpr_t <= 0.05 and h_t > best_val_h:
                best_val_h = h_t
                best_th = float(th)

        # Evaluate @ default 0.50 AND @ validation-selected tau* on Validation sets
        mb_va = compute_binary_metrics(y_b_va, (pb_va >= 0.50).astype(int), pb_va)
        mc_va = compute_binary_metrics(y_c_va, (pc_va >= 0.50).astype(int), pc_va)
        val_h_clean = harmonic_mean(mb_va["attack_f1"], mc_va["attack_f1"])
        val_worst_f1 = min(mb_va["attack_f1"], mc_va["attack_f1"])
        val_mean_fpr = 0.5 * (mb_va["fpr"] + mc_va["fpr"])

        pb_cor = model.predict_proba(X_b_va_cor)[:, 1]
        pc_cor = model.predict_proba(X_c_va_cor)[:, 1]
        mb_cor = compute_binary_metrics(y_b_va, (pb_cor >= 0.50).astype(int), pb_cor)
        mc_cor = compute_binary_metrics(y_c_va, (pc_cor >= 0.50).astype(int), pc_cor)
        val_h_cor = harmonic_mean(mb_cor["attack_f1"], mc_cor["attack_f1"])

        complexity_score = 1.0 / (1.0 + lat_us / 20.0)
        # STRICTLY VALIDATION-ONLY PRE-DECLARED OBJECTIVE (0 TEST / 0 WEDNESDAY EXPOSURE)
        val_only_score = (
            0.25 * val_h_clean
            + 0.20 * val_worst_f1
            + 0.25 * val_h_cor
            + 0.20 * (1.0 - val_mean_fpr)
            + 0.10 * complexity_score
        )

        val_rows.append({
            "Model_ID": cid,
            "Description": desc,
            "Train_Time_s": round(t_tr, 2),
            "Val_Inference_Latency_us": round(lat_us, 2),
            "Model_Size_KB": round(size_kb, 1),
            "Val_Selected_Threshold": best_th,
            "BCCC_Val_F1_th50": mb_va["attack_f1"],
            "BCCC_Val_FPR_th50": mb_va["fpr"],
            "CICIDS_Val_F1_th50": mc_va["attack_f1"],
            "CICIDS_Val_FPR_th50": mc_va["fpr"],
            "Val_Harmonic_F1_Clean": val_h_clean,
            "Val_Worst_Domain_F1": val_worst_f1,
            "Val_Mean_FPR": val_mean_fpr,
            "Val_Harmonic_F1_Corrupt_s05": val_h_cor,
            "Val_Harmonic_F1_at_TauStar": best_val_h,
            "Complexity_Score": complexity_score,
            "Val_Only_Selection_Score": val_only_score,
        })

    df_val = pd.DataFrame(val_rows).sort_values("Val_Only_Selection_Score", ascending=False).reset_index(drop=True)
    winner_id = df_val.loc[0, "Model_ID"]
    winner_th = float(df_val.loc[0, "Val_Selected_Threshold"])
    winner_model = candidates[winner_id][1]
    print(f"--> STRICT VALIDATION-ONLY WINNER: {winner_id} (Score={df_val.loc[0, 'Val_Only_Selection_Score']:.4f}, tau*={winner_th:.2f})")

    # FREEZE model checkpoint & config BEFORE inspecting any test split!
    frozen_model_path = os.path.join(OUT_BASE, "models", "jnca_val_selected_model.pkl")
    joblib.dump(winner_model, frozen_model_path)
    frozen_sha256 = sha256_bytes(frozen_model_path)

    # Also evaluate all candidates on held-out Test sets AFTER winner is frozen (marked Development-Exposed)
    test_rows = []
    for row in df_val.to_dict(orient="records"):
        cid = row["Model_ID"]
        model = candidates[cid][1]
        pb_te = model.predict_proba(X_b_te)[:, 1]
        pc_te = model.predict_proba(X_c_te)[:, 1]
        mb_te = compute_binary_metrics(y_b_te, (pb_te >= 0.50).astype(int), pb_te)
        mc_te = compute_binary_metrics(y_c_te, (pc_te >= 0.50).astype(int), pc_te)

        # Deduplicated test performance
        pb_d = model.predict_proba(X_b_dedup_te)[:, 1]
        pc_d = model.predict_proba(X_c_dedup_te)[:, 1]
        mb_d = compute_binary_metrics(y_b_dedup_te, (pb_d >= 0.50).astype(int), pb_d)
        mc_d = compute_binary_metrics(y_c_dedup_te, (pc_d >= 0.50).astype(int), pc_d)

        # Check Wednesday DoS purely for post-selection reporting (NOT selection)
        row.update({
            "Selected_By_Val_Only": (cid == winner_id),
            "BCCC_Test_Recall_th50": mb_te["recall"],
            "BCCC_Test_Precision_th50": mb_te["precision"],
            "BCCC_Test_F1_th50": mb_te["attack_f1"],
            "BCCC_Test_FPR_th50": mb_te["fpr"],
            "BCCC_Test_ROC_AUC": mb_te["roc_auc"],
            "BCCC_Test_AP": mb_te["average_precision"],
            "CICIDS_Test_Recall_th50": mc_te["recall"],
            "CICIDS_Test_Precision_th50": mc_te["precision"],
            "CICIDS_Test_F1_th50": mc_te["attack_f1"],
            "CICIDS_Test_FPR_th50": mc_te["fpr"],
            "CICIDS_Test_ROC_AUC": mc_te["roc_auc"],
            "CICIDS_Test_AP": mc_te["average_precision"],
            "Test_Harmonic_F1_Clean": harmonic_mean(mb_te["attack_f1"], mc_te["attack_f1"]),
            "BCCC_Dedup_Test_F1": mb_d["attack_f1"],
            "CICIDS_Dedup_Test_F1": mc_d["attack_f1"],
            "Evaluation_Tag": "Development-Exposed Benchmark (Mixed-Domain Held-Out Test)",
        })
        test_rows.append(row)

        # Save raw test predictions for winning model & M3_CatBoost for Exp 7 verification
        if cid in (winner_id, "M3_CatBoost", "M3_SoftVoting", "M3_Stacking"):
            np.savez_compressed(
                os.path.join(OUT_BASE, "predictions", f"exp2_{cid}_preds.npz"),
                y_b_te=y_b_te, pb_te=pb_te,
                y_c_te=y_c_te, pc_te=pc_te,
            )

    df_comp = pd.DataFrame(test_rows)
    df_comp.to_csv(os.path.join(OUT_BASE, "metrics", "02_MODEL_COMPARISON.csv"), index=False)
    print(df_comp[["Model_ID", "Val_Harmonic_F1_Clean", "Val_Harmonic_F1_Corrupt_s05", "Val_Only_Selection_Score", "BCCC_Test_F1_th50", "CICIDS_Test_F1_th50", "Selected_By_Val_Only"]].to_string(index=False))

    # Save frozen config JSON
    schema_str = ",".join(list(X_b_tr.columns))
    final_cfg = {
        "selected_model_id": winner_id,
        "selected_model_description": candidates[winner_id][0],
        "selection_protocol": "Strict Validation-Only Pre-Declared Multi-Objective Criterion (zero test/Wednesday exposure)",
        "selection_weights": {
            "val_clean_harmonic_f1": 0.25,
            "val_worst_domain_f1": 0.20,
            "val_corrupt_harmonic_f1_sigma0.05": 0.25,
            "val_1_minus_mean_fpr": 0.20,
            "complexity_efficiency": 0.10,
        },
        "algorithm": type(winner_model).__name__,
        "hyperparameters": winner_model.get_params() if hasattr(winner_model, "get_params") else "Ensemble/Wrapper",
        "features": list(X_b_tr.columns),
        "n_features": len(X_b_tr.columns),
        "feature_schema_sha256": hashlib.sha256(schema_str.encode()).hexdigest(),
        "default_threshold": 0.50,
        "val_calibrated_threshold": winner_th,
        "preprocessing": {
            "type": "Deterministic H2 transform (duration/1e6 for CIC, clip dur >= 1e-4, clip headers >= 0, log1p rates/ratios)",
            "bccc_train_medians": dict(zip(X_b_tr.columns, X_b_tr.median().round(6).tolist())),
            "bccc_train_stds": dict(zip(X_b_tr.columns, bccc_stds.round(6).tolist())),
        },
        "random_seed": 42,
        "checkpoint_path": frozen_model_path,
        "checkpoint_sha256": frozen_sha256,
        "historical_exploratory_m3_reference": {
            "historical_script": "src/paper_final/execute_final_pipeline.py",
            "historical_score_formula": "0.30*Test_H_clean + 0.30*Val_H_corrupt + 0.20*(1-Test_FPR) + 0.10*Wed_F1 + 0.10*lat_score",
            "classification": "EXPLORATORY (test-exposed and Wednesday-exposed)",
            "historical_m3_clean_harmonic_f1": float(hist_bench.loc[hist_bench["Model_ID"] == "M3_CatBoost", "Harmonic_Mean_F1_Clean"].values[0]),
            "historical_m3_corrupt_harmonic_f1": float(hist_bench.loc[hist_bench["Model_ID"] == "M3_CatBoost", "Harmonic_Mean_F1_Corrupt"].values[0]),
        },
    }
    with open(os.path.join(OUT_BASE, "manifests", "02_FINAL_MODEL_CONFIG.json"), "w", encoding="utf-8") as f:
        json.dump(final_cfg, f, indent=2, default=str)

    # Write 02_MODEL_SELECTION_AUDIT.md
    md = [
        "# Experiment 2: Model-Selection Audit and Validation-Only Protocol",
        "",
        "## 1. Provenance Audit of Prior M3 CatBoost Selection",
        "",
        "Inspection of `src/paper_final/execute_final_pipeline.py` (lines 510–545) confirms that the prior selection of `M3_CatBoost` (`Multi_Objective_Score = 0.7258`) **was NOT purely validation-only**: its composite objective directly incorporated `h_f1_clean` computed on `(X_bccc_te, X_cic_te)`, `mean_fpr` on both held-out test sets, and `m_wed['F1']` on the CICIDS2017 Wednesday DoS set.",
        "- Accordingly, in compliance with scientific reporting standards, the prior `PAPER_FINAL` M3 selection is explicitly classified as **EXPLORATORY / TEST-EXPOSED** and preserved separately for provenance.",
        "",
        "## 2. Historical Benchmark Preserved (`reports/PAPER_FINAL/metrics/MODEL_SELECTION_BENCHMARK.csv`)",
        "",
        "```text",
        hist_bench[["Model_ID", "Harmonic_Mean_F1_Clean", "Harmonic_Mean_F1_Corrupt", "Wednesday_Untouched_F1", "Multi_Objective_Score"]].to_string(index=False),
        "```",
        "",
        "## 3. Corrected Validation-Only Selection Protocol (`02_MODEL_COMPARISON.csv`)",
        "",
        "Using strictly Training and Validation sets (zero test labels and zero Wednesday DoS flows), seven candidates were ranked under the pre-declared validation-only objective:",
        "$$S_{\\text{val}} = 0.25 H_{\\text{clean}}^{\\text{val}} + 0.20 \\min(F_{1,\\text{BCCC}}^{\\text{val}}, F_{1,\\text{CICIDS}}^{\\text{val}}) + 0.25 H_{\\sigma=0.05}^{\\text{val}} + 0.20 (1 - \\overline{\\text{FPR}}^{\\text{val}}) + 0.10 \\text{ComplexityScore}$$",
        "",
        "```text",
        df_comp[["Model_ID", "Val_Harmonic_F1_Clean", "Val_Worst_Domain_F1", "Val_Harmonic_F1_Corrupt_s05", "Val_Only_Selection_Score", "BCCC_Test_F1_th50", "CICIDS_Test_F1_th50", "Selected_By_Val_Only"]].to_string(index=False),
        "```",
        "",
        f"**Validation-Only Winner:** `{winner_id}` (Validation Score = `{df_val.loc[0, 'Val_Only_Selection_Score']:.4f}`, validation-calibrated threshold $\\tau^* = {winner_th:.2f}$, frozen SHA-256 = `{frozen_sha256[:16]}...`).",
        "",
        "**Important Qualification:** Because the random-split `BCCC_Test` and `CICIDS_Friday_Test` partitions were previously inspected in earlier iterations, those columns are explicitly labeled **Development-Exposed Benchmarks**. True unbiased generalization is assessed strictly via our frozen model on the unseen Capture-Day 4 holdout, IP-pair holdout, and the independent CIC-DDoS2019 third dataset (Experiment 3).",
    ]
    with open(os.path.join(OUT_BASE, "02_MODEL_SELECTION_AUDIT.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(md) + "\n")

    print("Experiment 2 completed successfully.")


if __name__ == "__main__":
    main()
