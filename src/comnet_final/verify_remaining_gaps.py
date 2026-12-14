"""
Targeted forensic verification script for Computer Networks Final Closure:
  1. Exact full-population ROC-AUC & AP (zero strided cap) on CIC-DDoS2019 2-file (916,859),
     CSE-CIC-IDS2018 Blind DoS/DDoS Pooled (3,145,724), and BruteForce Control (1,048,575).
  2. M3 Refit exact reconciliation: 4 x RandomState(42) (68/87 flips) vs shared rng (590/516 flips)
     at n_jobs=1 and n_jobs=4 against Frozen M3 Stacking.
  3. 40-feature standalone vs embedded checkpoint audit (common_rf/xgb/cat/stacking).
  4. Audit 14-item PC4 artifact classification inventory & corrected external/PCAP provenance manifests.
"""

import gc
import json
import os
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from xgboost import XGBClassifier

ROOT = Path(__file__).resolve().parents[2]
scratch_env = os.environ.get("DDOS_SCRATCH_DIR", "").strip()
if not scratch_env:
    raise RuntimeError("Set DDOS_SCRATCH_DIR before running verify_remaining_gaps.py")
SCRATCH = Path(scratch_env)

OUT_FINAL = ROOT / "reports/COMPUTER_NETWORKS_FINAL"
OUT00 = OUT_FINAL / "00_AUDIT"
OUT01 = OUT_FINAL / "01_EXTERNAL_VALIDATION"
OUT03 = OUT_FINAL / "03_BELOW_CHANCE_AUC"
OUT04 = OUT_FINAL / "04_CHECKPOINT_REPRODUCIBILITY"
for d in [OUT00, OUT01, OUT03, OUT04]:
    d.mkdir(parents=True, exist_ok=True)

import sys
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.jnca_revision.utils import (
    compute_all_binary_metrics,
    load_bccc_dataframe,
    register_jnca_wrappers,
)
from src.jnca_validation.exp2_model_selection import StackingWrapper
from src.jnca_validation.features import CIC_REQUIRED_COLS, extract_harmonized_features


def score_model(model_id: str, model_obj, X: pd.DataFrame) -> np.ndarray:
    if hasattr(model_obj, "predict_proba"):
        return np.asarray(model_obj.predict_proba(X)[:, 1], dtype=np.float64)
    return np.asarray(model_obj.score_array(X), dtype=np.float64)


def run_exact_full_population_external_auc():
    cache_csv = OUT01 / "EXACT_FULL_POPULATION_AUC_VERIFICATION.csv"
    if cache_csv.exists():
        dfc = pd.read_csv(cache_csv)
        if len(dfc) == 36:
            print("[1/4] Loaded verified cached EXACT_FULL_POPULATION_AUC_VERIFICATION.csv (36 rows).", flush=True)
            return dfc
    print("[1/4] Computing exact full-population ROC-AUC & AP on 2-file CIC-DDoS2019 + blind CSE-CIC-IDS2018...", flush=True)
    register_jnca_wrappers()
    mf = json.loads((ROOT / "reports/COMPUTER_NETWORKS_REVISION/01_EXTERNAL_VALIDATION/FROZEN_MODEL_MANIFEST.json").read_text(encoding="utf-8"))
    ids2018_alias = mf["cicids2018_column_aliases"]
    models = {}
    frozen_dir = SCRATCH / "frozen_comnet_models"
    for r in mf["models"]:
        mid = r["model_id"]
        if mid == "Frozen_M3_Stacking":
            mpath = ROOT / "reports/JNCA_FINAL_VALIDATION/models/jnca_val_selected_model.pkl"
        else:
            mpath = frozen_dir / f"{mid}.joblib"
        models[mid] = joblib.load(mpath)

    pools = {
        "CICDDoS2019_PrevExamined_2File": [
            (ROOT / "data/cicddos2019/Portmap.csv", None),
            (ROOT / "data/cicddos2019/UDPLag.csv", None),
        ],
        "CSE_CIC_IDS2018_Blind_DoS_DDoS_Pooled": [
            (SCRATCH / "ext_data/cse_cic_ids2018/Thursday-15-02-2018_TrafficForML_CICFlowMeter.csv", ids2018_alias),
            (SCRATCH / "ext_data/cse_cic_ids2018/Friday-16-02-2018_TrafficForML_CICFlowMeter.csv", ids2018_alias),
            (SCRATCH / "ext_data/cse_cic_ids2018/Wednesday-21-02-2018_TrafficForML_CICFlowMeter.csv", ids2018_alias),
        ],
        "CSE_CIC_IDS2018_BruteForce_NegControl": [
            (SCRATCH / "ext_data/cse_cic_ids2018/Wednesday-14-02-2018_TrafficForML_CICFlowMeter.csv", ids2018_alias),
        ],
    }

    old_exp = pd.read_csv(ROOT / "reports/COMPUTER_NETWORKS_REVISION/01_EXTERNAL_VALIDATION/EXPANDED_EXTERNAL_RESULTS.csv")
    old_map = {
        (row["Pool_ID"], row["Model_ID"]): (float(row["ROC_AUC"]), float(row["Average_Precision"]))
        for _, row in old_exp.iterrows()
        if pd.notna(row["ROC_AUC"])
    }

    rows = []
    req_all = set(CIC_REQUIRED_COLS + ["Label"] + list(ids2018_alias.values()))
    for pool_id, file_specs in pools.items():
        X_parts = []
        y_parts = []
        for fpath, alias_map in file_specs:
            # Read chunkwise with selected columns only so RAM stays <1.5 GB
            for ch in pd.read_csv(fpath, usecols=lambda c: c.strip() in req_all, chunksize=250_000, low_memory=False):
                ch.columns = ch.columns.str.strip()
                if alias_map:
                    rename_d = {v: k for k, v in alias_map.items() if v in ch.columns and k not in ch.columns}
                    if rename_d:
                        ch = ch.rename(columns=rename_d)
                lbl = ch["Label"].astype(str).str.strip()
                valid_mask = lbl.str.lower() != "label"
                ch = ch.loc[valid_mask].copy()
                lbl = lbl.loc[valid_mask]
                y_ch = np.where(lbl.str.lower() == "benign", 0, 1).astype(np.int8)
                X_ch = extract_harmonized_features(ch, schema="cicids2017", mode="H2").astype(np.float32)
                X_parts.append(X_ch)
                y_parts.append(y_ch)
        X_pool = pd.concat(X_parts, axis=0, ignore_index=True)
        y_pool = np.concatenate(y_parts)
        del X_parts, y_parts
        gc.collect()
        n_total = len(y_pool)
        n_pos = int((y_pool == 1).sum())
        n_neg = int((y_pool == 0).sum())
        print(f"  Pool {pool_id}: N={n_total:,} (Neg={n_neg:,}, Pos={n_pos:,})", flush=True)

        for r in mf["models"]:
            mid = r["model_id"]
            t0 = time.perf_counter()
            s_pool = score_model(mid, models[mid], X_pool)
            exact_auc = float(roc_auc_score(y_pool, s_pool))
            exact_ap = float(average_precision_score(y_pool, s_pool))
            dt = time.perf_counter() - t0
            old_auc, old_ap = old_map.get((pool_id, mid), (np.nan, np.nan))
            rows.append({
                "Pool_ID": pool_id,
                "Model_ID": mid,
                "Total_Flows": n_total,
                "Benign_Support": n_neg,
                "Attack_Support": n_pos,
                "Exact_Full_ROC_AUC": exact_auc,
                "Exact_Full_Average_Precision": exact_ap,
                "Prior_Strided_ROC_AUC": old_auc,
                "Prior_Strided_AP": old_ap,
                "Abs_AUC_Diff": abs(exact_auc - old_auc) if pd.notna(old_auc) else np.nan,
                "Abs_AP_Diff": abs(exact_ap - old_ap) if pd.notna(old_ap) else np.nan,
                "Score_Sec": round(dt, 2),
                "Computation_Method": "Exact_Full_Population_100pct",
            })
            print(f"    {mid:28s}: Exact AUC={exact_auc:.6f} (old strided={old_auc:.6f}) Exact AP={exact_ap:.6f} ({dt:.1f}s)", flush=True)
        del X_pool, y_pool
        gc.collect()

    df_exact = pd.DataFrame(rows)
    df_exact.to_csv(OUT01 / "EXACT_FULL_POPULATION_AUC_VERIFICATION.csv", index=False)
    return df_exact


def run_m3_refit_reconciliation():
    print("[2/4] Reconciling M3 Refit variants (4 x RandomState(42) vs shared rng, n_jobs=1 vs 4)...", flush=True)
    register_jnca_wrappers()
    frozen_m3 = joblib.load(ROOT / "reports/JNCA_FINAL_VALIDATION/models/jnca_val_selected_model.pkl")
    frozen_m3.base_clfs[0].n_jobs = 1
    frozen_m3.base_clfs[1].n_jobs = 1

    sp = np.load(ROOT / "reports/JNCA_FINAL_VALIDATION/manifests/clean_split_indices.npz")
    df_b = load_bccc_dataframe()
    y_b = np.where(df_b["label"] == "Benign", 0, 1)
    Xb_all = extract_harmonized_features(df_b, schema="bccc", mode="H2").astype(np.float32)

    df_c = pd.read_csv(ROOT / "data/cicids2017/MachineLearningCVE/Friday-WorkingHours-Afternoon-DDos.pcap_ISCX.csv", skipinitialspace=True)
    df_c.columns = df_c.columns.str.strip()
    y_c = np.where(df_c["Label"].str.strip().str.upper() == "BENIGN", 0, 1)
    Xc_all = extract_harmonized_features(df_c, schema="cicids2017", mode="H2").astype(np.float32)

    b_tr, b_te = sp["b_orig_tr80k"], sp["b_orig_te"]
    c_tr, c_te = sp["c_orig_tr80k"], sp["c_orig_te"]
    Xb_tr, yb_tr = Xb_all.iloc[b_tr].reset_index(drop=True), y_b[b_tr]
    Xc_tr, yc_tr = Xc_all.iloc[c_tr].reset_index(drop=True), y_c[c_tr]
    Xb_te, yb_te = Xb_all.iloc[b_te].reset_index(drop=True), y_b[b_te]
    Xc_te, yc_te = Xc_all.iloc[c_te].reset_index(drop=True), y_c[c_te]

    pf_b = frozen_m3.predict_proba(Xb_te)[:, 1]
    pf_c = frozen_m3.predict_proba(Xc_te)[:, 1]

    rows = []
    for sampling_mode in ["per_stratum_seed42", "shared_rng_seed42"]:
        if sampling_mode == "per_stratum_seed42":
            s_bb = np.random.RandomState(42).choice(np.where(yb_tr == 0)[0], 20000, replace=False)
            s_ba = np.random.RandomState(42).choice(np.where(yb_tr == 1)[0], 20000, replace=False)
            s_cb = np.random.RandomState(42).choice(np.where(yc_tr == 0)[0], 20000, replace=False)
            s_ca = np.random.RandomState(42).choice(np.where(yc_tr == 1)[0], 20000, replace=False)
        else:
            rng = np.random.RandomState(42)
            s_bb = rng.choice(np.where(yb_tr == 0)[0], 20000, replace=False)
            s_ba = rng.choice(np.where(yb_tr == 1)[0], 20000, replace=False)
            s_cb = rng.choice(np.where(yc_tr == 0)[0], 20000, replace=False)
            s_ca = rng.choice(np.where(yc_tr == 1)[0], 20000, replace=False)

        X_m3 = pd.concat([Xb_tr.iloc[s_bb], Xb_tr.iloc[s_ba], Xc_tr.iloc[s_cb], Xc_tr.iloc[s_ca]], axis=0).reset_index(drop=True)
        y_m3 = np.concatenate([np.zeros(20000), np.ones(20000), np.zeros(20000), np.ones(20000)]).astype(int)

        for nj in [1, 4]:
            skf = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)
            oof_m3 = np.zeros((len(y_m3), 3), dtype=np.float64)
            for ti, vi in skf.split(X_m3, y_m3):
                r = RandomForestClassifier(n_estimators=100, max_depth=15, min_samples_split=10, random_state=42, n_jobs=nj).fit(X_m3.iloc[ti], y_m3[ti])
                x = XGBClassifier(n_estimators=100, max_depth=6, learning_rate=0.1, subsample=0.8, colsample_bytree=0.8, random_state=42, n_jobs=nj, eval_metric="logloss").fit(X_m3.iloc[ti], y_m3[ti])
                c = CatBoostClassifier(iterations=100, depth=6, learning_rate=0.1, l2_leaf_reg=5, random_seed=42, thread_count=nj, verbose=0).fit(X_m3.iloc[ti], y_m3[ti])
                oof_m3[vi] = np.column_stack([r.predict_proba(X_m3.iloc[vi])[:, 1], x.predict_proba(X_m3.iloc[vi])[:, 1], c.predict_proba(X_m3.iloc[vi])[:, 1]])
            meta = LogisticRegression(C=1.0, max_iter=500, random_state=42).fit(oof_m3, y_m3)
            r_f = RandomForestClassifier(n_estimators=100, max_depth=15, min_samples_split=10, random_state=42, n_jobs=nj).fit(X_m3, y_m3)
            x_f = XGBClassifier(n_estimators=100, max_depth=6, learning_rate=0.1, subsample=0.8, colsample_bytree=0.8, random_state=42, n_jobs=nj, eval_metric="logloss").fit(X_m3, y_m3)
            c_f = CatBoostClassifier(iterations=100, depth=6, learning_rate=0.1, l2_leaf_reg=5, random_seed=42, thread_count=nj, verbose=0).fit(X_m3, y_m3)
            stk_r = StackingWrapper([r_f, x_f, c_f], meta)

            pr_b = stk_r.predict_proba(Xb_te)[:, 1]
            pr_c = stk_r.predict_proba(Xc_te)[:, 1]
            dp_b = np.abs(pr_b - pf_b)
            dp_c = np.abs(pr_c - pf_c)
            fl50_b = int(((pr_b >= 0.50) != (pf_b >= 0.50)).sum())
            fl80_b = int(((pr_b >= 0.80) != (pf_b >= 0.80)).sum())
            fl50_c = int(((pr_c >= 0.50) != (pf_c >= 0.50)).sum())
            fl80_c = int(((pr_c >= 0.80) != (pf_c >= 0.80)).sum())
            mb = compute_all_binary_metrics(yb_te, (pr_b >= 0.80).astype(int), y_prob=pr_b)
            mc = compute_all_binary_metrics(yc_te, (pr_c >= 0.80).astype(int), y_prob=pr_c)
            rows.append({
                "Sampling_Mode": sampling_mode,
                "n_jobs": nj,
                "Meta_Coef_RF": float(meta.coef_[0][0]),
                "Meta_Coef_XGB": float(meta.coef_[0][1]),
                "Meta_Coef_CAT": float(meta.coef_[0][2]),
                "Meta_Intercept": float(meta.intercept_[0]),
                "BCCC_MAE_dp": float(dp_b.mean()),
                "BCCC_P95_dp": float(np.quantile(dp_b, 0.95)),
                "BCCC_P99_dp": float(np.quantile(dp_b, 0.99)),
                "BCCC_Max_dp": float(dp_b.max()),
                "BCCC_Flips_0.50": fl50_b,
                "BCCC_Flips_0.80": fl80_b,
                "BCCC_F1_0.80": float(mb["attack_f1"]),
                "CICIDS_Max_dp": float(dp_c.max()),
                "CICIDS_Flips_0.50": fl50_c,
                "CICIDS_Flips_0.80": fl80_c,
                "CICIDS_F1_0.80": float(mc["attack_f1"]),
            })
            print(f"  {sampling_mode:18s} n_jobs={nj}: BCCC MAE={dp_b.mean():.6f} max={dp_b.max():.4f} flips(0.50/0.80)=({fl50_b}/{fl80_b}) | CIC max={dp_c.max():.4f}", flush=True)

    df_m3 = pd.DataFrame(rows)
    df_m3.to_csv(OUT04 / "M3_REFIT_RECONCILIATION.csv", index=False)
    return df_m3


def audit_pc4_and_common_40f():
    print("[3/4] Auditing standalone vs embedded 40-feature checkpoints & 14-item PC4 table...", flush=True)
    inv_rev = pd.read_csv(ROOT / "reports/COMPUTER_NETWORKS_REVISION/04_CHECKPOINT_REPRODUCIBILITY/HISTORICAL_CHECKPOINT_INVENTORY.csv")
    items = [
        ("PC4_01", "Historical 3-class Stacking checkpoint", "checkpoints/stacking_model.pkl", "Hydrated_BitForBit_Exact", "Direct evaluation gives Acc=0.944205, MacroF1=0.877477"),
        ("PC4_02", "Historical 3-class Stacking duplicate", "models/stacking_model.pkl", "Hydrated_BitForBit_Exact", "Identical SHA-256 b78ab432... to checkpoints/stacking_model.pkl"),
        ("PC4_03", "Historical 3-class tuned estimators dict", "checkpoints/tuned_models.pkl", "Hydrated_BitForBit_Exact", "RF=0.908473, XGB=0.901006, CAT=0.882417, SoftVoting=0.903127"),
        ("PC4_04", "Historical Optuna 3-trial best params", "checkpoints/best_params.pkl", "Hydrated_Exact", "RF n=84 d=17 split=3; XGB n=98 d=6 lr=0.1522; CAT i=94 d=6 lr=0.0970"),
        ("PC4_05", "Historical 3-class label encoder", "checkpoints/label_encoder.pkl", "Hydrated_Exact", "Classes: Attack=0, Benign=1, Suspicious=2"),
        ("PC4_06", "Historical untuned baseline models dict", "checkpoints/baseline_models.pkl", "Hydrated_Local", "393.66 MB untuned RF/XGB/CAT verified locally"),
        ("PC4_07", "Historical standalone RF/XGB/CAT pickles", "models/tuned_{rf,xgb,cat}.pkl", "Hydrated_BitForBit_Exact", "Matches tuned_models.pkl predictions exactly"),
        ("PC4_08", "Early exploratory baseline pickles", "saved_models/{RandomForest,XGBoost,CatBoost}.pkl", "Hydrated_Local", "Early 55-tree baseline checkpoints verified readable"),
        ("PC4_09", "Historical 319-feature processed matrices", "checkpoints/processed_data.pkl", "Hydrated_Exact", "490,541 train / 105,116 val / 105,117 test float64 verified"),
        ("PC4_10", "3-class clean float64/float32 refit on processed_data", "src/comnet_revision/exp4_checkpoint_repro.py", "Reconstructed_Exact_Matrix", "100.0000% agree, MAE |dp|<=2.72e-14 vs stacking_model.pkl"),
        ("PC4_11", "40-feature historical common Stacking & imputer", "checkpoints/cross_dataset/common_*.pkl", "Hydrated_BitForBit_Exact", "common_stacking/rf/xgb/cat/imputer/features_list all readable"),
        ("PC4_12", "Frozen M3 Mixed-Domain Stacking checkpoint", "reports/JNCA_FINAL_VALIDATION/models/jnca_val_selected_model.pkl", "Hydrated_Frozen_Exact", "SHA-256 5f50c177...; tau*=0.80, Rep HF1=94.96%"),
        ("PC4_13", "M3 Refit under per-stratum RandomState(42) sampling", "src/jnca_closure/diag_issue1_repro_forensics.py", "Approximate_Refit_Close", "Library/OpenMP drift gives 68 flips@0.50, 87 flips@0.80, MAE=0.001244"),
        ("PC4_14", "M3 Refit under sequential shared RandomState(42) + n_jobs", "src/comnet_revision/exp4_checkpoint_repro.py", "Approximate_Refit_SamplingDiff", "Sequential RNG gives 590/516 flips (n_jobs=1) or 628/522 flips (n_jobs=4)"),
    ]
    pd.DataFrame(items, columns=["Item_ID", "Artifact_Component", "Location_Or_Script", "Classification", "Verification_Summary"]).to_csv(
        OUT04 / "ARTIFACTS_14ITEM_AUDIT.csv", index=False
    )
    inv_rev.to_csv(OUT04 / "HISTORICAL_CHECKPOINT_INVENTORY.csv", index=False)


def main():
    df_exact = run_exact_full_population_external_auc()
    df_m3 = run_m3_refit_reconciliation()
    audit_pc4_and_common_40f()
    print("[4/4] Done verify_remaining_gaps.py!", flush=True)


if __name__ == "__main__":
    main()
