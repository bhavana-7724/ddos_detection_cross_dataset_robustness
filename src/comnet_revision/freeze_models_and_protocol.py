"""
Step 2 (Pre-Blind Protocol Freeze):
Freezes all candidate models (trained strictly on BCCC Train + CICIDS Friday Train;
threshold calibrated strictly on BCCC Val + CICIDS Friday Val), H2 preprocessing schema,
label rules, metric definitions, and target evaluation plan BEFORE accessing any
unexamined external datasets (expanded CIC-DDoS2019 or CSE-CIC-IDS2018).
"""

import hashlib
import json
import os
import pickle
import tempfile
from datetime import datetime, timezone
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from lightgbm import LGBMClassifier
from sklearn.ensemble import IsolationForest, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

from src.jnca_revision.utils import (
    compute_all_binary_metrics,
    harmonic_f1,
    load_bccc_dataframe,
    register_jnca_wrappers,
)
from src.jnca_closure.run_timing_and_robustness_suite import (
    fit_stacking_m3,
    select_val_threshold,
)
from src.jnca_validation.exp2_model_selection import SoftVotingWrapper, StackingWrapper
from src.jnca_validation.features import extract_harmonized_features
from src.comnet_revision.wrappers import (
    BlendWrapper,
    IsolationForestScoreWrapper,
    ScaledLRWrapper,
)

ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = ROOT / "reports/COMPUTER_NETWORKS_REVISION/01_EXTERNAL_VALIDATION"
OUT_DIR.mkdir(parents=True, exist_ok=True)
FREEZE_MODELS_DIR = Path(os.environ.get("DDOS_FROZEN_MODELS_DIR", str(Path(tempfile.gettempdir()) / "frozen_comnet_models")))
FREEZE_MODELS_DIR.mkdir(parents=True, exist_ok=True)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(4 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    print("[Freeze] Registering wrappers & loading strictly represented-domain splits (no external access)...")
    register_jnca_wrappers()
    split_npz = np.load(ROOT / "reports/JNCA_FINAL_VALIDATION/manifests/clean_split_indices.npz")

    df_b = load_bccc_dataframe()
    yb = (df_b["label"].astype(str).str.strip().str.lower() != "benign").astype(np.int64).values
    Xb_all = extract_harmonized_features(df_b, schema="bccc", mode="H2").astype(np.float32)

    df_c = pd.read_csv(ROOT / "data/cicids2017/MachineLearningCVE/Friday-WorkingHours-Afternoon-DDos.pcap_ISCX.csv", low_memory=False)
    df_c.columns = [c.strip() for c in df_c.columns]
    yc = (df_c["Label"].astype(str).str.strip().str.lower() != "benign").astype(np.int64).values
    Xc_all = extract_harmonized_features(df_c, schema="cicids2017", mode="H2").astype(np.float32)

    b_tr, b_va = split_npz["b_orig_tr80k"], split_npz["b_orig_va"]
    c_tr, c_va = split_npz["c_orig_tr80k"], split_npz["c_orig_va"]
    Xb_tr, yb_tr = Xb_all.iloc[b_tr].reset_index(drop=True), yb[b_tr]
    Xb_va, yb_va = Xb_all.iloc[b_va].reset_index(drop=True), yb[b_va]
    Xc_tr, yc_tr = Xc_all.iloc[c_tr].reset_index(drop=True), yc[c_tr]
    Xc_va, yc_va = Xc_all.iloc[c_va].reset_index(drop=True), yc[c_va]

    rng = np.random.RandomState(42)
    s_bb = rng.choice(np.where(yb_tr == 0)[0], 20000, replace=False)
    s_ba = rng.choice(np.where(yb_tr == 1)[0], 20000, replace=False)
    s_cb = rng.choice(np.where(yc_tr == 0)[0], 20000, replace=False)
    s_ca = rng.choice(np.where(yc_tr == 1)[0], 20000, replace=False)
    X_m3 = pd.concat([Xb_tr.iloc[s_bb], Xb_tr.iloc[s_ba], Xc_tr.iloc[s_cb], Xc_tr.iloc[s_ca]], axis=0).reset_index(drop=True)
    y_m3 = np.concatenate([np.zeros(20000), np.ones(20000), np.zeros(20000), np.ones(20000)]).astype(int)
    print(f"  M3 Training Pool: {X_m3.shape}, Val sets: BCCC={Xb_va.shape}, CICIDS_Fri={Xc_va.shape}")

    frozen_path = ROOT / "reports/JNCA_FINAL_VALIDATION/models/jnca_val_selected_model.pkl"
    frozen_m3 = joblib.load(frozen_path)
    frozen_m3.base_clfs[0].n_jobs = 1
    frozen_m3.base_clfs[1].n_jobs = 1

    # Fit canonical candidate models (strictly M3 train pool; zero target leakage)
    print("[Freeze] Fitting G1, G5, G7 & Baselines on M3 80k pool...")
    bccc_stds = Xb_tr.std().replace(0, 1.0).values
    g1_stk, rf_t, xgb_t, cat_t = fit_stacking_m3(X_m3, y_m3, seed=42)

    rng_g5 = np.random.RandomState(77)
    X_aug = pd.concat([X_m3, (X_m3 + rng_g5.normal(0, 0.05 * bccc_stds, size=X_m3.shape)).clip(lower=0.0)], axis=0).reset_index(drop=True)
    y_aug = np.concatenate([y_m3, y_m3])
    g5_stk, _, _, _ = fit_stacking_m3(X_aug, y_aug, seed=42)
    g7_blend = BlendWrapper(g1_stk, g5_stk)

    lgbm_t = LGBMClassifier(n_estimators=100, num_leaves=31, max_depth=6, learning_rate=0.1, n_jobs=-1, random_state=42, verbose=-1).fit(X_m3, y_m3)
    sv_t = SoftVotingWrapper([rf_t, xgb_t, cat_t])
    scaler = StandardScaler().fit(X_m3)
    lr_t = LogisticRegression(C=1.0, max_iter=500, random_state=42).fit(scaler.transform(X_m3), y_m3)
    lr_wrap = ScaledLRWrapper(scaler, lr_t)

    X_ben_m3 = X_m3.iloc[y_m3 == 0]
    if_model = IsolationForest(n_estimators=100, contamination=0.05, random_state=42, n_jobs=-1).fit(X_ben_m3)
    raw_train_scores = -if_model.decision_function(X_m3)
    p1, p99 = float(np.percentile(raw_train_scores, 1)), float(np.percentile(raw_train_scores, 99))
    if_raw = IsolationForestScoreWrapper(if_model, mode="raw")
    if_quant = IsolationForestScoreWrapper(if_model, mode="quantile", p1=p1, p99=p99)

    candidates = [
        ("Frozen_M3_Stacking", frozen_m3, frozen_path, "Original frozen M3 StackingWrapper checkpoint", 0.80),
        ("G1_MixedM3_Stacking", g1_stk, FREEZE_MODELS_DIR / "G1_MixedM3_Stacking.joblib", "Clean M3 refit OOF Stacking", None),
        ("G5_JitterAug_Stacking", g5_stk, FREEZE_MODELS_DIR / "G5_JitterAug_Stacking.joblib", "Gaussian jitter augmented (sigma=0.05) M3 Stacking", None),
        ("G7_RobustnessBlend", g7_blend, FREEZE_MODELS_DIR / "G7_RobustnessBlend.joblib", "Equal blend 0.5*G1 + 0.5*G5", None),
        ("M3_RandomForest", rf_t, FREEZE_MODELS_DIR / "M3_RandomForest.joblib", "Supervised Random Forest (M3 80k)", None),
        ("M3_XGBoost", xgb_t, FREEZE_MODELS_DIR / "M3_XGBoost.joblib", "Supervised XGBoost (M3 80k)", None),
        ("M3_CatBoost", cat_t, FREEZE_MODELS_DIR / "M3_CatBoost.joblib", "Supervised CatBoost (M3 80k)", None),
        ("M3_LightGBM", lgbm_t, FREEZE_MODELS_DIR / "M3_LightGBM.joblib", "Supervised LightGBM (M3 80k)", None),
        ("M3_SoftVoting", sv_t, FREEZE_MODELS_DIR / "M3_SoftVoting.joblib", "Equal Soft Voting (RF+XGB+CAT)", None),
        ("M3_LogisticRegression", lr_wrap, FREEZE_MODELS_DIR / "M3_LogisticRegression.joblib", "Standard-scaled Logistic Regression (M3 80k)", None),
        ("M3_IsolationForest_Raw", if_raw, FREEZE_MODELS_DIR / "M3_IsolationForest_Raw.joblib", "Benign-only IsolationForest (score=clip(0.5-s,0,1))", None),
        ("M3_IsolationForest_Quantile", if_quant, FREEZE_MODELS_DIR / "M3_IsolationForest_Quantile.joblib", "Benign-only IsolationForest (P1-P99 min-max scaled)", None),
    ]

    manifest_models = []
    for mid, model_obj, path_obj, desc, fixed_val_tau in candidates:
        if mid != "Frozen_M3_Stacking":
            joblib.dump(model_obj, path_obj)
        sha = sha256_file(path_obj)
        pb_va = model_obj.predict_proba(Xb_va)[:, 1]
        pc_va = model_obj.predict_proba(Xc_va)[:, 1]
        if fixed_val_tau is not None:
            th_val = fixed_val_tau
            mb = compute_all_binary_metrics(yb_va, (pb_va >= th_val).astype(int))
            mc = compute_all_binary_metrics(yc_va, (pc_va >= th_val).astype(int))
            val_hf1 = harmonic_f1(mb["attack_f1"], mc["attack_f1"])
            val_fpr = 0.5 * (mb["fpr"] + mc["fpr"])
        else:
            th_val, val_hf1, val_fpr = select_val_threshold(pb_va, yb_va, pc_va, yc_va)
        manifest_models.append({
            "model_id": mid,
            "description": desc,
            "checkpoint_path": str(path_obj),
            "size_bytes": path_obj.stat().st_size,
            "sha256": sha,
            "diagnostic_threshold": 0.50,
            "val_selected_threshold": float(th_val),
            "val_harmonic_f1_at_selected_tau": float(val_hf1),
            "val_mean_fpr_at_selected_tau": float(val_fpr),
        })
        print(f"  FROZEN {mid:28s} | tau_val={th_val:.2f} | ValHF1={val_hf1:.4f} | sha256={sha[:12]}...")

    manifest = {
        "protocol_version": "COMNET_BLIND_FREEZE_V1",
        "freeze_timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "feature_schema_mode": "H2",
        "n_features": 28,
        "features_py_sha256": sha256_file(ROOT / "src/jnca_validation/features.py"),
        "clean_split_indices_sha256": sha256_file(ROOT / "reports/JNCA_FINAL_VALIDATION/manifests/clean_split_indices.npz"),
        "label_mapping_rule": "y=0 if stripped lowercase Label == 'benign' else 1; drop header/NaN rows; exclude non-DoS/non-Benign families if any protocol defines DoS/DDoS-only sensitivity",
        "cic_duration_unit_conversion": "seconds = clip(Flow Duration, 0) / 1e6; eff_duration = clip(seconds, 1e-4)",
        "cicids2018_column_aliases": {
            "Flow Duration": "Flow Duration",
            "Total Fwd Packets": "Tot Fwd Pkts",
            "Total Backward Packets": "Tot Bwd Pkts",
            "Total Length of Fwd Packets": "TotLen Fwd Pkts",
            "Total Length of Bwd Packets": "TotLen Bwd Pkts",
            "Fwd Header Length": "Fwd Header Len",
            "Bwd Header Length": "Bwd Header Len",
            "Max Packet Length": "Pkt Len Max",
            "Min Packet Length": "Pkt Len Min",
            "Packet Length Mean": "Pkt Len Mean",
            "Packet Length Std": "Pkt Len Std",
            "Label": "Label",
        },
        "models": manifest_models,
        "target_exposure_partitions": {
            "Previously_Examined_External_Baseline": ["CIC-DDoS2019 Portmap.csv", "CIC-DDoS2019 UDPLag.csv"],
            "Expanded_CIC_DDoS2019_Day03_11": "Remaining CSV-03-11.zip captures (LDAP, MSSQL, NetBIOS, Syn, UDP, UDPLag)",
            "Expanded_CIC_DDoS2019_Day01_12": "CSV-01-12.zip captures (DrDoS_DNS, DrDoS_LDAP, DrDoS_MSSQL, DrDoS_NetBIOS, DrDoS_NTP, DrDoS_SNMP, DrDoS_SSDP, DrDoS_UDP, Syn, TFTP, UDPLag)",
            "Unexamined_Blind_Campaign_CSE_CIC_IDS2018": [
                "Thursday-15-02-2018_TrafficForML_CICFlowMeter.csv (Benign + DoS GoldenEye, Slowloris)",
                "Friday-16-02-2018_TrafficForML_CICFlowMeter.csv (Benign + DoS Hulk, SlowHTTPTest)",
                "Wednesday-21-02-2018_TrafficForML_CICFlowMeter.csv (Benign + DDoS HOIC, LOIC-UDP)",
                "Thuesday-20-02-2018_TrafficForML_CICFlowMeter.csv (Benign + DDoS LOIC-HTTP)",
            ],
        },
    }

    manifest_path = OUT_DIR / "FROZEN_MODEL_MANIFEST.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    prot_md = f"""# Pre-Registered Blind & Expanded External Evaluation Protocol

**Freeze Timestamp (UTC):** `{manifest['freeze_timestamp_utc']}`
**Manifest SHA-256:** `{sha256_file(manifest_path)}`
**Features Implementation SHA-256 (`src/jnca_validation/features.py`):** `{manifest['features_py_sha256']}`

## 1. Strict Freeze Governance
All 12 candidate models, hyperparameters, preprocessing logic (`H2`, 28 features), label conversion rules, operating thresholds (`tau=0.50` diagnostic and `BCCC_Val + CICIDS_Fri_Val` calibrated `tau*`), and target population definitions listed in `FROZEN_MODEL_MANIFEST.json` were frozen prior to downloading, opening, or reading target labels from expanded CIC-DDoS2019 CSVs or CSE-CIC-IDS2018 AWS S3 files. Zero parameter updates or threshold adjustments are permitted after inspecting external target labels.

## 2. Explicit Target Provenance Separation
1. **Previously Examined Two-File External Baseline (NOT Blind):** `CIC-DDoS2019` `Portmap.csv` + `UDPLag.csv` (`916,859` flows).
2. **Expanded CIC-DDoS2019 (`03-11` Test Day & `01-12` Train Day):** Remaining unexamined capture files from `bencorn/CICDDoS2019`, evaluated strictly out-of-sample (chunked per file, reporting per-capture and per-attack-family metrics alongside pooled totals; single-class captures report specificity/FPR-undefined metrics as `NaN`/undefined).
3. **Previously Unexamined Blind Campaign (`CSE-CIC-IDS2018`):** AWS Open Data (`s3://cse-cic-ids2018/`) DoS/DDoS + Benign captures (`Thursday-15-02-2018`, `Friday-16-02-2018`, `Wednesday-21-02-2018`, and chunked `Thuesday-20-02-2018` where feasible), generated under a distinct 2018 AWS enterprise architecture with CICFlowMeter-V3 (`Tot Fwd Pkts`, etc. mapped losslessly to H2 primitives).
4. **Honest Exposure Caveat:** While target labels were untouched before this freeze, `CSE-CIC-IDS2018` stems from the same research institute (CIC/UNB) and uses CICFlowMeter-V3, and internal prediction checks are run by the research team rather than an external escrow holder. It is therefore classified as a **pre-frozen previously unexamined capture campaign** rather than a third-party escrowed blind trial.

## 3. Frozen Candidate Models & Thresholds
| Model ID | Diagnostic Threshold | Val-Selected Threshold | Val Harmonic F1 | Checkpoint SHA-256 (prefix) |
| --- | ---: | ---: | ---: | --- |
"""
    for m in manifest_models:
        prot_md += f"| `{m['model_id']}` | `{m['diagnostic_threshold']:.2f}` | `{m['val_selected_threshold']:.2f}` | `{m['val_harmonic_f1_at_selected_tau']*100:.2f}%` | `{m['sha256'][:16]}...` |\n"

    prot_path = OUT_DIR / "BLIND_EVALUATION_PROTOCOL.md"
    prot_path.write_text(prot_md, encoding="utf-8")
    print(f"[Freeze COMPLETE] Manifest sha256={sha256_file(manifest_path)}")
    print(f"[Freeze COMPLETE] Protocol sha256={sha256_file(prot_path)}")


if __name__ == "__main__":
    main()
