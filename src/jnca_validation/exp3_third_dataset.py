"""
Experiment 3: Independent Third-Dataset Generalization (CIC-DDoS2019 03-11 Testing Day).
Evaluates frozen models trained strictly on BCCC + CICIDS2017 development partitions on
official UNB CIC-DDoS2019 Portmap.csv + UDPLag.csv (916,859 flows across Portmap, Syn,
UDP, UDPLag, and Benign), with zero target-label tuning or test-side adaptation.
"""

import hashlib
import json
import os
import subprocess
import joblib
import numpy as np
import pandas as pd
from catboost import CatBoostClassifier

from src.jnca_validation.features import BCCC_REQUIRED_COLS, CIC_REQUIRED_COLS, extract_harmonized_features
from src.jnca_validation.metrics_utils import compute_binary_metrics

OUT_BASE = "reports/JNCA_FINAL_VALIDATION"
CICDDOS_FILES = [
    ("data/cicddos2019/Portmap.csv", "Portmap.csv"),
    ("data/cicddos2019/UDPLag.csv", "UDPLag.csv"),
]


def file_sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def get_git_commit():
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    except Exception:
        return "UNKNOWN"


def main():
    print("=" * 75)
    print("EXPERIMENT 3: INDEPENDENT THIRD-DATASET EVALUATION (CIC-DDOS2019)")
    print("=" * 75)

    # 1. Load Frozen Model Config & Archive Manifest BEFORE computing external predictions
    cfg_path = os.path.join(OUT_BASE, "manifests", "02_FINAL_MODEL_CONFIG.json")
    with open(cfg_path, "r", encoding="utf-8") as f:
        final_cfg = json.load(f)

    # Import wrapper classes so joblib can deserialize if SoftVoting/Stacking won
    from src.jnca_validation.exp2_model_selection import SoftVotingWrapper, StackingWrapper  # noqa: F401
    import sys
    sys.modules["__main__"].SoftVotingWrapper = SoftVotingWrapper
    sys.modules["__main__"].StackingWrapper = StackingWrapper

    frozen_model = joblib.load(final_cfg["checkpoint_path"])
    frozen_th_default = float(final_cfg["default_threshold"])
    frozen_th_cal = float(final_cfg["val_calibrated_threshold"])

    # Also build source-only single-domain reference models (G1 BCCC-only, G2 CICIDS-only) strictly from frozen splits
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
    X_b_tr = extract_harmonized_features(df_b.iloc[splits["b_orig_tr80k"]], schema="bccc", mode="H2")
    y_b_tr = y_b[splits["b_orig_tr80k"]]
    X_c_tr = extract_harmonized_features(df_c.iloc[splits["c_orig_tr80k"]], schema="cicids2017", mode="H2")
    y_c_tr = y_c[splits["c_orig_tr80k"]]

    g1_model = CatBoostClassifier(iterations=100, depth=6, learning_rate=0.1, l2_leaf_reg=5, random_seed=42, verbose=0).fit(X_b_tr, y_b_tr)
    g2_model = CatBoostClassifier(iterations=100, depth=6, learning_rate=0.1, l2_leaf_reg=5, random_seed=42, verbose=0).fit(X_c_tr, y_c_tr)

    # Archive frozen third-dataset evaluation manifest BEFORE inspecting labels/scores
    third_manifest = {
        "dataset_name": "CIC-DDoS2019 (03-11 Testing Day Capture: Portmap.csv + UDPLag.csv)",
        "source_distribution": "UNB Canadian Institute for Cybersecurity (mirror: huggingface.co/datasets/baalajimaestro/CICDDoS2019)",
        "capture_date": "2018-11-03 (strictly independent from BCCC 2023-12 and CICIDS2017 2017-07)",
        "files": {
            name: {"path": p, "size_bytes": os.path.getsize(p), "sha256": file_sha256(p)}
            for p, name in CICDDOS_FILES
        },
        "frozen_model_id": final_cfg["selected_model_id"],
        "frozen_checkpoint_sha256": final_cfg["checkpoint_sha256"],
        "feature_schema_sha256": final_cfg["feature_schema_sha256"],
        "frozen_thresholds": {"default": frozen_th_default, "val_calibrated": frozen_th_cal},
        "git_commit_hash": get_git_commit(),
        "preprocessing_frozen": final_cfg["preprocessing"]["type"],
        "adaptation_on_target": "NONE (strict zero-shot inference; no target-label tuning, no target scaling)",
        "prior_inspection_disclosure": "File column schema, integer-overflow check, and total label counts verified prior to execution; zero model weights or thresholds tuned on CIC-DDoS2019.",
    }
    with open(os.path.join(OUT_BASE, "manifests", "03_THIRD_DATASET_MANIFEST.json"), "w", encoding="utf-8") as f:
        json.dump(third_manifest, f, indent=2)

    # 2. Load & Audit Feature Compatibility Across Both CIC-DDoS2019 CSVs
    print("Loading CIC-DDoS2019 CSVs and auditing compatibility...")
    dfs = []
    compat_anomalies = []
    for fpath, fname in CICDDOS_FILES:
        part = pd.read_csv(fpath, low_memory=False)
        part.columns = part.columns.str.strip()
        part["__source_file__"] = fname
        n_neg_hdr = int((pd.to_numeric(part["Fwd Header Length"], errors="coerce") < 0).sum())
        n_inf_bps = int(np.isinf(pd.to_numeric(part["Flow Bytes/s"], errors="coerce")).sum())
        n_inf_pps = int(np.isinf(pd.to_numeric(part["Flow Packets/s"], errors="coerce")).sum())
        compat_anomalies.append({
            "file": fname,
            "rows": len(part),
            "neg_fwd_header_len_rows": n_neg_hdr,
            "inf_flow_bytes_s": n_inf_bps,
            "inf_flow_pkts_s": n_inf_pps,
        })
        dfs.append(part)

    df_3 = pd.concat(dfs, ignore_index=True)
    df_3["Label_clean"] = df_3["Label"].astype(str).str.strip()
    y_3 = np.where(df_3["Label_clean"].str.upper() == "BENIGN", 0, 1)

    X_3 = extract_harmonized_features(df_3, schema="cicddos2019", mode="H2")

    # Verify zero feature overlap with training pool (H2 exact hashes)
    h_tr_pool = set(pd.util.hash_pandas_object(pd.concat([X_b_tr, X_c_tr], ignore_index=True), index=False).values)
    h_3 = pd.util.hash_pandas_object(X_3.reset_index(drop=True), index=False).values
    overlap_with_train = int(pd.Series(h_3).isin(h_tr_pool).sum())
    dedup_3_mask = ~pd.Series(h_3).duplicated().values

    print(f"CIC-DDoS2019 Total={len(df_3):,} | Attack={(y_3==1).sum():,} | Benign={(y_3==0).sum():,} | Unique H2={dedup_3_mask.sum():,} | Overlap w/ Train={overlap_with_train:,}")

    # 3. Evaluate Frozen Models (T2 / T4: Multi-Source Selected & G1/G2 Baselines)
    eval_specs = [
        ("T4_FinalSelected_th50", f"{final_cfg['selected_model_id']} (Frozen Mixed-Domain)", frozen_model, frozen_th_default, "All"),
        ("T4_FinalSelected_thVal", f"{final_cfg['selected_model_id']} (Frozen, Val tau*={frozen_th_cal:.2f})", frozen_model, frozen_th_cal, "All"),
        ("T4_FinalSelected_Dedup", f"{final_cfg['selected_model_id']} (Pre-Dedup CIC-DDoS2019)", frozen_model, frozen_th_default, "Dedup"),
        ("T4_FinalSelected_PortmapFile", f"{final_cfg['selected_model_id']} (Portmap.csv only)", frozen_model, frozen_th_default, "Portmap.csv"),
        ("T4_FinalSelected_UDPLagFile", f"{final_cfg['selected_model_id']} (UDPLag.csv only)", frozen_model, frozen_th_default, "UDPLag.csv"),
        ("G1_BCCC_Only_th50", "G1: BCCC-Only CatBoost H2", g1_model, 0.50, "All"),
        ("G2_CICIDS_Only_th50", "G2: CICIDS-Friday-Only CatBoost H2", g2_model, 0.50, "All"),
    ]

    # Precompute probabilities once per unique model
    probs_cache = {
        "final": frozen_model.predict_proba(X_3)[:, 1],
        "g1": g1_model.predict_proba(X_3)[:, 1],
        "g2": g2_model.predict_proba(X_3)[:, 1],
    }

    unseen_rows = []
    for task_id, model_desc, model_obj, th, subset_tag in eval_specs:
        if model_obj is frozen_model:
            p = probs_cache["final"]
        elif model_obj is g1_model:
            p = probs_cache["g1"]
        else:
            p = probs_cache["g2"]

        if subset_tag == "All":
            mask = np.ones(len(df_3), dtype=bool)
        elif subset_tag == "Dedup":
            mask = dedup_3_mask
        else:
            mask = (df_3["__source_file__"] == subset_tag).values

        yt = y_3[mask]
        pt = p[mask]
        m = compute_binary_metrics(yt, (pt >= th).astype(int), pt)
        unseen_rows.append({
            "Task_ID": task_id,
            "Evaluation_Type": "Independent Unseen-Domain Zero-Shot (T2/T4)",
            "Model": model_desc,
            "Subset": subset_tag,
            "Threshold": th,
            "Sample_Count": m["n_total"],
            "Pos_Support": m["pos_support"],
            "Neg_Support": m["neg_support"],
            "TP": m["tp"], "FP": m["fp"], "TN": m["tn"], "FN": m["fn"],
            "Accuracy": m["accuracy"],
            "Balanced_Accuracy": m["balanced_accuracy"],
            "Precision": m["precision"],
            "Recall": m["recall"],
            "Attack_F1": m["attack_f1"],
            "Macro_F1": m["macro_f1"],
            "FPR": m["fpr"],
            "ROC_AUC": m["roc_auc"],
            "Average_Precision": m["average_precision"],
            "PR_AUC_Trap": m["pr_auc_trapezoid"],
        })

    df_unseen = pd.DataFrame(unseen_rows)
    df_unseen.to_csv(os.path.join(OUT_BASE, "metrics", "03_UNSEEN_DOMAIN_RESULTS.csv"), index=False)
    print("\n--- T4 Unseen Domain Summary (CIC-DDoS2019) ---")
    print(df_unseen[["Task_ID", "Sample_Count", "Pos_Support", "Neg_Support", "Recall", "Precision", "Attack_F1", "Macro_F1", "Balanced_Accuracy", "FPR", "ROC_AUC"]].to_string(index=False))

    # 4. Task T3: Attack-Family Generalization (each DDoS family vs all 8,802 Benign)
    families = [f for f in sorted(df_3["Label_clean"].unique()) if f.upper() != "BENIGN"]
    ben_mask = df_3["Label_clean"].str.upper() == "BENIGN"
    fam_rows = []
    for fam in families:
        fam_mask = df_3["Label_clean"] == fam
        comb_mask = (ben_mask | fam_mask).values
        yt = y_3[comb_mask]
        for m_name, p_vec, th in [
            (final_cfg["selected_model_id"], probs_cache["final"], frozen_th_default),
            ("G1_BCCC_Only", probs_cache["g1"], 0.50),
            ("G2_CICIDS_Only", probs_cache["g2"], 0.50),
        ]:
            pt = p_vec[comb_mask]
            m = compute_binary_metrics(yt, (pt >= th).astype(int), pt)
            fam_rows.append({
                "Task_ID": "T3_Attack_Family_Generalization",
                "Attack_Family": fam,
                "Present_In_Training": "No (Portmap/UDPLag/UDP absent; Syn partially analogous to BCCC TCP-SYN)",
                "Model": m_name,
                "Threshold": th,
                "Sample_Count": m["n_total"],
                "Attack_Support": m["pos_support"],
                "Benign_Support": m["neg_support"],
                "TP": m["tp"], "FP": m["fp"], "TN": m["tn"], "FN": m["fn"],
                "Accuracy": m["accuracy"],
                "Balanced_Accuracy": m["balanced_accuracy"],
                "Precision": m["precision"],
                "Recall": m["recall"],
                "Attack_F1": m["attack_f1"],
                "Macro_F1": m["macro_f1"],
                "FPR": m["fpr"],
                "ROC_AUC": m["roc_auc"],
                "Average_Precision": m["average_precision"],
            })

    df_fam = pd.DataFrame(fam_rows)
    df_fam.to_csv(os.path.join(OUT_BASE, "metrics", "03_ATTACK_FAMILY_RESULTS.csv"), index=False)
    print("\n--- T3 Attack-Family Breakdown ---")
    print(df_fam[["Attack_Family", "Model", "Attack_Support", "Recall", "Precision", "Attack_F1", "Macro_F1", "FPR", "ROC_AUC"]].to_string(index=False))

    # Save raw CIC-DDoS2019 predictions for Exp 7 & plotting ROC/PR/CM
    np.savez_compressed(
        os.path.join(OUT_BASE, "predictions", "exp3_cicddos2019_preds.npz"),
        y_true=y_3,
        labels=df_3["Label_clean"].values,
        p_final=probs_cache["final"],
        p_g1=probs_cache["g1"],
        p_g2=probs_cache["g2"],
        dedup_mask=dedup_3_mask,
    )

    # Save compatibility & detailed report 03_THIRD_DATASET_COMPATIBILITY.md
    md = [
        "# Experiment 3: Independent Third-Dataset Generalization (`CIC-DDoS2019`)",
        "",
        "## 1. Dataset Selection, Provenance, and Independence Verification",
        "- **Selected Dataset:** UNB **CIC-DDoS2019** (`03-11` Testing Day captures: `Portmap.csv` + `UDPLag.csv`), totaling **916,859 flows** (`8,802` Benign, `606,749` Syn, `186,960` Portmap, `112,475` UDP, `1,873` UDPLag).",
        "- **Capture Independence:** Captured on `2018-11-03` in a separate UNB testbed network (distinct from `BCCC-cPacket-Cloud-DDoS-2024` collected `2023-12` and `CICIDS2017` collected `2017-07`).",
        f"- **Exact Feature Overlap with Training Pool:** {overlap_with_train:,} flows out of {len(df_3):,} ({100.0*overlap_with_train/len(df_3):.2f}%) share an exact H2 feature vector with the 160k training pool (zero dataset file contamination).",
        "- **Label / Class Composition Caveat:** Across both 03-11 files combined, **99.04%** of flows are DDoS attacks (`908,057 / 916,859`) and **0.96%** (`8,802`) are Benign. Therefore raw Accuracy alone is strongly dominated by positive-class recall; **Balanced Accuracy, Macro F1, Recall, and Benign FPR** must all be inspected alongside Accuracy.",
        "",
        "## 2. Feature Compatibility & Anomaly Audit",
        "",
        "| Schema Aspect | BCCC-2024 | CICIDS2017 | CIC-DDoS2019 | Compatibility Status |",
        "|---|---|---|---|---|",
        "| Extractor | NTLFlowLyzer | CICFlowMeter | CICFlowMeter | Harmonizable (28 H2 features) |",
        "| `Flow Duration` unit | Seconds | Microseconds | Microseconds | Divided by `1e6`, clipped `>= 1e-4 s` |",
        "| `Fwd Header Length` overflow | Clean non-negative | Clean non-negative | **Negative int32 overflows** | Clipped at `0.0` pre-ratio |",
        "| `Flow Bytes/s` / `Flow Pkts/s` | Direct finite | Contains `inf` when dur=0 | Contains `inf` when dur=0 | Recomputed with `dur >= 1e-4` & `log1p` |",
        "| `SimillarHTTP` / `Inbound` | Absent | Partial/Absent | CIC-DDoS2019 specific | Excluded (incompatible) |",
        "",
        "### Observed Raw Anomalies in CIC-DDoS2019 Files",
        "```text",
        pd.DataFrame(compat_anomalies).to_string(index=False),
        "```",
        "",
        "## 3. Unseen-Domain Results (`03_UNSEEN_DOMAIN_RESULTS.csv`)",
        "",
        "```text",
        df_unseen[["Task_ID", "Sample_Count", "Pos_Support", "Neg_Support", "Recall", "Precision", "Attack_F1", "Macro_F1", "Balanced_Accuracy", "FPR", "ROC_AUC"]].to_string(index=False),
        "```",
        "",
        "## 4. Per-Attack-Family Results (`03_ATTACK_FAMILY_RESULTS.csv`)",
        "",
        "```text",
        df_fam[["Attack_Family", "Model", "Attack_Support", "Recall", "Precision", "Attack_F1", "Macro_F1", "FPR", "ROC_AUC"]].to_string(index=False),
        "```",
    ]
    with open(os.path.join(OUT_BASE, "03_THIRD_DATASET_COMPATIBILITY.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(md) + "\n")

    print("Experiment 3 completed successfully.")


if __name__ == "__main__":
    main()
