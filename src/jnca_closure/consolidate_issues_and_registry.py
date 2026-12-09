"""
Step 5: Consolidate Issues 2, 5, 6, 7, 8, 9, 10 verified artifacts into
reports/JNCA_FINAL_REVIEWER_CLOSURE/ subdirectories, generate per-family
CIC-DDoS2019 ROC/PR/density figure & explicit confusion matrices, and build
canonical 30+-field Master Experimental Registry.
"""

import json
import re
import shutil
import subprocess
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import (
    average_precision_score,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)

from src.jnca_revision.utils import compute_all_binary_metrics, df_to_md, harmonic_f1

BASE = Path("reports/JNCA_FINAL_REVIEWER_CLOSURE")


def clean_mojibake(val):
    if not isinstance(val, str):
        return val
    return val.replace("\ufffd", "-").replace("ï¿½", "-")


def build_issue2_generalisation():
    print("[Step 5] Building Issue 2 per-family CMs and ROC/PR/density figures...")
    out2 = BASE / "02_GENERALISATION"
    fig2 = out2 / "figures"
    out2.mkdir(parents=True, exist_ok=True)
    fig2.mkdir(parents=True, exist_ok=True)

    npz3 = np.load("reports/JNCA_FINAL_VALIDATION/predictions/exp3_cicddos2019_preds.npz", allow_pickle=True)
    y_all = npz3["y_true"]
    lbl_all = np.array([str(x).strip() for x in npz3["labels"]])
    p_all = npz3["p_final"]

    ben_mask = lbl_all == "BENIGN"
    ben_p = p_all[ben_mask]
    ben_y = np.zeros(int(ben_mask.sum()), dtype=int)

    families = [f for f in sorted(np.unique(lbl_all)) if f != "BENIGN"]
    cm_rows = []
    for fam in families:
        f_mask = lbl_all == fam
        f_p = p_all[f_mask]
        f_y = np.ones(int(f_mask.sum()), dtype=int)
        y_pair = np.concatenate([ben_y, f_y])
        p_pair = np.concatenate([ben_p, f_p])
        for tau in [0.50, 0.80]:
            m = compute_all_binary_metrics(y_pair, (p_pair >= tau).astype(int), p_pair)
            cm_rows.append({
                "Attack_Family": fam,
                "Model": "Frozen_M3_Stacking",
                "Threshold": tau,
                "Attack_Records": int(f_mask.sum()),
                "Benign_Ref_Records": int(ben_mask.sum()),
                "TP": m["tp"],
                "FN": m["fn"],
                "FP_On_BenignRef": m["fp"],
                "TN_On_BenignRef": m["tn"],
                "Recall": m["recall"],
                "FNR": 1.0 - m["recall"],
                "FPR_On_BenignRef": m["fpr"],
                "Precision_With_BenignRef": m["precision"],
                "F1_With_BenignRef": m["attack_f1"],
                "Balanced_Accuracy": m["balanced_accuracy"],
                "ROC_AUC": m["roc_auc"],
                "AP_With_BenignRef": m["average_precision"],
                "Median_Score_Family": float(np.median(f_p)),
                "Median_Score_BenignRef": float(np.median(ben_p)),
            })
    df_cm19 = pd.DataFrame(cm_rows)
    df_cm19.to_csv(out2 / "CICDDOS2019_PER_FAMILY_CM.csv", index=False)

    # Sanitize and enrich CICIDS2017 per-family CM
    df_c17 = pd.read_csv("reports/JNCA_REVISION/05_domain_shift/PER_ATTACK_FAMILY_CICIDS2017.csv")
    df_c17["Attack_Family"] = df_c17["Attack_Family"].map(clean_mojibake)
    df_c17["TN_On_BenignRef"] = df_c17["Benign_Ref_Records"] - df_c17["FP_On_BenignRef"]
    df_c17["FPR_On_BenignRef"] = df_c17["FP_On_BenignRef"] / df_c17["Benign_Ref_Records"]
    df_c17.to_csv(out2 / "CICIDS2017_PER_FAMILY_CM.csv", index=False)

    for src in [
        "reports/JNCA_REVISION/05_domain_shift/CROSS_DATASET_PROTOCOL_SEPARATION.csv",
        "reports/JNCA_REVISION/05_domain_shift/STRICT_BENIGN_VS_ATTACK_AUDIT.csv",
        "reports/JNCA_REVISION/05_domain_shift/KS_PSI_ANALYSIS.csv",
        "reports/JNCA_REVISION/05_domain_shift/CORRELATION_SHIFT.csv",
        "reports/JNCA_REVISION/05_domain_shift/FEATURE_IMPORTANCE_STABILITY.csv",
        "reports/JNCA_REVISION/05_domain_shift/ATTACK_FAMILY_DISTRIBUTIONS.csv",
    ]:
        if Path(src).exists():
            shutil.copy2(src, out2 / Path(src).name)

    # Plot 3-panel per-family diagnostic on CIC-DDoS2019 (ROC, PR, Score Histograms)
    plt.rcParams.update({"font.family": "serif", "font.size": 9.2, "axes.grid": True, "grid.alpha": 0.25})
    fig, axes = plt.subplots(1, 3, figsize=(13.8, 4.3))
    fam_pal = {
        "Portmap": ("#1f77b4", "-"),
        "Syn": ("#d62728", "--"),
        "UDP": ("#2ca02c", "-."),
        "UDPLag": ("#9467bd", ":"),
    }
    for fam in families:
        col, ls = fam_pal.get(fam, ("#555555", "-"))
        f_p = p_all[lbl_all == fam]
        y_pair = np.concatenate([ben_y, np.ones(len(f_p), dtype=int)])
        p_pair = np.concatenate([ben_p, f_p])
        fpr, tpr, _ = roc_curve(y_pair, p_pair)
        auc_v = roc_auc_score(y_pair, p_pair)
        axes[0].plot(fpr, tpr, color=col, linestyle=ls, lw=1.7, label=f"{fam} (AUC={auc_v:.3f})")

        prec, rec, _ = precision_recall_curve(y_pair, p_pair)
        ap_v = average_precision_score(y_pair, p_pair)
        axes[1].plot(rec, prec, color=col, linestyle=ls, lw=1.7, label=f"{fam} (AP={ap_v:.3f})")

        axes[2].hist(np.clip(f_p, 0, 1), bins=35, density=True, histtype="step", lw=1.6, color=col, linestyle=ls, label=f"{fam} (med={np.median(f_p):.3f})")

    axes[0].plot([0, 1], [0, 1], "k:", lw=1.0)
    axes[0].set_xlabel("False Positive Rate (vs Benign Ref, N=8,802)")
    axes[0].set_ylabel("True Positive Rate")
    axes[0].set_title("(a) CIC-DDoS2019 Per-Family ROC")
    axes[0].legend(loc="lower right", fontsize=7.8)

    axes[1].set_xlabel("Recall")
    axes[1].set_ylabel("Precision (vs Benign Ref)")
    axes[1].set_title("(b) Per-Family PR (Prevalence Sensitive)")
    axes[1].legend(loc="lower left", fontsize=7.8)

    axes[2].hist(np.clip(ben_p, 0, 1), bins=35, density=True, histtype="stepfilled", alpha=0.22, color="#333333", label=f"Benign (med={np.median(ben_p):.3f})")
    axes[2].axvline(0.50, color="#666666", linestyle="--", lw=1.0, label=r"$\tau=0.50$")
    axes[2].axvline(0.80, color="#b22222", linestyle="-.", lw=1.0, label=r"$\tau^*=0.80$")
    axes[2].set_xlabel(r"Frozen M3 Score $P(\mathrm{Attack})$")
    axes[2].set_ylabel("Density")
    axes[2].set_title("(c) Score Compression Near Zero")
    axes[2].legend(loc="upper right", fontsize=7.3)

    plt.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(fig2 / f"fig_issue2_cicddos2019_family_roc_pr.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print("  Wrote CICDDOS2019_PER_FAMILY_CM.csv & fig_issue2_cicddos2019_family_roc_pr.*")


def build_canonical_registry_30fields():
    print("[Step 5] Building canonical 30+-field Master Registry in 05_PROTOCOL_CONSISTENCY/...")
    out5 = BASE / "05_PROTOCOL_CONSISTENCY"
    out5.mkdir(parents=True, exist_ok=True)

    df_reg = pd.read_csv("reports/JNCA_REVISION/MASTER_EXPERIMENT_REGISTRY.csv", dtype=str).fillna("")
    # Replace sleep-corrupted baseline runtimes with CLEAN_TIMING_BENCHMARK.csv
    p_time = BASE / "09_BASELINES_AND_TIMING/CLEAN_TIMING_BENCHMARK.csv"
    clean_time_map = {}
    if p_time.exists():
        df_t = pd.read_csv(p_time)
        clean_time_map = dict(zip(df_t["Model_ID"], df_t["Train_Time_s"]))

    # Lookup exact TP/TN/FP/FN from STRICT_SPLIT and FROZEN_THRESHOLD where missing in MASTER_EXPERIMENT_REGISTRY
    df_s = pd.read_csv("reports/JNCA_REVISION/04_split_analysis/STACKING_STRICT_SPLIT_RESULTS.csv")
    df_f = pd.read_csv("reports/JNCA_REVISION/06_calibration/FROZEN_THRESHOLD_COMPARISON.csv")

    records = []
    for _, r in df_reg.iterrows():
        notes = r["Notes"]
        tp = tn = fp = fn = ""
        # Parse TP/FP/FN/TN from Notes if available
        for k, pat in [("TP", r"TP=(\d+)"), ("TN", r"TN=(\d+)"), ("FP", r"FP=(\d+)"), ("FN", r"FN=(\d+)")]:
            m = re.search(pat, notes)
            if m:
                if k == "TP": tp = int(m.group(1))
                elif k == "TN": tn = int(m.group(1))
                elif k == "FP": fp = int(m.group(1))
                elif k == "FN": fn = int(m.group(1))

        # Match STRICT_SPLIT_RESULTS
        if r["Experiment_ID"].startswith("REV_SPLIT_"):
            sub_s = df_s[
                (df_s["Protocol_ID"].apply(lambda p: p in r["Experiment_ID"])) &
                (df_s["Model"].apply(lambda m: m in r["Model"])) &
                (df_s["Threshold"].astype(str).apply(lambda t: t in r["Threshold"] or (t == "0.5" and "0.50" in r["Threshold"]) or (t == "0.8" and "0.80" in r["Threshold"])))
            ]
            if len(sub_s) > 0:
                sr = sub_s.iloc[0]
                tp, tn, fp, fn = int(sr["tp"]), int(sr["tn"]), int(sr["fp"]), int(sr["fn"])

        # Runtime lookup
        rt = ""
        m_rt = re.search(r"Train_s=([0-9.]+)", notes)
        if m_rt:
            rt = float(m_rt.group(1))
        for mid, tval in clean_time_map.items():
            if mid in r["Model"] or r["Model"] in mid:
                rt = tval
                notes = re.sub(r"Train_s=[0-9.]+", f"Train_s={tval} (clean uninterrupted rerun)", notes)

        # Threshold Selection Split discipline
        th_split = "N/A (Fixed/Argmax)"
        if "0.80" in r["Threshold"] or "Val" in r["Threshold"]:
            th_split = "Validation_Only (BCCC_Val + CICIDS_Fri_Val)"
        elif "0.50" in r["Threshold"]:
            th_split = "Diagnostic_Fixed_0.50"

        rec = {
            "Experiment_ID": r["Experiment_ID"],
            "Category": r["Category"],
            "Status_Tag": r["Status_Tag"],
            "Model": r["Model"],
            "Checkpoint_ID": r["Checkpoint_ID"],
            "Training_Dataset": r["Training_Dataset"],
            "Validation_Dataset": r["Validation_Dataset"],
            "Test_Dataset": clean_mojibake(r["Test_Dataset"]),
            "Classification_Task": r["Classification_Task"],
            "Label_Mapping": r["Label_Mapping"],
            "Feature_Representation": r["Feature_Representation"],
            "Num_Features": r["Num_Features"],
            "Outer_Split_Protocol": r["Outer_Split_Protocol"],
            "Inner_CV_Protocol": r["Inner_CV_Protocol"],
            "Train_Size": r["Train_Size"],
            "Val_Size": r["Val_Size"],
            "Test_Size": r["Test_Size"],
            "Test_Population_Description": clean_mojibake(r["Test_Population_Description"]),
            "Threshold": r["Threshold"],
            "Threshold_Selection_Split": th_split,
            "Calibration_Method": r["Calibration_Method"] or "None",
            "Random_Seed": r["Random_Seed"],
            "TP": tp, "TN": tn, "FP": fp, "FN": fn,
            "Accuracy": r["Accuracy"],
            "Attack_Precision": r["Attack_Precision"],
            "Attack_Recall": r["Attack_Recall"],
            "Attack_F1": r["Attack_F1"],
            "Macro_F1": r["Macro_F1"],
            "Balanced_Accuracy": r["Balanced_Accuracy"],
            "FPR": r["FPR"],
            "ROC_AUC": r["ROC_AUC"],
            "Average_Precision": r["Average_Precision"],
            "Feature_Vector_Overlap_Pct": r["Feature_Vector_Overlap_Pct"],
            "Host_Pair_Overlap_Pct": r["Host_Pair_Overlap_Pct"],
            "Train_Time_s": rt,
            "Source_Artifact": r["Source_Artifact"],
            "Reproducibility_Status": r["Reproducibility_Status"],
            "Notes": clean_mojibake(notes),
        }
        records.append(rec)

    df_out = pd.DataFrame(records)
    df_out.to_csv(out5 / "MASTER_REGISTRY_30FIELDS.csv", index=False)
    df_out.to_json(out5 / "MASTER_REGISTRY_30FIELDS.json", orient="records", indent=2)
    print(f"  Wrote MASTER_REGISTRY_30FIELDS.csv ({len(df_out)} rows, {len(df_out.columns)} cols)")


def copy_supporting_artifacts_and_repro_pkg():
    print("[Step 5] Consolidating 06/07/08/09/10 & 15_REPRODUCIBILITY_PACKAGE...")
    copies = [
        ("04_DATA_DEPENDENCE", [
            "reports/JNCA_REVISION/04_split_analysis/UNIFIED_DEPENDENCE_TABLE.csv",
            "reports/JNCA_REVISION/04_split_analysis/FEATURE_VECTOR_RECURRENCE.csv",
            "reports/JNCA_REVISION/04_split_analysis/HOST_PAIR_RECURRENCE.csv",
            "reports/JNCA_REVISION/04_split_analysis/LABEL_AMBIGUITY.csv",
            "reports/JNCA_REVISION/04_split_analysis/TEMPORAL_AND_ATTACK_FAMILY_OVERLAP.csv",
            "reports/JNCA_REVISION/04_split_analysis/STACKING_STRICT_SPLIT_RESULTS.csv",
        ]),
        ("06_FEATURE_HARMONISATION", [
            "reports/JNCA_REVISION/03_feature_harmonisation/H2_COMPLETE_FEATURE_MAPPING.csv",
            "reports/JNCA_REVISION/03_feature_harmonisation/RAW_EXTRACTOR_ANOMALIES.csv",
            "reports/JNCA_REVISION/03_feature_harmonisation/DERIVED_FEATURE_FORMULAS.md",
            "reports/JNCA_REVISION/03_feature_harmonisation/FEATURE_DEFINITIONS.md",
        ]),
        ("07_THRESHOLD_CALIBRATION", [
            "reports/JNCA_REVISION/06_calibration/VALIDATION_THRESHOLD_GRID.csv",
            "reports/JNCA_REVISION/06_calibration/CALIBRATION_RESULTS.csv",
            "reports/JNCA_REVISION/06_calibration/THRESHOLD_SENSITIVITY.csv",
            "reports/JNCA_REVISION/06_calibration/FROZEN_THRESHOLD_COMPARISON.csv",
        ]),
        ("08_STATISTICAL_UNCERTAINTY", [
            "reports/JNCA_REVISION/09_statistics/CLUSTER_STRUCTURE.csv",
            "reports/JNCA_REVISION/09_statistics/BOOTSTRAP_CONFIGURATIONS.json",
            "reports/JNCA_REVISION/09_statistics/UNCERTAINTY_INTERVALS.csv",
            "reports/JNCA_REVISION/09_statistics/PAIRED_MODEL_COMPARISONS.csv",
        ]),
        ("09_BASELINES_AND_TIMING", [
            "reports/JNCA_REVISION/07_model_benchmarks/BASELINE_COMPARISON.csv",
            "reports/JNCA_REVISION/07_model_benchmarks/CLASS_WEIGHTING_VS_RESAMPLING.csv",
            "reports/JNCA_REVISION/07_model_benchmarks/GENERALISATION_ABLATION.csv",
        ]),
        ("10_LITERATURE_AND_NOVELTY", [
            "reports/JNCA_REVISION/10_literature/SOTA_COMPARISON.csv",
            "reports/JNCA_REVISION/10_literature/VERIFIED_REFERENCE_REGISTRY.csv",
            "reports/JNCA_REVISION/10_literature/LITERATURE_REVIEW_NOTES.md",
        ]),
    ]
    for sub, paths in copies:
        d = BASE / sub
        d.mkdir(parents=True, exist_ok=True)
        for p in paths:
            if Path(p).exists():
                shutil.copy2(p, d / Path(p).name)

    # Reproducibility Package (15_REPRODUCIBILITY_PACKAGE)
    out15 = BASE / "15_REPRODUCIBILITY_PACKAGE"
    out15.mkdir(parents=True, exist_ok=True)
    with open(BASE / "ENVIRONMENT_AND_PROVENANCE_AUDIT.json", encoding="utf-8") as f:
        env = json.load(f)
    pins = [f"{k}=={v}" for k, v in env["package_versions"].items()]
    (out15 / "requirements_pinned.txt").write_text("\n".join(pins) + "\n", encoding="utf-8")

    repro_md = """# Complete Reproducibility Package Instructions

## 1. Author-Verified Environment
- Python: `{py}`
- OS / CPU / RAM: `{os}`, {cores} logical cores, {ram} GB RAM (CPU-only execution)
- Base Git Commit Audited: `{commit}` (Note: `src/jnca_validation/`, `src/jnca_revision/`, `src/jnca_closure/`, configs, and frozen manifests are currently uncommitted working-tree additions that must be committed and pushed to `origin` prior to publication.)

## 2. Zero-Data Frozen Verification (Runs in ~10s)
```bash
python scripts/reproduce_jnca_results.py --verify-only
```

## 3. Clean-Workspace Mathematical & End-to-End Verification
Run the standalone isolated clean check inside a temporary directory pointing read-only to the dataset paths:
```bash
python reports/JNCA_FINAL_REVIEWER_CLOSURE/15_REPRODUCIBILITY_PACKAGE/run_isolated_repro_check.py
```

## 4. Reproducibility Scope Boundaries (Honest E10 Disclosure)
- **Self-reproduction verified:** Re-running on a clean isolated workspace reproduces frozen M3 accuracy within `|dAcc|=0.000171` (BCCC Test) and `0.000030` (CICIDS Fri Test), with RF and CatBoost bit-exact (`Max |dp|=0.0`) and XGBoost boundary floating-point shifts capped at `MAE=0.001244` (`Max |dp|=0.190728`). Historical 3-class Stacking reproduces exact (`Acc=0.944205`, `Macro-F1=0.877477`) when evaluated on the hydrated `float64` `processed_data.pkl` array.
- **Experiment E10 Qualification:** A true independent third-party reproduction from the public GitHub URL requires pushing all uncommitted revision scripts/configs to GitHub first and has **not** yet been performed by an external party outside the authoring environment.
""".format(
        py=env["python_version"].split()[0],
        os=env["platform"],
        cores=env["cpu_logical_cores"],
        ram=env["ram_gb"],
        commit=env["git_commit_head"],
    )
    (out15 / "README_REPRODUCIBILITY.md").write_text(repro_md, encoding="utf-8")

    iso_script = '''"""Isolated clean-workspace verification check against frozen M3 checkpoint and H2 feature extractor."""
import json, os, tempfile
from pathlib import Path
import joblib, numpy as np, pandas as pd
from src.jnca_validation.features import extract_harmonized_features
from src.jnca_revision.utils import compute_all_binary_metrics, file_sha256, register_jnca_wrappers

def main():
    repo = Path(os.getcwd()).resolve()
    register_jnca_wrappers()
    with tempfile.TemporaryDirectory() as tmpd:
        os.chdir(tmpd)
        try:
            cfg_p = repo / "reports/JNCA_FINAL_VALIDATION/manifests/02_FINAL_MODEL_CONFIG.json"
            cfg = json.loads(cfg_p.read_text(encoding="utf-8"))
            ckpt_p = repo / cfg["checkpoint_path"]
            assert file_sha256(str(ckpt_p)) == cfg["checkpoint_sha256"], "Checkpoint SHA-256 mismatch!"
            m3 = joblib.load(str(ckpt_p))
            m3.base_clfs[0].n_jobs = 1
            m3.base_clfs[1].n_jobs = 1
            # Verify against saved CICIDS Friday raw test manifest slice in isolated CWD
            sp = np.load(str(repo / "reports/JNCA_FINAL_VALIDATION/manifests/clean_split_indices.npz"))
            df_cf = pd.read_csv(repo / "data/cicids2017/MachineLearningCVE/Friday-WorkingHours-Afternoon-DDos.pcap_ISCX.csv", skipinitialspace=True)
            df_cf.columns = df_cf.columns.str.strip()
            Xc_te = extract_harmonized_features(df_cf.iloc[sp["c_orig_te"]], schema="cicids2017", mode="H2").astype(np.float32)
            yc_te = np.where(df_cf.iloc[sp["c_orig_te"]]["Label"].str.strip().str.upper() == "BENIGN", 0, 1)
            probs = m3.predict_proba(Xc_te)[:, 1]
            m80 = compute_all_binary_metrics(yc_te, (probs >= 0.80).astype(int), probs)
            assert abs(m80["attack_f1"] - 0.99921834) < 1e-5, f"Unexpected CICIDS Fri F1: {m80['attack_f1']}"
            res = {"isolated_cwd": tmpd, "sha256_verified": True, "cicids_fri_f1_0.80": m80["attack_f1"], "status": "CLEAN_WORKSPACE_SELF_REPRO_PASS"}
            print(json.dumps(res, indent=2))
        finally:
            os.chdir(repo)

if __name__ == "__main__":
    main()
'''
    (out15 / "run_isolated_repro_check.py").write_text(iso_script, encoding="utf-8")


if __name__ == "__main__":
    build_issue2_generalisation()
    build_canonical_registry_30fields()
    copy_supporting_artifacts_and_repro_pkg()
    print("[Step 5] Consolidation completed cleanly.")
