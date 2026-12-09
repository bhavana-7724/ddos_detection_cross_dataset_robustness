"""
Phase 0: Complete Repository, Dataset, Checkpoint, Historical Metric, and
Reviewer Requirement Audit for JNCA Revision (reports/JNCA_REVISION/00_audit/).
"""

import glob
import json
import os
import platform
import subprocess
import sys
from datetime import datetime, timezone
import joblib
import numpy as np
import pandas as pd
import psutil

from src.jnca_revision.utils import (
    df_to_md,
    ensure_revision_dirs,
    file_sha256,
    is_cloud_placeholder,
    rev_path,
)


def get_git_info():
    def _run(cmd):
        try:
            return subprocess.check_output(cmd, text=True, stderr=subprocess.STDOUT).strip()
        except Exception as e:
            return f"ERR: {e}"

    return {
        "commit": _run(["git", "rev-parse", "HEAD"]),
        "branch": _run(["git", "rev-parse", "--abbrev-ref", "HEAD"]),
        "remote": _run(["git", "remote", "-v"]),
        "log_top3": _run(["git", "log", "-n", "3", "--oneline"]),
        "status_short": _run(["git", "status", "-sb"]),
    }


def get_env_info():
    pkgs = {}
    for name in [
        "numpy", "pandas", "scipy", "sklearn", "xgboost", "catboost",
        "lightgbm", "optuna", "matplotlib", "seaborn", "joblib",
        "fitz", "docx", "pytest", "psutil",
    ]:
        try:
            mod = __import__(name)
            pkgs[name] = getattr(mod, "__version__", "installed")
        except Exception:
            pkgs[name] = "NOT_INSTALLED"
    return {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "python_version": sys.version,
        "platform": platform.platform(),
        "processor": platform.processor(),
        "cpu_logical": os.cpu_count(),
        "ram_gb": round(psutil.virtual_memory().total / 1e9, 2),
        "packages": pkgs,
    }


def audit_datasets():
    rows = []
    # 1. BCCC merged_CSVs.csv
    bccc_path = "merged_CSVs.csv"
    if os.path.exists(bccc_path):
        bccc_sha = file_sha256(bccc_path)
        bccc_size = os.path.getsize(bccc_path)
        lbl_s = pd.read_csv(bccc_path, usecols=["label"], low_memory=False)["label"]
        raw_n = len(lbl_s)
        valid_mask = lbl_s != "label"
        valid_s = lbl_s[valid_mask]
        vc = valid_s.value_counts().to_dict()
        # Column count from header
        hdr = pd.read_csv(bccc_path, nrows=0)
        rows.append({
            "Dataset": "BCCC-cPacket-Cloud-DDoS-2024",
            "File": bccc_path,
            "Size_Bytes": bccc_size,
            "SHA256": bccc_sha,
            "Num_Cols": len(hdr.columns),
            "Raw_Rows": raw_n,
            "Removed_Header_Or_NaN": int((~valid_mask).sum()),
            "Valid_Rows": int(valid_mask.sum()),
            "Class_Breakdown": json.dumps({str(k): int(v) for k, v in vc.items()}),
        })

    # 2. CICIDS2017 CSVs
    for p in sorted(glob.glob("data/cicids2017/MachineLearningCVE/*.csv")):
        sha = file_sha256(p)
        sz = os.path.getsize(p)
        hdr = pd.read_csv(p, nrows=0, skipinitialspace=True)
        hdr.columns = hdr.columns.str.strip()
        lbl_col = "Label" if "Label" in hdr.columns else hdr.columns[-1]
        s = pd.read_csv(p, usecols=[hdr.columns[len(hdr.columns) - 1]], skipinitialspace=True)
        s.columns = [lbl_col]
        raw_n = len(s)
        valid_s = s[lbl_col].dropna().astype(str).str.strip()
        vc = valid_s.value_counts().to_dict()
        rows.append({
            "Dataset": "CICIDS2017",
            "File": p.replace("\\", "/"),
            "Size_Bytes": sz,
            "SHA256": sha,
            "Num_Cols": len(hdr.columns),
            "Raw_Rows": raw_n,
            "Removed_Header_Or_NaN": int(raw_n - len(valid_s)),
            "Valid_Rows": int(len(valid_s)),
            "Class_Breakdown": json.dumps({str(k): int(v) for k, v in vc.items()}),
        })

    # 3. CIC-DDoS2019 CSVs
    for p in sorted(glob.glob("data/cicddos2019/*.csv")):
        sha = file_sha256(p)
        sz = os.path.getsize(p)
        hdr = pd.read_csv(p, nrows=0, skipinitialspace=True)
        hdr.columns = hdr.columns.str.strip()
        raw_col = [c for c in pd.read_csv(p, nrows=0).columns if c.strip() == "Label"][0]
        s = pd.read_csv(p, usecols=[raw_col], low_memory=False)[raw_col]
        raw_n = len(s)
        valid_s = s.dropna().astype(str).str.strip()
        vc = valid_s.value_counts().to_dict()
        rows.append({
            "Dataset": "CIC-DDoS2019_Subset",
            "File": p.replace("\\", "/"),
            "Size_Bytes": sz,
            "SHA256": sha,
            "Num_Cols": len(hdr.columns),
            "Raw_Rows": raw_n,
            "Removed_Header_Or_NaN": int(raw_n - len(valid_s)),
            "Valid_Rows": int(len(valid_s)),
            "Class_Breakdown": json.dumps({str(k): int(v) for k, v in vc.items()}),
        })

    return pd.DataFrame(rows)


def audit_checkpoints():
    patterns = [
        "checkpoints/*.pkl",
        "checkpoints/cross_dataset/*.pkl",
        "models/*.pkl",
        "saved_models/*.pkl",
        "reports/PAPER_FINAL/models/*.pkl",
        "reports/JNCA_FINAL_VALIDATION/models/*.pkl",
        "reports/JNCA_FINAL_VALIDATION/predictions/*.npz",
        "reports/JNCA_SUBMISSION_FINAL/audits/predictions/*.npz",
    ]
    rows = []
    for pat in patterns:
        for p in sorted(glob.glob(pat)):
            p_norm = p.replace("\\", "/")
            sz = os.path.getsize(p)
            if is_cloud_placeholder(p):
                sha = "UNAVAILABLE_ONEDRIVE_CLOUD_PLACEHOLDER"
            elif sz > 200 * 1024 * 1024:
                sha = "SKIPPED_LARGE_CACHE_GT200MB"
            else:
                sha = file_sha256(p)
            load_status = "UNKNOWN"
            detail = ""
            if sha.startswith("UNAVAILABLE_"):
                load_status = "INACCESSIBLE_CLOUD_PLACEHOLDER"
                detail = sha
            elif sz > 100 * 1024 * 1024:
                load_status = "HYDRATED_LARGE_CACHE"
                detail = f"Skipped full joblib.load (>100 MB cache: {sz/1e6:.2f} MB)"
            elif p.endswith(".pkl"):
                try:
                    # Only inspect lightweight/non-training artifacts or load carefully
                    from src.jnca_revision.utils import register_jnca_wrappers
                    register_jnca_wrappers()
                    obj = joblib.load(p)
                    load_status = "VERIFIED_LOADABLE"
                    detail = f"type={type(obj).__name__}"
                    if hasattr(obj, "classes_"):
                        detail += f", classes_={list(obj.classes_)}"
                except Exception as e:
                    load_status = "LOAD_ERROR"
                    detail = f"{type(e).__name__}: {e}"
            elif p.endswith(".npz"):
                try:
                    z = np.load(p, allow_pickle=False)
                    load_status = "VERIFIED_LOADABLE"
                    detail = f"keys={list(z.keys())}"
                except Exception as e:
                    load_status = "LOAD_ERROR"
                    detail = f"{type(e).__name__}: {e}"
            rows.append({
                "Path": p_norm,
                "Size_Bytes": sz,
                "SHA256": sha,
                "Status": load_status,
                "Detail": detail,
            })
    return pd.DataFrame(rows)


def build_historical_metric_registry():
    rows = []
    # 1. Historical 3-class reports/model_comparison.csv
    if os.path.exists("reports/model_comparison.csv"):
        mc = pd.read_csv("reports/model_comparison.csv")
        for _, r in mc.iterrows():
            rows.append({
                "Historical_ID": f"HIST_3CLASS_{str(r['Model']).replace(' ', '_')}",
                "Category": "Original_BCCC_3Class",
                "Model": r["Model"],
                "Dataset": "BCCC_Test_15pct (N=105,117)",
                "Reported_Accuracy": r["Accuracy"],
                "Reported_Macro_Precision": r["Macro_Precision"],
                "Reported_Macro_Recall": r["Macro_Recall"],
                "Reported_Macro_F1": r["Macro_F1"],
                "Reported_Attack_Recall": np.nan,
                "Reported_Attack_F1": np.nan,
                "Reported_ROC_AUC": np.nan,
                "Source_File": "reports/model_comparison.csv",
                "Audit_Status": "CHECKPOINT_UNAVAILABLE_ONEDRIVE_OSError22",
                "Notes": "Params preserved in reports/experiment_config.json (seed=42, 3 Optuna trials).",
            })

    # 2. Historical 40-feature stacking on CICIDS2017 (recomputed in JNCA_SUBMISSION_FINAL)
    prov_p = "reports/JNCA_SUBMISSION_FINAL/metrics/07_RECOMPUTED_CONFUSION_COUNTS.csv"
    if os.path.exists(prov_p):
        dfp = pd.read_csv(prov_p)
        for idx, r in dfp.iterrows():
            rows.append({
                "Historical_ID": f"AUDIT_RECOMPUTED_{idx:02d}_{r['Model_Variant']}",
                "Category": r["Audit_Target"],
                "Model": f"{r['Model_Variant']} ({r['Decision_Rule']})",
                "Dataset": f"{r['Checkpoint_Source']} | N={int(r['Sample_Count'])}",
                "Reported_Accuracy": r["Accuracy"],
                "Reported_Macro_Precision": np.nan,
                "Reported_Macro_Recall": np.nan,
                "Reported_Macro_F1": r["Macro_F1"],
                "Reported_Attack_Recall": r["Recall"],
                "Reported_Attack_F1": r["Attack_F1"],
                "Reported_ROC_AUC": r["ROC_AUC"],
                "Source_File": prov_p,
                "Audit_Status": "VERIFIED_FROM_SAVED_CHECKPOINT_IN_PRIOR_STAGE",
                "Notes": f"th={r['Threshold']}, TP={int(r['TP'])}, FP={int(r['FP'])}, TN={int(r['TN'])}, FN={int(r['FN'])}",
            })

    # 3. Prior JNCA_FINAL_VALIDATION split, model selection, unseen, robustness, CIs
    for src, cat in [
        ("reports/JNCA_FINAL_VALIDATION/metrics/01_SPLIT_PROTOCOL_COMPARISON.csv", "Split_Dependence_CatBoost"),
        ("reports/JNCA_FINAL_VALIDATION/metrics/02_MODEL_COMPARISON.csv", "Validation_Model_Selection"),
        ("reports/JNCA_FINAL_VALIDATION/metrics/03_UNSEEN_DOMAIN_RESULTS.csv", "CICDDOS2019_External"),
        ("reports/JNCA_FINAL_VALIDATION/metrics/06_ROBUSTNESS_ORIGINAL.csv", "Robustness_Gaussian"),
        ("reports/JNCA_FINAL_VALIDATION/metrics/06_ROBUSTNESS_TYPE_AWARE.csv", "Robustness_TypeAware"),
        ("reports/JNCA_FINAL_VALIDATION/metrics/06_CONFIDENCE_INTERVALS.csv", "Bootstrap_Uncertainty"),
    ]:
        if os.path.exists(src):
            d = pd.read_csv(src)
            for i, r in d.iterrows():
                rows.append({
                    "Historical_ID": f"PRIOR_VAL_{cat}_{i:02d}",
                    "Category": cat,
                    "Model": r.get("Model", r.get("Model_ID", r.get("Protocol", "CatBoost/M3_Stacking"))),
                    "Dataset": r.get("Dataset", r.get("Subset", r.get("Domain_And_Method", r.get("Protocol_ID", "")))),
                    "Reported_Accuracy": r.get("Accuracy", r.get("BCCC_Acc", np.nan)),
                    "Reported_Macro_Precision": np.nan,
                    "Reported_Macro_Recall": np.nan,
                    "Reported_Macro_F1": r.get("Macro_F1", np.nan),
                    "Reported_Attack_Recall": r.get("Recall", r.get("Recall_Mean", r.get("BCCC_Recall", np.nan))),
                    "Reported_Attack_F1": r.get("Attack_F1", r.get("F1", r.get("F1_Mean", r.get("BCCC_F1", r.get("BCCC_F1_Mean", np.nan))))),
                    "Reported_ROC_AUC": r.get("ROC_AUC", r.get("BCCC_ROC_AUC", np.nan)),
                    "Source_File": src,
                    "Audit_Status": "REQUIRES_INDEPENDENT_REVISION_AUDIT",
                    "Notes": json.dumps({k: (None if pd.isna(v) else (float(v) if isinstance(v, (int, float, np.number)) else str(v))) for k, v in r.items()})[:220],
                })
    return pd.DataFrame(rows)


def build_reviewer_tracker():
    issues = [
        ("Issue 1", "Reproducibility: dataset provenance, hashes, exact split manifests, recover hyperparameters, reproduce 3-class and M3 Stacking, clean-checkout check", "Critical", "In progress", "src/jnca_validation/; src/jnca_submission_final/; run_experiment.py", "EXP_REV_REPRO_01", "Original 3-class checkpoints inaccessible (OSError 22); M3 checkpoint SHA256 verified", "Section 4 / Methodology", "3-class original binary pickles unhydrated; historical hardware logs unavailable"),
        ("Issue 2", "Poor cross-dataset detection: separate protocols, Benign-vs-Attack without Suspicious audit, per-attack-family evaluation, always-benign/attack baselines", "High", "Pending", "src/jnca_validation/exp3_third_dataset.py; exp4_failure_analysis.py", "EXP_REV_XDOM_02", "CIC-DDoS2019 1.685% recall at th=0.80 recorded historically", "Section 5 / Results", "Per-family + strict Benign-vs-Attack re-run required"),
        ("Issue 3", "Below-chance ROC-AUC (0.2987): trace exact checkpoint/scores, inspect classes_ & predict_proba(), complement diagnostic, 6 diagnostic figures, automated tests", "Critical", "In progress", "checkpoints/cross_dataset/common_stacking.pkl; src/jnca_submission_final/step1_frozen_and_prob_audit.py", "EXP_REV_AUC_03", "Prior audit found Benign score median 0.2101 > Attack median 0.0792; XGBoost AUC=0.252", "Section 5.3 / AUC Audit", "Complete independent trace, 6 figures, and unit tests pending"),
        ("Issue 4", "Data dependence, feature recurrence & leakage: distinguish exact recurrence, host-pair recurrence, label ambiguity, temporal overlap, attack-family overlap", "Critical", "Pending", "src/jnca_validation/exp1_leakage_audit.py; src/jnca_submission_final/step2", "EXP_REV_DEP_04", "72.82% repeated vectors & 97.97% host-pair overlap historically measured on H2", "Section 5.2 / Leakage Audit", "Need unified 5-phenomena table + temporal & attack-family overlap across protocols"),
        ("Issue 4b / Phase 5", "Evaluate actual Stacking architecture under strict splits S0-S5 with group/forward-time OOF meta-features + matched-size checks", "Critical", "Pending", "src/jnca_submission_final/step2_selection_and_group_stacking.py", "EXP_REV_STACK_SPLIT_05", "Historical paper reported strict splits for CatBoost only", "Section 5.2 / Strict Splits", "Must run leakage-free OOF Stacking for S0-S5 alongside CatBoost/RF/XGB/Voting"),
        ("Issue 5", "Inconsistent experimental protocols: unified MASTER_EXPERIMENT_REGISTRY separating 3-class, transfer, CatBoost vs Stacking splits, frozen 0.80 vs 0.50, H-F1 formula", "High", "In progress", "MASTER_EXPERIMENT_REGISTRY.csv", "EXP_REV_REG_06", "Schema created; populating across all experiments", "All Results Sections", "All experiments must write into single registry"),
        ("Issue 6", "Feature harmonisation: complete 28 H2 feature table (raw cols, units, exact formulas, NaN/clipping, compatibility, fwd_header_ratio exact implementation)", "High", "Pending", "src/jnca_validation/features.py", "EXP_REV_H2_07", "Code inspection shows fwd_header_ratio = fwd_h / (fwd_h + fwd_b + 1e-6)", "Section 3 / Features", "Full CSV, compatibility audit, unit tests, and LaTeX table needed"),
        ("Issue 7", "Threshold selection & probability calibration: provenance of 0.80 vs 0.50, sigmoid/isotonic calibration on val, Brier/LogLoss/ECE, complete represented+external at 0.80", "High", "Pending", "src/jnca_validation/exp2_model_selection.py; step1", "EXP_REV_CAL_08", "0.80 vs 0.50 mixed in prior manuscript tables", "Section 4 & 5 / Calibration", "Calibration experiments and sensitivity curves pending"),
        ("Issue 8", "Statistical uncertainty: cluster audit (host-pair sizes, concentration), 1000+ bootstrap replicates, ESS / cluster qualification, paired comparisons", "High", "Pending", "src/jnca_validation/exp6_robustness_uncertainty.py", "EXP_REV_STAT_09", "CICIDS Friday positives in 1 host pair; host-pair CI 54.8x wider than row CI", "Section 5 / Uncertainty", "Must run >=1000 replicates, paired tests, and justify limitations"),
        ("Issue 9", "Contemporary baselines & lightweight generalisation candidates: LR, RF, XGB, CatBoost, LightGBM, Isolation Forest, weighting vs resampling, G0-G7 ablation", "High/Medium", "Pending", "new src/jnca_revision/ baselines module", "EXP_REV_BASE_10", "lightgbm installed cleanly", "Section 5 / Baselines", "Fair equal-budget comparison and validation-only G0-G7 pending"),
        ("Issue 10", "Novelty repositioning, updated domain shift + robustness + SOTA literature + JNCA LaTeX formatting (elsarticle, Highlights, CRediT, British English) + Reviewer Response", "High", "Pending", "Research_Paper.pdf; JNCA_SENTENCE_REFINEMENT/", "EXP_REV_MS_11", "Base paper (Tawalbeh 2026) and JNCA guidelines retrieved", "Entire Manuscript", "Revision of full LaTeX manuscript and point-by-point response pending all experimental results"),
    ]
    cols = [
        "Issue_ID", "Requested_Correction", "Severity", "Status",
        "Relevant_Source_Files", "Experiment_ID", "Supporting_Evidence",
        "Manuscript_Section", "Remaining_Limitations",
    ]
    return pd.DataFrame(issues, columns=cols)


def main():
    ensure_revision_dirs()
    git_info = get_git_info()
    env_info = get_env_info()
    df_data = audit_datasets()
    df_ckpt = audit_checkpoints()
    df_hist = build_historical_metric_registry()
    df_trk = build_reviewer_tracker()

    df_hist.to_csv(rev_path("00_audit", "HISTORICAL_METRIC_REGISTRY.csv"), index=False)
    df_trk.to_csv(rev_path("00_audit", "REVIEWER_REQUIREMENT_TRACKER.csv"), index=False)
    df_data.to_csv(rev_path("00_audit", "DATASET_PROVENANCE_AUDIT.csv"), index=False)
    df_ckpt.to_csv(rev_path("00_audit", "CHECKPOINT_PROVENANCE_AUDIT.csv"), index=False)

    with open(rev_path("configurations", "environment_hardware.json"), "w", encoding="utf-8") as f:
        json.dump({"git": git_info, "env": env_info}, f, indent=2)

    # MISSING_ARTIFACTS.md
    inacc = df_ckpt[df_ckpt["Status"] != "VERIFIED_LOADABLE"]
    miss_lines = [
        "# Missing, Inaccessible, and Unhydrated Artifacts Audit",
        "",
        f"Audit Timestamp (UTC): `{env_info['timestamp_utc']}`",
        f"Git Commit: `{git_info['commit']}` (branch `{git_info['branch']}`)",
        "",
        "## 1. Inaccessible / Cloud-Unhydrated Checkpoints (`OSError: [Errno 22]`)",
        "The following legacy checkpoints exist as Windows OneDrive cloud-only stub files and raise `OSError 22` on local read; they CANNOT be loaded directly:",
        "",
    ]
    for _, r in inacc.iterrows():
        miss_lines.append(f"- `{r['Path']}` (`{r['Size_Bytes']:,}` bytes) — `{r['Status']}` (`{r['Detail']}`)")

    miss_lines.extend([
        "",
        "## 2. Historical Configurations and Environments Unavailable",
        "- **Original 3-class BCCC checkpoints (`run_experiment.py`):** Binary `.pkl` files (`checkpoints/stacking_model.pkl`, `models/*.pkl`, `saved_models/*.pkl`) are unhydrated; only Optuna `best_params` (`reports/experiment_config.json`) and aggregate outputs (`reports/model_comparison.csv`, `reports/per_class_metrics.csv`) remain accessible.",
        "- **Original H0 24-feature & F2 28-feature SoftVoting checkpoints (`EXP_HIST_03`, `EXP_HIST_04`):** Removed in prior repo cleanup commit `ec603c4`.",
        "- **Original M0–M4 historical `execution_final_pipeline` full execution environment (exact historical package builds & wall-clock hardware during initial run):** Unavailable prior to this revision.",
        "- **`shap` Python library:** Not installed in current Python 3.11.9 environment; TreeSHAP values can be computed natively via XGBoost (`pred_contribs=True`) / CatBoost (`ShapValues`) or permutation importance where applicable.",
        "- **`0.80` Threshold Original Search Trace:** Retained `reports/JNCA_FINAL_VALIDATION/manifests/02_FINAL_MODEL_CONFIG.json` specifies the selected threshold `0.80` and rule (`Maximize val H-F1 s.t. val mean FPR <= 0.05`), but the granular pre-revision threshold-selection log table was regenerated/audited separately in Phase 8.",
    ])
    with open(rev_path("00_audit", "MISSING_ARTIFACTS.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(miss_lines) + "\n")

    # REPOSITORY_AUDIT.md
    loadable = df_ckpt[df_ckpt["Status"] == "VERIFIED_LOADABLE"]
    repo_lines = [
        "# Complete Repository, Dataset, Environment & Methodological Audit (Phase 0)",
        "",
        f"- **Audit Timestamp (UTC):** `{env_info['timestamp_utc']}`",
        f"- **Git Commit:** `{git_info['commit']}` | **Branch:** `{git_info['branch']}`",
        f"- **Remote:** `{git_info['remote']}`",
        f"- **Platform:** `{env_info['platform']}` | **CPU Logical Cores:** `{env_info['cpu_logical']}` | **RAM:** `{env_info['ram_gb']} GB`",
        f"- **Python:** `{sys.version.split()[0]}` | `numpy={env_info['packages']['numpy']}`, `pandas={env_info['packages']['pandas']}`, `sklearn={env_info['packages']['sklearn']}`, `xgboost={env_info['packages']['xgboost']}`, `catboost={env_info['packages']['catboost']}`, `lightgbm={env_info['packages']['lightgbm']}`, `pytest={env_info['packages']['pytest']}`",
        "",
        "## 1. Dataset Integrity & Population Inventory",
        "",
        df_to_md(df_data[["Dataset", "File", "Raw_Rows", "Removed_Header_Or_NaN", "Valid_Rows", "Num_Cols"]]),
        "",
        "## 2. Accessible Verified Checkpoints & Prediction Caches",
        "",
        df_to_md(loadable[["Path", "Size_Bytes", "SHA256", "Detail"]]),
        "",
        "## 3. Critical Methodological Findings from Pre-Revision Code Inspection",
        "1. **Below-Chance ROC-AUC (0.2987) (`checkpoints/cross_dataset/common_stacking.pkl`):** Confirmed trace target in Section 5.3 evaluated on all 2,830,743 CICIDS2017 flows; positive class mapping merges `{0=Attack, 2=Suspicious}` vs `{1=Benign}`. Requires full root-cause verification across embedded vs standalone base learners (Phase 1).",
        "2. **Mixed Thresholds (`0.50` vs `0.80`):** Historical manuscript tables reported represented-domain BCCC/CICIDS at diagnostic `0.50` while external CIC-DDoS2019 emphasized `0.80`; complete dual-threshold accounting required.",
        "3. **CatBoost vs Stacking Split Gap:** Prior strict splits (`Random`, `Deduplicated`, `Host-Pair`, `Day 4`, `Chronological`) evaluated H2 CatBoost, whereas Stacking strict-split validation requires complete group-aware / forward-time OOF verification (Phase 5).",
        "4. **H2 Formula Nuance (`src/jnca_validation/features.py` L141):** Implemented `fwd_header_ratio = fwd_h / (fwd_h + 0*bwd_h + fwd_b + 1e-6)` (ratio of forward header bytes to forward header+payload bytes), differing from naive `fwd_h / (fwd_h + bwd_h)` interpretations.",
        "5. **Development Exposure of Test Splits:** Prior M3 CatBoost selection (`src/paper_final/execute_final_pipeline.py`) exposed test metrics & Wednesday DoS; M3 Stacking selection (`exp2_model_selection.py`) excluded test metrics during candidate ranking, though CIC-DDoS2019 remains an inspected historical external benchmark rather than untouched future capture.",
        "6. **Base Paper Reference (`Research_Paper.pdf`):** Verified as Tawalbeh, Almomani & Daraghmeh (2026), *Cluster Computing* 29:200, DOI `10.1007/s10586-025-05897-7` (273->50 features on BCCC-cPacket-Cloud-DDoS-2024; RF ~95% acc, DT/LightGBM/CatBoost/XGBoost ~93% acc, LR 80% acc).",
    ]
    with open(rev_path("00_audit", "REPOSITORY_AUDIT.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(repo_lines) + "\n")

    print("[OK] Phase 0 audit completed:")
    print(f"  Datasets audited: {len(df_data)}")
    print(f"  Checkpoints/caches audited: {len(df_ckpt)} ({len(loadable)} loadable, {len(inacc)} inaccessible)")
    print(f"  Historical metric rows registered: {len(df_hist)}")
    print(f"  Reviewer requirements tracked: {len(df_trk)}")


if __name__ == "__main__":
    main()
