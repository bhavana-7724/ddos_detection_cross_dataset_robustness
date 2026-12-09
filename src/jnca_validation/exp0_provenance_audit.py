"""
Experiment 0: Complete Repository & Model Provenance Manifest Reconstruction.
Reads existing scripts, JSON manifests, historical metrics CSVs, and model checkpoints
without modifying historical outputs.
"""

import json
import os
import hashlib
import joblib
import pandas as pd


OUT_BASE = "reports/JNCA_FINAL_VALIDATION"


def file_sha256(path):
    if not os.path.exists(path):
        return None
    try:
        h = hashlib.sha256()
        with open(path, "rb") as f:
            for chunk in iter(lambda: f.read(65536), b""):
                h.update(chunk)
        return h.hexdigest()
    except OSError:
        return "UNAVAILABLE_OSERROR"


def inspect_checkpoint(path):
    if not os.path.exists(path):
        return {"exists": False, "loadable": False, "status": "MISSING", "sha256": None, "params": None}
    sha = file_sha256(path)
    try:
        obj = joblib.load(path)
        if isinstance(obj, dict):
            params = {k: (v.get_params() if hasattr(v, "get_params") else str(v)) for k, v in obj.items()}
        elif hasattr(obj, "get_params"):
            p = obj.get_params()
            if "estimators" in p:
                params = {
                    "type": type(obj).__name__,
                    "estimators": [n for n, _ in p["estimators"]],
                    "final_estimator": str(p.get("final_estimator")),
                    "cv": str(p.get("cv")),
                }
            else:
                keep = [
                    "n_estimators", "max_depth", "min_samples_split", "learning_rate",
                    "iterations", "depth", "l2_leaf_reg", "random_state", "random_seed",
                    "class_weight", "auto_class_weights", "subsample", "colsample_bytree",
                ]
                params = {k: p[k] for k in keep if k in p}
                params["type"] = type(obj).__name__
                if hasattr(obj, "feature_names_") and obj.feature_names_ is not None:
                    params["n_features"] = len(obj.feature_names_)
        else:
            params = {"type": type(obj).__name__}
        return {"exists": True, "loadable": True, "status": "VERIFIED_LOADABLE", "sha256": sha, "params": params}
    except Exception as e:
        return {
            "exists": True,
            "loadable": False,
            "status": f"INACCESSIBLE ({type(e).__name__}: {e})",
            "sha256": sha,
            "params": None,
        }


def main():
    os.makedirs(os.path.join(OUT_BASE, "manifests"), exist_ok=True)
    os.makedirs(os.path.join(OUT_BASE, "metrics"), exist_ok=True)

    with open("reports/experiment_config.json", "r", encoding="utf-8") as f:
        exp_cfg = json.load(f)

    ckpt_paths = [
        "checkpoints/best_params.pkl",
        "checkpoints/tuned_models.pkl",
        "checkpoints/stacking_model.pkl",
        "models/tuned_rf.pkl",
        "models/tuned_xgb.pkl",
        "models/tuned_cat.pkl",
        "models/stacking_model.pkl",
        "saved_models/RandomForest.pkl",
        "saved_models/XGBoost.pkl",
        "saved_models/CatBoost.pkl",
        "checkpoints/cross_dataset/common_rf.pkl",
        "checkpoints/cross_dataset/common_xgb.pkl",
        "checkpoints/cross_dataset/common_cat.pkl",
        "checkpoints/cross_dataset/common_stacking.pkl",
        "checkpoints/cross_dataset/common_imputer.pkl",
        "checkpoints/cross_dataset/common_features_list.pkl",
        "reports/PAPER_FINAL/models/catboost_reproduced.pkl",
        "reports/PAPER_FINAL/models/final_selected_model.pkl",
    ]
    ckpt_info = {p: inspect_checkpoint(p) for p in ckpt_paths}

    # Build authoritative existing experiment manifest
    experiments = [
        {
            "experiment_id": "EXP_HIST_01_BCCC_3CLASS",
            "source_script": "run_experiment.py",
            "checkpoint": "checkpoints/stacking_model.pkl; models/tuned_{rf,xgb,cat}.pkl",
            "checkpoint_status": ckpt_info["checkpoints/stacking_model.pkl"]["status"],
            "feature_schema": "All non-ID BCCC columns (OHE protocol/handshake_state + numeric, SimpleImputer median)",
            "dataset": "BCCC-cPacket-Cloud-DDoS-2024 (merged_CSVs.csv, N=700,774)",
            "split": "70/15/15 stratified flow split (490,541 / 105,116 / 105,117) [note: CSV uses exact split]",
            "random_seed": 42,
            "classification_task": "3-class (Attack=0, Benign=1, Suspicious=2)",
            "decision_threshold": "argmax",
            "reported_metrics_file": "reports/model_comparison.csv",
            "verification_status": "HISTORICALLY_REPORTED (Stacking Acc=94.42%, MacroF1=87.75%; checkpoints cloud-unhydrated OSError 22; params preserved in experiment_config.json)",
        },
        {
            "experiment_id": "EXP_HIST_02_CROSS_40FEAT",
            "source_script": "src/cross_dataset/run_experiment_common_features.py & evaluate_cross_dataset.py",
            "checkpoint": "checkpoints/cross_dataset/common_stacking.pkl",
            "checkpoint_status": ckpt_info["checkpoints/cross_dataset/common_stacking.pkl"]["status"],
            "feature_schema": "40 raw mapped features (common_features_list.pkl) + SimpleImputer(median)",
            "dataset": "Train: BCCC 70% (N=490,541); Eval: All 8 CICIDS2017 MachineLearningCVE CSVs (N=2,830,743)",
            "split": "BCCC 70/15/15 train -> Full CICIDS2017 zero-shot",
            "random_seed": 42,
            "classification_task": "3-class source mapped to binary target ({Attack,Suspicious}->1, Benign->0)",
            "decision_threshold": "argmax mapped to binary",
            "reported_metrics_file": "reports/cross_dataset/cicids_evaluation_metrics.csv",
            "verification_status": "REPRODUCIBLE_AND_RECOMPUTED_IN_EXP4 (checkpoint loadable; historically reported Acc=75.05%, Recall=0.27%, F1=0.43%)",
        },
        {
            "experiment_id": "EXP_HIST_03_24FEAT_H0_GEN",
            "source_script": "src/cross_dataset/run_generalization_experiments.py",
            "checkpoint": "Not preserved on disk (removed from reports/generalization_improvement/models during cleanup; historical metrics in git commit 08d75f3)",
            "checkpoint_status": "HISTORICAL_GIT_ARCHIVE_ONLY",
            "feature_schema": "24 harmonized H0 features (unit-converted duration, raw unlogged rates)",
            "dataset": "BCCC 70/15/15 -> Full CICIDS2017 (Protocol A/B/C)",
            "split": "70/15/15 stratified flow split",
            "random_seed": 42,
            "classification_task": "Binary (Benign vs Attack/Suspicious)",
            "decision_threshold": "0.50 (default)",
            "reported_metrics_file": "git:08d75f3:reports/generalization_improvement/metrics/ablation_study_results.csv",
            "verification_status": "HISTORICAL_REPORTED_9.74%_RECALL (checkpoint absent; re-implemented under unified Exp 5 ablation)",
        },
        {
            "experiment_id": "EXP_HIST_04_F2_GEN_AWARE_14.86",
            "source_script": "src/cross_dataset/run_advanced_generalization_experiments.py",
            "checkpoint": "Not preserved on disk (historical artifact in git commit 08d75f3)",
            "checkpoint_status": "HISTORICAL_GIT_ARCHIVE_ONLY",
            "feature_schema": "28 F2 invariant features (log1p rates, behavioral ratios)",
            "dataset": "BCCC 120k train subsample -> Full CICIDS2017",
            "split": "70/15/15 stratified + 120k subsample",
            "random_seed": 42,
            "classification_task": "Binary",
            "decision_threshold": "0.35",
            "reported_metrics_file": "git:08d75f3:reports/advanced_generalization_novelty/FIVE_MODEL_COMPARISON.csv",
            "verification_status": "HISTORICAL_REPORTED_14.86%_RECALL (checkpoint absent; evaluated threshold 0.35 on Gen-Aware Soft Voting)",
        },
        {
            "experiment_id": "EXP_HIST_05_CATBOOST_H0_REPRO",
            "source_script": "src/cross_dataset/run_final_generalization_master.py & src/paper_final/execute_final_pipeline.py",
            "checkpoint": "reports/PAPER_FINAL/models/catboost_reproduced.pkl",
            "checkpoint_status": ckpt_info["reports/PAPER_FINAL/models/catboost_reproduced.pkl"]["status"],
            "feature_schema": "24 H0 features (raw unlogged rates, dur_clip=1e-6)",
            "dataset": "BCCC 80k train -> CICIDS2017 Friday DDoS Full (N=225,745)",
            "split": "70/15/15 stratified + 80k train subsample",
            "random_seed": 42,
            "classification_task": "Binary (Benign vs Attack/DDoS)",
            "decision_threshold": "0.50 and 0.35",
            "reported_metrics_file": "reports/PAPER_FINAL/metrics/AUDIT_METRIC_VERIFICATION.csv",
            "verification_status": "REPRODUCIBLE_FROM_CHECKPOINT (verified in Exp 2 & Exp 7)",
        },
        {
            "experiment_id": "EXP_HIST_06_M3_CATBOOST_PAPER_FINAL",
            "source_script": "src/paper_final/execute_final_pipeline.py",
            "checkpoint": "reports/PAPER_FINAL/models/final_selected_model.pkl",
            "checkpoint_status": ckpt_info["reports/PAPER_FINAL/models/final_selected_model.pkl"]["status"],
            "feature_schema": "28 H2 invariant features",
            "dataset": "M3 Domain-Balanced (20k x 4 cells from BCCC Train + CICIDS Friday Train)",
            "split": "70/15/15 stratified flow split + 80k train pool -> 20k/class/domain balanced",
            "random_seed": 42,
            "classification_task": "Binary mixed-domain DDoS detection",
            "decision_threshold": "0.50",
            "reported_metrics_file": "reports/PAPER_FINAL/metrics/MODEL_SELECTION_BENCHMARK.csv",
            "verification_status": "EXPLORATORY_TEST_EXPOSED_SELECTION (execute_final_pipeline.py line 539 used Test F1, Test FPR, and Wednesday F1 in multi_obj_score)",
        },
    ]

    manifest_out = {
        "repository": "CS_ML mini project / ddos_detection_cross_dataset_robustness",
        "experiment_config_json": exp_cfg,
        "checkpoints": ckpt_info,
        "experiments": experiments,
        "known_audit_discrepancies_in_paper_final": [
            "execute_final_pipeline.py line 330 used X_tr.isin(X_te.to_dict('list')).all(axis=1) (column-wise set membership, not exact row-tuple match).",
            "execute_final_pipeline.py line 539 included clean test Harmonic F1, test FPR, and Wednesday DoS F1 inside multi_obj_score when selecting M3_CatBoost -> compromises untouched status of test & Wednesday sets.",
            "execute_final_pipeline.py lines 855-863 (TABLE_ABLATION), 1090-1091 (fig12), 1118-1124 (TABLE_II), and 1140-1145 (TABLE_VII) contained hardcoded numbers rather than computed values (e.g. fig12 claimed Slowloris 94.2% recall despite Wednesday DoS recall being 0.10% at tau=0.50).",
            "execute_final_pipeline.py line 378 (Group Holdout) evaluated test mask strictly on attack rows (0 benign rows in test), making Accuracy == Recall by construction and Precision=100% trivially.",
        ],
    }

    with open(os.path.join(OUT_BASE, "manifests", "00_EXISTING_EXPERIMENT_MANIFEST.json"), "w", encoding="utf-8") as f:
        json.dump(manifest_out, f, indent=2, default=str)

    # Create 02_MODEL_PROVENANCE.csv
    prov_rows = []
    # Include baseline Optuna models + PAPER_FINAL + common_40 models
    prov_rows.append({
        "Model_ID": "BCCC_3CLASS_RF_TUNED",
        "Algorithm": "RandomForestClassifier",
        "Library_Version": "scikit-learn (recorded 1.8.0 in env)",
        "Feature_Representation": "Full BCCC minus 6 IDs + activity (~316 raw -> OHE)",
        "Train_Samples": 490541,
        "Val_Samples": 105116,
        "Test_Samples": 105117,
        "Random_Seed": 42,
        "Class_Weighting": "balanced",
        "Optuna_Search_Space": "n_estimators:[50,100], max_depth:[5,20], min_samples_split:[2,5]",
        "Optuna_Trials": 3,
        "Best_Hyperparameters": json.dumps(exp_cfg["best_params"]["RF"]),
        "Selection_Objective": "Validation Macro F1 (3-class)",
        "Preprocessing_Pipeline": "SimpleImputer(median) + OHE(protocol, handshake_state) fitted on Train",
        "Decision_Threshold": "argmax",
        "Checkpoint_File": "models/tuned_rf.pkl",
        "Checkpoint_Loadable": ckpt_info["models/tuned_rf.pkl"]["loadable"],
        "Training_Command": "python run_experiment.py",
        "Saved_Test_Result": "Acc=0.9085, MacroF1=0.8398",
        "Audit_Note": "Checkpoint unhydrated OneDrive cloud placeholder (OSError 22); metrics in reports/model_comparison.csv",
    })
    prov_rows.append({
        "Model_ID": "BCCC_3CLASS_XGB_TUNED",
        "Algorithm": "XGBClassifier",
        "Library_Version": "xgboost (3.2.0 in env)",
        "Feature_Representation": "Full BCCC minus IDs (~316 raw -> OHE)",
        "Train_Samples": 490541,
        "Val_Samples": 105116,
        "Test_Samples": 105117,
        "Random_Seed": 42,
        "Class_Weighting": "compute_sample_weight('balanced')",
        "Optuna_Search_Space": "n_estimators:[50,100], max_depth:[3,8], lr:[0.05,0.2]",
        "Optuna_Trials": 3,
        "Best_Hyperparameters": json.dumps(exp_cfg["best_params"]["XGB"]),
        "Selection_Objective": "Validation Macro F1 (3-class)",
        "Preprocessing_Pipeline": "SimpleImputer(median) + OHE fitted on Train",
        "Decision_Threshold": "argmax",
        "Checkpoint_File": "models/tuned_xgb.pkl",
        "Checkpoint_Loadable": ckpt_info["models/tuned_xgb.pkl"]["loadable"],
        "Training_Command": "python run_experiment.py",
        "Saved_Test_Result": "Acc=0.9010, MacroF1=0.8316",
        "Audit_Note": "Checkpoint unhydrated OneDrive cloud placeholder (OSError 22)",
    })
    prov_rows.append({
        "Model_ID": "BCCC_3CLASS_CAT_TUNED",
        "Algorithm": "CatBoostClassifier",
        "Library_Version": "catboost (1.2.10 in env)",
        "Feature_Representation": "Full BCCC minus IDs (~316 raw -> OHE)",
        "Train_Samples": 490541,
        "Val_Samples": 105116,
        "Test_Samples": 105117,
        "Random_Seed": 42,
        "Class_Weighting": "auto_class_weights='Balanced'",
        "Optuna_Search_Space": "iterations:[50,100], depth:[4,8], lr:[0.05,0.2]",
        "Optuna_Trials": 3,
        "Best_Hyperparameters": json.dumps(exp_cfg["best_params"]["CAT"]),
        "Selection_Objective": "Validation Macro F1 (3-class)",
        "Preprocessing_Pipeline": "SimpleImputer(median) + OHE fitted on Train",
        "Decision_Threshold": "argmax",
        "Checkpoint_File": "models/tuned_cat.pkl",
        "Checkpoint_Loadable": ckpt_info["models/tuned_cat.pkl"]["loadable"],
        "Training_Command": "python run_experiment.py",
        "Saved_Test_Result": "Acc=0.8824, MacroF1=0.8069",
        "Audit_Note": "Checkpoint unhydrated OneDrive cloud placeholder (OSError 22)",
    })
    prov_rows.append({
        "Model_ID": "BCCC_3CLASS_STACKING",
        "Algorithm": "StackingClassifier (RF+XGB+CAT -> LogisticRegression)",
        "Library_Version": "scikit-learn",
        "Feature_Representation": "Full BCCC minus IDs (~316 raw -> OHE)",
        "Train_Samples": 490541,
        "Val_Samples": 105116,
        "Test_Samples": 105117,
        "Random_Seed": 42,
        "Class_Weighting": "Base balanced; meta unweighted",
        "Optuna_Search_Space": "Inherits RF/XGB/CAT tuned params (no early stopping in CV)",
        "Optuna_Trials": 3,
        "Best_Hyperparameters": "LogisticRegression(max_iter=1000), StratifiedKFold(3, shuffle=True, seed=42)",
        "Selection_Objective": "Base tuned on Val Macro F1",
        "Preprocessing_Pipeline": "SimpleImputer(median) + OHE fitted on Train",
        "Decision_Threshold": "argmax",
        "Checkpoint_File": "models/stacking_model.pkl",
        "Checkpoint_Loadable": ckpt_info["models/stacking_model.pkl"]["loadable"],
        "Training_Command": "python run_experiment.py",
        "Saved_Test_Result": "Acc=0.9442, MacroF1=0.8775",
        "Audit_Note": "Checkpoint unhydrated OneDrive cloud placeholder (OSError 22)",
    })
    prov_rows.append({
        "Model_ID": "CROSS_40FEAT_STACKING",
        "Algorithm": "StackingClassifier (RF+XGB+CAT -> LogisticRegression)",
        "Library_Version": "scikit-learn 1.8.0 / xgb / catboost",
        "Feature_Representation": "40 common numerical raw mapped features",
        "Train_Samples": 490541,
        "Val_Samples": 105116,
        "Test_Samples": 2830743,
        "Random_Seed": 42,
        "Class_Weighting": "Base balanced",
        "Optuna_Search_Space": "Reused best_params.pkl from run_experiment.py",
        "Optuna_Trials": 0,
        "Best_Hyperparameters": json.dumps(ckpt_info["checkpoints/cross_dataset/common_stacking.pkl"]["params"]),
        "Selection_Objective": "Inherited from BCCC 3-class tuning",
        "Preprocessing_Pipeline": "SimpleImputer(median) (common_imputer.pkl) fitted on BCCC Train (no unit scaling)",
        "Decision_Threshold": "argmax ({0,2}->Attack, 1->Benign)",
        "Checkpoint_File": "checkpoints/cross_dataset/common_stacking.pkl",
        "Checkpoint_Loadable": ckpt_info["checkpoints/cross_dataset/common_stacking.pkl"]["loadable"],
        "Training_Command": "cd src/cross_dataset && python run_experiment_common_features.py && python evaluate_cross_dataset.py",
        "Saved_Test_Result": "CICIDS Full: Acc=0.7505, Attack_Recall=0.0027, Attack_F1=0.0043",
        "Audit_Note": "LOADABLE CHECKPOINT VERIFIED — root-cause target of Exp 4",
    })
    prov_rows.append({
        "Model_ID": "PAPER_FINAL_H0_CATBOOST",
        "Algorithm": "CatBoostClassifier",
        "Library_Version": "catboost 1.2.10",
        "Feature_Representation": "24 H0 features (unit-converted duration, unlogged rates, clip 1e-6)",
        "Train_Samples": 80000,
        "Val_Samples": 105116,
        "Test_Samples": 225745,
        "Random_Seed": 42,
        "Class_Weighting": "None",
        "Optuna_Search_Space": "Fixed manual config (not Optuna)",
        "Optuna_Trials": 0,
        "Best_Hyperparameters": json.dumps(ckpt_info["reports/PAPER_FINAL/models/catboost_reproduced.pkl"]["params"]),
        "Selection_Objective": "Reproduction baseline",
        "Preprocessing_Pipeline": "Deterministic H0 transform (no learned scaler)",
        "Decision_Threshold": "0.50 / 0.35 (diagnostic)",
        "Checkpoint_File": "reports/PAPER_FINAL/models/catboost_reproduced.pkl",
        "Checkpoint_Loadable": ckpt_info["reports/PAPER_FINAL/models/catboost_reproduced.pkl"]["loadable"],
        "Training_Command": "python src/cross_dataset/run_final_generalization_master.py",
        "Saved_Test_Result": "CICIDS Friday Full @0.50: Rec=0.00007, FPR=0.1399; @0.35: Rec=0.0095, FPR=0.1898",
        "Audit_Note": "LOADABLE CHECKPOINT VERIFIED",
    })
    prov_rows.append({
        "Model_ID": "PAPER_FINAL_M3_CATBOOST",
        "Algorithm": "CatBoostClassifier (Domain-Balanced M3)",
        "Library_Version": "catboost 1.2.10",
        "Feature_Representation": "28 H2 invariant features",
        "Train_Samples": 80000,
        "Val_Samples": 138978,
        "Test_Samples": 138979,
        "Random_Seed": 42,
        "Class_Weighting": "Explicit 4-cell domain-class balance (20k x 4)",
        "Optuna_Search_Space": "Fixed manual config (not Optuna)",
        "Optuna_Trials": 0,
        "Best_Hyperparameters": json.dumps(ckpt_info["reports/PAPER_FINAL/models/final_selected_model.pkl"]["params"]),
        "Selection_Objective": "multi_obj_score in execute_final_pipeline.py (EXPOSED TO TEST & WEDNESDAY)",
        "Preprocessing_Pipeline": "Deterministic H2 transform + train medians for MCAR missingness",
        "Decision_Threshold": "0.50",
        "Checkpoint_File": "reports/PAPER_FINAL/models/final_selected_model.pkl",
        "Checkpoint_Loadable": ckpt_info["reports/PAPER_FINAL/models/final_selected_model.pkl"]["loadable"],
        "Training_Command": "python src/paper_final/execute_final_pipeline.py",
        "Saved_Test_Result": "BCCC F1=0.9012, CICIDS Friday F1=0.9989, Harmonic F1=0.9475, Wed DoS Rec@0.50=0.0010",
        "Audit_Note": "LOADABLE CHECKPOINT; CLASSIFIED AS EXPLORATORY TEST-EXPOSED SELECTION",
    })

    pd.DataFrame(prov_rows).to_csv(os.path.join(OUT_BASE, "metrics", "02_MODEL_PROVENANCE.csv"), index=False)

    # Write 00_EXPERIMENT_INVENTORY.md
    md = [
        "# Existing Experiment Inventory & Provenance Audit",
        "",
        "Generated automatically by `src/jnca_validation/exp0_provenance_audit.py`.",
        "",
        "## 1. Historical Experiments Located in Repository",
        "",
        "| Experiment ID | Source Script | Checkpoint | Task & Schema | Seed | Verification Status |",
        "|---|---|---|---|---|---|",
    ]
    for e in experiments:
        md.append(
            f"| `{e['experiment_id']}` | `{e['source_script']}` | `{e['checkpoint']}` | "
            f"{e['classification_task']} / {e['feature_schema'][:40]}... | {e['random_seed']} | {e['verification_status']} |"
        )
    md += [
        "",
        "## 2. Checkpoint Accessibility & Hash Audit",
        "",
        "| Path | Status | SHA256 (prefix) |",
        "|---|---|---|",
    ]
    for p, info in ckpt_info.items():
        sha = (info["sha256"][:16] + "...") if info["sha256"] and info["sha256"] != "UNAVAILABLE_OSERROR" else str(info["sha256"])
        md.append(f"| `{p}` | {info['status']} | `{sha}` |")

    md += [
        "",
        "## 3. Critical Provenance Findings Requiring JNCA Revision",
        "",
        "1. **Checkpoint Accessibility Split:** The `checkpoints/cross_dataset/common_*.pkl` models (40-feature baseline) and `reports/PAPER_FINAL/models/*.pkl` (`catboost_reproduced.pkl`, `final_selected_model.pkl`) load cleanly and have verified SHA-256 hashes. Root `checkpoints/*.pkl`, `models/*.pkl`, and `saved_models/*.pkl` are OneDrive cloud placeholders (`OSError 22`) whose Optuna hyperparameters are preserved in `reports/experiment_config.json`.",
        "2. **Test-Set Exposure in M3 Selection:** Inspection of `src/paper_final/execute_final_pipeline.py` lines 510–545 confirms that `multi_obj_score` used clean held-out test metrics (`h_f1_clean`, `mean_fpr`) and `Wednesday_Untouched_F1` directly in the candidate ranking score. Thus the prior M3 selection is classified as **exploratory / development-exposed**, motivating Experiment 2's strict validation-only selection.",
        "3. **Hardcoded / Discrepant Summary Artifacts in `PAPER_FINAL`:** `fig12_per_attack_family_detection` hardcoded Slowloris 94.20% recall and DoS Hulk 98.65% recall directly in source code despite M3 achieving 0.10% recall on Wednesday DoS at threshold 0.50; `TABLE_II`, `TABLE_VII`, and `TABLE_ABLATION` also contained hardcoded figures differing from `MODEL_SELECTION_BENCHMARK.csv`.",
        "4. **Imprecise Duplicate Check & Attack-Only Group Holdout:** `execute_final_pipeline.py` line 330 used `X_tr.isin(X_te.to_dict('list')).all(axis=1)` (column-wise value containment rather than exact row-vector equality) and deduplicated only the test partition post-split. Group holdout line 379 evaluated attack rows with zero benign negatives.",
    ]
    with open(os.path.join(OUT_BASE, "00_EXPERIMENT_INVENTORY.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(md) + "\n")

    print("Exp 0 Inventory & Provenance saved successfully.")


if __name__ == "__main__":
    main()
