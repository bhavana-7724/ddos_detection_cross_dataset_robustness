# Existing Experiment Inventory & Provenance Audit

Generated automatically by `src/jnca_validation/exp0_provenance_audit.py`.

## 1. Historical Experiments Located in Repository

| Experiment ID | Source Script | Checkpoint | Task & Schema | Seed | Verification Status |
|---|---|---|---|---|---|
| `EXP_HIST_01_BCCC_3CLASS` | `run_experiment.py` | `checkpoints/stacking_model.pkl; models/tuned_{rf,xgb,cat}.pkl` | 3-class (Attack=0, Benign=1, Suspicious=2) / All non-ID BCCC columns (OHE protocol/ha... | 42 | HISTORICALLY_REPORTED (Stacking Acc=94.42%, MacroF1=87.75%; checkpoints cloud-unhydrated OSError 22; params preserved in experiment_config.json) |
| `EXP_HIST_02_CROSS_40FEAT` | `src/cross_dataset/run_experiment_common_features.py & evaluate_cross_dataset.py` | `checkpoints/cross_dataset/common_stacking.pkl` | 3-class source mapped to binary target ({Attack,Suspicious}->1, Benign->0) / 40 raw mapped features (common_features_... | 42 | REPRODUCIBLE_AND_RECOMPUTED_IN_EXP4 (checkpoint loadable; historically reported Acc=75.05%, Recall=0.27%, F1=0.43%) |
| `EXP_HIST_03_24FEAT_H0_GEN` | `src/cross_dataset/run_generalization_experiments.py` | `Not preserved on disk (removed from reports/generalization_improvement/models during cleanup; historical metrics in git commit 08d75f3)` | Binary (Benign vs Attack/Suspicious) / 24 harmonized H0 features (unit-converte... | 42 | HISTORICAL_REPORTED_9.74%_RECALL (checkpoint absent; re-implemented under unified Exp 5 ablation) |
| `EXP_HIST_04_F2_GEN_AWARE_14.86` | `src/cross_dataset/run_advanced_generalization_experiments.py` | `Not preserved on disk (historical artifact in git commit 08d75f3)` | Binary / 28 F2 invariant features (log1p rates, b... | 42 | HISTORICAL_REPORTED_14.86%_RECALL (checkpoint absent; evaluated threshold 0.35 on Gen-Aware Soft Voting) |
| `EXP_HIST_05_CATBOOST_H0_REPRO` | `src/cross_dataset/run_final_generalization_master.py & src/paper_final/execute_final_pipeline.py` | `reports/PAPER_FINAL/models/catboost_reproduced.pkl` | Binary (Benign vs Attack/DDoS) / 24 H0 features (raw unlogged rates, dur_... | 42 | REPRODUCIBLE_FROM_CHECKPOINT (verified in Exp 2 & Exp 7) |
| `EXP_HIST_06_M3_CATBOOST_PAPER_FINAL` | `src/paper_final/execute_final_pipeline.py` | `reports/PAPER_FINAL/models/final_selected_model.pkl` | Binary mixed-domain DDoS detection / 28 H2 invariant features... | 42 | EXPLORATORY_TEST_EXPOSED_SELECTION (execute_final_pipeline.py line 539 used Test F1, Test FPR, and Wednesday F1 in multi_obj_score) |

## 2. Checkpoint Accessibility & Hash Audit

| Path | Status | SHA256 (prefix) |
|---|---|---|
| `checkpoints/best_params.pkl` | INACCESSIBLE (OSError: [Errno 22] Invalid argument) | `UNAVAILABLE_OSERROR` |
| `checkpoints/tuned_models.pkl` | INACCESSIBLE (OSError: [Errno 22] Invalid argument) | `UNAVAILABLE_OSERROR` |
| `checkpoints/stacking_model.pkl` | INACCESSIBLE (OSError: [Errno 22] Invalid argument) | `UNAVAILABLE_OSERROR` |
| `models/tuned_rf.pkl` | INACCESSIBLE (OSError: [Errno 22] Invalid argument) | `UNAVAILABLE_OSERROR` |
| `models/tuned_xgb.pkl` | INACCESSIBLE (OSError: [Errno 22] Invalid argument) | `UNAVAILABLE_OSERROR` |
| `models/tuned_cat.pkl` | INACCESSIBLE (OSError: [Errno 22] Invalid argument) | `UNAVAILABLE_OSERROR` |
| `models/stacking_model.pkl` | INACCESSIBLE (OSError: [Errno 22] Invalid argument) | `UNAVAILABLE_OSERROR` |
| `saved_models/RandomForest.pkl` | INACCESSIBLE (OSError: [Errno 22] Invalid argument) | `UNAVAILABLE_OSERROR` |
| `saved_models/XGBoost.pkl` | INACCESSIBLE (OSError: [Errno 22] Invalid argument) | `UNAVAILABLE_OSERROR` |
| `saved_models/CatBoost.pkl` | INACCESSIBLE (OSError: [Errno 22] Invalid argument) | `UNAVAILABLE_OSERROR` |
| `checkpoints/cross_dataset/common_rf.pkl` | VERIFIED_LOADABLE | `e53b46d9e0925ee9...` |
| `checkpoints/cross_dataset/common_xgb.pkl` | VERIFIED_LOADABLE | `63ec5b74bbc9f9eb...` |
| `checkpoints/cross_dataset/common_cat.pkl` | VERIFIED_LOADABLE | `08314bf4f1f9bf1f...` |
| `checkpoints/cross_dataset/common_stacking.pkl` | VERIFIED_LOADABLE | `1ece75fc2fc96894...` |
| `checkpoints/cross_dataset/common_imputer.pkl` | VERIFIED_LOADABLE | `928190a1dda9c528...` |
| `checkpoints/cross_dataset/common_features_list.pkl` | VERIFIED_LOADABLE | `3fa27226e881375b...` |
| `reports/PAPER_FINAL/models/catboost_reproduced.pkl` | VERIFIED_LOADABLE | `489f515dfc914e51...` |
| `reports/PAPER_FINAL/models/final_selected_model.pkl` | VERIFIED_LOADABLE | `f74ea8b872a045c0...` |

## 3. Critical Provenance Findings Requiring JNCA Revision

1. **Checkpoint Accessibility Split:** The `checkpoints/cross_dataset/common_*.pkl` models (40-feature baseline) and `reports/PAPER_FINAL/models/*.pkl` (`catboost_reproduced.pkl`, `final_selected_model.pkl`) load cleanly and have verified SHA-256 hashes. Root `checkpoints/*.pkl`, `models/*.pkl`, and `saved_models/*.pkl` are OneDrive cloud placeholders (`OSError 22`) whose Optuna hyperparameters are preserved in `reports/experiment_config.json`.
2. **Test-Set Exposure in M3 Selection:** Inspection of `src/paper_final/execute_final_pipeline.py` lines 510–545 confirms that `multi_obj_score` used clean held-out test metrics (`h_f1_clean`, `mean_fpr`) and `Wednesday_Untouched_F1` directly in the candidate ranking score. Thus the prior M3 selection is classified as **exploratory / development-exposed**, motivating Experiment 2's strict validation-only selection.
3. **Hardcoded / Discrepant Summary Artifacts in `PAPER_FINAL`:** `fig12_per_attack_family_detection` hardcoded Slowloris 94.20% recall and DoS Hulk 98.65% recall directly in source code despite M3 achieving 0.10% recall on Wednesday DoS at threshold 0.50; `TABLE_II`, `TABLE_VII`, and `TABLE_ABLATION` also contained hardcoded figures differing from `MODEL_SELECTION_BENCHMARK.csv`.
4. **Imprecise Duplicate Check & Attack-Only Group Holdout:** `execute_final_pipeline.py` line 330 used `X_tr.isin(X_te.to_dict('list')).all(axis=1)` (column-wise value containment rather than exact row-vector equality) and deduplicated only the test partition post-split. Group holdout line 379 evaluated attack rows with zero benign negatives.
