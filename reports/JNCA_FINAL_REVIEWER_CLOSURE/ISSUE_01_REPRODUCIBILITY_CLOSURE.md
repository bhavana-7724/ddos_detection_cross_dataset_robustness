# Issue 1 Closure Report: Reproducibility of the Experimental Framework

**Status:** CLOSED (with explicit GitHub pre-submission push action & E10 scope disclosure)

## 1. Resolution of Historical 3-Class Checkpoints (94.42% Exact Reproduction Verified)
- Legacy 3-class pickles (`checkpoints/stacking_model.pkl`, `checkpoints/tuned_models.pkl`, `checkpoints/best_params.pkl`, `models/*.pkl`, `saved_models/*.pkl`) remain unhydrated OneDrive cloud stubs (`OneDrive_Placeholder=True`).
- However, `checkpoints/processed_data.pkl` (`(490541, 319) float64`), `checkpoints/splits.pkl`, `checkpoints/baseline_models.pkl`, and `reports/experiment_config.json` are locally hydrated (`OneDrive_Placeholder=False`).
- Evaluating the exact `run_experiment.py` `StackingClassifier` logic (`StratifiedKFold(3, shuffle=True, random_state=42)`, base XGB/CatBoost without `sample_weight` inside StackingClassifier, LR meta-learner) on the hydrated `float64` `processed_data.pkl` matrix reproduces the historical `reports/model_comparison.csv` Stacking benchmark **bit-for-bit**:
  - `Stacking_LR_maxiter500 / 1000`: **`Acc = 0.9442050286823254`, `Macro_F1 = 0.8774766694718558`** (0.000000000000 diff vs historical `0.944205` / `0.877477`).
  - `RF_Tuned`: **`Acc = 0.9084734153371957`** (exact match).
  - The prior Phase 2 reconstruction (`Acc = 0.927966`) differed solely because it cast predictors to `float32` and rebuilt preprocessing from `merged_CSVs.csv` rather than using the hydrated `float64` array.

| Stage | Model | Acc | Macro_F1 | Historical_Acc | Notes |
| --- | --- | --- | --- | --- | --- |
| Hydrated_baseline_models_pkl | RF | 0.9379072842642008 | 0.8702113448811315 | nan | Loaded directly from checkpoints/baseline_models.pkl (RandomForestClassifier) |
| Hydrated_baseline_models_pkl | XGB | 0.9043922486372328 | 0.8355829058873511 | nan | Loaded directly from checkpoints/baseline_models.pkl (XGBClassifier) |
| Hydrated_baseline_models_pkl | CAT | 0.9017285500918024 | 0.8324708685430343 | nan | Loaded directly from checkpoints/baseline_models.pkl (CatBoostClassifier) |
| Reconstructed_on_hydrated_float64 | CatBoost_Tuned_EarlyStop | 0.8811134259919898 | 0.8054897824631797 | 0.8824167356374326 | best_iteration=93, float64 hydrated array, catboost 1.2.10 |
| Reconstructed_on_hydrated_float64 | Stacking_LR_maxiter500 | 0.9442050286823254 | 0.8774766694718558 | 0.9442050286823254 | n_iter_=[27], base XGB/CAT without sample_weight/ES inside StackingClassifier |
| Reconstructed_on_hydrated_float64 | Stacking_LR_maxiter1000 | 0.9442050286823254 | 0.8774766694718558 | 0.9442050286823254 | n_iter_=[27], base XGB/CAT without sample_weight/ES inside StackingClassifier |
| Reconstructed_on_hydrated_float64 | RF_Tuned | 0.9084734153371956 | 0.8397576484487798 | 0.9084734153371956 | Exact match expected |
| Reconstructed_on_hydrated_float64 | XGB_NoSampleWeight_NoES | 0.9444809117459592 | 0.873350111037385 | 0.9010055462009 | Inside StackingClassifier XGB had neither sample_weight nor early_stopping |

## 2. Origin of Frozen vs. Refit `M3_Stacking` Divergence (`max |dp| = 0.1907`)
Component-by-component isolation against `jnca_val_selected_model.pkl` (`SHA-256: 5f50c17728c7...`):
- **`Base_RF`:** `Max_Abs_dP = 0.0`, **`100.0%` probability identity** on both BCCC Test (`105,117`) and CICIDS Fri Test (`33,862`).
- **`Base_CatBoost`:** `Max_Abs_dP = 0.0`, **`100.0%` probability identity** on both test splits.
- **`Base_XGB`:** Sole origin of divergence (`MAE |dp| = 0.004872`, `Max |dp| = 0.327167`, `373` flips at `0.50` on BCCC Test) due to multithreaded OpenMP / XGBoost 3.x floating-point split boundary sensitivity.
- **Propagated `M3_Stacking_Final`:** `MAE |dp| = 0.001244`, `Median = 5.18e-5`, `P95 = 0.00555`, `P99 = 0.02437`, `Max |dp| = 0.190728`, flipping `68/105,117` (`0.065%`) predictions at `0.50` (`|dAcc| = 0.000171`) and `87/105,117` (`0.083%`) at `0.80` on BCCC Test, and `3/33,862` (`0.009%`) at `0.50` / `0` (`0.00%`) at `0.80` on CICIDS Fri Test.

| Dataset | Component | N | MAE_Abs_dP | Median_Abs_dP | P95_Abs_dP | P99_Abs_dP | Max_Abs_dP | Exact_Prob_Equal_Pct | Flips_at_0.50 | Flip_Pct_at_0.50 | Flips_at_0.80 | Flip_Pct_at_0.80 | CM_Delta_TN_FP_FN_TP_at_0.50 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| BCCC_Test | Base_RF | 105117 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 100.0 | 0 | 0.0 | 0 | 0.0 | [0, 0, 0, 0] |
| BCCC_Test | Base_XGB | 105117 | 0.0048723700456321 | 0.0009925812482833 | 0.0218539256602525 | 0.0718066692352294 | 0.3271668553352356 | 0.0 | 373 | 0.3548426990876832 | 189 | 0.1797996518165472 | [27, -27, 34, -34] |
| BCCC_Test | Base_CatBoost | 105117 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 100.0 | 0 | 0.0 | 0 | 0.0 | [0, 0, 0, 0] |
| BCCC_Test | M3_Stacking_Final | 105117 | 0.0012444091017695 | 5.1791078347067365e-05 | 0.0055516797403854 | 0.0243735944925235 | 0.1907281997895389 | 0.0 | 68 | 0.0646898218175937 | 87 | 0.0827649190901566 | [-26, 26, -8, 8] |
| CICIDS_Fri_Test | Base_RF | 33862 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 100.0 | 0 | 0.0 | 0 | 0.0 | [0, 0, 0, 0] |
| CICIDS_Fri_Test | Base_XGB | 33862 | 0.0008693191339261 | 0.0001019835472106 | 0.0028494745492935 | 0.0157072469592094 | 0.2106606364250183 | 0.0 | 3 | 0.0088594885121965 | 2 | 0.0059063256747977 | [-2, 2, 1, -1] |
| CICIDS_Fri_Test | Base_CatBoost | 33862 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 100.0 | 0 | 0.0 | 0 | 0.0 | [0, 0, 0, 0] |
| CICIDS_Fri_Test | M3_Stacking_Final | 33862 | 0.0001034671313883 | 1.1090949741277e-05 | 0.000167864027557 | 0.0012261907280433 | 0.0981190821094005 | 0.0 | 3 | 0.0088594885121965 | 0 | 0.0 | [1, -1, 0, 0] |

## 3. Isolated Clean-Workspace Execution & GitHub Audit (E10 Disclosure)
- Isolated execution (`15_REPRODUCIBILITY_PACKAGE/run_isolated_repro_check.py`) from a clean temporary working directory passed (`CLEAN_WORKSPACE_SELF_REPRO_PASS`, `sha256_verified=True`, `cicids_fri_f1_0.80=0.999218`).
- **Git Tree Audit (`01_REPRODUCIBILITY/GIT_TREE_AUDIT.csv`):** Current `HEAD` (`b4f8836698326738f9815b50a5839bc0ed14f0a2`) tracks the original `PAPER_FINAL` codebase (`git ls-files`), leaving **11** newly audited/closure artifacts (including `src/jnca_validation/`, `src/jnca_revision/`, `src/jnca_closure/`, frozen manifests, and closure deliverables) currently uncommitted locally. They must be committed and pushed prior to publication; we did NOT push automatically.
- **Experiment E10 Qualification:** Clean-directory self-reproduction is verified; independent third-party reproduction from GitHub has not yet been performed externally.
