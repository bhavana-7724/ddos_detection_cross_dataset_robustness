# Model Configurations & Checkpoint Management

Exact verified hyperparameters for every ensemble, baseline, and ablation are defined in [`configs/models/ensembles.yaml`](../configs/models/ensembles.yaml) and [`results/reproducibility/MODEL_CONFIGS_VERIFIED.json`](../results/reproducibility/MODEL_CONFIGS_VERIFIED.json).

## 1. Mixed-Domain `H2` Ensembles (`M3`, `G1`, `G5`, `G7`)
- **Base Learners (`random_state=42`):**
  - **Random Forest:** `n_estimators=100`, `max_depth=15`, `min_samples_split=10`.
  - **XGBoost:** `n_estimators=100`, `max_depth=6`, `learning_rate=0.10`, `subsample=0.8`, `colsample_bytree=0.8`, `eval_metric="logloss"`.
  - **CatBoost:** `iterations=100`, `depth=6`, `learning_rate=0.10`, `l2_leaf_reg=5`.
- **Meta-Learner:** 3-fold out-of-fold (`StratifiedKFold` / `StratifiedGroupKFold` / forward-time expanding) + `LogisticRegression(C=1.0, penalty="l2", solver="lbfgs", max_iter=500)`.
  - **Frozen M3 Meta-Weights (`jnca_val_selected_model.pkl`):** `w_RF = 6.6342`, `w_XGB = 2.4878`, `w_CAT = 0.8423`, `intercept = -3.8959`.
- **G1 Reference Stacking:** Clean refit on the `80,000`-flow `M3` training pool.
- **G5 Jitter-Augmented Stacking:** Concatenates clean `M3` (`80,000`) with one Gaussian jittered copy (`80,000`, `160,000` total, seed `77`) using `epsilon ~ N(0, (0.05 * sigma_BCCC)^2)` (with `sigma_j=1.0` fallback if zero variance), clipped `>= 0.0`, preserving original labels and the identical 3-fold OOF Stacking architecture.
- **G7 Robustness Blend:** `p_G7 = 0.5 * p_G1 + 0.5 * p_G5`.

## 2. Historical 3-Class & 40-Feature Configurations
- **3-Class BCCC (`319` features, Optuna `3` trials per base model):** RF (`n_estimators=84, max_depth=17, min_samples_split=3, balanced`), XGBoost (`n_estimators=98, max_depth=6, lr=0.1522`), CatBoost (`iterations=94, depth=6, lr=0.0970`).
- **40-Feature Common Stacking (`common_stacking.pkl`):** Same base hyperparameters + default 5-fold `StackingClassifier` with LR meta-learner (`C=1.0, max_iter=1000`).

## 3. Checkpoint Policy & Provenance Status

Large binary checkpoints (`*.pkl`, `*.joblib`, `checkpoints/`, `models/`, `saved_models/`) are excluded from GitHub tracking via `.gitignore` to prevent oversized repository objects (previously triggered by a >500 MiB data/checkpoint pack). No unauthorized remote download links are fabricated.

| Artifact | Size (Local) | SHA-256 (Verified Local) | Reproduction Status |
|---|---|---|---|
| Legacy 3-class `checkpoints/stacking_model.pkl`, `models/*.pkl` | Unhydrated cloud stubs | Unavailable | Not downloadable; aggregate `94.42%` / `87.75%` recovered bit-for-bit on hydrated `float64` `processed_data.pkl` via `src/jnca_closure/diag_issue1_repro_forensics.py`. |
| `checkpoints/cross_dataset/common_stacking.pkl` | `~590 KB` (local) | `1ece75fc...` | Audited locally on 2.83M CICIDS2017 flows; regenerate via `src/cross_dataset/run_experiment_common_features.py`. |
| `reports/JNCA_FINAL_VALIDATION/models/jnca_val_selected_model.pkl` | `5.97 MB` (local) | `5f50c17728c71a2ef5b5c8803c6f9040618591848d43d25d9b00d0db71ad0c4a` | Regenerate cleanly via `python -m src.jnca_validation.exp2_model_selection`; note OpenMP XGBoost refit differences across OS/CPU stacks (`max |dp| = 0.1907`, `68/105,117` flips at `0.50`, `|dAcc|=0.000171`). |
