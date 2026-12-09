# Missing, Inaccessible, and Unhydrated Artifacts Audit

Audit Timestamp (UTC): `2026-12-07T05:56:35.633788+00:00`
Git Commit: `b4f8836698326738f9815b50a5839bc0ed14f0a2` (branch `main`)

## 1. Inaccessible / Cloud-Unhydrated Checkpoints (`OSError: [Errno 22]`)
The following legacy checkpoints exist as Windows OneDrive cloud-only stub files and raise `OSError 22` on local read; they CANNOT be loaded directly:

- `checkpoints/baseline_models.pkl` (`393,664,242` bytes) — `HYDRATED_LARGE_CACHE` (`Skipped full joblib.load (>100 MB cache: 393.66 MB)`)
- `checkpoints/best_params.pkl` (`167` bytes) — `INACCESSIBLE_CLOUD_PLACEHOLDER` (`UNAVAILABLE_ONEDRIVE_CLOUD_PLACEHOLDER`)
- `checkpoints/clean_df.pkl` (`2,776,836,382` bytes) — `HYDRATED_LARGE_CACHE` (`Skipped full joblib.load (>100 MB cache: 2776.84 MB)`)
- `checkpoints/label_encoder.pkl` (`447` bytes) — `INACCESSIBLE_CLOUD_PLACEHOLDER` (`UNAVAILABLE_ONEDRIVE_CLOUD_PLACEHOLDER`)
- `checkpoints/processed_data.pkl` (`1,788,407,591` bytes) — `HYDRATED_LARGE_CACHE` (`Skipped full joblib.load (>100 MB cache: 1788.41 MB)`)
- `checkpoints/splits.pkl` (`2,637,155,515` bytes) — `HYDRATED_LARGE_CACHE` (`Skipped full joblib.load (>100 MB cache: 2637.16 MB)`)
- `checkpoints/stacking_model.pkl` (`59,223,198` bytes) — `INACCESSIBLE_CLOUD_PLACEHOLDER` (`UNAVAILABLE_ONEDRIVE_CLOUD_PLACEHOLDER`)
- `checkpoints/tuned_models.pkl` (`62,065,321` bytes) — `INACCESSIBLE_CLOUD_PLACEHOLDER` (`UNAVAILABLE_ONEDRIVE_CLOUD_PLACEHOLDER`)
- `models/stacking_model.pkl` (`59,223,198` bytes) — `INACCESSIBLE_CLOUD_PLACEHOLDER` (`UNAVAILABLE_ONEDRIVE_CLOUD_PLACEHOLDER`)
- `models/tuned_cat.pkl` (`3,066,126` bytes) — `INACCESSIBLE_CLOUD_PLACEHOLDER` (`UNAVAILABLE_ONEDRIVE_CLOUD_PLACEHOLDER`)
- `models/tuned_rf.pkl` (`57,914,721` bytes) — `INACCESSIBLE_CLOUD_PLACEHOLDER` (`UNAVAILABLE_ONEDRIVE_CLOUD_PLACEHOLDER`)
- `models/tuned_xgb.pkl` (`1,084,710` bytes) — `INACCESSIBLE_CLOUD_PLACEHOLDER` (`UNAVAILABLE_ONEDRIVE_CLOUD_PLACEHOLDER`)
- `saved_models/CatBoost.pkl` (`1,596,923` bytes) — `INACCESSIBLE_CLOUD_PLACEHOLDER` (`UNAVAILABLE_ONEDRIVE_CLOUD_PLACEHOLDER`)
- `saved_models/RandomForest.pkl` (`8,118,385` bytes) — `INACCESSIBLE_CLOUD_PLACEHOLDER` (`UNAVAILABLE_ONEDRIVE_CLOUD_PLACEHOLDER`)
- `saved_models/XGBoost.pkl` (`1,668,590` bytes) — `INACCESSIBLE_CLOUD_PLACEHOLDER` (`UNAVAILABLE_ONEDRIVE_CLOUD_PLACEHOLDER`)

## 2. Historical Configurations and Environments Unavailable
- **Original 3-class BCCC checkpoints (`run_experiment.py`):** Binary `.pkl` files (`checkpoints/stacking_model.pkl`, `models/*.pkl`, `saved_models/*.pkl`) are unhydrated; only Optuna `best_params` (`reports/experiment_config.json`) and aggregate outputs (`reports/model_comparison.csv`, `reports/per_class_metrics.csv`) remain accessible.
- **Original H0 24-feature & F2 28-feature SoftVoting checkpoints (`EXP_HIST_03`, `EXP_HIST_04`):** Removed in prior repo cleanup commit `ec603c4`.
- **Original M0–M4 historical `execution_final_pipeline` full execution environment (exact historical package builds & wall-clock hardware during initial run):** Unavailable prior to this revision.
- **`shap` Python library:** Not installed in current Python 3.11.9 environment; TreeSHAP values can be computed natively via XGBoost (`pred_contribs=True`) / CatBoost (`ShapValues`) or permutation importance where applicable.
- **`0.80` Threshold Original Search Trace:** Retained `reports/JNCA_FINAL_VALIDATION/manifests/02_FINAL_MODEL_CONFIG.json` specifies the selected threshold `0.80` and rule (`Maximize val H-F1 s.t. val mean FPR <= 0.05`), but the granular pre-revision threshold-selection log table was regenerated/audited separately in Phase 8.
