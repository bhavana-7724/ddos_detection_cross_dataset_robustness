# Complete Reproducibility Package Instructions

## 1. Author-Verified Environment
- Python: `3.11.9`
- OS / CPU / RAM: `Windows-10-10.0.26300-SP0`, 8 logical cores, 15.77 GB RAM (CPU-only execution)
- Base Git Commit Audited: `b4f8836698326738f9815b50a5839bc0ed14f0a2` (Note: `src/jnca_validation/`, `src/jnca_revision/`, `src/jnca_closure/`, configs, and frozen manifests are currently uncommitted working-tree additions that must be committed and pushed to `origin` prior to publication.)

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
