# Reproducibility Guide (Three-Level Verification)

**Manuscript:** *Beyond Random Splits: An Empirical Study of Cross-Dataset Generalisation and Robustness in Machine Learning-Based DDoS Detection*

---

## Environment & Dependencies

Verified authoring environment (`results/reproducibility/ENVIRONMENT_AND_PROVENANCE_AUDIT.json`):
- **OS & CPU:** Windows 10 (8 logical CPU cores, 15.77 GB RAM, CPU execution)
- **Python:** `3.11.9`
- **Pinned Packages (`requirements.txt`):** `numpy==2.4.2`, `pandas==3.0.2`, `scikit-learn==1.8.0`, `xgboost==3.2.0`, `catboost==1.2.10`, `lightgbm==4.7.0`, `optuna==5.0.0`, `scipy==1.17.1`, `shap`, `matplotlib==3.10.8`, `seaborn`, `pyyaml`, `joblib`
- **Dev/Test Packages (`requirements-dev.txt`):** `pytest==9.2.0`, `pymupdf==1.27.1`, `python-docx==1.2.0`

```bash
pip install -r requirements.txt
pip install -r requirements-dev.txt  # optional for test & PDF tooling
```

**Cross-Platform Determinism Note:** `RandomForest` and `CatBoost` reproduce bit-for-bit (`max |dp| = 0.0`) between the frozen M3 checkpoint and fresh refits on the verified environment, whereas `XGBoost` exhibits minor OpenMP floating-point tree-split summation sensitivity (`MAE |dp| = 0.004872`, yielding final M3 `MAE = 0.001244`, `max |dp| = 0.1907`, `68/105,117` boundary flips at `0.50`). Exact bitwise identity cannot be guaranteed across differing OpenMP/OS architectures.

---

## Level 1 — Lightweight Public Verification (Zero Datasets Required)

Works directly on a clean public GitHub clone:
```bash
# 1. Inspect expected datasets & manifest
python scripts/prepare_datasets.py --print-config

# 2. Run CI-safe unit, harmonisation, metric, split, OOF-stacking, and public-results tests
python -m pytest -v tests/test_release_reproducibility.py tests/test_jnca_revision.py -k "not frozen_artifacts_integrity"
```

---

## Level 2 — Local Checkpoint & Stored Prediction Audit

Requires locally generated/retained `.npz` prediction tensors and `jnca_val_selected_model.pkl` under `reports/JNCA_FINAL_VALIDATION/`:
```bash
# 104 / 104 mathematical conservation, ROC/AUC, and SHA-256 checks
python scripts/reproduce_jnca_results.py --verify-only

# Full local test suite (33 closure, revision, and end-to-end checks)
python -m pytest -v tests/test_jnca_closure.py tests/test_jnca_revision.py tests/test_end_to_end_outputs.py
```

---

## Level 3 — Full End-to-End Experimental Reproduction (Requires Datasets)

1. Stage datasets per [`data/README.md`](../data/README.md) and verify hashes:
   ```bash
   python scripts/prepare_datasets.py --check --verify-hashes
   ```
2. Run core historical & `JNCA_FINAL_VALIDATION` suites:
   ```bash
   python run_experiment.py
   python -m src.cross_dataset.run_experiment_common_features
   python -m src.cross_dataset.evaluate_cross_dataset
   python scripts/reproduce_jnca_results.py --full
   ```
3. Run revised & closure modules (`JNCA_REVISION` & `JNCA_FINAL_REVIEWER_CLOSURE`):
   ```bash
   python -m src.jnca_revision.reproduce_revision
   python -u -m src.jnca_closure.diag_issue1_repro_forensics
   python -u -m src.jnca_closure.diag_issue3_40feat_ablation
   python -u -m src.jnca_closure.diag_issue4_6_dependence_and_overflow
   python -u -m src.jnca_closure.run_timing_and_robustness_suite
   python -u -m src.jnca_closure.consolidate_issues_and_registry
   ```

## Independent Reproduction Status (Experiment E10)
- **Local Verification:** Passed (104/104 artifact audit checks + full clean-directory self-reproduction).
- **GitHub Public Code Release:** Staged on release branch `release/jnca-final-research`.
- **Independent Third-Party Reproduction (E10):** **Pending** independent execution from the public repository by an external researcher/reviewer after repository update.
