# Reproducibility Guide

**Title:** *Beyond Random Splits: An Empirical Study of Cross-Dataset Generalisation and Robustness in Machine Learning-Based DDoS Detection*  
**Release:** `v2.0.0-jnca` | **Target Venue:** *Journal of Network and Computer Applications* (Elsevier) — *Prepared for submission*

See also the extended reproducibility documentation in [`docs/REPRODUCIBILITY.md`](docs/REPRODUCIBILITY.md) and paper-to-code mapping in [`docs/PAPER_ARTIFACT_MAPPING.md`](docs/PAPER_ARTIFACT_MAPPING.md).

---

## 1. Environment Setup

Verified authoring environment (`results/reproducibility/ENVIRONMENT_AND_PROVENANCE_AUDIT.json`): Python `3.11.9`, Windows 10 (8 logical CPU cores, 15.77 GB RAM).

```bash
pip install -r requirements.txt
pip install -r requirements-dev.txt  # optional: pytest, PyMuPDF, python-docx
```

> **Cross-Platform Determinism Note:** `RandomForest` and `CatBoost` match bit-for-bit (`max |dp| = 0.0`), whereas `XGBoost` exhibits minor OpenMP floating-point summation variance across software/hardware stacks (`M3` `max |dp| = 0.1907`, `68/105,117` flips at `0.50`, `|dAcc| = 0.000171`).

---

## 2. Level 1 — Lightweight Public Verification (Zero Datasets Required)

```bash
python scripts/prepare_datasets.py --print-config
python -m pytest -v tests/test_release_reproducibility.py tests/test_jnca_revision.py -k "not frozen_artifacts_integrity"
```

---

## 3. Level 2 — Local Artifact & Stored-Prediction Verification

Requires locally retained prediction arrays and frozen M3 checkpoint under `reports/JNCA_FINAL_VALIDATION/`:
```bash
python scripts/reproduce_jnca_results.py --verify-only   # 104 / 104 mathematical checks
python -m pytest -v tests/test_jnca_closure.py tests/test_jnca_revision.py tests/test_end_to_end_outputs.py
```

---

## 4. Level 3 — Full Experimental Reproduction (Requires Downloaded Datasets)

1. Stage datasets per [`data/README.md`](data/README.md) and configure paths in `.env` (see `.env.example`). Verify integrity:
   ```bash
   python scripts/prepare_datasets.py --check --verify-hashes
   ```
2. Run historical, validation, revision, and closure pipelines:
   ```bash
   python run_experiment.py
   python -m src.cross_dataset.run_experiment_common_features
   python -m src.cross_dataset.evaluate_cross_dataset
   python scripts/reproduce_jnca_results.py --full
   python -m src.jnca_revision.reproduce_revision
   python -u -m src.jnca_closure.run_timing_and_robustness_suite
   ```
3. **Independent Third-Party Reproduction (Experiment E10):** Local clean-directory self-reproduction passes (`104/104` artifact checks, `33/33` closure/revision tests); independent external reproduction from the public repository awaits external execution after release.
