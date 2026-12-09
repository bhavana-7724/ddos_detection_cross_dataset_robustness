# Reproducible Execution Guide — `JNCA_REVISION`

## 1. Environment Setup
Tested on Python `3.11.9` (`Windows-10-10.0.26300-SP0`, 8 logical cores, 16.93 GB RAM):
```bash
pip install -r requirements.txt
```
Required core dependencies verified in environment: `numpy`, `pandas`, `scipy`, `scikit-learn`, `xgboost`, `catboost`, `lightgbm`, `optuna`, `matplotlib`, `seaborn`, `joblib`, `pytest`, `psutil`.

## 2. Dataset Staging
Place official datasets matching exact verified SHA-256 checksums documented in `reports/JNCA_REVISION/00_audit/DATASET_PROVENANCE_AUDIT.csv`:
- `merged_CSVs.csv` (BCCC-cPacket-Cloud-DDoS-2024, `700,774` valid rows after dropping 2 duplicate header lines)
- `data/cicids2017/MachineLearningCVE/*.csv` (all 8 CSVs, `2,830,743` total rows)
- `GeneratedLabelledFlows.zip` (for CICIDS2017 Friday IP-pair & timestamp audit, `225,745` rows)
- `data/cicddos2019/{Portmap,UDPLag}.csv` (`916,859` rows external 2-file subset)

## 3. Clean-Checkout Verification & Reproduction Commands
Run automated tests and artifact verification without retraining:
```bash
python -u -m src.jnca_revision.reproduce_revision --verify-only
```
Run full end-to-end execution across Phases 0–13 + test suite:
```bash
python -u -m src.jnca_revision.reproduce_revision --full
```
Compile the revised Elsevier JNCA LaTeX manuscript:
```bash
tectonic reports/JNCA_REVISION/11_manuscript/JNCA_Revised_Manuscript.tex
```
