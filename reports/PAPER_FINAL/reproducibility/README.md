# Reproducibility Guide & Experimental Manifest

**Project:** Robust and Generalizable DDoS Attack Detection in Cloud Computing Using Ensemble Learning  
**Institution:** National Institute of Technology Puducherry (NITPY)  
**File Path:** `reports/PAPER_FINAL/reproducibility/README.md`  

---

## 1. System Requirements & Environment

### Hardware Requirements
- **Processor:** 8-core x86_64 CPU (Intel Core i7/AMD Ryzen 7 or higher).
- **RAM:** Minimum 16 GB physical RAM.
- **Disk Storage:** Minimum 2.5 GB free disk space.
- **GPU:** Optional (all tree induction models train in $<15\text{ seconds}$ on CPU).

### Software Dependencies
- **Operating System:** Windows 10/11 or Linux (Ubuntu 20.04+).
- **Python Version:** Python 3.10 or 3.11.
- **Core Libraries:**
  - `numpy >= 1.24.0`
  - `pandas >= 2.0.0`
  - `scikit-learn >= 1.3.0`
  - `xgboost >= 2.0.0`
  - `catboost >= 1.2.0`
  - `matplotlib >= 3.7.0`
  - `seaborn >= 0.12.0`
  - `joblib >= 1.3.0`

---

## 2. Directory & Dataset Layout

Ensure datasets reside at the following paths before running the reproduction script:
```
<PROJECT_ROOT>/
├── merged_CSVs.csv                                                    # BCCC-cPacket-Cloud-DDoS-2024
├── data/
│   └── cicids2017/
│       └── MachineLearningCVE/
│           ├── Friday-WorkingHours-Afternoon-DDos.pcap_ISCX.csv      # Primary CICIDS Friday DDoS
│           └── Wednesday-workingHours.pcap_ISCX.csv                  # Untouched External Wednesday DoS
├── src/
│   └── paper_final/
│       └── execute_final_pipeline.py                                 # Master experiment pipeline
└── reports/
    └── PAPER_FINAL/
        ├── reproducibility/
        │   └── VERIFY_ALL_RESULTS.py                                 # Autonomous audit validator
        ├── metrics/                                                  # Recalculated CSV tables
        ├── figures/                                                  # Figures in png/, pdf/, svg/
        ├── tables/                                                   # Tables in csv/, tex/
        └── models/                                                   # Trained CatBoost M3 checkpoint
```

---

## 3. Reproduction & Execution Commands

### Step 1: Execute Full Experimental Pipeline
To re-run all data ingestion, feature harmonization, model training, multi-domain selection, and stress testing:
```bash
python src/paper_final/execute_final_pipeline.py
```
*Expected Runtime:* $\approx 2.5\text{ to }3.5\text{ minutes}$.

### Step 2: Execute Autonomous Metric & Integrity Audit
To independently verify that all 149 arithmetic identities, sample sums, table values, figure outputs, and model checkpoints match the reported values:
```bash
python reports/PAPER_FINAL/reproducibility/VERIFY_ALL_RESULTS.py
```
*Expected Output:*
```
===========================================================================
VERIFICATION SUMMARY: 149 / 149 CHECKS PASSED (100.0%)
===========================================================================
>>> ALL SCIENTIFIC VERIFICATION AUDIT CHECKS PASSED SUCCESSFULLY (CODE 0) <<<
```

---

## 4. Key Experimental Configurations

- **Feature Schema:** Mode $\mathcal{H}_2$ comprising 28 protocol-invariant features (documented in `configs/BIDIRECTIONAL_SCHEMA.json`).
- **Dataset Splitting:** 70/15/15 stratified train/val/test split with `random_state=42`.
- **Training Budget:** Fixed $80,000$ flows per model to preserve statistical parity and eliminate memory exhaustion.
- **Winning Model Configuration:** CatBoost ($M_3$ Domain-Balanced: 20k BCCC Benign, 20k BCCC Attack, 20k CICIDS Benign, 20k CICIDS Attack; `iterations=100, depth=6, learning_rate=0.1, l2_leaf_reg=5`).
- **Operating Decision Threshold:** $\tau = 0.50$ (standard), or $\tau = 0.22$ (source-validation calibrated for $\text{FPR} \le 5\%$).

---

## 5. Documented Limitations & Negative Results

1. **Gaussian Jitter Sensitivity:** While tree models exhibit high tolerance to packet missingness and extreme outliers, continuous Gaussian perturbations on discrete TCP header fields severely degrade Layer-4 flood detection ($14.38\%$ F1 at $\sigma=0.50$).
2. **Low-and-Slow Attack Coverage:** Classifiers trained on high-rate volumetric floods (LOIC / SYN floods) do not detect slow-rate application attacks (Slowloris / Slowhttptest) at standard thresholds ($0.10\%$ recall), despite maintaining a strong risk ranking ($\text{ROC-AUC} = 0.8853$).
