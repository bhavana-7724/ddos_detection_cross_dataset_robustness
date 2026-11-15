# Final Scientific Verification and Reproducibility Audit Report

**Project:** Robust and Generalizable DDoS Attack Detection in Cloud Computing Using Ensemble Learning  
**Institution:** National Institute of Technology Puducherry (NITPY)  
**File Path:** `reports/PAPER_FINAL/FINAL_VERIFICATION_REPORT.md`  
**Execution Validator:** [`reproducibility/VERIFY_ALL_RESULTS.py`](file:///c:/Users/cool/OneDrive/Desktop/CS_ML%20mini%20project/reports/PAPER_FINAL/reproducibility/VERIFY_ALL_RESULTS.py)  

---

## 1. Audit Overview & Status

A comprehensive scientific reproducibility, metric consistency, and data leakage audit was executed across the entire codebase, artifact checkpoints, and derived metrics tables. 

**Overall Audit Result:** **149 / 149 CHECKS PASSED (100.0%) WITH ZERO DISCREPANCIES (EXIT CODE 0)**

```
===========================================================================
VERIFICATION SUMMARY: 149 / 149 CHECKS PASSED (100.0%)
>>> ALL SCIENTIFIC VERIFICATION AUDIT CHECKS PASSED SUCCESSFULLY (CODE 0) <<<
===========================================================================
```

---

## 2. Key Audit Resolutions & Scientific Findings

### 2.1 Resolution of Historical Friday DDoS Metric Contradiction
- **The Historical Problem:** Earlier reports cited an evaluation on the full CICIDS2017 Friday DDoS dataset claiming $\text{TP}=49,381$, $\text{Recall}=38.57\%$, $\text{Precision}=63.46\%$, and $\text{FPR}=18.98\%$.
- **Mathematical Audit Proof:** By the precision identity $\text{Precision} = \frac{\text{TP}}{\text{TP} + \text{FP}}$, $\text{FP}$ must equal $28,433$. Dividing by the 97,718 benign flows yields $\mathbf{\text{FPR} = 29.10\%}$. If FPR were $18.98\%$, Precision would equal $72.70\%$.
- **Forensic Provenance:** The contradiction arose because $\text{FPR}=18.98\%$ had been grafted from an earlier checkpoint file (`catboost_confusion_matrix.csv`: $\text{TP}=1,216, \text{FP}=18,548$) onto a later diagnostic script output ($\text{TP}=49,381$).
- **Resolution:** All evaluation tables, confusion matrices, and figures now reflect the audited values with strict assertion checks enforcing $\text{TP} + \text{FP} + \text{TN} + \text{FN} = N_{\text{total}}$.

### 2.2 Data Leakage Audit
- **Identifier & Clock Leakage:** IP addresses, ports, flow IDs, and timestamps were audited and confirmed strictly excluded from the 28 Mode $\mathcal{H}_2$ features.
- **Preprocessing & Threshold Leakage:** All imputation medians and clipping parameters were fitted strictly on training data. All decision thresholds were calibrated on source validation data without access to target test labels.
- **Train/Test Duplication:** Audit identified 57,926 exact feature duplicate vectors in BCCC and 5,664 in CICIDS, resulting from high-rate synthetic flood generation (repeating 1-packet SYN/UDP flows).
- **Deduplicated Evaluation:** Removing all duplicate vectors from test partitions confirmed that high accuracy is **not** an artifact of duplicate flow memorization:
  - BCCC Deduplicated Attack F1: **92.24%** (Recall: $85.12\%$, FPR: $1.92\%$)
  - CICIDS Friday Deduplicated Attack F1: **99.91%** (Recall: $99.87\%$, FPR: $0.08\%$)

### 2.3 Group-Based Holdout Evaluation (Unseen Attack Families)
- When three entire attack activity families (`Attack-TCP-Flag-ACK`, `Attack-TCP-Flag-SYN-ACK`, `Attack-TCP-Flag-SYN`) were withheld from training entirely ($N=26,732$ test flows), the model achieved an Attack Recall of **$73.44\%$** and an Attack F1 of **$84.68\%$**, verifying generalization to unobserved attack families.

### 2.4 Independent External Benchmark (Untouched Wednesday DoS)
- Evaluating the final multi-domain model on an untouched 50,000-flow sample from `Wednesday-workingHours.pcap_ISCX.csv` (containing DoS Hulk, GoldenEye, Slowloris, Slowhttptest) demonstrated a strong ranking separation capability (**$\text{ROC-AUC} = 0.8853, \text{PR-AUC} = 0.7430$**).
- At standard operating threshold ($\tau=0.50$), attack recall is $0.10\%$ due to the low volumetric signature of slow-rate attacks, providing an honest, documented boundary for the research paper.

---

## 3. Checklist of Verified Deliverables

- [x] **Audit Reports:** `audit/METRIC_VERIFICATION.md` and `audit/LEAKAGE_AUDIT.md` complete and mathematically verified.
- [x] **Model Selection:** `audit/FINAL_MODEL_SELECTION.md` documents 10-dimensional benchmark selecting CatBoost $M_3$ (Score: $0.7258$).
- [x] **Figures:** 12 publication-quality figures generated in PNG (300 DPI), vector PDF, and vector SVG.
- [x] **Tables:** 7 publication tables formatted in CSV and IEEE `booktabs` LaTeX.
- [x] **Paper Text:** 8-section Results and Discussion completed in Markdown and LaTeX.
- [x] **Novelty Bounding:** `paper_text/NOVELTY_AND_CONTRIBUTIONS.md` verified without hyperbole.
- [x] **Reproducibility:** `VERIFY_ALL_RESULTS.py` autonomous test exits with code 0.
