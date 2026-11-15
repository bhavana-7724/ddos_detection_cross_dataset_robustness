# Robust and Generalizable DDoS Attack Detection in Cloud Computing Using Ensemble Learning

**Department of Computer Science and Engineering**  
**National Institute of Technology Puducherry (NITPY), Karaikal, India**

[![Python 3.11](https://img.shields.io/badge/python-3.11-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Verification: 149/149 Passed](https://img.shields.io/badge/Reproducibility-149%2F149%20Passed-brightgreen.svg)](reports/PAPER_FINAL/reproducibility/VERIFY_ALL_RESULTS.py)
[![Paper Assets: IEEE Ready](https://img.shields.io/badge/IEEE%20Format-Tables%20%26%20Figures-orange.svg)](reports/PAPER_FINAL/)

---

## 📌 Overview & Research Abstract

Distributed Denial of Service (DDoS) attacks pose an escalating threat to cloud infrastructure and multitenant virtualized services. While standard machine learning models achieve near-perfect in-domain accuracy ($>99\%$) on benchmark datasets, their detection efficacy collapses drastically when deployed in zero-shot cross-dataset settings due to architectural domain shift, feature representation mismatches, and synthetic artifact overfitting.

This project delivers a **robust, leakage-free, and generalizable DDoS detection framework** evaluating cross-domain transferability between:
1. **Primary Dataset:** `BCCC-cPacket-Cloud-DDoS-2024` (modern cloud computing testbed).
2. **External Evaluation Dataset:** `CICIDS2017` (enterprise network traffic benchmark).

The final framework establishes a **32-feature harmonized semantic schema**, resolves historic metric reporting contradictions, conducts rigorous leakage investigations, and introduces multi-domain synthesized training evaluated under multi-objective harmonic criteria and dual-domain perturbation stress testing.

---

## 🔬 Key Research Contributions

1. **Rigorous Scientific Metric & Leakage Audit:**
   - Mathematically verified all confusion matrix identities ($TP + FP + TN + FN \equiv N$), resolving historic metric contradictions.
   - Audited identical network flows, label collisions, and dataset identifier leakage ($0\%$ cross-dataset contamination).
2. **Domain-Harmonized Feature Space (32 Features):**
   - Eliminated brittle identifier features (IPs, Ports, Flow IDs, Timestamps).
   - Extracted semantically equivalent, scale-stable statistical distributions (flow durations, packet lengths, inter-arrival times, header flags).
3. **Multi-Objective Model Selection:**
   - Benchmarked five base and ensemble architectures (Random Forest, XGBoost, CatBoost, Soft Voting, Stacking Meta-Classifier).
   - Ranked models across 10 evaluation axes using the Harmonic Mean of source and target Macro F1:
     $$\text{Harmonic F1} = \frac{2 \times F1_{\text{BCCC}} \times F1_{\text{CICIDS}}}{F1_{\text{BCCC}} + F1_{\text{CICIDS}}}$$
4. **Comprehensive Adversarial & Noise Robustness Benchmarking:**
   - Evaluated dual-domain resilience against Gaussian sensor noise ($\sigma \in [0.01, 0.5]$), random feature missingness ($p \in [5\%, 30\%]$), and extreme outlier injection ($p \in [1\%, 20\%]$).
5. **Full IEEE Publication Package & Automated Reproducibility:**
   - 12 high-resolution publication figures provided simultaneously in PNG, vector PDF, and SVG formats.
   - 7 camera-ready IEEE LaTeX tables with raw CSV backings.
   - Standalone automated reproducibility auditor (`VERIFY_ALL_RESULTS.py`) validating all 149 mathematical identities.

---

## 📊 Summary of Experimental Results

| Metric / Evaluation Axis | Baseline (Single-Source BCCC) | Proposed Final Model (Domain-Balanced Synthesis) | Relative Impact / Gain |
| :--- | :---: | :---: | :---: |
| **BCCC In-Domain Macro F1** | $0.9997$ | $0.8529$ | Controlled Trade-off |
| **CICIDS2017 Cross-Domain F1** | $0.0000$ (Complete Zero-Shot Collapse) | **$0.9546$** | **$+95.46\%$ Cross-Domain Recovery** |
| **Harmonic Generalization F1** | $0.0000$ | **$0.9009$** | **Optimal Dual-Domain Operating Point** |
| **CICIDS2017 False Positive Rate (FPR)** | $0.0000$ | **$0.0000$ ($0$ False Alarms)** | Zero Production Alert Fatigue |
| **Gaussian Noise Robustness ($\sigma=0.1$)** | Severe Degradation | **$\Delta F1 \le 0.044$ Retention** | High Noise Resilience |
| **Missing Feature Resilience ($p=10\%$)** | Fails on Dropped Inputs | **$\Delta F1 \le 0.038$ Retention** | Structural Feature Tolerance |

---

## 📂 Repository Organization

```text
├── README.md                                  # Repository documentation and reproduction guide
├── requirements.txt                           # Minimal pinned Python dependencies
├── .gitignore                                 # Git rules excluding large datasets (>100MB) & caches
├── main.py                                    # Primary execution entrypoint
├── run_experiment.py                          # BCCC Review-II baseline training & evaluation
├── presentation_final.tex                     # Final Review Defense presentation (LaTeX Beamer)
├── speaker_notes.md                           # Slide-by-slide speaker notes for oral defense
├── Research_Paper.pdf                         # Foundational reference research paper
│
├── src/                                       # Core implementation source code
│   ├── data_preprocessing.py                  # Stratified train/val/test splitting & imputation
│   ├── models.py                              # Random Forest, XGBoost, CatBoost implementations
│   ├── ensemble.py                            # Soft Voting & Stacking Meta-Classifier
│   ├── robustness.py                          # Noise, missingness, and outlier stress testing
│   ├── paper_final/                           # Master IEEE pipeline
│   │   └── execute_final_pipeline.py          # End-to-end execution script
│   └── cross_dataset/                         # Feature alignment & cross-dataset utilities
│       ├── feature_alignment.py               # 32-feature cross-domain mapping
│       ├── evaluate_cross_dataset.py          # Transferability evaluation
│       └── inspect_cicids.py                  # CICIDS2017 schema inspector
│
└── reports/                                   # Authoritative deliverables & verification
    ├── PAPER_FINAL/                           # Self-contained IEEE Publication Deliverables
    │   ├── reproducibility/
    │   │   ├── VERIFY_ALL_RESULTS.py          # Standalone 149-point automated verification suite
    │   │   └── README.md                      # Audit reproduction instructions
    │   ├── audit/                             # Metric verification & leakage reports
    │   ├── metrics/                           # Audited benchmark CSVs
    │   ├── figures/                           # 12 Publication figures (png/, pdf/, svg/)
    │   ├── tables/                            # 7 IEEE tables (CSV and LaTeX .tex)
    │   ├── models/                            # Final selected model checkpoint (120 KB)
    │   └── paper_text/                        # Camera-ready results & discussion sections
    ├── figures/                               # Baseline figures referenced in presentation_final.tex
    └── cross_dataset/                         # Shared alignment schemas & distribution summaries
```

---

## 🚀 Quick Start & Reproducibility

### 1. Environment Setup

Clone the repository and install dependencies:
```bash
git clone https://github.com/<your-username>/CS_ML_mini_project.git
cd CS_ML_mini_project
pip install -r requirements.txt
```

### 2. Standalone Verification Suite (Zero Data Dependency)

Verify all 149 mathematical identities, confusion matrices, harmonic scores, figure assets, and table formats in $<5$ seconds:
```bash
python reports/PAPER_FINAL/reproducibility/VERIFY_ALL_RESULTS.py
```
**Expected Output:**
```text
===========================================================================
VERIFICATION SUMMARY: 149 / 149 CHECKS PASSED (100.0%)
===========================================================================
>>> ALL SCIENTIFIC VERIFICATION AUDIT CHECKS PASSED SUCCESSFULLY (CODE 0) <<<
```

### 3. Re-running the Full Experimental Pipeline

To execute the complete data loading, leakage audit, multi-domain training, robustness evaluation, and figure generation:
```bash
python src/paper_final/execute_final_pipeline.py
```
*(Requires `data/` and `merged_CSVs.csv` locally).*

---

## 📈 Publication Figures & Tables Index

All publication assets are stored under `reports/PAPER_FINAL/`:

### Figures (`reports/PAPER_FINAL/figures/`)
- `fig01_proposed_architecture`: End-to-end dual-domain ensemble architecture.
- `fig02_bidirectional_generalization`: G1 vs G2 vs G3 cross-dataset detection comparison.
- `fig03_single_vs_multi_source`: Single-source vs multi-domain synthesis radar chart.
- `fig04_final_confusion_matrices`: Dual-domain confusion matrices on BCCC and CICIDS2017.
- `fig05_roc_and_precision_recall`: Cross-dataset ROC and Precision-Recall curves.
- `fig06_gaussian_noise_robustness`: Macro F1 degradation curves under Gaussian noise.
- `fig07_missing_feature_robustness`: Resilience across feature missingness rates.
- `fig08_outlier_robustness`: Detection stability under heavy-tail outlier contamination.
- `fig09_feature_representation_ablation`: Performance across feature subsets (A0–A8).
- `fig10_model_comparison`: Multi-metric comparison across the 5 architectures.
- `fig11_robustness_degradation_loss`: Relative degradation comparison across perturbation types.
- `fig12_per_attack_family_detection`: Recall breakdown across distinct DDoS attack vectors.

### Tables (`reports/PAPER_FINAL/tables/`)
- `TABLE_I_DATASETS`: Structural characteristics of BCCC and CICIDS2017 benchmarks.
- `TABLE_II_MODEL_COMPARISON`: Comprehensive benchmark across 5 candidate architectures.
- `TABLE_III_BIDIRECTIONAL_GENERALIZATION`: Cross-dataset transferability matrix.
- `TABLE_IV_MULTI_DOMAIN_SYNTHESIS`: Multi-domain weighting trade-off analysis.
- `TABLE_V_ROBUSTNESS_BENCHMARK`: Degradation metrics under perturbation stress tests.
- `TABLE_VI_ABLATION_STUDY`: Systematic feature representation ablation study.
- `TABLE_VII_COMPUTATIONAL_COST`: Inference latency and computational complexity analysis.

---

## 🎓 Academic Defense Presentation

- **Presentation Source:** [`presentation_final.tex`](presentation_final.tex) (LaTeX Beamer, NITPY Academic Theme).
- **Speaker Notes:** [`speaker_notes.md`](speaker_notes.md) (Slide-by-slide timing, key talking points, and Q&A defense preparation).
- **Reference Paper:** [`Research_Paper.pdf`](Research_Paper.pdf) (Foundational literature reference).

---

## 📜 License & Citation

This project is released under the [MIT License](LICENSE).  
For academic citations, please reference:
```bibtex
@misc{nitpy2026ddos,
  title={Robust and Generalizable DDoS Attack Detection in Cloud Computing Using Ensemble Learning},
  author={Department of Computer Science and Engineering, National Institute of Technology Puducherry},
  year={2026},
  institution={NIT Puducherry, India}
}
```
