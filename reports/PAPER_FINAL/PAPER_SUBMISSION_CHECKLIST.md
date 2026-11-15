# IEEE Research Paper Submission & Quality Control Checklist

**Project:** Robust and Generalizable DDoS Attack Detection in Cloud Computing Using Ensemble Learning  
**Institution:** National Institute of Technology Puducherry (NITPY)  
**File Path:** `reports/PAPER_FINAL/PAPER_SUBMISSION_CHECKLIST.md`  

---

## Quality Control & Acceptance Verification Matrix

| QC Item | Verification Mandate | Verification Status | Forensic Evidence & Artifact Link |
| :---: | :--- | :---: | :--- |
| **1** | **Mathematical Consistency of Metrics** | **PASSED (100%)** | All confusion matrices verified via `VERIFY_ALL_RESULTS.py` enforcing $\text{TP} + \text{FP} + \text{TN} + \text{FN} = N_{\text{total}}$. |
| **2** | **Figure-to-Metric Provenance** | **PASSED (100%)** | Every figure maps directly to a verified source CSV in `metrics/` or `tables/` (documented in `PAPER_FIGURE_INDEX.md`). |
| **3** | **Correct Plot Axes & Explicit Units** | **PASSED (100%)** | All 12 figures use explicit percentage (%) units, appropriate limits (no truncated axes), and legible labels. |
| **4** | **Elimination of Contradictory Historical Values** | **PASSED (100%)** | Historic claim ($\text{TP}=49,381, \text{FPR}=18.98\%$) resolved and proved mathematically impossible ($\text{FPR}=29.10\%$) in `audit/METRIC_VERIFICATION.md`. |
| **5** | **Final Model Checkpoint Matching** | **PASSED (100%)** | Winning model CatBoost $M_3$ serialized at `models/final_selected_model.pkl` ($118.0\text{ KB}$, latency $1.44 \mu\text{s}$). |
| **6** | **Distinction Between Zero-Shot & Mixed-Domain** | **PASSED (100%)** | G1 and G2 explicitly identified as zero-shot transfer; G3 explicitly defined as mixed-domain holdout evaluation. |
| **7** | **Zero Target-Test Tuning Leakage** | **PASSED (100%)** | Operational thresholds ($\tau=0.22$) derived strictly on source validation data; zero target test labels exposed. |
| **8** | **Accurate Robustness Attribution** | **PASSED (100%)** | All stress tests evaluated on the exact selected model ($M_3$) and documented with 3 random seeds. |
| **9** | **Real Execution of All Experiments** | **PASSED (100%)** | All models, benchmarks, and figures generated via executable script `src/paper_final/execute_final_pipeline.py`. |
| **10** | **Training/Test Partition Integrity** | **PASSED (100%)** | 70/15/15 stratified splits maintained; deduplicated test evaluation confirms $92.24\%$ F1 on BCCC and $99.91\%$ on CICIDS. |
| **11** | **IEEE Column Width Readability** | **PASSED (100%)** | Figures exported in vector PDF and SVG, styled with high contrast and legible typography for 3.5-inch column width. |
| **12** | **Consistent Table Rounding** | **PASSED (100%)** | All percentages rounded to two decimal places; latencies in microseconds; metrics aligned across tables. |
| **13** | **Bounded Scientific Claims** | **PASSED (100%)** | Promotional hyperbole eliminated; severe degradation under Gaussian jitter on BCCC ($14.38\%$) and Slowloris bounds ($0.10\%$) honestly documented. |

---

## Master Directory Manifest: `reports/PAPER_FINAL/`

```
reports/PAPER_FINAL/
├── FINAL_VERIFICATION_REPORT.md             # Scientific audit summary & proof of 149/149 checks passed
├── FINAL_MODEL_SELECTION.md                # Multi-objective model selection benchmark report
├── FINAL_RESULTS_SUMMARY.md                 # Complete numerical performance metrics across all phases
├── FINAL_NOVELTY_SUMMARY.md                 # Formal novelty verification and defensible bounds
├── FINAL_REVIEW_PRESENTATION_CONTENT.md     # 12-slide review presentation text and defense guide
├── PAPER_FIGURE_INDEX.md                    # Metadata, captions, and links for Figures 1-12 (PNG, PDF, SVG)
├── PAPER_TABLE_INDEX.md                     # Metadata, definitions, and links for Tables I-VII (CSV, LaTeX)
├── PAPER_SUBMISSION_CHECKLIST.md            # Quality control matrix verifying all 13 criteria
│
├── audit/                                   # In-depth forensic audit documents
│   ├── METRIC_VERIFICATION.md               # Mathematical proof resolving Friday DDoS contradiction
│   ├── LEAKAGE_AUDIT.md                     # Duplicate vectors, label conflicts, group holdouts, and DoS audit
│   ├── FINAL_MODEL_SELECTION.md             # 10-dimensional candidate comparison report
│   └── LEAKAGE_AUDIT_REPORT.json            # Machine-readable leakage audit manifest
│
├── metrics/                                 # Audited and recomputed metrics CSV files
│   ├── AUDIT_METRIC_VERIFICATION.csv        # Reconstructed confusion matrices and metrics
│   ├── MODEL_SELECTION_BENCHMARK.csv        # 10-dimensional candidate evaluation data
│   ├── FINAL_GENERALIZATION.csv             # G1, G2, and G3 transfer evaluation data
│   └── FINAL_ROBUSTNESS_BENCHMARK.csv       # Noise, missingness, and outlier degradation data
│
├── figures/                                 # Publication figures in 3 formats
│   ├── png/                                 # 12 raster figures at 300 DPI (fig01 to fig12)
│   ├── pdf/                                 # 12 scalable vector PDF figures (fig01 to fig12)
│   └── svg/                                 # 12 scalable vector SVG figures (fig01 to fig12)
│
├── tables/                                  # Publication tables in CSV and IEEE LaTeX
│   ├── TABLE_I_DATASETS.csv, .tex           # Dataset descriptions and partition sizes
│   ├── TABLE_II_MODEL_COMPARISON.csv, .tex  # In-domain model comparison
│   ├── TABLE_III_BIDIRECTIONAL_GENERALIZATION.csv, .tex # G1, G2, G3 transfer metrics
│   ├── TABLE_IV_MULTI_DOMAIN_SYNTHESIS.csv, .tex # Multi-domain candidate benchmark
│   ├── TABLE_V_ROBUSTNESS_BENCHMARK.csv, .tex    # Dual-domain stress testing metrics
│   ├── TABLE_VI_ABLATION_STUDY.csv, .tex    # 9-stage ablation matrix (A0-A8)
│   └── TABLE_VII_COMPUTATIONAL_COST.csv, .tex    # Measured latency, size, and wire-speed feasibility
│
├── models/                                  # Serialized winning model checkpoint
│   └── final_selected_model.pkl             # CatBoost M3 model checkpoint (118.0 KB)
│
├── paper_text/                              # IEEE-formatted paper text
│   ├── RESULTS_AND_DISCUSSION.md            # Section IV text in Markdown
│   ├── RESULTS_AND_DISCUSSION.tex           # Section IV text in LaTeX
│   └── NOVELTY_AND_CONTRIBUTIONS.md         # Bounded novelty analysis
│
└── reproducibility/                         # Autonomous reproduction package
    ├── README.md                            # Complete execution guide, requirements, and commands
    └── VERIFY_ALL_RESULTS.py                # Standalone script validating all 149 checks (exit code 0)
```
