# JNCA Final Validation Suite

**Manuscript Title:** *When DDoS Detectors Fail to Transfer: Flow Harmonization, Ensemble Learning, and Robustness Across Network Datasets*  
**Target Journal:** Journal of Network and Computer Applications (Elsevier)  
**Verification Status:** **104 / 104 Checks Passed (`07_VERIFICATION_REPORT.md`)**

---

## Directory Index

- [`00_EXPERIMENT_INVENTORY.md`](00_EXPERIMENT_INVENTORY.md) — Provenance audit of all historical baselines, scripts, and `.pkl` checkpoint hashes.
- [`01_LEAKAGE_AUDIT.md`](01_LEAKAGE_AUDIT.md) — Exact 64-bit duplicate overlap, IP-pair/session correlation, and A/B/C/D split-protocol comparison.
- [`02_MODEL_SELECTION_AUDIT.md`](02_MODEL_SELECTION_AUDIT.md) — Reconciliation of exploratory test-exposed selection vs. strict validation-only multi-objective ranking.
- [`03_THIRD_DATASET_COMPATIBILITY.md`](03_THIRD_DATASET_COMPATIBILITY.md) — Independent unseen third-dataset zero-shot evaluation on `CIC-DDoS2019` (`03-11`: `Portmap.csv` + `UDPLag.csv`, 916,859 flows).
- [`04_ZERO_SHOT_FAILURE_ANALYSIS.md`](04_ZERO_SHOT_FAILURE_ANALYSIS.md) — Root-cause diagnosis of the 0.2719% attack recall failure across all 2,830,743 `CICIDS2017` flows.
- [`05_ABLATION_DISCUSSION.md`](05_ABLATION_DISCUSSION.md) — Controlled one-factor feature ablation (`A0–A6` across 3 seeds).
- [`06_ROBUSTNESS_REPORT.md`](06_ROBUSTNESS_REPORT.md) — Original post-feature Gaussian noise vs. type-aware physical primitive jitter, group missingness, Bayes prior shift, and host-pair cluster CIs.
- [`07_VERIFICATION_REPORT.md`](07_VERIFICATION_REPORT.md) — Standalone 104-check raw-prediction and mathematical identity audit.
- [`FINAL_JNCA_RESEARCH_REPORT.md`](FINAL_JNCA_RESEARCH_REPORT.md) — Integrated scientific synthesis for reviewers and co-authors.
- [`JNCA_SUBMISSION_READINESS.md`](JNCA_SUBMISSION_READINESS.md) — 15-point journal acceptance audit and disclosure checklist.
- [`metrics/`](metrics/) — 18 raw experimental CSV outputs.
- [`manifests/`](manifests/) — Frozen configurations, split manifests, and artifact SHA-256 hashes.
- [`figures/`](figures/) — 21 publication figures (`fig01`–`fig21`) in 300 DPI PNG, vector PDF, and vector SVG.
- [`tables/`](tables/) — 12 clean `booktabs` LaTeX tables (`TABLE_01`–`TABLE_12`) with matching CSVs.
- [`paper_ready/`](paper_ready/) — Revised LaTeX manuscript sections (`REVISED_*.tex`), captions, tables, and PDFs.
- [`predictions/`](predictions/) — Compressed `.npz` test label and probability tensors for independent verification.
