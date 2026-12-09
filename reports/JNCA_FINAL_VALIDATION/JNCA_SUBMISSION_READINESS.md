# JNCA Submission Readiness & Scientific Acceptance Audit

Audit evaluated strictly against the **15 Final Scientific Acceptance Criteria** required for *Journal of Network and Computer Applications* (Elsevier) submission:

| # | Acceptance Criterion | Status | Evidence Artifact |
|---:|---|:---:|---|
| 1 | All reported metrics traceable to specific checkpoint, split & threshold | **PASS** | [`manifests/00_EXISTING_EXPERIMENT_MANIFEST.json`](manifests/00_EXISTING_EXPERIMENT_MANIFEST.json), [`metrics/07_METRIC_VERIFICATION.csv`](metrics/07_METRIC_VERIFICATION.csv) |
| 2 | Train/test duplicate and session/group overlap quantitatively measured | **PASS** | [`metrics/01_DUPLICATE_OVERLAP.csv`](metrics/01_DUPLICATE_OVERLAP.csv), [`metrics/01_GROUP_OVERLAP.csv`](metrics/01_GROUP_OVERLAP.csv) |
| 3 | Complete model-selection provenance history documented (incl. exploratory test exposure) | **PASS** | [`metrics/02_MODEL_PROVENANCE.csv`](metrics/02_MODEL_PROVENANCE.csv), [`02_MODEL_SELECTION_AUDIT.md`](02_MODEL_SELECTION_AUDIT.md) |
| 4 | Corrected validation-only model selection protocol executed & frozen | **PASS** | [`manifests/02_FINAL_MODEL_CONFIG.json`](manifests/02_FINAL_MODEL_CONFIG.json), [`metrics/02_MODEL_COMPARISON.csv`](metrics/02_MODEL_COMPARISON.csv) |
| 5 | Source-only (`G1`, `G2`) and mixed-domain (`M2–M4`) experiments strictly separated | **PASS** | [`tables/TABLE_05_ZERO_SHOT_TRANSFER.tex`](tables/TABLE_05_ZERO_SHOT_TRANSFER.tex), [`tables/TABLE_06_MIXED_DOMAIN_PERFORMANCE.tex`](tables/TABLE_06_MIXED_DOMAIN_PERFORMANCE.tex) |
| 6 | Broad intrusion (`T1`) and DDoS-specific / per-family labels separately evaluated | **PASS** | [`metrics/04_ATTACK_FAMILY_FAILURE.csv`](metrics/04_ATTACK_FAMILY_FAILURE.csv), [`metrics/03_ATTACK_FAMILY_RESULTS.csv`](metrics/03_ATTACK_FAMILY_RESULTS.csv) |
| 7 | 0.27% attack recall failure quantitatively diagnosed across base learners, stacking & PSI | **PASS** | [`04_ZERO_SHOT_FAILURE_ANALYSIS.md`](04_ZERO_SHOT_FAILURE_ANALYSIS.md), [`metrics/04_FEATURE_SHIFT.csv`](metrics/04_FEATURE_SHIFT.csv) |
| 8 | Controlled one-factor feature ablation (`A0–A6`, fixed classifier & 3 seeds) completed | **PASS** | [`metrics/05_CONTROLLED_ABLATION.csv`](metrics/05_CONTROLLED_ABLATION.csv), [`05_ABLATION_DISCUSSION.md`](05_ABLATION_DISCUSSION.md) |
| 9 | Original post-feature noise vs. physically consistent type-aware robustness compared | **PASS** | [`metrics/06_ROBUSTNESS_ORIGINAL.csv`](metrics/06_ROBUSTNESS_ORIGINAL.csv), [`metrics/06_ROBUSTNESS_TYPE_AWARE.csv`](metrics/06_ROBUSTNESS_TYPE_AWARE.csv) |
| 10 | Multi-seed stability, prior shift & host-pair cluster CIs vs. IID CIs reported | **PASS** | [`metrics/06_SEED_STABILITY.csv`](metrics/06_SEED_STABILITY.csv), [`metrics/06_CONFIDENCE_INTERVALS.csv`](metrics/06_CONFIDENCE_INTERVALS.csv), [`metrics/06_PRIOR_SHIFT.csv`](metrics/06_PRIOR_SHIFT.csv) |
| 11 | Independent third-dataset test completed on `CIC-DDoS2019` (`Portmap` + `UDPLag`, $N=916,859$) | **PASS** | [`03_THIRD_DATASET_COMPATIBILITY.md`](03_THIRD_DATASET_COMPATIBILITY.md), [`metrics/03_UNSEEN_DOMAIN_RESULTS.csv`](metrics/03_UNSEEN_DOMAIN_RESULTS.csv) |
| 12 | All 21 figures (PNG/PDF/SVG) and 12 `booktabs` tables generated from verified outputs & raw curves | **PASS** | [`figures/`](figures/), [`tables/`](tables/), [`paper_ready/`](paper_ready/) |
| 13 | Reproducibility suite (`scripts/reproduce_jnca_results.py`, `REPRODUCIBILITY.md`) provided | **PASS** | [`../../REPRODUCIBILITY.md`](../../REPRODUCIBILITY.md), [`../../data/README.md`](../../data/README.md) |
| 14 | Negative results, domain limitations, and non-universal robustness accurately disclosed | **PASS** | [`paper_ready/REVISED_THREATS_TO_VALIDITY.tex`](paper_ready/REVISED_THREATS_TO_VALIDITY.tex) |
| 15 | 104 / 104 automated verification checks pass with zero fabricated metrics | **PASS** | [`07_VERIFICATION_REPORT.md`](07_VERIFICATION_REPORT.md) (**104/104 PASS, Exit Code 0**) |

**Verdict:** **READY FOR JNCA MANUSCRIPT REVISION & SUBMISSION.**
