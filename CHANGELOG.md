# Changelog

## [v4.0.0-comnet] — 2027-01-01 (Proposed Release)
### Added & Revised
- **Major Revision Closure (`M1–M9`, `E1–E8`) for *Computer Networks* (Elsevier):** Aligned repository documentation, `README.md`, `CITATION.cff`, and public evidence under `docs/journal_revision/` with the final revised manuscript (*Beyond Random Splits: Generalisation and Robustness in Machine Learning-Based DDoS Detection*, prepared for submission; not yet submitted, accepted, or published).
- **Literature & Citation Closure (`M8`):** Replaced all unfinished placeholders in the comparative literature table, corrected Le et al. (2025) multi-dataset scope (`CIC-DDoS2019` and `BCCC-2024`), and added the official `CSE-CIC-IDS2018` dataset citation.
- **External Validation & Exact vs. Strided AUC Provenance (`M2`, `M3`):** Documented full UTC freeze (`2026-12-12T16:18:10Z`) and execution (`2026-12-12T18:49:09Z`) timestamps, SHA-256 manifest hashes, and exact 100%-population vs. deterministic chunkwise strided ROC-AUC slicing (`< 120,000` rows/pool, no random seed).
- **Robustness & Seed-Level Reconciliation (`M5`, `M6`):** Reconciled the `+10.91 pp` primary 18-condition mean (`79.09% -> 90.00%`) with the `+10.92 pp` paired-seed mean (`78.65% -> 89.57%`) via explicit documentation of single-column vs. all-column outlier-spike injection (`max(5*q99, 10*sigma_tr)`), clarified `{42, 123, 2026}` as test-time corruption-realisation seeds on single trained checkpoints, reported `11/18` (`G1 > G5`) and `13/18` (`RF > G5`) counts, and added descriptive per-capture external recall uncertainty.
- **Feature Harmonisation & Checkpoint Reconciliation (`M7`, `M9`):** Published complete 28-feature H2 formulas, aliases, clipping, Laplace/epsilon smoothing, `fillna(0.0)`, `10^-4 s` duration floor, same-PCAP agreement (`5,713` pairs), 22-file manifest, 14-item checkpoint audit, and 22-artifact SHA-256 inventory in `docs/journal_revision/`.

## [v3.0.0-comnet] — 2026-12-14
### Added
- **Expanded External & Pre-Frozen Confirmation (`PC1`):** Added `src/comnet_revision/` and `src/comnet_final/` pipelines scaling external evaluation to 18 `CIC-DDoS2019` files (`70,427,637` valid flows) and a fourth dataset, `CSE-CIC-IDS2018` (`3,145,724` DoS/DDoS + `1,048,575` BruteForce negative control), under a SHA-256 pre-frozen manifest (`FROZEN_MODEL_MANIFEST.json`) with exact 100%-population ROC-AUC/AP verification (`EXACT_FULL_POPULATION_AUC_VERIFICATION.csv`).
- **Controlled Flow-Extractor Analysis (`PC2`):** Source-compiled `NTLFlowLyzer` (`d99cd53`) and `CICFlowMeter-4.0` (`98a5eba`) compared across 4 synthetic corner-case fixtures, 5 real `CIC-DDoS2019` PCAPs (`SliceA_0311_Portmap`: `3,036` vs. `190,975` flows), $2 \times 2$ capture-disjoint transfer (`15.32–36.04 pp` drop), common-extractor TCP probe (`0.47%` recall, `0.1753` ROC-AUC), `28 x 18` H2 semantic equivalence table, and full 22-file negative `Fwd Header Length` audit (`8,779,248` in `CIC-DDoS2019` vs. `0` in `CSE-CIC-IDS2018`).
- **Mathematical ROC-AUC Verification (`PC3`):** Independent Mann–Whitney rank-sum verification (`0.298674` exact match to `scikit-learn`) and complement symmetry (`0.701326`) alongside base-learner ablations.
- **Historical Checkpoint Recovery (`PC4`):** Locally hydrated and SHA-256 verified all 22 legacy/frozen checkpoints (`checkpoints/stacking_model.pkl` bit-exact `94.4205%` accuracy, `87.7477%` Macro-$F_1$) and reconciled M3 refit RNG/threading variance (`M3_REFIT_RECONCILIATION.csv`).
- **Independent Reproduction & Targeted Manuscript Support (`PC5`):** Added Level A/B/C reproduction guide (`docs/INDEPENDENT_REPRODUCTION.md`), `150`-row master experiment registry (`MASTER_EXPERIMENT_REGISTRY.csv`), `18`-condition `G5` grouped-OOF sensitivity verification, and targeted revision tooling (`src/comnet_final/build_targeted_revision.py`).

### Changed
- Aligned `README.md`, `CITATION.cff`, `docs/PAPER_ARTIFACT_MAPPING.md`, and `.github/workflows/tests.yml` with the targeted *Elsevier Computer Networks* manuscript revision (`22` pages) while preserving `v2.0.0-jnca` and `main`.

## [v2.0.0-jnca] — 2026-12-09
### Added
- Complete `src/jnca_validation/`, `src/jnca_revision/`, `src/jnca_closure/`, and `src/jnca_submission_final/` experimental and auditing suites.
- Unified 28-feature `H2` harmonisation extractor (`src/jnca_validation/features.py`) and full schema audit (`NEG_HEADER_SENSITIVITY.csv` for 8,178 `CIC-DDoS2019` counter wraparounds).
- Side-by-side strict-split (`S0`–`S4`) evaluation of both CatBoost and group/chronological out-of-fold Stacking, plus `S1`/`S3` failure forensics.
- Controlled 40-feature leave-one-out ROC-AUC ablation (`STACKING_ABLATION_40FEAT.csv`) and per-attack-family confusion matrices across `CICIDS2017` and `CIC-DDoS2019`.
- Clean uninterrupted 9-baseline timing benchmark (`CLEAN_TIMING_BENCHMARK.csv`) and `G5` training-time Gaussian jitter augmentation with multi-seed (`{42, 123, 2026}`) held-out robustness verification.
- Descriptive cluster (`13,430` pairs, `1/HHI = 21.62`) and temporal-block (`390` windows) bootstrap sensitivity analysis.
- Organized public `results/`, `figures/`, `docs/`, `configs/`, environment-independent `scripts/prepare_datasets.py`, `CITATION.cff`, `pyproject.toml`, and GitHub Actions lightweight test workflow.

### Changed
- Rewrote `README.md` and `REPRODUCIBILITY.md` to reflect the revised JNCA manuscript methodology and explicit negative external generalisation findings.
- Updated `.gitignore` to exclude raw datasets, binary checkpoints/predictions, confidential review files, and build artifacts cleanly.

## [v1.0.0] — Initial Release
- Preserved base 3-class `BCCC-cPacket-Cloud-DDoS-2024` pipeline (`run_experiment.py`), 40-feature transfer scripts, and `reports/PAPER_FINAL/` baseline artifacts (`origin/main` `46dd742`).
