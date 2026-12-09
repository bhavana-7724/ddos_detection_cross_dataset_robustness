# Changelog

## [v2.0.0-jnca] — 2026-12-09
### Added
- Complete `src/jnca_validation/`, `src/jnca_revision/`, `src/jnca_closure/`, and `src/jnca_submission_final/` experimental and auditing suites.
- Unified 28-feature `H2` harmonisation extractor (`src/jnca_validation/features.py`) and full schema audit (`NEG_HEADER_SENSITIVITY.csv` for 8,178 `CIC-DDoS2019` counter wraparounds).
- Side-by-side strict-split (`S0`–`S4`) evaluation of both CatBoost and group/chronological out-of-fold Stacking, plus `S1`/`S3` failure forensics.
- Controlled 40-feature leave-one-out ROC-AUC ablation (`STACKING_ABLATION_40FEAT.csv`) and per-attack-family confusion matrices across `CICIDS2017` and `CIC-DDoS2019`.
- Clean uninterrupted 9-baseline timing benchmark (`CLEAN_TIMING_BENCHMARK.csv`) and `G5` training-time Gaussian jitter augmentation with multi-seed (`{42, 123, 2026}`) 17-condition held-out robustness verification.
- Descriptive cluster (`13,430` pairs, `1/HHI = 21.62`) and temporal-block (`390` windows) bootstrap sensitivity analysis.
- Organized public `results/`, `figures/`, `docs/`, `configs/`, environment-independent `scripts/prepare_datasets.py`, `CITATION.cff`, `pyproject.toml`, and GitHub Actions lightweight test workflow.

### Changed
- Rewrote `README.md` and `REPRODUCIBILITY.md` to reflect the revised JNCA manuscript methodology and explicit negative external generalisation findings.
- Updated `.gitignore` to exclude raw datasets, binary checkpoints/predictions, confidential review files, and build artifacts cleanly.

## [v1.0.0] — Initial Release
- Preserved base 3-class `BCCC-cPacket-Cloud-DDoS-2024` pipeline (`run_experiment.py`), 40-feature transfer scripts, and `reports/PAPER_FINAL/` baseline artifacts (`origin/main` `46dd742`).
