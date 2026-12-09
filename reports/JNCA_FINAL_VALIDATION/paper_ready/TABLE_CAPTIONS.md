# JNCA Manuscript Table Captions

- **Table 1 (`TABLE_01_DATASETS.tex`):** Summary of network telemetry benchmarks (`BCCC-cPacket-Cloud-DDoS-2024`, `CICIDS2017 Friday DDoS`, full `CICIDS2017`, and independent `CIC-DDoS2019`), capture roles, raw dimensions, and class balances.
- **Table 2 (`TABLE_02_FEATURE_HARMONIZATION.tex`):** Statistical comparison and distribution shift (`BCCC Median`, `CICIDS Median`, Population Stability Index, and Standardized Mean Difference) across all 28 Mode $\mathcal{H}_2$ harmonized behavioral features.
- **Table 3 (`TABLE_03_MODEL_CONFIGURATIONS.tex`):** Provenance of implemented model architectures, training sample counts, random seeds, hyperparameters, and checkpoint verification status.
- **Table 4 (`TABLE_04_BCCC_3CLASS_COMPARISON.tex`):** Historical in-domain three-class classification results on `BCCC-cPacket-Cloud-DDoS-2024` (`Benign`, `Attack`, `Suspicious`).
- **Table 5 (`TABLE_05_ZERO_SHOT_TRANSFER.tex`):** Bidirectional zero-shot single-source cross-dataset evaluation (`G1` forward and `G2` reverse transfer).
- **Table 6 (`TABLE_06_MIXED_DOMAIN_PERFORMANCE.tex`):** Mixed-domain candidate comparison contrasting strict validation-only ranking criteria with held-out development-exposed test metrics.
- **Table 7 (`TABLE_07_THIRD_DOMAIN_EVALUATION.tex`):** Independent zero-shot evaluation of frozen models on unseen `CIC-DDoS2019` (`03-11` `Portmap.csv` + `UDPLag.csv`), including full, deduplicated, and file-level partitions.
- **Table 8 (`TABLE_08_LEAKAGE_SPLIT_COMPARISON.tex`):** In-domain performance degradation across random-flow, pre-split deduplicated, IP-pair group-disjoint, attack-family holdout, unseen capture-day, and chronological validation protocols.
- **Table 9 (`TABLE_09_CONTROLLED_ABLATION.tex`):** Controlled one-factor feature-harmonization ablation (`A0–A6`) aggregated across random seeds `42, 123, 2026`.
- **Table 10 (`TABLE_10_ROBUSTNESS_UNCERTAINTY.tex`):** Multi-domain robustness summary under naive additive Gaussian noise, type-aware physical primitive jitter, MCAR missingness, semantic group masking, and $+5\sigma$ outliers.
- **Table 11 (`TABLE_11_ATTACK_FAMILY_ERROR.tex`):** Per-attack-family error analysis across all 14 `CICIDS2017` intrusion categories for the historical 40-feature stacking model and 28-feature H2 `G1` CatBoost.
- **Table 12 (`TABLE_12_MODEL_SELECTION_PROVENANCE.tex`):** Audit reconciliation comparing the exploratory test-exposed `PAPER_FINAL` model-selection scores with the strict validation-only selection scores.
