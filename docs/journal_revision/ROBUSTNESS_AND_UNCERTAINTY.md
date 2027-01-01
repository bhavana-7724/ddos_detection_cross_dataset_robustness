# Corruption Robustness & Statistical Uncertainty Evidence

## 1. Seed Scope & Outlier-Spike Reconciliation
- **Seed Semantics:** Seeds `{42, 123, 2026}` are **test-time corruption-realisation seeds** evaluated on single trained checkpoints (`G1_MixedM3_Stacking`, `G5_JitterAug_Stacking`, `M3_RF`), not independent model training runs.
- **Outlier-Spike Formula Reconciliation:**
  - Primary 18-condition suite (`run_timing_and_robustness_suite.py`, [`tables/SEC15_ROBUSTNESS_FULL_GRID.csv`](tables/SEC15_ROBUSTNESS_FULL_GRID.csv)): `G1` = `79.09%`, `G5` = `90.00%` (`+10.91 pp`). Injects `max(5*q99, 10*sigma_tr)` into **one randomly chosen feature per flagged row**.
  - Paired seed-level script (`build_major_revision_evidence.py`, [`tables/paired_robustness_results.csv`](tables/paired_robustness_results.csv), [`tables/seed_level_statistics.csv`](tables/seed_level_statistics.csv)): `G1` = `78.65%`, `G5` = `89.57%` (`+10.92 pp`; seed means `+10.93`, `+11.01`, `+10.84 pp`). Injects that spike across **all 28 features of each flagged row**.
- **Worst Case & Non-Universality:** Seed-averaged worst condition improves from `26.83%` (`G1`, Gaussian $\sigma=0.2$) to `70.19%` (`G5`, Type-Aware $\sigma=0.2$); worst individual realisation improves from `26.55%` (Seed `123`) to `70.16%` (Seed `2026`). `G1` outperforms `G5` in **11 of 18** conditions, and `M3_RF` outperforms `G5` in **13 of 18** conditions. `G5` yields no unseen-domain generalisation gain.

## 2. Grouped-OOF & External Recall Uncertainty
- **Grouped-OOF Sensitivity:** Assigning each original flow and its jittered counterpart to the same fold yields `94.83%` clean $H_{F_1}$ and `94.51%` under Gaussian $\sigma=0.05$ (matching `94.84%` / `94.51%`).
- **Descriptive External Recall Variability ([`tables/external_recall_uncertainty.csv`](tables/external_recall_uncertainty.csv)):** Across 18 `CIC-DDoS2019` captures, Frozen M3 recall spans `0.00%–2.68%` (mean `0.27%`, median `0.00%`, IQR `0.00 pp`); across 3 `CSE-CIC-IDS2018` DoS/DDoS captures, recall spans `0.00%–23.24%` (mean `7.75%`, median `0.00%`, IQR `11.62 pp`). Small group counts preclude parametric CIs.
- Figures: [`figures/fig_m5_corruption_heatmap.pdf`](figures/fig_m5_corruption_heatmap.pdf), [`figures/fig_m5_paired_seed_comparison.pdf`](figures/fig_m5_paired_seed_comparison.pdf).
