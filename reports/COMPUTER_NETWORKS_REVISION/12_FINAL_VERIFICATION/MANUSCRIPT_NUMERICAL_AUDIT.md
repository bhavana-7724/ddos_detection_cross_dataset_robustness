# Manuscript Numerical Traceability Audit

Generated: 2026-12-13T14:52:23.213935+00:00

- Historical 3-class BCCC hydrated stacking accuracy verified directly on `checkpoints/stacking_model.pkl`: `94.4205%` (`Macro-F1 = 87.7477%`).
- Total CIC-DDoS2019 valid flows (18 files across Day 03-11 & Day 01-12): `70,427,637`.
- Total CSE-CIC-IDS2018 DoS/DDoS valid flows: `3,145,724`; BruteForce Negative Control: `1,048,575`.
- SEC15 perturbation conditions corrected from `17` to verified `18` (`4 Gaussian + 4 Type-Aware + 3 Indep-Miss + 4 Group-Miss + 3 Outliers`).
- Baseline table includes all 9 M3/BCCC comparators plus `CW-XGB-BCCC` and reconciled Isolation Forest raw vs quantile scaling.
- Manuscript page count: `24` pages; Abstract words: `236`.