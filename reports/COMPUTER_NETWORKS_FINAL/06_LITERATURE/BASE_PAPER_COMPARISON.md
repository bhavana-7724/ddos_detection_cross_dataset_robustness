# Base Paper Comparison: Tawalbeh et al. (Cluster Computing, 2026)

- **Citation:** L. Tawalbeh, R. Almomani, and A. Daraghmeh, *Enhanced Detection of Distributed Denial of Service Attacks in Cloud Platforms Using Machine Learning*, *Cluster Computing*, vol. 29, article 200, 2026 (`doi:10.1007/s10586-025-05897-7`).
- **Method & Reported Benchmarks:** Filters BCCC-cPacket-Cloud-DDoS-2024 using KS/ANOVA/MI/PI top-50/77 features with 7 ML models and 1D-CNN, reporting 95% RF accuracy and 94% precision on within-collection random splits, explicitly deferring unseen cross-network verification.
- **Fairness Constraint:** Because feature dimensionality (`50` vs `319` vs `28` H2), Optuna tuning budgets (`3` trials per base learner historically), and binary/multi-class objectives differ, we explicitly refrain from claiming numerical superiority over Tawalbeh et al. and position our study as an empirical audit extending their future-work question.
