# Verified Peer-Reviewed Literature & SOTA Comparison (Phase 13)

## 1. Non-Commensurability Warning
- In-dataset 3-class accuracies (e.g., Tawalbeh et al. [RF 95% on BCCC 50 features], Le et al. [DDoSBERT 98.98%]) are evaluated under within-collection splits on identical extractors and are **not directly comparable** to cross-dataset binary transfer (`CIC-DDoS2019` recall `1.685%`), chronological splits, or host-pair disjoint evaluations.

## 2. Contextual SOTA Comparison Table

| Study | Year | Dataset | Classification_Task | Split_Protocol | External_Validation | Robustness | Reported_Metrics |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Shafi et al. (2024) | 2024 | BCCC-cPacket-Cloud-DDoS-2024 | Multi-class & binary BCCC tasks | Within-dataset split | No | No | RF benchmark ~94% accuracy |
| Le et al. (2025) | 2025 | BCCC-cPacket-Cloud-DDoS-2024 | 3-class BCCC classification | Within-dataset random split | No | No | 98.98% accuracy (as cited in Tawalbeh) |
| Tawalbeh et al. (2026) [Base] | 2026 | BCCC-cPacket-Cloud-DDoS-2024 | 3-class (Benign, Attack, Suspicious) | Within-dataset split (273->50 feats) | No (simulated unseen noted as future work) | No | RF 95% acc / 94% prec; Boosting ~93%; LR 80% |
| Abiramasundari & Ramaswamy (2025) | 2025 | CICIDS2017 / Cloud DDoS benchmarks | Supervised DDoS classification | Within-dataset holdout | No | No | Strong in-dataset accuracy |
| Bocu & Iavich (2024) | 2024 | Low-rate DDoS benchmarks | Low-rate DDoS detection | Within-benchmark | No | Partial | Strong low-rate in-domain detection |
| Elangovan et al. (2026) | 2026 | Multiple intrusion datasets | Intrusion classification | Temporal & cross-dataset | Yes | Partial | Substantial cross-domain drops reported |
| Sarhan et al. (2022) | 2022 | NF-UNSW-NB15, NF-BoT-IoT, NF-ToN-IoT, NF-CIC-IDS2018 | Cross-dataset NIDS | Cross-dataset transfer | Yes | No | Shows feature alignment alone leaves large cross-domain gaps |
| Engelen et al. (2021) | 2021 | CICIDS2017 (reconstructed CICFlowMeter) | Intrusion traffic benchmark audit | Dataset artifact analysis | N/A | N/A | Documents CICFlowMeter bugs, duplicates & labeling artifacts |
| Arp et al. (2022) | 2022 | Security ML benchmarks | Security ML methodology | Methodological audit | Across domains | N/A | Formalizes data snooping, spurious correlations & base-rate fallacy |
| Present Revised Study (2026) | 2026 | BCCC-2024, CICIDS2017 (2.83M), CIC-DDoS2019 subset (916k) | 3-class BCCC & Binary DDoS/All-intrusion (kept strictly separate) | S0 Random, S1 Feat-Disjoint, S2 Host-Pair, S3 Chrono, S4 Day-4, Mixed M3, Zero-Shot | Yes (explicit negative & failure diagnostics) | Yes (Gaussian, Type-Aware, Missingness, Outlier) | 3-class recon Stacking Acc=92.80%; M3 H-F1(th=0.80)=94.96%; CIC-DDoS2019 recall=1.685% (AUC=0.7001); BCCC Stacking Chrono F1=63.57% |
