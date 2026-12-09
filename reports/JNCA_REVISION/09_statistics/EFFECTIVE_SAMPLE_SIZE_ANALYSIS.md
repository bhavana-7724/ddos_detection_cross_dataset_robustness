# Effective Sample Size (ESS) & Statistical Validity Qualification

## 1. Cluster Size & Concentration Audit (`CLUSTER_STRUCTURE.csv`)

| Domain | Records | Positives | Distinct_Host_Pairs | Attack_Bearing_Pairs | Largest_Cluster_Flow_Pct | Top5_Clusters_Flow_Pct | HHI_Concentration | Cluster_Size_Equiv_Count_1_Over_HHI |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| BCCC_2024_Full | 700774 | 287575 | 31385 | 8162 | 18.7073 | 35.9437 | 0.0471 | 21.2361 |
| BCCC_2024_Test | 105117 | 43137 | 13430 | 2284 | 18.4623 | 35.8001 | 0.0463 | 21.62 |
| CICIDS_Fri_Full | 225745 | 128027 | 3940 | 1 | 70.596 | 80.2605 | 0.5015 | 1.9941 |
| CICIDS_Fri_Test | 33862 | 19204 | 2164 | 1 | 70.5068 | 80.14 | 0.5002 | 1.999 |

## 2. Why Valid F1-Specific Effective Sample Size Cannot Be Claimed Without Strong Assumptions
- Kish's effective cluster count `1 / sum(w_g^2)` (`1 / HHI`) reflects unequal cluster-size weighting *alone* assuming zero intra-cluster correlation mismatch and independent clusters.
- Because flow records inside capture sessions and days also exhibit temporal autocorrelation and shared attacker campaigns across multiple destination/source pairs, even host-pair clusters are **not strictly statistically independent**.
- On **CICIDS2017 Friday**, 100% of positives lie inside **1** attack host pair; therefore cluster resampling either replicates that pair or drops all positives (`DEGENERATE`).
- Consequently, the host-pair and time-block bootstrap intervals are explicitly reported as **descriptive resampling sensitivity bounds**, not exact frequentist population confidence intervals.
