# Data Dependence & Strict-Split Stacking Validation Report (Phases 4 & 5)

## 1. Label Ambiguity & Feature-Vector Recurrence

| Dataset | Total_Flows | Unique_H2_Vectors | Repeated_Vector_Groups | Redundant_Rows_Beyond_First_Pct | Binary_Conflicting_Groups | Binary_Conflicting_Rows | Binary_Conflicting_Rows_Pct | MultiClass_Conflicting_Groups | MultiClass_Conflicting_Rows | MultiClass_Conflicting_Rows_Pct | Max_Duplicate_Cluster_Size | P99_Duplicate_Cluster_Size |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| BCCC-2024 (H2 28-feat) | 700774 | 190469 | 12498 | 72.82019595475859 | 1586 | 397995 | 56.79363104224757 | 4046 | 412036 | 58.79727272986726 | 131983 | 13.0 |
| CICIDS2017_Friday (H2 28-feat) | 225745 | 211404 | 3864 | 6.352743139382932 | 25 | 434 | 0.1922523200956832 | 25 | 434 | 0.1922523200956832 | 702 | 2.0 |
| CIC-DDoS2019_2File (H2 28-feat) | 916859 | 127605 | 10504 | 86.08237471628681 | 16 | 288411 | 31.45641805337571 | 199 | 451489 | 49.24301337501186 | 220767 | 5.0 |

## 2. Host-Pair Cluster Concentration

| Dataset | Total_Flows | Unique_Host_Pairs | Attack_Bearing_Host_Pairs | Pure_Attack_Pairs | Mixed_Label_Pairs | Benign_Bearing_Pairs | Median_Pair_Size | P95_Pair_Size | Max_Pair_Size | Largest_Cluster_Flow_Pct | Top1_Attack_Pair_Share_Pct |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| BCCC-2024 | 700774 | 31385 | 8162 | 8162 | 0 | 23223 | 3.0 | 23.0 | 131096 | 18.707315054496885 | 45.58671650873685 |
| CICIDS2017_Friday | 225745 | 3940 | 1 | 0 | 1 | 3940 | 4.0 | 24.0 | 159367 | 70.59602649006622 | 100.0 |

## 3. Unified Five-Phenomena Overlap Summary

| Dataset | Split_Protocol | Train_Size | Test_Size | Feature_Vector_Overlap_Pct | Host_Pair_Overlap_Rows_Pct | Temporal_Overlap | Attack_Family_Overlap |
| --- | --- | --- | --- | --- | --- | --- | --- |
| BCCC-2024 | S0_Random_70_15_15 | 490541 | 105117 | 74.09553164569004 | 97.9727351427457 | Overlap 460741s (Tr [12-14 09:01..12-19 17:00], Te [12-14 09:01..12-19 17:00]) | 100.00% test rows in train activities (unseen=0) |
| BCCC-2024 | S0_Random_Matched80k | 80000 | 105117 | 70.70407260481178 | 91.14415365735323 | Overlap 460730s (Tr [12-14 09:01..12-19 16:59], Te [12-14 09:01..12-19 17:00]) | 100.00% test rows in train activities (unseen=0) |
| BCCC-2024 | S1_FeatureVector_Disjoint | 390597 | 180309 | 0.0 | 99.1497928555979 | Overlap 460729s (Tr [12-14 09:01..12-19 17:00], Te [12-14 09:01..12-19 16:59]) | 100.00% test rows in train activities (unseen=0) |
| BCCC-2024 | S2_HostPair_Disjoint | 457254 | 121760 | 61.453679369250985 | 0.0 | Overlap 460740s (Tr [12-14 09:01..12-19 17:00], Te [12-14 09:01..12-19 17:00]) | 100.00% test rows in train activities (unseen=0) |
| BCCC-2024 | S3_Chronological_70_15_15 | 490541 | 105117 | 49.281277053188354 | 61.420131853078 | Overlap 0s (Tr [12-14 09:01..12-18 11:46], Te [12-18 16:05..12-19 17:00]) | 92.21% test rows in train activities (unseen=5) |
| BCCC-2024 | S4_Day4_Holdout | 523000 | 85479 | 51.57524070239474 | 62.59900092420361 | Overlap 0s (Tr [12-14 09:01..12-18 17:00], Te [12-19 08:59..12-19 17:00]) | 90.42% test rows in train activities (unseen=5) |
| BCCC-2024 | Dedup_Sensitivity_ExclConflict | 132224 | 28334 | 0.007058657443354274 | 96.52361120914802 | Overlap 460715s (Tr [12-14 09:01..12-19 17:00], Te [12-14 09:01..12-19 16:59]) | 100.00% test rows in train activities (unseen=0) |
| CICIDS2017_Friday | S0_Random_Matched80k | 80000 | 33862 | 6.033311676805859 | 98.4643553245526 | Overlap 5520s (Tr [07-07 03:30..07-07 05:02], Te [07-07 03:30..07-07 05:02]) | 100.00% test rows in train activities (unseen=0) |
| CICIDS2017_Friday | S3_Chronological_65_15_20 | 146734 | 45149 | 12.314779950829475 | 73.33274269640523 | Overlap 0s (Tr [07-07 03:30..07-07 04:10], Te [07-07 04:14..07-07 05:02]) | 100.00% test rows in train activities (unseen=0) |

## 4. Actual Stacking vs. CatBoost Across Strict Splits (`tau = 0.50`)

| Protocol_ID | Model | Train_Size | Test_Size | Feat_Overlap_Pct | HostPair_Overlap_Pct | attack_f1 | recall | fpr | roc_auc |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| S0_BCCC_Full | CatBoost | 490541 | 105117 | 74.0955 | 97.9727 | 0.9054 | 0.8415 | 0.012 | 0.963 |
| S0_BCCC_Full | Stacking | 490541 | 105117 | 74.0955 | 97.9727 | 0.9095 | 0.8577 | 0.0198 | 0.9653 |
| S0_BCCC_Match80k | CatBoost | 80000 | 105117 | 70.7041 | 91.1442 | 0.904 | 0.8395 | 0.0124 | 0.9621 |
| S0_BCCC_Match80k | Stacking | 80000 | 105117 | 70.7041 | 91.1442 | 0.9069 | 0.855 | 0.0213 | 0.9638 |
| S1_BCCC_FeatDisjoint_Full | CatBoost | 390597 | 180309 | 0.0 | 99.1498 | 0.0 | 0.0 | 0.0 | 0.9924 |
| S1_BCCC_FeatDisjoint_Full | Stacking | 390597 | 180309 | 0.0 | 99.1498 | 0.0 | 0.0 | 0.0 | 0.9924 |
| S1_BCCC_FeatDisjoint_Match80k | CatBoost | 80000 | 180309 | 0.0 | 96.9375 | 0.0 | 0.0 | 0.0 | 0.9924 |
| S1_BCCC_FeatDisjoint_Match80k | Stacking | 80000 | 180309 | 0.0 | 96.9375 | 0.0 | 0.0 | 0.0 | 0.9924 |
| S2_BCCC_HostPair_Full | CatBoost | 457254 | 121760 | 61.4537 | 0.0 | 0.8148 | 0.6983 | 0.0075 | 0.8528 |
| S2_BCCC_HostPair_Full | Stacking | 457254 | 121760 | 61.4537 | 0.0 | 0.6608 | 0.5294 | 0.0346 | 0.6918 |
| S2_BCCC_HostPair_Match80k | CatBoost | 80000 | 121760 | 57.4828 | 0.0 | 0.8146 | 0.6984 | 0.0078 | 0.8548 |
| S2_BCCC_HostPair_Match80k | Stacking | 80000 | 121760 | 57.4828 | 0.0 | 0.8062 | 0.7048 | 0.0206 | 0.8321 |
| S3_BCCC_Chrono_Full | CatBoost | 490541 | 105117 | 49.2813 | 61.4201 | 0.6763 | 0.5277 | 0.0288 | 0.7963 |
| S3_BCCC_Chrono_Full | Stacking | 490541 | 105117 | 49.2813 | 61.4201 | 0.6357 | 1.0 | 1.0 | 0.7869 |
| S3_BCCC_Chrono_Match80k | CatBoost | 80000 | 105117 | 45.5445 | 52.9382 | 0.6776 | 0.5315 | 0.0324 | 0.7971 |
| S3_BCCC_Chrono_Match80k | Stacking | 80000 | 105117 | 45.5445 | 52.9382 | 0.6357 | 1.0 | 1.0 | 0.7974 |
| S4_BCCC_Day4_Holdout | CatBoost | 523000 | 85479 | 51.5752 | 62.599 | 0.6984 | 0.58 | 0.0575 | 0.8236 |
| S4_BCCC_Day4_Holdout | Stacking | 523000 | 85479 | 51.5752 | 62.599 | 0.6999 | 0.6437 | 0.1389 | 0.8348 |
| S4_BCCC_Day4_Match80k | CatBoost | 80000 | 85479 | 49.3127 | 52.7276 | 0.693 | 0.5791 | 0.0655 | 0.8177 |
| S4_BCCC_Day4_Match80k | Stacking | 80000 | 85479 | 49.3127 | 52.7276 | 0.6972 | 0.6588 | 0.1641 | 0.8383 |
| S0_CICIDS_Fri_Match80k | CatBoost | 80000 | 33862 | 6.0333 | 98.4644 | 0.9995 | 0.9992 | 0.0004 | 1.0 |
| S0_CICIDS_Fri_Match80k | Stacking | 80000 | 33862 | 6.0333 | 98.4644 | 0.9995 | 0.9993 | 0.0005 | 1.0 |
| S3_CICIDS_Fri_Chrono | CatBoost | 146734 | 45149 | 12.3148 | 73.3327 | 0.9925 | 0.9955 | 0.0035 | 0.9998 |
| S3_CICIDS_Fri_Chrono | Stacking | 146734 | 45149 | 12.3148 | 73.3327 | 0.9925 | 0.9955 | 0.0036 | 0.9998 |
