# Statistical Uncertainty & Paired Comparison Report (Phase 11 — Issue 8)

## 1. 1,000-Replicate Bootstrap Uncertainty Intervals (`UNCERTAINTY_INTERVALS.csv`)

| Domain | Resampling_Method | Threshold | Units_Resampled | Zero_Pos_Skipped | F1_Point | F1_CI95_Lo | F1_CI95_Hi | F1_Width_pp |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| BCCC_Test | Row_IID_Bootstrap | 0.5 | 105117 | 0 | 0.9027 | 0.9006 | 0.905 | 0.4409 |
| BCCC_Test | HostPair_Cluster_Bootstrap | 0.5 | 13430 | 0 | 0.9027 | 0.7193 | 0.9556 | 23.6363 |
| BCCC_Test | TimeWindow_Block_Bootstrap | 0.5 | 390 | 0 | 0.9027 | 0.8088 | 0.9493 | 14.0512 |
| BCCC_Test | Row_IID_Bootstrap | 0.8 | 105117 | 0 | 0.9047 | 0.9025 | 0.9068 | 0.4237 |
| BCCC_Test | HostPair_Cluster_Bootstrap | 0.8 | 13430 | 0 | 0.9047 | 0.7233 | 0.9564 | 23.3022 |
| BCCC_Test | TimeWindow_Block_Bootstrap | 0.8 | 390 | 0 | 0.9047 | 0.8099 | 0.9508 | 14.0947 |
| CICIDS_Fri_Test | Row_IID_Bootstrap | 0.5 | 33862 | 0 | 0.9992 | 0.999 | 0.9995 | 0.0552 |
| CICIDS_Fri_Test | HostPair_Cluster_Bootstrap | 0.5 | 2164 | 347 | 0.9992 | 0.9991 | 0.9994 | 0.0299 |
| CICIDS_Fri_Test | TimeWindow_Block_Bootstrap | 0.5 | 47 | 0 | 0.9992 | 0.9985 | 0.9996 | 0.1119 |
| CICIDS_Fri_Test | Row_IID_Bootstrap | 0.8 | 33862 | 0 | 0.9992 | 0.9989 | 0.9995 | 0.0583 |
| CICIDS_Fri_Test | HostPair_Cluster_Bootstrap | 0.8 | 2164 | 347 | 0.9992 | 0.9992 | 0.9992 | 0.0078 |
| CICIDS_Fri_Test | TimeWindow_Block_Bootstrap | 0.8 | 47 | 0 | 0.9992 | 0.9987 | 0.9996 | 0.0871 |

## 2. Cluster-Paired Model Comparisons on Identical `BCCC_Test` Flows (`PAIRED_MODEL_COMPARISONS.csv`)

| Comparison | F1_Stacking | F1_Baseline | Point_Diff_F1 | Cluster_Paired_Diff_CI95_Lo | Cluster_Paired_Diff_CI95_Hi | Cluster_Units | McNemar_Stack_Right_Base_Wrong | McNemar_Stack_Wrong_Base_Right | Zero_In_Cluster_CI95 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| M3_Stacking vs M3_CatBoost (BCCC_Test, tau=0.50) | 0.90274 | 0.90225 | 0.00049 | -0.00956 | 0.0205 | 13430 | 764 | 869 | True |
| M3_Stacking vs M3_XGBoost (BCCC_Test, tau=0.50) | 0.90274 | 0.90289 | -0.00016 | -0.01101 | 0.0178 | 13430 | 717 | 870 | True |
| M3_Stacking vs M3_RandomForest (BCCC_Test, tau=0.50) | 0.90274 | 0.90559 | -0.00285 | -0.01652 | 0.0097 | 13430 | 514 | 866 | True |
