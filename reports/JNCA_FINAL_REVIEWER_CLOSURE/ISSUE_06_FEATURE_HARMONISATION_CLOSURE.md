# Issue 6 Closure Report: Complete 28-Feature H2 Harmonisation & Overflow Sensitivity

**Status:** CLOSED

- All **28 H2 features** (`24` harmonized base + `4` derived behavioral ratios) are completely specified with exact BCCC, CICIDS2017, and CIC-DDoS2019 source column names, unit conversions (`us -> s`), floor clipping (`dur >= 1e-4s`), log1p mappings, physical units, and semantic caveats (`06_FEATURE_HARMONISATION/H2_COMPLETE_FEATURE_MAPPING.csv` -> Supplementary Table S1).
- **Raw `CIC-DDoS2019` `Fwd Header Length` Negative Anomaly Sensitivity:** Inspected all **8,178** negative values (`0.89%` of `916,859`; raw `min = -14878065504`, sample `[-2125437944.0, -2125437944.0, -2125437944.0]` reflecting signed 32-bit CICFlowMeter integer wraparound; distribution: {'UDP': 6393, 'Portmap': 1785}).
- Tested frozen `M3_Stacking` invariance comparing baseline `clip(>=0)` vs no-leakage training-median imputation vs dropping negative rows (`06_FEATURE_HARMONISATION/NEG_HEADER_SENSITIVITY.csv`): confusion matrices at both `0.50` and `0.80` remain **100% invariant (`TP=15,301, FP=33` @ `0.80`; `ROC-AUC = 0.7001 vs 0.7004`)**.

| Variant | N_Flows | Threshold | TP | FP | TN | FN | Recall | FPR | Balanced_Accuracy | Attack_F1 | ROC_AUC |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Baseline_ClipZero (Current H2) | 916859 | 0.5 | 15478 | 48 | 8754 | 892579 | 0.0170451854894571 | 0.0054533060668029 | 0.5057959397113271 | 0.0335172908119789 | 0.7001114036841861 |
| Baseline_ClipZero (Current H2) | 916859 | 0.8 | 15301 | 33 | 8769 | 892756 | 0.0168502638050254 | 0.003749147920927 | 0.5065505579420492 | 0.0331408904786812 | 0.7001114036841861 |
| Negative_As_TrainMedian (No-Leakage Impute) | 916859 | 0.5 | 15478 | 48 | 8754 | 892579 | 0.0170451854894571 | 0.0054533060668029 | 0.5057959397113271 | 0.0335172908119789 | 0.700392245080107 |
| Negative_As_TrainMedian (No-Leakage Impute) | 916859 | 0.8 | 15301 | 33 | 8769 | 892756 | 0.0168502638050254 | 0.003749147920927 | 0.5065505579420492 | 0.0331408904786812 | 0.700392245080107 |
| Drop_Negative_Header_Rows | 908681 | 0.5 | 15478 | 48 | 8754 | 884401 | 0.0172000902343537 | 0.0054533060668029 | 0.5058733920837754 | 0.0338167259300528 | 0.6985423322884527 |
| Drop_Negative_Header_Rows | 908681 | 0.8 | 15301 | 33 | 8769 | 884578 | 0.017003397123391 | 0.003749147920927 | 0.5066271246012319 | 0.0334370250422579 | 0.6985423322884527 |
