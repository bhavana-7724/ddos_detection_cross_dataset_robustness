# Probability Orientation & Positive-Class Mapping Verification

## 1. Explicit Class-Encoding Verification
- **`common_stacking.pkl` SHA-256:** `1ece75fc2fc96894eb44f0b76c9d72e99f87eab363ffa3afaea1ab3bfffde68f`
- **Verified `classes_` across Stacking & all 3 base classifiers:** `[0, 1, 2]` corresponding explicitly to `{0: 'Attack', 1: 'Benign', 2: 'Suspicious'}` in `src/cross_dataset/run_experiment_common_features.py` (L65–67).
- **Binary Evaluation Target Mapping:** On BCCC binary and CICIDS2017 all-intrusion evaluations, `Benign -> 0` and `{Attack, Suspicious} -> 1` (or `label.upper() != 'BENIGN'`).
- **Probabilistic Complementarity Verification:** On N = 2,830,743 CICIDS2017 rows, `max |(1 - P(class=1)) - (P(class=0) + P(class=2))| = 8.94e-08`.
- **Internal BCCC Verification (N=105,117):** 40-feat Stacking attains 3-class accuracy `91.03%`, macro-F1 `80.09%`, binary `P(0)+P(2)` ROC-AUC = **`0.982770`** (Positive median `0.9886` vs Benign median `0.0229`), proving the score orientation is 100% consistent in training and in-domain testing.

## 2. Class Mapping & Complement Decomposition (`CLASS_MAPPING_AUDIT.csv`)

| Model | Checkpoint_Classes | Max_Complement_Diff | AUC_P_AttSusp | AUC_P_Col0_AttackOnly | AUC_P_Col2_SuspiciousOnly | AUC_Diagnostic_1MinusP |
| --- | --- | --- | --- | --- | --- | --- |
| 40Feat_Stacking | [np.int64(0), np.int64(1), np.int64(2)] | 4.470348358154297e-08 | 0.2986743947192999 | 0.29523139550913846 | 0.32855698044065834 | 0.7013256052807001 |
| 40Feat_RF_Embedded | [np.int64(0), np.int64(1), np.int64(2)] | 4.470348358154297e-08 | 0.524956518287167 | 0.37246407565584166 | 0.6854594514567741 | 0.47504348171283295 |
| 40Feat_XGB_Embedded | [np.int64(0), np.int64(1), np.int64(2)] | 8.940696716308594e-08 | 0.2523306464898132 | 0.2609404903307927 | 0.34086267179428037 | 0.7476693535101868 |
| 40Feat_CatBoost_Embedded | [np.int64(0), np.int64(1), np.int64(2)] | 4.470348358154297e-08 | 0.5249519535577194 | 0.48808714737043424 | 0.5386174802361555 | 0.4750480464422806 |
| 40Feat_RF_Standalone | [np.int64(0), np.int64(1), np.int64(2)] | 4.470348358154297e-08 | 0.524956518287167 | 0.37246407565584166 | 0.6854594514567741 | 0.47504348171283295 |
| 40Feat_XGB_Standalone | [np.int64(0), np.int64(1), np.int64(2)] | 8.940696716308594e-08 | 0.2709473619327234 | 0.3309582540284538 | 0.27333292087348293 | 0.7290526380672766 |
| 40Feat_CatBoost_Standalone | [np.int64(0), np.int64(1), np.int64(2)] | 4.470348358154297e-08 | 0.5249519535577194 | 0.48808714737043424 | 0.5386174802361555 | 0.4750480464422806 |

## 3. Meta-Classifier Learned Linear Coefficients (`LogisticRegression`)

| Meta_Class | Intercept | RF_0_Attack | RF_1_Benign | RF_2_Suspicious | XGB_0_Attack | XGB_1_Benign | XGB_2_Suspicious | CAT_0_Attack | CAT_1_Benign | CAT_2_Suspicious |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Class_0_Attack | 0.2197 | 1.8553 | -1.1745 | -0.4621 | 1.0967 | -0.4947 | -0.3833 | 0.7304 | 0.0827 | -0.5944 |
| Class_1_Benign | -0.0556 | -1.118 | 1.8876 | -0.8251 | -0.9035 | 1.5811 | -0.7331 | 0.044 | -0.088 | -0.0115 |
| Class_2_Suspicious | -0.1641 | -0.7373 | -0.7131 | 1.2872 | -0.1932 | -1.0864 | 1.1165 | -0.7744 | 0.0053 | 0.6059 |
