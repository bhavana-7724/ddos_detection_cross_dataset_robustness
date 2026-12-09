# Contemporary Baselines, Class Imbalance & Generalisation Candidates (Phase 9 — Issue 9)

## 1. Fair Contemporary Baseline Comparison (`BASELINE_COMPARISON.csv`, `tau = 0.50`)

| Model_ID | Train_Time_s | Inf_Latency_us_per_flow | BCCC_F1 | CICIDS_Fri_F1 | Rep_Harmonic_F1 | Ext19_Recall | Ext19_BalAcc | Ext19_AUC |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 01_LogisticRegression | 3.89 | 3.36 | 0.8544 | 0.9764 | 0.9114 | 0.05 | 0.4719 | 0.4658 |
| 02_RandomForest | 1099.65 | 49.82 | 0.9056 | 0.9991 | 0.95 | 0.0169 | 0.5064 | 0.6566 |
| 03_XGBoost | 6.01 | 28.2 | 0.9029 | 0.9988 | 0.9484 | 0.017 | 0.5068 | 0.568 |
| 04_CatBoost | 24.15 | 14.72 | 0.9022 | 0.9987 | 0.948 | 0.0258 | 0.5096 | 0.4883 |
| 05_LightGBM | 11.07 | 29.82 | 0.9024 | 0.9987 | 0.9481 | 0.017 | 0.506 | 0.5624 |
| 06_IsolationForest_BenignOnly | 4.01 | 22.58 | 0.1331 | 0.9613 | 0.2338 | 0.3627 | 0.6276 | 0.6375 |
| 07_ClassWeighted_XGB_BCCC | 4.1 | 2.67 | 0.9066 | 0.0 | 0.0 | 0.0035 | 0.4715 | 0.2998 |
| 08_SoftVoting | 1129.81 | 27.88 | 0.9037 | 0.9989 | 0.9489 | 0.017 | 0.5064 | 0.5986 |
| 09_Stacking | 1171.3 | 27.94 | 0.9028 | 0.9991 | 0.9485 | 0.017 | 0.5062 | 0.6324 |

## 2. Class Weighting vs. Resampling (`CLASS_WEIGHTING_VS_RESAMPLING.csv`)

| Strategy_ID | Description | Train_N | Train_Pos_Pct | BCCC_F1 | BCCC_Recall | BCCC_FPR | BCCC_AUC | CICIDS_Fri_F1 | CICIDS_Fri_AUC | Ext19_Recall | Ext19_AUC |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| IMB_01_NoCorrection_BCCC | BCCC 80k natural prevalence (unweighted) | 80000 | 41.0362 | 0.904 | 0.8395 | 0.0124 | 0.9621 | 0.0 | 0.1 | 0.0 | 0.2501 |
| IMB_02_ClassWeighted_BCCC | BCCC 80k inverse-prevalence sample weights | 80000 | 41.0362 | 0.904 | 0.8481 | 0.0197 | 0.9618 | 0.0 | 0.1618 | 0.0001 | 0.1993 |
| IMB_03_Undersampled_BCCC | Random undersampling 1:1 inside BCCC Train | 65658 | 50.0 | 0.9043 | 0.849 | 0.0199 | 0.9622 | 0.0001 | 0.1824 | 0.0001 | 0.2233 |
| IMB_04_Oversampled_BCCC | Random oversampling 1:1 inside BCCC Train | 94342 | 50.0 | 0.9048 | 0.849 | 0.0193 | 0.9623 | 0.0 | 0.1709 | 0.0036 | 0.2195 |
| IMB_05_Mixed_Uniform_M2 | M2 Mixed (40k BCCC + 40k CICIDS uniform) | 80000 | 49.0075 | 0.9026 | 0.8367 | 0.0121 | 0.9597 | 0.999 | 0.9999 | 0.0169 | 0.5255 |
| IMB_06_DomainClassBalanced_M3 | M3 Mixed Domain x Class Balanced (20k x 4) | 80000 | 50.0 | 0.9022 | 0.8433 | 0.0182 | 0.9599 | 0.999 | 0.9999 | 0.0169 | 0.5027 |

## 3. Generalisation Candidates G0-G7 (`GENERALISATION_ABLATION.csv`)

| Experiment_ID | Description | Val_Harmonic_F1_Clean | Val_Harmonic_F1_Corrupt_s05 | BCCC_Test_F1_th0.50 | CICIDS_Fri_F1_th0.50 | Ext19_Recall_th0.50_Exploratory | Ext19_F1_th0.50_Exploratory | Ext19_AUC_Exploratory | Ext19_AP_Exploratory |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| REV_GEN_G0 | G0: Source-Only BCCC H2 Stacking | 0.0 | 0.0297 | 0.9069 | 0.0 | 0.0 | 0.0001 | 0.3472 | 0.9773 |
| REV_GEN_G1 | G1: Verified Mixed M3 H2 Stacking | 0.9483 | 0.679 | 0.9019 | 0.999 | 0.017 | 0.0335 | 0.6718 | 0.9938 |
| REV_GEN_G2 | G2: Header-Dropped Stable Features (25 feats) | 0.8636 | 0.185 | 0.7612 | 0.9991 | 0.0165 | 0.0325 | 0.6075 | 0.9925 |
| REV_GEN_G3 | G3: Regularised Stacking (depth=4, l2=15, C=0.25) | 0.9453 | 0.6815 | 0.8972 | 0.999 | 0.017 | 0.0335 | 0.6366 | 0.993 |
| REV_GEN_G4 | G4: Inverse-Duplicate Weighted M3 Stacking | 0.9484 | 0.6905 | 0.902 | 0.9991 | 0.0169 | 0.0333 | 0.6468 | 0.9933 |
| REV_GEN_G5 | G5: Train-Time Jitter Augmentation (sigma=0.05) | 0.9439 | 0.942 | 0.8945 | 0.999 | 0.0192 | 0.0376 | 0.674 | 0.9933 |
| REV_GEN_G6 | G6: G1 + Validation Isotonic Calibration | 0.9496 | 0.3015 | 0.9045 | 0.9989 | 0.0169 | 0.0331 | 0.6654 | 0.9939 |
| REV_GEN_G7 | G7: Robustness Blend (0.5 G1 + 0.5 G5) | 0.9468 | 0.9438 | 0.8995 | 0.9991 | 0.0171 | 0.0337 | 0.6607 | 0.9933 |
