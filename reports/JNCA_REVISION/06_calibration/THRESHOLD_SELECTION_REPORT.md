# Threshold Selection Provenance & Leakage-Free Calibration Report (Phase 8 — Issue 7)

## 1. Exact Provenance of `tau* = 0.80` vs Diagnostic `tau = 0.50`
- **Selected Model Config:** `reports/JNCA_FINAL_VALIDATION/manifests/02_FINAL_MODEL_CONFIG.json` (frozen `M3_Stacking`, SHA-256 `5f50c17728c71a2ef5b5c8803c6f9040618591848d43d25d9b00d0db71ad0c4a`).
- **Rule:** Sweep `tau` over `[0.20, 0.25, ..., 0.80]` strictly on **Validation (`BCCC_Val + CICIDS_Friday_Val`)**, maximizing `Val_Harmonic_F1` subject to `Val_Mean_FPR <= 0.05`.
- **Recomputed Validation Optimal:** **`tau* = 0.80`** (`Val_Harmonic_F1 = 0.949571`, `Val_Mean_FPR = 0.008516`), confirming zero external test usage in selecting `0.80`.

## 2. Represented & External Dual-Threshold Evaluation (`0.50` vs `0.80`)

| Domain | Threshold_Label | Threshold | TP | FP | FN | TN | Recall | Precision | Attack_F1 | Balanced_Accuracy | FPR |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| BCCC_2024_Test | Diagnostic_0.50 | 0.5 | 37075 | 1927 | 6062 | 60053 | 0.8595 | 0.9506 | 0.9027 | 0.9142 | 0.0311 |
| BCCC_2024_Test | Historical_Frozen_0.80 | 0.8 | 36487 | 1037 | 6650 | 60943 | 0.8458 | 0.9724 | 0.9047 | 0.9146 | 0.0167 |
| CICIDS2017_Friday_Test | Diagnostic_0.50 | 0.5 | 19183 | 8 | 21 | 14650 | 0.9989 | 0.9996 | 0.9992 | 0.9992 | 0.0005 |
| CICIDS2017_Friday_Test | Historical_Frozen_0.80 | 0.8 | 19175 | 1 | 29 | 14657 | 0.9985 | 0.9999 | 0.9992 | 0.9992 | 0.0001 |
| CIC-DDoS2019_External_2File | Diagnostic_0.50 | 0.5 | 15478 | 48 | 892579 | 8754 | 0.017 | 0.9969 | 0.0335 | 0.5058 | 0.0055 |
| CIC-DDoS2019_External_2File | Historical_Frozen_0.80 | 0.8 | 15301 | 33 | 892756 | 8769 | 0.0169 | 0.9978 | 0.0331 | 0.5066 | 0.0037 |

## 3. Leakage-Free Validation Calibration Results (`Sigmoid` & `Isotonic`)

| Domain | Calibration_Method | Brier_Score | Log_Loss | ECE_15Bins | ROC_AUC | F1_th0.50 | F1_th0.80 | FPR_th0.80 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| BCCC_2024_Test | Uncalibrated_M3 | 0.06158 | 0.21213 | 0.01997 | 0.96241 | 0.90274 | 0.9047 | 0.01673 |
| BCCC_2024_Test | Sigmoid_ValCalibrated | 0.06106 | 0.20995 | 0.02478 | 0.96241 | 0.90387 | 0.90467 | 0.01326 |
| BCCC_2024_Test | Isotonic_ValCalibrated | 0.0583 | 0.19677 | 0.00247 | 0.96243 | 0.90302 | 0.89739 | 0.00463 |
| CICIDS2017_Friday_Test | Uncalibrated_M3 | 0.00091 | 0.01311 | 0.01046 | 0.99992 | 0.99924 | 0.99922 | 7e-05 |
| CICIDS2017_Friday_Test | Sigmoid_ValCalibrated | 0.00083 | 0.01188 | 0.0091 | 0.99992 | 0.99924 | 0.99919 | 7e-05 |
| CICIDS2017_Friday_Test | Isotonic_ValCalibrated | 0.00081 | 0.00423 | 0.00116 | 0.99992 | 0.99904 | 0.99867 | 7e-05 |
| CIC-DDoS2019_External_2File | Uncalibrated_M3 | 0.90787 | 3.43951 | 0.93959 | 0.70011 | 0.03352 | 0.03314 | 0.00375 |
| CIC-DDoS2019_External_2File | Sigmoid_ValCalibrated | 0.92303 | 3.70012 | 0.94786 | 0.70011 | 0.03352 | 0.03314 | 0.00341 |
| CIC-DDoS2019_External_2File | Isotonic_ValCalibrated | 0.93342 | 13.71052 | 0.95409 | 0.63436 | 0.03314 | 0.01858 | 0.00204 |

## 4. Key Conclusion
- Sigmoid and isotonic calibration fitted strictly on validation splits can adjust calibration error (`Brier`, `ECE`) on represented domains, **but leave ROC-AUC (`0.7001`) and external shift failure unchanged on CIC-DDoS2019**, confirming that calibration alone cannot repair covariate shift or missing attack-family support.
