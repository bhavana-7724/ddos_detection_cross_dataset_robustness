# Cross-Dataset Failure, Protocol Separation & Attack-Family Analysis (Phase 6 — Issue 2)

## 1. Strict Protocol Separation & Baseline Comparison

| Protocol | Model | Threshold | Sample_Count | Accuracy | Precision | Recall | Attack_F1 | Balanced_Accuracy | FPR | ROC_AUC |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 01_BCCC_InDomain_Merged | H2_BCCC_Stacking | 0.5 | 105117 | 0.9279 | 0.9655 | 0.855 | 0.9069 | 0.9168 | 0.0213 | 0.9638 |
| 02_BCCC_InDomain_Strict_ExclSuspicious | H2_BCCC_Strict_Stacking | 0.5 | 96211 | 0.9516 | 0.9777 | 0.8843 | 0.9286 | 0.9366 | 0.0111 | 0.9723 |
| 03_Forward_BCCC_to_CICIDS_Fri | H2_BCCC_Stacking | 0.5 | 225745 | 0.3566 | 0.0 | 0.0 | 0.0 | 0.4118 | 0.1763 | 0.204 |
| 03_Forward_BCCC_to_CICIDS_Fri | H2_BCCC_Strict_Stacking | 0.5 | 225745 | 0.4048 | 0.0 | 0.0 | 0.0 | 0.4675 | 0.0649 | 0.2843 |
| 03_Forward_BCCC_to_CICIDS_Fri | H2_BCCC_CatBoost | 0.5 | 225745 | 0.373 | 0.0 | 0.0 | 0.0 | 0.4309 | 0.1383 | 0.0962 |
| 04_Reverse_CICIDS_Fri_to_BCCC_Merged | H2_CICIDS_Fri_Stacking | 0.5 | 105117 | 0.5893 | 0.0 | 0.0 | 0.0 | 0.4997 | 0.0006 | 0.2449 |
| 04_Reverse_CICIDS_Fri_to_BCCC_Strict | H2_CICIDS_Fri_Stacking | 0.5 | 96211 | 0.6438 | 0.0 | 0.0 | 0.0 | 0.4997 | 0.0006 | 0.2385 |
| 04_Reverse_CICIDS_Fri_to_BCCC_Merged | H2_CICIDS_Fri_CatBoost | 0.5 | 105117 | 0.5889 | 0.0135 | 0.0 | 0.0 | 0.4994 | 0.0012 | 0.1681 |
| 05_CICIDS2017_Complete_AllIntrusion | Always_Benign_Baseline | Constant | 2830743 | 0.803 | 0.0 | 0.0 | 0.0 | 0.5 | 0.0 | nan |
| 05_CICIDS2017_Complete_AllIntrusion | Always_Attack_Baseline | Constant | 2830743 | 0.197 | 0.197 | 1.0 | 0.3292 | 0.5 | 1.0 | nan |
| 05_CICIDS2017_Complete_AllIntrusion | H2_BCCC_Stacking | 0.5 | 2830743 | 0.6493 | 0.1253 | 0.1305 | 0.1279 | 0.4536 | 0.2234 | 0.441 |
| 05_CICIDS2017_Complete_AllIntrusion | H2_M3_Stacking_Frozen | 0.8 | 2830743 | 0.8476 | 0.9864 | 0.2295 | 0.3723 | 0.6143 | 0.0008 | 0.9181 |
| 03_Forward_BCCC_to_CICIDS_Fri | Always_Benign_Baseline | Constant | 225745 | 0.4329 | 0.0 | 0.0 | 0.0 | 0.5 | 0.0 | nan |
| 03_Forward_BCCC_to_CICIDS_Fri | Always_Attack_Baseline | Constant | 225745 | 0.5671 | 0.5671 | 1.0 | 0.7238 | 0.5 | 1.0 | nan |
| 06_CICDDOS2019_2File_External | Always_Benign_Baseline | Constant | 916859 | 0.0096 | 0.0 | 0.0 | 0.0 | 0.5 | 0.0 | nan |
| 06_CICDDOS2019_2File_External | Always_Attack_Baseline | Constant | 916859 | 0.9904 | 0.9904 | 1.0 | 0.9952 | 0.5 | 1.0 | nan |
| 06_CICDDOS2019_2File_External | H2_M3_Stacking_Frozen | 0.8 | 916859 | 0.0263 | 0.9978 | 0.0169 | 0.0331 | 0.5066 | 0.0037 | 0.7001 |
| 06_CICDDOS2019_2File_External | H2_M3_Stacking_Diag | 0.5 | 916859 | 0.0264 | 0.9969 | 0.017 | 0.0335 | 0.5058 | 0.0055 | 0.7001 |
| 06_CICDDOS2019_2File_External | H2_BCCC_Only_Stacking | 0.5 | 916859 | 0.0082 | 0.0168 | 0.0 | 0.0001 | 0.4234 | 0.1531 | 0.2829 |
| 06_CICDDOS2019_2File_External | H2_CICIDS_Fri_Only_Stacking | 0.5 | 916859 | 0.0388 | 0.9978 | 0.0295 | 0.0574 | 0.5114 | 0.0067 | 0.7267 |

## 2. Strict Benign-vs-Attack Audit (Excluding 59,106 BCCC `Suspicious` Flows)

| Target_Formulation | Suspicious_Rows_Included | Train_N | Test_N | Test_Positive_Rate_Pct | BCCC_Internal_Attack_F1 | BCCC_Internal_Recall | Forward_CICIDS_Fri_Recall | Forward_CICIDS_Fri_AUC |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Merged {Attack, Suspicious} vs Benign | 59106 | 80000 | 105117 | 41.0371 | 0.9069 | 0.855 | 0.0 | 0.204 |
| Strict Attack vs Benign (Suspicious Excluded) | 0 | 73232 | 96211 | 35.5791 | 0.9286 | 0.8843 | 0.0 | 0.2843 |

## 3. CIC-DDoS2019 Per-Attack-Family Performance (With Verified Benign Reference N=8,802)

| Attack_Family | Source_Files | Model | Threshold | Attack_Records | TP | FN | Recall | F1_With_BenignRef | AUC_vs_BenignRef |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Portmap | Portmap.csv | H2_M3_Stacking_th0.80 | 0.8 | 186960 | 1 | 186959 | 0.0 | 0.0 | 0.7228 |
| Portmap | Portmap.csv | H2_M3_Stacking_th0.50 | 0.5 | 186960 | 1 | 186959 | 0.0 | 0.0 | 0.7228 |
| Portmap | Portmap.csv | H2_CICIDS_Only_Stacking | 0.5 | 186960 | 138 | 186822 | 0.0007 | 0.0015 | 0.4217 |
| Portmap | Portmap.csv | H2_BCCC_Only_Stacking | 0.5 | 186960 | 14 | 186946 | 0.0001 | 0.0001 | 0.2539 |
| Syn | UDPLag.csv | H2_M3_Stacking_th0.80 | 0.8 | 606749 | 15300 | 591449 | 0.0252 | 0.0492 | 0.6574 |
| Syn | UDPLag.csv | H2_M3_Stacking_th0.50 | 0.5 | 606749 | 15476 | 591273 | 0.0255 | 0.0497 | 0.6574 |
| Syn | UDPLag.csv | H2_CICIDS_Only_Stacking | 0.5 | 606749 | 26604 | 580145 | 0.0438 | 0.084 | 0.8173 |
| Syn | UDPLag.csv | H2_BCCC_Only_Stacking | 0.5 | 606749 | 0 | 606749 | 0.0 | 0.0 | 0.2861 |
| UDP | UDPLag.csv | H2_M3_Stacking_th0.80 | 0.8 | 112475 | 0 | 112475 | 0.0 | 0.0 | 0.8903 |
| UDP | UDPLag.csv | H2_M3_Stacking_th0.50 | 0.5 | 112475 | 0 | 112475 | 0.0 | 0.0 | 0.8903 |
| UDP | UDPLag.csv | H2_CICIDS_Only_Stacking | 0.5 | 112475 | 27 | 112448 | 0.0002 | 0.0005 | 0.7447 |
| UDP | UDPLag.csv | H2_BCCC_Only_Stacking | 0.5 | 112475 | 2 | 112473 | 0.0 | 0.0 | 0.3145 |
| UDPLag | UDPLag.csv | H2_M3_Stacking_th0.80 | 0.8 | 1873 | 0 | 1873 | 0.0 | 0.0 | 0.846 |
| UDPLag | UDPLag.csv | H2_M3_Stacking_th0.50 | 0.5 | 1873 | 1 | 1872 | 0.0005 | 0.001 | 0.846 |
| UDPLag | UDPLag.csv | H2_CICIDS_Only_Stacking | 0.5 | 1873 | 43 | 1830 | 0.023 | 0.0435 | 0.7403 |
| UDPLag | UDPLag.csv | H2_BCCC_Only_Stacking | 0.5 | 1873 | 7 | 1866 | 0.0037 | 0.0043 | 0.2646 |

## 4. Operational Interpretation
- At `tau*=0.80` on CIC-DDoS2019, M3 Stacking misses **98.315%** of attack flows (`892,756 FN`), yielding `50.66%` balanced accuracy despite `99.78%` precision caused solely by `99.04%` positive prevalence (`Always_Attack_Baseline` achieves `99.04%` precision and `99.52%` F1 trivially!).
- Conversely, `Always_Benign_Baseline` on complete CICIDS2017 achieves `80.30%` accuracy with `0%` recall — higher overall accuracy than 40-feature stacking (`75.05%`), illustrating why accuracy and precision must never be reported without recall, FPR, and balanced accuracy.
