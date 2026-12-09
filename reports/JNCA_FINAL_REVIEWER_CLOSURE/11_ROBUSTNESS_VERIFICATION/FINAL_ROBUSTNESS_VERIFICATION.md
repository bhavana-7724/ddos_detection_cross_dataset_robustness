# Section 15 Final Additional Robustness Verification Report

**Status:** VERIFIED (`seeds = [42, 123, 2026]` on held-out `BCCC_Test`, `CICIDS_Fri_Test`, and `CIC-DDoS2019`)

## 1. Validation-Selected Thresholds (Selected Strictly Pre-Test on `BCCC_Val + CICIDS_Fri_Val`)
Individual classifier comparison on Validation identified **`M3_RF` (`Val H-F1 = 0.950215` @ `tau=0.50`)** over `M3_XGB` (`0.948789` @ `0.55`) and `M3_CatBoost` (`0.948056` @ `0.50`).

| Model | Val_Selected_Tau | Val_Harmonic_F1 | Val_Mean_FPR |
| --- | --- | --- | --- |
| Frozen_M3_Stacking | 0.8 | 0.9495714592019806 | 0.0085163377144753 |
| G1_MixedM3_Stacking | 0.8 | 0.9499453072488976 | 0.0073385384243818 |
| G5_JitterAug_Stacking | 0.8 | 0.9485249999542604 | 0.0081272734381325 |
| G7_RobustnessBlend | 0.8 | 0.9496967583495 | 0.0069314973192598 |
| M3_RF | 0.5 | 0.9502153252023804 | 0.0090828785961747 |

## 2. Section 15.6 Required Summary Comparison Table (All Models at Own Validation-Selected Thresholds)

| Model | Val_Selected_Threshold | Clean_Test_H_F1 | Mean_All_Corrupt_H_F1 | Mean_Degradation_pp | Gauss_s05_H_F1 | TypeAware_s05_H_F1 | External_Clean_Recall_Pct | External_Clean_BalAcc_Pct | External_Clean_ROC_AUC |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Frozen_M3_Stacking | 0.8 | 0.9496129859009466 | 0.7881990723654765 | 16.141391353547007 | 0.382123331597628 | 0.8605999020511331 | 1.6850263805025456 | 50.65505579420492 | 0.7001114036841861 |
| G1_MixedM3_Stacking | 0.8 | 0.9497709535881276 | 0.7908891955594264 | 15.88817580287013 | 0.4019175283262901 | 0.8516002083444421 | 1.6850263805025456 | 50.65505579420492 | 0.6323913628460218 |
| G5_JitterAug_Stacking | 0.8 | 0.9484128592620876 | 0.9000330271198398 | 4.837983214224795 | 0.9451026859092028 | 0.897436533689667 | 1.6848061300116624 | 50.69470935902991 | 0.7000853704239804 |
| G7_RobustnessBlend | 0.8 | 0.9494004867446308 | 0.8241800866731148 | 12.522040007151602 | 0.6015837736251535 | 0.878053373338194 | 1.6850263805025456 | 50.7061805385812 | 0.6581459216664135 |
| M3_RF | 0.5 | 0.9500332083112208 | 0.7985536272306107 | 15.14795810806101 | 0.4178708428844203 | 0.9013484814831482 | 1.692074396210811 | 50.64153822060029 | 0.6565754134927028 |

## 3. Key Findings Across All Corruption Operators (`SEC15_ROBUSTNESS_FULL_GRID.csv`)
1. **Gaussian Post-Feature Noise Sensitivity:** `Frozen_M3_Stacking`, `G1`, and `M3_RF` suffer catastrophic F1 collapse under even moderate Gaussian noise (`sigma=0.05` drops `Frozen_M3` to `38.21%` and `M3_RF` to `41.79%` H-F1), whereas train-time source jitter augmentation (**`G5_JitterAug_Stacking`**) retains **`94.51%`** H-F1 at `sigma=0.05` (`-0.33 pp`) and `90.00%` mean across all 17 corruption conditions (`-4.84 pp` mean degradation vs `-16.14 pp` for Frozen M3).
2. **Threshold Sensitivity in `G7`:** At diagnostic `tau=0.50`, `G7_RobustnessBlend` achieves `94.45%` under `Gauss sigma=0.05`; at `tau_val=0.80`, averaging with unaugmented `G1` pulls boundary predictions below `0.80` (`60.16%`).
3. **Type-Aware vs. Gaussian Scale Non-Equivalence:** Under physically valid primitive corruption (`sigma=0.05`), all five models retain `85.16%–90.13%` H-F1.
4. **Zero Transfer Improvement Under Robustness Regularisation:** Crucially, **neither `G5` (`1.685%` Recall, `50.69%` BalAcc) nor `G7` (`1.685%` Recall, `50.71%` BalAcc) nor `M3_RF` (`1.692%` Recall, `50.64%` BalAcc) overcomes CIC-DDoS2019 domain shift**, proving local corruption robustness and cross-dataset generalisation remain orthogonal challenges.
