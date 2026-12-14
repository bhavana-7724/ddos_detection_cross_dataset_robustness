# Correction 3: Independent Verification & Explanation of Below-Chance ROC-AUC (0.2987)

## 1. Mathematical Meaning of ROC-AUC = 0.298674
The ROC-AUC equals the Mann--Whitney pairwise ranking probability $\mathrm{AUC}(s) = P(s_{\text{attack}} > s_{\text{benign}}) + \frac{1}{2}P(s_{\text{attack}} = s_{\text{benign}})$.
- On CICIDS2017 ($N=2,830,743$), the historical 40-feature stack yields $\mathrm{AUC}=0.298674$ independently verified identically by `sklearn.metrics.roc_auc_score` and explicit `scipy.stats.rankdata` Mann--Whitney calculation (`max |diff| < 1e-12`).
- This does **not** mean accuracy is 29.87% (accuracy is 75.05%); it means randomly chosen attack flows outrank randomly chosen benign flows in only **29.87%** of pairs (and trail benign flows in **70.13%** of pairs).
- For inverted scores $1-s$, $\mathrm{AUC}(1-s) = 1 - \mathrm{AUC}(s) = 0.701326$ exactly; score inversion is a purely diagnostic check and is never applied to manipulate target performance.

## 2. Positive-Class Orientation & Alignment Audit
- Identity $P(\mathrm{Attack}) + P(\mathrm{Suspicious}) = 1 - P(\mathrm{Benign})$ holds with `max |diff| = 3.33e-16` on BCCC Test and `2.64e-16` across all 2.83M CICIDS2017 flows.
- Internal BCCC Test AUC for the exact same checkpoint is `0.982757`, proving training labels and prediction indices were not inverted.

## 3. Controlled Base-Learner & Meta-Learner Ablation Results
| Configuration                        |   BCCC_Internal_AUC |   CICIDS2017_External_AUC |   CICIDS2017_External_AP |   Benign_Median |   Attack_Median |
|:-------------------------------------|--------------------:|--------------------------:|-------------------------:|----------------:|----------------:|
| RF_Embedded                          |            0.98225  |                  0.524957 |                 0.199862 |       0.314078  |       0.337259  |
| XGB_Embedded                         |            0.981882 |                  0.252331 |                 0.127135 |       0.380392  |       0.0945797 |
| CatBoost_Embedded                    |            0.977414 |                  0.524952 |                 0.232808 |       0.294258  |       0.299379  |
| SoftVoting_RF_CAT                    |            0.981187 |                  0.517329 |                 0.223839 |       0.299845  |       0.321483  |
| SoftVoting_RF_XGB                    |            0.982686 |                  0.300905 |                 0.134285 |       0.36885   |       0.216463  |
| SoftVoting_XGB_CAT                   |            0.980359 |                  0.314987 |                 0.136455 |       0.37701   |       0.208432  |
| SoftVoting_Full_RF_XGB_CAT           |            0.981762 |                  0.341164 |                 0.141833 |       0.373267  |       0.247141  |
| SoftVoting_ValWeighted_RF_XGB_CAT    |            0.981789 |                  0.335349 |                 0.140073 |       0.371209  |       0.240691  |
| Stacking_OOF_RF_CAT_NoXGB            |            0.982401 |                  0.476193 |                 0.182884 |       0.0968202 |       0.103943  |
| Stacking_OOF_RF_XGB_NoCAT            |            0.982778 |                  0.299809 |                 0.134086 |       0.213469  |       0.0810908 |
| Stacking_OOF_XGB_CAT_NoRF            |            0.98111  |                  0.274561 |                 0.130324 |       0.297144  |       0.0559144 |
| Stacking_OOF_Full_Refit              |            0.982759 |                  0.298022 |                 0.133768 |       0.213634  |       0.079299  |
| Historical_Stacking_Full_Checkpoint  |            0.98277  |                  0.298674 |                 0.133913 |       0.210122  |       0.0791596 |
| Historical_Stacking_BCCC_IsotonicCal |            0.982757 |                  0.302631 |                 0.139163 |       0.235869  |       0.127216  |

## 4. Key Mechanistic Takeaways
- Embedded XGBoost suffers severe ranking inversion (`AUC = 0.2523`, Benign median `0.3804` vs Attack median `0.0946`).
- Yet removing XGBoost and refitting 3-class LogisticRegression Stacking (`RF + CatBoost`) still falls below chance (`AUC = 0.4762`, vs `0.5173` for `RF + CatBoost` Equal Soft Voting), showing that linear meta-combination over miscalibrated source probabilities amplifies domain-shift ranking degradation alongside XGBoost.
- Monotonic source-only isotonic calibration (`fit on BCCC Val` only) changes ties cleanly without repairing reversed target ordering (`BCCC Val` cannot reverse unseen target ranking).