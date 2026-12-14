# Correction 1: Expanded External & Pre-Frozen Blind Campaign Evaluation Report

**Total External Flows Evaluated:** 74,621,936 across 22 files.

## 1. Exposure Separation Summary
- **Previously Examined (Not Blind):** CIC-DDoS2019 `Portmap.csv` + `UDPLag.csv` (916,859 valid flows).
- **Expanded CIC-DDoS2019:** Day `03-11` new files + Day `01-12` full archive files (streamed cleanly via chunked ZIP reader).
- **Pre-Frozen Blind Campaign:** CSE-CIC-IDS2018 AWS Open Data (`Thursday-15-02-2018`, `Friday-16-02-2018`, `Wednesday-21-02-2018` DoS/DDoS + Benign captures; plus `Wednesday-14-02-2018` BruteForce negative control kept separate).

## 2. Frozen M3 Stacking (`tau* = 0.80`) Across Pooled Targets
| Pool_ID                               |   Total_Flows |   Benign_Support |   Attack_Support |   Attack_Recall |   Attack_Precision |   Attack_F1 |   Balanced_Accuracy |        FPR |   ROC_AUC |   Average_Precision |
|:--------------------------------------|--------------:|-----------------:|-----------------:|----------------:|-------------------:|------------:|--------------------:|-----------:|----------:|--------------------:|
| CICDDoS2019_PrevExamined_2File        |        916859 |             8802 |           908057 |      0.0168503  |          0.997848  | 0.0331409   |            0.506551 | 0.00374915 |  0.712588 |            0.993625 |
| CICDDoS2019_Day03_11_NewOnly          |      19447666 |            48163 |         19399503 |      0.00591402 |          0.998633  | 0.0117584   |            0.501327 | 0.00325976 |  0.780244 |            0.998327 |
| CICDDoS2019_Day03_11_All              |      20364525 |            56965 |         20307560 |      0.00640303 |          0.998541  | 0.0127245   |            0.501534 | 0.00333538 |  0.775236 |            0.997922 |
| CICDDoS2019_Day01_12_All              |      50063112 |            56863 |         50006249 |      3.9995e-08 |          0.0186916 | 7.99898e-08 |            0.499077 | 0.00184654 |  0.694614 |            0.998231 |
| CICDDoS2019_Expanded_All              |      70427637 |           113828 |         70313809 |      0.00184931 |          0.997736  | 0.00369178  |            0.499629 | 0.00259163 |  0.755249 |            0.998265 |
| CSE_CIC_IDS2018_Blind_DoS_DDoS_Pooled |       3145724 |          1803682 |          1342042 |      0.104232   |          0.995077  | 0.188699    |            0.551924 | 0.00038366 |  0.562317 |            0.569972 |
| CSE_CIC_IDS2018_BruteForce_NegControl |       1048575 |           667626 |           380949 |      0.507653   |          0.99607   | 0.672542    |            0.753255 | 0.00114286 |  0.693396 |            0.703401 |

## 3. All Frozen Models on Expanded & Blind Pools (Val_Selected Thresholds)
| Pool_ID                               | Model_ID                    |   Threshold |   Attack_Recall |   Attack_Precision |   Attack_F1 |   Balanced_Accuracy |         FPR |   ROC_AUC |
|:--------------------------------------|:----------------------------|------------:|----------------:|-------------------:|------------:|--------------------:|------------:|----------:|
| CICDDoS2019_Expanded_All              | Frozen_M3_Stacking          |        0.8  |      0.00184931 |           0.997736 |  0.00369178 |            0.499629 | 0.00259163  |  0.755249 |
| CICDDoS2019_Expanded_All              | G1_MixedM3_Stacking         |        0.8  |      0.00184927 |           0.997874 |  0.00369169 |            0.499708 | 0.0024335   |  0.621837 |
| CICDDoS2019_Expanded_All              | G5_JitterAug_Stacking       |        0.8  |      0.00184918 |           0.998204 |  0.00369152 |            0.499897 | 0.00205573  |  0.699924 |
| CICDDoS2019_Expanded_All              | G7_RobustnessBlend          |        0.8  |      0.0018492  |           0.998533 |  0.00369156 |            0.500086 | 0.00167797  |  0.66407  |
| CICDDoS2019_Expanded_All              | M3_RandomForest             |        0.5  |      0.00185166 |           0.997686 |  0.00369645 |            0.499599 | 0.00265313  |  0.65611  |
| CICDDoS2019_Expanded_All              | M3_XGBoost                  |        0.55 |      0.00202706 |           0.997851 |  0.00404589 |            0.499665 | 0.00269705  |  0.413093 |
| CICDDoS2019_Expanded_All              | M3_CatBoost                 |        0.5  |      0.00253582 |           0.996669 |  0.00505876 |            0.49865  | 0.00523597  |  0.453795 |
| CICDDoS2019_Expanded_All              | M3_LightGBM                 |        0.5  |      0.0021438  |           0.99701  |  0.00427841 |            0.499086 | 0.0039709   |  0.462646 |
| CICDDoS2019_Expanded_All              | M3_SoftVoting               |        0.5  |      0.00186824 |           0.99729  |  0.00372949 |            0.499366 | 0.00313631  |  0.573109 |
| CICDDoS2019_Expanded_All              | M3_LogisticRegression       |        0.75 |      0.00242092 |           0.943807 |  0.00482945 |            0.456692 | 0.0890378   |  0.108563 |
| CICDDoS2019_Expanded_All              | M3_IsolationForest_Raw      |        0.55 |      0.781618   |           0.999939 |  0.877402   |            0.876006 | 0.0296061   |  0.886765 |
| CICDDoS2019_Expanded_All              | M3_IsolationForest_Quantile |        0.75 |      0.900728   |           0.999894 |  0.947724   |            0.920819 | 0.0590892   |  0.887712 |
| CICDDoS2019_Expanded_All              | Baseline_Always_Benign      |      nan    |      0          |         nan        |  0          |            0.5      | 0           |  0.5      |
| CICDDoS2019_Expanded_All              | Baseline_Always_Attack      |      nan    |      1          |           0.998384 |  0.999191   |            0.5      | 1           |  0.5      |
| CSE_CIC_IDS2018_Blind_DoS_DDoS_Pooled | Frozen_M3_Stacking          |        0.8  |      0.104232   |           0.995077 |  0.188699   |            0.551924 | 0.00038366  |  0.562317 |
| CSE_CIC_IDS2018_Blind_DoS_DDoS_Pooled | G1_MixedM3_Stacking         |        0.8  |      0.104237   |           0.996978 |  0.188741   |            0.552001 | 0.000235075 |  0.495292 |
| CSE_CIC_IDS2018_Blind_DoS_DDoS_Pooled | G5_JitterAug_Stacking       |        0.8  |      0.104269   |           0.930808 |  0.18753    |            0.549251 | 0.00576709  |  0.349437 |
| CSE_CIC_IDS2018_Blind_DoS_DDoS_Pooled | G7_RobustnessBlend          |        0.8  |      0.104234   |           0.978689 |  0.188403   |            0.551273 | 0.00168877  |  0.42599  |
| CSE_CIC_IDS2018_Blind_DoS_DDoS_Pooled | M3_RandomForest             |        0.5  |      0.104262   |           0.977573 |  0.188427   |            0.551241 | 0.00177969  |  0.493323 |
| CSE_CIC_IDS2018_Blind_DoS_DDoS_Pooled | M3_XGBoost                  |        0.55 |      0.10424    |           0.923217 |  0.187329   |            0.548895 | 0.00645069  |  0.592024 |
| CSE_CIC_IDS2018_Blind_DoS_DDoS_Pooled | M3_CatBoost                 |        0.5  |      0.104237   |           0.944303 |  0.187749   |            0.549831 | 0.00457453  |  0.674539 |
| CSE_CIC_IDS2018_Blind_DoS_DDoS_Pooled | M3_LightGBM                 |        0.5  |      0.104245   |           0.838333 |  0.185432   |            0.544644 | 0.0149577   |  0.518175 |
| CSE_CIC_IDS2018_Blind_DoS_DDoS_Pooled | M3_SoftVoting               |        0.5  |      0.104234   |           0.990694 |  0.188622   |            0.551753 | 0.00072851  |  0.521947 |
| CSE_CIC_IDS2018_Blind_DoS_DDoS_Pooled | M3_LogisticRegression       |        0.75 |      0.214487   |           0.395575 |  0.278155   |            0.485319 | 0.243849    |  0.575044 |
| CSE_CIC_IDS2018_Blind_DoS_DDoS_Pooled | M3_IsolationForest_Raw      |        0.55 |      0.00128908 |           0.122141 |  0.00255123 |            0.497198 | 0.00689368  |  0.190811 |
| CSE_CIC_IDS2018_Blind_DoS_DDoS_Pooled | M3_IsolationForest_Quantile |        0.75 |      0.00486348 |           0.250192 |  0.00954149 |            0.497009 | 0.010845    |  0.190811 |
| CSE_CIC_IDS2018_Blind_DoS_DDoS_Pooled | Baseline_Always_Benign      |      nan    |      0          |         nan        |  0          |            0.5      | 0           |  0.5      |
| CSE_CIC_IDS2018_Blind_DoS_DDoS_Pooled | Baseline_Always_Attack      |      nan    |      1          |           0.426624 |  0.598089   |            0.5      | 1           |  0.5      |