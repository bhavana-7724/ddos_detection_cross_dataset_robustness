# Issue 4 Closure Report: Data Dependence, 5 Distinct Phenomena & Strict-Split Forensics

**Status:** CLOSED

## 1. Disentanglement of 5 Separate Phenomena & Exact Rounding Note
1. **Exact Feature-Vector Recurrence:** Measured *post-H2 extraction & clipping, prior to deduplication*. In `BCCC`, `72.82%` of rows duplicate prior vectors; `max cluster = 131,983`. In `S0_Full` (70/15/15), **`77,887 / 105,117 = 74.0955%`** of Test feature vectors appear verbatim in Train (truncated `74.09%` in prior notes vs rounded `74.10%`; both now reconciled explicitly). In `S0_Match80k`, **`74,322 / 105,117 = 70.7041%`** (`70.70%`) match Train.
2. **Undirected Host-Pair Recurrence:** `97.97%` of `BCCC` random Test flows share a host pair with Train (`91.14%` for `80k`); `CICIDS Fri` has 1 single mixed host pair containing `100.0%` (`128,027`) of attacks.
3. **Label Ambiguity:** `1,586` exact conflicting feature-vector groups on BCCC span `397,995` flows (`56.79%`).
4. **Temporal Overlap:** Random splits overlap `267,694s` on BCCC (`S3` enforces zero overlap).
5. **Attack-Family Overlap:** `S4 Day-4` tests day-level shift cleanly; feature recurrence alone does not imply every match causes target leakage, and random-split inflation is explicitly framed as statistical dependence + potential memorisation rather than sole proof of leakage.

## 2. Deep Forensics of `S1_BCCC_FeatDisjoint` & `S3_BCCC_Chrono_Full` Threshold Paradoxes
(`04_DATA_DEPENDENCE/S1_S3_DEEP_FORENSICS.csv`)

| Scenario | Eval_Split | Model | Pos_Prev | Train_Pos_Prev | OOF_Pos_Prev | Meta_Intercept | Pos_Score_P10_P50_P90_Max | ROC_AUC | F1_at_0.50 | F1_at_0.20 | FPR_at_0.20 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| S1_Full | Val | CatBoost | 0.263875627560292 | 0.3124857589792036 | 0.3124857589792036 | -3.4257 | 0.0217/0.0217/0.9942/0.9966 | 0.732365808627525 | 0.5854212242539316 | 0.6167692462919988 | 4.184144185608636e-05 |
| S1_Full | Val | Stacking | 0.263875627560292 | 0.3124857589792036 | 0.3124857589792036 | -3.4257 | 0.1214/0.1214/0.9901/0.9965 | 0.7190950210643544 | 0.5988430326444676 | 0.6161269482354841 | 4.184144185608636e-05 |
| S1_Full | Val | RF | 0.263875627560292 | 0.3124857589792036 | 0.3124857589792036 | -3.4257 | 0.1747/0.1747/0.9992/1.0000 | 0.7192701723508775 | 0.5927857274836272 | 0.6201940496799389 | 4.184144185608636e-05 |
| S1_Full | Val | XGB | 0.263875627560292 | 0.3124857589792036 | 0.3124857589792036 | -3.4257 | 0.1234/0.1234/0.9989/0.9992 | 0.7256310620254106 | 0.5891772842352263 | 0.6198884571244488 | 4.184144185608636e-05 |
| S1_Full | Test | CatBoost | 0.7279170756867378 | 0.3124857589792036 | 0.3124857589792036 | -3.4257 | 0.3045/0.3045/0.3045/0.3045 | 0.9924362963545352 | 0.0 | 0.9971470142421353 | 0.0151246458346073 |
| S1_Full | Test | Stacking | 0.7279170756867378 | 0.3124857589792036 | 0.3124857589792036 | -3.4257 | 0.1040/0.1040/0.1040/0.1040 | 0.9924364633837393 | 0.0 | 0.0 | 0.0 |
| S1_Full | Test | RF | 0.7279170756867378 | 0.3124857589792036 | 0.3124857589792036 | -3.4257 | 0.1472/0.1472/0.1472/0.1472 | 0.9924364065425596 | 0.0 | 0.0 | 0.0 |
| S1_Full | Test | XGB | 0.7279170756867378 | 0.3124857589792036 | 0.3124857589792036 | -3.4257 | 0.2183/0.2183/0.2183/0.2183 | 0.9924363937299988 | 0.0 | 0.9971470142421353 | 0.0151246458346073 |
| S1_Match80k | Val | CatBoost | 0.263875627560292 | 0.3144875 | 0.3144875 | -3.3706 | 0.0476/0.0476/0.9938/0.9947 | 0.7305913390728727 | 0.5838137151594042 | 0.616908797417272 | 4.184144185608636e-05 |
| S1_Match80k | Val | Stacking | 0.263875627560292 | 0.3144875 | 0.3144875 | -3.3706 | 0.1047/0.1047/0.9902/0.9926 | 0.7211668720523906 | 0.5981388690050108 | 0.6159592941081452 | 4.184144185608636e-05 |
| S1_Match80k | Val | RF | 0.263875627560292 | 0.3144875 | 0.3144875 | -3.3706 | 0.1867/0.1867/0.9995/1.0000 | 0.7171693516984053 | 0.5912360751428454 | 0.6190821548007575 | 4.184144185608636e-05 |
| S1_Match80k | Val | XGB | 0.263875627560292 | 0.3144875 | 0.3144875 | -3.3706 | 0.0682/0.0682/0.9987/0.9989 | 0.7289867056144327 | 0.5890030261234741 | 0.6192212396511089 | 4.184144185608636e-05 |
| S1_Match80k | Test | CatBoost | 0.7279170756867378 | 0.3144875 | 0.3144875 | -3.3706 | 0.2247/0.2247/0.2247/0.2247 | 0.9924360948478944 | 0.0 | 0.9971470142421353 | 0.0151246458346073 |
| S1_Match80k | Test | Stacking | 0.7279170756867378 | 0.3144875 | 0.3144875 | -3.3706 | 0.2353/0.2353/0.2353/0.2353 | 0.9924362579168524 | 0.0 | 0.9971470142421353 | 0.0151246458346073 |
| S1_Match80k | Test | RF | 0.7279170756867378 | 0.3144875 | 0.3144875 | -3.3706 | 0.2588/0.2588/0.2588/0.2588 | 0.9924361768482848 | 0.0 | 0.9971470142421353 | 0.0151246458346073 |
| S1_Match80k | Test | XGB | 0.7279170756867378 | 0.3144875 | 0.3144875 | -3.3706 | 0.2823/0.2823/0.2823/0.2823 | 0.9924364151619188 | 0.0 | 0.9971470142421353 | 0.0151246458346073 |
| S3_BCCC_Chrono_Full | Test | CatBoost | 0.4659379548503096 | 0.3471677189062688 | 0.8716587697188413 | 0.7534 | 0.0252/0.6779/0.9867/0.9949 | 0.7963138588226707 | 0.676260122185738 | 0.6614382993761299 | 0.0046848002280054 |
| S3_BCCC_Chrono_Full | Test | Stacking | 0.4659379548503096 | 0.3471677189062688 | 0.8716587697188413 | 0.7534 | 0.7085/0.9854/0.9987/0.9987 | 0.7869027185065471 | 0.6356857782536747 | 0.705555808345088 | 0.3944138655836406 |

- **`S1_BCCC_FeatDisjoint` (`0.9924 AUC`, `0%@0.50`, `99.71%@0.20` for CatBoost vs `0%` Full Stacking / `99.71%` Match80k Stacking):** Because `StratifiedGroupKFold(n_splits=5)` isolates the giant `~131k`-flow attack feature cluster exclusively in Test (`Pos_Prev = 72.79%` vs Train `31.25%` / Val `26.39%`), all models output ONE uniform probability for that entire cluster: `CatBoost = 0.3045`, `XGB = 0.2183`, `RF = 0.1472`. All sit below `0.50` (`F1 = 0%`). At `Val_Calibrated = 0.20`, CatBoost & XGB jump to `99.71%` F1; however, `S1_Full Stacking` (`meta coef [3.29, 7.56, -2.83], intercept -3.43`) scores `0.1040 < 0.20` (`F1 = 0.0%`), whereas `S1_Match80k Stacking` (`[5.53, 3.63, -1.17], intercept -3.37`) scores `0.2353 >= 0.20` (`F1 = 99.71%`). It is a brittle single-cluster probability cliff.
- **`S3_BCCC_Chrono_Full` (`FPR = 100.0%` at `0.50`):** Expanding-window forward-time OOF folds see positive rates of `86.5% / 99.9% / 75.1%` (`OOF_Pos_Prev = 0.8717`) vs `Train_Pos_Prev = 0.3472`, shifting `meta_lr` intercept to **`+0.7534`**. Consequently even benign flows with near-zero base probabilities receive `P(Attack) >= 0.680 > 0.50` (`Neg P10 = 0.7017`), causing `100%` FPR until validation calibration shifts `tau` to `0.75`.
