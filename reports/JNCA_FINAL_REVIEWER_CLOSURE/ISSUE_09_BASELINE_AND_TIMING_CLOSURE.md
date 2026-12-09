# Issue 9 Closure Report: Contemporary Baselines, Clean Timing Benchmark & Literature Audit

**Status:** CLOSED

## 1. Clean Uninterrupted Timing Benchmark (`09_BASELINES_AND_TIMING/CLEAN_TIMING_BENCHMARK.csv`)
The earlier `phase9` benchmark suffered an idle system sleep inflating wall-clock timings (`RF = 1099.65s`, `SoftVoting = 1129.81s`, `Stacking = 1171.30s`). Rerunning all 9 baselines uninterruptedly on identical M3 (`80k`) training data (`n_jobs=4` during fit, `n_jobs=1` latency evaluation) yields accurate timings:

| Model_ID | Description | Train_Pop | Val_Selected_Threshold | Train_Time_s | Inf_Latency_us_per_flow | Model_Size_KB | Rep_H_F1_0.50 | Rep_H_F1_ValSel | Ext19_AUC | Ext19_Recall_0.50 | Ext19_Recall_ValSel | Ext19_BalAcc_ValSel |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 01_LogisticRegression | StandardScaler + LR (C=1.0, max_iter=1000) | M3 (80k) | 0.75 | 1.56 | 0.8 | 2.4 | 0.911362 | 0.862171 | 0.465755 | 0.050034 | 0.016699 | 0.475914 |
| 02_RandomForest | RF (100 trees, depth=15, min_samples_split=10) | M3 (80k) | 0.5 | 4.962 | 11.65 | 5642.1 | 0.950033 | 0.950033 | 0.656575 | 0.016921 | 0.016921 | 0.506415 |
| 03_XGBoost | XGBoost (100 trees, depth=6, lr=0.1) | M3 (80k) | 0.55 | 1.303 | 1.71 | 237.6 | 0.94843 | 0.948378 | 0.567986 | 0.016971 | 0.01697 | 0.506781 |
| 04_CatBoost | CatBoost (100 iter, depth=6, l2=5) | M3 (80k) | 0.5 | 4.497 | 0.77 | 118.9 | 0.948037 | 0.948037 | 0.488347 | 0.025808 | 0.025808 | 0.509609 |
| 05_LightGBM | LightGBM (100 trees, num_leaves=31, lr=0.1) | M3 (80k) | 0.5 | 1.934 | 14.29 | 343.0 | 0.95002 | 0.95002 | 0.519057 | 0.016923 | 0.016923 | 0.506189 |
| 06_IsolationForest_BenignOnly | IsolationForest (100 trees, benign-only 40k) | M3 Benign Only (40k) | 0.75 | 1.011 | 6.4 | 990.3 | 0.019597 | 0.004096 | 0.682326 | 0.369579 | 0.338811 | 0.632539 |
| 07_ClassWeighted_XGBoost | Class-Weighted XGBoost (balanced sample weights) | M3 (80k) | 0.55 | 1.362 | 1.93 | 237.6 | 0.94843 | 0.948378 | 0.567986 | 0.016971 | 0.01697 | 0.506781 |
| 08_SoftVoting_RF_XGB_CAT | Soft Voting (RF+XGB+CatBoost M3) | M3 (80k) | 0.5 | 9.081 | 17.7 | 5998.5 | 0.948872 | 0.948872 | 0.598631 | 0.016974 | 0.016974 | 0.506385 |
| 09_Stacking_3FoldOOF | Stacking (RF+XGB+CAT + 3-fold OOF LogisticRegression) | M3 (80k) | 0.8 | 32.0 | 19.52 | 5999.0 | 0.948515 | 0.949771 | 0.632391 | 0.017045 | 0.01685 | 0.506551 |

## 2. Class Weighting vs. Resampling (`CLASS_WEIGHTING_VS_RESAMPLING.csv`)
Across `IMB_01` through `IMB_06`, balancing BCCC with CICIDS2017 (`M2` uniform / `M3` domain x class balanced) raises `CICIDS_Fri F1` from `0.00%` (`BCCC-only`) to `99.92%`, while external `CIC-DDoS2019` recall remains `<= 2.5%` under all weighting and undersampling configurations.

## 3. Literature Verification (`10_LITERATURE_AND_NOVELTY/`)
Verified `Tawalbeh et al. (2026)` directly from `Research_Paper.pdf` (pp. 3–28: 273->50 feature selection on BCCC-2024, RF 95% accuracy / 94% precision, LightGBM/CatBoost/DT ~93%, XGBoost 92%, random-split protocol only) alongside verified DOIs across all `10` comparative entries (`Shafi 2024`, `Le 2025`, `Bocu & Iavich 2024`, `Elangovan 2026`, `Sarhan 2022`, `Engelen 2021`, `Arp 2022`).
