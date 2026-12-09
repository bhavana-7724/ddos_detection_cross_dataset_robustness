# Experiment 2: Model-Selection Audit and Validation-Only Protocol

## 1. Provenance Audit of Prior M3 CatBoost Selection

Inspection of `src/paper_final/execute_final_pipeline.py` (lines 510–545) confirms that the prior selection of `M3_CatBoost` (`Multi_Objective_Score = 0.7258`) **was NOT purely validation-only**: its composite objective directly incorporated `h_f1_clean` computed on `(X_bccc_te, X_cic_te)`, `mean_fpr` on both held-out test sets, and `m_wed['F1']` on the CICIDS2017 Wednesday DoS set.
- Accordingly, in compliance with scientific reporting standards, the prior `PAPER_FINAL` M3 selection is explicitly classified as **EXPLORATORY / TEST-EXPOSED** and preserved separately for provenance.

## 2. Historical Benchmark Preserved (`reports/PAPER_FINAL/metrics/MODEL_SELECTION_BENCHMARK.csv`)

```text
       Model_ID  Harmonic_Mean_F1_Clean  Harmonic_Mean_F1_Corrupt  Wednesday_Untouched_F1  Multi_Objective_Score
    M2_CatBoost                0.948231                  0.450461                0.002078               0.709980
    M3_CatBoost                0.947542                  0.500650                0.001968               0.725828
    M4_CatBoost                0.948231                  0.450461                0.002078               0.710284
M3_RandomForest                0.949721                  0.424254                0.000219               0.680418
     M3_XGBoost                0.948478                  0.488736                0.000328               0.717618
  M3_SoftVoting                0.948570                  0.472120                0.000329               0.689203
```

## 3. Corrected Validation-Only Selection Protocol (`02_MODEL_COMPARISON.csv`)

Using strictly Training and Validation sets (zero test labels and zero Wednesday DoS flows), seven candidates were ranked under the pre-declared validation-only objective:
$$S_{\text{val}} = 0.25 H_{\text{clean}}^{\text{val}} + 0.20 \min(F_{1,\text{BCCC}}^{\text{val}}, F_{1,\text{CICIDS}}^{\text{val}}) + 0.25 H_{\sigma=0.05}^{\text{val}} + 0.20 (1 - \overline{\text{FPR}}^{\text{val}}) + 0.10 \text{ComplexityScore}$$

```text
       Model_ID  Val_Harmonic_F1_Clean  Val_Worst_Domain_F1  Val_Harmonic_F1_Corrupt_s05  Val_Only_Selection_Score  BCCC_Test_F1_th50  CICIDS_Test_F1_th50  Selected_By_Val_Only
    M3_Stacking               0.948906             0.903290                     0.686178                  0.847364           0.902738             0.999245                  True
    M3_CatBoost               0.947381             0.900763                     0.500650                  0.836396           0.901182             0.998932                 False
    M2_CatBoost               0.947944             0.901738                     0.483201                  0.832486           0.901628             0.998984                 False
    M4_CatBoost               0.947944             0.901738                     0.483201                  0.830992           0.901628             0.998984                 False
     M3_XGBoost               0.948541             0.902820                     0.488736                  0.829282           0.902750             0.999088                 False
  M3_SoftVoting               0.948600             0.902883                     0.472120                  0.799336           0.902874             0.999140                 False
M3_RandomForest               0.949932             0.905173                     0.424254                  0.790374           0.904876             0.999245                 False
```

**Validation-Only Winner:** `M3_Stacking` (Validation Score = `0.8474`, validation-calibrated threshold $\tau^* = 0.80$, frozen SHA-256 = `5f50c17728c71a2e...`).

**Important Qualification:** Because the random-split `BCCC_Test` and `CICIDS_Friday_Test` partitions were previously inspected in earlier iterations, those columns are explicitly labeled **Development-Exposed Benchmarks**. True unbiased generalization is assessed strictly via our frozen model on the unseen Capture-Day 4 holdout, IP-pair holdout, and the independent CIC-DDoS2019 third dataset (Experiment 3).
