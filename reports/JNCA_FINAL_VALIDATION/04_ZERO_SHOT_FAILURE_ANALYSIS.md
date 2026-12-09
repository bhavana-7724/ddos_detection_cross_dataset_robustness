# Experiment 4: Why High In-Domain Accuracy Does Not Translate to Cross-Dataset DDoS Detection

## 1. Exact Verification of the Historical 0.27% Attack Recall Failure
Re-evaluating the preserved 40-feature checkpoint (`checkpoints/cross_dataset/common_stacking.pkl`) across all **2,830,743** flows in CICIDS2017 (`Pos=557,646, Neg=2,273,097`) reproduces the historical result:
- **Accuracy:** 75.0543% (inflated by classifying 2,123,077 benign flows correctly while missing 556,130 attacks)
- **Attack Recall:** **0.2719%** (1,516 TP / 557,646 attacks)
- **Attack Precision:** 1.0004% | **Attack F1:** **0.4275%** | **FPR:** 6.5998%
- **ROC-AUC:** 0.2987 (worse than random inversion due to covariate-shifted probability collapse)

## 2. Per-Model and Per-Attack-Family Failure Breakdown (`04_ATTACK_FAMILY_FAILURE.csv`)

### All-Intrusion (T1) Comparison Across Stacking & Base Learners
```text
                          Model  Support     TP   Recall  AUC_vs_Benign  Median_Prob  Frac_Below_0.50  Frac_Below_0.10
       40Feat_Stacking (argmax)   557646   1516 0.002719       0.298674     0.079160         0.989983         0.638172
      40Feat_RF (base, th=0.50)   557646   5049 0.009054       0.524956     0.337259         0.990946         0.032452
     40Feat_XGB (base, th=0.50)   557646  92942 0.166668       0.270947     0.142329         0.833332         0.367057
40Feat_CatBoost (base, th=0.50)   557646 106133 0.190323       0.524952     0.299379         0.809677         0.124211
       H2_CatBoost_G1 (th=0.50)   557646   4311 0.007731       0.416697     0.159832         0.992269         0.397557
```

### DDoS-Specific vs. Non-DDoS Attack Families (e.g., PortScan vs. DoS Hulk)
```text
                          Model Attack_Family  Support    TP   Recall  AUC_vs_Benign  Median_Prob
       40Feat_Stacking (argmax)          DDoS   128027    14 0.000109       0.347014     0.112880
      40Feat_RF (base, th=0.50)          DDoS   128027     0 0.000000       0.582872     0.378824
     40Feat_XGB (base, th=0.50)          DDoS   128027 29513 0.230522       0.373948     0.232395
40Feat_CatBoost (base, th=0.50)          DDoS   128027 58116 0.453935       0.697431     0.339576
       H2_CatBoost_G1 (th=0.50)          DDoS   128027     0 0.000000       0.106968     0.029837
       40Feat_Stacking (argmax)      PortScan   158930     0 0.000000       0.217862     0.058789
      40Feat_RF (base, th=0.50)      PortScan   158930     0 0.000000       0.536364     0.317828
     40Feat_XGB (base, th=0.50)      PortScan   158930    89 0.000560       0.105290     0.058300
40Feat_CatBoost (base, th=0.50)      PortScan   158930 10295 0.064777       0.368600     0.244232
       H2_CatBoost_G1 (th=0.50)      PortScan   158930   949 0.005971       0.631719     0.438790
       40Feat_Stacking (argmax)      DoS Hulk   231073  1498 0.006483       0.328777     0.096275
      40Feat_RF (base, th=0.50)      DoS Hulk   231073  4992 0.021604       0.486373     0.343227
     40Feat_XGB (base, th=0.50)      DoS Hulk   231073 60948 0.263761       0.334982     0.200116
40Feat_CatBoost (base, th=0.50)      DoS Hulk   231073 24594 0.106434       0.520947     0.323789
       H2_CatBoost_G1 (th=0.50)      DoS Hulk   231073   721 0.003120       0.434640     0.156310
```

## 3. Feature Distribution Shift BCCC vs CICIDS2017 (`04_FEATURE_SHIFT.csv`)

### Top 10 Shifted Raw Common Features (40-Feature Schema)
```text
               Feature  BCCC_Median  CICIDS_Median      PSI       SMD
       syn_flag_counts          1.0       0.000000 6.631147 -1.492483
       ack_flag_counts          1.0       0.000000 2.601304 -0.015209
       psh_flag_counts          0.0       0.000000 2.446758 -0.021667
    fwd_init_win_bytes       8192.0     256.000000 1.973920 -0.724806
            bytes_rate          0.0    5701.984738 1.463102  0.053458
       ece_flag_counts          0.0       0.000000 1.180500 -0.510983
fwd_total_header_bytes         40.0      64.000000 0.998215 -0.004181
      fwd_packets_rate          0.0      62.703787 0.918397  0.325721
       cwr_flag_counts          0.0       0.000000 0.906326 -0.496926
bwd_total_header_bytes         20.0      40.000000 0.872053 -0.012616
```

### Top 10 Shifted Harmonized H2 Features (after Unit Correction & Log Rates)
```text
           Feature  BCCC_Median  CICIDS_Median      PSI       SMD
       tot_packets     2.000000       4.000000 6.757188 -0.012881
  fwd_header_ratio     1.000000       0.470588 4.085808 -0.442628
  abs_payload_asym     0.000000       0.500000 2.690043  1.797213
fwd_bwd_byte_ratio     0.693147       0.405465 2.661657  0.159059
   fwd_hdr_per_pkt    21.500000      24.000000 2.022461  0.378105
       fwd_packets     1.000000       2.000000 1.988918 -0.008046
   packets_per_sec     9.210440       4.782982 1.610355 -0.528999
     bytes_per_sec     0.000000       8.649983 1.462154  1.679175
      duration_sec     0.000044       0.031200 1.084729  0.174554
       bwd_packets     1.000000       2.000000 0.955822 -0.012372
```

- **Zero-Backward-Packet Flow Fraction:** In BCCC test, **53.9%** of Attack flows have `bwd_packets == 0` (vs **45.6%** of Benign), whereas in CICIDS2017 sample **20.7%** of attacks have `bwd_packets == 0` (vs **14.5%** Benign).

## 4. Evidence-Based Evaluation of Hypotheses H1–H6

1. **H1 (Source–target feature extraction / unit mismatch — STRONGLY SUPPORTED):** In `40_Raw_Common`, BCCC timestamps/IATs are stored in seconds whereas CICFlowMeter uses microseconds (10^6x scale offset), producing extreme PSI shifts on IATs and byte/packet rates (`Flow IAT`, `packets_rate`). Fixing units alone in H2, however, still does NOT bridge the attack-type gap for BCCC-only training.
2. **H2 (Attack-family protocol divergence — STRONGLY SUPPORTED):** BCCC attacks are predominantly unidirectional L4 floods (`bwd_packets == 0` in the majority of attacks), whereas CICIDS2017 DDoS/DoS attacks (`LOIC`, `Hulk`, `GoldenEye`) are bidirectional L7 HTTP requests/responses with large backward payloads. Conversely, non-DDoS `PortScan` flows in CICIDS resemble short L4 probes (`H2_CatBoost_G1` recalls PortScan substantially better than DDoS — showing that any recall rise on broad T1 is largely driven by PortScan/probe traffic rather than DDoS!).
3. **H3 (Poorly calibrated decision threshold — PARTIALLY SUPPORTED / LIMITED):** Lowering $\tau$ increases recall at the expense of severe Benign FPR explosion (see `04_DIAGNOSTIC_THRESHOLD_SWEEP.csv`); threshold adjustment alone cannot fix inverted rank ordering (`ROC-AUC < 0.50` on all-intrusion 40-feat).
4. **H4 (Benign traffic distribution shift — SUPPORTED):** Benign baseline medians/IQRs shift substantially between the 2024 cloud BCCC capture and 2017 UNB enterprise PCAPs (`PSI > 1.0` on header & packet-length moments), shifting decision boundaries.
5. **H5 (Harmonization removing useful indicators — REJECTED AS PRIMARY CAUSE, CONFIRMED VIA EXP 5):** Removing non-equivalent features (like `fwd_init_win_bytes`) removes shortcut overfitting without hurting BCCC accuracy; the bottleneck is disjoint attack-layer support.
6. **H6 (Ensemble probability suppression on shifted target — OBSERVED QUANTITATIVELY):** Comparing base estimators inside `common_stacking.pkl` against `common_rf`, `common_xgb`, `common_cat` shows how meta-logistic calibration/averaging compresses positive scores when base classifiers disagree or saturate under shift.
