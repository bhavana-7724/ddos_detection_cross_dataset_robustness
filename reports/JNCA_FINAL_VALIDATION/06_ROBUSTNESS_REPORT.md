# Experiment 6: Realistic Robustness, Prior Shift, and Statistical Uncertainty

## 1. Original Post-Feature Noise vs. Type-Aware Physical Perturbation
```text
Severity_Label  BCCC_F1_Mean  BCCC_FPR_Mean  CICIDS_F1_Mean  CICDDoS19_F1_Mean  CICDDoS19_BalAcc_Mean
     sigma=0.0      0.902738       0.031091        0.999245           0.033564               0.505817
    sigma=0.01      0.679635       0.016737        0.934159           0.035411               0.506655
    sigma=0.05      0.583147       0.011251        0.834758           0.033534               0.505904
     sigma=0.1      0.517354       0.009654        0.780912           0.031402               0.505032
     sigma=0.2      0.430820       0.009519        0.724118           0.028056               0.503735
     sigma=0.5      0.300418       0.010869        0.623704           0.021533               0.498735
```

### Type-Aware Physically Consistent Jitter (`06_ROBUSTNESS_TYPE_AWARE.csv`)
```text
Severity_Label  BCCC_F1_Mean  BCCC_FPR_Mean  CICIDS_F1_Mean  CICDDoS19_F1_Mean  CICDDoS19_BalAcc_Mean
     sigma=0.0      0.902738       0.031091        0.999245           0.033564               0.505817
    sigma=0.01      0.879287       0.040422        0.999158           0.033561               0.505609
    sigma=0.05      0.795319       0.047004        0.999097           0.033436               0.505558
     sigma=0.1      0.725523       0.047209        0.997558           0.033442               0.504937
     sigma=0.2      0.643711       0.041949        0.989709           0.035618               0.503860
     sigma=0.5      0.494802       0.076449        0.885870           0.062459               0.506359
```

## 2. MCAR Individual Missingness vs. Semantic Feature-Group Masking
```text
                      Protocol Severity_Label  BCCC_F1_Mean  CICIDS_F1_Mean  CICDDoS19_F1_Mean
MCAR_Individual_Median_Imputed           p=0%      0.902738        0.999245           0.033564
MCAR_Individual_Median_Imputed           p=5%      0.888741        0.998749           0.034313
MCAR_Individual_Median_Imputed          p=10%      0.874372        0.996553           0.034895
MCAR_Individual_Median_Imputed          p=20%      0.841320        0.979120           0.034101
MCAR_Individual_Median_Imputed          p=30%      0.799112        0.936904           0.029675
Semantic_Feature_Group_Masking           p=0%      0.902738        0.999245           0.033564
Semantic_Feature_Group_Masking           p=5%      0.886580        0.989376           0.031359
Semantic_Feature_Group_Masking          p=10%      0.869581        0.979971           0.029588
Semantic_Feature_Group_Masking          p=20%      0.832935        0.960886           0.026982
Semantic_Feature_Group_Masking          p=30%      0.790818        0.940219           0.025143
```

## 3. Operational Precision Under Attack Prevalence Shift (1% to 40%)
```text
            Domain  Attack_Prevalence  Observed_Base_TPR  Observed_Base_FPR  Analytic_Projected_Precision  Empirical_Precision_Mean  Empirical_F1_Mean
         BCCC_Test               0.01           0.859471           0.031091                      0.218281                  0.217497           0.349045
         BCCC_Test               0.05           0.859471           0.031091                      0.592659                  0.585282           0.698899
         BCCC_Test               0.10           0.859471           0.031091                      0.754394                  0.747863           0.802388
         BCCC_Test               0.20           0.859471           0.031091                      0.873594                  0.869807           0.865713
         BCCC_Test               0.40           0.859471           0.031091                      0.948531                  0.947608           0.901152
CICIDS_Friday_Test               0.01           0.998906           0.000546                      0.948685                  0.950718           0.973149
CICIDS_Friday_Test               0.05           0.998906           0.000546                      0.989726                  0.991073           0.995020
CICIDS_Friday_Test               0.10           0.998906           0.000546                      0.995107                  0.995682           0.997421
CICIDS_Friday_Test               0.20           0.998906           0.000546                      0.997819                  0.998003           0.998584
CICIDS_Friday_Test               0.40           0.998906           0.000546                      0.999181                  0.999250           0.999104
CICDDoS2019_Unseen               0.01           0.017088           0.005453                      0.030681                  0.047508           0.032731
CICDDoS2019_Unseen               0.05           0.017088           0.005453                      0.141575                  0.135771           0.027015
CICDDoS2019_Unseen               0.10           0.017088           0.005453                      0.258255                  0.291132           0.034492
CICDDoS2019_Unseen               0.20           0.017088           0.005453                      0.439269                  0.467664           0.033582
CICDDoS2019_Unseen               0.40           0.017088           0.005453                      0.676274                  0.705987           0.033437
```

## 4. Seed Stability & Cluster Bootstrap Uncertainty
```text
                              Domain_And_Method  F1_Mean  F1_CI95_Low  F1_CI95_High  FPR_CI95_Low  FPR_CI95_High
         BCCC_Test (Record-Level IID Bootstrap) 0.902663     0.900379      0.904857      0.029715       0.032509
          BCCC_Test (IP-Pair Cluster Bootstrap) 0.872738     0.709836      0.955136      0.011643       0.061123
CICIDS_Friday_Test (Record-Level IID Bootstrap) 0.999249     0.998956      0.999505      0.000204       0.000954
CICDDoS2019_Sample (Record-Level IID Bootstrap) 0.033556     0.031073      0.035859      0.003975       0.007076
 CICDDoS2019_Sample (IP-Pair Cluster Bootstrap) 0.033571     0.033545      0.033592      0.002480       0.009612
```

## 5. Honest Robustness Assessment
- The selected model is **NOT universally robust**. Under naive post-feature additive Gaussian jitter ($\sigma \ge 0.05$) or correlated packet-timing distortion, BCCC F1 degrades sharply (confirming fragility of zero-backward-packet and log-rate boundaries). Even when noise is restricted to physically consistent primitive jitter (`TypeAware_Noise`), non-trivial degradation still occurs at $\sigma \ge 0.20$. Under MCAR missingness ($\le 10\%$) and $+5\sigma$ row outliers ($\le 10\%$), performance degrades gracefully, while operational precision under 1% attack prevalence drops steeply whenever FPR exceeds 1–2%.
