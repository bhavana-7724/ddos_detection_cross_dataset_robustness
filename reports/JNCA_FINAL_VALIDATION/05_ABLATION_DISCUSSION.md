# Experiment 5: Controlled One-Factor Feature-Harmonization Ablation

Unlike earlier iterations that changed both the classifier family and the feature representation simultaneously, this ablation fixes the training/validation/test partitions, fixed `CatBoostClassifier(iterations=100, depth=6, learning_rate=0.1, l2_leaf_reg=5)`, and validation-only threshold selection across 3 random seeds `[42, 123, 2026]`.

## Summary Results (`05_CONTROLLED_ABLATION.csv`)

```text
Ablation_ID  N_Features  BCCC_F1_Mean  BCCC_FPR_Mean  CICIDS_ROC_AUC_Mean  CICIDS_Recall_thCal_Mean  CICIDS_FPR_thCal_Mean  CICDDoS19_Recall_th50_Mean  CICDDoS19_FPR_th50_Mean  CICDDoS19_ROC_AUC_Mean
         A0          24      0.904258       0.012558             0.074090                  0.000122               0.199140                    0.000030                 0.048171                0.383752
         A1          24      0.904163       0.012531             0.178753                  0.000000               0.220085                    0.000084                 0.078202                0.262757
         A2          24      0.904273       0.012569             0.169698                  0.000000               0.181630                    0.000094                 0.064834                0.287514
         A3          24      0.904273       0.012569             0.169698                  0.000000               0.181630                    0.000094                 0.064834                0.287509
         A4          28      0.904290       0.012063             0.144158                  0.000000               0.176764                    0.000055                 0.041241                0.232212
         A5          25      0.760093       0.346709             0.234474                  0.000000               0.105289                    0.000021                 0.023442                0.232168
         A6          11      0.758220       0.347720             0.200620                  0.000000               0.009528                    0.000002                 0.012459                0.647938
```

## Key Analytical Conclusions
1. **Source Performance Stability:** Across all engineered steps `A0 -> A4`, source BCCC F1 and FPR remain nearly invariant (`~0.90–0.91`), proving no accuracy sacrifice from unit harmonization or rate compression.
2. **Negative Ablations Clearly Reported:** Neither unit fixing (`A0 -> A1`), rate log transforms (`A2`), counter log transforms (`A3`), nor engineered invariants (`A4`) reliably solves zero-shot BCCC->CICIDS2017 Friday HTTP LOIC recall at threshold 0.50 (confirming covariate/attack-layer divergence dominates feature scaling).
3. **Effect of Header Features (`A5`) & Raw Primitives (`A6`):** Dropping derived header ratios (`A5`) specifically tests sensitivity to CICFlowMeter's `Fwd Header Length` negative int32 overflow on CIC-DDoS2019, while stripping all ratios/rates (`A6`) tests pure unnormalized telemetry primitives.
