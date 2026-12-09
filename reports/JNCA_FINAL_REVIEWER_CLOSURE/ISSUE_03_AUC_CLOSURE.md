# Issue 3 Closure Report: Below-Chance ROC-AUC (0.2987) Root-Cause Verification

**Status:** CLOSED (unsupported XGBoost-only causal attribution replaced with controlled ablation evidence)

## 1. Label Mapping & Column-Index Audit
- `checkpoints/cross_dataset/common_stacking.pkl` (`40` unharmonized raw features) encodes `0=Attack`, `1=Benign`, `2=Suspicious`.
- Probability complementarity verified to `0.0` max error (`1 - P(Benign) == P(Attack) + P(Suspicious)`).
- On internal BCCC Test (`105,117`), `40Feat_Stacking` achieves **`ROC-AUC = 0.9828`** (`Pos median = 0.9886`, `Neg median = 0.0229`), ruling out inverted labels in the model or evaluator.

## 2. Controlled Base-Learner Removal Ablation on Complete CICIDS2017 (`N=2,830,743`)
Instead of asserting from inspection alone that XGBoost solely caused the `0.2987` AUC, we ran controlled 2-learner Stacking (with exact 3-fold OOF refits on the 40-feature BCCC Train split) and Soft Voting ablations (`03_AUC_VERIFICATION/STACKING_ABLATION_40FEAT.csv`, `fig_issue3_40feat_ablation_roc_pr.png`):

| Model_Config | Mode | Base_Learners | BCCC_Internal_ROC_AUC | CICIDS_2.83M_ROC_AUC | CICIDS_2.83M_AP | CICIDS_Med_Score_Pos | CICIDS_Med_Score_Neg |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Single_RF_Embedded | Single | rf | 0.9822504635512078 | 0.5249563916915571 | 0.199871193349968 | 0.3372589469749196 | 0.3140780930723872 |
| Single_XGB_Embedded | Single | xgb | 0.98188249078147 | 0.2523306676371388 | 0.127135357151965 | 0.0945796966552734 | 0.3803918957710266 |
| Single_CatBoost_Embedded | Single | cat | 0.9774136149949112 | 0.5249519411060737 | 0.232807572015893 | 0.2993785968079476 | 0.2942582508248693 |
| Ablation_NoXGB_Stacking_RF+CAT | Stacking_MetaLR | rf+cat | 0.982401471098898 | 0.4761927253495248 | 0.1828839317560504 | 0.1039425338105716 | 0.096820181510707 |
| Ablation_NoCAT_Stacking_RF+XGB | Stacking_MetaLR | rf+xgb | 0.9827777247412944 | 0.2998087759672433 | 0.1340863918806705 | 0.0810908418153962 | 0.2134693514348969 |
| Ablation_NoRF_Stacking_XGB+CAT | Stacking_MetaLR | xgb+cat | 0.981109573801138 | 0.2745613324300674 | 0.1303241637164907 | 0.0559143998759974 | 0.2971437120557448 |
| Ablation_RefitAll_Stacking_RF+XGB+CAT | Stacking_MetaLR | rf+xgb+cat | 0.9827591528085292 | 0.2980222513734551 | 0.1337684692698416 | 0.079299052979877 | 0.2136337871845929 |
| Ablation_NoXGB_SoftVoting_RF+CAT | SoftVoting | rf+cat | 0.9811869808853148 | 0.5173288659069011 | 0.2238489998418278 | 0.3214826089530838 | 0.2998448983639398 |
| Full_Frozen_common_stacking_pkl | Frozen_Checkpoint | rf+xgb+cat | 0.9827695113798152 | 0.298674391126637 | 0.1339131678444875 | 0.0791595801994436 | 0.2101217664305079 |

## 3. Meta-Learner Logit Weights & Qualified Conclusion
- Frozen `meta_lr` assigns largest Benign-class weights to **`RF_P(Benign) = +1.8876`** and **`XGB_P(Benign) = +1.5811`** (versus `CAT_P(Benign) = -0.0880`).
- **Key Non-Causal Correction:** Even with XGBoost completely removed, **`Ablation_NoXGB_Stacking_RF+CAT` still sits slightly below chance at `ROC-AUC = 0.4762`** (while `Ablation_NoXGB_SoftVoting_RF+CAT` stays near chance at `0.5173`), proving the linear meta-learner's multi-class OOD combination itself degrades ranking under unharmonized 40-feature shift, while including embedded XGBoost (`ROC-AUC = 0.2523`) deepens the inversion to `0.2987`.
