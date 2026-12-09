# Root-Cause Investigation of Below-Chance ROC-AUC (0.2987) — Reviewer Issue 3

## 1. Executive Verdict
**Verdict:** The below-chance ROC-AUC of **`0.298674`** reported in Section 5.3 is **NOT** caused by a column-indexing or binary label-flipping bug in `evaluate_cross_dataset.py` or `exp4_failure_analysis.py`. Instead, it reflects **genuine ranking inversion under severe 40-feature covariate shift**, amplified by XGBoost's out-of-distribution probability collapse and the stacking meta-learner's negative Benign-vs-Attack weighting:

1. **Exact Distinction from CIC-DDoS2019 (0.7001):** `0.298674` belongs to the **historical 40-feature 3-class BCCC stacking model (`checkpoints/cross_dataset/common_stacking.pkl`)** evaluated zero-shot on all **2,830,743 CICIDS2017 flows**. It is a completely separate model, schema, and dataset from the **28-feature H2 binary M3 Stacking** model on CIC-DDoS2019 (`ROC-AUC = 0.700111`).
2. **Correct Internal & Orientation Behaviour Verified:** On BCCC internal 15% test (`N=105,117`), `common_stacking.pkl` achieves `91.03%` 3-class accuracy (`80.09%` macro-F1) and **`0.9828`** binary ROC-AUC, with Attack/Suspicious median score `0.9886` >> Benign median `0.0229`.
3. **True Mechanism on CICIDS2017 (N=2,830,743):** Under unharmonized 40-feature shifts (e.g., microseconds vs seconds unit mismatch on rate/IAT features and shifted SYN/TCP window features), CICIDS2017 **Benign flows receive HIGHER attack scores (`median = 0.2101`) than CICIDS2017 Attack flows (`median = 0.0792`)**.
4. **Base-Learner Decomposition Reveals XGBoost Drives the Inversion:** Inside `common_stacking.pkl`, embedded RF (`AUC = 0.5250`) and CatBoost (`AUC = 0.5250`) rank slightly above chance (though poorly calibrated), whereas **embedded XGBoost collapses to `AUC = 0.2523`** (`Pos median = 0.0946`, `Neg median = 0.3804`). Because `meta_lr` assigns large positive weight (`+1.0967` to XGB Attack, `+1.5811` to XGB Benign) to XGBoost probabilities, the meta-learner inherits the inverted ranking (`0.298674`).
5. **Exploratory Complement Observation:** Reversing `1 - P(Attack)` produces `0.701326` mechanically (`1 - 0.298674`), **not** because class labels were reversed (which would contradict internal BCCC AUC = `0.975+`!), so inverting scores externally is scientifically invalid and strictly rejected as a model fix.
6. **Embedded vs. Standalone Estimator Difference Confirmed:** `StackingClassifier.fit` dropped `early_stopping_rounds=10` and `sample_weight=balanced` used by standalone `common_xgb.pkl` (`AUC = 0.270947`, Recall `16.67%`) and `common_cat.pkl` (`AUC = 0.524952`, Recall `19.03%`). Furthermore, `evaluate_cross_dataset.py` applied multiclass `argmax != 1` (`Recall = 0.2719%`, `1,516 TP`) rather than binary `P >= 0.50` (`Recall = 1.0017%`, `5,586 TP`).

## 2. Verified Confusion Counts & AUCs on CICIDS2017 (`N = 2,830,743`)

| Model | Decision_Rule | TP | FP | TN | FN | Accuracy | Recall | Attack_F1 | FPR | ROC_AUC | Average_Precision | Median_Score_Pos | Median_Score_Neg |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 40Feat_Stacking | Mapped_Argmax_Class1_Eq_Benign | 1516 | 150020 | 2123077 | 556130 | 0.7505425254076403 | 0.0027185705626867223 | 0.004275348218087882 | 0.06599806343504039 | 0.2986743947192999 | 0.13391316857340094 | 0.0791595783084631 | 0.2101217657327652 |
| 40Feat_Stacking | Binary_Threshold_0.50 | 5586 | 569060 | 1704037 | 552060 | 0.603948503979344 | 0.010017107627419546 | 0.009866712826726675 | 0.25034567376579175 | 0.2986743947192999 | 0.13391316857340094 | 0.0791595783084631 | 0.2101217657327652 |
| 40Feat_RF_Embedded | Mapped_Argmax_Class1_Eq_Benign | 0 | 310 | 2272787 | 557646 | 0.8028941518180915 | 0.0 | 0.0 | 0.00013637781405720917 | 0.524956518287167 | 0.19980513836834973 | 0.3372589498758316 | 0.31407809257507324 |
| 40Feat_RF_Embedded | Binary_Threshold_0.50 | 5049 | 49544 | 2223553 | 552597 | 0.7872851756588288 | 0.009054131115438827 | 0.01649355888795062 | 0.02179581425693668 | 0.524956518287167 | 0.19980513836834973 | 0.3372589498758316 | 0.31407809257507324 |
| 40Feat_XGB_Embedded | Mapped_Argmax_Class1_Eq_Benign | 16088 | 945775 | 1327322 | 541558 | 0.4745785823721899 | 0.02884984380772031 | 0.021175261219249113 | 0.4160733131934097 | 0.2523306464898132 | 0.1271353567098764 | 0.09457971528172493 | 0.3803918808698654 |
| 40Feat_XGB_Embedded | Binary_Threshold_0.50 | 46975 | 1033340 | 1239757 | 510671 | 0.4545562772741997 | 0.08423802914393719 | 0.057357898020770945 | 0.45459564638024685 | 0.2523306464898132 | 0.1271353567098764 | 0.09457971528172493 | 0.3803918808698654 |
| 40Feat_CatBoost_Embedded | Mapped_Argmax_Class1_Eq_Benign | 48985 | 81321 | 2191776 | 508661 | 0.7915805143737881 | 0.08784246636755218 | 0.14240819126915832 | 0.03577542005466551 | 0.5249519535577194 | 0.2328075740865962 | 0.2993785887956619 | 0.294258251786232 |
| 40Feat_CatBoost_Embedded | Binary_Threshold_0.50 | 106133 | 241297 | 2031800 | 451513 | 0.7552550690755042 | 0.19032325166862132 | 0.23452837109811772 | 0.10615341096310452 | 0.5249519535577194 | 0.2328075740865962 | 0.2993785887956619 | 0.294258251786232 |
| 40Feat_RF_Standalone | Mapped_Argmax_Class1_Eq_Benign | 0 | 310 | 2272787 | 557646 | 0.8028941518180915 | 0.0 | 0.0 | 0.00013637781405720917 | 0.524956518287167 | 0.19980513836834973 | 0.3372589498758316 | 0.31407809257507324 |
| 40Feat_RF_Standalone | Binary_Threshold_0.50 | 5049 | 49544 | 2223553 | 552597 | 0.7872851756588288 | 0.009054131115438827 | 0.01649355888795062 | 0.02179581425693668 | 0.524956518287167 | 0.19980513836834973 | 0.3372589498758316 | 0.31407809257507324 |
| 40Feat_XGB_Standalone | Mapped_Argmax_Class1_Eq_Benign | 71995 | 1062361 | 1210736 | 485651 | 0.4531428674379836 | 0.12910520294236846 | 0.08510037222178224 | 0.4673628094181638 | 0.2709473619327234 | 0.12982693714042481 | 0.1423289105296135 | 0.46151502430438995 |
| 40Feat_XGB_Standalone | Binary_Threshold_0.50 | 92942 | 1111532 | 1161565 | 464704 | 0.4431723402654356 | 0.16666845991901671 | 0.10548884298458674 | 0.48899453036979945 | 0.2709473619327234 | 0.12982693714042481 | 0.1423289105296135 | 0.46151502430438995 |
| 40Feat_CatBoost_Standalone | Mapped_Argmax_Class1_Eq_Benign | 48985 | 81321 | 2191776 | 508661 | 0.7915805143737881 | 0.08784246636755218 | 0.14240819126915832 | 0.03577542005466551 | 0.5249519535577194 | 0.2328075740865962 | 0.2993785887956619 | 0.294258251786232 |
| 40Feat_CatBoost_Standalone | Binary_Threshold_0.50 | 106133 | 241297 | 2031800 | 451513 | 0.7552550690755042 | 0.19032325166862132 | 0.23452837109811772 | 0.10615341096310452 | 0.5249519535577194 | 0.2328075740865962 | 0.2993785887956619 | 0.294258251786232 |

## 3. Verified BCCC Internal Check (`N = 105,117`)

| Model | ThreeClass_Acc | ThreeClass_MacroF1 | ROC_AUC_P_AttSusp | Median_Score_Pos | Median_Score_Neg |
| --- | --- | --- | --- | --- | --- |
| 40Feat_Stacking | 0.9102523854371796 | 0.8009035022404679 | 0.9827695113798155 | 0.9886416878936177 | 0.022862133255479512 |
| 40Feat_RF_Embedded | 0.8350790072014993 | 0.7394414771525989 | 0.9822504629901732 | 0.9997246279065933 | 0.08262352867043965 |
| 40Feat_XGB_Embedded | 0.9108517176099014 | 0.7973601348103312 | 0.9818824904074469 | 0.9988327622413635 | 0.03190600126981735 |
| 40Feat_CatBoost_Embedded | 0.8153961775925873 | 0.7190882393929122 | 0.9774136149949113 | 0.9925311467174897 | 0.19358206728089888 |
| 40Feat_RF_Standalone | 0.8350790072014993 | 0.7394414771525989 | 0.9822504629901732 | 0.9997246279065933 | 0.08262352867043965 |
| 40Feat_XGB_Standalone | 0.8288954212924646 | 0.7343109304055777 | 0.9813163826114151 | 0.9990119934082031 | 0.1150953620672226 |
| 40Feat_CatBoost_Standalone | 0.8153961775925873 | 0.7190882393929122 | 0.9774136149949113 | 0.9925311467174897 | 0.19358206728089888 |
