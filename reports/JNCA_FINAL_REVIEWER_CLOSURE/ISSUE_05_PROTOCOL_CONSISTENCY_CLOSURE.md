# Issue 5 Closure Report: Protocol Consistency & Canonical Master Registry

**Status:** CLOSED

- Historical 3-class BCCC, 40-feature single-source transfer, strict-split `CatBoost` vs `OOF-Stacking`, frozen mixed-domain `M3_Stacking`, contemporary baselines, and external `CIC-DDoS2019` evaluations are strictly separated across dedicated protocols without ever equating `CatBoost` chronological scores to `Stacking`.
- Built unified `76`-row x `41`-column **`05_PROTOCOL_CONSISTENCY/MASTER_REGISTRY_30FIELDS.csv`** containing explicit model ID, checkpoint provenance, train/val/test datasets, label mapping, representation, splits (outer + inner CV), exact counts (`Train_Size, Val_Size, Test_Size, TP, TN, FP, FN`), threshold & selection split provenance, calibration method, random seed, complete metrics (`Accuracy, Attack_Precision, Attack_Recall, Attack_F1, Macro_F1, Balanced_Accuracy, FPR, ROC_AUC, Average_Precision`), feature & host-pair overlap %, corrected uninterrupted `Train_Time_s`, artifact links, and reproducibility status.
