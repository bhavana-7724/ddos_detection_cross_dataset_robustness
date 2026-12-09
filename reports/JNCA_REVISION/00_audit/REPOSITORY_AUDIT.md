# Complete Repository, Dataset, Environment & Methodological Audit (Phase 0)

- **Audit Timestamp (UTC):** `2026-12-07T05:56:35.633788+00:00`
- **Git Commit:** `b4f8836698326738f9815b50a5839bc0ed14f0a2` | **Branch:** `main`
- **Remote:** `origin	https://github.com/bhavana-7724/ddos_detection_cross_dataset_robustness.git (fetch)
origin	https://github.com/bhavana-7724/ddos_detection_cross_dataset_robustness.git (push)`
- **Platform:** `Windows-10-10.0.26300-SP0` | **CPU Logical Cores:** `8` | **RAM:** `16.93 GB`
- **Python:** `3.11.9` | `numpy=2.4.2`, `pandas=3.0.2`, `sklearn=1.8.0`, `xgboost=3.2.0`, `catboost=1.2.10`, `lightgbm=4.7.0`, `pytest=9.2.0`

## 1. Dataset Integrity & Population Inventory

| Dataset | File | Raw_Rows | Removed_Header_Or_NaN | Valid_Rows | Num_Cols |
| --- | --- | --- | --- | --- | --- |
| BCCC-cPacket-Cloud-DDoS-2024 | merged_CSVs.csv | 700776 | 2 | 700774 | 324 |
| CICIDS2017 | data/cicids2017/MachineLearningCVE/Friday-WorkingHours-Afternoon-DDos.pcap_ISCX.csv | 225745 | 0 | 225745 | 79 |
| CICIDS2017 | data/cicids2017/MachineLearningCVE/Friday-WorkingHours-Afternoon-PortScan.pcap_ISCX.csv | 286467 | 0 | 286467 | 79 |
| CICIDS2017 | data/cicids2017/MachineLearningCVE/Friday-WorkingHours-Morning.pcap_ISCX.csv | 191033 | 0 | 191033 | 79 |
| CICIDS2017 | data/cicids2017/MachineLearningCVE/Monday-WorkingHours.pcap_ISCX.csv | 529918 | 0 | 529918 | 79 |
| CICIDS2017 | data/cicids2017/MachineLearningCVE/Thursday-WorkingHours-Afternoon-Infilteration.pcap_ISCX.csv | 288602 | 0 | 288602 | 79 |
| CICIDS2017 | data/cicids2017/MachineLearningCVE/Thursday-WorkingHours-Morning-WebAttacks.pcap_ISCX.csv | 170366 | 0 | 170366 | 79 |
| CICIDS2017 | data/cicids2017/MachineLearningCVE/Tuesday-WorkingHours.pcap_ISCX.csv | 445909 | 0 | 445909 | 79 |
| CICIDS2017 | data/cicids2017/MachineLearningCVE/Wednesday-workingHours.pcap_ISCX.csv | 692703 | 0 | 692703 | 79 |
| CIC-DDoS2019_Subset | data/cicddos2019/Portmap.csv | 191694 | 0 | 191694 | 88 |
| CIC-DDoS2019_Subset | data/cicddos2019/UDPLag.csv | 725165 | 0 | 725165 | 88 |

## 2. Accessible Verified Checkpoints & Prediction Caches

| Path | Size_Bytes | SHA256 | Detail |
| --- | --- | --- | --- |
| checkpoints/cross_dataset/common_cat.pkl | 3053601 | 08314bf4f1f9bf1f0d9501cff8dae070d2ed58f0c80311ff65f21839421461fa | type=CatBoostClassifier, classes_=[np.int64(0), np.int64(1), np.int64(2)] |
| checkpoints/cross_dataset/common_features_list.pkl | 785 | 3fa27226e881375b3e11a35af9ec80371e453b36836708791ff4e80ede13c2f3 | type=list |
| checkpoints/cross_dataset/common_imputer.pkl | 1847 | 928190a1dda9c5282a04a20703a37d2da1904ef588d1cd162eeac845d25a7f23 | type=SimpleImputer |
| checkpoints/cross_dataset/common_rf.pkl | 52981969 | e53b46d9e0925ee91c98df5783c72b261d2f742a55e420d3be77e5e762c7ab2c | type=RandomForestClassifier, classes_=[np.int64(0), np.int64(1), np.int64(2)] |
| checkpoints/cross_dataset/common_stacking.pkl | 54323872 | 1ece75fc2fc96894eb44f0b76c9d72e99f87eab363ffa3afaea1ab3bfffde68f | type=StackingClassifier, classes_=[np.int64(0), np.int64(1), np.int64(2)] |
| checkpoints/cross_dataset/common_xgb.pkl | 1134098 | 63ec5b74bbc9f9ebf53ca264f8eccca5f5ef75a9c20cc80cae083c9ddfcb32a0 | type=XGBClassifier, classes_=[np.int64(0), np.int64(1), np.int64(2)] |
| reports/PAPER_FINAL/models/catboost_reproduced.pkl | 64950 | 489f515dfc914e519e7c92d3604633c2ee055e6adffa5187a0bef66b7ff21383 | type=CatBoostClassifier, classes_=[np.int64(0), np.int64(1)] |
| reports/PAPER_FINAL/models/final_selected_model.pkl | 120820 | f74ea8b872a045c0d008afe4e810b2e9e4804988e3cf20bda8821d6ab135511f | type=CatBoostClassifier, classes_=[np.float64(0.0), np.float64(1.0)] |
| reports/JNCA_FINAL_VALIDATION/models/jnca_val_selected_model.pkl | 6256122 | 5f50c17728c71a2ef5b5c8803c6f9040618591848d43d25d9b00d0db71ad0c4a | type=StackingWrapper |
| reports/JNCA_FINAL_VALIDATION/predictions/exp2_M3_CatBoost_preds.npz | 389307 | 71514c45c95e915b8a672f36d0ab2ae0d5572f77501caf3068fdd82cc3c0f6d6 | keys=['y_b_te', 'pb_te', 'y_c_te', 'pc_te'] |
| reports/JNCA_FINAL_VALIDATION/predictions/exp2_M3_SoftVoting_preds.npz | 460845 | d2921b63e9b308086df4f829928483078d9116ee29013538abb2a9fda37742fd | keys=['y_b_te', 'pb_te', 'y_c_te', 'pc_te'] |
| reports/JNCA_FINAL_VALIDATION/predictions/exp2_M3_Stacking_preds.npz | 452663 | b74929c2111046d07334c5848e1d2deae2de8621461a01b0c3de6f092931a8ad | keys=['y_b_te', 'pb_te', 'y_c_te', 'pc_te'] |
| reports/JNCA_FINAL_VALIDATION/predictions/exp3_cicddos2019_preds.npz | 2144588 | 0e283964074976198822494c0aea0596f85d0345a0acf76cba64d6df13618991 | keys=['y_true', 'labels', 'p_final', 'p_g1', 'p_g2', 'dedup_mask'] |
| reports/JNCA_FINAL_VALIDATION/predictions/exp4_failure_samples.npz | 2565671 | 1a79e5887d00b84b2da218fa9a5991b0e73fc25146221e43cf4d7217af3c37ac | keys=['y_b_te', 'labels_b_te', 'p_bccc_stk', 'y_cic_full_sample', 'lbls_cic_sample', 'p_stk_sample', 'p_rf_sample', 'p_xgb_sample', 'p_cat_sample', 'p_h2_sample'] |
| reports/JNCA_FINAL_VALIDATION/predictions/exp4_full_40feat_summary.npz | 8100747 | cf8e67a6d33542e49be509a60a2d7203be218a9052b738d8e499c0990a0b840b | keys=['y_cic', 'pred_argmax', 'p_stk'] |
| reports/JNCA_SUBMISSION_FINAL/audits/predictions/frozen_m3_stacking_predictions.npz | 1048030 | 866d063e41778ef6d86cad0dcbf90702eca9740f097c0e3019a9e679487b8874 | keys=['model_id', 'checkpoint_sha256', 'thresholds', 'score_column_mapping', 'y_bccc_test', 'p_bccc_test', 'y_cicids_fri_test', 'p_cicids_fri_test', 'y_cicddos2019_full', 'p_cicddos2019_full', 'cicddos2019_dedup_first_mask'] |

## 3. Critical Methodological Findings from Pre-Revision Code Inspection
1. **Below-Chance ROC-AUC (0.2987) (`checkpoints/cross_dataset/common_stacking.pkl`):** Confirmed trace target in Section 5.3 evaluated on all 2,830,743 CICIDS2017 flows; positive class mapping merges `{0=Attack, 2=Suspicious}` vs `{1=Benign}`. Requires full root-cause verification across embedded vs standalone base learners (Phase 1).
2. **Mixed Thresholds (`0.50` vs `0.80`):** Historical manuscript tables reported represented-domain BCCC/CICIDS at diagnostic `0.50` while external CIC-DDoS2019 emphasized `0.80`; complete dual-threshold accounting required.
3. **CatBoost vs Stacking Split Gap:** Prior strict splits (`Random`, `Deduplicated`, `Host-Pair`, `Day 4`, `Chronological`) evaluated H2 CatBoost, whereas Stacking strict-split validation requires complete group-aware / forward-time OOF verification (Phase 5).
4. **H2 Formula Nuance (`src/jnca_validation/features.py` L141):** Implemented `fwd_header_ratio = fwd_h / (fwd_h + 0*bwd_h + fwd_b + 1e-6)` (ratio of forward header bytes to forward header+payload bytes), differing from naive `fwd_h / (fwd_h + bwd_h)` interpretations.
5. **Development Exposure of Test Splits:** Prior M3 CatBoost selection (`src/paper_final/execute_final_pipeline.py`) exposed test metrics & Wednesday DoS; M3 Stacking selection (`exp2_model_selection.py`) excluded test metrics during candidate ranking, though CIC-DDoS2019 remains an inspected historical external benchmark rather than untouched future capture.
6. **Base Paper Reference (`Research_Paper.pdf`):** Verified as Tawalbeh, Almomani & Daraghmeh (2026), *Cluster Computing* 29:200, DOI `10.1007/s10586-025-05897-7` (273->50 features on BCCC-cPacket-Cloud-DDoS-2024; RF ~95% acc, DT/LightGBM/CatBoost/XGBoost ~93% acc, LR 80% acc).
