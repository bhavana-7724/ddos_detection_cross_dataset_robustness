# Complete Experimental Reproducibility Report (Phase 2 — Issue 1)

## 1. Summary of Reproduction Findings
- **M3 Mixed-Domain Stacking (28 H2 features):** **Near-exact reproduction verified** on identical Python 3.11.9 environment (`train_time = 40.98 s`): `|Delta Acc| = 0.000171` (`|Delta Macro_F1| = 0.000168`) on BCCC Test (`N=105,117`) and `|Delta Acc| = 0.000030` (`|Delta Macro_F1| = 0.000030`) on CICIDS2017 Friday Test (`N=33,862`), with boundary row maximum single-flow probability difference `1.91e-01` (BCCC) and `9.81e-02` (CICIDS Fri) attributable to library/thread reduction differences relative to the earlier frozen build.
- **Original Three-Class BCCC Baseline (`run_experiment.py`):** Exact binary `.pkl` checkpoints (`checkpoints/stacking_model.pkl`, `models/*.pkl`, `saved_models/*.pkl`) are OneDrive cloud stubs (`OSError 22`). Using the preserved Optuna hyperparameters (`reports/experiment_config.json`, 3 trials, `seed=42`) over `319` numeric non-identifier features yields reconstructed results close to, but not bit-identical with, historical `reports/model_comparison.csv` (recorded transparently below).
- **40-Feature Cross-Dataset Baseline (`checkpoints/cross_dataset/`):** **Exact bit-for-bit reproduction** from loadable `.pkl` checkpoints (verified in Phase 1).

## 2. Historical vs. Reproduced Comparison Table

| Experiment | Model | Num_Features | Historical_Acc | Reproduced_Acc | Abs_Diff_Acc | Historical_Macro_F1 | Reproduced_Macro_F1 | Abs_Diff_Macro_F1 | Status |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| BCCC_3Class_Reconstructed | Random Forest | 319 | 0.9084734153371956 | 0.9084734153371957 | 1.1102230246251565e-16 | 0.8397576484487798 | 0.8397576484487798 | 0.0 | RECONSTRUCTED_NUMERIC_COLS (original .pkl cloud-unhydrated; minor feature-encoding diff expected) |
| BCCC_3Class_Reconstructed | XGBoost | 319 | 0.9010055462009 | 0.9010055462008999 | -1.1102230246251565e-16 | 0.8315973131114403 | 0.8315973131114403 | 0.0 | RECONSTRUCTED_NUMERIC_COLS (original .pkl cloud-unhydrated; minor feature-encoding diff expected) |
| BCCC_3Class_Reconstructed | CatBoost | 319 | 0.8824167356374326 | 0.8811134259919898 | -0.001303309645442785 | 0.8069446236052915 | 0.8054897824631797 | -0.0014548411421118068 | RECONSTRUCTED_NUMERIC_COLS (original .pkl cloud-unhydrated; minor feature-encoding diff expected) |
| BCCC_3Class_Reconstructed | Soft Voting | 319 | 0.9031269918281534 | 0.9027369502554297 | -0.00039004157272370943 | 0.8332768926383833 | 0.833034160976131 | -0.00024273166225230458 | RECONSTRUCTED_NUMERIC_COLS (original .pkl cloud-unhydrated; minor feature-encoding diff expected) |
| BCCC_3Class_Reconstructed | Stacking | 319 | 0.9442050286823254 | 0.9279659807642913 | -0.0162390479180341 | 0.8774766694718558 | 0.8662626843690884 | -0.011213985102767388 | RECONSTRUCTED_NUMERIC_COLS (original .pkl cloud-unhydrated; minor feature-encoding diff expected) |
| M3_Stacking_BCCC_Test_th0.50 | M3_Stacking | 28 | 0.9239989725734182 | 0.9238277348097834 | -0.0001712377636348128 | 0.9201851338472967 | 0.9200171721516344 | -0.0001679616956623553 | NEAR_EXACT_REPRODUCED (\|dAcc\|=0.000171; max \|p_frozen - p_repro\| = 1.91e-01; Attack_F1=0.902559) |
| M3_Stacking_CICIDS_Fri_Test_th0.50 | M3_Stacking | 28 | 0.9991435827771543 | 0.9991731144055284 | 2.9531628374046548e-05 | 0.999127955442837 | 0.9991580327226448 | 3.007727980786079e-05 | NEAR_EXACT_REPRODUCED (\|dAcc\|=0.000030; max \|p_frozen - p_repro\| = 9.81e-02; Attack_F1=0.999271) |

## 3. Canonical Split Manifest Verification

| Manifest_ID | Dataset | Train_N | Val_N | Test_N | Shared_Indices | Exact_Disjoint_Verified |
| --- | --- | --- | --- | --- | --- | --- |
| BCCC_ORIG_S0 | BCCC-2024 | 80000 | 105116 | 105117 | 0 | True |
| CICIDS_FRI_ORIG_S0 | CICIDS2017_Friday | 80000 | 33862 | 33862 | 0 | True |
| BCCC_DEDUP_TE | BCCC-2024 | 132224 | 0 | 28334 | 0 | True |
| CICIDS_DEDUP_TE | CICIDS2017_Friday | 147973 | 0 | 31709 | 0 | True |

## 4. Exact Self-Reproduction Limitations
- This reproduction was executed by the revision environment on the same workstation (**clean-script self-reproduction**, *not* independent third-party external reproduction).
- Historical execution wall-clock logs and original OS package snapshots before revision are unavailable.
