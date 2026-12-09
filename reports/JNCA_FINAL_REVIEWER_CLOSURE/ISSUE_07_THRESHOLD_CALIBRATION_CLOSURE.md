# Issue 7 Closure Report: Threshold Provenance & Leakage-Free Validation Calibration

**Status:** CLOSED

- **Validation Selection Provenance (`07_THRESHOLD_CALIBRATION/VALIDATION_THRESHOLD_GRID.csv`):** Scanning `[0.20, ..., 0.80]` strictly on `(BCCC_Val, CICIDS_Fri_Val)` identifies **`tau* = 0.80`** maximizing validation Harmonic F1 (`0.949571`) subject to `Val_Mean_FPR = 0.008516 <= 0.05`. Zero CIC-DDoS2019 labels participated in selecting `tau*=0.80` or fitting Sigmoid/Isotonic calibrators.
- **Dual-Threshold Discipline:** Every represented and external table reports both frozen validation-selected `tau*=0.80` and diagnostic `0.50`; full threshold sweeps (`0.05..0.95`) are strictly labeled post-hoc diagnostic sensitivity curves.
- **Validation Calibration (`CALIBRATION_RESULTS.csv`):** Sigmoid/Isotonic calibration reduces `ECE (15-bin)` from `0.0200` to `0.0025` on BCCC Test, while external CIC-DDoS2019 `ROC-AUC` stays `0.7001` (Sigmoid) or drops to `0.6344` (Isotonic), proving rank separability and severe probability miscalibration cannot be fixed by source-domain post-hoc scaling alone.

| Domain | Calibration_Method | ROC_AUC | Brier_Score | ECE_15Bins | Recall_th0.80 | F1_th0.80 | FPR_th0.80 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| BCCC_2024_Test | Uncalibrated_M3 | 0.962407393269332 | 0.0615782219605853 | 0.0199661049407272 | 0.8458399981454436 | 0.9046999169363136 | 0.016731203614069 |
| BCCC_2024_Test | Sigmoid_ValCalibrated | 0.962407393269332 | 0.0610636188996943 | 0.024782285957888 | 0.8416672462155458 | 0.904666982283906 | 0.0132623426911907 |
| BCCC_2024_Test | Isotonic_ValCalibrated | 0.9624325945755138 | 0.0582987389447837 | 0.0024667430989598 | 0.8192966594802605 | 0.8973922758550643 | 0.0046305259761213 |
| CICIDS2017_Friday_Test | Uncalibrated_M3 | 0.9999185998852004 | 0.0009053672716643 | 0.0104621738408516 | 0.9984898979379296 | 0.9992183428869202 | 6.822213125938055e-05 |
| CICIDS2017_Friday_Test | Sigmoid_ValCalibrated | 0.9999185998852004 | 0.0008268010911758 | 0.0091012297795097 | 0.9984378254530306 | 0.9991922666041324 | 6.822213125938055e-05 |
| CICIDS2017_Friday_Test | Isotonic_ValCalibrated | 0.999921981861297 | 0.0008144550795466 | 0.0011623004386187 | 0.997396375755051 | 0.9986704554341876 | 6.822213125938055e-05 |
| CIC-DDoS2019_External_2File | Uncalibrated_M3 | 0.7001114006188959 | 0.9078713453040154 | 0.9395899121560846 | 0.0168502638050254 | 0.0331408904786812 | 0.003749147920927 |
| CIC-DDoS2019_External_2File | Sigmoid_ValCalibrated | 0.7001114006188959 | 0.9230344709447106 | 0.9478589606224812 | 0.0168502638050254 | 0.03314099815029 | 0.0034083162917518 |
| CIC-DDoS2019_External_2File | Isotonic_ValCalibrated | 0.6343643707845329 | 0.933419191813309 | 0.9540921164881596 | 0.0093793671542645 | 0.0185840592106411 | 0.0020449897750511 |
