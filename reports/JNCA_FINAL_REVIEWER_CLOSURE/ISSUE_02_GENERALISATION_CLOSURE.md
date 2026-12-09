# Issue 2 Closure Report: Cross-Dataset Generalisation Failure Diagnosis

**Status:** CLOSED

## 1. Strict Protocol Separation & Within- vs. Cross-Domain Contrast
- **Within-domain (BCCC Strict Attack-vs-Benign, excluding 59,106 Suspicious):** `Attack F1 = 92.86%`, `ROC-AUC = 0.9723`.
- **Single-source forward transfer (BCCC -> CICIDS2017 Friday):** `Recall = 0.00%`, `ROC-AUC = 0.2040` (merged) / `0.2843` (strict). Reverse transfer (`CICIDS Fri -> BCCC`): `Recall = 0.00%`, `ROC-AUC = 0.2449`.
- **Represented M3 Mixed-Domain (`tau*=0.80`):** `BCCC Test F1 = 90.47%`, `CICIDS Fri Test F1 = 99.92%`, `Represented H-F1 = 94.96%`.
- **External Independent CIC-DDoS2019 (`N=916,859`, `8,802` Benign, `99.04%` Attack):** `Recall = 1.685%`, `F1 = 3.31%`, `Balanced Accuracy = 50.66%`, `ROC-AUC = 0.7001`. Precision (`99.78%`) is strictly a `99.04%` prevalence artefact.

## 2. Explicit Per-Attack-Family Confusion Matrices on CIC-DDoS2019
Using `N=8,802` Benign reference flows in `02_GENERALISATION/CICDDOS2019_PER_FAMILY_CM.csv` and plotted in `02_GENERALISATION/figures/fig_issue2_cicddos2019_family_roc_pr.png`:

| Attack_Family | Threshold | Attack_Records | TP | FN | FP_On_BenignRef | TN_On_BenignRef | Recall | Precision_With_BenignRef | F1_With_BenignRef | Balanced_Accuracy | ROC_AUC |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Portmap | 0.5 | 186960 | 1 | 186959 | 48 | 8754 | 5.348737697903295e-06 | 0.0204081632653061 | 1.069467244891957e-05 | 0.4972760213354474 | 0.7228244544166014 |
| Portmap | 0.8 | 186960 | 1 | 186959 | 33 | 8769 | 5.348737697903295e-06 | 0.0294117647058823 | 1.0695530337871803e-05 | 0.4981281004083854 | 0.7228244544166014 |
| Syn | 0.5 | 606749 | 15476 | 591273 | 48 | 8754 | 0.0255064285231619 | 0.9969080133986086 | 0.0497402265565113 | 0.5100265612281795 | 0.6574029209304342 |
| Syn | 0.8 | 606749 | 15300 | 591449 | 33 | 8769 | 0.0252163579997659 | 0.99784777929955 | 0.0491896566690564 | 0.5107336050394194 | 0.6574029209304342 |
| UDP | 0.5 | 112475 | 0 | 112475 | 48 | 8754 | 0.0 | 0.0 | 0.0 | 0.4972733469665985 | 0.8903194276957908 |
| UDP | 0.8 | 112475 | 0 | 112475 | 33 | 8769 | 0.0 | 0.0 | 0.0 | 0.4981254260395364 | 0.8903194276957908 |
| UDPLag | 0.5 | 1873 | 1 | 1872 | 48 | 8754 | 0.0005339028296849 | 0.0204081632653061 | 0.0010405827263267 | 0.497540298381441 | 0.8460002113289546 |
| UDPLag | 0.8 | 1873 | 0 | 1873 | 33 | 8769 | 0.0 | 0.0 | 0.0 | 0.4981254260395364 | 0.8460002113289546 |

## 3. Root Causes & PCAP/LODO Boundaries
- Score compression: all four CIC-DDoS2019 attack families and Benign cluster near `[0.015, 0.050]` (`median <= 0.034`), far below `0.50` and `0.80`.
- Extreme domain shift: benign-only logistic domain discriminators distinguish `BCCC` from `CICIDS Fri` (`AUC = 0.9901`) and `CIC-DDoS2019` (`AUC = 0.9854`), while CatBoost TreeSHAP rankings invert across datasets (`Spearman rho = -0.2961`).
- PCAP & LODO bounds: raw PCAP traces are not present locally (only extracted CSV telemetry), prohibiting packet-level re-extraction; single-file LODO within CIC-DDoS2019 is inappropriate here given only two files (`Portmap.csv` + `UDPLag.csv`) spanning four traffic labels.
- **Scientific Positioning:** Explicitly framed as a rigorous negative-result empirical study; frozen M3 Stacking is NOT general-purpose ready.
