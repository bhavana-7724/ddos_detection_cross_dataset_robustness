# Verified Experimental Results Summary

All values below are extracted directly from the machine-readable CSVs indexed in [`results/RESULT_INDEX.csv`](../results/RESULT_INDEX.csv). Protocols, feature dimensions, and thresholds are kept strictly separate.

---

## 1. Historical 3-Class BCCC-2024 Classification (`319` Processed Features, `N = 105,117`)
| Model | Historical Acc (%) | Historical Macro-F1 (%) | Rebuilt `float32` Acc (%) | Hydrated `float64` Acc (%) |
|---|---:|---:|---:|---:|
| Random Forest | 90.85 | 83.98 | 90.85 | 90.85 |
| XGBoost | 90.10 | 83.16 | 90.10 | 90.10 |
| CatBoost | 88.24 | 80.69 | 88.11 | — |
| Soft Voting | 90.31 | 83.33 | 90.27 | — |
| **Stacking (LR)** | **94.42** | **87.75** | 92.80 | **94.42** (`0.944205`, `Macro-F1=0.877477`) |

Source: [`REPRODUCTION_COMPARISON.csv`](../results/reproducibility/REPRODUCTION_COMPARISON.csv), [`THREE_CLASS_DIFF_DIAGNOSIS.csv`](../results/reproducibility/THREE_CLASS_DIFF_DIAGNOSIS.csv).

---

## 2. Historical 40-Feature & Bidirectional H2 Zero-Shot Transfer
| Experiment / Ablation | Feature Set | Recall (%) | ROC-AUC | Note |
|---|---|---:|---:|---|
| BCCC -> Complete CICIDS2017 (`common_stacking.pkl`, Argmax) | 40 raw | 0.2719 | 0.2987 | Acc `75.0543%` < Always-Benign `80.3004%` (`TP=1,516, FP=150,020`) |
| BCCC -> Complete CICIDS2017 (`Stacking`, `tau=0.50`) | 40 raw | 1.0017 | 0.2987 | `TP=5,586, FP=569,060` (rule reconciliation) |
| Ablation: Embedded Random Forest | 40 raw | 0.91 | 0.5250 | NR at threshold `0.80`; `tau=0.50` argmax rule |
| Ablation: Embedded CatBoost | 40 raw | 8.78 (embedded) / 19.03 (standalone) | 0.5250 | Different thresholding vs. Stacking |
| Ablation: Embedded XGBoost | 40 raw | 8.42 (embedded) / 16.67 (standalone) | 0.2523 / 0.2709 | Severe OOD rank inversion |
| Ablation: Stacking without XGBoost (`RF+CAT`) | 40 raw | NR (`0.00` argmax) | 0.4762 | Still below `0.50` chance independently |
| Ablation: Soft Voting without XGBoost (`RF+CAT`) | 40 raw | 0.48 (argmax) | 0.5173 | Linear meta-LR degrades ranking independently |
| Bidirectional Forward: `BCCC -> CICIDS Fri` | H2 (28) | 0.00 | 0.2040 | Excl. Suspicious still `0.00%` rec (`0.2843` AUC) |
| Bidirectional Reverse: `CICIDS Fri -> BCCC` | H2 (28) | 0.00 | 0.2449 | Bidirectional zero-shot collapse |

Source: [`STACKING_ABLATION_40FEAT.csv`](../results/cross_dataset/STACKING_ABLATION_40FEAT.csv), [`CROSS_DATASET_PROTOCOL_SEPARATION.csv`](../results/cross_dataset/CROSS_DATASET_PROTOCOL_SEPARATION.csv). *(NR = thresholded recall under identical decision rule not separately reported/applicable.)*

---

## 3. Data Dependence & Strict-Split BCCC Evaluation (`tau = 0.50` Diagnostic vs. Validation-Selected `tau*`)
BCCC `H2` exhibits `72.82%` vector redundancy, `74.0955%` `S0` test vector overlap (`70.70%` at `80k`), `97.97%` host-pair overlap, and `1,586` binary-conflicting groups (`56.79%` of rows).

| Split Protocol (`BCCC-2024`) | CatBoost `F1@0.50` (%) | Stacking `F1@0.50` (%) | Stacking `F1@tau*` (%) | Behaviour Note |
|---|---:|---:|---:|---|
| `S0` Random (Full / Match80k) | 90.54 / 90.40 | 90.95 / 90.69 | 90.99 / 90.70 | Upper bound inflated by recurrence |
| `S1` Feature-Disjoint (Full / Match80k) | 0.00 / 0.00 | 0.00 / 0.00 | 0.00 / 99.71 (`0.20`) | Giant duplicate cluster cliff (`AUC=0.9924`) |
| `S2` Host-Pair Disjoint (Full / Match80k) | 81.48 / 81.46 | 66.08 / 80.62 | 60.34 / 80.32 | Full Stacking hurt by OOF group shrinkage |
| `S3` Chronological (Full / Match80k) | 67.63 / 67.76 | 63.57 / 63.57 | 70.56 / 71.65 (`0.75`) | **At `0.50`, Stacking predicts 100% positive (`FPR=100%`)** due to OOF intercept `+0.7534` |
| `S4` Day-4 Holdout (Full / Match80k) | 69.84 / 69.30 | 69.99 / 69.72 | 70.63 / 70.52 (`0.85`) | `5` unseen Day-4 attack activities |

Source: [`STACKING_STRICT_SPLIT_RESULTS.csv`](../results/strict_splits/STACKING_STRICT_SPLIT_RESULTS.csv), [`S1_S3_DEEP_FORENSICS.csv`](../results/strict_splits/S1_S3_DEEP_FORENSICS.csv).

---

## 4. Frozen Mixed-Domain `M3` & Two-File External `CIC-DDoS2019` Subset
| Test Population | `F1` @ `0.50` (%) | `F1` @ `0.80` (%) | Recall @ `0.80` (%) | BalAcc @ `0.80` (%) | ROC-AUC |
|---|---:|---:|---:|---:|---:|
| BCCC-2024 Test (`N=105,117`) | 90.27 | 90.47 | 84.58 | 91.46 | 0.9624 |
| CICIDS2017 Friday Test (`N=33,862`) | 99.92 | 99.92 | 99.85 | 99.92 | 0.9999 |
| **Represented Harmonic `H_F1`** | **94.85** | **94.96** | — | — | — |
| **CIC-DDoS2019 2-File (`N=916,859`)** | **3.35** | **3.31** (`3.3141`) | **1.685** (`15,301/908,057`) | **50.66** | **0.7001** |

- External `0.80` Precision = `99.7848%` (artefact of `99.04%` positive prevalence; `FPR = 0.3749%` [`33/8,802`]).
- **Per-Attack-Family (`0.80` vs. `8,802` Benign):** `Portmap` `1/186,960` (`0.0005%`, AUC `0.7228`), `Syn` `15,300/606,749` (`2.5216%`, AUC `0.6574`), `UDP` `0/112,475` (`0.00%`, AUC `0.8903`), `UDPLag` `0/1,873` (`0.00%`, AUC `0.8460`).

---

## 5. Contemporary Baselines & Isolation Forest Reconciliation
Uninterrupted 8-core CPU benchmark ([`CLEAN_TIMING_BENCHMARK.csv`](../results/baseline_comparison/CLEAN_TIMING_BENCHMARK.csv)):
RF (`95.00%`, `4.96s`), LightGBM (`95.00%`, `1.93s`), Soft Voting (`94.89%`, `9.08s`), Stacking (`94.85%` @0.50 / `94.98%` @0.80, `32.00s`), XGBoost (`94.84%`, `1.30s`), Class-Weighted XGB M3 (`94.84%`, `1.36s`), CatBoost (`94.80%`, `4.50s`), Logistic Regression (`91.14%`, `1.56s`).

**Isolation Forest Discrepancy Explicitly Reconciled:**
- In [`BASELINE_COMPARISON.csv`](../results/baseline_comparison/BASELINE_COMPARISON.csv) (raw shift scoring `0.5 - s_raw`), benign-only Isolation Forest recorded `Rep_Harmonic_F1 = 23.38%` (`BCCC F1 = 13.31%`, `CICIDS Fri F1 = 96.13%`, `Ext19 Recall = 36.27%`).
- In the uninterrupted rerun [`CLEAN_TIMING_BENCHMARK.csv`](../results/baseline_comparison/CLEAN_TIMING_BENCHMARK.csv) (quantile min-max scaling across M3 train percentiles `[P1, P99]`), it recorded `Rep_H_F1_0.50 = 1.96%` (`0.41%` at validation-selected `tau*=0.75`; `Ext19 Recall = 36.96%` / `33.88%`, `Ext19 AUC = 0.6823`). Both outputs are retained transparently in `results/baseline_comparison/`.

---

## 6. Final Held-Out Multi-Seed Robustness (`17` Stresses, Seeds `{42, 123, 2026}`) & External Provenance
| Model (Val $\tau^*$) | Clean $H_{F_1}$ (%) | Gauss $\sigma=0.05$ (%) | Mean Corrupt $H_{F_1}$ (%) | Mean Drop (pp) | Ext. TP / FP | Ext. Recall (%) | Ext. AUC |
|---|---:|---:|---:|---:|---|---:|---:|
| `Frozen_M3_Stacking` (`0.80`) | 94.96 | 38.21 | 78.82 | 16.14 | 15,301 / 33 | 1.685 | 0.7001 |
| `G1_MixedM3_Stacking` (`0.80`) | 94.98 | 40.19 | 79.09 | 15.89 | 15,301 / 33 | 1.685 | 0.6324 |
| **`G5_JitterAug_Stacking` (`0.80`)** | 94.84 | **94.51** | **90.00** | **4.84** | 15,299 / 26 | 1.685 | 0.7001 |
| `G7_RobustnessBlend` (`0.80`) | 94.94 | 60.16 | 82.42 | 12.52 | 15,301 / 24 | 1.685 | 0.6581 |
| `M3_RF` (`0.50`) | 95.00 | 41.79 | 79.86 | 15.15 | 15,365 / 36 | 1.692 | 0.6566 |

- **`G5` Improvements over `G1`:** `+10.91` pp mean corrupted $H_{F_1}$ (`+54.32` pp at Gaussian $\sigma=0.05$), cutting mean degradation by **`69.54%` (`69.55%` unrounded)** at `-0.14` pp clean delta.
- **Validation Chronology Disclosure:** Earlier single-seed noisy validation (`sigma=0.05, tau=0.50`) slightly favoured blended `G7` (`94.38%` vs. `94.20%` `G5`), whereas multi-seed held-out evaluation at validation-selected `tau*=0.80` decisively favours `G5`.
- **External Provenance:** Rounded recalls near `1.685%` coincide because only ~`15.3k` SYN flows exceed `0.80`; [`CICDDOS2019_MODEL_PROVENANCE.csv`](../results/cross_dataset/CICDDOS2019_MODEL_PROVENANCE.csv) confirms every model produces distinct continuous score arrays (`MAD` vs. `Frozen M3`: `0.0061`–`0.0281`).

---

## 7. Statistical Uncertainty Bounds (`B = 1,000` Replicates, `BCCC_Test`)
- **Row-wise i.i.d. (`N=105,117`):** `[90.06%, 90.50%]` (`0.44` pp width — i.i.d. assumption violated).
- **Host-pair cluster (`13,430` pairs, `1/HHI = 21.62`):** `[71.93%, 95.56%]` (`23.64` pp width, descriptive sensitivity bound).
- **Temporal-window block (`390` windows):** `[80.88%, 94.93%]` (`14.05` pp width, descriptive sensitivity bound).
- **CICIDS Friday Cluster Degeneracy:** `347/1,000` bootstrap draws contain zero positives because 1 pair holds all Friday DDoS flows (`1/HHI = 1.999`).
