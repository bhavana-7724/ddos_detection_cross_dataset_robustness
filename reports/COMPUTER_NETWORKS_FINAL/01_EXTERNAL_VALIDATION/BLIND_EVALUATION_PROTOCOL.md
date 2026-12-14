# Pre-Registered Blind & Expanded External Evaluation Protocol

**Freeze Timestamp (UTC):** `2026-12-12T16:18:10Z`
**Manifest SHA-256:** `3557edd03c6fe3de6cc7c27db9799245b73ddb1a155c16b706aeb7102a0ea99f`
**Features Implementation SHA-256 (`src/jnca_validation/features.py`):** `1bd57181d698f4ad979cfdc8ab5971971ca730b4c718c15cece503b3166c4662`

## 1. Strict Freeze Governance
All 12 candidate models, hyperparameters, preprocessing logic (`H2`, 28 features), label conversion rules, operating thresholds (`tau=0.50` diagnostic and `BCCC_Val + CICIDS_Fri_Val` calibrated `tau*`), and target population definitions listed in `FROZEN_MODEL_MANIFEST.json` were frozen prior to downloading, opening, or reading target labels from expanded CIC-DDoS2019 CSVs or CSE-CIC-IDS2018 AWS S3 files. Zero parameter updates or threshold adjustments are permitted after inspecting external target labels.

## 2. Explicit Target Provenance Separation
1. **Previously Examined Two-File External Baseline (NOT Blind):** `CIC-DDoS2019` `Portmap.csv` + `UDPLag.csv` (`916,859` flows).
2. **Expanded CIC-DDoS2019 (`03-11` Test Day & `01-12` Train Day):** Remaining unexamined capture files from `bencorn/CICDDoS2019`, evaluated strictly out-of-sample (chunked per file, reporting per-capture and per-attack-family metrics alongside pooled totals; single-class captures report specificity/FPR-undefined metrics as `NaN`/undefined).
3. **Previously Unexamined Blind Campaign (`CSE-CIC-IDS2018`):** AWS Open Data (`s3://cse-cic-ids2018/`) DoS/DDoS + Benign captures (`Thursday-15-02-2018`, `Friday-16-02-2018`, `Wednesday-21-02-2018`, and chunked `Thuesday-20-02-2018` where feasible), generated under a distinct 2018 AWS enterprise architecture with CICFlowMeter-V3 (`Tot Fwd Pkts`, etc. mapped losslessly to H2 primitives).
4. **Honest Exposure Caveat:** While target labels were untouched before this freeze, `CSE-CIC-IDS2018` stems from the same research institute (CIC/UNB) and uses CICFlowMeter-V3, and internal prediction checks are run by the research team rather than an external escrow holder. It is therefore classified as a **pre-frozen previously unexamined capture campaign** rather than a third-party escrowed blind trial.

## 3. Frozen Candidate Models & Thresholds
| Model ID | Diagnostic Threshold | Val-Selected Threshold | Val Harmonic F1 | Checkpoint SHA-256 (prefix) |
| --- | ---: | ---: | ---: | --- |
| `Frozen_M3_Stacking` | `0.50` | `0.80` | `94.96%` | `5f50c17728c71a2e...` |
| `G1_MixedM3_Stacking` | `0.50` | `0.80` | `94.99%` | `4df1be0a6d4f6cfd...` |
| `G5_JitterAug_Stacking` | `0.50` | `0.80` | `94.85%` | `bfc9c6b275c5c614...` |
| `G7_RobustnessBlend` | `0.50` | `0.80` | `94.97%` | `854e975566100ef3...` |
| `M3_RandomForest` | `0.50` | `0.50` | `95.02%` | `d4ec68549476f0ae...` |
| `M3_XGBoost` | `0.50` | `0.55` | `94.88%` | `0634103ef492eefc...` |
| `M3_CatBoost` | `0.50` | `0.50` | `94.81%` | `f4ffa6973c5c07a3...` |
| `M3_LightGBM` | `0.50` | `0.50` | `94.88%` | `3e31f273356a8ea9...` |
| `M3_SoftVoting` | `0.50` | `0.50` | `94.92%` | `ba615ec8d4f4cdec...` |
| `M3_LogisticRegression` | `0.50` | `0.75` | `86.36%` | `19aec1070982d451...` |
| `M3_IsolationForest_Raw` | `0.50` | `0.55` | `0.43%` | `8d86a64766777293...` |
| `M3_IsolationForest_Quantile` | `0.50` | `0.75` | `0.52%` | `a40a5a1864601c59...` |
