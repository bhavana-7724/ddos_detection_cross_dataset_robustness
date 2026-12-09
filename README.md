# Beyond Random Splits: An Empirical Study of Cross-Dataset Generalisation and Robustness in Machine Learning-Based DDoS Detection

**Target Journal:** *Journal of Network and Computer Applications* (Elsevier) — *Prepared for submission (not yet submitted, accepted, or published).*  
**Release:** `v2.0.0-jnca`  
**Authors:** Muyo T. Vadeo, Amuluru Bhavana, Bolla Umanjali, Karthik N., Vaani V.  
**Affiliation:** Department of Computer Science and Engineering, National Institute of Technology Puducherry, Karaikal, India.

---

## 1. Overview

Machine learning Distributed Denial of Service (DDoS) detectors routinely report exceeding 94%–99% within-collection accuracy on public flow datasets. However, random stratified splits hide exact feature-vector recurrence, host-pair overlap, temporal confinement, and extractor-specific idiosyncrasies that prevent reliable deployment in unseen network environments.

Rather than claiming a newly invented detector, this repository provides a strictly protocol-separated empirical audit of:
1. **Reproducibility forensics** across legacy 3-class checkpoints and mixed-domain ensembles.
2. **Data dependence & strict-split sensitivity** comparing random, feature-disjoint, host-pair-disjoint, chronological, and capture-day holdouts.
3. **Cross-dataset failure diagnosis** across unharmonised 40-feature transfer (`0.2987` ROC-AUC ablation) and 28-feature harmonised (`H2`) transfer.
4. **Represented-domain corruption robustness** via source-side Gaussian jitter augmentation (`G5`), multi-seed physical/statistical stresses, and calibration analysis.
5. **Statistical reliability** using `1,000`-replicate cluster and temporal-block resampling sensitivity intervals.

---

## 2. Research Contributions

- **Protocol-Separated Three-Dataset Audit:** Strictly separates historical 3-class BCCC classification (`319` processed features), 40-feature zero-shot transfer to complete CICIDS2017 (`2.83M`), `S0`–`S4` strict splits, `M0`–`M4` represented-domain training, and external `CIC-DDoS2019` evaluation.
- **Bit-Exact Historical Recovery & Refit Forensics:** Recovers historical 3-class Stacking (`94.42%` accuracy, `87.75%` Macro-F1) bit-for-bit on the hydrated `float64` matrix (`processed_data.pkl`) and isolates refit probability drift (`max |dp| = 0.1907`) solely to `XGBoost` OpenMP boundary summation sensitivity.
- **Below-Chance ROC-AUC Ablation (`0.2987`):** Rules out class-label inversion on complete CICIDS2017 and isolates how linear meta-learning degrades ranking (`0.4762` without XGBoost vs. `0.5173` soft voting) before embedded XGBoost (`0.2523`) deepens rank reversal.
- **Disentangling Five Dependence Mechanisms:** Evaluates **both** CatBoost and leakage-free out-of-fold Stacking across `S0`–`S4`, explaining the `S1` duplicate-cluster cliff and `S3` chronological meta-intercept collapse (`100%` FPR at threshold `0.50`).
- **Contemporary Baselines & Imbalance Analysis:** Uninterrupted 8-core CPU timing and performance comparison across nine model configurations (`LR`, `RF`, `XGBoost`, `CatBoost`, `LightGBM`, benign-only `IsolationForest`, `CW-XGBoost`, `SoftVoting`, `Stacking`) and six resampling/balancing strategies (`IMB_01`–`IMB_06`).
- **Controlled Corruption Robustness (`G5`):** Improves held-out multi-seed (`{42, 123, 2026}`) mean corrupted harmonic F1 across 17 stresses from `79.09%` (`G1`) to **`90.00%`** (`+10.91` pp) and Gaussian noise robustness (`sigma = 0.05`) from `40.19%` to **`94.51%`** without falsely claiming external domain generalisation.
- **Cluster-Aware Statistical Sensitivity:** Demonstrates `53.6x` widening of 95% bounds under `13,430` host-pair clusters (`23.64` pp width, `1/HHI = 21.62`) relative to i.i.d. flow resampling (`0.44` pp).

---

## 3. Experimental Architecture

<p align="center">
  <img src="figures/architecture/fig01_experimental_architecture.png" alt="End-to-End Experimental Architecture" width="92%"/>
</p>

---

## 4. Datasets

Raw datasets are not distributed in this repository. Official UNB CIC download links, staging layouts, environment variables (`configs/datasets/datasets.yaml`), and all 11 verified SHA-256 checksums are documented in [`data/README.md`](data/README.md) and [`data/dataset_manifest.json`](data/dataset_manifest.json).

| Collection | Extractor | Records (`N`) | Role in Study | Official Source |
|---|---|---:|---|---|
| **BCCC-cPacket-Cloud-DDoS-2024** | NTLFlowLyzer | 700,774 | 3-class source (`Benign/Attack/Suspicious`) & binary `M3`/`S0–S4` | [UNB CIC](https://www.unb.ca/cic/datasets/) |
| **CICIDS2017 (Complete, 8 CSVs)** | CICFlowMeter | 2,830,743 | Historical 40-feat zero-shot target & 14-family audit | [UNB CICIDS2017](https://www.unb.ca/cic/datasets/ids-2017.html) |
| **CICIDS2017 (Friday DDoS)** | CICFlowMeter | 225,745 | Represented binary LOIC DDoS domain (`M3`/`S0`/`S3`) | Same as above |
| **CIC-DDoS2019 (2-File Subset)** | CICFlowMeter | 916,859 | External testing-day files (`Portmap.csv`, `UDPLag.csv`; `99.04%` positive) | [UNB CIC-DDoS2019](https://www.unb.ca/cic/datasets/ddos-2019.html) |

---

## 5. Models & Methodology

- **Base Ensembles & Stacking:** Random Forest (`100` trees, `depth=15`), XGBoost (`100`, `depth=6`, `lr=0.10`), CatBoost (`100`, `depth=6`, `l2=5`), equal Soft Voting, and 3-fold OOF `LogisticRegression` Stacking (`configs/models/ensembles.yaml`).
- **`H2` Harmonisation (`28` features):** Removes 10 identifier/metadata columns, converts CIC microseconds to seconds, floors zero-duration denominators at `1e-4 s`, applies `log1p` rate compression, clips negative headers at `0.0`, and computes `4` derived behavioural features ([`docs/FEATURE_HARMONISATION.md`](docs/FEATURE_HARMONISATION.md)).
- **Domain Compositions (`M0`–`M4`):** Contrast single-source (`M0`, `M1`), uniform random (`M2`), strictly balanced `20k x 4` cell (`M3`), and inverse-weighted (`M4`) training; validation locks `tau* = 0.80` prior to test exposure.
- **Robustness Variants (`G1`, `G5`, `G7`):** `G1` is clean `M3` Stacking (`80k`); `G5` concatenates clean `M3` with one Gaussian-jittered copy (`160k`, scale `0.05 * sigma_BCCC`, seed `77`, non-negative clipped); `G7` forms equal blend `0.5 * p_G1 + 0.5 * p_G5`.

---

## 6. Main Results Summary

### Historical 3-Class (`319` Features) & Strict-Split `H2` (`BCCC-2024`, `tau = 0.50`)
| Protocol | Model | Score | Key Qualification |
|---|---|---:|---|
| 3-Class Random (`70/15/15`) | Stacking / RF / XGB / CAT | **94.42%** Acc (`87.75%` Macro-F1) | Recovered bit-exact on hydrated `float64` `processed_data.pkl` |
| `S0` Random (`H2`) | CatBoost / Stacking | `90.54%` / `90.95%` Attack F1 | Masked by `74.10%` test vector & `97.97%` host-pair overlap |
| `S2` Host-Pair Disjoint (`H2`) | CatBoost / Stacking | `81.48%` / `66.08%` Attack F1 | Disjoint endpoint splits reveal sharp drop |
| `S3` Chronological (`H2`) | CatBoost / Stacking | `67.63%` / `63.57%` Attack F1 | Stacking predicts 100% positive (`100%` FPR) at `0.50` via OOF skew |
| `S4` Day-4 Holdout (`H2`) | CatBoost / Stacking | `69.84%` / `69.99%` Attack F1 | Holds out `5` unseen Day-4 attack activities |

<p align="center">
  <img src="figures/generalisation/fig04_strict_splits_catboost_vs_stacking.png" alt="Strict Splits Comparison" width="90%"/>
</p>

### Cross-Dataset Transfer Failure & Represented vs. External Evaluation
| Evaluation Population | Protocol | Attack Recall (%) | Attack F1 (%) | ROC-AUC |
|---|---|---:|---:|---:|
| BCCC -> Complete CICIDS2017 (`2.83M`) | Historical 40-feat (Argmax) | `0.2719` | `0.4275` | `0.2987` |
| `BCCC -> CICIDS Fri` / `CICIDS Fri -> BCCC` | Bidirectional H2 zero-shot | `0.00` / `0.00` | `0.00` / `0.00` | `0.2040` / `0.2449` |
| **Frozen `M3` Represented (`tau* = 0.80`)** | BCCC (`90.47%`) / CICIDS Fri (`99.92%`) | `84.58` / `99.85` | **`94.96`** (`H_F1`) | `0.9624` / `0.9999` |
| **Frozen `M3` External `CIC-DDoS2019` (`tau* = 0.80`)** | 2-File subset (`N=916,859`) | **`1.685`** (`15,301/908,057`) | **`3.31`** | **`0.7001`** |

Per-family breakdown at `0.80` vs. `8,802` Benign: `Portmap` `1/186,960` (`0.0005%`, AUC `0.7228`), `Syn` `15,300/606,749` (`2.522%`, AUC `0.6574`), `UDP` `0/112,475` (`0.00%`, AUC `0.8903`), `UDPLag` `0/1,873` (`0.00%`, AUC `0.8460`). Full baseline tables and Isolation Forest protocol reconciliation (`1.96%` quantile-scaled vs. `23.38%` uncalibrated shift) appear in [`docs/RESULTS.md`](docs/RESULTS.md).

<p align="center">
  <img src="figures/generalisation/fig05_40feat_ablation_roc_pr.png" alt="40-Feat ROC-AUC Ablation" width="48%"/>
  <img src="figures/generalisation/fig06_cicddos2019_family_roc_pr.png" alt="CIC-DDoS2019 Family Evaluation" width="48%"/>
</p>

---

## 7. Main Improvement: Source Jitter Augmentation (`G5`)

Across all 17 held-out stress conditions (`Gaussian`, `Type-Aware Physical`, `Independent/Group Missingness`, `Outliers`) over seeds `{42, 123, 2026}` at validation-selected thresholds, **`G5` improves mean corrupted harmonic F1 from `79.09%` (`G1`) to `90.00%` (`+10.91` pp)** and lifts Gaussian noise (`sigma = 0.05`) from `40.19%` to **`94.51%`** (`+54.32` pp), cutting mean degradation by **`69.54%` (`69.55%` unrounded)** at just `-0.14` pp clean cost. Yet `G5` external `CIC-DDoS2019` recall remains `1.685%` (`TP=15,299`, `MAD=0.0112` vs. Frozen `M3`), proving telemetry noise robustness does not cure cross-dataset shift.

| Model (Val `tau*`) | Clean $H_{F_1}$ (%) | Gaussian `sigma=0.05` (%) | Mean Corrupted $H_{F_1}$ (%) | Mean Drop (pp) | Ext. Recall (%) |
|---|---:|---:|---:|---:|---:|
| `Frozen_M3_Stacking` (`0.80`) | `94.96` | `38.21` | `78.82` | `16.14` | `1.685` |
| `G1_MixedM3_Stacking` (`0.80`) | `94.98` | `40.19` | `79.09` | `15.89` | `1.685` |
| **`G5_JitterAug_Stacking` (`0.80`)** | `94.84` | **`94.51`** | **`90.00`** | **`4.84`** | `1.685` |
| `G7_RobustnessBlend` (`0.80`) | `94.94` | `60.16` | `82.42` | `12.52` | `1.685` |
| `M3_RF` (`0.50`) | `95.00` | `41.79` | `79.86` | `15.15` | `1.692` |

<p align="center">
  <img src="figures/robustness/fig12_sec15_robustness_comparison.png" alt="Held-Out Multi-Seed Robustness" width="48%"/>
  <img src="figures/statistics/fig13_statistical_uncertainty_intervals.png" alt="Statistical Uncertainty Intervals" width="48%"/>
</p>

---

## 8. Reproducibility & Verification

```bash
git clone https://github.com/bhavana-7724/ddos_detection_cross_dataset_robustness.git
cd ddos_detection_cross_dataset_robustness
pip install -r requirements.txt

# Level 1: Lightweight public CI & integrity checks (zero raw datasets required)
python scripts/prepare_datasets.py --print-config
python -m pytest -v tests/test_release_reproducibility.py tests/test_jnca_revision.py -k "not frozen_artifacts_integrity"
```

For Level 2 (stored-prediction & SHA-256 verification) and Level 3 (full dataset pipeline reproduction), see [`REPRODUCIBILITY.md`](REPRODUCIBILITY.md) and [`docs/REPRODUCIBILITY.md`](docs/REPRODUCIBILITY.md).

---

## 9. Repository Structure

```text
ddos_detection_cross_dataset_robustness/
├── README.md, REPRODUCIBILITY.md, CITATION.cff, CHANGELOG.md, CONTRIBUTING.md, pyproject.toml
├── requirements.txt, requirements-dev.txt, .env.example, .gitignore
├── .github/workflows/tests.yml
├── configs/
│   ├── jnca_validation_config.json
│   ├── datasets/datasets.yaml
│   ├── models/ensembles.yaml
│   ├── experiments/protocols.yaml
│   └── robustness/corruption_grid.yaml
├── data/
│   ├── README.md, dataset_manifest.json, .env.example
├── src/
│   ├── {data_preprocessing,models,ensemble,robustness}.py
│   ├── cross_dataset/              # Historical 40-feature common pipeline
│   ├── bidirectional_generalization/
│   ├── paper_final/                # Historical baseline pipeline
│   ├── jnca_validation/            # H2 extractor, Experiments 0-7, verifier
│   ├── jnca_revision/              # Phases 0-16 comprehensive revision suite
│   ├── jnca_closure/               # Forensic diagnostics & clean timing/Sec 15 suite
│   └── jnca_submission_final/      # Frozen-threshold & group-stacking audits
├── scripts/
│   ├── prepare_datasets.py
│   └── reproduce_jnca_results.py
├── results/                        # 53 curated machine-readable CSV/JSON tables + RESULT_INDEX.csv
├── figures/                        # 13 publication figures (PNG + PDF) + README gallery
├── docs/                           # 8 detailed technical & traceability manuals
├── paper/README.md                 # Manuscript preparation & release statement
└── tests/                          # Automated unit, release, revision, & closure suites
```

---

## 10. Results, Figures & Technical Manuals

- [`results/RESULT_INDEX.csv`](results/RESULT_INDEX.csv) — Index of all verified CSV/JSON tables across all 9 empirical categories.
- [`figures/README.md`](figures/README.md) — Gallery linking all 13 main figures (`fig01`–`fig13`).
- [`docs/PAPER_ARTIFACT_MAPPING.md`](docs/PAPER_ARTIFACT_MAPPING.md) — Exact traceability between manuscript Sections 3–13, figures, tables, scripts, and configs.
- [`docs/RESULTS.md`](docs/RESULTS.md) | [`docs/EXPERIMENTAL_PROTOCOLS.md`](docs/EXPERIMENTAL_PROTOCOLS.md) | [`docs/MODEL_CONFIGURATIONS.md`](docs/MODEL_CONFIGURATIONS.md) | [`docs/LIMITATIONS.md`](docs/LIMITATIONS.md)

---

## 11. Limitations & Honest Qualifications

1. **Unseen-Domain Failure:** Cross-dataset attack recall remains `1.685%` on `CIC-DDoS2019` across nine baselines and calibration; supervised zero-shot deployment is unsafe without target adaptation.
2. **Subset Scope & Prior Inspection:** External evaluation covers `Portmap.csv` and `UDPLag.csv` (`99.04%` positive), with summary metrics previously inspected during research development.
3. **Resampling Qualification:** `13,430`-pair (`23.64` pp) and `390`-window (`14.05` pp) bootstrap bounds are descriptive sensitivity intervals rather than formal i.i.d. confidence intervals.
4. **Historical Checkpoints & Checksums:** Earliest 3-class pickles remain unhydrated stubs; large checkpoints (`*.pkl`) and raw data are excluded from GitHub (`.gitignore`).
5. **Independent Reproduction (`E10`):** Local clean checks pass; independent third-party reproduction from the public repository remains **pending** external verification.

See [`docs/LIMITATIONS.md`](docs/LIMITATIONS.md) for the complete enumeration.

---

## 12. Manuscript & Supplementary Material

Details of manuscript preparation, verified highlights, and the boundary between public code/artifacts and private pre-submission review files are summarised in [`paper/README.md`](paper/README.md).

---

## 13. Citation

Please cite the software repository (`CITATION.cff`):
```bibtex
@software{vadeo2026ddos_robustness,
  author       = {Vadeo, Muyo T. and Bhavana, Amuluru and Umanjali, Bolla and Karthik, N. and Vaani, V.},
  title        = {Beyond Random Splits: An Empirical Study of Cross-Dataset Generalisation and Robustness in Machine Learning-Based DDoS Detection},
  year         = {2026},
  version      = {2.0.0-jnca},
  url          = {https://github.com/bhavana-7724/ddos_detection_cross_dataset_robustness}
}
```
Base reference paper: L. Tawalbeh, R. Almomani, and A. Daraghmeh, *"Enhanced Detection of Distributed Denial of Service Attacks in Cloud Platforms Using Machine Learning,"* Cluster Computing, vol. 29, article 200, 2026. DOI: [`10.1007/s10586-025-05897-7`](https://doi.org/10.1007/s10586-025-05897-7).

---

## 14. Authors & Acknowledgements

Muyo T. Vadeo, Amuluru Bhavana, Bolla Umanjali, Karthik N., and Vaani V. — Department of Computer Science and Engineering, National Institute of Technology Puducherry, Karaikal, India.

---

## 15. License

- **Source Code & Documentation:** License selection is **pending repository owner approval** (`No OSI LICENSE file currently committed`; contact repository maintainers before commercial or redistribution use).
- **Datasets:** Governed strictly by their original third-party UNB CIC dataset licenses (`BCCC-cPacket-Cloud-DDoS-2024`, `CICIDS2017`, `CIC-DDoS2019`).
