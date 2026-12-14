# Beyond Random Splitting: An Empirical Analysis on Robustness and Cross-Dataset Generalisation for Machine Learning-Based DDoS Detection

**Target Journal:** *Computer Networks* (Elsevier) — targeted revision of the 20-page manuscript (*prepared for submission; not yet submitted, accepted, or published*).  
**Branch:** `release/computer-networks-revision` (`v3.0.0-comnet`, preserving historical `v2.0.0-jnca` and `main`)  
**Authors:** Muyo T. Vadeo, Amuluru Bhavana, Bolla Umanjali, Karthik N., Vaani V.  
**Affiliation:** Department of Computer Science and Engineering, National Institute of Technology Puducherry, Karaikal, India.

---

## 1. Overview

Machine learning Distributed Denial of Service (DDoS) detectors routinely report exceeding 94%–99% within-collection accuracy on public flow datasets. However, random stratified splits hide exact feature-vector recurrence, host-pair overlap, temporal confinement, and flow-extractor idiosyncrasies that prevent reliable deployment in unseen network environments.

Rather than claiming a newly invented detector, this repository provides a strictly protocol-separated empirical audit of:
1. **Reproducibility forensics** across all 22 locally hydrated legacy 3-class checkpoints (`stacking_model.pkl`: `94.4205%` bit-exact) and mixed-domain M3 refits.
2. **Data dependence & strict-split sensitivity** comparing random, feature-disjoint, host-pair-disjoint, chronological, and capture-day holdouts (`S0`–`S4`).
3. **Expanded cross-dataset generalisation & below-chance ROC-AUC** across 40-feature transfer (`0.2987` Mann–Whitney-verified ROC-AUC), 28-feature `H2` transfer, expanded 18-file `CIC-DDoS2019` (`70.43M` flows), and pre-frozen `CSE-CIC-IDS2018` (`3.15M` DoS/DDoS + `1.05M` BruteForce control).
4. **Controlled flow-extractor dependence** comparing source-compiled `NTLFlowLyzer` (`d99cd53`) and `CICFlowMeter-4.0` (`98a5eba`) on identical PCAPs, common-extractor probes, and 22-file negative `Fwd Header Length` counts.
5. **Represented-domain corruption robustness** via source-side Gaussian jitter augmentation (`G5`) across `18` verified stress conditions and `1,000`-replicate cluster sensitivity intervals.

---

## 2. Research Contributions & Professor-Correction Coverage

- **Expanded Four-Dataset External Evaluation (`PC1`):** Retains the development-exposed 2-file `CIC-DDoS2019` subset (`916,859` flows) separately and scales zero-shot evaluation under a SHA-256 pre-frozen manifest (`FROZEN_MODEL_MANIFEST.json`) to all 18 `CIC-DDoS2019` captures (`70,427,637` flows) and pre-frozen `CSE-CIC-IDS2018` (`3,145,724` DoS/DDoS + `1,048,575` BruteForce negative control).
- **Controlled Flow-Extractor & Same-PCAP Analysis (`PC2`):** Compiles `NTLFlowLyzer` (`d99cd53`) and `CICFlowMeter-4.0` (`98a5eba`) from source, exposing UDP omission (`3,036` vs. `190,975` flows on `SliceA_0311_Portmap`), `BasicFlow.firstPacket()` payload double-counting, `15.32–36.04 pp` cross-extractor $F_1$ drops, `0.47%` external recall (`0.1753` ROC-AUC) even under common `NTLFlowLyzer` extraction, and `8,779,248` negative `Fwd Header Length` rows across `CIC-DDoS2019` (`0` in examined `CSE-CIC-IDS2018`).
- **Mathematical Below-Chance ROC-AUC Verification (`PC3`):** Exact Mann–Whitney rank-sum calculation reproduces `scikit-learn` (`0.298674` vs. `0.298674`; $\mathrm{AUC}(1-s)=0.701326$) on all `2,830,743` `CICIDS2017` flows, isolating embedded `XGBoost` rank inversion (`0.2523`) compounded by linear meta-learning (`0.4762` without XGBoost vs. `0.5173` soft voting).
- **Bit-Exact Historical Checkpoint Recovery (`PC4`):** All `22` legacy and frozen artifacts are locally hydrated and SHA-256 verified; direct evaluation of `checkpoints/stacking_model.pkl` recovers `94.4205%` accuracy (`87.7477%` Macro-$F_1$) bit-for-bit on hydrated `float64` `processed_data.pkl`, while M3 refit differences are reconciled across per-stratum `RandomState(42)` (`68/87` flips) vs. sequential RNG (`590/516` and `628/522` flips).
- **Independent Reproduction Package (`PC5`):** Provides Level A/B/C reproduction protocols ([`docs/INDEPENDENT_REPRODUCTION.md`](docs/INDEPENDENT_REPRODUCTION.md)), `150`-row master registry, `48/48` passing automated tests, and `18/18` manuscript numerical checks, while honestly marking third-party human reproduction **PENDING**.
- **Controlled Corruption Robustness (`G5`) & Cluster Uncertainty:** `G5` jitter augmentation lifts mean corrupted harmonic $F_1$ across `18` stress conditions from `79.09%` (`G1`) to **`90.00%`** (`+10.91` pp; grouped-OOF verified) and Gaussian noise ($\sigma=0.05$) from `40.19%` to **`94.51%`**, while `13,430` host-pair clusters span `23.64` pp (`53.6x` wider than i.i.d. `0.44` pp).

---

## 3. Experimental Architecture

<p align="center">
  <img src="figures/architecture/fig01_experimental_architecture.png" alt="End-to-End Experimental Architecture" width="92%"/>
</p>

---

## 4. Datasets

Raw datasets are not distributed in this repository. Official UNB CIC download links, staging layouts, environment variables (`configs/datasets/datasets.yaml`), and SHA-256 checksums are documented in [`data/README.md`](data/README.md) and [`data/dataset_manifest.json`](data/dataset_manifest.json).

| Collection | Extractor | Records (`N`) | Role in Study | Official Source |
|---|---|---:|---|---|
| **BCCC-cPacket-Cloud-DDoS-2024** | NTLFlowLyzer | 700,774 | 3-class source (`Benign/Attack/Suspicious`) & binary `M3`/`S0–S4` | [UNB CIC](https://www.unb.ca/cic/datasets/) |
| **CICIDS2017 (Complete, 8 CSVs)** | CICFlowMeter | 2,830,743 | Historical 40-feat zero-shot target & 14-family audit | [UNB CICIDS2017](https://www.unb.ca/cic/datasets/ids-2017.html) |
| **CICIDS2017 (Friday DDoS)** | CICFlowMeter | 225,745 | Represented binary LOIC DDoS domain (`M3`/`S0`/`S3`) | Same as above |
| **CIC-DDoS2019 (2-File Subset)** | CICFlowMeter | 916,859 | Development-exposed external target (`Portmap.csv`, `UDPLag.csv`; `99.04%` positive) | [UNB CIC-DDoS2019](https://www.unb.ca/cic/datasets/ddos-2019.html) |
| **CIC-DDoS2019 (Expanded, 18 CSVs)** | CICFlowMeter | 70,427,637 | Expanded Day 03-11 + Day 01-12 external evaluation (`99.79%` positive) | Same as above |
| **CSE-CIC-IDS2018 (3 DoS/DDoS CSVs)** | CICFlowMeter | 3,145,724 | Pre-frozen external confirmation (AWS Excel `1,048,576`-line cap; `42.63%` positive) | [UNB CSE-CIC-IDS2018](https://www.unb.ca/cic/datasets/ids-2018.html) |
| **CSE-CIC-IDS2018 (BruteForce)** | CICFlowMeter | 1,048,575 | Non-DDoS negative-control evaluation (`Wednesday-14-02-2018`; `36.33%` positive) | Same as above |

---

## 5. Main Results Summary

### Historical 3-Class (`319` Features) & Strict-Split `H2` (`BCCC-2024`, $\tau = 0.50$)
| Protocol | Model | Score | Key Qualification |
|---|---|---:|---|
| 3-Class Random (`70/15/15`) | Stacking / RF / XGB / CAT | **94.4205%** Acc (`87.7477%` Macro-F1) | Bit-exact on hydrated `stacking_model.pkl` & `float64` `processed_data.pkl` |
| `S0` Random (`H2`) | CatBoost / Stacking | `90.54%` / `90.95%` Attack $F_1$ | Masked by `74.10%` test vector & `97.97%` host-pair overlap |
| `S2` Host-Pair Disjoint (`H2`) | CatBoost / Stacking | `81.48%` / `66.08%` Attack $F_1$ | Disjoint endpoint splits reveal sharp drop |
| `S3` Chronological (`H2`) | CatBoost / Stacking | `67.63%` / `63.57%` Attack $F_1$ | Stacking predicts 100% positive (`100%` FPR) at `0.50` via OOF skew |
| `S4` Day-4 Holdout (`H2`) | CatBoost / Stacking | `69.84%` / `69.99%` Attack $F_1$ | Holds out `5` unseen Day-4 attack activities |

### Expanded External, Pre-Frozen Confirmation & Common-Extractor Results
| Model | Dataset / Protocol | Recall (%) | ROC-AUC | Qualification |
|---|---|---:|---:|---|
| `Frozen_M3_Stacking` ($\tau^*=0.80$) | `CIC-DDoS2019` (2-File, `916,859`) | `1.685` | `0.7001` | Exact 100%-pop AUC (`0.700111`); dev-exposed |
| `Frozen_M3_Stacking` ($\tau^*=0.80$) | `CIC-DDoS2019` (18-File, `70.43M`) | `0.18` | `0.7552` | Strided AUC (`0.755249`); zero-shot collapse |
| `Frozen_M3_Stacking` ($\tau^*=0.80$) | `CSE-CIC-IDS2018` (DoS/DDoS, `3.15M`) | `10.42` | `0.5595` | Exact 100%-pop AUC (`0.559548`; `0.5623` strided) |
| `M3_IsolationForest_Raw` ($\tau=0.55$) | `CIC-DDoS2019` (18-File, `70.43M`) | `78.16` | `0.8868` | `2.96%` FPR; drops to `0.13%` (`0.2030` AUC) on IDS2018 |
| `M3_IsolationForest_Quantile` ($\tau=0.75$) | `CIC-DDoS2019` (18-File, `70.43M`) | `90.07` | `0.8877` | Uses frozen source-only M3 `[p1, p99]` quantiles; `5.91%` FPR |
| `BCCC_Only_NTL` (Common Extractor) | `CIC-DDoS2019` TCP (`19,325` flows) | `0.47` | `0.1753` | Eliminating extractor shift does not restore transfer |

### Below-Chance ROC-AUC (`CICIDS2017`, `2,830,743` flows) & `G5` Robustness (`18` Stresses)
- **ROC-AUC Verification (`common_stacking.pkl`):** `scikit-learn` (`0.298674`) = Mann–Whitney rank-sum (`0.298674`); complemented $\mathrm{AUC}(1-s) = 0.701326$ (diagnostic only). Embedded `XGBoost` scores `0.2523`, while `RF+CatBoost` Stacking without `XGBoost` still scores `0.4762` (vs. `0.5173` soft voting).
- **`G5` Source Jitter (`{42, 123, 2026}`):** Mean corrupted $H_{F_1}$ across `18` verified stress conditions rises from `79.09%` (`G1`) to **`90.00%`** (`+10.91` pp; `-69.54%` drop reduction), and Gaussian noise ($\sigma=0.05$) rises from `40.19%` to **`94.51%`** (confirmed under grouped-OOF twin check), while external recall remains unchanged (`0.18%`–`1.685%`).

---

## 6. Reproducibility & Automated Verification

```bash
git clone https://github.com/bhavana-7724/ddos_detection_cross_dataset_robustness.git
cd ddos_detection_cross_dataset_robustness
pip install -r requirements.txt

# Level A: Lightweight public CI & integrity checks (zero raw datasets required)
python scripts/prepare_datasets.py --print-config
python -m pytest -v tests/test_release_reproducibility.py tests/test_jnca_revision.py tests/test_comnet_revision.py -k "not frozen_artifacts_integrity and not hydrated_historical_stacking_checkpoint_present and not pre_blind_manifest_and_protocol_hashes and not comnet_deliverables_when_generated"
```

For full Level A/B/C reproduction commands and the independent evaluator report template, see [`docs/INDEPENDENT_REPRODUCTION.md`](docs/INDEPENDENT_REPRODUCTION.md) and [`REPRODUCIBILITY.md`](REPRODUCIBILITY.md).

---

## 7. Repository Structure

```text
ddos_detection_cross_dataset_robustness/
├── README.md, REPRODUCIBILITY.md, CITATION.cff, CHANGELOG.md, CONTRIBUTING.md, pyproject.toml
├── requirements.txt, requirements-dev.txt, .env.example, .gitignore
├── .github/workflows/tests.yml
├── configs/                        # Dataset, model, protocol & corruption YAML/JSON configs
├── data/                           # README.md & dataset_manifest.json (raw CSVs excluded)
├── src/
│   ├── {data_preprocessing,models,ensemble,robustness}.py
│   ├── cross_dataset/              # Historical 40-feature common pipeline
│   ├── bidirectional_generalization/
│   ├── paper_final/                # Historical baseline pipeline
│   ├── jnca_validation/            # H2 extractor, Experiments 0-7, verifier
│   ├── jnca_revision/              # Phases 0-16 comprehensive revision suite
│   ├── jnca_closure/               # Forensic diagnostics & clean timing/Sec 15 suite
│   ├── comnet_revision/            # PC1-PC5 verification (18-file DDoS19, IDS2018, PCAPs, AUC)
│   └── comnet_final/               # Final forensic checks, artifact builder & targeted revision
├── scripts/                        # prepare_datasets.py & reproduction entry points
├── results/                        # Curated machine-readable CSV/JSON tables
├── figures/                        # Publication figures (PNG + PDF) + gallery
├── docs/                           # Technical manuals, PAPER_ARTIFACT_MAPPING.md & INDEPENDENT_REPRODUCTION.md
└── tests/                          # Automated test suites (48/48 passing locally)
```

---

## 8. Limitations & Honest Qualifications

1. **Unseen-Domain Failure:** Zero-shot supervised recall collapses on `CIC-DDoS2019` (`1.685%` 2-file; `0.18%` 18-file) and `CSE-CIC-IDS2018` (`10.42%`); deployment without target adaptation is unsafe.
2. **Pre-Frozen Confirmation vs. Independent Blind Test:** The 2-file `CIC-DDoS2019` subset was development-exposed; expanded 18-file `CIC-DDoS2019` and `CSE-CIC-IDS2018` were evaluated under a SHA-256 pre-frozen manifest (`FROZEN_MODEL_MANIFEST.json`) rather than an externally audited blind evaluation.
3. **Extractor-Version Scope:** Findings apply specifically to tested `NTLFlowLyzer` (`d99cd53`) and `CICFlowMeter-4.0` (`98a5eba`) commits/configurations.
4. **Large Artifacts Excluded:** Raw datasets, PCAPs, and large checkpoints (`*.pkl`, `*.joblib`) are excluded from GitHub via `.gitignore`; SHA-256 checksums and reconstruction commands are provided.
5. **Independent Third-Party Reproduction (`PC5`):** Local automated tests (`48/48`) and numerical checks (`18/18`) pass, while **independent third-party human reproduction remains PENDING**.

---

## 9. Citation, Authors & License

```bibtex
@software{vadeo2026ddos_comnet,
  author       = {Vadeo, Muyo T. and Bhavana, Amuluru and Umanjali, Bolla and Karthik, N. and Vaani, V.},
  title        = {Beyond Random Splitting: An Empirical Analysis on Robustness and Cross-Dataset Generalisation for Machine Learning-Based DDoS Detection},
  year         = {2026},
  version      = {3.0.0-comnet},
  url          = {https://github.com/bhavana-7724/ddos_detection_cross_dataset_robustness}
}
```
- **Base reference paper:** L. Tawalbeh, R. Almomani, and A. Daraghmeh, *"Enhanced Detection of Distributed Denial of Service Attacks in Cloud Platforms Using Machine Learning,"* Cluster Computing, vol. 29, article 200, 2026. DOI: [`10.1007/s10586-025-05897-7`](https://doi.org/10.1007/s10586-025-05897-7).
- **License:** Source code license selection is **pending repository owner approval** (`No OSI LICENSE file currently committed`). Datasets are governed by their original UNB CIC licenses.
