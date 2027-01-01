# Beyond Random Splits: Generalisation and Robustness in Machine Learning-Based DDoS Detection

**Target Journal:** *Computer Networks* (Elsevier) — *manuscript under revision / prepared for submission; not yet submitted, accepted, or published.*  
**Revision Branch:** `revision/comnet-major-review-v4` (proposed release tag `v4.0.0-comnet`; preserves `v3.0.0-comnet`, `v2.0.0-jnca`, and `main`)  
**Authors:** Muyo T. Vadeo, Amuluru Bhavana, Bolla Umanjali, Karthik N., Vaani V.  
**Affiliation:** Department of Computer Science and Engineering, National Institute of Technology Puducherry, Karaikal, India.

---

## 1. Research Motivation, Questions & Central Contributions

Machine learning (ML) Distributed Denial of Service (DDoS) detectors routinely report 94%–99% accuracy under random within-dataset splits. However, random row-level splits mask feature-vector recurrence, host-pair overlap, temporal confinement, and flow-extractor implementation differences, which undermine deployment in unseen network environments. Rather than claiming a newly invented detector or universal superiority, this study provides a protocol-separated empirical investigation organised around **three research questions** and **three central contributions**:

### Three Research Questions
- **RQ1 (Dependence-Aware Evaluation):** How strongly do feature-vector recurrence, host-pair overlap, and chronological separation alter apparent detection performance relative to conventional random splits?
- **RQ2 (Cross-Dataset Generalisation & Extractor Dependence):** To what extent do DDoS detectors transfer across independent dataset collections and distinct flow-extraction implementations (`NTLFlowLyzer` vs. `CICFlowMeter`), and what causes severe cross-dataset failure and below-chance ROC-AUC?
- **RQ3 (Corruption Robustness & Its External Limits):** Does training-time Gaussian jitter augmentation improve robustness against synthetic feature perturbations within represented domains, and do those gains transfer to unseen network domains?

### Three Central Contributions
1. **Dependence-Aware & Chronological Audit (`S0`–`S4`):** Quantifies exact feature-vector recurrence (`72.82%` in `BCCC-2024`), host-pair overlap (`97.97%`), and chronological threshold collapse (Stacking `63.57%` Attack $F_1$ with `100%` FPR at $\tau=0.50$), showing that high $F_1$ on random splits masks severe operational fragility.
2. **Cross-Dataset, Extractor-Dependence & Below-Chance AUC Forensics:** Combines controlled same-PCAP `NTLFlowLyzer` (`d99cd53`) vs. `CICFlowMeter-4.0` (`98a5eba`) experiments, 28-feature `H2` harmonisation, exact Mann–Whitney AUC-inversion verification (`0.298674`), and four-dataset external evaluation (`70.43M` `CIC-DDoS2019` flows; `3.15M` `CSE-CIC-IDS2018` DoS/DDoS + `1.05M` BruteForce control).
3. **Controlled Corruption Robustness & Paired Uncertainty Analysis:** Evaluates `G5` training-time Gaussian jitter augmentation across `18` synthetic stress conditions and three test-time corruption-realisation seeds (`{42, 123, 2026}` on single trained checkpoints), alongside cluster/temporal resampling and per-capture external recall variability.

---

## 2. Datasets & Methodology

Raw datasets are not distributed in this repository. Official download instructions, staging layouts, and SHA-256 manifests are in [`data/README.md`](data/README.md) and [`data/dataset_manifest.json`](data/dataset_manifest.json).

| Collection | Extractor | Valid Flows (`N`) | Role & Exposure Status | Official Source |
|---|---|---:|---|---|
| **BCCC-cPacket-Cloud-DDoS-2024** | NTLFlowLyzer | 700,774 | Source (3-class `Benign/Attack/Suspicious` & binary `M3`/`S0–S4`) | [UNB CIC](https://www.unb.ca/cic/datasets/) |
| **CICIDS2017 (Complete, 8 CSVs)** | CICFlowMeter | 2,830,743 | Historical 40-feature zero-shot target & 14-family audit | [UNB CICIDS2017](https://www.unb.ca/cic/datasets/ids-2017.html) |
| **CICIDS2017 (Friday DDoS)** | CICFlowMeter | 225,745 | Represented binary LOIC DDoS domain (`M3`/`S0`/`S3`; 1 attack host pair) | Same as above |
| **CIC-DDoS2019 (2-File Subset)** | CICFlowMeter | 916,859 | **Development-exposed** external target (`Portmap.csv`, `UDPLag.csv`; `99.04%` positive) | [UNB CIC-DDoS2019](https://www.unb.ca/cic/datasets/ddos-2019.html) |
| **CIC-DDoS2019 (Expanded, 18 CSVs)** | CICFlowMeter | 70,427,637 | Expanded Day 03-11 + Day 01-12 frozen confirmation (`99.84%` positive; includes 2-file subset) | Same as above |
| **CSE-CIC-IDS2018 (3 DoS/DDoS CSVs)** | CICFlowMeter-V3 | 3,145,724 | **Author-conducted pre-frozen confirmation** (`Thu-15`, `Fri-16`, `Wed-21-02-2018`; AWS `1,048,576`-line release geometry) | [AWS Open Data](https://registry.opendata.aws/cse-cic-ids2018/) |
| **CSE-CIC-IDS2018 (BruteForce)** | CICFlowMeter-V3 | 1,048,575 | Pre-frozen non-DDoS negative control (`Wed-14-02-2018`; `36.33%` BruteForce) | Same as above |

### Models, Feature Harmonisation & Protocols
- **Models:** Random Forest (`M3_RF`), XGBoost (`M3_XGB`), CatBoost (`M3_CAT`), and Logistic-Regression meta-learner Stacking (`Frozen_M3_Stacking`, `G1_MixedM3_Stacking`, `G5_JitterAug_Stacking`, `G7_RobustnessBlend`), plus LightGBM, Soft Voting, Logistic Regression, and benign-only Isolation Forest baselines.
- **28-Feature `H2` Harmonisation:** Unifies `NTLFlowLyzer` and `CICFlowMeter` schemas (`src/jnca_validation/features.py`, SHA-256 `1bd57181...`) with microsecond-to-second conversion, `1e-4 s` duration floor, `fillna(0.0)`, zero-clipping of negative headers (`8,779,248` rows in 18-file `CIC-DDoS2019`, `0` in examined `CSE-CIC-IDS2018`), Laplace `+1` ratio smoothing, and `log1p` rate compression. Full per-feature specifications and `5,713`-pair same-PCAP agreement appear in [`docs/journal_revision/FEATURE_HARMONISATION_H2.md`](docs/journal_revision/FEATURE_HARMONISATION_H2.md).
- **Pre-Frozen External Governance:** All 12 candidate models, `features.py`, and thresholds ($\tau=0.50$, $\tau^*=0.80$) were SHA-256 locked in `FROZEN_MODEL_MANIFEST.json` (`3557edd0...`) at **`2026-12-12T16:18:10Z`** prior to external execution at **`2026-12-12T18:49:09Z`** (see [`docs/journal_revision/EXTERNAL_VALIDATION_PROVENANCE.md`](docs/journal_revision/EXTERNAL_VALIDATION_PROVENANCE.md)).

---

## 3. Verified Experimental Results

| Metric | Result | Protocol & Qualification |
|---|---:|---|
| Historical BCCC stacking accuracy | **94.4205%** | 3-class random `70/15/15` on hydrated `stacking_model.pkl` (`87.7477%` Macro-$F_1$) |
| Historical zero-shot CICIDS2017 recall | **0.2719%** | 40-feature `common_stacking.pkl` (`N = 2,830,743`, argmax) |
| Historical zero-shot ROC-AUC | **0.298674** | Exact `scikit-learn` = Mann–Whitney rank-sum on `2,830,743` flows |
| Frozen M3 represented-domain harmonic $F_1$ | **94.96%** | `BCCC` Test (`90.47%`) + `CICIDS` Friday (`99.92%`) at $\tau^* = 0.80$ |
| Chronological stacking attack $F_1$ | **63.57%** | `S3` BCCC chronological split ($\tau = 0.50$) |
| Chronological stacking FPR | **100%** | Predicts all test flows positive at $\tau = 0.50$ (`Macro-F1 = 31.78%`, `BalAcc = 50.00%`) |
| `G1` mean corrupted harmonic $F_1$ | **79.09%** | Primary `18`-stress suite (`run_timing_and_robustness_suite.py`, single-col outlier spikes) |
| `G5` mean corrupted harmonic $F_1$ | **90.00%** | Primary `18`-stress suite (`+10.91 pp` over `G1`; `-69.54%` degradation reduction) |
| Absolute robustness improvement (primary) | **10.91 pp** | `90.00% - 79.09%` across `18` conditions (`{42, 123, 2026}` test-time realisations) |
| Reduction in mean degradation | **69.54%** | `G5` drop `4.84 pp` vs. `G1` drop `15.89 pp` |
| `G1` Gaussian $\sigma = 0.05$ | **40.19%** | Unaugmented mixed-domain stacking collapse |
| `G5` Gaussian $\sigma = 0.05$ | **94.51%** | Confirmed under grouped-OOF twin check (`94.51%`) |
| Paired-seed robustness improvement | **10.92 pp** | `89.57% - 78.65%` across `{42, 123, 2026}` (`build_major_revision_evidence.py`, all-28-col outlier spikes) |

- **Robustness Nuance (`G1` & `RF` vs. `G5`):** Seeds `{42, 123, 2026}` are **test-time corruption-realisation seeds** on single trained checkpoints, not independent training runs. `G1` outperforms `G5` in **11 of 18** conditions (all missingness, all outlier, and Type-Aware $\sigma=0.2$), and `M3_RF` outperforms `G5` in **13 of 18** conditions (adding Type-Aware $\sigma=0.05$ and $0.10$). `G5` yields no unseen-domain generalisation gain (`1.685%` on 2-file `CIC-DDoS2019`, `0.18%` on 18-file `CIC-DDoS2019`, `10.42%` on `CSE-CIC-IDS2018`).
- **ROC-AUC Computation Provenance:** Confusion counts and recalls cover `100%` of flows; ROC-AUC is exact across `100%` of flows for 2-file `CIC-DDoS2019` (`0.700111`), `CSE-CIC-IDS2018` DoS/DDoS (`0.559548`), and `CSE-CIC-IDS2018` BruteForce (`0.693132`), whereas 18-file `CIC-DDoS2019` pooled AUCs (`0.7552`) use deterministic chunkwise strided slicing (`step = max(1, chunk_len // 25,000)`, `< 120,000` rows/pool, no random seed).

---

## 4. Literature Comparison, Reproducibility & Public Evidence

Public revision evidence, tables, and figures are organised under [`docs/journal_revision/`](docs/journal_revision/):
- [`LITERATURE_COMPARISON.md`](docs/journal_revision/LITERATURE_COMPARISON.md) — Verified comparison across Shafi et al. (2024), Tawalbeh et al. (2026), Le et al. (2025), D'hooge et al. (2020), Engelen et al. (2021), and the present study.
- [`EXTERNAL_VALIDATION_PROVENANCE.md`](docs/journal_revision/EXTERNAL_VALIDATION_PROVENANCE.md) — Full exposure hierarchy, UTC timestamps, SHA-256 hashes, 22-file manifest, and exact vs. strided AUC provenance.
- [`FEATURE_HARMONISATION_H2.md`](docs/journal_revision/FEATURE_HARMONISATION_H2.md) — Complete 28-feature `H2` specification, formulas, clipping, floor, and `NTLFlowLyzer` vs. `CICFlowMeter` differences.
- [`ROBUSTNESS_AND_UNCERTAINTY.md`](docs/journal_revision/ROBUSTNESS_AND_UNCERTAINTY.md) — 18-condition × 5-model grid, 54 paired realisations, outlier-spike reconciliation, grouped-OOF sensitivity, and descriptive external recall uncertainty.
- [`CHECKPOINT_AND_REPRODUCIBILITY.md`](docs/journal_revision/CHECKPOINT_AND_REPRODUCIBILITY.md) — 14-item checkpoint audit, 22-artifact SHA-256 inventory, exact vs. refit reproduction nuance, and Level A/B/C reproduction guide.

### Automated Verification (Local CI)
```bash
git clone https://github.com/bhavana-7724/ddos_detection_cross_dataset_robustness.git
cd ddos_detection_cross_dataset_robustness
pip install -r requirements.txt
pytest -v
```
All **48/48** automated tests in `tests/` pass locally (`test_release_reproducibility.py`, `test_jnca_revision.py`, `test_jnca_closure.py`, `test_end_to_end_outputs.py`, `test_comnet_revision.py`, `test_comnet_final.py`). Local automated tests do **not** constitute independent third-party human reproduction.

---

## 5. Scientific Limitations

1. **Genuinely Blind External Evaluation Pending:** The two-file `CIC-DDoS2019` subset was development-exposed; 18-file `CIC-DDoS2019` and `CSE-CIC-IDS2018` are author-conducted pre-frozen confirmations rather than third-party escrowed blind evaluations.
2. **Independent Third-Party Human Reproduction Pending:** All 48 automated tests and numerical audits were executed by the authoring team; independent external reproduction remains pending.
3. **Historical Exploratory Checkpoints:** All 22 inventoried legacy and frozen artifacts are locally hydrated and SHA-256 verified, while early pre-Optuna exploratory stubs remain unverified.
4. **Robustness Scope:** Training-time Gaussian jitter (`G5`) improves represented-domain tolerance to specific synthetic perturbations without improving unseen-domain generalisation.

---

## 6. Citation

This manuscript is currently under revision for *Computer Networks* (Elsevier). Please cite the repository metadata in [`CITATION.cff`](CITATION.cff) and the base paper (Tawalbeh et al., *Cluster Computing* 29:200, 2026, DOI: `10.1007/s10586-025-05897-7`).
