# Phase 0 — Initial Research Audit (Computer Networks Revision)

**Audit Timestamp (UTC):** 2026-12-12 16:12:06 UTC
**Baseline Manuscript Inspected:** `C:\Users\cool\Downloads\csmlpaperfin (6).pdf` (20 pages, 16 sections, 7 figures, 6 tables, 24 refs) & `reports/JNCA_JOURNAL_SUBMISSION/manuscript/JNCA_Final_Manuscript.tex` (476 lines, 37 verified refs in `references.bib`).
**Target Journal:** *Computer Networks* (Elsevier)

## 1. Git & Release State
- Local `HEAD`: `b4f8836` (workspace copy preserved)
- Published Historical Release Preserved: `v2.0.0-jnca` (`7ed0606f9fdab89ba2cb2bcbb782a52ff1f4fc9f`)
- Remote References (`origin`):
```text
7ed0606f9fdab89ba2cb2bcbb782a52ff1f4fc9f	HEAD
7ed0606f9fdab89ba2cb2bcbb782a52ff1f4fc9f	refs/heads/main
ad6dda54df4f687eba1724915ac4e5bcb77f378d	refs/heads/release/jnca-final-research
ad6dda54df4f687eba1724915ac4e5bcb77f378d	refs/pull/1/head
7ed0606f9fdab89ba2cb2bcbb782a52ff1f4fc9f	refs/tags/v2.0.0-jnca
```

## 2. Compute & Storage Environment
- OS: `Windows-10-10.0.26300-SP0`
- Python: `3.11.9`
- Logical CPUs: `8` | System RAM: `16.93 GB` | CUDA GPU: `False`
- Storage `C:`: `25.03 GB` free / `156.35 GB` total
- Storage `D:`: `293.32 GB` free / `354.70 GB` total (used for new scratch external downloads, PCAPs, and extractor builds)

## 3. Critical Phase 0 Discovery: Historical Checkpoints Are Locally Hydrated
During earlier JNCA audits, historical `.pkl` checkpoints under `checkpoints/`, `models/`, and `saved_models/` raised `OSError 22` as unhydrated OneDrive stubs. In this audit, **all `21/21` serialized historical files across `checkpoints/`, `models/`, and `saved_models/` hydrated cleanly and yielded verified SHA-256 checksums**.
- Preliminary verification confirms `checkpoints/stacking_model.pkl` (`59,223,198 B`, SHA-256 `b78ab432eee56a18b66a74be6763672f83c37f69d62105d4f4960787f70540cd`) matches `models/stacking_model.pkl` bit-for-bit and loads via `joblib`, reproducing historical BCCC Test metrics (`Acc = 0.944205`, `Macro-F1 = 0.877477`) identically on `checkpoints/processed_data.pkl`.

## 4. Consistency Findings Verified in Existing Manuscript & Logs
1. **Stress Condition Count (Item 11C):** `SEC15_ROBUSTNESS_FULL_GRID.csv` contains **18** unique perturbation conditions (`4` Gaussian + `4` Type-Aware + `3` Indep Missingness + `4` Group Missingness [`rate_frac=0.1, hdr_frac=0.1, len_frac=0.1, rate_frac=0.2`] + `3` Outliers), whereas manuscript text reported `"17"`. All published averages in `SEC15_SUMMARY_TABLE.csv` were already averaged across all **18** rows (`78.82%`, `79.09%`, `90.00%`, `82.42%`, `79.86%`).
2. **Baseline Table Completeness & Isolation Forest Reconciliation (Items 11B/D/E):** `BASELINE_COMPARISON.csv` contains 9 distinct models across 18 rows including `07_ClassWeighted_XGB_BCCC` (`0.00%` CICIDS Friday F1, `0.35%` Ext19 recall), omitted from main Table 4 (8 rows). Meanwhile, `Isolation Forest` reports `23.38%` Rep-HF1 (`36.27%` Ext19 recall) under `0.5 - s_raw` (`BASELINE_COMPARISON.csv`) vs `1.96%` at `tau=0.50` / `0.41%` at `tau*=0.75` (`36.96%`/`33.88%` recall) under P1–P99 quantile scaling (`CLEAN_TIMING_BENCHMARK.csv`).
3. **Abstract Phrasing Error (Item 11A):** `csmlpaperfin (6).pdf` wrote *"The purposely omitted 40 historical features..."*; corrected in Computer Networks manuscript to reflect the historical 40-common-feature zero-shot evaluation.

## 5. External Data Exposure & Blind Confirmation Plan
- **Previously Examined (Strictly Excluded from "Blind" Claims):** `BCCC-cPacket-Cloud-DDoS-2024`, all 8 `CICIDS2017` CSVs, and `CIC-DDoS2019` `Portmap.csv` + `UDPLag.csv`.
- **Unexamined Candidate Targets (Labels NOT Accessed Prior to Phase 1 Freeze):**
  1. Remaining `CIC-DDoS2019` capture days (`CSV-01-12.zip` and `CSV-03-11.zip`) from public mirror `bencorn/CICDDoS2019`
  2. Independent 2018 AWS testbed dataset **CSE-CIC-IDS2018** (`https://cse-cic-ids2018.s3.amazonaws.com/`, benign + DoS/DDoS capture days)
  3. Raw packet captures (`bencorn/CICDDoS2019/pcaps/` & synthetic PCAPs) for controlled Same-PCAP `NTLFlowLyzer` vs `CICFlowMeter` execution.

## 6. Confidential & Non-Public Material Exclusion Rules
- Excluded from any Git commit or public package: `bhavana*`, `CS_ML_review*`, `muyo*`, `*.docx` working notes, `14_REVIEWER_RESPONSE/`, `Cover_Letter*`, raw multi-GB datasets (`*.csv`, `*.zip`), large binary pickles (`*.pkl`), and credentials.
