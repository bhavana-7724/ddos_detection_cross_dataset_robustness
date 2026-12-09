# Datasets Documentation, Sources, and Verified Checksums

Raw network flow datasets are **excluded from Git tracking** (`.gitignore`) due to GitHub file-size limits and third-party dataset licensing terms. Obtain each benchmark collection directly from its official creator and verify file integrity using [`data/dataset_manifest.json`](dataset_manifest.json) and `scripts/prepare_datasets.py`.

---

## 1. Environment-Independent Path Configuration

Copy `.env.example` (or `data/.env.example`) to `.env` locally (never commit `.env`), or export the variables below, or stage the datasets at their default relative paths documented in [`configs/datasets/datasets.yaml`](../configs/datasets/datasets.yaml):

```bash
BCCC_MERGED_CSV=./merged_CSVs.csv
CICIDS2017_DATA_DIR=./data/cicids2017/MachineLearningCVE
CICIDS2017_GENERATED_ZIP=./GeneratedLabelledFlows.zip
CICDDOS2019_DATA_DIR=./data/cicddos2019
```

Verify staged files and SHA-256 digests:
```bash
python scripts/prepare_datasets.py --check --verify-hashes
```

---

## 2. Benchmark Collections & Provenance

### A. BCCC-cPacket-Cloud-DDoS-2024 (Primary Source Domain)
- **Official Source:** Canadian Institute for Cybersecurity (CIC) & cPacket Networks — https://www.unb.ca/cic/datasets/ (Shafi et al., *Information* 15(4):195, 2024; DOI `10.3390/info15040195`).
- **License Note:** Governed by the original UNB CIC dataset usage terms; no dataset redistribution is performed here.
- **Expected File:** `merged_CSVs.csv` (`1,206,804,773` bytes; SHA-256 `bc699c1ce0a620ab1d425472caf91b8bb6cabb6838d930c16e1d46d9f264188f`).
- **Extractor & Schema:** NTLFlowLyzer, `324` raw CSV columns (`>316` feature attributes before `processed_data.pkl` 319-dim historical engineering).
- **Cleaned Records:** `700,774` valid flows (`413,199` Benign, `228,469` Attack, `59,106` Suspicious) after stripping `2` embedded duplicate CSV header lines (`700,776 -> 700,774`).
- **Capture Dates:** December 14, 16, 18, and 19, 2023 (`Attack` and `Suspicious` flows occur only on Dec 18–19; Days 1–2 are 100% Benign).

### B. CICIDS2017 (Secondary Transfer & Represented Friday DDoS)
- **Official Source:** https://www.unb.ca/cic/datasets/ids-2017.html (Sharafaldin et al., *ICISSP* 2018; DOI `10.5220/0006639801080116`).
- **Expected Directory:** `data/cicids2017/MachineLearningCVE/` (8 CSV files, `79` CICFlowMeter columns, **`2,830,743`** total flows: `2,273,097` Benign + `557,646` across 14 intrusion labels) plus `GeneratedLabelledFlows.zip` (`85`-column `TrafficLabelling` files required only for IP-pair/timestamp metadata audits).
- **Friday-Afternoon DDoS Population:** `Friday-WorkingHours-Afternoon-DDos.pcap_ISCX.csv` (`77,123,859` bytes; SHA-256 `6ff1580f5f81c0ae28a26f7631721018577f5f7c5e0feac28b795fcfe7b411ee`; `225,745` flows = `128,027` DDoS LOIC + `97,718` BENIGN). All `128,027` positive Friday DDoS flows traverse a single undirected host pair.

### C. CIC-DDoS2019 (Two-File External Evaluation Subset)
- **Official Source:** https://www.unb.ca/cic/datasets/ddos-2019.html (Sharafaldin et al., *IEEE ICCST* 2019; DOI `10.1109/CCST.2019.8888419`).
- **Expected Files (`03-11` Testing Day, `88` CICFlowMeter columns):**
  - `data/cicddos2019/Portmap.csv` (`78,611,080` bytes; SHA-256 `d0148da21f3c645b32b21b59386721eddd497a16e3de4e2950391e575fca2e28`; `191,694` flows: `186,960` Portmap, `4,734` BENIGN).
  - `data/cicddos2019/UDPLag.csv` (`319,793,413` bytes; SHA-256 `c8a471f56721118dc0c5ae86ae348cd261f81cf7313c08f5bbdf913005ce7ced`; `725,165` flows: `606,749` Syn, `112,475` UDP, `1,873` UDPLag, `4,068` BENIGN).
- **Combined External Population:** `916,859` flows (`8,802` Benign [0.96%], `908,057` Attack [99.04%]). Covers only these two testing-day files, excluded from training/tuning (with prior summary inspection during research development explicitly disclosed).
- **Extractor Overflow Anomaly:** `8,178` rows exhibit negative `Fwd Header Length` counter wraparound (`6,393` in `UDPLag.csv`, `1,785` in `Portmap.csv`; median `-2.125e9`); H2 clipping vs. no-leakage training-median imputation is 100% invariant in external TP/FP.

All 11 individual CSV filenames, byte counts, and SHA-256 checksums are stored in [`data/dataset_manifest.json`](dataset_manifest.json).
