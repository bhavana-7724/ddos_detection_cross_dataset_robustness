# External Validation Provenance & Exposure Hierarchy

## 1. Exposure Classification
- **Development-Exposed External Target (NOT Blind):** `CIC-DDoS2019` 2-file subset (`Portmap.csv`, `UDPLag.csv`; `916,859` flows; `99.04%` positive).
- **Expanded External Confirmation (Same Campaign):** All 18 `CIC-DDoS2019` Day 03-11 & Day 01-12 CSVs (`70,427,637` valid flows; `99.84%` positive; includes the 2-file subset).
- **Author-Conducted Pre-Frozen Confirmation:** `CSE-CIC-IDS2018` 3 DoS/DDoS captures (`Thursday-15-02-2018`, `Friday-16-02-2018`, `Wednesday-21-02-2018`; `3,145,724` flows) + 1 BruteForce negative control (`Wednesday-14-02-2018`; `1,048,575` flows). AWS Open Data CSVs reflect the official `1,048,576`-line release geometry.
- **Genuinely Blind Third-Party Evaluation:** **PENDING** (not completed locally).

## 2. Cryptographic Freeze Provenance
- **Freeze Timestamp (UTC):** `2026-12-12T16:18:10Z` (`FROZEN_MODEL_MANIFEST.json`, SHA-256 `3557edd03c6fe3de6cc7c27db9799245b73ddb1a155c16b706aeb7102a0ea99f`)
- **Execution Timestamp (UTC):** `2026-12-12T18:49:09Z` (`EXTERNAL_PREDICTION_PROVENANCE.json`)
- **`features.py` SHA-256:** `1bd57181d698f4ad979cfdc8ab5971971ca730b4c718c15cece503b3166c4662`
- **`Frozen_M3_Stacking` SHA-256:** `5f50c17728c71a2ef5b5c8803c6f9040618591848d43d25d9b00d0db71ad0c4a` ($\tau^* = 0.80$, $\tau = 0.50$)

## 3. Exact vs. Deterministic Strided ROC-AUC
- **Exact 100%-Population ROC-AUC (`EXACT_FULL_POPULATION_AUC_VERIFICATION.csv`):**
  - `CIC-DDoS2019` 2-file (`916,859`): `0.700111` (prior strided `0.712588`)
  - `CSE-CIC-IDS2018` DoS/DDoS (`3,145,724`): `0.559548` (prior strided `0.562317`)
  - `CSE-CIC-IDS2018` BruteForce (`1,048,575`): `0.693132` (prior strided `0.693396`)
- **Deterministic Strided Slicing (`70.43M` `CIC-DDoS2019`):** `exp1_external_validation.py` uses deterministic chunkwise strided slicing (`step = max(1, len(chunk) // 25,000)`, capped at `< 120,000` rows/pool, no random seed). All thresholded counts and recalls cover `100%` of flows.
- Full 22-file manifest: [`tables/COMPLETE_EXTERNAL_DATASET_MANIFEST.csv`](tables/COMPLETE_EXTERNAL_DATASET_MANIFEST.csv) and [`tables/EXACT_FULL_POPULATION_AUC_VERIFICATION.csv`](tables/EXACT_FULL_POPULATION_AUC_VERIFICATION.csv).
