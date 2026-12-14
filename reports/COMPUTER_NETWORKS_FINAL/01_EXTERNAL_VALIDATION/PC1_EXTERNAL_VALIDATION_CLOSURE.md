# PC1 Closure Report: Expanded Multi-Day CIC-DDoS2019 & Pre-Frozen Blind CSE-CIC-IDS2018

- **Status:** COMPLETE (Verified against 22 captures, N = 74,621,936 flows)
- **Pre-Freeze Protocol:** `FROZEN_MODEL_MANIFEST.json` (`COMNET_BLIND_FREEZE_V1`, UTC `2026-12-12T16:18:10Z`)
- **Manifest Audit Fix:** Fixed leading-space CSV header lookup so exact `Negative_FwdHdr_Rows` total = **8,779,248** across all 22 CSVs (replacing erroneous `0` in earlier draft).
- **Exact Pooled AUC Audit Fix:** Recomputed 100%-population exact `ROC-AUC` and `Average Precision` across all 12 models on `CICDDoS2019_PrevExamined_2File` (`916,859`; `Frozen_M3_Stacking` AUC `0.700111`, AP `0.995055`), `CSE_CIC_IDS2018_Blind_DoS_DDoS_Pooled` (`3,145,724`), and `CSE_CIC_IDS2018_BruteForce_NegControl` (`1,048,575`), superseding `<120k` strided estimates.
- **CSE-CIC-IDS2018 Population Accounting:** All 4 evaluated official AWS Open Data CSVs equal Excel's `1,048,576`-line (`1 header + 1,048,575 rows`, Friday `-1` embedded header = `4,194,299` valid rows) release geometry; planned `Thuesday-20-02-2018` (`~7.9M` flows) was omitted before download and is explicitly disclosed.
