# Baseline Manuscript & Repository Audit (`Phase 0`)

- **Baseline Manuscript:** `reports/COMPUTER_NETWORKS_TARGETED_REVISION/Computer_Networks_Final_Manuscript.pdf` (`.tex`)
- **Baseline Page Count:** `22` pages
- **Baseline Word Count:** `9,277` PDF words (`~8,123` TeX body words)
- **Baseline Git Branch / Commit:** `release/computer-networks-revision` @ `bac194c` (preserving `main` @ `7ed0606` and tag `v2.0.0-jnca`)
- **New Revision Branch:** `revision/comnet-major-review-v4`
- **Base Paper Verified:** L. Tawalbeh, R. Almomani, and A. Daraghmeh (2026), *Cluster Computing* 29:200 (`C:\Users\cool\Downloads\muyo batch.pdf`, 29 pages).

## Baseline Sections Mapped to Evidence
| Baseline Section | Title | Key Issue Identified for Major Revision |
|---|---|---|
| Abstract & Sec. 1 | Introduction | 5 RQs and 7 contributions; excessive numerical density (`M1`, `E1`, `E5`). |
| Sec. 2 | Related Work | Missing structured 8-column comparison table (`M8`). |
| Sec. 3 & 4 | Datasets & Feature Harmonisation | 28-feature implementation details clutter main text (`M7`); needs Dataset Exposure & Freezing Table (`M2`). |
| Sec. 5 & 6 | Models & Protocols | Needs clear terminology standardization (`E3`) and Harmonic $F_1$ definition (`E4`). |
| Sec. 7 & 8 | Reproducibility & Data Dependence | Checkpoint recovery details can move to Supplementary (`M9`); `S3` chronological prevalence (`34.72%` prose vs actual `46.59%` in `STACKING_STRICT_SPLIT_RESULTS.csv`) & all-positive collapse need full confusion matrix correction (`M4`). |
| Sec. 9 & 10 | Cross-Dataset & Domain Shift | Needs unified 5-factor causal analysis (Factors A–E + causal table) (`M3`). |
| Sec. 11–13 | Baselines, Robustness, Uncertainty | Needs per-seed paired `G5 - G1` analysis, condition classification, 5 robustness figures, and external recall uncertainty (`M5`, `M6`). |
| Sec. 14–16 | Discussion, Limitations, Conclusion | Repetition across sections (`M9`, `E7`). |
