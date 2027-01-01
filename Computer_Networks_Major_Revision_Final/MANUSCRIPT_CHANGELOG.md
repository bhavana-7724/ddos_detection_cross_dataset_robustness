# Manuscript Revision Changelog (`MANUSCRIPT_CHANGELOG.md`)

## Document Metrics (Before vs. After)
| Metric | Previous Baseline (`ddospaper.tex`) | Consolidated Major Revision (`Computer_Networks_Final_Revised.tex`) |
|---|---:|---:|
| Compiled Page Count | `22` pages | `11` pages |
| Main-Text PDF Word Count | `9,277` words | `4,683` words |
| Top-Level Sections | `16` sections | `10` consolidated sections |
| Research Questions / Contributions | `5` RQs / `7` Contributions | `3` RQs / `3` Contributions |

## Summary of Structural & Scientific Changes (`M1–M9`, `E1–E8`)
1. **M1 / E1 / E2 / E5:** Sharpened title, concise abstract, 3 research questions, and 3 contributions around 3 central directions.
2. **M2:** Added Dataset Exposure & Freeze Chronology Table (`Table 2`), proving `2026-12-12T16:18:10Z` freeze preceded `18:48:09Z` external runs; honestly reported no 5th unseen dataset staged locally.
3. **M3:** Structured 5-factor cross-dataset failure analysis (Factors A–E) + causal-evidence table (`Table 6`).
4. **M4:** Corrected `S3` chronological prevalence (`34.72%` $\to$ `46.5938%`), verified all-positive confusion matrix (`TP=48,978, FP=56,139`), compared against trivial all-attack baseline (`Table 4`), and added `fig_m4_chronological_collapse.pdf`.
5. **M5 / M6:** Added 18-condition taxonomy, per-seed paired `G5 - G1` statistics (`paired_robustness_results.csv`, `seed_level_statistics.csv`), external capture/family variability (`external_recall_uncertainty.csv`), `M3_RF > G5` on type-aware $\sigma=0.05$, and all 5 robustness figures.
6. **M7 / M9:** Replaced verbose 28-feature details in main text with compact 7-group H2 summary (`Table 3`), moving full mapping, formulas, 22-file manifest, 14-item checkpoint audit, and full 18-condition grid to `Computer_Networks_Supplementary_Material.pdf`.
7. **M8:** Added 8-column literature comparison table (`Table 1`) including `Tawalbeh et al. (2026)`.
8. **E3 / E4 / E6 / E7 / E8:** Standardised terminology, defined $H_{F_1}$ mathematically, generated vector PDFs + PNGs, moderated Conclusion, and verified all metrics against `experimental_evidence/`.
