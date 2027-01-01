# Professor Review Requirements (`M1–M9` and `E1–E8`)

**Target Journal:** Elsevier *Computer Networks*  
**Score Awarded:** 8.5 / 10 (SCI/SCIE publication recommended subject to addressing M1–M9 and E1–E8)  
**Source Note:** `muyo batch.pdf` (`C:\Users\cool\Downloads\muyo batch.pdf`) is the 29-page base paper (Tawalbeh, Almomani, & Daraghmeh, *Cluster Computing* 29:200, 2026). `muyo batch.docx` was not attached in this session; all 17 reviewer requirements (`M1–M9`, `E1–E8`) are tracked directly from the complete specification in the revision prompt.

## Major Concerns (`M1–M9`)
- **M1:** Sharpen the central research contribution around 3 coherent directions (Dependence-aware evaluation; Cross-dataset generalisation & extractor dependence; Corruption robustness & its external limits) with 3 RQs and 3 contributions.
- **M2:** Strengthen and clarify external validation: separate development-exposed, frozen-model external confirmation, and prospective evaluation; add Dataset Exposure & Freezing Table; audit freeze chronology (`2026-12-12T16:18:10Z` vs `18:48:09Z`); evaluate or honestly report feasibility of an additional unseen dataset.
- **M3:** Isolate and analyse cross-dataset failure across 5 factors (A: Feature distribution shift; B: Flow-extractor differences; C: Attack-family/protocol differences; D: Label semantics/class composition; E: Threshold/calibration mismatch & below-chance ROC-AUC) + concise causal-evidence table.
- **M4:** Correct chronological threshold-collapse interpretation (`S3_BCCC_Chrono_Full`: `tp=48,978, tn=0, fp=56,139, fn=0`, actual test prevalence `46.5938%`, `Attack F1 = 63.57%`, `Macro F1 = 31.78%`, `Balanced Accuracy = 50.00%`, `ROC-AUC = 0.7869`); compare vs trivial all-attack baseline, add confusion matrix & threshold-performance plot.
- **M5:** Strengthen robustness contribution: per-condition, per-family, per-severity, worst-case, clean trade-off, and `M3_RF > G5` (`type-aware sigma=0.05`) analysis across all 18 verified stress conditions and 3 seeds; classify each condition (`plausible telemetry failure` vs `synthetic controlled perturbation`); generate 5 required figures.
- **M6:** Improve statistical reliability: distinguish i.i.d., host-pair, temporal-block, seed, and external scenario variability; run paired `G5 - G1` seed-wise analysis (`paired_robustness_results.csv`, `seed_level_statistics.csv`); compute group-aware external recall uncertainty (`external_recall_uncertainty.csv`).
- **M7:** Simplify feature harmonisation: compact 7-group H2 table in main manuscript; move full 28-feature mapping, formulas, and edge cases to Supplementary Material.
- **M8:** Strengthen comparison with prior research: 8-column comparison table including `tawalbeh2026` (verified from `muyo batch.pdf`), prior cross-dataset/extractor/leakage studies, and present study; verified DOIs only.
- **M9:** Reduce manuscript length and density: consolidate into 9–10 focused sections, eliminate repetition, move secondary tables/audits to Supplementary Material, report before/after page and word counts.

## Minor & Editorial Concerns (`E1–E8`)
- **E1:** Rewrite abstract concisely (research problem, approach, principal findings, significance, limitations; minimal raw numbers).
- **E2:** Concise title (*Beyond Random Splits: Generalisation and Robustness in Machine Learning-Based DDoS Detection*).
- **E3:** Standardise terminology (`cross-dataset generalisation`, `external confirmation`, `zero-shot transfer`, `represented-domain evaluation`, `frozen-model evaluation`, `corruption robustness`, `threshold collapse`).
- **E4:** Define Harmonic $F_1$ mathematically at first mention ($D / \sum_{d=1}^D F_{1,d}^{-1}$, zero handling) and distinguish from Macro/Pooled $F_1$.
- **E5:** Limit main contributions to 3 concise, evidence-supported statements.
- **E6:** Improve tables and figures (readability, font sizes, legends, units, decimal precision, vector PDFs + PNGs).
- **E7:** Moderate Conclusion (no universal operational claims; separate evaluated findings, robustness gains, undemonstrated deployment, pending reproduction).
- **E8:** Verify all numerical and repository consistency (counts, confusion matrices, AUCs, GitHub links, exact vs strided estimates).
