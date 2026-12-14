"""Build the targeted revision of csmlpaperfin (ddospaper.tex) for Elsevier Computer Networks.

Preserves all unaffected original text, section numbering, equations, figures, and tables
while applying surgical PC1-PC5 additions/corrections and generating:
- Version A: Computer_Networks_Final_Manuscript.{tex,pdf}
- Version B: Computer_Networks_Highlighted_Revision.{tex,pdf}
- Version C: MANUSCRIPT_CHANGE_LOG.md + manuscript_source_diff.patch
- Overleaf ZIP + standalone verification + Supplementary + Professor Response
"""

from __future__ import annotations

import difflib
import shutil
import tempfile
import zipfile
from pathlib import Path

from src.comnet_final.tex_utils import count_pdf_pages, run_tectonic

ROOT = Path(__file__).resolve().parents[2]
FIN = ROOT / "reports" / "COMPUTER_NETWORKS_FINAL"
OUT = ROOT / "reports" / "COMPUTER_NETWORKS_TARGETED_REVISION"
ORIG = OUT / "_orig_source"


def _apply_patch(
    clean_txt: str,
    hi_txt: str,
    target: str,
    replacement: str,
    hi_replacement: str,
    changelog: list[dict],
    concern: str,
    section: str,
    orig_desc: str,
    reason: str,
    evidence: str,
) -> tuple[str, str]:
    assert clean_txt.count(target) == 1, f"Target not unique ({clean_txt.count(target)}): {target[:80]!r}"
    assert hi_txt.count(target) == 1, f"Hi target not unique ({hi_txt.count(target)}): {target[:80]!r}"
    clean_txt = clean_txt.replace(target, replacement, 1)
    hi_txt = hi_txt.replace(target, hi_replacement, 1)
    changelog.append({
        "concern": concern,
        "section": section,
        "orig": orig_desc,
        "added": replacement.replace("\n", " ")[:220] + ("..." if len(replacement) > 220 else ""),
        "reason": reason,
        "evidence": evidence,
    })
    return clean_txt, hi_txt


def _blue(text: str) -> str:
    return r"{\color{blue}" + text + "}"


def main():
    orig_tex_path = ORIG / "ddospaper.tex"
    orig_txt = orig_tex_path.read_text(encoding="utf-8")
    clean_txt = orig_txt
    # Add xcolor to highlighted preamble only
    hi_txt = orig_txt.replace(
        r"\usepackage{graphicx}",
        r"\usepackage{graphicx}" + "\n" + r"\usepackage{xcolor}",
        1,
    )

    changelog: list[dict] = []

    # 1. Journal name (Formatting)
    clean_txt, hi_txt = _apply_patch(
        clean_txt, hi_txt,
        r"\journal{Journal of Network and Computer Applications}",
        r"\journal{Computer Networks}",
        r"\journal{Computer Networks}",
        changelog,
        "Journal Formatting", "Frontmatter",
        r"\journal{Journal of Network and Computer Applications}",
        "Update target journal metadata to Elsevier Computer Networks.",
        "Author guidelines / professor instruction",
    )

    # 2. Abstract (Targeted updates without rewriting)
    old_abs_1 = (
        r"The present work explores reproducibility, dataset-level generalization, domain shift, data dependency, "
        r"probability calibration, and corruption resistance of the telemetry using the following datasets: "
        r"BCCC-cPacket-Cloud-DDoS-2024 ($N=700{,}774$), the whole CICIDS2017 dataset ($N=2{,}830{,}743{,}$ "
        r"including its Friday part with $225{,}745$ flows) and the external subset of two files from CIC-DDoS2019 ($N=916{,}859$)."
    )
    new_abs_1 = (
        r"The present work explores reproducibility, dataset-level generalization, domain shift, data dependency, "
        r"flow-extractor differences, probability calibration, and corruption resistance of the telemetry using four collections: "
        r"BCCC-cPacket-Cloud-DDoS-2024 ($N=700{,}774$), the whole CICIDS2017 dataset ($N=2{,}830{,}743{,}$ "
        r"including its Friday part with $225{,}745$ flows), the two-file ($N=916{,}859$) and expanded 18-file "
        r"CIC-DDoS2019 evaluation ($N=70{,}427{,}637$), and pre-frozen CSE-CIC-IDS2018 captures "
        r"($3{,}145{,}724$ DoS/DDoS and $1{,}048{,}575$ BruteForce control flows)."
    )
    clean_txt, hi_txt = _apply_patch(
        clean_txt, hi_txt, old_abs_1, new_abs_1, _blue(new_abs_1),
        changelog, "PC1", "Abstract",
        "Three-dataset scope in Abstract",
        "Include expanded 18-file CIC-DDoS2019 and fourth dataset CSE-CIC-IDS2018.",
        "COMPLETE_EXTERNAL_DATASET_MANIFEST.csv",
    )

    old_abs_2 = (
        r"The purposely omitted 40 historical features in the zero-shot learning setup for the CICIDS2017 dataset "
        r"result in the ROC-AUC equal to $0.2987$. Ablation shows the labels are not inverted: the embedded XGBoost "
        r"alone gives ROC-AUC 0.2523, and stacking without XGBoost still reaches only 0.4762 (versus 0.5173 for soft voting). "
        r"Frozen with respect to validation mixed-domain M3 stacking model, that uses 28 features, achieves F1 harmonic score "
        r"of 94.96\% at $\tau^*=0.80$. However, the recall on the external CIC-DDoS2019 dataset subset does not exceed 1.685\%, "
        r"although nine baseline algorithms are used together with their calibrated counterparts."
    )
    new_abs_2 = (
        r"The historical 40-feature zero-shot setup on CICIDS2017 yields a Mann--Whitney-verified ROC-AUC of $0.2987$. "
        r"Ablation shows the labels are not inverted: the embedded XGBoost alone gives ROC-AUC 0.2523, and stacking without "
        r"XGBoost still reaches only 0.4762 (versus 0.5173 for soft voting). "
        r"The validation-frozen mixed-domain M3 stacking model, using 28 harmonised features, achieves a represented harmonic "
        r"$F_1$ of 94.96\% at $\tau^*=0.80$. However, supervised external recall reaches only 1.685\% on the two-file "
        r"CIC-DDoS2019 subset, 0.18\% on expanded CIC-DDoS2019, and 10.42\% on pre-frozen CSE-CIC-IDS2018, while controlled "
        r"same-PCAP extraction reveals severe NTLFlowLyzer versus CICFlowMeter-4.0 divergence (0.47\% external recall even under common extraction)."
    )
    clean_txt, hi_txt = _apply_patch(
        clean_txt, hi_txt, old_abs_2, new_abs_2, _blue(new_abs_2),
        changelog, "PC1, PC2, PC3", "Abstract",
        "40-feature omission wording and external recall wording",
        "Correct 'purposely omitted 40 features', clarify supervised vs Isolation Forest recall, and add expanded external and extractor results.",
        "EXPANDED_EXTERNAL_RESULTS.csv; COMMON_EXTRACTOR_RESULTS.csv; INDEPENDENT_AUC_RECALCULATION.csv",
    )

    old_abs_3 = (
        r"In both sets of data, there is an increase in harmonic F1 score due to training time Gaussian jittering augmentation (G5) "
        r"in 17 cases of data perturbation by 10.91 percentage points, that is, the harmonic F1 score increases from 79.09\% under G1 to 90.00\%. "
        r"At $\sigma=0.05$, harmonic F1 score rises from 40.19\% to 94.51\%, which is caused by the introduction of Gaussian noise. "
        r"But then again, this advancement does not solve the problem of the external domain shift. In the end, the cluster resampling "
        r"of host pairs results in a sensitivity range of $23.64$ percentage points, compared to $0.44$ percentage points when resampling "
        r"is done independently and identically distributed (i.i.d.) row-wise. These results show why DDoS detection should be tested "
        r"using different data splits and external datasets."
    )
    new_abs_3 = (
        r"In both represented domains, training-time Gaussian jittering augmentation (G5) increases mean corrupted harmonic $F_1$ "
        r"across 18 verified stress conditions by 10.91 percentage points (from 79.09\% under G1 to 90.00\%). "
        r"Under Gaussian telemetry noise ($\sigma=0.05$), training-time augmentation lifts harmonic $F_1$ from 40.19\% to 94.51\%. "
        r"However, this robustness gain does not resolve external domain shift, and independent third-party reproduction remains pending. "
        r"Finally, host-pair cluster resampling spans $23.64$ percentage points compared to $0.44$ percentage points under i.i.d.\ row-wise resampling. "
        r"These results show why DDoS detection should be tested using strict splits, extractor controls, and external datasets."
    )
    clean_txt, hi_txt = _apply_patch(
        clean_txt, hi_txt, old_abs_3, new_abs_3, _blue(new_abs_3),
        changelog, "PC5 + Consistency", "Abstract",
        "17 perturbation wording and Gaussian noise causation wording",
        "Fix 17->18 conditions, clarify training-time augmentation causes the noise robustness gain, and note pending independent reproduction.",
        "CONSISTENCY_AUDIT_REPORT.md; PC5_INDEPENDENT_REPRODUCTION_CLOSURE.md",
    )

    # 3. Section 1 Contributions (targeted update to item 1, 2, 6)
    old_c1 = (
        r"\item Protocol-separated benchmarking of the BCCC-cPacket-Cloud-DDoS-2024 (N = 700,774), complete and Friday subsets of "
        r"CICIDS2017 (N = 2,830,743 / 225,745) and two files of CIC-DDoS2019 external dataset (N = 916,859) under the control of the canonical 76-row experimental registry."
    )
    new_c1 = (
        r"\item Protocol-separated benchmarking across four collections: BCCC-cPacket-Cloud-DDoS-2024 ($N=700{,}774$), "
        r"complete and Friday CICIDS2017 ($N=2{,}830{,}743 / 225{,}745$), two-file ($N=916{,}859$) and expanded 18-file "
        r"CIC-DDoS2019 ($N=70{,}427{,}637$), and pre-frozen CSE-CIC-IDS2018 ($3{,}145{,}724$ DoS/DDoS and $1{,}048{,}575$ BruteForce control flows), "
        r"alongside controlled same-PCAP NTLFlowLyzer versus CICFlowMeter-4.0 diagnostics."
    )
    clean_txt, hi_txt = _apply_patch(
        clean_txt, hi_txt, old_c1, new_c1, _blue(new_c1),
        changelog, "PC1, PC2", "Section 1 (Contributions)",
        "Contribution 1 (3-dataset scope)",
        "Reflect expanded CIC-DDoS2019, fourth dataset CSE-CIC-IDS2018, and dual-extractor PCAP audit.",
        "COMPLETE_EXTERNAL_DATASET_MANIFEST.csv; SAME_PCAP_FLOW_MATCHING.csv",
    )

    # 4. Section 3 Datasets + Table 1
    old_sec3_intro = r"We audit three public flow collections."
    new_sec3_intro = r"We audit four public flow collections."
    clean_txt, hi_txt = _apply_patch(
        clean_txt, hi_txt, old_sec3_intro, new_sec3_intro, _blue(new_sec3_intro),
        changelog, "PC1", "Section 3",
        "We audit three public flow collections.",
        "Update collection count from three to four.",
        "COMPLETE_EXTERNAL_DATASET_MANIFEST.csv",
    )

    old_sec3_item3_end = (
        r"As such, it is regarded as an external non-training target and it is not described here as a blind test or full CIC-DDoS2019 benchmark." + "\n" + r"\end{enumerate}"
    )
    new_sec3_item4 = (
        r"As such, it is regarded as an external non-training target and it is not described here as a blind test or full CIC-DDoS2019 benchmark." + "\n\n"
        r"    \item Expanded CIC-DDoS2019 and Pre-Frozen CSE-CIC-IDS2018~\cite{sharafaldin2018}: To address the two-file limitation, "
        r"we evaluate all 18 public CIC-DDoS2019 CSV captures across Day~03-11 and Day~01-12 ($N=70{,}427{,}637$ valid flows) while retaining "
        r"the original two-file subset ($N=916{,}859$) separately. We also incorporate a fourth dataset, CSE-CIC-IDS2018, using three unexamined "
        r"DoS/DDoS captures (\texttt{Thursday-15-02-2018}, \texttt{Friday-16-02-2018}, \texttt{Wednesday-21-02-2018}; $N=3{,}145{,}724$ flows) "
        r"and one BruteForce negative-control capture (\texttt{Wednesday-14-02-2018}; $N=1{,}048{,}575$ flows). Each AWS CSV file represents "
        r"the complete public release truncated at Excel's $1{,}048{,}576$-line export limit (\texttt{Thuesday-20-02-2018} is omitted due to its non-standard schema)." + "\n"
        r"\end{enumerate}"
    )
    clean_txt, hi_txt = _apply_patch(
        clean_txt, hi_txt, old_sec3_item3_end, new_sec3_item4,
        r"As such, it is regarded as an external non-training target and it is not described here as a blind test or full CIC-DDoS2019 benchmark." + "\n\n"
        r"    \item " + _blue(
            r"Expanded CIC-DDoS2019 and Pre-Frozen CSE-CIC-IDS2018~\cite{sharafaldin2018}: To address the two-file limitation, "
            r"we evaluate all 18 public CIC-DDoS2019 CSV captures across Day~03-11 and Day~01-12 ($N=70{,}427{,}637$ valid flows) while retaining "
            r"the original two-file subset ($N=916{,}859$) separately. We also incorporate a fourth dataset, CSE-CIC-IDS2018, using three unexamined "
            r"DoS/DDoS captures (\texttt{Thursday-15-02-2018}, \texttt{Friday-16-02-2018}, \texttt{Wednesday-21-02-2018}; $N=3{,}145{,}724$ flows) "
            r"and one BruteForce negative-control capture (\texttt{Wednesday-14-02-2018}; $N=1{,}048{,}575$ flows). Each AWS CSV file represents "
            r"the complete public release truncated at Excel's $1{,}048{,}576$-line export limit (\texttt{Thuesday-20-02-2018} is omitted due to its non-standard schema)."
        ) + "\n" + r"\end{enumerate}",
        changelog, "PC1", "Section 3",
        "End of 3-item dataset list",
        "Add item 4 documenting expanded 18-file CIC-DDoS2019 and 4-file CSE-CIC-IDS2018 (including AWS Excel export truncation note).",
        "COMPLETE_EXTERNAL_DATASET_MANIFEST.csv",
    )

    old_tab1_rows = r"CIC-DDoS2019 (2 files) & External only & 916{,}859 & 0.96\% / 99.04\% \\"
    new_tab1_rows = (
        r"CIC-DDoS2019 (2 files) & External (dev-exposed) & 916{,}859 & 0.96\% / 99.04\% \\" + "\n"
        r"CIC-DDoS2019 (18 files) & Expanded external & 70{,}427{,}637 & 0.21\% / 99.79\% \\" + "\n"
        r"CSE-CIC-IDS2018 (DoS/DDoS) & Pre-frozen confirm. & 3{,}145{,}724 & 57.37\% / 42.63\% \\" + "\n"
        r"CSE-CIC-IDS2018 (BruteForce) & Negative control & 1{,}048{,}575 & 63.67\% / 36.33\% \\"
    )
    clean_txt, hi_txt = _apply_patch(
        clean_txt, hi_txt, old_tab1_rows, new_tab1_rows,
        r"CIC-DDoS2019 (2 files) & \textcolor{blue}{External (dev-exposed)} & 916{,}859 & 0.96\% / 99.04\% \\" + "\n"
        r"\textcolor{blue}{CIC-DDoS2019 (18 files)} & \textcolor{blue}{Expanded external} & \textcolor{blue}{70{,}427{,}637} & \textcolor{blue}{0.21\% / 99.79\%} \\" + "\n"
        r"\textcolor{blue}{CSE-CIC-IDS2018 (DoS/DDoS)} & \textcolor{blue}{Pre-frozen confirm.} & \textcolor{blue}{3{,}145{,}724} & \textcolor{blue}{57.37\% / 42.63\%} \\" + "\n"
        r"\textcolor{blue}{CSE-CIC-IDS2018 (BruteForce)} & \textcolor{blue}{Negative control} & \textcolor{blue}{1{,}048{,}575} & \textcolor{blue}{63.67\% / 36.33\%} \\",
        changelog, "PC1", "Section 3 (Table 1)",
        "CIC-DDoS2019 (2 files) single row",
        "Retain 2-file row and add expanded 18-file CIC-DDoS2019 and CSE-CIC-IDS2018 rows.",
        "COMPLETE_EXTERNAL_DATASET_MANIFEST.csv",
    )

    # 5. Section 4: Controlled Flow-Extractor Analysis
    sec4_anchor = r"The external failure does not depend on how these rows are treated."
    sec4_addition = (
        sec4_anchor + "\n\n"
        r"\paragraph{Controlled Flow-Extractor Analysis}" + "\n"
        r"Matching feature names and physical units does not establish semantic equivalence across flow exporters. "
        r"Source-code inspection and controlled compilation of \texttt{NTLFlowLyzer} (commit \texttt{d99cd53}) and "
        r"\texttt{CICFlowMeter-4.0} (commit \texttt{98a5eba}) reveal structural differences in transport protocol scope "
        r"(TCP-only in the tested \texttt{NTLFlowLyzer} build versus TCP and UDP in \texttt{CICFlowMeter-4.0}), "
        r"flow timeout defaults ($3{,}600$\,s max / $300$\,s idle versus $120$\,s / $5$\,s), bidirectional teardown logic "
        r"(dual FIN/RST versus \texttt{bwdFIN + bwdFIN == 2}), single-packet flow handling, population versus sample standard deviation, "
        r"and first-packet accounting (\texttt{BasicFlow.firstPacket()} adds the first payload length twice to flow length statistics in the tested \texttt{CICFlowMeter-4.0} build)." + "\n\n"
        r"Table~\ref{tab:extractor_comp} summarises controlled same-PCAP extraction on \texttt{SliceA\_0311\_Portmap} ($511{,}063$ packets). "
        r"\texttt{CICFlowMeter-4.0} emits $190{,}975$ flows ($188{,}253$ UDP, $2{,}638$ TCP), whereas \texttt{NTLFlowLyzer} emits only "
        r"$3{,}036$ TCP flows ($\approx 62.9\times$ fewer flows) because non-TCP packets are omitted in the tested configuration. "
        r"Across capture-disjoint $2\times 2$ cross-extractor training and testing on identical PCAPs, switching extractors drops Attack $F_1$ "
        r"by $15.32$--$36.04$ percentage points ($94.92\%$ to $58.88\%$ for \texttt{CICFlowMeter}$\to$\texttt{NTLFlowLyzer}). "
        r"These findings apply specifically to the tested source commits and configurations." + "\n\n"
        r"\begin{table}[t]" + "\n"
        r"\centering" + "\n"
        r"\small" + "\n"
        r"\begin{tabular}{lll}" + "\n"
        r"\toprule" + "\n"
        r"\textbf{Dimension} & \textbf{NTLFlowLyzer (\texttt{d99cd53})} & \textbf{CICFlowMeter-4.0 (\texttt{98a5eba})} \\" + "\n"
        r"\midrule" + "\n"
        r"Transport scope & TCP only (non-TCP omitted) & TCP (6) and UDP (17) \\" + "\n"
        r"Max / idle timeout & $3{,}600$\,s / $300$\,s & $120$\,s / $5$\,s \\" + "\n"
        r"1st-packet length & Recorded once per packet & \texttt{firstPacket()} counted twice \\" + "\n"
        r"Duration / std.\ dev. & Seconds; population ($1/N$) & Microseconds; sample ($1/(n-1)$) \\" + "\n"
        r"\texttt{SliceA\_0311\_Portmap} & $3{,}036$ flows (TCP only) & $190{,}975$ flows ($\approx 62.9\times$) \\" + "\n"
        r"\bottomrule" + "\n"
        r"\end{tabular}" + "\n"
        r"\caption{Controlled comparison of the tested \texttt{NTLFlowLyzer} and \texttt{CICFlowMeter-4.0} builds on identical PCAPs.}" + "\n"
        r"\label{tab:extractor_comp}" + "\n"
        r"\end{table}"
    )
    clean_txt, hi_txt = _apply_patch(
        clean_txt, hi_txt, sec4_anchor, sec4_addition,
        sec4_anchor + "\n\n" + _blue(sec4_addition.replace(sec4_anchor + "\n\n", "", 1)),
        changelog, "PC2", "Section 4",
        "End of Negative Header Values paragraph",
        "Add Controlled Flow-Extractor Analysis paragraphs and compact Table tab:extractor_comp.",
        "EXTRACTOR_CONFIGURATION_COMPARISON.csv; SAME_PCAP_FLOW_MATCHING.csv; PCAP_INPUT_PROVENANCE.csv",
    )

    # 6. Section 6: Pre-Frozen Confirmation + 17 -> 18 stress conditions
    sec6_anchor = r"Note that CIC-DDoS2019 was only post-freeze."
    sec6_addition = (
        r"Note that the original two-file CIC-DDoS2019 subset was examined earlier in the research cycle and is therefore not a blind test. " + "\n\n"
        r"\paragraph{Pre-Frozen Confirmation and Blind Evaluation Protocol}" + "\n"
        r"Prior to downloading or inspecting labels from the expanded 18-file CIC-DDoS2019 captures or the four CSE-CIC-IDS2018 files, "
        r"all candidate model checkpoints, the $28$-feature H2 mapping, scaling statistics, and validation-selected thresholds ($\tau^*$) "
        r"were locked via SHA-256 checksums (\texttt{FROZEN\_MODEL\_MANIFEST.json}). No retraining, feature re-selection, or threshold calibration "
        r"occurred after external target inspection. Because the expanded CIC-DDoS2019 collection shares its capture campaign with the previously "
        r"examined two-file subset, we classify it as expanded external confirmation, whereas the unexamined CSE-CIC-IDS2018 evaluation is reported "
        r"as a pre-frozen confirmation protocol rather than an externally audited blind evaluation."
    )
    clean_txt, hi_txt = _apply_patch(
        clean_txt, hi_txt, sec6_anchor, sec6_addition,
        _blue(sec6_addition),
        changelog, "PC1", "Section 6",
        "Single sentence on post-freeze CIC-DDoS2019",
        "Document freeze chronology, prior two-file exposure, and pre-frozen confirmation governance.",
        "FROZEN_MODEL_MANIFEST.json; BLIND_EVALUATION_PROTOCOL.md",
    )

    clean_txt, hi_txt = _apply_patch(
        clean_txt, hi_txt,
        r"Five non-adversarial operators give $17$ stress conditions:",
        r"Five non-adversarial operators give $18$ stress conditions:",
        r"Five non-adversarial operators give \textcolor{blue}{$18$} stress conditions:",
        changelog, "Consistency", "Section 6 (Corruption Suite)",
        "17 stress conditions",
        "Correct condition count to 18 verified stress conditions (4 Gaussian + 4 physical + 3 independent missingness + 4 group missingness + 3 outliers).",
        "CONSISTENCY_AUDIT_REPORT.md",
    )

    # 7. Section 7: Checkpoint recovery
    old_sec7_pickles = (
        r"The original pickle objects (\texttt{stacking\_model.pkl,tuned\_models.pkl,best\_params.pkl and models/*.pkl}) are still in the cloud (not re-hydrated). "
        r"We were able to match RF (90.85\%) and XGBoost (90.10\%) pretty well when doing our reconstruction from the \texttt{merged\_CSVs.csv} (with all features being float32). "
        r"CatBoost was off by 0.13\% (88.11\%) and SV off by 0.04\% (90.27\%). However, the Stacking was off by -1.62\% (92.80\%). "
        r"When running the same experiment using the exact same code (\texttt{run\_experiment.py}), but on the re-hydrated float64 matrix (\texttt{processed\_data.pkl} - 490,541 x 319) "
        r"we got the exact same answer (Acc=0.944205, Macro-F1=0.877477). Therefore the difference must have been due to the float32 issue as well as some other small differences "
        r"like missing out on the sample\_weights/early\_stopping in the StackingClassifier."
    )
    new_sec7_pickles = (
        r"All $22$ legacy and frozen checkpoint artifacts—including \texttt{stacking\_model.pkl}, \texttt{tuned\_models.pkl}, \texttt{best\_params.pkl}, and \texttt{models/*.pkl}—"
        r"have now been locally hydrated and verified via SHA-256. Direct evaluation of the recovered original \texttt{stacking\_model.pkl} reproduces historical "
        r"$94.4205\%$ accuracy and $87.7477\%$ Macro-$F_1$ bit-for-bit on the hydrated \texttt{float64} matrix (\texttt{processed\_data.pkl}, $490{,}541\times 319$), "
        r"matching the clean \texttt{float64} reconstruction ($94.42\%$ / $87.75\%$) whereas an earlier \texttt{float32} rebuild from \texttt{merged\_CSVs.csv} "
        r"yielded $92.80\%$ accuracy ($86.63\%$ Macro-$F_1$) alongside RF ($90.85\%$), XGBoost ($90.10\%$), CatBoost ($88.11\%$), and Soft Voting ($90.27\%$). "
        r"Only the initial exploratory pre-Optuna baseline pickles remain non-authoritative relative to the tuned ensemble; the complete 14-item checkpoint inventory is provided in Supplementary Material."
    )
    clean_txt, hi_txt = _apply_patch(
        clean_txt, hi_txt, old_sec7_pickles, new_sec7_pickles, _blue(new_sec7_pickles),
        changelog, "PC4", "Section 7",
        "Outdated statement that original pickles are still in the cloud",
        "Update with verified SHA-256 hydration of 22 artifacts and bit-exact 94.4205% / 87.7477% evaluation of stacking_model.pkl.",
        "MODEL_REPRODUCTION_COMPARISON.csv; ARTIFACTS_14ITEM_AUDIT.csv",
    )

    old_sec7_m3 = r"There were 68 out of 105,117 BCCC flips (0.065\%) at 0.50 and 87 at 0.80 ($|\Delta\text{Acc}|=0.000171$)."
    new_sec7_m3 = (
        r"There were 68 out of 105,117 BCCC flips (0.065\%) at 0.50 and 87 at 0.80 ($|\Delta\text{Acc}|=0.000171$; $\text{MAE}=0.001244$) under per-stratum \texttt{RandomState(42)} sampling "
        r"($55/96$ flips at $n_{\mathrm{jobs}}=1$), whereas sequential shared-RNG sampling increases divergence to $590/516$ and $628/522$ flips ($\max|\Delta p|=0.7327$)."
    )
    clean_txt, hi_txt = _apply_patch(
        clean_txt, hi_txt, old_sec7_m3, new_sec7_m3,
        r"There were 68 out of 105,117 BCCC flips (0.065\%) at 0.50 and 87 at 0.80 ($|\Delta\text{Acc}|=0.000171$"
        + _blue(r"; $\text{MAE}=0.001244$) under per-stratum \texttt{RandomState(42)} sampling ($55/96$ flips at $n_{\mathrm{jobs}}=1$), whereas sequential shared-RNG sampling increases divergence to $590/516$ and $628/522$ flips ($\max|\Delta p|=0.7327$)."),
        changelog, "PC4", "Section 7",
        "Single sentence on 68/87 BCCC flips",
        "Incorporate controlled M3 refit reconciliation across sampling RNG and n_jobs configurations.",
        "M3_REFIT_RECONCILIATION.csv",
    )

    # 8. Section 9: PC3 Below-Chance ROC-AUC + PC1 Expanded External
    old_sec9_auc = (
        r"\paragraph{Below-Chance ROC-AUC ($0.2987$)}" + "\n"
        r"To rule out a bug, we audited \texttt{common\_stacking.pkl} directly. The identity $P(\text{Attack})+P(\text{Suspicious})=1-P(\text{Benign})$ holds exactly ($\max|\Delta|=0$), "
        r"and the same checkpoint reaches ROC-AUC $0.982770$ on internal BCCC Test, which excludes inverted training labels or wrong prediction-column indexing. "
        r"Removing base learners one at a time on all CICIDS2017 flows shows that the embedded XGBoost inverts rankings out of domain ($0.2523$ AUC; benign median score $0.3804$ above attack median $0.0946$). "
        r"It is not the only cause: \texttt{RF+CatBoost} Stacking without XGBoost still scores only $0.4762$ (below chance, versus $0.5173$ for \texttt{RF+CatBoost} Soft Voting), "
        r"so the linear meta-learner degrades ranking on its own and XGBoost then pushes the AUC down to $0.2987$. We present this as controlled empirical isolation, not as a single proven cause of the shift."
    )
    new_sec9_auc = (
        r"\paragraph{Below-Chance ROC-AUC ($0.2987$)}" + "\n"
        r"To clarify why ROC-AUC falls below $0.50$, recall its exact pairwise rank-sum definition:" + "\n"
        r"\begin{equation}" + "\n"
        r"\mathrm{AUC} = \Pr\!\left(s(X^{+})>s(X^{-})\right) + \frac{1}{2}\Pr\!\left(s(X^{+})=s(X^{-})\right)," + "\n"
        r"\end{equation}" + "\n"
        r"where $X^{+}$ denotes an attack flow, $X^{-}$ denotes a benign flow, and $s(X)$ is the predicted attack score. "
        r"An AUC of $0.298674$ therefore signifies $29.87\%$ pairwise ranking success across positive--negative pairs (with ties receiving half credit), rather than classification accuracy. "
        r"Direct Mann--Whitney rank calculation reproduces \texttt{scikit-learn} to machine precision ($0.298674$ versus $0.298674$), and complement symmetry holds identically:" + "\n"
        r"\begin{equation}" + "\n"
        r"\mathrm{AUC}(1-s)=1-\mathrm{AUC}(s) = 0.701326." + "\n"
        r"\end{equation}" + "\n"
        r"Score complementation is strictly a mathematical diagnostic and not a valid deployment correction selected using external target labels. "
        r"We audited \texttt{common\_stacking.pkl} directly: $P(\text{Attack})+P(\text{Suspicious})=1-P(\text{Benign})$ holds exactly ($\max|\Delta|=0$), "
        r"and the same checkpoint achieves $0.982770$ ROC-AUC on internal BCCC Test. While internal AUC and probability conservation alone cannot rule out every downstream error, "
        r"combined with schema, column-order, and Mann--Whitney checks they distinguish genuine out-of-domain ranking failure from indexing bugs, threshold effects, calibration error, and extractor shift. "
        r"Removing base learners one at a time on all $2{,}830{,}743$ CICIDS2017 flows isolates embedded XGBoost rank inversion ($0.2523$ AUC; benign median $0.3804 >$ attack median $0.0946$), "
        r"compounded by the linear meta-learner (\texttt{RF+CatBoost} Stacking scores $0.4762$ versus $0.5173$ for Soft Voting). We present this as controlled empirical isolation rather than a single proven cause."
    )
    clean_txt, hi_txt = _apply_patch(
        clean_txt, hi_txt, old_sec9_auc, new_sec9_auc, _blue(new_sec9_auc),
        changelog, "PC3", "Section 9",
        "Below-Chance ROC-AUC (0.2987) paragraph",
        "Add Mann-Whitney AUC equation, AUC(1-s) symmetry equation, verified 0.298674 / 0.701326 checks, and qualify causal/bug-exclusion wording.",
        "INDEPENDENT_AUC_RECALCULATION.csv; SCORE_DISTRIBUTION_STATISTICS.csv",
    )

    sec9_ext_anchor = r"Reasonable ranking (such as the UDP AUC) is useless at operating thresholds because external attack scores sit between about $0.021$ and $0.034$, far below $\tau^*=0.80$."
    sec9_ext_addition = (
        sec9_ext_anchor + "\n\n"
        r"\paragraph{Expanded External and Pre-Frozen Confirmation Evaluation}" + "\n"
        r"Table~\ref{tab:expanded_ext} reports results across the expanded 18-file CIC-DDoS2019 corpus ($N=70{,}427{,}637$) and the pre-frozen CSE-CIC-IDS2018 DoS/DDoS captures ($N=3{,}145{,}724$). "
        r"Frozen M3 Stacking collapses to $0.18\%$ recall on expanded CIC-DDoS2019 ($0.7552$ ROC-AUC) and $10.42\%$ recall on CSE-CIC-IDS2018 ($0.5595$ exact full-population ROC-AUC; $0.5623$ strided). "
        r"By contrast, benign-only Isolation Forest exhibits sharp environment dependence: on expanded CIC-DDoS2019, raw Isolation Forest reaches $78.16\%$ recall ($2.96\%$ FPR, $0.8868$ AUC) "
        r"and source-quantile-scaled Isolation Forest (using frozen M3 benign $[p_1, p_{99}]$ quantiles rather than target statistics) reaches $90.07\%$ recall ($5.91\%$ FPR, $0.8877$ AUC), "
        r"whereas on CSE-CIC-IDS2018 raw Isolation Forest drops to $0.13\%$ recall ($0.2030$ exact full-population AUC; $0.1908$ strided). "
        r"These divergences confirm that external generalisation remains unsolved across unseen network campaigns." + "\n\n"
        r"\begin{table}[t]" + "\n"
        r"\centering" + "\n"
        r"\small" + "\n"
        r"\begin{tabular}{llrr}" + "\n"
        r"\toprule" + "\n"
        r"\textbf{Model} & \textbf{Dataset} & \textbf{Recall (\%)} & \textbf{ROC-AUC} \\" + "\n"
        r"\midrule" + "\n"
        r"Frozen M3 Stacking ($\tau^*=0.80$) & Original CIC-DDoS2019 (2 files) & 1.685 & 0.7001 \\" + "\n"
        r"Frozen M3 Stacking ($\tau^*=0.80$) & Expanded CIC-DDoS2019 (18 files) & 0.18 & 0.7552 \\" + "\n"
        r"Frozen M3 Stacking ($\tau^*=0.80$) & CSE-CIC-IDS2018 (DoS/DDoS) & 10.42 & 0.5595$^{a}$ \\" + "\n"
        r"Raw Isolation Forest ($\tau=0.55$) & Expanded CIC-DDoS2019 (FPR 2.96\%) & 78.16 & 0.8868 \\" + "\n"
        r"Quantile Isolation Forest ($\tau=0.75$) & Expanded CIC-DDoS2019 (FPR 5.91\%) & 90.07 & 0.8877 \\" + "\n"
        r"Raw Isolation Forest ($\tau=0.55$) & CSE-CIC-IDS2018 (DoS/DDoS) & 0.13 & 0.2030$^{b}$ \\" + "\n"
        r"\bottomrule" + "\n"
        r"\end{tabular}" + "\n"
        r"\caption{Expanded external and pre-frozen confirmation results. $^{a}$Exact full-population AUC $0.5595$ ($0.5623$ strided). $^{b}$Exact full-population AUC $0.2030$ ($0.1908$ strided).}" + "\n"
        r"\label{tab:expanded_ext}" + "\n"
        r"\end{table}"
    )
    clean_txt, hi_txt = _apply_patch(
        clean_txt, hi_txt, sec9_ext_anchor, sec9_ext_addition,
        sec9_ext_anchor + "\n\n" + _blue(sec9_ext_addition.replace(sec9_ext_anchor + "\n\n", "", 1)),
        changelog, "PC1", "Section 9",
        "End of External CIC-DDoS2019 Failure paragraph",
        "Add Expanded External and Pre-Frozen Confirmation Evaluation paragraph and compact Table tab:expanded_ext.",
        "EXPANDED_EXTERNAL_RESULTS.csv; EXACT_FULL_POPULATION_AUC_VERIFICATION.csv",
    )

    # 9. Section 10: Common-extractor experiment + full negative FwdHdr audit
    sec10_anchor = r"meaning that thresholding cannot help with score compression in the case of severe unseen-domain shift."
    sec10_addition = (
        sec10_anchor + "\n\n"
        r"\paragraph{Common-Extractor Probe and Full Negative-Header Audit}" + "\n"
        r"To test whether eliminating extractor differences restores transfer, we re-extracted real CIC-DDoS2019 PCAPs with the same "
        r"\texttt{NTLFlowLyzer} build used for BCCC-2024 and evaluated eligible TCP flows ($N=19{,}325$). External attack recall remains "
        r"$0.47\%$ ($\text{ROC-AUC}=0.1753$ for BCCC-only; $0.3723$ for Frozen M3), demonstrating that common extraction alone does not resolve "
        r"background and attack-mechanism shifts across campaigns. Separately, auditing all $22$ external CSV files confirms $8{,}779{,}248$ "
        r"negative \texttt{Fwd Header Length} rows across the 18 CIC-DDoS2019 files (compared to $8{,}178$ in the smaller two-file subset) "
        r"and zero negative rows across all four examined CSE-CIC-IDS2018 files."
    )
    clean_txt, hi_txt = _apply_patch(
        clean_txt, hi_txt, sec10_anchor, sec10_addition,
        sec10_anchor + "\n\n" + _blue(sec10_addition.replace(sec10_anchor + "\n\n", "", 1)),
        changelog, "PC2", "Section 10",
        "End of Section 10",
        "Add Common-Extractor Probe (0.47% recall, 0.1753 AUC) and full 8,779,248 negative header audit.",
        "COMMON_EXTRACTOR_RESULTS.csv; NEGATIVE_FWDHDR_AUDIT.csv",
    )

    # 10. Section 12: 17 -> 18 conditions + grouped-OOF note
    clean_txt, hi_txt = _apply_patch(
        clean_txt, hi_txt,
        r"averaged over seeds $\{42,123,2026\}$ and all $17$ conditions",
        r"averaged over seeds $\{42,123,2026\}$ and all $18$ conditions",
        r"averaged over seeds $\{42,123,2026\}$ and all \textcolor{blue}{$18$} conditions",
        changelog, "Consistency", "Section 12",
        "17 conditions in Section 12 intro",
        "Correct condition count to 18.",
        "CONSISTENCY_AUDIT_REPORT.md",
    )
    clean_txt, hi_txt = _apply_patch(
        clean_txt, hi_txt,
        r"\textbf{Mean (17 stresses)}",
        r"\textbf{Mean (18 stresses)}",
        _blue(r"\textbf{Mean (18 stresses)}"),
        changelog, "Consistency", "Section 12 (Table 5)",
        "Mean (17 stresses)",
        "Correct Table 5 header from 17 to 18 stresses.",
        "CONSISTENCY_AUDIT_REPORT.md",
    )
    clean_txt, hi_txt = _apply_patch(
        clean_txt, hi_txt,
        r"Over all $17$ stresses, $G_5$ lifts mean corrupted $H_{F_1}$",
        r"Over all $18$ stresses, $G_5$ lifts mean corrupted $H_{F_1}$",
        r"Over all \textcolor{blue}{$18$} stresses, $G_5$ lifts mean corrupted $H_{F_1}$",
        changelog, "Consistency", "Section 12",
        "Over all 17 stresses",
        "Correct condition count to 18; grouped-OOF sensitivity check noted.",
        "CONSISTENCY_AUDIT_REPORT.md",
    )

    # 11. Section 14 Discussion: concise additions for PC1-PC5
    sec14_anchor = r"Benign-only detectors such as Isolation Forest are more sensitive externally ($36.27\%$), but at $10.75\%$ false alarms on benign traffic."
    sec14_addition = (
        sec14_anchor + " "
        r"Expanded 18-file CIC-DDoS2019 ($0.18\%$ M3 recall) and pre-frozen CSE-CIC-IDS2018 ($10.42\%$ M3 recall; $0.13\%$ raw Isolation Forest recall) "
        r"reinforce that environment-specific traffic composition governs both supervised and anomaly-based detectors. "
        r"Controlled same-PCAP runs further show that flow-extractor semantics alter traffic representation substantially, yet common extraction alone ($0.47\%$ recall) "
        r"does not overcome campaign shift, and below-chance historical ROC-AUC ($0.2987$) reflects genuine out-of-domain ranking failure."
    )
    clean_txt, hi_txt = _apply_patch(
        clean_txt, hi_txt, sec14_anchor, sec14_addition,
        sec14_anchor + " " + _blue(sec14_addition.replace(sec14_anchor + " ", "", 1)),
        changelog, "PC1, PC2, PC3", "Section 14 (Discussion)",
        "End of Discussion item 4",
        "Integrate expanded external, extractor, common-extraction, and below-chance AUC takeaways into Discussion.",
        "EXPANDED_EXTERNAL_RESULTS.csv; COMMON_EXTRACTOR_RESULTS.csv",
    )

    # 12. Section 15 Threats to Validity (update items 1, 3, 6, 12)
    clean_txt, hi_txt = _apply_patch(
        clean_txt, hi_txt,
        r"\item Unhydrated checkpoints: Legacy three-class pickles are still cloud stubs. Hence, the 94.42\% accuracy depends on the \texttt{processed\_data.pkl} and \texttt{run\_experiment.py}.",
        r"\item Historical checkpoints and exploratory stubs: All 22 legacy and frozen checkpoints (including \texttt{stacking\_model.pkl}) are now locally hydrated and SHA-256 verified ($94.4205\%$ bit-exact); only early pre-Optuna baseline pickles remain non-authoritative.",
        r"\item " + _blue(r"Historical checkpoints and exploratory stubs: All 22 legacy and frozen checkpoints (including \texttt{stacking\_model.pkl}) are now locally hydrated and SHA-256 verified ($94.4205\%$ bit-exact); only early pre-Optuna baseline pickles remain non-authoritative."),
        changelog, "PC4", "Section 15 (Threats to Validity)",
        "Item 1 (Unhydrated checkpoints)",
        "Update outdated unhydrated-checkpoint threat with verified hydration status.",
        "ARTIFACTS_14ITEM_AUDIT.csv",
    )
    clean_txt, hi_txt = _apply_patch(
        clean_txt, hi_txt,
        r"\item Extractor semantics: NTLFlowLyzer and CICFlowMeter differ in terms of how they handle timeouts, interpret payloads as opposed to wire length, and whether they allow counter overflow (8,178 negative header counts of CIC-DDoS2019).",
        r"\item Extractor semantics: Tested \texttt{NTLFlowLyzer} (\texttt{d99cd53}) and \texttt{CICFlowMeter-4.0} (\texttt{98a5eba}) builds differ in protocol scope, timeouts, \texttt{firstPacket()} accounting, and counter overflow ($8{,}779{,}248$ negative header rows in 18-file CIC-DDoS2019 vs.\ $8{,}178$ in two files and $0$ in examined CSE-CIC-IDS2018).",
        r"\item " + _blue(r"Extractor semantics: Tested \texttt{NTLFlowLyzer} (\texttt{d99cd53}) and \texttt{CICFlowMeter-4.0} (\texttt{98a5eba}) builds differ in protocol scope, timeouts, \texttt{firstPacket()} accounting, and counter overflow ($8{,}779{,}248$ negative header rows in 18-file CIC-DDoS2019 vs.\ $8{,}178$ in two files and $0$ in examined CSE-CIC-IDS2018)."),
        changelog, "PC2", "Section 15 (Threats to Validity)",
        "Item 3 (Extractor semantics)",
        "Update with exact tested commits and full 8,779,248 negative header audit.",
        "EXTRACTOR_CONFIGURATION_COMPARISON.csv; NEGATIVE_FWDHDR_AUDIT.csv",
    )
    clean_txt, hi_txt = _apply_patch(
        clean_txt, hi_txt,
        r"\item Subset for the external test: We've used only \texttt{Portmap.csv} and \texttt{UDPLag.csv} and the previously reported values for these datasets have been found, therefore, the test is neither new nor blind.",
        r"\item External test scope and pre-frozen confirmation: While we expanded external testing to 18 CIC-DDoS2019 files ($70{,}427{,}637$ flows) and pre-frozen CSE-CIC-IDS2018 ($3{,}145{,}724$ DoS/DDoS + $1{,}048{,}575$ BruteForce control), the original two-file CIC-DDoS2019 subset was development-exposed and CSE-CIC-IDS2018 is pre-frozen confirmation rather than an independently audited blind evaluation.",
        r"\item " + _blue(r"External test scope and pre-frozen confirmation: While we expanded external testing to 18 CIC-DDoS2019 files ($70{,}427{,}637$ flows) and pre-frozen CSE-CIC-IDS2018 ($3{,}145{,}724$ DoS/DDoS + $1{,}048{,}575$ BruteForce control), the original two-file CIC-DDoS2019 subset was development-exposed and CSE-CIC-IDS2018 is pre-frozen confirmation rather than an independently audited blind evaluation."),
        changelog, "PC1", "Section 15 (Threats to Validity)",
        "Item 6 (Subset for the external test)",
        "Update with expanded 18-file and CSE-CIC-IDS2018 confirmation scope and honest blindness distinction.",
        "BLIND_EVALUATION_PROTOCOL.md",
    )
    clean_txt, hi_txt = _apply_patch(
        clean_txt, hi_txt,
        r"\item Independent reproduction pending (E10): 33 pytest tests and 104 of 104 artifact checks succeeded along with self-reproduction in a clean directory. Independent third-party reproduction has not yet been performed; code and scripts are available at the repository.",
        r"\item Independent reproduction pending (E10): $48$ of $48$ automated pytest tests, $18$ of $18$ numerical checks, standalone Overleaf compilation, and SHA-256 checkpoint/dataset manifests succeeded locally. Independent third-party human reproduction outside the authoring team remains PENDING.",
        r"\item " + _blue(r"Independent reproduction pending (E10): $48$ of $48$ automated pytest tests, $18$ of $18$ numerical checks, standalone Overleaf compilation, and SHA-256 checkpoint/dataset manifests succeeded locally. Independent third-party human reproduction outside the authoring team remains PENDING."),
        changelog, "PC5", "Section 15 (Threats to Validity)",
        "Item 12 (Independent reproduction pending)",
        "Update with 48/48 pytest, 18/18 numerical checks, standalone Overleaf check, and explicit PENDING third-party reproduction.",
        "TEST_EXECUTION_REPORT.md; MANUSCRIPT_NUMERICAL_AUDIT.csv; PC5_INDEPENDENT_REPRODUCTION_CLOSURE.md",
    )

    # 13. Section 16 Conclusion + Data/Code Availability
    sec16_anchor = r"It did not lead to better generalisation on an external dataset."
    sec16_addition = (
        sec16_anchor + " "
        r"Expanded four-dataset testing ($70.43$\,M CIC-DDoS2019 and $3.15$\,M CSE-CIC-IDS2018 flows), controlled same-PCAP extractor audits ($0.47\%$ external recall under common \texttt{NTLFlowLyzer} extraction), "
        r"exact Mann--Whitney verification of below-chance ROC-AUC, and bit-exact recovery of \texttt{stacking\_model.pkl} ($94.4205\%$) confirm that cross-environment generalisation remains unresolved, "
        r"while independent third-party reproduction remains pending."
    )
    clean_txt, hi_txt = _apply_patch(
        clean_txt, hi_txt, sec16_anchor, sec16_addition,
        sec16_anchor + " " + _blue(sec16_addition.replace(sec16_anchor + " ", "", 1)),
        changelog, "PC1-PC5", "Section 16 (Conclusion)",
        "End of Conclusion paragraph 1",
        "Add concise synthesis of PC1-PC5 findings without rewriting Conclusion.",
        "FINAL_SUBMISSION_READINESS_REPORT.md",
    )

    old_data_avail = (
        r"All source datasets (BCCC-cPacket-Cloud-DDoS-2024, CICIDS2017, CIC-DDoS2019) are publicly available from their original creators. " + "\n\n"
        r"The base project repository link is \url{https://github.com/bhavana-7724/ddos_detection_cross_dataset_robustness}"
    )
    new_data_avail = (
        r"All source datasets (BCCC-cPacket-Cloud-DDoS-2024, CICIDS2017, CIC-DDoS2019, CSE-CIC-IDS2018) are publicly available from their original creators. " + "\n\n"
        r"The base project repository link is \url{https://github.com/bhavana-7724/ddos_detection_cross_dataset_robustness}. "
        r"The latest verified revision artifacts were committed locally on branch \texttt{release/computer-networks-revision} (commit \texttt{1d29f3e}) and have not yet been confirmed as pushed to GitHub; independent reproduction instructions are provided in Supplementary Material."
    )
    clean_txt, hi_txt = _apply_patch(
        clean_txt, hi_txt, old_data_avail, new_data_avail, _blue(new_data_avail),
        changelog, "PC5", "Data and Code Availability",
        "Original 3-dataset availability and base URL",
        "Include CSE-CIC-IDS2018 and disclose local commit 1d29f3e status honestly.",
        "Git repository log (release/computer-networks-revision)",
    )

    # Write Version A & B
    OUT.mkdir(parents=True, exist_ok=True)
    clean_tex = OUT / "Computer_Networks_Final_Manuscript.tex"
    hi_tex = OUT / "Computer_Networks_Highlighted_Revision.tex"
    clean_tex.write_text(clean_txt, encoding="utf-8")
    hi_tex.write_text(hi_txt, encoding="utf-8")

    # Copy figures & references.bib from _orig_source so compilation uses original figures
    fig_dst = OUT / "figures"
    fig_dst.mkdir(parents=True, exist_ok=True)
    for f in (ORIG / "figures").glob("*"):
        if f.is_file():
            shutil.copy2(f, fig_dst / f.name)
    shutil.copy2(ORIG / "references.bib", OUT / "references.bib")

    # Copy verified Supplementary Material, Professor Response, and Tracker
    shutil.copy2(FIN / "09_SUPPLEMENTARY/Supplementary_Material.pdf", OUT / "Supplementary_Material.pdf")
    shutil.copy2(FIN / "10_PROFESSOR_RESPONSE/PROFESSOR_CORRECTION_RESPONSE.pdf", OUT / "PROFESSOR_CORRECTION_RESPONSE.pdf")
    shutil.copy2(FIN / "10_PROFESSOR_RESPONSE/PROFESSOR_CORRECTION_TRACKER.csv", OUT / "PROFESSOR_CORRECTION_TRACKER.csv")

    # Write Version C: MANUSCRIPT_CHANGE_LOG.md + source diff
    diff_lines = list(difflib.unified_diff(
        orig_txt.splitlines(keepends=True),
        clean_txt.splitlines(keepends=True),
        fromfile="_orig_source/ddospaper.tex",
        tofile="Computer_Networks_Final_Manuscript.tex",
    ))
    (OUT / "manuscript_source_diff.patch").write_text("".join(diff_lines), encoding="utf-8")

    md_lines = [
        "# Targeted Revision Change Log (`csmlpaperfin.pdf` / `ddospaper.tex`)",
        "",
        "| Professor concern | Original section | Original paragraph | Added or replaced text | Reason | Evidence |",
        "|---|---|---|---|---|---|",
    ]
    for row in changelog:
        added_esc = row["added"].replace("|", "\\|")
        md_lines.append(
            f"| {row['concern']} | {row['section']} | {row['orig']} | `{added_esc}` | {row['reason']} | {row['evidence']} |"
        )
    (OUT / "MANUSCRIPT_CHANGE_LOG.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")

    # Compile Version A & Version B
    print("[Targeted 1/3] Compiling clean revised manuscript...", flush=True)
    run_tectonic(clean_tex)
    clean_pages = count_pdf_pages(OUT / "Computer_Networks_Final_Manuscript.pdf")

    print("[Targeted 2/3] Compiling highlighted revised manuscript...", flush=True)
    run_tectonic(hi_tex)
    hi_pages = count_pdf_pages(OUT / "Computer_Networks_Highlighted_Revision.pdf")

    # Build Overleaf ZIP and verify standalone compilation
    print("[Targeted 3/3] Packaging and verifying Overleaf ZIP...", flush=True)
    zip_path = OUT / "Computer_Networks_Final_Overleaf.zip"
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.write(clean_tex, arcname="Computer_Networks_Final_Manuscript.tex")
        zf.write(OUT / "references.bib", arcname="references.bib")
        for f in sorted(fig_dst.glob("*")):
            if f.is_file():
                zf.write(f, arcname=f"figures/{f.name}")

    with tempfile.TemporaryDirectory() as td:
        td_path = Path(td)
        with zipfile.ZipFile(zip_path, "r") as zf:
            zf.extractall(td_path)
        run_tectonic(td_path / "Computer_Networks_Final_Manuscript.tex")
        ov_pages = count_pdf_pages(td_path / "Computer_Networks_Final_Manuscript.pdf")

    print(
        f"DONE! Clean={clean_pages}p, Highlighted={hi_pages}p, Overleaf_ZIP={ov_pages}p, Patches={len(changelog)}",
        flush=True,
    )


if __name__ == "__main__":
    main()
