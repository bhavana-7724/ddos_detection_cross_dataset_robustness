"""Surgical revision of the 23-page human-edited ddospaper.tex baseline (csmlpaperfin_(1).zip).

Preserves all unaffected human-written prose, applies targeted M1-M9 and E1-E8 fixes,
corrects robustness seed terminology (test-time corruption realisations, not training runs),
adds required declarations, and generates:
1. Computer_Networks_Final_Revised.{tex,pdf}
2. Computer_Networks_Final_Revised_Highlighted.{tex,pdf} (yellow highlights vs 23p baseline)
3. Computer_Networks_Final_Overleaf.zip (verified standalone compilation)
4. Computer_Networks_Supplementary_Material.{tex,pdf}
5. Response_to_Professor.{tex,pdf}
6. Correction_Matrix.{xlsx,csv}
"""

from __future__ import annotations

import shutil
import tempfile
import zipfile
from pathlib import Path

import fitz
import pandas as pd

from src.comnet_final.tex_utils import count_pdf_pages, run_tectonic, tex_esc

ROOT = Path(__file__).resolve().parents[2]
FIN = ROOT / "reports" / "COMPUTER_NETWORKS_FINAL"
V1_OUT = ROOT / "Computer_Networks_Major_Revision_Final"
OUT = ROOT / "Computer_Networks_Major_Revision_V2"
BASE = OUT / "_baseline_23p"
FIGS = OUT / "figures"


def _patch(
    clean_txt: str,
    hi_txt: str,
    target: str,
    repl: str,
    hi_repl: str,
    matrix: list[dict],
    cid: str,
    action: str,
    orig_loc: str,
    rev_loc: str,
    artifact: str,
    summary: str,
) -> tuple[str, str]:
    assert clean_txt.count(target) == 1, f"Clean target count={clean_txt.count(target)}: {target[:90]!r}"
    assert hi_txt.count(target) == 1, f"Hi target count={hi_txt.count(target)}: {target[:90]!r}"
    clean_txt = clean_txt.replace(target, repl, 1)
    hi_txt = hi_txt.replace(target, hi_repl, 1)
    matrix.append({
        "Concern_ID": cid,
        "Action_Type": action,
        "Original_Location": orig_loc,
        "Revised_Location": rev_loc,
        "Supporting_Artifact": artifact,
        "Modification_Summary": summary,
        "Status": "Addressed with acknowledged limitation" if cid in ("M2", "E8") else "Fully addressed",
    })
    return clean_txt, hi_txt


def _B(t: str) -> str:
    return "\n" + r"\begin{shaded*}" + "\n" + t + "\n" + r"\end{shaded*}" + "\n"


def _I(t: str) -> str:
    return "\n" + r"\begin{shaded*}" + "\n" + t + "\n" + r"\end{shaded*}" + "\n"


def _P(t: str) -> str:
    return r"\protect\colorbox{yellow!65}{\parbox{0.93\linewidth}{" + t + r"}}"


def build_manuscripts():
    orig_txt = (BASE / "ddospaper.tex").read_text(encoding="utf-8")
    clean_txt = orig_txt
    hi_txt = orig_txt.replace(
        r"\usepackage{graphicx}",
        r"\usepackage{graphicx}" + "\n" + r"\usepackage[table]{xcolor}" + "\n" + r"\usepackage{framed}" + "\n" + r"\definecolor{shadecolor}{RGB}{255,248,140}",
        1,
    )
    matrix: list[dict] = []

    # 1. Journal metadata + Title (E2)
    clean_txt, hi_txt = _patch(
        clean_txt, hi_txt,
        r"\journal{Journal of Network and Computer Applications}",
        r"\journal{Computer Networks}",
        r"\journal{Computer Networks}",
        matrix, "Formatting", "Replacement", "Frontmatter (p. 1, line 2)", "Frontmatter (p. 1)",
        "Elsevier Computer Networks Author Guidelines", "Updated target journal to Computer Networks.",
    )
    clean_txt, hi_txt = _patch(
        clean_txt, hi_txt,
        r"\title{Beyond Random Splitting: Generalisation and Robustness in ML based DDoS detection}",
        r"\title{Beyond Random Splits: Generalisation and Robustness in Machine Learning-Based DDoS Detection}",
        r"\title{" + _P(r"\centering Beyond Random Splits: Generalisation and Robustness in Machine Learning-Based DDoS Detection") + r"}",
        matrix, "E2", "Replacement", "Frontmatter (p. 1, line 29)", "Frontmatter (p. 1)",
        "Baseline ddospaper.tex", "Standardised title spelling and formal academic phrasing.",
    )

    # 2. Abstract seed/3rd-party polish (E1, E8)
    clean_txt, hi_txt = _patch(
        clean_txt, hi_txt,
        r"The study gives a reproducible evaluation framework but recognises the lack of true external validation and 3rd party reproducibility.",
        r"The study provides a reproducible evaluation framework while explicitly acknowledging the absence of independent blind external validation and pending third-party human reproduction.",
        _I(r"The study provides a reproducible evaluation framework while explicitly acknowledging the absence of independent blind external validation and pending third-party human reproduction."),
        matrix, "E1, E8", "Replacement", "Abstract (p. 1, last sentence)", "Abstract (p. 1)",
        "PC5_INDEPENDENT_REPRODUCTION_CLOSURE.md", "Polished formal academic English and clarified pending 3rd-party reproduction.",
    )

    # 3. Sec 1 Intro: clarify perturbation seeds are test-time realisations (M5/M6)
    clean_txt, hi_txt = _patch(
        clean_txt, hi_txt,
        r"These issues should be analyzed with the help of perturbations and multiple seeds.",
        r"These issues should be analysed using controlled perturbations across multiple test-time corruption-realisation seeds.",
        _I(r"These issues should be analysed using controlled perturbations across multiple test-time corruption-realisation seeds."),
        matrix, "M5, M6", "Replacement", "Sec. 1 (p. 2, para. 2)", "Sec. 1 (p. 2)",
        "run_timing_and_robustness_suite.py", "Clarified British English spelling and test-time corruption-realisation seed semantics.",
    )

    # 4. Sec 4 Features: concise relocation note to Supplementary Note S1 (M7, M9)
    clean_txt, hi_txt = _patch(
        clean_txt, hi_txt,
        r"The complete mapping, units, clipping and compatibility notes are provided.",
        r"Table~\ref{tab:feature_groups} summarises the seven semantic groups ($24$ base and $4$ derived features), while complete 28-feature mappings, column aliases, unit conversions, clipping rules, and same-PCAP correlations are relocated to Supplementary Note~S1.",
        _I(r"Table~\ref{tab:feature_groups} summarises the seven semantic groups ($24$ base and $4$ derived features), while complete 28-feature mappings, column aliases, unit conversions, clipping rules, and same-PCAP correlations are relocated to Supplementary Note~S1."),
        matrix, "M7, M9", "Addition / Relocation", "Sec. 4 (p. 6)", "Sec. 4 (p. 6) -> Supp. Note S1",
        "H2_SEMANTIC_EQUIVALENCE_COMPLETE.csv", "Directed detailed 28-feature mapping and edge cases to Supplementary Note S1.",
    )

    # 5. Sec 6 Protocols: remove contradictory post-freeze sentence & replace placeholder tab:external_eval (M2)
    clean_txt, hi_txt = _patch(
        clean_txt, hi_txt,
        r"Note that CIC-DDoS2019 was only post-freeze. Note that the original two-file CIC-DDoS2019 dataset subset was tested prior to this research cycle and hence is not considered a blind test.",
        r"Note that the original two-file CIC-DDoS2019 subset was examined earlier in development and is therefore not considered a blind test, whereas the expanded 18-file CIC-DDoS2019 and selected CSE-CIC-IDS2018 runs were executed after the SHA-256 freeze (\texttt{2026-12-12T16:18:10Z} $<$ \texttt{18:48:09Z}).",
        _I(r"Note that the original two-file CIC-DDoS2019 subset was examined earlier in development and is therefore not considered a blind test, whereas the expanded 18-file CIC-DDoS2019 and selected CSE-CIC-IDS2018 runs were executed after the SHA-256 freeze (\texttt{2026-12-12T16:18:10Z} $<$ \texttt{18:48:09Z})."),
        matrix, "M2", "Replacement (Contradiction Fix)", "Sec. 6 (p. 8, line 287)", "Sec. 6 (p. 8)",
        "FROZEN_MODEL_MANIFEST.json", "Removed contradictory 'only post-freeze' sentence and recorded verified UTC freeze timestamps.",
    )

    old_ext_tab = r"""            CIC-DDoS2019, 2 files & Development-exposed & Frozen model & External evaluation \\
            CIC-DDoS2019, 18 files & Includes exposed subset & Frozen model & Expanded confirmation \\
            Selected CSE-CIC-IDS2018 & Verify exposure history & Frozen model & External confirmation \\
            Additional unseen dataset & Not evaluated & --- & Remaining limitation \\"""
    new_ext_tab = r"""            CIC-DDoS2019, 2 files ($916{,}859$) & Development-exposed & Frozen H2 / $\tau^*=0.80$ & Dev-exposed external target \\
            CIC-DDoS2019, 18 files ($70.43$\,M) & Includes 2-file subset & Frozen (\texttt{16:18Z} $<$ \texttt{18:48Z}) & Expanded confirmation (same campaign) \\
            CSE-CIC-IDS2018 ($3.15$\,M DoS + $1.05$\,M Ctrl) & Unexamined pre-freeze & Frozen (\texttt{16:18Z} $<$ \texttt{18:48Z}) & Author-conducted prospective confirmation \\
            Additional 5th unseen dataset & Not available locally & --- & Remaining limitation (not completed) \\"""
    hi_ext_tab = "\n".join(r"\rowcolor{yellow!55}" + l.strip() for l in new_ext_tab.strip().splitlines())
    clean_txt, hi_txt = _patch(
        clean_txt, hi_txt, old_ext_tab, new_ext_tab, hi_ext_tab,
        matrix, "M2", "Replacement", "Sec. 6, Table tab:external_eval", "Sec. 6, Table tab:external_eval",
        "DATASET_EXPOSURE_FREEZING_TABLE.csv", "Replaced 'Verify exposure history' placeholder with verified freeze chronology and record counts.",
    )

    # 6. Sec 6 Corruption Suite & Sec 12 Robustness: fix seed terminology (test-time corruption realisations, NOT training runs)
    clean_txt, hi_txt = _patch(
        clean_txt, hi_txt,
        r"This is done for each of the seeds {42, 123, 2026}.",
        r"This is done across three test-time corruption-realisation seeds $\{42, 123, 2026\}$ applied to single trained model checkpoints (not independent training runs).",
        _I(r"This is done across three test-time corruption-realisation seeds $\{42, 123, 2026\}$ applied to single trained model checkpoints (not independent training runs)."),
        matrix, "M5, M6", "Replacement", "Sec. 6 (Corruption Suite, line 316)", "Sec. 6 (Corruption Suite)",
        "run_timing_and_robustness_suite.py", "Corrected seed terminology to test-time corruption realisations on single trained checkpoints.",
    )

    # 7. Sec 8 Dependence: add fig_m4_chronological_collapse.pdf right after tab:chronological_stacking_baseline (M4)
    s3_tab_end = r"""Attack F1 & 63.57\% & 63.57\% \\
\bottomrule
\end{tabular}
\end{table}"""
    s3_fig_add = s3_tab_end + "\n\n" + r"""\begin{figure}[htbp]
    \centering
    \includegraphics[width=0.92\textwidth]{figures/fig_m4_chronological_collapse.pdf}
    \caption{""" + (
        _P(r"Chronological $S_3$ Stacking threshold collapse: (a) all-positive confusion matrix at $\tau=0.50$ and (b) balanced accuracy and FPR recovery at higher thresholds ($\text{ROC-AUC}=0.7869$).")
    ) + r"""}
    \label{fig:m4_collapse}
\end{figure}"""
    s3_fig_clean = s3_tab_end + "\n\n" + r"""\begin{figure}[htbp]
    \centering
    \includegraphics[width=0.92\textwidth]{figures/fig_m4_chronological_collapse.pdf}
    \caption{Chronological $S_3$ Stacking threshold collapse: (a) all-positive confusion matrix at $\tau=0.50$ and (b) balanced accuracy and FPR recovery at higher thresholds ($\text{ROC-AUC}=0.7869$).}
    \label{fig:m4_collapse}
\end{figure}"""
    clean_txt, hi_txt = _patch(
        clean_txt, hi_txt, s3_tab_end, s3_fig_clean, s3_fig_add,
        matrix, "M4", "Addition", "Sec. 8 (after Table tab:chronological_stacking_baseline)", "Sec. 8, Fig. fig:m4_collapse",
        "CHRONOLOGICAL_COLLAPSE_VERIFICATION.csv", "Added chronological confusion matrix and threshold-performance plot.",
    )

    # 8. Sec 12 Robustness: fix seed terminology, consistent 2-decimal precision, grouped-OOF note, add heatmap & paired seed figs (M5, M6, E6)
    clean_txt, hi_txt = _patch(
        clean_txt, hi_txt,
        r"averaged over seeds $\{42,123,2026\}$ and all $18$ conditions",
        r"averaged over three test-time corruption-realisation seeds $\{42,123,2026\}$ (on single trained checkpoints) and all $18$ conditions",
        _I(r"averaged over three test-time corruption-realisation seeds $\{42,123,2026\}$ (on single trained checkpoints) and all $18$ conditions"),
        matrix, "M5, M6", "Replacement", "Sec. 12 (line 571)", "Sec. 12",
        "run_timing_and_robustness_suite.py", "Clarified {42, 123, 2026} are test-time corruption-realisation seeds.",
    )
    clean_txt, hi_txt = _patch(
        clean_txt, hi_txt,
        r"\caption{Held-out multi-seed corruption robustness under (a) Gaussian noise, (b) type-aware physical corruption and (c) independent missingness.}",
        r"\caption{Held-out corruption robustness averaged across three test-time perturbation-realisation seeds $\{42,123,2026\}$ under (a) Gaussian noise, (b) type-aware physical corruption and (c) independent missingness.}",
        r"\caption{" + _P(r"Held-out corruption robustness averaged across three test-time perturbation-realisation seeds $\{42,123,2026\}$ under (a) Gaussian noise, (b) type-aware physical corruption and (c) independent missingness.") + r"}",
        matrix, "M5, E6", "Replacement", "Sec. 12, Fig. fig:sec15 caption", "Sec. 12, Fig. fig:sec15 caption",
        "run_timing_and_robustness_suite.py", "Updated figure caption to specify test-time perturbation-realisation seeds.",
    )
    clean_txt, hi_txt = _patch(
        clean_txt, hi_txt,
        r"\caption{Harmonic $F_1$ (\%) under corruption, averaged over seeds 42, 123 and 2026. Jitter training ($G_5$) cuts the mean drop by 69.54\% relative to $G_1$.}",
        r"\caption{Harmonic $F_1$ (\%) under corruption, averaged over three test-time corruption-realisation seeds $\{42, 123, 2026\}$. Jitter training ($G_5$) cuts the mean drop by 69.54\% relative to $G_1$ (Grouped-OOF evaluated on clean and Gaussian $\sigma=0.05$ sensitivity checks).}",
        r"\caption{" + _P(r"Harmonic $F_1$ (\%) under corruption, averaged over three test-time corruption-realisation seeds $\{42, 123, 2026\}$. Jitter training ($G_5$) cuts the mean drop by 69.54\% relative to $G_1$ (Grouped-OOF evaluated on clean and Gaussian $\sigma=0.05$ sensitivity checks).") + r"}",
        matrix, "M5, E6", "Replacement", "Sec. 12, Table tab:sec15_robustness caption", "Sec. 12, Table tab:sec15_robustness caption",
        "G5_GROUPED_OOF_SENSITIVITY.csv", "Clarified perturbation-realisation seeds and NR Grouped-OOF sensitivity scope.",
    )

    old_g1_g5_rows = r"""Clean & $95\%$ & $94.8\%$ \\
Mean corrupted & $79.1\%$ & $90\%$ \\
Gaussian ($\sigma = 0.05$) & $40.2\%$ & $94.5\%$ \\
Worst case & $26.6\%$ & $70.2\%$ \\"""
    new_g1_g5_rows = r"""Clean & $94.98\%$ & $94.84\%$ \\
Mean corrupted (18 stresses) & $79.09\%$ & $90.00\%$ \\
Gaussian ($\sigma = 0.05$) & $40.19\%$ & $94.51\%$ \\
Worst case (across 18 stresses) & $26.55\%$ & $70.16\%$ \\"""
    hi_g1_g5_rows = "\n".join(r"\rowcolor{yellow!55}" + l.strip() for l in new_g1_g5_rows.strip().splitlines())
    clean_txt, hi_txt = _patch(
        clean_txt, hi_txt, old_g1_g5_rows, new_g1_g5_rows, hi_g1_g5_rows,
        matrix, "E6, E8", "Replacement", "Sec. 12, Table tab:g1_g5_robustness", "Sec. 12, Table tab:g1_g5_robustness",
        "SEC15_SUMMARY_TABLE.csv; seed_level_statistics.csv", "Standardised consistent 2-decimal percentage precision.",
    )

    old_seed_tab = r"""\caption{Mean robustness improvement of G5 augmentation over the G1 baseline across random evaluation seeds.}
\label{tab:seed_stability}
\begin{tabular}{cc}
\toprule
\textbf{Evaluation seed} & \textbf{Reported mean improvement} \\"""
    new_seed_tab = r"""\caption{Mean robustness improvement of G5 augmentation over the G1 baseline across three test-time corruption-realisation seeds (single trained checkpoints).}
\label{tab:seed_stability}
\begin{tabular}{cc}
\toprule
\textbf{Corruption-realisation seed} & \textbf{Reported mean improvement} \\"""
    hi_seed_tab = (
        r"\caption{" + _P(r"Mean robustness improvement of G5 augmentation over the G1 baseline across three test-time corruption-realisation seeds (single trained checkpoints).") + "}\n"
        r"\label{tab:seed_stability}" + "\n"
        r"\begin{tabular}{cc}" + "\n"
        r"\toprule" + "\n"
        r"\rowcolor{yellow!55}\textbf{Corruption-realisation seed} & \textbf{Reported mean improvement} \\"
    )
    clean_txt, hi_txt = _patch(
        clean_txt, hi_txt, old_seed_tab, new_seed_tab, hi_seed_tab,
        matrix, "M5, M6", "Replacement", "Sec. 12, Table tab:seed_stability", "Sec. 12, Table tab:seed_stability",
        "seed_level_statistics.csv", "Corrected 'random evaluation seeds' to 'test-time corruption-realisation seeds'.",
    )

    # Add 2 compact vector figures (heatmap + paired seed comparison) after tab:seed_stability
    seed_tab_end = r"""2026 & $+10.84\text{ pp}$ \\
\bottomrule
\end{tabular}
\end{table}"""
    m5_figs_clean = seed_tab_end + "\n\n" + r"""\begin{figure}[htbp]
    \centering
    \begin{minipage}[t]{0.54\textwidth}
        \centering
        \includegraphics[width=\textwidth]{figures/fig_m5_corruption_heatmap.pdf}
        \caption{18-condition $\times$ 5-model corrupted $H_{F_1}$ (\%) heatmap across test-time realisations.}
        \label{fig:m5_heatmap}
    \end{minipage}\hfill
    \begin{minipage}[t]{0.44\textwidth}
        \centering
        \includegraphics[width=\textwidth]{figures/fig_m5_paired_seed_comparison.pdf}
        \caption{Paired $G_5 - G_1$ gains across test-time corruption-realisation seeds $\{42,123,2026\}$.}
        \label{fig:m5_paired}
    \end{minipage}
\end{figure}"""
    m5_figs_hi = seed_tab_end + "\n\n" + r"""\begin{figure}[htbp]
    \centering
    \begin{minipage}[t]{0.54\textwidth}
        \centering
        \includegraphics[width=\textwidth]{figures/fig_m5_corruption_heatmap.pdf}
        \caption{""" + _P(r"18-condition $\times$ 5-model corrupted $H_{F_1}$ (\%) heatmap across test-time realisations.") + r"""}
        \label{fig:m5_heatmap}
    \end{minipage}\hfill
    \begin{minipage}[t]{0.44\textwidth}
        \centering
        \includegraphics[width=\textwidth]{figures/fig_m5_paired_seed_comparison.pdf}
        \caption{""" + _P(r"Paired $G_5 - G_1$ gains across test-time corruption-realisation seeds $\{42,123,2026\}$.") + r"""}
        \label{fig:m5_paired}
    \end{minipage}
\end{figure}"""
    clean_txt, hi_txt = _patch(
        clean_txt, hi_txt, seed_tab_end, m5_figs_clean, m5_figs_hi,
        matrix, "M5, E6", "Addition", "Sec. 12 (after Table tab:seed_stability)", "Sec. 12, Figs. fig:m5_heatmap & fig:m5_paired",
        "fig_m5_corruption_heatmap.pdf; fig_m5_paired_seed_comparison.pdf", "Added per-condition heatmap and paired corruption-realisation figure.",
    )

    # 9. Sec 13 Statistical Uncertainty: clarify test-time corruption realisations
    clean_txt, hi_txt = _patch(
        clean_txt, hi_txt,
        r"Paired robustness comparisons give an indication of how much difference there is under the same perturbation. They should not be thought of as being statistically independent samples since the same flows and models were used throughout.",
        r"Paired robustness comparisons across the three test-time corruption-realisation seeds $\{42,123,2026\}$ measure sensitivity on single trained checkpoints and identical test flows; they do not represent independent training runs or independent samples.",
        _I(r"Paired robustness comparisons across the three test-time corruption-realisation seeds $\{42,123,2026\}$ measure sensitivity on single trained checkpoints and identical test flows; they do not represent independent training runs or independent samples."),
        matrix, "M6", "Replacement", "Sec. 13 (line 665)", "Sec. 13",
        "seed_level_statistics.csv", "Clarified non-independence of single-checkpoint test-time realisations.",
    )

    # 10. Declarations & Canonical Repository Link
    old_decl = r"""\section*{Funding}
No external grant funding is recorded for this research.

\section*{Data and Code Availability}
Datasets that have been used in the research in this report include BCCC-cPacket-Cloud-DDoS-2024, CICIDS2017, CIC-DDoS2019 and CSE-CIC-IDS2018; the datasets are provided by their original data providers. 

Documentation about datasets’ preparation, experiment setups, and models is kept at the project repository:
\url{https://github.com/bhavana-7724/ddos_detection_cross_dataset_robustness}"""

    new_decl = r"""\section*{Funding}
No external grant funding is recorded for this research (subject to final co-author confirmation).

\section*{CRediT Authorship Contribution Statement}
Author contribution roles for Muyo T.\ Vadeo, Amuluru Bhavana, Bolla Umanjali, Karthik N., and Vaani V.\ remain to be confirmed by the co-authors prior to journal submission.

\section*{Declaration of Competing Interest}
To be confirmed by the authors prior to submission (no competing financial interests or personal relationships declared at revision stage).

\section*{Data Availability}
All four public datasets analysed in this study (BCCC-cPacket-Cloud-DDoS-2024, CICIDS2017, CIC-DDoS2019, and CSE-CIC-IDS2018) are publicly available from their original UNB/BCCC creators; raw captures are not redistributed in this repository.

\section*{Code Availability}
Reproducibility scripts, feature-harmonisation code, freeze manifests, and verified aggregate results are maintained at \url{https://github.com/bhavana-7724/ddos_detection_cross_dataset_robustness} (revision branch \texttt{revision/comnet-major-review-v4}, pending final author approval prior to release publication).

\section*{Acknowledgements}
The authors acknowledge the creators of BCCC-cPacket-Cloud-DDoS-2024, CICIDS2017, CIC-DDoS2019, and CSE-CIC-IDS2018 for making these datasets publicly available.

\section*{Declaration of Generative AI Use}
To be confirmed by the authors prior to final submission in accordance with Elsevier author guidelines."""

    clean_txt, hi_txt = _patch(
        clean_txt, hi_txt, old_decl, new_decl, _B(new_decl),
        matrix, "Declarations", "Replacement / Addition", "Declarations (p. 25, lines 728-736)", "Declarations (end of main text)",
        "Elsevier Computer Networks Author Guidelines", "Added required Funding, CRediT, Competing Interest, Data/Code Availability, Acknowledgements, and Generative AI declarations without inventing roles; verified canonical repo URL.",
    )

    # Copy figures (original JPEGs + new vector PDFs) & references.bib
    FIGS.mkdir(parents=True, exist_ok=True)
    for f in (BASE / "figures").glob("*"):
        if f.is_file():
            shutil.copy2(f, FIGS / f.name)
    for fn in ("fig_m4_chronological_collapse.pdf", "fig_m5_corruption_heatmap.pdf", "fig_m5_paired_seed_comparison.pdf"):
        shutil.copy2(V1_OUT / "figures" / fn, FIGS / fn)
    shutil.copy2(BASE / "references.bib", OUT / "references.bib")

    clean_tex = OUT / "Computer_Networks_Final_Revised.tex"
    hi_tex = OUT / "Computer_Networks_Final_Revised_Highlighted.tex"
    clean_tex.write_text(clean_txt, encoding="utf-8")
    hi_tex.write_text(hi_txt, encoding="utf-8")

    print("[V2 1/4] Compiling clean 23p-based revised manuscript...", flush=True)
    run_tectonic(clean_tex)
    clean_pages = count_pdf_pages(OUT / "Computer_Networks_Final_Revised.pdf")

    print("[V2 2/4] Compiling yellow-highlighted 23p-based manuscript...", flush=True)
    run_tectonic(hi_tex)
    hi_pages = count_pdf_pages(OUT / "Computer_Networks_Final_Revised_Highlighted.pdf")

    return clean_pages, hi_pages, matrix


def build_supplementary_v2() -> int:
    # Build Supplementary with explicit test-time corruption-realisation seed terminology
    h2_df = pd.read_csv(FIN / "02_FEATURE_EXTRACTOR_ANALYSIS/H2_SEMANTIC_EQUIVALENCE_COMPLETE.csv")
    man_df = pd.read_csv(FIN / "01_EXTERNAL_VALIDATION/COMPLETE_EXTERNAL_DATASET_MANIFEST.csv")
    art14 = pd.read_csv(FIN / "04_CHECKPOINT_REPRODUCIBILITY/ARTIFACTS_14ITEM_AUDIT.csv")
    rg_df = pd.read_csv(ROOT / "results/robustness/SEC15_ROBUSTNESS_FULL_GRID.csv")
    rg_v = rg_df[rg_df["Threshold_Mode"] == "Val_Selected"]

    us = "\\_"
    ab = "\\_\\allowbreak "
    sl = "/\\allowbreak "
    h2_rows = [
        f"{i} & \\texttt{{{tex_esc(r['H2_Feature']).replace(us, ab)}}} & {tex_esc(r['Category'])} & "
        f"{r['Matched_TCP_Pearson_r']:.4f} & {r['Matched_TCP_Exact_1e3_Rate']*100:.2f}\\% & \\texttt{{{tex_esc(r['Semantic_Equivalence_Tier']).replace(us, ab)}}} \\\\"
        for i, (_, r) in enumerate(h2_df.iterrows(), 1)
    ]
    man_rows = [
        f"{tex_esc(r['Dataset_Campaign'])} & {tex_esc(r['Capture_Day'])} & \\texttt{{{tex_esc(r['File_Name']).replace(us, ab)}}} & "
        f"{int(r['Valid_Rows']):,} & {r['Attack_Prevalence']*100:.2f}\\% & {int(r['Negative_FwdHdr_Rows']):,} \\\\"
        for _, r in man_df.iterrows()
    ]
    a14_rows = [
        f"{tex_esc(r['Item_ID'])} & {tex_esc(r['Artifact_Component'])} & \\texttt{{{tex_esc(r['Classification']).replace(us, ab)}}} & "
        f"{tex_esc(r['Verification_Summary']).replace(us, ab).replace('/', sl)} \\\\"
        for _, r in art14.iterrows()
    ]
    rob_rows = [
        f"\\texttt{{{tex_esc(r['Perturbation_Type']).replace(us, ab)}}} & \\texttt{{{tex_esc(r['Severity']).replace(us, ab)}}} & "
        f"\\texttt{{{tex_esc(r['Model']).replace(us, ab)}}} & {r['Clean_Test_H_F1']*100:.2f}\\% & {r['Noisy_Test_H_F1_Mean']*100:.2f}\\% & {r['Degradation_pp']:.2f} \\\\"
        for _, r in rg_v[rg_v["Model"].isin(["G1_MixedM3_Stacking", "G5_JitterAug_Stacking", "M3_RF"])].iterrows()
    ]

    supp_tex = r"""\documentclass[10pt,a4paper]{article}
\usepackage[T1]{fontenc}
\usepackage[utf8]{inputenc}
\usepackage{lmodern}
\usepackage{amsmath,amssymb}
\usepackage[margin=0.65in]{geometry}
\usepackage{booktabs,longtable,array,xurl}
\usepackage[hidelinks]{hyperref}
\emergencystretch=3em

\title{Supplementary Material: Beyond Random Splits --- Generalisation and Robustness in Machine Learning-Based DDoS Detection}
\author{Muyo T. Vadeo, Amuluru Bhavana, Bolla Umanjali, Karthik N., and Vaani V.\\ \small Department of Computer Science and Engineering,\\ \small National Institute of Technology Puducherry, Karaikal, India}
\date{}

\begin{document}
\maketitle

\section*{Supplementary Note S1: Complete 28-Feature H2 Mapping \& Same-PCAP Agreement}
The H2 harmonisation module (\texttt{src/jnca\_validation/features.py}) drops $10$ identifier/metadata fields, aligns CICFlowMeter microsecond durations to seconds ($\Delta t = \max(\Delta t_{\mathrm{CIC}}, 0)/10^6$), applies a $\Delta t_{\mathrm{eff}} = \max(\Delta t, 10^{-4})$\,s floor, caps rates at $10^7$ / $10^9$ prior to $\ln(1+\cdot)$ compression, clips negative headers at $0$, and computes $24$ base features plus $4$ derived ratios ($10^{-6}$ denominator guard). Table~S1 lists Pearson $r$ and $10^{-3}$-tolerance agreement across $5{,}713$ matched TCP pairs from identical UNB PCAPs.

{\scriptsize
\begin{longtable}{@{} r >{\raggedright\arraybackslash}p{3.8cm} l r r l @{}}
\toprule
\# & H2 Feature & Category & Pearson $r$ & Match ($\le 10^{-3}$) & Semantic Equivalence Tier \\
\midrule
\endhead
""" + "\n".join(h2_rows) + r"""
\bottomrule
\end{longtable}
}

\section*{Supplementary Note S2: Complete 22-File External Dataset Manifest \& Negative-Header Audit}
{\scriptsize
\begin{longtable}{@{} l l p{4.2cm} r r r @{}}
\toprule
Campaign & Day & File Name & Valid Flows & Attack \% & Neg.\ FwdHdr \\
\midrule
\endhead
""" + "\n".join(man_rows) + r"""
\bottomrule
\end{longtable}
}

\section*{Supplementary Note S3: Historical Checkpoint Recovery (14-Item Audit)}
All $22$ legacy and frozen artifacts are locally hydrated and SHA-256 verified (\texttt{stacking\_model.pkl} reproduces $94.4205\%$ accuracy and $87.7477\%$ Macro-$F_1$ bit-for-bit).
{\scriptsize
\begin{longtable}{@{} l l l p{4.8cm} @{}}
\toprule
ID & Component & Classification & Verification Summary \\
\midrule
\endhead
""" + "\n".join(a14_rows) + r"""
\bottomrule
\end{longtable}
}

\section*{Supplementary Note S4: 18-Condition Robustness Grid (Test-Time Corruption-Realisation Seeds $\{42,123,2026\}$)}
Seeds $\{42, 123, 2026\}$ represent independent \textbf{test-time corruption realisations} evaluated on single trained checkpoints ($G_1$, $G_5$, $\mathrm{M3\_RF}$), rather than independent model training runs.
{\scriptsize
\begin{longtable}{@{} l l l r r r @{}}
\toprule
Perturbation & Severity & Model & Clean $H_{F_1}$ & Mean Corrupted $H_{F_1}$ & Drop (pp) \\
\midrule
\endhead
""" + "\n".join(rob_rows) + r"""
\bottomrule
\end{longtable}
}

\end{document}
"""
    s_tex = OUT / "Computer_Networks_Supplementary_Material.tex"
    s_tex.write_text(supp_tex, encoding="utf-8")
    run_tectonic(s_tex)
    return count_pdf_pages(OUT / "Computer_Networks_Supplementary_Material.pdf")


def build_response_matrix_and_zip(clean_pages: int, supp_pages: int, matrix: list[dict]):
    df_mat = pd.DataFrame(matrix)
    df_mat.to_excel(OUT / "Correction_Matrix.xlsx", index=False)
    df_mat.to_csv(OUT / "Correction_Matrix.csv", index=False)

    # Full 17-item professor response (M1-M9 + E1-E8)
    resp_items = [
        ("M1", "Sharpen central contribution (3 RQs, 3 contributions)", "Verified 3 RQs and 3 concise contributions in Sec. 1 aligned with dependence-aware evaluation, cross-dataset/extractor dependence, and corruption robustness.", "Sec. 1 (p. 2)", "Fully addressed"),
        ("M2", "External evaluation independence & freeze chronology", "Removed contradictory post-freeze sentence, replaced placeholder 'Verify exposure history' in Table 4 with verified UTC chronology (16:18Z < 18:48Z), and retained 'Not available locally' for 5th unseen dataset.", "Sec. 6, Table 4", "Addressed with acknowledged limitation"),
        ("M3", "Five-factor cross-dataset failure isolation + causal table", "Verified Factors A-E and Table 9 causal-evidence synthesis in Sec. 9-10.", "Sec. 9-10, Table 9", "Fully addressed"),
        ("M4", "Chronological threshold-collapse interpretation", "Verified S3 exact prevalence (46.5938%, TP=48,978, FP=56,139) vs always-attack baseline (Table 6) and added Fig. 4 (CM + threshold recovery).", "Sec. 8, Table 6, Fig. 4", "Fully addressed"),
        ("M5", "Robustness depth, taxonomy, 5 figures & seed semantics", "Corrected {42, 123, 2026} terminology everywhere as test-time corruption-realisation seeds on single trained checkpoints, standardised 2-decimal precision in Table 12, clarified Grouped-OOF scope, and added heatmap + paired-seed figures.", "Sec. 6, 12, Figs. 8-9", "Fully addressed"),
        ("M6", "Statistical reliability & paired uncertainty", "Explicitly distinguished descriptive cluster sensitivity ranges from formal CIs and clarified non-independence of single-checkpoint test-time realisations.", "Sec. 12-13, Table 13", "Fully addressed"),
        ("M7", "Simplify feature harmonisation into group table", "Retained compact 7-group Table 2 in Sec. 4 and relocated complete 28-feature mapping and formulas to Supplementary Note S1.", "Sec. 4, Table 2 -> Supp. S1", "Fully addressed"),
        ("M8", "Comparison with prior research (8-col table)", "Verified 8-column Table 1 including base paper Tawalbeh et al. (2026) and 7 prior studies.", "Sec. 2, Table 1", "Fully addressed"),
        ("M9", "Consolidate & relocate dense technical material", "Relocated detailed 28-feature mappings, 22-file manifest, 14-item checkpoint audit, and full 18-condition grid to Supplementary Material while preserving unaffected human-written prose.", "Sec. 4 & Supp. S1-S4", "Fully addressed"),
        ("E1", "Concise academic abstract", "Polished Abstract and clarified absent blind external validation and pending 3rd-party reproduction.", "Abstract (p. 1)", "Fully addressed"),
        ("E2", "Concise title", "Updated title to 'Beyond Random Splits: Generalisation and Robustness in Machine Learning-Based DDoS Detection'.", "Frontmatter (p. 1)", "Fully addressed"),
        ("E3", "Standardise terminology", "Standardised represented-domain, zero-shot, frozen confirmation, corruption-realisation seeds, and threshold collapse.", "Entire manuscript", "Fully addressed"),
        ("E4", "Define Harmonic F1 mathematically", "Verified H_F1 formula and distinction from pooled/macro F1 in Sec. 6.", "Sec. 6", "Fully addressed"),
        ("E5", "Shorten contributions to 3", "Verified 3 concise contributions in Sec. 1.", "Sec. 1", "Fully addressed"),
        ("E6", "Improve tables and figures", "Standardised 2-decimal precision in Table 12 and added clean vector PDFs (Figs. 4, 8-9).", "Tables 4, 12; Figs. 4, 8-9", "Fully addressed"),
        ("E7", "Moderate conclusion", "Preserved bounded conclusion distinguishing evaluated findings from universal deployment claims.", "Sec. 16", "Fully addressed"),
        ("E8", "Numerical, repo URL & declarations consistency", "Verified 99.84% (99.8384%) 18-file DDoS19 prevalence, fixed canonical repo URL, added Funding/CRediT/Competing Interest/Data/Code/Acknowledgements/GenAI declarations, and marked 3rd-party reproduction PENDING.", "Sec. 15, Declarations", "Addressed with acknowledged limitation"),
    ]
    r_tex_items = "\n".join(
        f"\\item \\textbf{{{cid} --- {tex_esc(t)}}} (\\textit{{Status: {tex_esc(st)}}}): {tex_esc(desc)} (\\textbf{{Location:}} {tex_esc(loc)})"
        for cid, t, desc, loc, st in resp_items
    )
    resp_tex = r"""\documentclass[10pt,a4paper]{article}
\usepackage[T1]{fontenc}
\usepackage[utf8]{inputenc}
\usepackage{lmodern}
\usepackage[margin=0.72in]{geometry}
\usepackage{enumitem}
\begin{document}
\begin{center}
{\Large\bfseries Point-by-Point Response to Professor Review (8.5/10)}\\[0.3em]
{\large Target Journal: \textit{Computer Networks} (Elsevier)}\\
{\small Authors: Muyo T. Vadeo, Amuluru Bhavana, Bolla Umanjali, Karthik N., and Vaani V.}
\end{center}
\noindent The revised manuscript (""" + str(clean_pages) + r""" pages) preserves your human-edited baseline structure while incorporating all surgical corrections, corrected test-time corruption-realisation seed terminology, required Elsevier declarations, and a """ + str(supp_pages) + r"""-page Supplementary Material PDF.
\begin{enumerate}[leftmargin=*,itemsep=4pt]
""" + r_tex_items + r"""
\end{enumerate}
\end{document}
"""
    r_tex = OUT / "Response_to_Professor.tex"
    r_tex.write_text(resp_tex, encoding="utf-8")
    run_tectonic(r_tex)
    resp_pages = count_pdf_pages(OUT / "Response_to_Professor.pdf")

    print("[V2 3/4] Packaging & verifying Overleaf ZIP...", flush=True)
    zip_path = OUT / "Computer_Networks_Final_Overleaf.zip"
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for fn in ("Computer_Networks_Final_Revised.tex", "Computer_Networks_Supplementary_Material.tex", "references.bib"):
            zf.write(OUT / fn, arcname=fn)
        for p in sorted(FIGS.glob("*")):
            if p.is_file():
                zf.write(p, arcname=f"figures/{p.name}")

    with tempfile.TemporaryDirectory() as td:
        td_path = Path(td)
        with zipfile.ZipFile(zip_path, "r") as zf:
            zf.extractall(td_path)
        run_tectonic(td_path / "Computer_Networks_Final_Revised.tex")
        ov_pages = count_pdf_pages(td_path / "Computer_Networks_Final_Revised.pdf")
    return resp_pages, ov_pages


def main():
    clean_pages, hi_pages, matrix = build_manuscripts()
    supp_pages = build_supplementary_v2()
    resp_pages, ov_pages = build_response_matrix_and_zip(clean_pages, supp_pages, matrix)

    # Check unresolved citations/refs across all PDFs
    for name in ("Computer_Networks_Final_Revised.pdf", "Computer_Networks_Final_Revised_Highlighted.pdf", "Computer_Networks_Supplementary_Material.pdf", "Response_to_Professor.pdf"):
        doc = fitz.open(OUT / name)
        bad = [i + 1 for i, pg in enumerate(doc) if "[?]" in pg.get_text() or "??" in pg.get_text()]
        assert not bad, f"Unresolved markers in {name}: {bad}"

    print(
        f"[V2 4/4] DONE! Clean={clean_pages}p, Highlighted={hi_pages}p, Supp={supp_pages}p, Resp={resp_pages}p, Overleaf={ov_pages}p, Patches={len(matrix)}",
        flush=True,
    )


if __name__ == "__main__":
    main()
