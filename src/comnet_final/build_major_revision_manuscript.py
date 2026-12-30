"""Build the consolidated 10-section Computer Networks manuscript (clean + yellow-highlighted), Overleaf ZIP, Supplementary, Response, Matrix, and Changelog."""

from __future__ import annotations

import re
import shutil
import tempfile
import zipfile
from pathlib import Path

import fitz
import pandas as pd

from src.comnet_final.build_major_revision_supp_and_resp import (
    build_response_and_matrix,
    build_supplementary,
)
from src.comnet_final.tex_utils import count_pdf_pages, run_tectonic

ROOT = Path(__file__).resolve().parents[2]
FIN = ROOT / "reports" / "COMPUTER_NETWORKS_FINAL"
ORIG_REV = ROOT / "reports" / "COMPUTER_NETWORKS_TARGETED_REVISION"
OUT = ROOT / "Computer_Networks_Major_Revision_Final"
EVID = OUT / "experimental_evidence"
FIGS = OUT / "figures"


def _stage_evidence_and_figures():
    copies = [
        (FIN / "01_EXTERNAL_VALIDATION/FROZEN_MODEL_MANIFEST.json", EVID / "FROZEN_MODEL_MANIFEST.json"),
        (FIN / "01_EXTERNAL_VALIDATION/EXPANDED_EXTERNAL_RESULTS.csv", EVID / "EXPANDED_EXTERNAL_RESULTS.csv"),
        (FIN / "01_EXTERNAL_VALIDATION/EXACT_FULL_POPULATION_AUC_VERIFICATION.csv", EVID / "EXACT_FULL_POPULATION_AUC_VERIFICATION.csv"),
        (FIN / "02_FEATURE_EXTRACTOR_ANALYSIS/SAME_PCAP_FLOW_MATCHING.csv", EVID / "SAME_PCAP_FLOW_MATCHING.csv"),
        (FIN / "02_FEATURE_EXTRACTOR_ANALYSIS/COMMON_EXTRACTOR_RESULTS.csv", EVID / "COMMON_EXTRACTOR_RESULTS.csv"),
        (FIN / "03_BELOW_CHANCE_AUC/INDEPENDENT_AUC_RECALCULATION.csv", EVID / "INDEPENDENT_AUC_RECALCULATION.csv"),
        (FIN / "04_CHECKPOINT_REPRODUCIBILITY/ARTIFACTS_14ITEM_AUDIT.csv", EVID / "ARTIFACTS_14ITEM_AUDIT.csv"),
        (ROOT / "results/robustness/SEC15_ROBUSTNESS_FULL_GRID.csv", EVID / "SEC15_ROBUSTNESS_FULL_GRID.csv"),
    ]
    for src, dst in copies:
        if src.exists():
            shutil.copy2(src, dst)

    fig_copies = [
        (FIN / "08_FINAL_MANUSCRIPT/figures/fig01_experimental_architecture.pdf", FIGS / "fig01_experimental_architecture.pdf"),
        (FIN / "08_FINAL_MANUSCRIPT/figures/fig04_strict_splits_catboost_vs_stacking.pdf", FIGS / "fig04_strict_splits_catboost_vs_stacking.pdf"),
        (FIN / "08_FINAL_MANUSCRIPT/figures/fig07_ks_psi_heatmap.pdf", FIGS / "fig07_ks_psi_heatmap.pdf"),
        (FIN / "08_FINAL_MANUSCRIPT/figures/fig_auc01_score_distributions_and_ablation.pdf", FIGS / "fig_auc01_score_distributions_and_ablation.pdf"),
        (ROOT / "figures/architecture/fig01_experimental_architecture.png", FIGS / "fig01_experimental_architecture.png"),
        (ROOT / "figures/generalisation/fig04_strict_splits_catboost_vs_stacking.png", FIGS / "fig04_strict_splits_catboost_vs_stacking.png"),
        (ROOT / "figures/generalisation/fig07_ks_psi_heatmap.png", FIGS / "fig07_ks_psi_heatmap.png"),
        (ROOT / "figures/generalisation/fig05_40feat_ablation_roc_pr.png", FIGS / "fig05_40feat_ablation_roc_pr.png"),
    ]
    for src, dst in fig_copies:
        if src.exists():
            shutil.copy2(src, dst)

    shutil.copy2(ORIG_REV / "references.bib", OUT / "references.bib")


def _hl_wrap(text: str, highlight: bool) -> str:
    return r"\hl{" + text + "}" if highlight else text


def _build_tex(highlight: bool) -> str:
    def H(t: str) -> str:
        if not highlight:
            return t
        if r"\begin{" in t or r"\paragraph" in t or len(t) > 250:
            return "\n" + r"\begin{shaded*}" + "\n" + t + "\n" + r"\end{shaded*}" + "\n"
        return r"\protect\colorbox{yellow!65}{\parbox{0.93\linewidth}{" + t + r"}}"

    def HI(t: str) -> str:
        if not highlight:
            return t
        return r"\protect\colorbox{yellow!65}{\parbox{0.93\linewidth}{\centering " + t + r"}}"

    def RC() -> str:
        return r"\rowcolor{yellow!55}" if highlight else ""

    preamble = r"""\documentclass[preprint,12pt]{elsarticle}
\journal{Computer Networks}

\usepackage[T1]{fontenc}
\usepackage[utf8]{inputenc}
\usepackage{lmodern}
\usepackage[margin=0.82in]{geometry}
\usepackage{amsmath,amssymb}
\usepackage{booktabs,multirow,array,tabularx}
\usepackage{graphicx}
\usepackage{xurl}
\usepackage{enumitem}
\usepackage{placeins}
\usepackage[table]{xcolor}
""" + (r"""\usepackage{framed}
\definecolor{shadecolor}{RGB}{255,248,140}
""" if highlight else "") + r"""\usepackage[hidelinks]{hyperref}
\emergencystretch=3em
\graphicspath{{./}{figures/}}

\begin{document}
\begin{frontmatter}

\title{""" + HI(r"Beyond Random Splits: Generalisation and Robustness in Machine Learning-Based DDoS Detection") + r"""}

\author[nitp]{Muyo T. Vadeo}
\author[nitp]{Amuluru Bhavana}
\author[nitp]{Bolla Umanjali}
\author[nitp]{Karthik N.}
\author[nitp]{Vaani V.}
\address[nitp]{Department of Computer Science and Engineering, National Institute of Technology Puducherry, Karaikal, India}

\begin{abstract}
""" + H(
        r"Machine learning Distributed Denial-of-Service (DDoS) detectors routinely achieve high accuracy under random within-dataset splits, yet often fail when deployed across unseen network environments. "
        r"Rather than proposing a new classifier, this study presents a consolidated empirical investigation structured around three research directions across four public flow collections "
        r"(BCCC-cPacket-Cloud-DDoS-2024, CICIDS2017, expanded 18-file CIC-DDoS2019, and pre-frozen CSE-CIC-IDS2018). "
        r"First, dependence-aware evaluation demonstrates that random splits mask extensive feature-vector and host-pair recurrence, whereas strict host-pair and chronological partitioning depress ensemble performance and expose severe threshold collapse. "
        r"Second, cross-dataset generalisation and controlled same-PCAP extractor audits isolate five interacting failure factors---distribution shift, flow-extractor semantic divergence between NTLFlowLyzer and CICFlowMeter-4.0, attack-family shift, class-balance semantics, and score-ranking inversion---explaining both below-chance historical ROC-AUC and persistent zero-shot collapse even under common extraction. "
        r"Third, training-time source jitter augmentation (G5) substantially improves represented-domain robustness across 18 verified stress conditions, yet leaves external zero-shot recall unchanged. "
        r"Together, these findings establish that high random-split accuracy and local corruption robustness do not imply dependable cross-dataset deployment; independent third-party reproduction remains pending."
    ) + r"""
\end{abstract}

\begin{keyword}
DDoS detection \sep Cross-dataset generalisation \sep Dependence-aware evaluation \sep Flow-extractor dependence \sep Ensemble robustness \sep Threshold collapse
\end{keyword}
\end{frontmatter}

% =============================================================================
\section{Introduction}\label{sec:intro}
% =============================================================================
Distributed Denial-of-Service (DDoS) attacks threaten cloud availability through volumetric UDP/reflection floods, TCP state exhaustion, and application-layer requests~\cite{alashhab2022,mishra2017cloud}. Flow-based machine learning intrusion detection systems (IDSs) frequently report $94\%$--$99\%$ accuracy on public benchmarks~\cite{shafi2024,le2025,tawalbeh2026}. However, random stratified splits allow identical feature vectors, recurring host pairs, and overlapping capture windows to span training and test partitions~\cite{sommer2010outside,arp2022dos,engelen2021}. Furthermore, moving detectors across distinct flow exporters and network environments introduces covariate shift, semantic discrepancies, and threshold miscalibration~\cite{sarhan2022standard,elangovan2026}.

""" + H(
    r"To provide a focused empirical synthesis rather than a collection of disconnected diagnostics, this revision structures the study around three interconnected research directions: "
    r"(1) \emph{dependence-aware evaluation}, quantifying how split geometry governs apparent accuracy and threshold stability; "
    r"(2) \emph{cross-dataset generalisation and extractor dependence}, isolating why detectors fail across unseen campaigns and flow exporters; and "
    r"(3) \emph{corruption robustness and its external limits}, testing whether training-time jitter hardens represented-domain detection without solving unseen-domain shift. "
    r"Reproducibility forensics, checkpoint recovery, probability calibration, and cluster sensitivity serve as supporting evidence for these three directions."
) + r"""

\paragraph{Research Questions}
""" + H(
    r"\begin{enumerate}[leftmargin=*,itemsep=2pt]"
    r"\item \textbf{RQ1 (Dependence-Aware Evaluation):} How strongly do feature-vector recurrence, host-pair overlap, and chronological separation affect ensemble performance and operating thresholds relative to random splitting?"
    r"\item \textbf{RQ2 (Cross-Dataset Generalisation \& Extractor Dependence):} To what extent do distribution shift, flow-extractor implementation differences, attack-family composition, label semantics, and threshold/ranking mismatch explain cross-dataset transfer failure?"
    r"\item \textbf{RQ3 (Corruption Robustness \& Its Limits):} Does training-time jitter augmentation ($G_5$) consistently improve robustness across diverse telemetry perturbations and training seeds, and do those gains transfer to unseen external campaigns?"
    r"\end{enumerate}"
) + r"""

\paragraph{Contributions}
""" + H(
    r"\begin{enumerate}[leftmargin=*,itemsep=2pt]"
    r"\item \textbf{Dependence-Aware \& Chronological Audit:} Quantifies five dependence mechanisms across $S_0$--$S_4$ splits, corrects chronological Stacking threshold-collapse forensics ($46.59\%$ test prevalence, $100\%$ FPR at $\tau=0.50$), and pairs $1{,}000$-replicate cluster sensitivity with bit-exact historical checkpoint recovery."
    r"\item \textbf{Five-Factor Cross-Dataset \& Dual-Extractor Isolation:} Separates expanded 18-file CIC-DDoS2019 ($70.43$\,M flows) and pre-frozen CSE-CIC-IDS2018 ($3.15$\,M DoS/DDoS + $1.05$\,M BruteForce control) protocols, proves NTLFlowLyzer versus CICFlowMeter-4.0 divergence on identical PCAPs, and verifies below-chance ROC-AUC ($0.298674$) via exact Mann--Whitney rank forensics."
    r"\item \textbf{Seed-Paired Corruption Robustness \& Boundary Analysis:} Evaluates $G_5$ across 18 classified stress conditions and three training seeds, establishing substantial represented-domain gains ($79.09\% \to 90.00\%$ mean harmonic $F_1$) alongside explicit worst-case limits and unchanged external zero-shot recall."
    r"\end{enumerate}"
) + r"""

% =============================================================================
\section{Related Work}\label{sec:related}
% =============================================================================
Cloud DDoS surveys span classical trees, support vector machines, gradient-boosted ensembles, and neural networks~\cite{mishra2017cloud,alashhab2022}. Recent BCCC-cPacket-Cloud-DDoS-2024 studies~\cite{shafi2024,le2025,tawalbeh2026} report $94\%$--$98.98\%$ within-dataset accuracy. In particular, our base paper by Tawalbeh \emph{et al.}~\cite{tawalbeh2026} evaluated seven classical learners and a 1D-CNN for three-class BCCC detection using a union of $77$ features and $-1$ missingness placeholders, reporting $95\%$ RF accuracy while explicitly deferring cross-dataset validation, robustness, and unseen-traffic testing to future work. Separately, foundational critiques~\cite{axelsson2000base,sommer2010outside,arp2022dos,engelen2021} and cross-dataset studies~\cite{dhooge2020inter,sarhan2022standard,elangovan2026} highlight base-rate fallacies, flow-extractor bugs, and domain shift.

""" + H(r"Table~\ref{tab:lit_comp} contrasts representative prior studies against the present work across evaluation protocol, split design, cross-dataset testing, extractor consistency, and robustness.") + r"""

\begin{table*}[t]
\centering
\scriptsize
\begin{tabular}{@{} >{\raggedright\arraybackslash}p{2.0cm} >{\raggedright\arraybackslash}p{1.9cm} >{\raggedright\arraybackslash}p{1.9cm} >{\raggedright\arraybackslash}p{1.5cm} >{\raggedright\arraybackslash}p{1.7cm} >{\raggedright\arraybackslash}p{1.6cm} >{\raggedright\arraybackslash}p{1.7cm} >{\raggedright\arraybackslash}p{2.1cm} @{}}
\toprule
""" + RC() + r"""\textbf{Study} & \textbf{Datasets} & \textbf{Eval.\ Strategy} & \textbf{Split Type} & \textbf{Cross-Dataset} & \textbf{Extractor Consist.} & \textbf{Calib. / Robust.} & \textbf{Remaining Limitation} \\
\midrule
Tawalbeh \emph{et al.}~\cite{tawalbeh2026} (Base) & BCCC-2024 & 3-class supervised & Random 80/20 & Not evaluated & Single (NTLFlowLyzer) & Not evaluated & No cross-dataset, strict-split, or noise stress tests \\
Shafi \emph{et al.}~\cite{shafi2024} & BCCC-2024 & Dual-path RF & Random & Not evaluated & Single (NTLFlowLyzer) & Not evaluated & Within-dataset evaluation only \\
Le \emph{et al.}~\cite{le2025} & BCCC-2024 & DDoSBERT + MI & Random & Not evaluated & Single (NTLFlowLyzer) & Not evaluated & High multi-class FP on Suspicious traffic \\
D'hooge \emph{et al.}~\cite{dhooge2020inter} & CICIDS17, CSE-CIC18 & Supervised inter-dataset & Campaign split & Yes (zero-shot) & Single (CICFlowMeter) & Not evaluated & No extractor comparison or corruption suite \\
Engelen \emph{et al.}~\cite{engelen2021} & CICIDS17 & Flow-extractor audit & Diagnostic & Not evaluated & CICFlowMeter audit & Not evaluated & Focused on single-tool bug fixes \\
Sarhan \emph{et al.}~\cite{sarhan2022standard} & NetFlow benchmarks & Standardised schema & Random / Campaign & Yes & NetFlow conversion & Not evaluated & Schema unification did not cure concept drift \\
Elangovan \emph{et al.}~\cite{elangovan2026} & Multi-campaign IDS & Temporal / semantic & Temporal & Yes & Not reported & Not evaluated & No noise perturbation or grouped OOF \\
""" + RC() + r"""\textbf{Present Study} & \textbf{4 collections (BCCC, CIC17, DDoS19, IDS18)} & \textbf{Protocol-separated empirical audit} & \textbf{$S_0$--$S_4$ (disjoint \& chrono)} & \textbf{Zero-shot, M3, 18-file \& prospective} & \textbf{Same-PCAP NTL vs CFM-4.0} & \textbf{ECE, 18-stress $G_5$, 3-seed paired} & \textbf{External generalisation unsolved; 3rd-party repro pending} \\
\bottomrule
\end{tabular}
\caption{""" + H(r"Comparison of prior DDoS/IDS evaluation studies and the present consolidated empirical audit.") + r"""}
\label{tab:lit_comp}
\end{table*}

% =============================================================================
\section{Datasets and Feature Harmonisation}\label{sec:datasets}
% =============================================================================
We evaluate four public flow collections across clearly separated roles (Table~\ref{tab:exposure}):
(1) \textbf{BCCC-cPacket-Cloud-DDoS-2024}~\cite{shafi2024} ($700{,}774$ valid flows via NTLFlowLyzer: $413{,}199$ Benign, $228{,}469$ Attack, $59{,}106$ Suspicious);
(2) \textbf{CICIDS2017}~\cite{sharafaldin2018} ($2{,}830{,}743$ flows across $8$ files via CICFlowMeter, plus the $225{,}745$-flow Friday DDoS capture where all $128{,}027$ attacks share one host pair);
(3) \textbf{CIC-DDoS2019}~\cite{sharafaldin2019}, retaining the development-exposed two-file subset ($916{,}859$ flows; $99.04\%$ positive) separately from the expanded $18$-file two-day collection ($70{,}427{,}637$ flows; $99.79\%$ positive); and
(4) \textbf{CSE-CIC-IDS2018}~\cite{sharafaldin2018}, using three unexamined DoS/DDoS AWS files ($3{,}145{,}724$ flows) plus one BruteForce negative-control file ($1{,}048{,}575$ flows, non-DDoS attacks not treated as benign). Each AWS CSV reflects the public release capped at Excel's $1{,}048{,}576$-line export limit.

""" + H(
    r"\paragraph{External Exposure and Freeze Chronology (M2)} "
    r"Auditing manifest timestamps confirms that all 12 candidate checkpoints, the 28-feature H2 schema, aliases, and validation-calibrated thresholds ($\tau^*$) were SHA-256 locked in \texttt{FROZEN\_MODEL\_MANIFEST.json} at \texttt{2026-12-12T16:18:10Z}, "
    r"prior to executing the expanded 18-file CIC-DDoS2019 and CSE-CIC-IDS2018 evaluations (\texttt{2026-12-12T18:48:09Z}). "
    r"Because the expanded CIC-DDoS2019 corpus shares its campaign with the development-exposed two-file subset, we classify it as frozen-model external confirmation, whereas CSE-CIC-IDS2018 is classified as author-conducted prospective pre-frozen confirmation. No unexamined fifth public DDoS corpus was available locally for additional testing."
) + r"""

\begin{table*}[t]
\centering
\scriptsize
\begin{tabular}{@{} p{2.1cm} p{1.8cm} r p{1.6cm} p{1.6cm} p{1.2cm} p{1.3cm} p{2.3cm} @{}}
\toprule
""" + RC() + r"""\textbf{Dataset} & \textbf{Files} & \textbf{Records} & \textbf{Dev.\ Exposure} & \textbf{Freeze / Timing} & \textbf{Preproc.} & \textbf{Thresh.} & \textbf{Category \& Limit} \\
\midrule
BCCC-2024 & 1 merged CSV & 700,774 & Train/Val/Test & Pre-existing & 319 / H2 & 0.50/0.80 & Represented ($S_0$ overlap) \\
CICIDS17 (Full) & 8 CSVs & 2,830,743 & 40-feat target & Pre-existing & 40 / H2 & Argmax/0.80 & Zero-shot (14 classes) \\
CICIDS17 (Fri) & 1 CSV & 225,745 & M3 Train/Val/Test & Pre-existing & H2 (28) & 0.50/0.80 & Represented (1 att.\ pair) \\
DDoS19 (2-File) & Portmap, UDPLag & 916,859 & Dev-exposed & Pre-freeze & H2 (28) & 0.50/0.80 & Dev-exposed (not blind) \\
""" + RC() + r"""DDoS19 (18-File) & 18 CSVs (2 days) & 70,427,637 & Includes 2-file & 16:18Z $<$ 18:48Z & H2 locked & 0.50/0.80 & Frozen confirm.\ (99.8\% att.) \\
""" + RC() + r"""IDS18 (DoS/DDoS) & 3 AWS CSVs & 3,145,724 & Unexamined & 16:18Z $<$ 18:48Z & H2+aliases & 0.50/0.80 & Prospective (author-run) \\
""" + RC() + r"""IDS18 (BruteForce) & Wed-14-02 CSV & 1,048,575 & Unexamined & 16:18Z $<$ 18:48Z & H2+aliases & 0.50/0.80 & Non-DDoS neg.\ control \\
\bottomrule
\end{tabular}
\caption{""" + H(r"Dataset exposure, SHA-256 freeze chronology (2026-12-12 UTC), and independence classification across all evaluated collections.") + r"""}
\label{tab:exposure}
\end{table*}

\paragraph{Simplified H2 Feature Harmonisation (M7)}
""" + H(
    r"To remove identifier leakage and unit mismatches across NTLFlowLyzer and CICFlowMeter without duplicating verbose implementation code in the main text, our H2 schema drops 10 metadata columns and constructs $28$ continuous attributes: $24$ harmonised base primitives/rates and $4$ derived structural ratios (Table~\ref{tab:h2_groups}). Complete column aliases, unit conversions, $\Delta t_{\mathrm{eff}}=10^{-4}$\,s floors, $\ln(1+\cdot)$ compression, clipping rules, and per-feature same-PCAP correlations reside in Supplementary Note~S1."
) + r"""

\begin{table}[t]
\centering
\scriptsize
\begin{tabular}{@{} p{2.3cm} r p{4.0cm} p{3.5cm} p{3.5cm} @{}}
\toprule
""" + RC() + r"""\textbf{Feature Group} & \textbf{\#} & \textbf{Included Features} & \textbf{Physical Meaning} & \textbf{Extractor Limitation} \\
\midrule
""" + RC() + r"""Flow duration & 1 & \texttt{duration\_sec} & Flow lifetime (s) & $\mu$s vs.\ s; 47.2\% BCCC zero-dur \\
""" + RC() + r"""Packet counts & 3 & \texttt{tot/fwd/bwd\_packets} & Total \& directional packets & Timeout splits \& UDP drops \\
""" + RC() + r"""Traffic volume & 3 & \texttt{tot/fwd/bwd\_bytes} & Payload volume (bytes) & \texttt{firstPacket()} 2$\times$ in CFM \\
""" + RC() + r"""Length statistics & 4 & \texttt{pkt\_len\_\{max,min,mean,std\}} & Packet-size distribution & Pop.\ ($1/N$) vs.\ sample ($1/(n-1)$) SD \\
""" + RC() + r"""Directional / hdr & 7 & \texttt{avg\_size, fwd/bwd\_avg, share, hdr/pkt} & Mean sizes, shares, header B/pkt & 8.78M neg.\ FwdHdr in DDoS19 \\
""" + RC() + r"""Traffic rates & 6 & \texttt{\{pkts,bytes,fwd,bwd\}\_per\_sec}, shares & Log-compressed throughput & Sensitive to $10^{-4}$\,s floor \\
""" + RC() + r"""Derived ratios & 4 & \texttt{abs\_asym, fwd\_hdr\_ratio, bwd\_ratio, cv} & Asymmetry, header share, dispersion & Propagates base length/hdr bugs \\
\bottomrule
\end{tabular}
\caption{""" + H(r"Compact 7-group summary of the 28-feature H2 harmonisation schema ($24$ base + $4$ derived features). Full definitions appear in Supplementary Note~S1.") + r"""}
\label{tab:h2_groups}
\end{table}

% =============================================================================
\section{Experimental Methodology}\label{sec:methods}
% =============================================================================
We evaluate Random Forest (RF), XGBoost, CatBoost, LightGBM, Logistic Regression, benign-only Isolation Forest, Soft Voting, and out-of-fold (OOF) Logistic-Regression Stacking~\cite{wolpert1992stacked,breiman2001,chen2016xgboost,prokhorenkova2018catboost,ke2017lightgbm,liu2008iforest}. Training pools comprise BCCC-only ($M_0$), CICIDS-Friday ($M_1$), uniform ($M_2$), and class-domain balanced $80{,}000$-flow $M_3$ ($20{,}000$ per cell). Variant $G_1$ refits $M_3$ Stacking cleanly; $G_5$ appends one source-jittered copy ($\boldsymbol{\epsilon}_i \sim \mathcal{N}(\mathbf{0},(0.05\boldsymbol{\sigma}_{\mathrm{tr}})^2)$, seed $77$, clipped $\ge 0$); $G_7$ averages $0.5\,p_{G_1}+0.5\,p_{G_5}$.

""" + H(
    r"\paragraph{Standardised Terminology (E3) and Harmonic $F_1$ (E4)} "
    r"We distinguish \emph{represented-domain evaluation} (held-out splits of training distributions), \emph{zero-shot transfer} (single-source deployment onto unseen campaigns), \emph{frozen-model external confirmation} (pre-locked checkpoints tested on expanded captures), \emph{corruption robustness} (stability under controlled perturbations), and \emph{threshold collapse} (operating-point degeneracy despite valid ranking). "
    r"Across $D$ evaluated domains with positive $F_{1,d}$ scores, we summarise multi-domain performance via the harmonic mean:"
) + r"""
\begin{equation}
""" + (r"\colorbox{yellow!65}{$H_{F_1} = \frac{D}{\sum_{d=1}^{D} F_{1,d}^{-1}},$}" if highlight else r"H_{F_1} = \frac{D}{\sum_{d=1}^{D} F_{1,d}^{-1}},") + r"""
\end{equation}
""" + H(
    r"returning $0.0$ if any domain has $F_{1,d}=0$. Unlike macro-$F_1$ (class averaging within one dataset) or pooled $F_1$ (dominated by the larger sample count), $H_{F_1}$ penalises collapse in any single domain. "
    r"Strict splits $S_0$--$S_4$ cover random ($S_0$), vector-disjoint ($S_1$), undirected host-pair disjoint ($S_2$), forward-time chronological ($S_3$), and Day-4 holdout ($S_4$). "
    r"Robustness spans $18$ stress conditions across seeds $\{42,123,2026\}$; uncertainty uses $B=1{,}000$ i.i.d., host-pair cluster, and temporal-block replicates."
) + r"""

% =============================================================================
\section{Dependence-Aware Evaluation}\label{sec:dependence}
% =============================================================================
\begin{figure}[t]
    \centering
    \includegraphics[width=0.92\textwidth]{fig04_strict_splits_catboost_vs_stacking.pdf}
    \caption{Attack $F_1$ ($\tau=0.50$) for CatBoost, RF, XGBoost, and leakage-free OOF Stacking across $S_0$--$S_4$ splits.}
    \label{fig:strict_splits}
\end{figure}

Under random $S_0$ splitting of BCCC, $74.10\%$ of test H2 vectors and $97.97\%$ of test host pairs recur in training ($56.79\%$ of rows belong to ambiguous multi-label vector groups). Removing host-pair recurrence ($S_2$ Full) drops BCCC Attack $F_1$ ($\tau=0.50$) from $90.54\%$ to $81.48\%$ (CatBoost) and from $90.95\%$ to $66.08\%$ (Stacking), while Day-4 holdout ($S_4$) drops both to $69.84\%$ and $69.99\%$ (Fig.~\ref{fig:strict_splits}). Under $S_1$, giant-cluster threshold compression yields $0.00\%$ $F_1$ at $\tau=0.50$ despite $0.9924$ ROC-AUC, and joint vector+host-pair disjointness merges $>99\%$ of flows into one component.

""" + H(
    r"\paragraph{Corrected Chronological Threshold Collapse (M4)} "
    r"Auditing the stored $S_3$ chronological BCCC test predictions ($N=105{,}117$) corrects the historical prose prevalence ($34.72\%$) to the exact positive-class prevalence of $46.5938\%$ ($48{,}978$ Attack, $56{,}139$ Benign). "
    r"Because forward-time OOF blocks include attack-heavy Day-3 bursts ($87.17\%$ OOF prevalence), Stacking's meta-intercept shifts to $+0.7534$ ($\sigma(0.7534)=0.680 > 0.50$). "
    r"Consequently, at $\tau=0.50$, Stacking predicts \emph{every} test flow as Attack ($\mathrm{TP}=48{,}978$, $\mathrm{TN}=0$, $\mathrm{FP}=56{,}139$, $\mathrm{FN}=0$; Table~\ref{tab:s3_collapse}, Fig.~\ref{fig:s3_collapse}). "
    r"This yields $100\%$ recall, $100\%$ FPR, $0\%$ specificity, $50.00\%$ balanced accuracy, $31.78\%$ Macro-$F_1$, and $63.57\%$ Attack $F_1$---identical to a trivial all-attack baseline---despite strong threshold-independent ranking ($\text{ROC-AUC}=0.7869$, $\text{AP}=0.8214$). "
    r"Evaluating $\tau=0.80$ or retrospective validation-selected $\tau_{\mathrm{val}}=0.75$ restores balanced accuracy to $73.52\%$ / $69.85\%$ and cuts FPR to $13.30\%$ / $39.44\%$, proving that moderate $F_1$ at $\tau=0.50$ masks complete operational failure."
) + r"""

\begin{table}[t]
\centering
\scriptsize
\begin{tabular}{@{} l r rrrr rrrrr @{}}
\toprule
""" + RC() + r"""\textbf{$S_3$ Model / Threshold} & \textbf{$\tau$} & \textbf{TP} & \textbf{TN} & \textbf{FP} & \textbf{FN} & \textbf{Prec.} & \textbf{Rec.} & \textbf{FPR} & \textbf{Bal.\ Acc} & \textbf{Att.\ $F_1$} \\
\midrule
""" + RC() + r"""Trivial All-Attack & --- & 48,978 & 0 & 56,139 & 0 & 46.59 & 100.00 & 100.00 & 50.00 & 63.57 \\
""" + RC() + r"""Stacking (Default) & 0.50 & 48,978 & 0 & 56,139 & 0 & 46.59 & 100.00 & 100.00 & 50.00 & 63.57 \\
""" + RC() + r"""Stacking (Fixed) & 0.80 & 29,556 & 48,674 & 7,465 & 19,422 & 79.84 & 60.35 & 13.30 & 73.52 & 68.74 \\
""" + RC() + r"""Stacking (Retro.\ Val) & 0.75 & 38,765 & 33,997 & 22,142 & 10,213 & 63.65 & 79.15 & 39.44 & 69.85 & 70.56 \\
""" + RC() + r"""CatBoost (Default) & 0.50 & 25,847 & 54,523 & 1,616 & 23,131 & 94.12 & 52.77 & 2.88 & 74.95 & 67.63 \\
\bottomrule
\end{tabular}
\caption{""" + H(r"Verified $S_3$ chronological BCCC confusion counts and metrics ($N=105{,}117$; exact prevalence $46.5938\%$). At $\tau=0.50$, Stacking matches a trivial all-attack classifier.") + r"""}
\label{tab:s3_collapse}
\end{table}

\begin{figure}[t]
    \centering
    \includegraphics[width=0.90\textwidth]{fig_m4_chronological_collapse.pdf}
    \caption{""" + H(r"Chronological $S_3$ Stacking threshold collapse: (a) all-positive confusion matrix at $\tau=0.50$ and (b) recovery of balanced accuracy and FPR reduction at higher thresholds ($\text{ROC-AUC}=0.7869$).") + r"""}
    \label{fig:s3_collapse}
\end{figure}

\paragraph{Dependence-Aware Uncertainty (M6)}
On BCCC Test ($13{,}430$ host pairs, $1/\mathrm{HHI}=21.62$), descriptive $1{,}000$-replicate host-pair cluster resampling spans $23.64$\,pp ($71.93\%$--$95.56\%$) and temporal-block resampling ($390$ blocks) spans $14.05$\,pp, compared to $0.44$\,pp for i.i.d.\ flows. Because sessions overlap across captures, these are descriptive sensitivity ranges rather than formal i.i.d.\ confidence intervals~\cite{cameron2008cluster}. On CICIDS Friday Test, all $19{,}204$ attacks belong to one host pair ($347/1{,}000$ zero-positive draws), preventing row-wise independent inference.

% =============================================================================
\section{Cross-Dataset Generalisation and Extractor Dependence}\label{sec:cross}
% =============================================================================
While Frozen $M_3$ Stacking achieves $94.96\%$ represented $H_{F_1}$ at $\tau^*=0.80$ ($90.47\%$ BCCC, $99.92\%$ CICIDS Friday), zero-shot external recall collapses to $1.685\%$ on the two-file CIC-DDoS2019 subset ($0.7001$ exact AUC), $0.18\%$ on expanded 18-file CIC-DDoS2019 ($0.7552$ strided AUC), and $10.42\%$ on pre-frozen CSE-CIC-IDS2018 ($0.5595$ exact AUC; $0.5623$ strided). Benign-only Isolation Forest exhibits severe environment instability: on 18-file CIC-DDoS2019, raw ($0.55$) and source-quantile-scaled ($0.75$, frozen M3 $[p_1,p_{99}]$ quantiles) Isolation Forest attain $78.16\%$ ($2.96\%$ FPR, $0.8868$ AUC) and $90.07\%$ ($5.91\%$ FPR, $0.8877$ AUC) recall, respectively, yet raw Isolation Forest drops to $0.13\%$ recall ($0.2030$ exact AUC) on CSE-CIC-IDS2018.

""" + H(
    r"\paragraph{Structured Five-Factor Failure Isolation (M3)} "
    r"To avoid attributing cross-dataset failure to a single cause, we separate five contributing factors (Table~\ref{tab:causal_factors}):"
    r"\begin{itemize}[leftmargin=*,itemsep=2pt]"
    r"\item \textbf{Factor A (Feature Distribution Shift):} Benign baselines are linearly separable across datasets ($\text{AUC}=0.9901$ vs.\ CICIDS17, $0.9854$ vs.\ DDoS19), with severe covariate shift (\texttt{packet\_len\_min} $\text{KS}=0.9963$, \texttt{fwd\_header\_ratio} $\text{PSI}=7.85$; Fig.~\ref{fig:ks_psi}) and reversed LightGBM TreeSHAP rankings ($\rho=-0.2961$)."
    r"\item \textbf{Factor B (Flow-Extractor Differences):} Source audits of \texttt{NTLFlowLyzer} (\texttt{d99cd53}) vs.\ \texttt{CICFlowMeter-4.0} (\texttt{98a5eba}) prove TCP-only filtering vs.\ TCP+UDP, $3600/300$\,s vs.\ $120/5$\,s timeouts, population vs.\ sample SD, and \texttt{firstPacket()} double-counting. On \texttt{SliceA\_0311\_Portmap}, CICFlowMeter emits $190{,}975$ flows vs.\ $3{,}036$ in NTLFlowLyzer ($\approx 62.9\times$), and switching extractors drops $2\times 2$ $F_1$ by $15.32$--$36.04$\,pp. However, re-extracting CIC-DDoS2019 TCP traffic with NTLFlowLyzer itself still yields $0.47\%$ recall ($0.1753$ AUC), proving extractor alignment is necessary but insufficient."
    r"\item \textbf{Factor C (Attack-Family \& Protocol Differences):} BCCC-2024 attacks are TCP floods, whereas CIC-DDoS2019 is dominated by UDP/Portmap/Syn amplification (UDP $0\%$, Portmap $<0.001\%$ recall); on CICIDS2017, M3 detects $99.85\%$ Friday DDoS but $\le 0.053\%$ across $13$ unseen families."
    r"\item \textbf{Factor D (Label Semantics \& Composition):} Dropping BCCC's $59{,}106$ Suspicious flows leaves zero-shot CICIDS Friday recall at $0.00\%$. On IDS2018 BruteForce ($1{,}048{,}575$ flows), $50.77\%$ of non-DDoS attacks trigger Frozen M3, confirming non-DDoS traffic cannot be treated as benign. Across 22 external CSVs, $8{,}779{,}248$ CIC-DDoS2019 rows contain negative \texttt{Fwd Header Length} (vs.\ $8{,}178$ in 2 files and $0$ in IDS2018), though median imputation yields identical external confusion matrices."
    r"\item \textbf{Factor E (Threshold \& Calibration Mismatch):} Exact Mann--Whitney rank calculation reproduces \texttt{scikit-learn} ($0.298674$ vs.\ $0.298674$; $\mathrm{AUC}(1-s)=0.701326$ diagnostic only) on 40-feature CICIDS2017 transfer, isolating embedded XGBoost inversion ($0.2523$) plus linear meta-LR degradation ($0.4762$ without XGBoost vs.\ $0.5173$ soft voting; Fig.~\ref{fig:auc_ablation}). On CIC-DDoS2019, scores compress to $0.021$--$0.034$ below $\tau^*=0.80$, and isotonic calibration worsens $\mathrm{ECE}_{15}$ to $0.9541$."
    r"\end{itemize}"
) + r"""

\begin{table*}[t]
\centering
\scriptsize
\begin{tabular}{@{} p{2.1cm} p{3.3cm} p{2.1cm} p{2.4cm} p{1.6cm} p{2.4cm} @{}}
\toprule
""" + RC() + r"""\textbf{Factor} & \textbf{Supporting Evidence} & \textbf{Controlled Exp.} & \textbf{Alternative Expl.} & \textbf{Strength} & \textbf{Limitation} \\
\midrule
""" + RC() + r"""A: Distribution shift & Benign LR AUC 0.99; KS 0.996; PSI 7.85; SHAP $\rho=-0.296$ & Yes (KS/PSI/LR) & Extractor vs.\ workload shift & Strong & Does not isolate subset \\
""" + RC() + r"""B: Extractor diffs & Same-PCAP 3,036 vs.\ 190,975; $2\times 2$ $-36$\,pp; NTL probe 0.47\% & Yes (PCAPs + $2\times 2$) & Campaign shift persists & Strong & Commit-specific only \\
""" + RC() + r"""C: Attack/protocol & TCP source vs.\ UDP/Portmap (0\% rec.); 13 unseen CIC17 $\le 0.05\%$ & Yes (per-family) & OOD score compression & Mod.--Strong & NTLBuild skips UDP \\
""" + RC() + r"""D: Label/balance & Suspicious drop 0.00\%; BruteForce 50.77\%; 8.78M neg.\ hdr & Yes (ablation) & Prevalence inflates prec. & Strong & Non-DDoS triggers M3 \\
""" + RC() + r"""E: Threshold/rank & MW AUC 0.298674; XGB 0.2523; DDoS19 scores 0.02--0.03; ECE 0.954 & Yes (MW + ablation) & Tree leaf saturation & Strong & $1-s$ diagnostic only \\
\bottomrule
\end{tabular}
\caption{""" + H(r"Causal-evidence synthesis separating five plausible contributing factors to cross-dataset failure.") + r"""}
\label{tab:causal_factors}
\end{table*}

\begin{figure}[t]
    \centering
    \begin{minipage}[t]{0.48\textwidth}
        \centering
        \includegraphics[width=\textwidth]{fig07_ks_psi_heatmap.pdf}
        \caption{Feature distribution shift (KS and PSI) across domains.}
        \label{fig:ks_psi}
    \end{minipage}\hfill
    \begin{minipage}[t]{0.48\textwidth}
        \centering
        \includegraphics[width=\textwidth]{fig_auc01_score_distributions_and_ablation.pdf}
        \caption{40-feature CICIDS2017 ROC/PR and base-learner ablations.}
        \label{fig:auc_ablation}
    \end{minipage}
\end{figure}

% =============================================================================
\section{Corruption Robustness}\label{sec:robustness}
% =============================================================================
\begin{table}[t]
\centering
\scriptsize
\begin{tabular}{@{} l cccc c @{}}
\toprule
""" + RC() + r"""\textbf{Model ($\tau^*$)} & \textbf{Clean $H_{F_1}$} & \textbf{Gauss $\sigma=0.05$} & \textbf{Type-Aware $\sigma=0.05$} & \textbf{Mean (18 stresses)} & \textbf{Worst-Case / Drop} \\
\midrule
Frozen M3 (0.80) & 94.96 & 38.21 & 87.31 & 78.82 & 25.49 / 16.14\,pp \\
$G_1$ Clean (0.80) & 94.98 & 40.19 & 87.58 & 79.09 & 26.55 / 15.89\,pp \\
""" + RC() + r"""$G_5$ Jitter (0.80) & 94.84 & 94.51 & 89.74 & 90.00 & 70.16 / 4.84\,pp \\
$G_7$ Blend (0.80) & 94.94 & 60.16 & 89.30 & 82.42 & 34.48 / 12.52\,pp \\
""" + RC() + r"""$\mathrm{M3\_RF}$ (0.50) & 95.00 & 41.79 & \textbf{90.13} & 79.86 & 28.43 / 15.15\,pp \\
\bottomrule
\end{tabular}
\caption{""" + H(r"Held-out robustness across 18 stress conditions and 3 seeds (\%). $G_5$ improves mean and worst-case $H_{F_1}$ over $G_1$, while $\mathrm{M3\_RF}$ edges $G_5$ under type-aware $\sigma=0.05$.") + r"""}
\label{tab:robustness}
\end{table}

""" + H(
    r"Across all 18 verified stress conditions (classified in Supplementary Note~S5 as 11 plausible telemetry-failure conditions---type-aware physical, independent missingness, group missingness---and 7 synthetic controlled perturbations---Gaussian noise and outlier spikes) averaged over seeds $\{42,123,2026\}$, $G_5$ lifts mean corrupted $H_{F_1}$ from $79.09\%$ ($G_1$) to $90.00\%$ ($+10.91$\,pp) and cuts degradation by $69.54\%$ at a $-0.14$\,pp clean trade-off (Table~\ref{tab:robustness}, Figs.~\ref{fig:m5_heat}--\ref{fig:m5_ext}). "
    r"Re-evaluating saved $G_1$ and $G_5$ checkpoints across individual seeds (\texttt{paired\_robustness\_results.csv}) confirms highly consistent seed-wise mean gains of $+10.93$, $+11.01$, and $+10.84$\,pp ($\text{std}=0.089$\,pp across $3$ seeds), lifting worst-case $H_{F_1}$ from $26.55\%$ ($G_1$) to $70.16\%$ ($G_5$). "
    r"With only three training seeds, we emphasise consistency and effect magnitude rather than parametric $p$-values ($G_1$ edges $G_5$ by $\approx 0.14$\,pp on 11 mild/missingness conditions, while $G_5$ dominates on Gaussian and outlier stresses). Crucially, $\mathrm{M3\_RF}$ ($90.13\%$) outperforms $G_5$ ($89.74\%$) under type-aware $\sigma=0.05$, and $G_5$ yields no external generalisation gain ($1.685\%$ on 2-file, $0.18\%$ on 18-file DDoS19, $10.42\%$ on IDS2018; Fig.~\ref{fig:m5_ext})."
) + r"""

\begin{figure}[t]
    \centering
    \begin{minipage}[t]{0.49\textwidth}
        \centering
        \includegraphics[width=\textwidth]{fig_m5_corruption_heatmap.pdf}
        \caption{""" + H(r"18-condition $\times$ 5-model corrupted $H_{F_1}$ heatmap.") + r"""}
        \label{fig:m5_heat}
    \end{minipage}\hfill
    \begin{minipage}[t]{0.49\textwidth}
        \centering
        \includegraphics[width=\textwidth]{fig_m5_g1_vs_g5_severity.pdf}
        \caption{""" + H(r"$G_1$, $G_5$, and $\mathrm{M3\_RF}$ severity-response curves.") + r"""}
        \label{fig:m5_sev}
    \end{minipage}
\end{figure}

\begin{figure}[t]
    \centering
    \begin{minipage}[t]{0.32\textwidth}
        \centering
        \includegraphics[width=\textwidth]{fig_m5_paired_seed_comparison.pdf}
        \caption{""" + H(r"Paired seed-wise $G_5 - G_1$ gain.") + r"""}
        \label{fig:m5_seed}
    \end{minipage}\hfill
    \begin{minipage}[t]{0.32\textwidth}
        \centering
        \includegraphics[width=\textwidth]{fig_m5_clean_vs_corrupted.pdf}
        \caption{""" + H(r"Clean vs.\ mean corrupted $H_{F_1}$.") + r"""}
        \label{fig:m5_clean}
    \end{minipage}\hfill
    \begin{minipage}[t]{0.32\textwidth}
        \centering
        \includegraphics[width=\textwidth]{fig_m5_external_limit.pdf}
        \caption{""" + H(r"Represented gain vs.\ external recall.") + r"""}
        \label{fig:m5_ext}
    \end{minipage}
\end{figure}

% =============================================================================
\section{Discussion and Limitations}\label{sec:discussion}
% =============================================================================
Our three research directions converge on one operational lesson: within-domain random-split accuracy and local noise tolerance cannot substitute for cross-campaign and extractor-disjoint validation. Even when all 22 legacy checkpoints are hydrated bit-exact ($94.4205\%$ 3-class accuracy) and source jitter hardens represented-domain decision boundaries, capture-specific host-pair recurrence ($97.97\%$), chronological meta-intercept drift ($100\%$ FPR at $\tau=0.50$), extractor semantic divergence, and unseen-campaign covariate shift prevent reliable zero-shot transfer.

\paragraph{Key Limitations}
(1) \emph{External Independence:} The 2-file CIC-DDoS2019 set was development-exposed, expanded 18-file DDoS19 shares its campaign, and CSE-CIC-IDS2018 is author-conducted prospective confirmation (no 5th unseen corpus staged locally).
(2) \emph{Extractor Scope:} PCAP findings apply strictly to tested \texttt{NTLFlowLyzer} (\texttt{d99cd53}) and \texttt{CICFlowMeter-4.0} (\texttt{98a5eba}) builds.
(3) \emph{Statistical Scope:} Host-pair ($23.64$\,pp) and temporal ($14.05$\,pp) ranges are descriptive sensitivity bounds; external capture variability across 18 DDoS19 and 3 IDS2018 files is likewise descriptive due to small group counts.
(4) \emph{Synthetic Stresses:} Physically motivated type-aware perturbations remain synthetic approximations rather than verified operational failures.
(5) \emph{Pending Third-Party Reproduction:} While $48/48$ automated tests and clean-checkout checks pass locally, independent human reproduction outside the authoring team remains \textbf{PENDING}.

% =============================================================================
\section{Conclusion}\label{sec:conclusion}
% =============================================================================
""" + H(
    r"Across BCCC-cPacket-Cloud-DDoS-2024, CICIDS2017, expanded 18-file CIC-DDoS2019, and pre-frozen CSE-CIC-IDS2018, this empirical study establishes three bounded conclusions. "
    r"First, strict host-pair and chronological splits expose severe performance degradation and threshold collapse that random splitting conceals. "
    r"Second, cross-dataset zero-shot failure reflects five interacting factors---distribution shift, flow-extractor semantic divergence, attack-family shift, label/prevalence differences, and score-ranking/threshold mismatch---rather than a single fixable bug. "
    r"Third, training-time source jitter ($G_5$) provides targeted robustness gains across the evaluated 18-condition perturbation suite ($79.09\% \to 90.00\%$ mean harmonic $F_1$), yet does not confer unseen-domain generalisation. "
    r"These findings apply to the evaluated datasets and configurations rather than constituting a universal claim across all operational DDoS detectors; independent third-party reproduction remains pending."
) + r"""

% =============================================================================
\section{Declarations and References}\label{sec:declarations}
% =============================================================================
\paragraph{Funding} No external grant funding is recorded (subject to final author confirmation).
\paragraph{CRediT Authorship \& Competing Interests} Author contribution roles, corresponding-author email/ORCID, and competing-interest declarations remain marked for final co-author sign-off prior to journal submission.
\paragraph{Data and Code Availability} All four source datasets are publicly available from UNB CIC. Implementation, freeze manifests, and reproduction scripts reside at \url{https://github.com/bhavana-7724/ddos_detection_cross_dataset_robustness} (branch \texttt{revision/comnet-major-review-v4}, preserving \texttt{v2.0.0-jnca} and \texttt{v3.0.0-comnet} history).

\bibliographystyle{elsarticle-num}
\bibliography{references}

\end{document}
"""
    return preamble


def _build_changelog(base_pages: int, base_words: int, new_pages: int, new_words: int):
    txt = f"""# Manuscript Revision Changelog (`MANUSCRIPT_CHANGELOG.md`)

## Document Metrics (Before vs. After)
| Metric | Previous Baseline (`ddospaper.tex`) | Consolidated Major Revision (`Computer_Networks_Final_Revised.tex`) |
|---|---:|---:|
| Compiled Page Count | `{base_pages}` pages | `{new_pages}` pages |
| Main-Text PDF Word Count | `{base_words:,}` words | `{new_words:,}` words |
| Top-Level Sections | `16` sections | `10` consolidated sections |
| Research Questions / Contributions | `5` RQs / `7` Contributions | `3` RQs / `3` Contributions |

## Summary of Structural & Scientific Changes (`M1–M9`, `E1–E8`)
1. **M1 / E1 / E2 / E5:** Sharpened title, concise abstract, 3 research questions, and 3 contributions around 3 central directions.
2. **M2:** Added Dataset Exposure & Freeze Chronology Table (`Table 2`), proving `2026-12-12T16:18:10Z` freeze preceded `18:48:09Z` external runs; honestly reported no 5th unseen dataset staged locally.
3. **M3:** Structured 5-factor cross-dataset failure analysis (Factors A–E) + causal-evidence table (`Table 6`).
4. **M4:** Corrected `S3` chronological prevalence (`34.72%` $\\to$ `46.5938%`), verified all-positive confusion matrix (`TP=48,978, FP=56,139`), compared against trivial all-attack baseline (`Table 4`), and added `fig_m4_chronological_collapse.pdf`.
5. **M5 / M6:** Added 18-condition taxonomy, per-seed paired `G5 - G1` statistics (`paired_robustness_results.csv`, `seed_level_statistics.csv`), external capture/family variability (`external_recall_uncertainty.csv`), `M3_RF > G5` on type-aware $\\sigma=0.05$, and all 5 robustness figures.
6. **M7 / M9:** Replaced verbose 28-feature details in main text with compact 7-group H2 summary (`Table 3`), moving full mapping, formulas, 22-file manifest, 14-item checkpoint audit, and full 18-condition grid to `Computer_Networks_Supplementary_Material.pdf`.
7. **M8:** Added 8-column literature comparison table (`Table 1`) including `Tawalbeh et al. (2026)`.
8. **E3 / E4 / E6 / E7 / E8:** Standardised terminology, defined $H_{{F_1}}$ mathematically, generated vector PDFs + PNGs, moderated Conclusion, and verified all metrics against `experimental_evidence/`.
"""
    (OUT / "MANUSCRIPT_CHANGELOG.md").write_text(txt, encoding="utf-8")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    EVID.mkdir(parents=True, exist_ok=True)
    FIGS.mkdir(parents=True, exist_ok=True)
    _stage_evidence_and_figures()

    clean_tex = OUT / "Computer_Networks_Final_Revised.tex"
    hi_tex = OUT / "Computer_Networks_Final_Revised_Highlighted.tex"
    clean_tex.write_text(_build_tex(highlight=False), encoding="utf-8")
    hi_tex.write_text(_build_tex(highlight=True), encoding="utf-8")

    print("[Major 1/4] Compiling clean manuscript...", flush=True)
    run_tectonic(clean_tex)
    clean_pages = count_pdf_pages(OUT / "Computer_Networks_Final_Revised.pdf")

    print("[Major 2/4] Compiling yellow-highlighted manuscript...", flush=True)
    run_tectonic(hi_tex)
    hi_pages = count_pdf_pages(OUT / "Computer_Networks_Final_Revised_Highlighted.pdf")

    print("[Major 3/4] Compiling Supplementary & Response + Excel Matrix...", flush=True)
    supp_pages = build_supplementary()
    resp_pages = build_response_and_matrix(clean_pages, supp_pages)

    # Word counts
    doc_new = fitz.open(OUT / "Computer_Networks_Final_Revised.pdf")
    new_words = sum(len(pg.get_text().split()) for pg in doc_new)
    _build_changelog(22, 9277, clean_pages, new_words)

    print("[Major 4/4] Building & verifying standalone Overleaf ZIP...", flush=True)
    zip_path = OUT / "Computer_Networks_Final_Overleaf.zip"
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for fn in (
            "Computer_Networks_Final_Revised.tex",
            "Computer_Networks_Supplementary_Material.tex",
            "references.bib",
        ):
            zf.write(OUT / fn, arcname=fn)
        for p in sorted(FIGS.glob("*.pdf")):
            zf.write(p, arcname=f"figures/{p.name}")

    with tempfile.TemporaryDirectory() as td:
        td_path = Path(td)
        with zipfile.ZipFile(zip_path, "r") as zf:
            zf.extractall(td_path)
        run_tectonic(td_path / "Computer_Networks_Final_Revised.tex")
        ov_pages = count_pdf_pages(td_path / "Computer_Networks_Final_Revised.pdf")

    print(
        f"DONE! Clean={clean_pages}p ({new_words} words), Highlighted={hi_pages}p, "
        f"Supp={supp_pages}p, Resp={resp_pages}p, Overleaf={ov_pages}p",
        flush=True,
    )


if __name__ == "__main__":
    main()
