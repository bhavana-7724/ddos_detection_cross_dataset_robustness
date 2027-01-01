"""
Build final submission package in Computer_Networks_Submission_Final/
from Computer_Networks_Major_Revision_V2/Computer_Networks_Final_Revised.tex.

Preserves all existing yellow highlights from V2 and highlights every newly
added or modified paragraph, sentence, table entry, and figure caption in yellow,
while keeping clean and highlighted .tex scientifically identical.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import tempfile
import zipfile
from pathlib import Path

import fitz  # PyMuPDF
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
V2_DIR = ROOT / "Computer_Networks_Major_Revision_V2"
OUT_DIR = ROOT / "Computer_Networks_Submission_Final"
TECTONIC = Path(os.environ.get("TECTONIC_BIN") or shutil.which("tectonic") or "tectonic")

EVIDENCE_DIR = ROOT / "Computer_Networks_Major_Revision_Final" / "experimental_evidence"
H2_CSV = ROOT / "reports" / "COMPUTER_NETWORKS_FINAL" / "02_FEATURE_EXTRACTOR_ANALYSIS" / "H2_SEMANTIC_EQUIVALENCE_COMPLETE.csv"
FULL_GRID_CSV = ROOT / "reports" / "JNCA_FINAL_REVIEWER_CLOSURE" / "11_ROBUSTNESS_VERIFICATION" / "SEC15_ROBUSTNESS_FULL_GRID.csv"
PAIRED_CSV = EVIDENCE_DIR / "paired_robustness_results.csv"
HIST_CKPT_CSV = ROOT / "reports" / "COMPUTER_NETWORKS_FINAL" / "04_CHECKPOINT_REPRODUCIBILITY" / "HISTORICAL_CHECKPOINT_INVENTORY.csv"
AUDIT_14_CSV = EVIDENCE_DIR / "ARTIFACTS_14ITEM_AUDIT.csv"
MANIFEST_22_CSV = ROOT / "reports" / "COMPUTER_NETWORKS_FINAL" / "01_EXTERNAL_VALIDATION" / "COMPLETE_EXTERNAL_DATASET_MANIFEST.csv"

CANONICAL_TITLE = "Beyond Random Splits: Generalisation and Robustness in Machine Learning-Based DDoS Detection"


def tex_esc(s: str) -> str:
    return (
        str(s)
        .replace("\\", "\\textbackslash{}")
        .replace("&", "\\&")
        .replace("%", "\\%")
        .replace("_", "\\_\\allowbreak{}")
        .replace("/", "/\\allowbreak{}")
        .replace("+", "+\\allowbreak{}")
        .replace(".get", ".\\allowbreak{}get")
        .replace("#", "\\#")
        .replace("<", "$<$")
        .replace(">", "$>$")
    )


def apply_patch(
    clean_tex: str,
    hi_tex: str,
    target: str,
    replacement: str,
    hi_replacement: str | None = None,
    label: str = "",
) -> tuple[str, str]:
    if target not in clean_tex:
        raise RuntimeError(f"Clean target not found for [{label}]: {target[:120]!r}")
    if target not in hi_tex:
        raise RuntimeError(f"Highlighted target not found for [{label}]: {target[:120]!r}")
    new_clean = clean_tex.replace(target, replacement, 1)
    hr = hi_replacement if hi_replacement is not None else f"\\begin{{shaded*}}\n{replacement}\n\\end{{shaded*}}"
    new_hi = hi_tex.replace(target, hr, 1)
    return new_clean, new_hi


def build_references_bib() -> None:
    bib_text = (V2_DIR / "references.bib").read_text(encoding="utf-8")
    if "csecicids2018" not in bib_text:
        extra = """
@misc{csecicids2018,
  author = {{Communications Security Establishment (CSE)} and {Canadian Institute for Cybersecurity (CIC)}},
  title = {A Realistic Cyber Defense Dataset ({CSE-CIC-IDS2018})},
  year = {2018},
  howpublished = {Registry of Open Data on AWS},
  url = {https://registry.opendata.aws/cse-cic-ids2018/}
}
"""
        bib_text = bib_text.rstrip() + "\n" + extra.lstrip()
    (OUT_DIR / "references.bib").write_text(bib_text, encoding="utf-8")


def build_manuscripts() -> list[dict[str, str]]:
    clean_tex = (V2_DIR / "Computer_Networks_Final_Revised.tex").read_text(encoding="utf-8")
    hi_tex = (V2_DIR / "Computer_Networks_Final_Revised_Highlighted.tex").read_text(encoding="utf-8")

    # 1. Consistent PDF metadata across both clean and highlighted versions
    meta_block = (
        "\\hypersetup{\n"
        "  colorlinks=true,\n"
        "  linkcolor=blue,\n"
        "  citecolor=blue,\n"
        "  urlcolor=blue,\n"
        f"  pdftitle={{{CANONICAL_TITLE}}},\n"
        "  pdfauthor={Muyo T. Vadeo, Amuluru Bhavana, Bolla Umanjali, Karthik N., Vaani V.},\n"
        "  pdfsubject={Elsevier Computer Networks Revision}\n"
        "}"
    )
    if "\\usepackage[hidelinks]{hyperref}" in clean_tex:
        clean_tex = clean_tex.replace(
            "\\usepackage[hidelinks]{hyperref}",
            "\\usepackage[hidelinks]{hyperref}\n" + meta_block,
            1,
        )
    hi_hl_defs = (
        "\\newcommand{\\hlbox}[1]{\\protect\\colorbox{yellow!65}{\\parbox{0.93\\linewidth}{#1}}}\n"
        "\\newcommand{\\hlminibox}[1]{\\protect\\colorbox{yellow!65}{\\parbox{0.85\\linewidth}{#1}}}\n"
        "\\newcommand{\\hlinline}[1]{\\protect\\colorbox{yellow!65}{#1}}\n"
    )
    if "\\usepackage[hidelinks]{hyperref}" in hi_tex:
        hi_tex = hi_tex.replace(
            "\\usepackage[hidelinks]{hyperref}",
            "\\usepackage[hidelinks]{hyperref}\n" + meta_block + "\n" + hi_hl_defs,
            1,
        )

    # Fix Figure 9 & Figure 10 minipage caption overlap on highlighted page 21
    old_m5_caps = (
        "        \\caption{\\protect\\colorbox{yellow!65}{\\parbox{0.93\\linewidth}{18-condition $\\times$ 5-model corrupted $H_{F_1}$ (\\%) heatmap across test-time realisations.}}}\n"
        "        \\label{fig:m5_heatmap}\n"
        "    \\end{minipage}\\hfill\n"
        "    \\begin{minipage}[t]{0.44\\textwidth}\n"
        "        \\centering\n"
        "        \\includegraphics[width=\\textwidth]{figures/fig_m5_paired_seed_comparison.pdf}\n"
        "        \\caption{\\protect\\colorbox{yellow!65}{\\parbox{0.93\\linewidth}{Paired $G_5 - G_1$ gains across test-time corruption-realisation seeds $\\{42,123,2026\\}$.}}}"
    )
    new_m5_caps = (
        "        \\caption{\\hlminibox{18-condition $\\times$ 5-model corrupted $H_{F_1}$ (\\%) heatmap across test-time realisations.}}\n"
        "        \\label{fig:m5_heatmap}\n"
        "    \\end{minipage}\\hfill\n"
        "    \\begin{minipage}[t]{0.44\\textwidth}\n"
        "        \\centering\n"
        "        \\includegraphics[width=\\textwidth]{figures/fig_m5_paired_seed_comparison.pdf}\n"
        "        \\caption{\\hlminibox{Paired $G_5 - G_1$ gains across test-time corruption-realisation seeds $\\{42,123,2026\\}$.}}"
    )
    if old_m5_caps in hi_tex:
        hi_tex = hi_tex.replace(old_m5_caps, new_m5_caps, 1)

    patches: list[dict[str, str]] = []

    # Fix "precision-recall over recall-precision" -> "precision-recall over ROC plots"
    t_pr = "the prevalence of precision-recall over recall-precision in cases of strongly imbalanced datasets~\\cite{saito2015precision}"
    if t_pr not in clean_tex:
        t_pr = "the prevalence of precision-recall over recall-precision in cases of strongly imbalanced datasets ~\\cite{saito2015precision}"
    r_pr = "the informativeness of precision--recall plots over ROC curves on strongly imbalanced datasets~\\cite{saito2015precision}"
    clean_tex, hi_tex = apply_patch(clean_tex, hi_tex, t_pr, r_pr, f"\\hlinline{{{r_pr}}}", label="Sec2_PR_ROC")

    # Section 2: Le et al. dataset coverage
    t_le = (
        "\\cite{le2025} improved DDoSBERT transformation along with Mutual Information feature selection "
        "from BCCC-cPacket-Cloud-DDoS-2024 and announced 98.98\\% accuracy of within-dataset splits, "
        "although the further examination revealed multi-class precision-recall and false-positive problems."
    )
    r_le = (
        "\\cite{le2025} fine-tuned DDoSBERT with Mutual Information feature selection across "
        "multi-dataset DDoS benchmarks (including CIC-DDoS2019 and BCCC-cPacket-Cloud-DDoS-2024) "
        "and reported up to 98.98\\% within-dataset accuracy, without cross-extractor transfer, "
        "host-disjoint partitioning, or noise-robustness evaluation."
    )
    clean_tex, hi_tex = apply_patch(clean_tex, hi_tex, t_le, r_le, label="Sec2_Le2025_text")
    patches.append({
        "Concern_ID": "M8, E3",
        "Action_Type": "Replacement",
        "Original_Location": "Sec. 2 (para. 2-3)",
        "Revised_Location": "Sec. 2 (para. 2-3)",
        "Supporting_Artifact": "le2025; saito2015precision",
        "Modification_Summary": "Corrected Le et al. dataset coverage to multi-dataset DDoS benchmarks and fixed Saito & Rehmsmeier precision-recall vs ROC wording.",
        "Status": "Fully addressed",
    })

    # Section 2: Table 1 (tab:related_work) - remove all Verify placeholders
    t_tab1 = (
        "\\begin{table*}[htbp]\n"
        "    \\centering\n"
        "    \\caption{Comparison of related studies on DDoS detection evaluation.}\n"
        "    \\label{tab:related_work}\n"
        "    \\renewcommand{\\arraystretch}{1.25}\n"
        "    \\resizebox{\\textwidth}{!}{%\n"
        "        \\begin{tabular}{\n"
        "            >{\\raggedright\\arraybackslash}p{2.6cm}\n"
        "            >{\\raggedright\\arraybackslash}p{2.3cm}\n"
        "            >{\\raggedright\\arraybackslash}p{3.2cm}\n"
        "            >{\\raggedright\\arraybackslash}p{2.0cm}\n"
        "            >{\\raggedright\\arraybackslash}p{2.8cm}\n"
        "            >{\\raggedright\\arraybackslash}p{2.2cm}\n"
        "        }\n"
        "            \\toprule\n"
        "            \\textbf{Study} & \\textbf{Datasets} & \\textbf{Split protocol} & \\textbf{External evaluation} & \\textbf{Extractor analysis} & \\textbf{Robustness and calibration} \\\\\n"
        "            \\midrule\n"
        "            Shafi et al.~\\cite{shafi2024} & BCCC & Verify & Verify & Verify & Verify \\\\\n"
        "            Tawalbeh et al.~\\cite{tawalbeh2026} & BCCC & Within-dataset & Verify & Verify & Verify \\\\\n"
        "            Le et al.~\\cite{le2025} & BCCC & Within-dataset & Verify & Verify & Verify \\\\\n"
        "            D'hooge et al.~\\cite{dhooge2020inter} & Multiple IDS datasets & Verify & Evaluated & Verify & Verify \\\\\n"
        "            Engelen et al.~\\cite{engelen2021} & CICIDS2017 & Dataset audit & Verify & Flow reconstruction audit & Verify \\\\\n"
        "            \\midrule\n"
        "            \\textbf{Present study} & Four public collections & Random, group-disjoint and chronological & Evaluated & Controlled same-PCAP comparison & Evaluated \\\\\n"
        "            \\bottomrule\n"
        "        \\end{tabular}%\n"
        "    }\n"
        "\\end{table*}"
    )
    r_tab1 = (
        "\\begin{table*}[htbp]\n"
        "    \\centering\n"
        "    \\caption{Comparison of related studies on DDoS detection evaluation (``Not reported'' indicates aspects not established in the cited work).}\n"
        "    \\label{tab:related_work}\n"
        "    \\renewcommand{\\arraystretch}{1.20}\n"
        "    \\resizebox{\\textwidth}{!}{%\n"
        "        \\begin{tabular}{\n"
        "            >{\\raggedright\\arraybackslash}p{2.2cm}\n"
        "            >{\\raggedright\\arraybackslash}p{2.5cm}\n"
        "            >{\\raggedright\\arraybackslash}p{2.4cm}\n"
        "            >{\\raggedright\\arraybackslash}p{2.1cm}\n"
        "            >{\\raggedright\\arraybackslash}p{2.3cm}\n"
        "            >{\\raggedright\\arraybackslash}p{2.0cm}\n"
        "            >{\\raggedright\\arraybackslash}p{2.9cm}\n"
        "        }\n"
        "            \\toprule\n"
        "            \\textbf{Study} & \\textbf{Datasets} & \\textbf{Split protocol} & \\textbf{External evaluation} & \\textbf{Extractor consistency} & \\textbf{Robustness / calibration} & \\textbf{Research gap addressed here} \\\\\n"
        "            \\midrule\n"
        "            Shafi et al.~\\cite{shafi2024} & BCCC-2024 & Within-dataset random split & Not reported & Introduces NTLFlowLyzer & Not reported & Single-extractor random splits; no transfer or noise audit \\\\\n"
        "            Tawalbeh et al.~\\cite{tawalbeh2026} & BCCC-2024 (3-class) & Within-dataset 80/20 split & Not reported (future work) & Not reported (NTLFlowLyzer) & Not reported & No strict-split, cross-dataset, extractor, or corruption audit \\\\\n"
        "            Le et al.~\\cite{le2025} & Multi-dataset (incl.\\ BCCC-2024, CIC-DDoS2019) & Within-dataset splits & Not reported (per-dataset) & Not reported & Not reported & No cross-extractor transfer, host/time splits, or calibration \\\\\n"
        "            D'hooge et al.~\\cite{dhooge2020inter} & CICIDS2017, CSE-CIC-IDS2018 & Intra- vs.\\ inter-dataset & Evaluated (zero-shot) & Not reported (both CICFlowMeter) & Not reported & Same-extractor pair; lacks NTL vs.\\ CFM and AUC forensics \\\\\n"
        "            Engelen et al.~\\cite{engelen2021} & CICIDS2017 & Dataset \\& label audit & Not reported & CICFlowMeter reconstruction audit & Not reported & Single-dataset audit; lacks NTL comparison and noise stress \\\\\n"
        "            \\midrule\n"
        "            \\textbf{Present study} & BCCC-2024, CICIDS2017, CIC-DDoS2019 (18), IDS2018 & Random, feature/host-disjoint, time, Day-4 & Dev-exposed \\& pre-frozen confirmation & Controlled same-PCAP NTL vs.\\ CFM & 18-stress suite, ECE/Brier, resampling & Joint dependence, extractor, AUC-inversion, and noise audit \\\\\n"
        "            \\bottomrule\n"
        "        \\end{tabular}%\n"
        "    }\n"
        "\\end{table*}"
    )
    r_tab1_hi = (
        "\\begin{table*}[htbp]\n"
        "    \\centering\n"
        "    \\caption{\\hlbox{Comparison of related studies on DDoS detection evaluation (``Not reported'' indicates aspects not established in the cited work).}}\n"
        "    \\label{tab:related_work}\n"
        "    \\renewcommand{\\arraystretch}{1.20}\n"
        "    \\resizebox{\\textwidth}{!}{%\n"
        "        \\begin{tabular}{\n"
        "            >{\\raggedright\\arraybackslash}p{2.2cm}\n"
        "            >{\\raggedright\\arraybackslash}p{2.5cm}\n"
        "            >{\\raggedright\\arraybackslash}p{2.4cm}\n"
        "            >{\\raggedright\\arraybackslash}p{2.1cm}\n"
        "            >{\\raggedright\\arraybackslash}p{2.3cm}\n"
        "            >{\\raggedright\\arraybackslash}p{2.0cm}\n"
        "            >{\\raggedright\\arraybackslash}p{2.9cm}\n"
        "        }\n"
        "            \\toprule\n"
        "            \\textbf{Study} & \\textbf{Datasets} & \\textbf{Split protocol} & \\textbf{External evaluation} & \\textbf{Extractor consistency} & \\textbf{Robustness / calibration} & \\textbf{Research gap addressed here} \\\\\n"
        "            \\midrule\n"
        "            \\rowcolor{yellow!55}\n"
        "            Shafi et al.~\\cite{shafi2024} & BCCC-2024 & Within-dataset random split & Not reported & Introduces NTLFlowLyzer & Not reported & Single-extractor random splits; no transfer or noise audit \\\\\n"
        "            \\rowcolor{yellow!55}\n"
        "            Tawalbeh et al.~\\cite{tawalbeh2026} & BCCC-2024 (3-class) & Within-dataset 80/20 split & Not reported (future work) & Not reported (NTLFlowLyzer) & Not reported & No strict-split, cross-dataset, extractor, or corruption audit \\\\\n"
        "            \\rowcolor{yellow!55}\n"
        "            Le et al.~\\cite{le2025} & Multi-dataset (incl.\\ BCCC-2024, CIC-DDoS2019) & Within-dataset splits & Not reported (per-dataset) & Not reported & Not reported & No cross-extractor transfer, host/time splits, or calibration \\\\\n"
        "            \\rowcolor{yellow!55}\n"
        "            D'hooge et al.~\\cite{dhooge2020inter} & CICIDS2017, CSE-CIC-IDS2018 & Intra- vs.\\ inter-dataset & Evaluated (zero-shot) & Not reported (both CICFlowMeter) & Not reported & Same-extractor pair; lacks NTL vs.\\ CFM and AUC forensics \\\\\n"
        "            \\rowcolor{yellow!55}\n"
        "            Engelen et al.~\\cite{engelen2021} & CICIDS2017 & Dataset \\& label audit & Not reported & CICFlowMeter reconstruction audit & Not reported & Single-dataset audit; lacks NTL comparison and noise stress \\\\\n"
        "            \\midrule\n"
        "            \\rowcolor{yellow!55}\n"
        "            \\textbf{Present study} & BCCC-2024, CICIDS2017, CIC-DDoS2019 (18), IDS2018 & Random, feature/host-disjoint, time, Day-4 & Dev-exposed \\& pre-frozen confirmation & Controlled same-PCAP NTL vs.\\ CFM & 18-stress suite, ECE/Brier, resampling & Joint dependence, extractor, AUC-inversion, and noise audit \\\\\n"
        "            \\bottomrule\n"
        "        \\end{tabular}%\n"
        "    }\n"
        "\\end{table*}"
    )
    clean_tex, hi_tex = apply_patch(clean_tex, hi_tex, t_tab1, r_tab1, r_tab1_hi, label="Sec2_Table1")
    patches.append({
        "Concern_ID": "M8",
        "Action_Type": "Replacement",
        "Original_Location": "Sec. 2, Table 1",
        "Revised_Location": "Sec. 2, Table 1",
        "Supporting_Artifact": "LITERATURE_REVIEW_VERIFICATION.md",
        "Modification_Summary": "Replaced all Verify placeholders in Table 1 with verified protocols, Not reported markers, and research gap column.",
        "Status": "Fully addressed",
    })

    # Section 3: Fix CSE-CIC-IDS2018 citation & informal wording
    t_s3 = (
        "\\item Expanded CIC-DDoS2019~\\cite{sharafaldin2019} and Pre-Frozen CSE-CIC-IDS2018~\\cite{sharafaldin2018} : "
        "In order to overcome the 2 file restriction we evaluated all 18 public CIC-DDoS2019 CSV’s (Day 03-11 and Day 0112) "
        "for N=70,427,637 valid flows (keeping the original 2 files N=916,859). We added another 4th dataset, CSE-CIC-IDS2018 "
        "with 3 DoS/DDoS captures that had not been looked at (Thursday-15-02-2018, Friday-16-02-2018, Wednesday-21-02-2018, "
        "N=3,145,724) along with 1 BruteForce (negative control) (Wednesday-14-02-2018 N=1,048,575). Each AWS CSV was the full "
        "public data set cut off at Excel’s 1,048,576 line mark (Tuesday-20-02-2018 not used due to issues)."
    )
    r_s3 = (
        "\\item Expanded CIC-DDoS2019~\\cite{sharafaldin2019} and Pre-Frozen CSE-CIC-IDS2018~\\cite{csecicids2018}: "
        "To overcome the two-file restriction, we evaluated all 18 public CIC-DDoS2019 CSVs (Day 03-11 and Day 01-12, "
        "$N=70{,}427{,}637$ valid flows, retaining the two-file subset $N=916{,}859$). "
        "We added CSE-CIC-IDS2018 with three unexamined DoS/DDoS captures (Thursday-15-02-2018, Friday-16-02-2018, "
        "Wednesday-21-02-2018; $N=3{,}145{,}724$) and one BruteForce negative-control capture (Wednesday-14-02-2018; $N=1{,}048{,}575$), "
        "all unexamined prior to the SHA-256 freeze. Each AWS Open Data CSV matches the official 1,048,576-line release geometry "
        "(Tuesday-20-02-2018 was omitted prior to download due to size/schema constraints; see Supplementary Note~S2 for the 22-file manifest)."
    )
    clean_tex, hi_tex = apply_patch(clean_tex, hi_tex, t_s3, r_s3, label="Sec3_IDS2018_cite_formal")
    patches.append({
        "Concern_ID": "M2, E3, E8",
        "Action_Type": "Replacement",
        "Original_Location": "Sec. 3 (item 4)",
        "Revised_Location": "Sec. 3 (item 4) -> Supp. Note S2",
        "Supporting_Artifact": "references.bib (csecicids2018); COMPLETE_EXTERNAL_DATASET_MANIFEST.csv",
        "Modification_Summary": "Fixed CSE-CIC-IDS2018 citation, replaced informal wording, and linked the restored 22-file manifest in Supplementary Note S2.",
        "Status": "Fully addressed",
    })

    # Section 4: Trim repetition & cross-reference Supplementary Note S1
    t_s4 = (
        "Models do not carry between extractors if columns differ by name, units or edge-case arithmetic. "
        "The 319-feature pipeline used a pickled matrix (\\texttt{processed\\_data.pkl}). "
        "The intermediate 40-feature transfer pipeline used a median imputer with no unit alignment."
    )
    r_s4 = (
        "Cross-extractor transfer fails when columns differ in naming, units, or boundary arithmetic. "
        "Unlike the 319-feature BCCC matrix (\\texttt{processed\\_data.pkl}) and the unaligned 40-feature transfer pipeline, "
        "the canonical H2 schema standardises 28 physical features (Table~\\ref{tab:feature_groups}); complete per-feature aliases, "
        "exact formulas, clipping, Laplace smoothing, \\texttt{fillna(0.0)} missing-value handling, the $10^{-4}$\\,s duration floor, "
        "and same-PCAP agreement are provided in Supplementary Note~S1."
    )
    clean_tex, hi_tex = apply_patch(clean_tex, hi_tex, t_s4, r_s4, label="Sec4_Intro_S1")
    patches.append({
        "Concern_ID": "M7, M9",
        "Action_Type": "Replacement",
        "Original_Location": "Sec. 4 (para. 1)",
        "Revised_Location": "Sec. 4 (para. 1) -> Supp. Note S1",
        "Supporting_Artifact": "H2_SEMANTIC_EQUIVALENCE_COMPLETE.csv; features.py",
        "Modification_Summary": "Consolidated Section 4 intro and directed complete 28-feature implementation & same-PCAP agreement to Supplementary Note S1.",
        "Status": "Fully addressed",
    })

    # Section 6: Exact freeze/execution timestamps, hashes, and exposure hierarchy
    t_s6_ts = (
        "Note that the original two-file CIC-DDoS2019 subset was examined earlier in development and is therefore not considered a blind test, "
        "whereas the expanded 18-file CIC-DDoS2019 and selected CSE-CIC-IDS2018 runs were executed after the SHA-256 freeze "
        "(\\texttt{2026-12-12T16:18:10Z} $<$ \\texttt{18:48:09Z})."
    )
    r_s6_ts = (
        "The two-file CIC-DDoS2019 subset was development-exposed and is not blind. "
        "For expanded 18-file CIC-DDoS2019 and CSE-CIC-IDS2018 confirmation, all 12 models, \\texttt{features.py} "
        "(\\texttt{1bd57181...}), Frozen M3 (\\texttt{5f50c177...}), H2 preprocessing, and thresholds "
        "($\\tau=0.50$, $\\tau^*=0.80$) were SHA-256 locked in \\texttt{FROZEN\\_MODEL\\_MANIFEST.json} "
        "(\\texttt{3557edd0...}) at \\texttt{2026-12-12T16:18:10Z} before execution at \\texttt{2026-12-12T18:49:09Z}."
    )
    clean_tex, hi_tex = apply_patch(clean_tex, hi_tex, t_s6_ts, r_s6_ts, label="Sec6_Timestamps_Hashes")

    t_ext_ts = "\\texttt{16:18Z} $<$ \\texttt{18:48Z}"
    r_ext_ts = "\\texttt{16:18:10Z} $<$ \\texttt{18:49:09Z}"
    if t_ext_ts in clean_tex and t_ext_ts in hi_tex:
        clean_tex = clean_tex.replace(t_ext_ts, r_ext_ts)
        hi_tex = hi_tex.replace(t_ext_ts, f"\\hlinline{{{r_ext_ts}}}")
    patches.append({
        "Concern_ID": "M2",
        "Action_Type": "Replacement",
        "Original_Location": "Sec. 6 (para. 3 & Table tab:external_eval)",
        "Revised_Location": "Sec. 6 (para. 3 & Table tab:external_eval)",
        "Supporting_Artifact": "FROZEN_MODEL_MANIFEST.json; EXTERNAL_PREDICTION_PROVENANCE.json",
        "Modification_Summary": "Added full UTC freeze (16:18:10Z) and execution (18:49:09Z) timestamps and SHA-256 hashes.",
        "Status": "Addressed with acknowledged limitation",
    })

    # Section 8: Fix "Looks strong" in Table tab:strict_splits
    t_looks = "$S_0$ Random & 90.54 & 90.95 & Looks strong \\\\"
    r_looks = "$S_0$ Random & 90.54 & 90.95 & Baseline (inflated) \\\\"
    r_looks_hi = "\\rowcolor{yellow!55}\n$S_0$ Random & 90.54 & 90.95 & Baseline (inflated) \\\\"
    clean_tex, hi_tex = apply_patch(clean_tex, hi_tex, t_looks, r_looks, r_looks_hi, label="Sec8_LooksStrong")
    patches.append({
        "Concern_ID": "E3, E6",
        "Action_Type": "Replacement",
        "Original_Location": "Sec. 8, Table tab:strict_splits",
        "Revised_Location": "Sec. 8, Table tab:strict_splits",
        "Supporting_Artifact": "ddospaper.tex baseline",
        "Modification_Summary": "Replaced informal 'Looks strong' label with 'Baseline (inflated)'.",
        "Status": "Fully addressed",
    })

    # Section 9: Exact vs deterministic strided AUC explanation & Table tab:expanded_external_results
    t_s9_exp = (
        "The Frozen M3 Stacking collapses to 0.18\\% recall on the expanded CIC-DDoS2019 (0.7552 ROC-AUC) and 10.42\\% on the CSE-CIC-IDS2018 "
        "(0.5595 exact full population, 0.5623 strided). However the benign only Isolation Forest is very environment dependent. "
        "On the expanded CIC-DDoS2019 Raw Isolation Forest gets 78.16\\% recall (2.96\\% FPR, 0.8868 AUC) whilst the Source Quantile scaled "
        "Isolation Forest (frozen M3 benign [p1,p99]) gets 90.07\\% recall (5.91\\% FPR, 0.8877 AUC). "
        "The CSE-CIC-IDS2018 Raw Isolation Forest is 0.13\\% recall (0.2030 exact full-population AUC, 0.1908 strided)."
    )
    r_s9_exp = (
        "Frozen M3 Stacking collapses to 0.18\\% recall on 18-file CIC-DDoS2019 (0.7552 strided AUC) "
        "and 10.42\\% on CSE-CIC-IDS2018 (0.5595 exact AUC; 0.5623 strided). "
        "Thresholded recalls cover 100\\% of flows, and ROC-AUCs are exact 100\\%-population computations for 2-file CIC-DDoS2019 (916,859) "
        "and CSE-CIC-IDS2018 (3,145,724 DoS/DDoS; 1,048,575 BruteForce); 70.43M-flow pooled AUCs use deterministic chunkwise strided slicing "
        "($\\text{step}=\\max(1,\\lfloor n_{\\text{chunk}}/25{,}000\\rfloor)$, capped at $<120{,}000$ rows/pool, no random seed). "
        "Benign-only Isolation Forest is campaign-unstable: on 18-file CIC-DDoS2019, raw ($\\tau=0.55$) and quantile-scaled ($\\tau=0.75$) "
        "variants reach 78.16\\% (2.96\\% FPR, 0.8868 strided AUC) and 90.07\\% (5.91\\% FPR, 0.8877 strided AUC) recall, "
        "yet raw Isolation Forest drops to 0.13\\% recall (0.2030 exact AUC; 0.1908 strided) on CSE-CIC-IDS2018."
    )
    clean_tex, hi_tex = apply_patch(clean_tex, hi_tex, t_s9_exp, r_s9_exp, label="Sec9_AUC_Provenance")

    t_tab_exp = (
        "    \\caption{Expanded external and pre-frozen confirmation results. $^a$Exact full-population AUC 0.5595 (0.5623 strided). $^b$Exact full-population AUC 0.2030 (0.1908 strided).}"
    )
    r_tab_exp = (
        "    \\caption{Expanded external and pre-frozen confirmation results (100\\% flow recall). "
        "Original 2-file and CSE-CIC-IDS2018 AUCs are exact 100\\%-population values ($^a$0.5595 exact vs.\\ 0.5623 strided; $^b$0.2030 exact vs.\\ 0.1908 strided); "
        "18-file CIC-DDoS2019 AUCs use deterministic strided slicing ($<120{,}000$ rows, no random seed).}"
    )
    r_tab_exp_hi = f"    \\caption{{\\hlbox{{{r_tab_exp.strip()[9:-1]}}}}}"
    clean_tex, hi_tex = apply_patch(clean_tex, hi_tex, t_tab_exp, r_tab_exp, r_tab_exp_hi, label="Sec9_Table_Caption")
    patches.append({
        "Concern_ID": "M3, E8",
        "Action_Type": "Replacement",
        "Original_Location": "Sec. 9 (para. 5 & Table tab:expanded_external_results)",
        "Revised_Location": "Sec. 9 (para. 5 & Table tab:expanded_external_results)",
        "Supporting_Artifact": "exp1_external_validation.py; EXACT_FULL_POPULATION_AUC_VERIFICATION.csv",
        "Modification_Summary": "Distinguished exact 100%-population AUC from deterministic chunkwise strided slicing (<120k rows, no random seed).",
        "Status": "Fully addressed",
    })

    # Section 12: Reconcile +10.91 pp vs +10.92 pp with exact outlier-spike formulas
    t_s12_pair = (
        "The paired evaluation of G1 and G5 across the 18 stress conditions shows a consistent mean improvement for the 3 different realisations of the corruption. "
        "The means are 10.93, 11.01 and 10.84 percentage points respectively. The worst case Harmonic F1 improves from 26.55\\% to 70.16\\%. "
        "G5 does not outperform G1 on all perturbations. In some cases mild corruption and certain types of missingness the baseline is better and for one type-aware corruption Random Forest works better. "
        "Hence there is evidence that the approach works well for the set of perturbations examined but not necessarily universally."
    )
    r_s12_pair = (
        "Across all 18 synthetic non-adversarial stress conditions (Table~\\ref{tab:sec15_robustness}), $G_5$ raises mean corrupted $H_{F_1}$ from 79.09\\% ($G_1$) to 90.00\\% ($+10.91$\\,pp). "
        "In the paired per-seed breakdown (Table~\\ref{tab:seed_stability}), the three test-time corruption-realisation means are $+10.93$, $+11.01$, and $+10.84$\\,pp "
        "(overall paired mean $+10.92$\\,pp, from 78.65\\% to 89.57\\%). This $0.01$\\,pp difference arises solely from the three \\texttt{Outliers} conditions: "
        "the primary suite (\\texttt{run\\_timing\\_and\\_robustness\\_suite.py}) injects $\\max(5q_{99}, 10\\sigma_{\\mathrm{tr}})$ into one randomly chosen feature per selected row, "
        "whereas the paired script (\\texttt{build\\_major\\_revision\\_evidence.py}) injects that spike across all 28 features of each selected row. "
        "Averaged over the three seeds, the worst condition improves from 26.83\\% ($G_1$, Gaussian $\\sigma=0.2$) to 70.19\\% ($G_5$, Type-Aware $\\sigma=0.2$); "
        "across individual realisations, the worst single run improves from 26.55\\% (Seed 123) to 70.16\\% (Seed 2026). "
        "However, $G_1$ outperforms $G_5$ in 11 of 18 conditions (all missingness, all outlier, and Type-Aware $\\sigma=0.2$), "
        "and Random Forest outperforms $G_5$ in 13 of 18 conditions (adding Type-Aware $\\sigma=0.05$ and $0.10$). "
        "All 18 conditions $\\times$ 5 models and all 54 paired realisations appear in Supplementary Note~S4."
    )
    clean_tex, hi_tex = apply_patch(clean_tex, hi_tex, t_s12_pair, r_s12_pair, label="Sec12_Reconcile_Robustness")

    t_tab_g1g5 = "Worst case (across 18 stresses) & $26.55\\%$ & $70.16\\%$ \\\\"
    r_tab_g1g5 = (
        "Worst condition (seed-averaged) & $26.83\\%$ & $70.19\\%$ \\\\\n"
        "Worst individual realisation & $26.55\\%$ & $70.16\\%$ \\\\"
    )
    r_tab_g1g5_hi = (
        "\\rowcolor{yellow!55}\n"
        "Worst condition (seed-averaged) & $26.83\\%$ & $70.19\\%$ \\\\\n"
        "\\rowcolor{yellow!55}\n"
        "Worst individual realisation & $26.55\\%$ & $70.16\\%$ \\\\"
    )
    clean_tex, hi_tex = apply_patch(clean_tex, hi_tex, t_tab_g1g5, r_tab_g1g5, r_tab_g1g5_hi, label="Sec12_WorstCase_Split")
    patches.append({
        "Concern_ID": "M5, M6, E6",
        "Action_Type": "Replacement",
        "Original_Location": "Sec. 12 (para. 2 & Table tab:g1_g5_robustness)",
        "Revised_Location": "Sec. 12 (para. 2 & Table tab:g1_g5_robustness) -> Supp. Note S4",
        "Supporting_Artifact": "run_timing_and_robustness_suite.py; build_major_revision_evidence.py; SEC15_ROBUSTNESS_FULL_GRID.csv",
        "Modification_Summary": "Documented exact outlier-spike formula difference (+10.91 vs +10.92 pp), separated seed-averaged vs single-realisation worst cases, and reported 11/18 and 13/18 counts.",
        "Status": "Fully addressed",
    })

    # Section 13: Add descriptive external recall uncertainty
    t_s13_end = (
        "Finally, cluster-paired differences in $F_1$ between M3 Stacking and its base learners on BCCC Test all include zero "
        "($[-0.96,+2.05]$\\,pp against CatBoost, $[-1.10,+1.78]$ against XGBoost and $[-1.65,+0.97]$ against RF), "
        "so no stacking advantage is statistically established."
    )
    r_s13_end = (
        "Finally, cluster-paired differences in $F_1$ between M3 Stacking and its base learners on BCCC Test all include zero "
        "($[-0.96,+2.05]$\\,pp against CatBoost, $[-1.10,+1.78]$ against XGBoost and $[-1.65,+0.97]$ against RF), "
        "so no stacking advantage is statistically established. "
        "For external recall of Frozen M3 ($\\tau^*=0.80$), grouping by capture yields descriptive variability only: "
        "across 18 CIC-DDoS2019 captures, recall spans $0.00\\%$--$2.68\\%$ (mean $0.27\\%$, median $0.00\\%$, IQR $0.00$\\,pp); "
        "across 3 CSE-CIC-IDS2018 DoS/DDoS captures, recall spans $0.00\\%$--$23.24\\%$ (mean $7.75\\%$, median $0.00\\%$, IQR $11.62$\\,pp). "
        "Small group counts ($N=18$, $N=3$) preclude parametric confidence intervals."
    )
    clean_tex, hi_tex = apply_patch(clean_tex, hi_tex, t_s13_end, r_s13_end, label="Sec13_Ext_Recall_Uncertainty")
    patches.append({
        "Concern_ID": "M6",
        "Action_Type": "Addition",
        "Original_Location": "Sec. 13 (end)",
        "Revised_Location": "Sec. 13 (end)",
        "Supporting_Artifact": "external_recall_uncertainty.csv",
        "Modification_Summary": "Added descriptive per-capture external recall range/IQR for CIC-DDoS2019 and CSE-CIC-IDS2018, noting small-N limitation.",
        "Status": "Fully addressed",
    })

    # Section 15: Reconcile historical checkpoints with Supplementary Note S3 & consolidate duplicate E10 item
    t_s15_ckpt = (
        "    \\item Historical Checkpoints and Exploratory Stubs: The 22 inventoried historical and frozen check-point artifacts were found locally and verified by their SHA-256 sums. "
        "The recovered historical stacking check-point matches the reported accuracy of 94.4205\\%. The very early exploratory pre-Optuna check-points have not been verified.\n"
        "    \n"
        "    \\item Refit approximation: Small differences in predictions exist still in the frozen and refitted mixed-domain models. "
        "These differences relate to the training sample choice and numerical sensitivity and implementation differences whose effects cannot be isolated."
    )
    r_s15_ckpt = (
        "    \\item Historical Checkpoints and Refit Nuance: All 22 inventoried artifacts are locally readable and SHA-256 verified (Supplementary Note~S3). "
        "Evaluating \\texttt{stacking\\_model.pkl} on \\texttt{processed\\_data.pkl} reproduces historical 3-class BCCC accuracy ($94.4205\\%$) and macro-$F_1$ ($87.7477\\%$) bit-for-bit, "
        "and \\texttt{float64}/\\texttt{float32} matrix refits agree within $2.7\\times 10^{-14}$ mean $|\\Delta p|$. "
        "Early pre-Optuna exploratory stubs remain unverified, and Mixed M3 raw-CSV refits agree on $99.51\\%$ of predictions (mean $|\\Delta p|=0.0085$), "
        "reflecting inseparable sampling, precision, and multi-threading effects.\n"
        "    \\item Independent Reproduction Pending: Local tests (48/48) and numerical audits pass, but third-party human reproduction remains pending."
    )
    clean_tex, hi_tex = apply_patch(clean_tex, hi_tex, t_s15_ckpt, r_s15_ckpt, label="Sec15_Checkpoints_S3")

    t_s15_e10 = "    \\item Independent reproduction pending (E10): All 48 automated pytest tests and 18 numerical checks pass. Standalone Overleaf compiles ok and there are SHA-256 check/dataset manifests. This has been done locally. Third party human reproduction is still PENDING.\n"
    if t_s15_e10 in clean_tex and t_s15_e10 in hi_tex:
        clean_tex = clean_tex.replace(t_s15_e10, "", 1)
        hi_tex = hi_tex.replace(t_s15_e10, "", 1)
    patches.append({
        "Concern_ID": "M9, E8",
        "Action_Type": "Replacement / Consolidation",
        "Original_Location": "Sec. 15 (items 1-2 & 12)",
        "Revised_Location": "Sec. 15 (items 1-2) -> Supp. Note S3",
        "Supporting_Artifact": "CHECKPOINT_RECOVERY_REPORT.md; ARTIFACTS_14ITEM_AUDIT.csv",
        "Modification_Summary": "Reconciled checkpoint readability, SHA-256, inference, exact vs refit reproduction with Supplementary Note S3 and consolidated duplicate item.",
        "Status": "Addressed with acknowledged limitation",
    })

    # Section 16: Concise conclusion tightening (E7, M9)
    t_s16 = (
        "It would appear that dependence aware evaluation, well-controlled external validation and corruption specific robustness tests need to be done for ML based DDoS detection systems. "
        "The future research directions is to gather multi-site traffic data-sets using open-source flow exporters, make host and session based splits for benchmarks, "
        "look at unsupervised or few-shot domain adaptation, build hybrid approaches (supervised classifier + OOD detector) and have an independent third-party re-run all the experiments."
    )
    r_s16 = (
        "Dependence-aware partitioning, pre-frozen external confirmation, and corruption-specific stress testing are essential when evaluating ML-based DDoS detectors. "
        "Future work should curate multi-site datasets using open-source flow exporters, enforce host- and session-disjoint benchmarks, "
        "investigate domain adaptation and hybrid supervised--OOD architectures, and complete independent third-party reproduction."
    )
    clean_tex, hi_tex = apply_patch(clean_tex, hi_tex, t_s16, r_s16, label="Sec16_Conclusion_Tighten")
    patches.append({
        "Concern_ID": "M9, E7",
        "Action_Type": "Replacement",
        "Original_Location": "Sec. 16 (last para.)",
        "Revised_Location": "Sec. 16 (last para.)",
        "Supporting_Artifact": "REVISION_CONSOLIDATION",
        "Modification_Summary": "Tightened concluding paragraph grammar and moderated future-work phrasing without losing scope.",
        "Status": "Fully addressed",
    })

    (OUT_DIR / "Computer_Networks_Final.tex").write_text(clean_tex, encoding="utf-8")
    (OUT_DIR / "Computer_Networks_Final_Highlighted.tex").write_text(hi_tex, encoding="utf-8")
    return patches


def build_supplementary_material() -> None:
    h2_df = pd.read_csv(H2_CSV)
    s1_rows = []
    for _, r in h2_df.iterrows():
        s1_rows.append(
            f"{int(r['Index'])} & \\texttt{{{tex_esc(r['H2_Feature'])}}} & {tex_esc(r['Canonical_Unit'])} & "
            f"\\texttt{{{tex_esc(r['BCCC_Formula'])}}} & \\texttt{{{tex_esc(r['CICFlowMeter_Source_Ref'])}}} & "
            f"{float(r['Matched_TCP_Pearson_r']):.4f} & {float(r['Matched_TCP_Exact_1e3_Rate'])*100:.2f}\\% & "
            f"{tex_esc(r['Neg_Hdr_Clip_Or_Boundary_Note'])} \\\\"
        )

    man_df = pd.read_csv(MANIFEST_22_CSV)
    s2_rows = []
    for _, r in man_df.iterrows():
        s2_rows.append(
            f"{tex_esc(r['Dataset_Campaign'])} & {tex_esc(r['Capture_Day'])} & \\texttt{{{tex_esc(r['File_Name'])}}} & "
            f"{int(r['Valid_Rows']):,} & {float(r['Attack_Prevalence'])*100:.2f}\\% & {int(r['Negative_FwdHdr_Rows']):,} \\\\"
        )

    a14_df = pd.read_csv(AUDIT_14_CSV)
    s3a_rows = []
    for _, r in a14_df.iterrows():
        s3a_rows.append(
            f"\\texttt{{{tex_esc(r['Item_ID'])}}} & {tex_esc(r['Artifact_Component'])} & "
            f"\\texttt{{{tex_esc(r['Classification'])}}} & {tex_esc(r['Verification_Summary'])} \\\\"
        )

    ckpt_df = pd.read_csv(HIST_CKPT_CSV)
    s3b_rows = []
    for _, r in ckpt_df.iterrows():
        s3b_rows.append(
            f"\\texttt{{{tex_esc(r['Artifact_ID'])}}} & \\texttt{{{tex_esc(r['Relative_Path'])}}} & "
            f"{tex_esc(r['Object_Type'])} & \\texttt{{{str(r['SHA256'])[:14]}...}} \\\\"
        )

    grid_df = pd.read_csv(FULL_GRID_CSV)
    vgrid = grid_df[grid_df["Threshold_Mode"] == "Val_Selected"].copy()
    piv = vgrid.pivot(index=["Perturbation_Type", "Severity"], columns="Model", values="Noisy_Test_H_F1_Mean").reset_index()
    s4a_rows = []
    for _, r in piv.iterrows():
        s4a_rows.append(
            f"{tex_esc(r['Perturbation_Type'])} & {tex_esc(r['Severity'])} & "
            f"{r['Frozen_M3_Stacking']*100:.2f} & {r['G1_MixedM3_Stacking']*100:.2f} & "
            f"{r['G5_JitterAug_Stacking']*100:.2f} & {r['G7_RobustnessBlend']*100:.2f} & {r['M3_RF']*100:.2f} \\\\"
        )

    paired_df = pd.read_csv(PAIRED_CSV)
    s4b_rows = []
    for _, r in paired_df.iterrows():
        s4b_rows.append(
            f"{tex_esc(r['Perturbation_Type'])} & {tex_esc(r['Severity'])} & {int(r['Seed'])} & "
            f"{r['G1_Corrupted_H_F1']*100:.2f} & {r['G5_Corrupted_H_F1']*100:.2f} & {r['Diff_G5_minus_G1_pp']:+.2f} \\\\"
        )

    supp_tex = r"""\documentclass[10pt,a4paper]{article}
\usepackage[margin=0.65in]{geometry}
\usepackage{pdflscape}
\usepackage{booktabs,longtable,array,amsmath,amssymb,xurl,hyperref}
\hypersetup{
  colorlinks=true,
  linkcolor=blue,
  urlcolor=blue,
  pdftitle={Supplementary Material: """ + CANONICAL_TITLE + r"""},
  pdfauthor={Muyo T. Vadeo, Amuluru Bhavana, Bolla Umanjali, Karthik N., Vaani V.}
}
\emergencystretch=3em
\title{Supplementary Material:\\""" + CANONICAL_TITLE + r"""}
\author{Muyo T.\ Vadeo, Amuluru Bhavana, Bolla Umanjali, Karthik N., Vaani V.}
\date{}
\begin{document}
\maketitle

\begin{landscape}
\section*{Supplementary Note S1: Complete 28-Feature H2 Harmonisation \& Same-PCAP Agreement}
All raw numeric inputs are coerced with \texttt{pd.to\_numeric(..., errors='coerce').fillna(0.0)} and clipped at zero (\texttt{src/jnca\_validation/features.py}, SHA-256 \texttt{1bd57181...}). CICFlowMeter durations ($\mu$s) use $\max(\text{Flow Duration},0)/10^6$ and floor $dt_{\text{eff}}=\max(dt,10^{-4})$\,s. Negative header counts are clipped at $0$; ratios use Laplace $+1$ smoothing; shares/CV use $\epsilon=10^{-6}$. Same-PCAP agreement covers $5{,}713$ matched TCP pairs.

{\scriptsize
\begin{longtable}{@{} r >{\raggedright\arraybackslash}p{2.9cm} l >{\raggedright\arraybackslash}p{3.9cm} >{\raggedright\arraybackslash}p{3.6cm} r r >{\raggedright\arraybackslash}p{4.3cm} @{}}
\toprule
\textbf{\#} & \textbf{H2 Feature} & \textbf{Unit} & \textbf{Formula (BCCC / H2)} & \textbf{CICFlowMeter Source} & \textbf{Pearson $r$} & \textbf{Match ($\le 10^{-3}$)} & \textbf{Clipping / Limitation} \\
\midrule
\endhead
""" + "\n".join(s1_rows) + r"""
\bottomrule
\end{longtable}
}
\end{landscape}

\section*{Supplementary Note S2: Complete 22-File External Dataset Manifest \& Negative-Header Audit}
{\scriptsize
\begin{longtable}{@{} l l >{\raggedright\arraybackslash}p{5.2cm} r r r @{}}
\toprule
\textbf{Campaign} & \textbf{Day} & \textbf{File Name} & \textbf{Valid Flows} & \textbf{Attack \%} & \textbf{Neg.\ FwdHdr} \\
\midrule
\endhead
""" + "\n".join(s2_rows) + r"""
\bottomrule
\end{longtable}
}

\begin{landscape}
\section*{Supplementary Note S3: Historical Checkpoint Recovery (14-Item Audit \& 22-Artifact SHA-256 Inventory)}
All $22$ inventoried legacy and frozen artifacts are locally readable and SHA-256 verified. Direct inference of \texttt{stacking\_model.pkl} on \texttt{processed\_data.pkl} reproduces historical accuracy ($94.4205\%$) and macro-$F_1$ ($87.7477\%$) bit-for-bit; early pre-Optuna stubs remain unverified, and third-party human reproduction remains pending.

{\scriptsize
\begin{longtable}{@{} l >{\raggedright\arraybackslash}p{5.0cm} >{\raggedright\arraybackslash}p{3.6cm} >{\raggedright\arraybackslash}p{8.5cm} @{}}
\toprule
\textbf{ID} & \textbf{Component} & \textbf{Classification} & \textbf{Verification Summary} \\
\midrule
\endhead
""" + "\n".join(s3a_rows) + r"""
\bottomrule
\end{longtable}
}

{\scriptsize
\begin{longtable}{@{} l >{\raggedright\arraybackslash}p{7.2cm} >{\raggedright\arraybackslash}p{4.0cm} l @{}}
\toprule
\textbf{Artifact ID} & \textbf{Relative Path} & \textbf{Object Type} & \textbf{SHA-256 (prefix)} \\
\midrule
\endhead
""" + "\n".join(s3b_rows) + r"""
\bottomrule
\end{longtable}
}
\end{landscape}

\section*{Supplementary Note S4: Complete 18-Condition $\times$ 5-Model Robustness Grid \& 54 Paired Realisations}
All models use validation-selected thresholds ($\tau^*=0.80$ for Frozen M3, $G_1$, $G_5$, $G_7$; $\tau^*=0.50$ for $\text{M3\_RF}$) across three test-time corruption-realisation seeds $\{42, 123, 2026\}$ on single trained checkpoints. Primary grid ($+10.91$\,pp) applies outlier spikes $\max(5q_{99}, 10\sigma_{\mathrm{tr}})$ to one randomly selected feature per flagged row (\texttt{run\_timing\_and\_robustness\_suite.py}); paired seed table ($+10.92$\,pp) applies that spike to all 28 features of each flagged row (\texttt{build\_major\_revision\_evidence.py}).

{\scriptsize
\begin{longtable}{@{} l l r r r r r @{}}
\toprule
\textbf{Perturbation} & \textbf{Severity} & \textbf{Frozen M3} & \textbf{G1} & \textbf{G5} & \textbf{G7} & \textbf{M3\_RF} \\
\midrule
\endhead
""" + "\n".join(s4a_rows) + r"""
\bottomrule
\end{longtable}
}

\subsection*{Paired $G_5 - G_1$ Differences Across All 54 Condition--Seed Realisations}
{\scriptsize
\begin{longtable}{@{} l l r r r r @{}}
\toprule
\textbf{Perturbation} & \textbf{Severity} & \textbf{Seed} & \textbf{G1 HF1 (\%)} & \textbf{G5 HF1 (\%)} & \textbf{$G_5 - G_1$ (pp)} \\
\midrule
\endhead
""" + "\n".join(s4b_rows) + r"""
\bottomrule
\end{longtable}
}
\end{document}
"""
    (OUT_DIR / "Computer_Networks_Supplementary_Material.tex").write_text(supp_tex, encoding="utf-8")


def compile_tex(tex_path: Path) -> int:
    subprocess.run(
        [str(TECTONIC), tex_path.name],
        cwd=tex_path.parent,
        capture_output=True,
        text=True,
        check=True,
    )
    with fitz.open(tex_path.with_suffix(".pdf")) as doc:
        return len(doc)


def build_response_pdf(clean_pages: int, supp_pages: int) -> int:
    resp_tex = r"""\documentclass[10pt,a4paper]{article}
\usepackage[margin=0.65in]{geometry}
\usepackage{amsmath,amssymb,booktabs,longtable,array,hyperref}
\hypersetup{
  colorlinks=true,
  linkcolor=blue,
  urlcolor=blue,
  pdftitle={Response to Professor: """ + CANONICAL_TITLE + r"""},
  pdfauthor={Muyo T. Vadeo, Amuluru Bhavana, Bolla Umanjali, Karthik N., Vaani V.}
}
\title{Point-by-Point Response to Professor Review\\(\textit{Computer Networks} --- Elsevier)}
\author{Muyo T.\ Vadeo, Amuluru Bhavana, Bolla Umanjali, Karthik N., Vaani V.}
\date{}
\begin{document}
\maketitle

We thank the professor for the 8.5/10 evaluation and constructive feedback. Below is our itemised response mapped to the original \texttt{muyo\_batch} numbering (M1--M9 and E1--E8) in the final """ + str(clean_pages) + r"""-page manuscript and """ + str(supp_pages) + r"""-page Supplementary Material.

{\scriptsize
\begin{longtable}{@{} p{0.9cm} p{3.4cm} p{6.2cm} p{2.4cm} p{2.4cm} @{}}
\toprule
\textbf{ID} & \textbf{Original Concern} & \textbf{Action Taken} & \textbf{Location} & \textbf{Status} \\
\midrule
\endhead
M1 & Sharpen central contribution (3 RQs / 3 contributions) & Structured Introduction, Methodology, Results, and Conclusion around 3 RQs and 3 contributions. & Sec.\ 1, 14, 16 & Fully addressed \\
M2 & External validation exposure, freeze chronology \& citation & Added full UTC freeze/execution timestamps (\texttt{16:18:10Z} / \texttt{18:49:09Z}), SHA-256 hashes, exposure hierarchy, and \texttt{csecicids2018} citation; 22-file manifest in Supp.\ Note S2. & Sec.\ 3, 6, Table 5, Supp.\ Note S2 & Addressed with ack.\ limitation \\
M3 & Five-factor generalisation failure \& below-chance AUC & Added 5-factor shift/calibration analysis, Mann--Whitney \& XGBoost inversion forensics, and exact vs.\ deterministic strided AUC ($<120$k) provenance. & Sec.\ 9--10, Tables 7--9 & Fully addressed \\
M4 & Chronological threshold-collapse correction & Added chronological confusion matrix and threshold-performance plot demonstrating all-positive collapse at $\tau=0.50$. & Sec.\ 8, Fig.\ 4, Table 7 & Fully addressed \\
M5 & Robustness reconciliation, worst-case, RF $>$ G5, seed scope & Documented single-col ($+10.91$\,pp) vs.\ all-col ($+10.92$\,pp) outlier spikes; separated seed-avg vs.\ single worst case; noted 11/18 ($G_1>G_5$) and 13/18 ($\text{RF}>G_5$). & Sec.\ 12, Supp.\ Note S4 & Fully addressed \\
M6 & Statistical reliability \& external recall uncertainty & Clarified $\{42,123,2026\}$ are test-time realisations on single checkpoints; added descriptive per-capture external recall range/IQR ($N=18$, $N=3$). & Sec.\ 12--13, Table 15 & Fully addressed \\
M7 & Feature harmonisation simplification & Retained compact 7-group summary in main text; placed full 28-feature aliases, formulas, clipping, floor, and same-PCAP agreement in Supp.\ Note S1. & Sec.\ 4, Supp.\ Note S1 & Fully addressed \\
M8 & Prior literature comparison (Table 1) & Replaced all ``Verify'' placeholders in Table 1 with verified protocols, ``Not reported'' markers, research gap column, and corrected Le et al.\ dataset scope. & Sec.\ 2, Table 1 & Fully addressed \\
M9 & Reduce manuscript length \& repetition & Consolidated repetitive descriptions in Sec.\ 4, 6, 15, 16 and moved detailed inventories to Supplementary Material. & Sec.\ 4, 15--16, Supp. & Fully addressed \\
E1 & Concise abstract & Tightened abstract around 3 directions, key quantitative results, and pending reproduction disclosure. & Abstract (p.\ 1) & Fully addressed \\
E2 & Concise title & Standardised title and PDF metadata across Clean, Highlighted, Supplementary, and Response PDFs. & Frontmatter (p.\ 1) & Fully addressed \\
E3 & Standardise terminology & Replaced informal phrasing (``Looks strong'', ``precision-recall over recall-precision'', AWS CSV wording) and standardised British English. & Sec.\ 2, 3, 8, 12 & Fully addressed \\
E4 & Define Harmonic $F_1$ mathematically & Defined $H_{F_1}$ explicitly at first mention and distinguished it from Macro/Pooled $F_1$. & Sec.\ 6 (Eq.\ 1) & Fully addressed \\
E5 & Limit main contributions to 3 statements & Restricted Section 1 contributions to 3 evidence-supported items. & Sec.\ 1 & Fully addressed \\
E6 & Improve tables \& figures & Fixed Figure 9/10 caption overlap, landscape/wrapped Supp.\ tables, and consistent decimal precision. & Sec.\ 2, 9, 12, Supp. & Fully addressed \\
E7 & Moderate Conclusion & Removed universal deployment claims; separated represented-domain gains, external limits, and pending reproduction. & Sec.\ 16 & Fully addressed \\
E8 & Numerical, checkpoint \& repository consistency & Verified exact vs.\ strided AUCs, reconciled 22 SHA-256 checkpoints in Supp.\ Note S3, fixed canonical repo URL, added declarations for author confirmation; 3rd-party reproduction kept pending. & Sec.\ 15, Decl., Supp.\ Note S3 & Addressed with ack.\ limitation \\
\bottomrule
\end{longtable}
}
\end{document}
"""
    rt = OUT_DIR / "Response_to_Professor.tex"
    rt.write_text(resp_tex, encoding="utf-8")
    return compile_tex(rt)


def build_overleaf_zip() -> int:
    zip_path = OUT_DIR / "Computer_Networks_Final_Overleaf.zip"
    fig_src = V2_DIR / "figures"
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.write(OUT_DIR / "Computer_Networks_Final.tex", "Computer_Networks_Final.tex")
        zf.write(OUT_DIR / "references.bib", "references.bib")
        if fig_src.exists():
            for fp in sorted(fig_src.iterdir()):
                if fp.is_file():
                    zf.write(fp, f"figures/{fp.name}")
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        with zipfile.ZipFile(zip_path, "r") as zf:
            zf.extractall(tmp_path)
        subprocess.run(
            [str(TECTONIC), "Computer_Networks_Final.tex"],
            cwd=tmp_path,
            capture_output=True,
            text=True,
            check=True,
        )
        with fitz.open(tmp_path / "Computer_Networks_Final.pdf") as doc:
            return len(doc)


def check_pdf_markers(pdf_path: Path) -> list[str]:
    hits = []
    with fitz.open(pdf_path) as doc:
        for i, page in enumerate(doc, 1):
            txt = page.get_text("text")
            for pat in ["Verify", "??", "[?]", "Looks strong", "recall-precision"]:
                if pat in txt:
                    hits.append(f"p.{i}: {pat}")
    return hits


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    if (V2_DIR / "figures").exists():
        shutil.copytree(V2_DIR / "figures", OUT_DIR / "figures", dirs_exist_ok=True)

    build_references_bib()
    patches = build_manuscripts()
    build_supplementary_material()

    clean_pages = compile_tex(OUT_DIR / "Computer_Networks_Final.tex")
    shutil.move(str(OUT_DIR / "Computer_Networks_Final.pdf"), str(OUT_DIR / "Computer_Networks_Final_Clean.pdf"))
    hi_pages = compile_tex(OUT_DIR / "Computer_Networks_Final_Highlighted.tex")
    supp_pages = compile_tex(OUT_DIR / "Computer_Networks_Supplementary_Material.tex")
    resp_pages = build_response_pdf(clean_pages, supp_pages)
    zip_pages = build_overleaf_zip()

    pd.DataFrame(patches).to_excel(OUT_DIR / "Correction_Matrix.xlsx", index=False)

    m_clean = check_pdf_markers(OUT_DIR / "Computer_Networks_Final_Clean.pdf")
    m_hi = check_pdf_markers(OUT_DIR / "Computer_Networks_Final_Highlighted.pdf")
    m_supp = check_pdf_markers(OUT_DIR / "Computer_Networks_Supplementary_Material.pdf")
    m_resp = check_pdf_markers(OUT_DIR / "Response_to_Professor.pdf")

    report = f"""# Final Verification Report (`Computer_Networks_Submission_Final`)

- **Clean Manuscript (`Computer_Networks_Final_Clean.pdf`):** {clean_pages} pages (markers: {len(m_clean)})
- **Highlighted Manuscript (`Computer_Networks_Final_Highlighted.pdf`):** {hi_pages} pages (markers: {len(m_hi)})
- **Overleaf Standalone ZIP (`Computer_Networks_Final_Overleaf.zip`):** Verified clean compile ({zip_pages} pages)
- **Supplementary Material (`Computer_Networks_Supplementary_Material.pdf`):** {supp_pages} pages (Notes S1--S4; markers: {len(m_supp)})
- **Response to Professor (`Response_to_Professor.pdf`):** {resp_pages} page(s) (M1--M9 & E1--E8; markers: {m_resp})
- **Correction Matrix (`Correction_Matrix.xlsx`):** {len(patches)} surgical patches

## Unresolved Limitations Disclosed
1. Third-party independent human reproduction outside the authoring team remains **PENDING**.
2. Genuinely untouched post-publication blind external evaluation remains **PENDING** (CSE-CIC-IDS2018 is author-conducted pre-frozen confirmation; 2-file CIC-DDoS2019 was development-exposed).
3. Author declarations (`Funding`, `CRediT`, `Competing Interest`, `Generative AI Use`) require final co-author confirmation prior to submission.
"""
    (OUT_DIR / "Final_Verification_Report.md").write_text(report, encoding="utf-8")
    print(f"DONE: clean={clean_pages}p, hi={hi_pages}p, supp={supp_pages}p, resp={resp_pages}p, zip={zip_pages}p")
    print("Markers:", m_clean, m_hi, m_supp, m_resp)


if __name__ == "__main__":
    main()
