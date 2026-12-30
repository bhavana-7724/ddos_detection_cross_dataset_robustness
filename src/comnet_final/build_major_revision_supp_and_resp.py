"""Build Supplementary Material, Point-by-Point Response to Professor, Reviewer_Correction_Matrix.xlsx, and MANUSCRIPT_CHANGELOG.md."""

from __future__ import annotations

import shutil
from pathlib import Path

import pandas as pd

from src.comnet_final.tex_utils import count_pdf_pages, run_tectonic, tex_esc

ROOT = Path(__file__).resolve().parents[2]
FIN = ROOT / "reports" / "COMPUTER_NETWORKS_FINAL"
OUT = ROOT / "Computer_Networks_Major_Revision_Final"
EVID = OUT / "experimental_evidence"


def build_supplementary():
    h2_df = pd.read_csv(FIN / "02_FEATURE_EXTRACTOR_ANALYSIS/H2_SEMANTIC_EQUIVALENCE_COMPLETE.csv")
    man_df = pd.read_csv(FIN / "01_EXTERNAL_VALIDATION/COMPLETE_EXTERNAL_DATASET_MANIFEST.csv")
    art14 = pd.read_csv(FIN / "04_CHECKPOINT_REPRODUCIBILITY/ARTIFACTS_14ITEM_AUDIT.csv")
    m3_rec = pd.read_csv(FIN / "04_CHECKPOINT_REPRODUCIBILITY/M3_REFIT_RECONCILIATION.csv")
    exact_df = pd.read_csv(FIN / "01_EXTERNAL_VALIDATION/EXACT_FULL_POPULATION_AUC_VERIFICATION.csv")
    rg_df = pd.read_csv(ROOT / "results/robustness/SEC15_ROBUSTNESS_FULL_GRID.csv")
    rg_v = rg_df[rg_df["Threshold_Mode"] == "Val_Selected"]

    h2_rows = []
    for idx_num, (_, r) in enumerate(h2_df.iterrows(), 1):
        feat_t = tex_esc(r["H2_Feature"]).replace("\\_", "\\_\\allowbreak ")
        tier_t = tex_esc(r["Semantic_Equivalence_Tier"]).replace("\\_", "\\_\\allowbreak ")
        h2_rows.append(
            f"{idx_num} & \\texttt{{{feat_t}}} & {tex_esc(r['Category'])} & "
            f"{r['Matched_TCP_Pearson_r']:.4f} & {r['Matched_TCP_Exact_1e3_Rate']*100:.2f}\\% & \\texttt{{{tier_t}}} \\\\"
        )

    man_rows = []
    for _, r in man_df.iterrows():
        fn_t = tex_esc(r["File_Name"]).replace("\\_", "\\_\\allowbreak ")
        man_rows.append(
            f"{tex_esc(r['Dataset_Campaign'])} & {tex_esc(r['Capture_Day'])} & \\texttt{{{fn_t}}} & "
            f"{int(r['Valid_Rows']):,} & {r['Attack_Prevalence']*100:.2f}\\% & {int(r['Negative_FwdHdr_Rows']):,} \\\\"
        )

    a14_rows = []
    for _, r in art14.iterrows():
        cls_t = tex_esc(r["Classification"]).replace("\\_", "\\_\\allowbreak ")
        sum_t = tex_esc(r["Verification_Summary"]).replace("\\_", "\\_\\allowbreak ").replace("/", "/\\allowbreak ")
        a14_rows.append(f"{tex_esc(r['Item_ID'])} & {tex_esc(r['Artifact_Component'])} & \\texttt{{{cls_t}}} & {sum_t} \\\\")

    m3_rows = []
    for _, r in m3_rec.iterrows():
        m3_rows.append(
            f"\\texttt{{{tex_esc(r['Sampling_Mode'])}}} & {int(r['n_jobs'])} & {r['BCCC_MAE_dp']:.6f} & "
            f"{r['BCCC_Max_dp']:.4f} & {int(r['BCCC_Flips_0.50'])} / {int(r['BCCC_Flips_0.80'])} & {r['BCCC_F1_0.80']*100:.2f}\\% \\\\"
        )

    ex_rows = []
    for _, r in exact_df[exact_df["Model_ID"].isin(["Frozen_M3_Stacking", "M3_IsolationForest_Raw", "G5_JitterAug_Stacking"])].iterrows():
        pid_t = tex_esc(r["Pool_ID"]).replace("\\_", "\\_\\allowbreak ")
        mid_t = tex_esc(r["Model_ID"]).replace("\\_", "\\_\\allowbreak ")
        ex_rows.append(
            f"\\texttt{{{pid_t}}} & \\texttt{{{mid_t}}} & {int(r['Total_Flows']):,} & "
            f"{r['Exact_Full_ROC_AUC']:.6f} & {r['Prior_Strided_ROC_AUC']:.6f} & {r['Exact_Full_Average_Precision']:.6f} \\\\"
        )

    rob_rows = []
    for _, r in rg_v[rg_v["Model"].isin(["G1_MixedM3_Stacking", "G5_JitterAug_Stacking", "M3_RF"])].iterrows():
        pt_t = tex_esc(r["Perturbation_Type"]).replace("\\_", "\\_\\allowbreak ")
        sv_t = tex_esc(r["Severity"]).replace("\\_", "\\_\\allowbreak ")
        md_t = tex_esc(r["Model"]).replace("\\_", "\\_\\allowbreak ")
        rob_rows.append(
            f"\\texttt{{{pt_t}}} & \\texttt{{{sv_t}}} & \\texttt{{{md_t}}} & "
            f"{r['Clean_Test_H_F1']*100:.2f}\\% & {r['Noisy_Test_H_F1_Mean']*100:.2f}\\% & {r['Degradation_pp']:.2f} \\\\"
        )

    supp_tex = r"""\documentclass[10pt,a4paper]{article}
\usepackage[T1]{fontenc}
\usepackage[utf8]{inputenc}
\usepackage{lmodern}
\usepackage{amsmath,amssymb}
\usepackage[margin=0.65in]{geometry}
\usepackage{booktabs}
\usepackage{longtable}
\usepackage{array}
\usepackage{xurl}
\usepackage[hidelinks]{hyperref}
\emergencystretch=3em

\title{Supplementary Material: Beyond Random Splits --- Generalisation and Robustness in Machine Learning-Based DDoS Detection}
\author{Muyo T. Vadeo, Amuluru Bhavana, Bolla Umanjali, Karthik N., and Vaani V.\\ \small Department of Computer Science and Engineering,\\ \small National Institute of Technology Puducherry, Karaikal, India}
\date{}

\begin{document}
\maketitle

\section*{Supplementary Note S1: Complete 28-Feature H2 Implementation Details (Moved from Main Paper, M7)}
The H2 harmonisation module (\texttt{src/jnca\_validation/features.py}) drops $10$ identifier/metadata columns, converts CICFlowMeter microsecond durations to seconds ($\Delta t = \max(\Delta t_{\mathrm{CIC}}, 0)/10^6$), applies a $\Delta t_{\mathrm{eff}} = \max(\Delta t, 10^{-4})$\,s duration floor, caps packet/byte rates at $10^7$ / $10^9$ before $\ln(1+\cdot)$ compression, clips negative header lengths at $0$, and computes $24$ base quantities plus $4$ derived ratios safeguarded by $10^{-6}$. Table~S1 records empirical Pearson $r$ and $10^{-3}$-tolerance match rates across $5{,}713$ matched TCP pairs from identical UNB PCAPs.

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

\section*{Supplementary Note S2: Complete 22-File External Manifest \& Negative-Header Audit}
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

\section*{Supplementary Note S3: Full-Population vs.\ Strided External ROC-AUC Verification}
{\scriptsize
\begin{longtable}{@{} l l r r r r @{}}
\toprule
External Pool & Model ID & Flows & Exact AUC & Prior Strided & Exact AP \\
\midrule
\endhead
""" + "\n".join(ex_rows) + r"""
\bottomrule
\end{longtable}
}

\section*{Supplementary Note S4: Historical Checkpoint Recovery (14-Item Audit) \& M3 Reconciliation}
All $22$ legacy and frozen artifacts are locally hydrated and SHA-256 verified. Direct evaluation of \texttt{checkpoints/stacking\_model.pkl} reproduces historical $94.4205\%$ accuracy ($87.7477\%$ Macro-$F_1$) bit-for-bit on \texttt{processed\_data.pkl} (\texttt{float64}).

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

\begin{table}[h!]
\centering
\scriptsize
\begin{tabular}{@{} l r r r r r @{}}
\toprule
M3 Sampling Mode & $n\_\text{jobs}$ & BCCC MAE $|\Delta p|$ & Max $|\Delta p|$ & Flips ($\tau=0.50/0.80$) & BCCC $F_1$ ($\tau^*=0.80$) \\
\midrule
""" + "\n".join(m3_rows) + r"""
\bottomrule
\end{tabular}
\caption{Controlled M3 Refit reconciliation vs.\ Frozen M3 on BCCC Test ($N=105{,}117$).}
\end{table}

\section*{Supplementary Note S5: Complete 18-Condition Robustness Grid ($G_1$, $G_5$, $\mathrm{M3\_RF}$)}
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

\section*{Supplementary Note S6: Extended Reproducibility Levels (A/B/C)}
Complete Level A ($<5$\,min), Level B ($\sim 30$\,min), and Level C ($\sim 90$\,min) instructions reside in \texttt{docs/INDEPENDENT\_REPRODUCTION.md}. Independent third-party human reproduction outside the authoring team remains \textbf{PENDING}.

\end{document}
"""
    s_tex = OUT / "Computer_Networks_Supplementary_Material.tex"
    s_tex.write_text(supp_tex, encoding="utf-8")
    run_tectonic(s_tex)
    return count_pdf_pages(OUT / "Computer_Networks_Supplementary_Material.pdf")


def build_response_and_matrix(main_pages: int, supp_pages: int):
    items = [
        ("M1", "Sharpen central contribution around 3 research directions", "Reduced 5 RQs and 7 contributions to 3 RQs and 3 concise contributions aligned with 3 directions.", "Sec. 1, 4–9", "Fully addressed", "None"),
        ("M2", "Strengthen and clarify external validation + freeze chronology", "Separated dev-exposed 2-file, frozen 18-file DDoS19, and prospective IDS2018 (freeze 2026-12-12T16:18:10Z < eval 18:48:09Z); added Dataset Exposure & Freezing Table; honestly reported no unexamined 5th dataset staged locally.", "Sec. 3, 6 (Table 2)", "Addressed with acknowledged limitation", "No unexamined 5th public corpus staged locally; IDS2018 is author-conducted prospective confirmation."),
        ("M3", "Isolate 5 cross-dataset failure factors (A–E) + causal table", "Added Factor A–E breakdown and 6-column causal-evidence table using qualified language.", "Sec. 6 (Table 6)", "Fully addressed", "Distributional and extractor shifts co-occur on real captures."),
        ("M4", "Correct chronological threshold-collapse interpretation", "Fixed S3 test prevalence (46.5938%, not 34.72%), verified tp=48,978, tn=0, fp=56,139, fn=0 vs trivial all-attack baseline, added Fig. S3 CM & threshold curve.", "Sec. 5 (Table 4, Fig. 2)", "Fully addressed", "Retrospective thresholds labelled as diagnostic only."),
        ("M5", "Strengthen robustness contribution (18 conditions, taxonomy, 5 figures)", "Classified all 18 conditions, added per-family/severity/worst-case/M3_RF>G5 comparisons and all 5 robustness figures.", "Sec. 7 (Table 7, Figs. 4–8)", "Fully addressed", "Synthetic perturbations are not operational zero-day attacks."),
        ("M6", "Improve statistical reliability & paired seed/external uncertainty", "Computed paired G5-G1 across 3 seeds and 18 conditions, distinguished descriptive cluster ranges from CIs, and added external capture/family recall variability.", "Sec. 5 & 7 (paired_robustness_results.csv, external_recall_uncertainty.csv)", "Fully addressed", "3 training seeds emphasize consistency/effect size rather than parametric p-values."),
        ("M7", "Simplify feature harmonisation into compact group table", "Replaced verbose prose with 7-group H2 table (24 base + 4 derived) and moved full 28-feature table/formulas to Supplementary Note S1.", "Sec. 3 (Table 3) & Supp. S1", "Fully addressed", "None"),
        ("M8", "Strengthen comparison with prior research (8-col table)", "Added 8-column literature comparison table including Tawalbeh et al. (2026) and 7 prior studies with verified DOIs.", "Sec. 2 (Table 1)", "Fully addressed", "None"),
        ("M9", "Reduce manuscript length and density (9–10 sections)", "Consolidated 16 sections into 10 focused sections, moved secondary audits to Supplementary Material, reduced word count.", "Entire Manuscript & Supp.", "Fully addressed", "None"),
        ("E1", "Rewrite concise academic abstract", "Rewrote abstract concisely covering problem, approach, findings, significance, and limits.", "Abstract (p. 1)", "Fully addressed", "None"),
        ("E2", "Concise title retaining scope", "Adopted 'Beyond Random Splits: Generalisation and Robustness in Machine Learning-Based DDoS Detection'.", "Title (p. 1)", "Fully addressed", "Requires final co-author sign-off."),
        ("E3", "Standardise terminology", "Defined and used consistent protocol terms across Sec. 3–8.", "Sec. 3–8", "Fully addressed", "None"),
        ("E4", "Define Harmonic F1 mathematically at first mention", "Defined H_F1 = D / sum(1/F1_d) with zero-handling and distinguished from Macro/Pooled F1.", "Sec. 4", "Fully addressed", "None"),
        ("E5", "Shorten contributions to 3 concise statements", "Limited main contribution list to 3 statements aligned with M1.", "Sec. 1", "Fully addressed", "None"),
        ("E6", "Improve tables and figures (vector PDFs + readable layouts)", "Regenerated M4/M5 figures as vector PDFs + 200 dpi PNGs with clean legends/units.", "Figs. 1–8", "Fully addressed", "None"),
        ("E7", "Moderate conclusion", "Distinguished evaluated findings, targeted G5 gains, undemonstrated deployment, and pending reproduction.", "Sec. 9", "Fully addressed", "None"),
        ("E8", "Verify numerical and repository consistency", "Audited counts, confusion matrices, exact vs strided AUCs, and repo links across all deliverables.", "Sec. 3–9 & MANUSCRIPT_NUMERICAL_AUDIT.csv", "Fully addressed", "Independent 3rd-party human reproduction remains PENDING."),
    ]

    df_mat = pd.DataFrame([
        {
            "Reviewer_Concern_ID": cid,
            "Original_Concern": orig,
            "Required_Action": act,
            "Previous_Manuscript_Location": "Baseline 22p (ddospaper.tex)",
            "Revised_Manuscript_Location": loc,
            "Evidence_File": "experimental_evidence/ & reports/COMPUTER_NETWORKS_FINAL/",
            "Result": act,
            "Completion_Status": st,
            "Remaining_Limitation": lim,
        }
        for cid, orig, act, loc, st, lim in items
    ])
    df_mat.to_excel(OUT / "Reviewer_Correction_Matrix.xlsx", index=False)

    resp_rows = []
    for cid, orig, act, loc, st, lim in items:
        resp_rows.append(
            f"\\item \\textbf{{{cid} --- {tex_esc(orig)}}} (\\textit{{Status: {tex_esc(st)}}}): "
            f"{tex_esc(act)} \\textbf{{Location:}} {tex_esc(loc)}. "
            f"\\textbf{{Limitation:}} {tex_esc(lim)}"
        )

    resp_tex = r"""\documentclass[10pt,a4paper]{article}
\usepackage[T1]{fontenc}
\usepackage[utf8]{inputenc}
\usepackage{lmodern}
\usepackage[margin=0.72in]{geometry}
\usepackage{enumitem}
\usepackage[hidelinks]{hyperref}
\emergencystretch=3em

\begin{document}
\begin{center}
{\Large\bfseries Point-by-Point Response to Professor Review (8.5/10)}\\[0.3em]
{\large Target Journal: \textit{Computer Networks} (Elsevier)}\\
{\small Authors: Muyo T. Vadeo, Amuluru Bhavana, Bolla Umanjali, Karthik N., and Vaani V.}
\end{center}

\noindent We thank the professor for the constructive evaluation (8.5/10) and detailed feedback. Below we address all nine major concerns (\textbf{M1--M9}) and eight editorial concerns (\textbf{E1--E8}) individually. The revised main manuscript spans """ + str(main_pages) + r""" pages, supported by a """ + str(supp_pages) + r"""-page Supplementary Material document.

\begin{enumerate}[leftmargin=*,itemsep=5pt]
""" + "\n".join(resp_rows) + r"""
\end{enumerate}

\end{document}
"""
    r_tex = OUT / "Response_to_Professor.tex"
    r_tex.write_text(resp_tex, encoding="utf-8")
    run_tectonic(r_tex)
    return count_pdf_pages(OUT / "Response_to_Professor.pdf")
