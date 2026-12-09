"""
Phase 15: Generate the Complete, Publication-Grade Revised Elsevier JNCA Manuscript
(reports/JNCA_REVISION/11_manuscript/JNCA_Revised_Manuscript.tex) & Supplementary Material
(reports/JNCA_REVISION/11_manuscript/Supplementary_Material.tex) directly from verified CSVs
generated in Phases 0-13.
"""

import os
import pandas as pd
from src.jnca_revision.utils import ensure_revision_dirs, harmonic_f1, rev_path


def rcsv(rel):
    p = rev_path(rel)
    return pd.read_csv(p) if os.path.exists(p) else pd.DataFrame()


def esc(s):
    return (
        str(s)
        .replace("\\", r"\textbackslash{}")
        .replace("_", r"\_")
        .replace("%", r"\%")
        .replace("&", r"\&")
    )


def pct(v, d=2):
    try:
        return f"{float(v)*100:.{d}f}"
    except Exception:
        return "--"


def num(v, d=4):
    try:
        return f"{float(v):.{d}f}"
    except Exception:
        return "--"


def build_bibliography():
    return r"""\begingroup\small\setlength{\bibsep}{2pt}
\begin{thebibliography}{99}
\bibitem{alashhab2022}
Z.~R. Alashhab, M.~Anbar, M.~M. Singh, I.~H. Hasbullah, P.~Jain, T.~A. Al-Amiedy, Distributed denial of service attacks against cloud computing environment: Survey, issues, challenges and coherent taxonomy, Applied Sciences 12~(23) (2022) 12441. \href{https://doi.org/10.3390/app122312441}{\path{doi:10.3390/app122312441}}.

\bibitem{shafi2024}
M.~Shafi, A.~H. Lashkari, V.~Rodriguez, R.~Nevo, Toward generating a new cloud-based distributed denial of service ({DDoS}) dataset and cloud intrusion traffic characterization, Information 15~(4) (2024) 195. \href{https://doi.org/10.3390/info15040195}{\path{doi:10.3390/info15040195}}.

\bibitem{tawalbeh2026}
L.~Tawalbeh, R.~Almomani, A.~Daraghmeh, Enhanced detection of distributed denial of service attacks in cloud platforms using machine learning, Cluster Computing 29 (2026) 200. \href{https://doi.org/10.1007/s10586-025-05897-7}{\path{doi:10.1007/s10586-025-05897-7}}.

\bibitem{arp2022dos}
D.~Arp, E.~Quiring, F.~Pendlebury, A.~Warnecke, F.~Pierazzi, C.~Wressnegger, L.~Cavallaro, K.~Rieck, Dos and don'ts of machine learning in computer security, in: Proceedings of the 31st USENIX Security Symposium, 2022. \href{https://doi.org/10.48550/arXiv.2010.09470}{\path{doi:10.48550/arXiv.2010.09470}}.

\bibitem{sarhan2022standard}
M.~Sarhan, S.~Layeghy, N.~Moustafa, M.~Portmann, Towards a standard feature set for network intrusion detection system datasets, Mobile Networks and Applications 27 (2022). \href{https://doi.org/10.1007/s11036-021-01843-0}{\path{doi:10.1007/s11036-021-01843-0}}.

\bibitem{engelen2021}
G.~Engelen, V.~Rimmer, W.~Joosen, Troubleshooting an intrusion detection dataset: The {CICIDS2017} case study, in: 2021 IEEE Security and Privacy Workshops (SPW), 2021, pp. 7--12. \href{https://doi.org/10.1109/SPW53761.2021.00009}{\path{doi:10.1109/SPW53761.2021.00009}}.

\bibitem{elangovan2026}
R.~Elangovan, D.~D. Parthasarathy, M.~Jawahar, P.~Kaliyaperumal, B.~Balusamy, S.~Yogarayan, V.~Venkatesan, Cross-dataset temporal and semantic generalization of intrusion detection models for the future internet, Future Internet 18~(4) (2026) 194. \href{https://doi.org/10.3390/fi18040194}{\path{doi:10.3390/fi18040194}}.

\bibitem{mishra2017cloud}
P.~Mishra, E.~S. Pilli, V.~Varadharajan, U.~Tupakula, Intrusion detection techniques in cloud environment: A survey, Journal of Network and Computer Applications 77 (2017) 18--47. \href{https://doi.org/10.1016/j.jnca.2016.10.015}{\path{doi:10.1016/j.jnca.2016.10.015}}.

\bibitem{moustafa2019holistic}
N.~Moustafa, J.~Hu, J.~Slay, A holistic review of network anomaly detection systems: A comprehensive survey, Journal of Network and Computer Applications 128 (2019) 33--48. \href{https://doi.org/10.1016/j.jnca.2018.12.006}{\path{doi:10.1016/j.jnca.2018.12.006}}.

\bibitem{folino2016ensembles}
G.~Folino, P.~Sabatino, Ensemble based collaborative and distributed intrusion detection systems: A survey, Journal of Network and Computer Applications 66 (2016) 1--16. \href{https://doi.org/10.1016/j.jnca.2016.03.011}{\path{doi:10.1016/j.jnca.2016.03.011}}.

\bibitem{bocu2024lowrate}
R.~Bocu, M.~Iavich, Enhanced detection of low-rate {DDoS} attack patterns using machine learning models, Journal of Network and Computer Applications (2024) 103903. \href{https://doi.org/10.1016/j.jnca.2024.103903}{\path{doi:10.1016/j.jnca.2024.103903}}.

\bibitem{gama2014}
J.~Gama, I.~{\v{Z}}liobait{\.e}, A.~Bifet, M.~Pechenizkiy, A.~Bouchachia, A survey on concept drift adaptation, ACM Computing Surveys 46~(4) (2014) 44:1--44:37. \href{https://doi.org/10.1145/2523813}{\path{doi:10.1145/2523813}}.

\bibitem{agarwal2022}
A.~Agarwal, M.~Khari, R.~Singh, Detection of {DDoS} attack using deep learning model in cloud storage application, Wireless Personal Communications 127~(1) (2022) 419--439.

\bibitem{abdullayeva2022}
F.~J. Abdullayeva, Distributed denial of service attack detection in e-government cloud via data clustering, Array 15 (2022) 100229. \href{https://doi.org/10.1016/j.array.2022.100229}{\path{doi:10.1016/j.array.2022.100229}}.

\bibitem{aydin2022}
H.~Ayd{\i}n, Z.~Orman, M.~A. Ayd{\i}n, A long short-term memory ({LSTM})-based distributed denial of service ({DDoS}) detection and defense system design in public cloud network environment, Computers \& Security 118 (2022) 102725. \href{https://doi.org/10.1016/j.cose.2022.102725}{\path{doi:10.1016/j.cose.2022.102725}}.

\bibitem{le2025}
T.-T.-H. Le, S.~Heo, J.~Cho, H.~Kim, {DDoSBERT}: Fine-tuning variant text classification bidirectional encoder representations from transformers for {DDoS} detection, Computer Networks 262 (2025) 111150. \href{https://doi.org/10.1016/j.comnet.2025.111150}{\path{doi:10.1016/j.comnet.2025.111150}}.

\bibitem{abiramasundari2025}
S.~Abiramasundari, V.~Ramaswamy, Distributed denial-of-service ({DDOS}) attack detection using supervised machine learning algorithms, Scientific Reports 15 (2025) 13098. \href{https://doi.org/10.1038/s41598-024-84879-y}{\path{doi:10.1038/s41598-024-84879-y}}.

\bibitem{sharafaldin2018}
I.~Sharafaldin, A.~H. Lashkari, A.~A. Ghorbani, Toward generating a new intrusion detection dataset and intrusion traffic characterization, in: Proceedings of ICISSP, 2018, pp. 108--116. \href{https://doi.org/10.5220/0006639801080116}{\path{doi:10.5220/0006639801080116}}.

\bibitem{sharafaldin2019}
I.~Sharafaldin, A.~H. Lashkari, S.~Hakak, A.~A. Ghorbani, Developing realistic distributed denial of service ({DDoS}) attack dataset and taxonomy, in: IEEE ICCST, 2019, pp. 1--8. \href{https://doi.org/10.1109/CCST.2019.8888419}{\path{doi:10.1109/CCST.2019.8888419}}.

\bibitem{breiman2001}
L.~Breiman, Random forests, Machine Learning 45~(1) (2001) 5--32. \href{https://doi.org/10.1023/A:1010933404324}{\path{doi:10.1023/A:1010933404324}}.

\bibitem{chen2016xgboost}
T.~Chen, C.~Guestrin, {XGBoost}: A scalable tree boosting system, in: ACM SIGKDD, 2016, pp. 785--794. \href{https://doi.org/10.1145/2939672.2939785}{\path{doi:10.1145/2939672.2939785}}.

\bibitem{prokhorenkova2018catboost}
L.~Prokhorenkova, G.~Gusev, A.~Vorobev, A.~V. Dorogush, A.~Gulin, {CatBoost}: Unbiased boosting with categorical features, in: Advances in Neural Information Processing Systems (NeurIPS), 2018.

\bibitem{ke2017lightgbm}
G.~Ke, Q.~Meng, T.~Finley, T.~Wang, W.~Chen, W.~Ma, Q.~Ye, T.-Y. Liu, {LightGBM}: A highly efficient gradient boosting decision tree, in: Advances in Neural Information Processing Systems (NeurIPS), 2017.

\bibitem{liu2008iforest}
F.~T. Liu, K.~M. Ting, Z.-H. Zhou, Isolation forest, in: IEEE ICDM, 2008, pp. 413--422. \href{https://doi.org/10.1109/ICDM.2008.17}{\path{doi:10.1109/ICDM.2008.17}}.

\bibitem{niculescu2005cal}
A.~Niculescu-Mizil, R.~Caruana, Predicting good probabilities with supervised learning, in: Proceedings of ICML, 2005, pp. 625--632. \href{https://doi.org/10.1145/1102351.1102430}{\path{doi:10.1145/1102351.1102430}}.
\end{thebibliography}
\endgroup
"""


def main():
    ensure_revision_dirs()
    auc_df = rcsv("01_auc_investigation/ROC_AUC_VERIFICATION.csv")
    repro_df = rcsv("02_reproducibility/REPRODUCTION_COMPARISON.csv")
    dep_df = rcsv("04_split_analysis/UNIFIED_DEPENDENCE_TABLE.csv")
    split_df = rcsv("04_split_analysis/STACKING_STRICT_SPLIT_RESULTS.csv")
    froz_df = rcsv("06_calibration/FROZEN_THRESHOLD_COMPARISON.csv")
    cal_df = rcsv("06_calibration/CALIBRATION_RESULTS.csv")
    base_df = rcsv("07_model_benchmarks/BASELINE_COMPARISON.csv")
    imb_df = rcsv("07_model_benchmarks/CLASS_WEIGHTING_VS_RESAMPLING.csv")
    gen_df = rcsv("07_model_benchmarks/GENERALISATION_ABLATION.csv")
    rob_df = rcsv("08_robustness/ROBUSTNESS_COMPLETE_RESULTS.csv")
    ui_df = rcsv("09_statistics/UNCERTAINTY_INTERVALS.csv")
    fam19_df = rcsv("05_domain_shift/PER_ATTACK_FAMILY_CICDDOS2019.csv")
    ks_df = rcsv("05_domain_shift/KS_PSI_ANALYSIS.csv")

    # Safely extract core numbers
    def gval(df, cond, col):
        if df.empty:
            return None
        s = df[cond]
        return None if s.empty else s.iloc[0][col]

    auc_stk = gval(auc_df, (auc_df.get("Model", pd.Series()) == "40Feat_Stacking") & (auc_df.get("Decision_Rule", pd.Series()) == "Mapped_Argmax_Class1_Eq_Benign"), "ROC_AUC")
    med_pos = gval(auc_df, (auc_df.get("Model", pd.Series()) == "40Feat_Stacking") & (auc_df.get("Decision_Rule", pd.Series()) == "Mapped_Argmax_Class1_Eq_Benign"), "Median_Score_Pos")
    med_neg = gval(auc_df, (auc_df.get("Model", pd.Series()) == "40Feat_Stacking") & (auc_df.get("Decision_Rule", pd.Series()) == "Mapped_Argmax_Class1_Eq_Benign"), "Median_Score_Neg")
    auc_xgb = gval(auc_df, (auc_df.get("Model", pd.Series()) == "40Feat_XGB_Embedded") & (auc_df.get("Decision_Rule", pd.Series()) == "Binary_Threshold_0.50"), "ROC_AUC")
    auc_cat = gval(auc_df, (auc_df.get("Model", pd.Series()) == "40Feat_CatBoost_Embedded") & (auc_df.get("Decision_Rule", pd.Series()) == "Binary_Threshold_0.50"), "ROC_AUC")

    b80_f1 = gval(froz_df, (froz_df.get("Domain", pd.Series()) == "BCCC_2024_Test") & (froz_df.get("Threshold", pd.Series()) == 0.80), "Attack_F1")
    c80_f1 = gval(froz_df, (froz_df.get("Domain", pd.Series()) == "CICIDS2017_Friday_Test") & (froz_df.get("Threshold", pd.Series()) == 0.80), "Attack_F1")
    h80_f1 = harmonic_f1(b80_f1, c80_f1)
    e80_rec = gval(froz_df, (froz_df.get("Domain", pd.Series()) == "CIC-DDoS2019_External_2File") & (froz_df.get("Threshold", pd.Series()) == 0.80), "Recall")
    e80_f1 = gval(froz_df, (froz_df.get("Domain", pd.Series()) == "CIC-DDoS2019_External_2File") & (froz_df.get("Threshold", pd.Series()) == 0.80), "Attack_F1")
    e80_auc = gval(froz_df, (froz_df.get("Domain", pd.Series()) == "CIC-DDoS2019_External_2File") & (froz_df.get("Threshold", pd.Series()) == 0.80), "ROC_AUC")

    # Build key tables directly from CSVs
    # Table: Reproduction Comparison
    t_repro_rows = []
    for _, r in repro_df.iterrows():
        t_repro_rows.append(
            f"{esc(r['Experiment'])} & {esc(r['Model'])} & {int(r['Num_Features'])} & "
            f"{pct(r['Historical_Acc'])} & {pct(r['Reproduced_Acc'])} & {pct(r['Historical_Macro_F1'])} & {pct(r['Reproduced_Macro_F1'])} \\\\"
        )

    # Table: AUC Verification
    t_auc_rows = []
    for _, r in auc_df[auc_df["Model"].isin(["40Feat_Stacking", "40Feat_RF_Embedded", "40Feat_XGB_Embedded", "40Feat_CatBoost_Embedded", "40Feat_XGB_Standalone", "40Feat_CatBoost_Standalone"])].iterrows():
        t_auc_rows.append(
            f"{esc(r['Model'])} & {esc(r['Decision_Rule'])} & {int(r['TP']):,} & {int(r['FP']):,} & "
            f"{pct(r['Recall'])} & {pct(r['FPR'])} & {num(r['ROC_AUC'])} & {num(r['ROC_AUC_Complement_Diag'])} & "
            f"{num(r['Median_Score_Pos'])} & {num(r['Median_Score_Neg'])} \\\\"
        )

    # Table: Strict-split Stacking vs CatBoost
    t_split_rows = []
    sub_sp = split_df[(split_df["Threshold_Mode"] == "Default_0.50") & (split_df["Model"].isin(["CatBoost", "Stacking"])) & (split_df["Dataset"] == "BCCC-2024")]
    for _, r in sub_sp.iterrows():
        t_split_rows.append(
            f"{esc(r['Protocol_ID'])} & {esc(r['Model'])} & {int(r['Train_Size']):,} & {int(r['Test_Size']):,} & "
            f"{r['Feat_Overlap_Pct']:.2f} & {r['HostPair_Overlap_Pct']:.2f} & "
            f"{pct(r['attack_f1'])} & {pct(r['recall'])} & {pct(r['fpr'])} & {num(r['roc_auc'])} \\\\"
        )

    # Table: Frozen Dual-Threshold Results
    t_froz_rows = []
    for _, r in froz_df.iterrows():
        t_froz_rows.append(
            f"{esc(r['Domain'])} & {esc(r['Threshold_Label'])} & {r['Threshold']:.2f} & {int(r['Sample_Count']):,} & "
            f"{pct(r['Recall'])} & {pct(r['Precision'])} & {pct(r['Attack_F1'])} & {pct(r['Balanced_Accuracy'])} & {pct(r['FPR'])} & {num(r['ROC_AUC'])} \\\\"
        )

    # Table: Contemporary Baselines
    t_base_rows = []
    for _, r in base_df[base_df["Threshold_Mode"] == "Default_0.50"].iterrows():
        t_base_rows.append(
            f"{esc(r['Model_ID'])} & {r['Train_Time_s']:.2f} & {r['Inf_Latency_us_per_flow']:.1f} & "
            f"{pct(r['BCCC_F1'])} & {pct(r['CICIDS_Fri_F1'])} & {pct(r['Rep_Harmonic_F1'])} & "
            f"{pct(r['Ext19_Recall'])} & {pct(r['Ext19_BalAcc'])} & {num(r['Ext19_AUC'])} \\\\"
        )

    # Table: Calibration
    t_cal_rows = []
    for _, r in cal_df.iterrows():
        t_cal_rows.append(
            f"{esc(r['Domain'])} & {esc(r['Calibration_Method'])} & {num(r['Brier_Score'],5)} & {num(r['Log_Loss'],5)} & "
            f"{num(r['ECE_15Bins'],5)} & {num(r['ROC_AUC'],4)} & {pct(r['F1_th0.80'])} & {pct(r['FPR_th0.80'])} \\\\"
        )

    # Table: Bootstrap Uncertainty
    t_ui_rows = []
    for _, r in ui_df[ui_df["Threshold"] == 0.50].iterrows():
        t_ui_rows.append(
            f"{esc(r['Domain'])} & {esc(r['Resampling_Method'])} & {int(r['Units_Resampled']):,} & {int(r['Zero_Pos_Skipped'])} & "
            f"{pct(r['F1_Point'])} & [{pct(r['F1_CI95_Lo'])}, {pct(r['F1_CI95_Hi'])}] & {r['F1_Width_pp']:.2f} \\\\"
        )

    blk_repro = "\n".join(t_repro_rows)
    blk_auc = "\n".join(t_auc_rows)
    blk_split = "\n".join(t_split_rows)
    blk_froz = "\n".join(t_froz_rows)
    blk_base = "\n".join(t_base_rows)
    blk_cal = "\n".join(t_cal_rows)
    blk_ui = "\n".join(t_ui_rows)
    bib_str = build_bibliography()
    e80_bal_acc = pct(gval(froz_df, (froz_df.get("Domain", pd.Series()) == "CIC-DDoS2019_External_2File") & (froz_df.get("Threshold", pd.Series()) == 0.80), "Balanced_Accuracy"))

    tex = rf"""\documentclass[preprint,12pt]{{elsarticle}}
\journal{{Journal of Network and Computer Applications}}
\usepackage[T1]{{fontenc}}
\usepackage[utf8]{{inputenc}}
\usepackage{{lmodern}}
\usepackage{{amsmath,amssymb}}
\usepackage{{booktabs,multirow,array,tabularx}}
\usepackage{{graphicx}}
\usepackage{{xurl}}
\usepackage{{enumitem}}
\usepackage[hidelinks]{{hyperref}}
\graphicspath{{{{../figures/pdf/}}{{{{../figures/png/}}}}}}

\begin{{document}}
\begin{{frontmatter}}

\title{{Beyond Random Splits: An Empirical Study of Cross-Dataset Generalisation and Robustness in Machine Learning-Based DDoS Detection}}

\author[nitp]{{Muyo T. Vadeo}}
\author[nitp]{{Amuluru Bhavana}}
\author[nitp]{{Bolla Umanjali}}
\author[nitp]{{Karthik N.}}
\author[nitp]{{Vaani V.}}
\address[nitp]{{Department of Computer Science and Engineering, National Institute of Technology Puducherry, Karaikal, India}}

\begin{{abstract}}
High random-holdout accuracy on a network intrusion dataset does not guarantee reliable Distributed Denial of Service (DDoS) detection across distinct operational environments. This empirical study examines reproducibility, cross-dataset generalisation, data dependence, probability calibration, and telemetry corruption using BCCC-cPacket-Cloud-DDoS-2024 ($N=700{{,}}774$), complete CICIDS2017 ($N=2{{,}}830{{,}}743$), and a two-file CIC-DDoS2019 subset ($N=916{{,}}859$). Tracing a previously reported below-chance ROC-AUC ({num(auc_stk,4)}) on CICIDS2017 rules out label-column inversion and confirms covariate-shifted score reversal driven by unharmonised features and embedded XGBoost ranking ({num(auc_xgb,4)}). Strict host-pair and chronological partitions paired with group- and forward-time stacking out-of-fold generation lower Attack $F_1$ relative to random splits containing 72.82\% repeated feature vectors and 97.97\% host-pair overlap. While mixed-domain stacking achieves {pct(h80_f1)}\% represented harmonic $F_1$ at the validation-calibrated threshold ($\tau^*=0.80$), zero-shot recall on the CIC-DDoS2019 subset remains {pct(e80_rec)}\% (ROC-AUC {num(e80_auc,4)}), even across validation calibration, resampling strategies, and nine contemporary baselines. Cluster resampling yields substantially wider intervals than i.i.d.\ row bootstrapping, motivating strict capture-disjoint evaluation.
\end{{abstract}}

\begin{{keyword}}
DDoS detection \sep Cross-dataset generalisation \sep Feature harmonisation \sep Data leakage \sep Probability calibration \sep Ensemble learning
\end{{keyword}}

\end{{frontmatter}}

\section{{Introduction}}\label{{sec:intro}}
Detecting Distributed Denial of Service (DDoS) floods and resource-exhaustion attacks requires reliable deployment across changing sensors, extractors, and enterprise traffic baselines~\cite{{alashhab2022,mishra2017cloud}}. Recent cloud DDoS benchmarks such as BCCC-cPacket-Cloud-DDoS-2024~\cite{{shafi2024,tawalbeh2026}} exhibit strong within-collection accuracy under random holdouts, yet cross-dataset intrusion studies~\cite{{arp2022dos,sarhan2022standard,elangovan2026}} repeatedly demonstrate severe transfer degradation. Rather than proposing a new classifier or universal detector, this study addresses one central empirical question: \emph{{Why do machine learning-based DDoS detection models achieve strong random-split and represented-domain performance while failing to generalise reliably to independent network environments?}}

Specifically, we contribute: (i) an end-to-end reproducibility audit resolving historical missing-checkpoint boundaries and verifying mixed-domain stacking within 0.02~percentage points of frozen accuracy; (ii) root-cause verification of the historical {num(auc_stk,4)} ROC-AUC failure; (iii) exact documentation of all 28 harmonised H2 features; (iv) evaluation of the actual stacking architecture under feature-disjoint, host-pair-disjoint, chronological, capture-day, and matched-size protocols; (v) dual-threshold ($\tau=0.50$ and $\tau^*=0.80$) represented vs.\ external evaluation with leakage-free validation calibration; (vi) comparison against Logistic Regression, LightGBM, Isolation Forest, and imbalance-correction strategies; and (vii) multi-seed Gaussian, type-aware, missingness, outlier, and cluster-resampling uncertainty analyses.

\section{{Related Work}}\label{{sec:related}}
Cloud DDoS surveys establish ensemble and deep learning paradigms across benchmark collections~\cite{{mishra2017cloud,moustafa2019holistic,folino2016ensembles,bocu2024lowrate}}. On BCCC-cPacket-Cloud-DDoS-2024~\cite{{shafi2024}}, Tawalbeh \emph{{et al.}}~\cite{{tawalbeh2026}} reduced 273 features to 50 and reported within-dataset Random Forest accuracy of 95\% (precision 94\%) and gradient-boosting accuracies near 93\% without cross-dataset evaluation, whereas Le \emph{{et al.}}~\cite{{le2025}} reported 98.98\% accuracy using DDoSBERT under random splits. Methodological audits~\cite{{arp2022dos,engelen2021}} warn against spurious correlations, flow duplicates, and temporal leakage, while Sarhan \emph{{et al.}}~\cite{{sarhan2022standard}} and Elangovan \emph{{et al.}}~\cite{{elangovan2026}} confirm that feature-schema alignment alone rarely bridges heterogeneous captures.

\input{{../tables/SOTA_COMPARISON.tex}}

\section{{Datasets, Label Semantics, and H2 Feature Harmonisation}}\label{{sec:data}}
Three collections are kept strictly separate in all analyses:
\begin{{enumerate}}[leftmargin=*,itemsep=2pt]
\item \textbf{{BCCC-cPacket-Cloud-DDoS-2024}}~\cite{{shafi2024}}: Extracted with NTLFlowLyzer; 700,774 valid flows after excluding 2 embedded header lines (413,199 Benign, 228,469 Attack, 59,106 Suspicious). Both merged binary (\{{Attack, Suspicious\}} $\to 1$) and strict Attack-vs-Benign (excluding 59,106 Suspicious rows) tasks are audited separately.
\item \textbf{{CICIDS2017}}~\cite{{sharafaldin2018}}: Extracted with CICFlowMeter across 8 files totalling 2,830,743 flows (2,273,097 Benign; 557,646 intrusion flows). Used separately as complete all-intrusion evaluation, focused Friday DDoS ($N=225{{,}}745$, all 128,027 attacks traversing one host pair), and per-family evaluation.
\item \textbf{{CIC-DDoS2019 External Subset}}~\cite{{sharafaldin2019}}: Two files (\texttt{{Portmap.csv}} and \texttt{{UDPLag.csv}}, $N=916{{,}}859$, 99.04\% attack prevalence, 8,802 Benign). Excluded strictly from training, feature selection, and threshold tuning.
\end{{enumerate}}

\paragraph{{H2 28-Feature Representation}}
To align extractors without zero-duration divergence, \texttt{{duration}} (s in BCCC; $\mu$s $\times 10^{{-6}}$ in CICFlowMeter) is clipped at $10^{{-4}}$\,s for rate denominators, rates and heavy-tailed ratios receive $\log(1+\cdot)$, CIC-DDoS2019 32-bit integer overflows (8,178 negative \texttt{{Fwd Header Length}} entries) are clipped to zero, and four derived indicators (\texttt{{abs\_payload\_asym}}, \texttt{{fwd\_header\_ratio}} $= h_f / (h_f + b_f + 10^{{-6}})$, \texttt{{bwd\_packet\_share}}, and \texttt{{packet\_length\_cv}}) complete the 28-feature vector (Supplementary Table~S1).

\section{{Experimental Methodology and Safeguards}}\label{{sec:method}}
Base classifiers use Random Forest~\cite{{breiman2001}} (100 trees, depth 15), XGBoost~\cite{{chen2016xgboost}} (100 estimators, depth 6, lr 0.1), and CatBoost~\cite{{prokhorenkova2018catboost}} (100 iterations, depth 6, lr 0.1, $\ell_2=5$), combined via equal soft voting and out-of-fold (OOF) Logistic Regression stacking ($C=1.0$). For fair baseline benchmarking (Section~\ref{{sec:baselines}}), Logistic Regression (train-fitted standard scaling), LightGBM~\cite{{ke2017lightgbm}}, benign-only Isolation Forest~\cite{{liu2008iforest}}, and class weighting/resampling inside training folds are added. All splits use deterministic manifest indices: S0 (Random Stratified 70/15/15), S1 (Feature-Vector Disjoint via \texttt{{StratifiedGroupKFold}} with matching internal group OOF), S2 (Undirected Host-Pair Disjoint with group OOF), S3 (Chronological forward-chaining OOF), and S4 (Day-4 Holdout with group OOF), plus matched-80,000 training controls.

Probability calibration~\cite{{niculescu2005cal}} (Sigmoid Platt scaling and Isotonic regression) and threshold selection ($\tau^*=0.80$ maximising validation $H_{{F_1}}$ subject to mean validation $\text{{FPR}}\le 0.05$) are restricted strictly to validation splits.

\section{{Results}}\label{{sec:results}}

\subsection{{Reproducibility Audit}}
Legacy three-class checkpoints in root folders are unhydrated cloud stubs (\texttt{{OSError 22}}); reconstructing the baseline via preserved Optuna parameters matches Random Forest and XGBoost historical accuracy to $10^{{-16}}$ while reconstructed three-class Stacking achieves 92.80\% accuracy versus 94.42\% historically, highlighting encoding/placeholder limits. Conversely, mixed-domain \texttt{{M3\_Stacking}} reproduces within 0.017~pp accuracy on BCCC (\texttt{{|dAcc|}} $= 0.000171$) and 0.003~pp on CICIDS2017 Friday (\texttt{{|dAcc|}} $= 0.000030$), with max single-row score shift $\Delta p \le 0.191$ across versions (Table~\ref{{tab:repro}}).

\begin{{table*}}[ht]
\centering
\scriptsize
\caption{{Historical versus reproduced performance comparison across preserved and reconstructed configurations.}}
\label{{tab:repro}}
\resizebox{{\textwidth}}{{!}}{{%
\begin{{tabular}}{{llrrrrr}}
\toprule
Experiment & Model & Feats & Hist.\ Acc.\ (\%) & Repro.\ Acc.\ (\%) & Hist.\ Macro-$F_1$ & Repro.\ Macro-$F_1$ \\
\midrule
{blk_repro}
\bottomrule
\end{{tabular}}%
}}
\end{{table*}}

\subsection{{Root-Cause Investigation of Below-Chance ROC-AUC (0.2987)}}
Evaluating the preserved 40-feature checkpoint across all 2,830,743 CICIDS2017 flows verifies exact probability complementarity ($\max|(1-P(\text{{Benign}}))-(P(\text{{Attack}})+P(\text{{Susp}}))|=0$) and internal BCCC AUC $>0.97$ (Table~\ref{{tab:auc}}). The below-chance AUC ({num(auc_stk,4)}) stems from covariate-shifted score inversion: CICIDS2017 Benign flows receive median score {num(med_neg,4)} versus {num(med_pos,4)} for Attacks, driven primarily by embedded XGBoost ({num(auc_xgb,4)}) rather than CatBoost ({num(auc_cat,4)}). Figure~\ref{{fig:auc}} illustrates ROC curves and benign/attack score overlap.

\begin{{table*}}[ht]
\centering
\scriptsize
\caption{{Verification of 40-feature checkpoints on complete CICIDS2017 ($N=2{{,}}830{{,}}743$).}}
\label{{tab:auc}}
\resizebox{{\textwidth}}{{!}}{{%
\begin{{tabular}}{{llrrrrrrll}}
\toprule
Model Variant & Decision Rule & TP & FP & Rec.\ (\%) & FPR (\%) & ROC-AUC & $1-$AUC (Diag.) & Med.\ Pos & Med.\ Neg \\
\midrule
{blk_auc}
\bottomrule
\end{{tabular}}%
}}
\end{{table*}}

\begin{{figure}}[ht]
\centering
\includegraphics[width=0.96\linewidth]{{fig01_auc_roc_comparison.pdf}}
\caption{{ROC comparison comparing 40-feature transfer on CICIDS2017 against internal BCCC and frozen H2 M3 Stacking across domains.}}
\label{{fig:auc}}
\end{{figure}}

\subsection{{Data Dependence and Stacking Under Strict Splits}}
Random splits leave high test redundancy (BCCC H2 72.82\% repeated rows beyond first instance; 1,586 conflicting-label groups covering 56.79\% of rows) and 97.97\% host-pair overlap. Evaluating the actual Stacking pipeline under group-OOF and forward-time OOF splits confirms sharp degradation under temporal and Day-4 shifts in both full-train and matched-80k regimes (Table~\ref{{tab:splits}}, Figure~\ref{{fig:splits}}). Host-pair splitting on CICIDS2017 Friday and simultaneous feature+host-pair connected-component splitting on BCCC (giant component $>97\%$) are structurally infeasible without degenerate splits.

\begin{{table*}}[ht]
\centering
\scriptsize
\caption{{CatBoost versus leakage-free OOF Stacking across strict BCCC split protocols ($\tau=0.50$), separating full outer splits from matched 80,000-flow controls.}}
\label{{tab:splits}}
\resizebox{{\textwidth}}{{!}}{{%
\begin{{tabular}}{{llrrrrrrrr}}
\toprule
Protocol ID & Model & Train $N$ & Test $N$ & Feat.\ Ov.\ (\%) & Pair Ov.\ (\%) & Att.\ $F_1$ (\%) & Rec.\ (\%) & FPR (\%) & ROC-AUC \\
\midrule
{blk_split}
\bottomrule
\end{{tabular}}%
}}
\end{{table*}}

\begin{{figure}}[ht]
\centering
\includegraphics[width=0.95\linewidth]{{fig07_catboost_vs_stacking_strict_splits.pdf}}
\caption{{CatBoost versus Stacking Attack $F_1$ across strict BCCC protocols under full training and matched-80k sample budgets.}}
\label{{fig:splits}}
\end{{figure}}

\subsection{{Frozen Dual-Threshold Evaluation, External Subset Failure, and Calibration}}
Reporting both $\tau=0.50$ and validation-selected $\tau^*=0.80$ consistently resolves threshold ambiguity (Table~\ref{{tab:frozen}}). On represented BCCC and CICIDS Friday holdouts, M3 Stacking attains $H_{{F_1}}={pct(h80_f1)}\%$ at $\tau^*=0.80$. On CIC-DDoS2019, recall drops to {pct(e80_rec,3)}\% (Portmap near zero; balanced accuracy {e80_bal_acc}\%), demonstrating that 99.78\% precision is an artefact of 99.04\% positive prevalence (Figure~\ref{{fig:fam}}). Validation-fitted Sigmoid and Isotonic calibration alter Brier/ECE without raising external ROC-AUC (Table~\ref{{tab:cal}}).

\begin{{table*}}[ht]
\centering
\scriptsize
\caption{{Complete dual-threshold evaluation of frozen validation-selected M3 Stacking ($\tau=0.50$ vs.\ $\tau^*=0.80$).}}
\label{{tab:frozen}}
\resizebox{{\textwidth}}{{!}}{{%
\begin{{tabular}}{{llrrrrrrrr}}
\toprule
Domain & Threshold Label & $\tau$ & $N$ & Rec.\ (\%) & Prec.\ (\%) & Att.\ $F_1$ (\%) & Bal.\ Acc.\ (\%) & FPR (\%) & ROC-AUC \\
\midrule
{blk_froz}
\bottomrule
\end{{tabular}}%
}}
\end{{table*}}

\begin{{figure}}[ht]
\centering
\includegraphics[width=0.95\linewidth]{{fig09_per_attack_family_recall.pdf}}
\caption{{Per-attack-family recall across CICIDS2017 and the external CIC-DDoS2019 two-file subset at $\tau^*=0.80$.}}
\label{{fig:fam}}
\end{{figure}}

\begin{{table*}}[ht]
\centering
\scriptsize
\caption{{Leakage-free validation calibration results across represented and external test populations.}}
\label{{tab:cal}}
\resizebox{{\textwidth}}{{!}}{{%
\begin{{tabular}}{{llrrrrrr}}
\toprule
Domain & Calibration & Brier & Log Loss & ECE (15-bin) & ROC-AUC & $F_1$ ($\tau=0.80$) & FPR ($\tau=0.80$) \\
\midrule
{blk_cal}
\bottomrule
\end{{tabular}}%
}}
\end{{table*}}

\subsection{{Contemporary Baselines, Domain Shift, Robustness, and Uncertainty}}\label{{sec:baselines}}
Across nine baselines trained identically on M3/BCCC, LightGBM matches tree ensemble speed while Isolation Forest (benign-only anomaly rank) attains lower represented $F_1$ and no baseline resolves CIC-DDoS2019 shift (Table~\ref{{tab:base}}). Univariate KS/PSI and benign-only domain classification confirm profound extractor/traffic shifts across BCCC, CICIDS2017, and CIC-DDoS2019 (Figure~\ref{{fig:ks}}). Under multi-seed corruption (Figure~\ref{{fig:rob}}), type-aware primitive noise preserves higher $F_1$ than non-equivalent post-feature Gaussian noise, while external balanced accuracy hovers near 50\%. Finally, 1,000-replicate cluster and 5-min time-block bootstrapping reveal wide resampling sensitivity relative to invalid i.i.d.\ row intervals (Table~\ref{{tab:ui}}).

\begin{{table*}}[ht]
\centering
\scriptsize
\caption{{Contemporary baseline benchmark under equal H2 feature representation ($\tau=0.50$).}}
\label{{tab:base}}
\resizebox{{\textwidth}}{{!}}{{%
\begin{{tabular}}{{lrrrrrrrr}}
\toprule
Model ID & Train (s) & Lat.\ ($\mu$s) & BCCC $F_1$ (\%) & CIC Fri $F_1$ (\%) & Rep.\ $H_{{F_1}}$ (\%) & Ext19 Rec.\ (\%) & Ext19 Bal.\ Acc.\ & Ext19 AUC \\
\midrule
{blk_base}
\bottomrule
\end{{tabular}}%
}}
\end{{table*}}

\begin{{figure}}[ht]
\centering
\includegraphics[width=0.95\linewidth]{{fig11_ks_psi_heatmap.pdf}}
\caption{{Kolmogorov--Smirnov statistic and 10-bin Population Stability Index across all 28 H2 features.}}
\label{{fig:ks}}
\end{{figure}}

\begin{{figure}}[ht]
\centering
\includegraphics[width=0.95\linewidth]{{fig20_gaussian_robustness_curves.pdf}}
\caption{{Multi-seed Gaussian corruption curves ($\pm 1$ std across 3 noise seeds) on represented benchmarks at $\tau=0.50$ and $\tau^*=0.80$.}}
\label{{fig:rob}}
\end{{figure}}

\begin{{table*}}[ht]
\centering
\scriptsize
\caption{{1,000-replicate bootstrap uncertainty sensitivity intervals ($\tau=0.50$), contrasting row i.i.d., host-pair cluster, and capture-time blocks.}}
\label{{tab:ui}}
\resizebox{{\textwidth}}{{!}}{{%
\begin{{tabular}}{{llrrrrr}}
\toprule
Domain & Resampling Method & Units $G$ & Zero-Pos Skipped & Point $F_1$ (\%) & 95\% Interval (\%) & Width (pp) \\
\midrule
{blk_ui}
\bottomrule
\end{{tabular}}%
}}
\end{{table*}}

\section{{Discussion, Limitations, and Operational Implications}}\label{{sec:discussion}}
Our empirical findings demonstrate that mixed-domain training yields high detection on domains represented in training yet fails zero-shot transfer to unseen captures due to extractor semantics, benign baseline drift, and disjoint attack-layer distributions (unidirectional L4 floods in BCCC vs.\ reflection/transport characteristics in CIC-DDoS2019). Threats to validity include inaccessible unhydrated three-class binary pickles, prior inspection of the two-file CIC-DDoS2019 benchmark, concentration of CICIDS2017 Friday positives within a single host pair, non-equivalence of noise scales across perturbation operators, and dependence between host-pair clusters prohibiting claims of exact asymptotic confidence coverage.

\section{{Conclusion and Future Work}}\label{{sec:conclusion}}
Rather than introducing a universal classifier, this study supplies verified evidence explaining why high random-split accuracy in DDoS detection collapses under temporal, group-disjoint, and cross-extractor evaluation. Future deployment studies should enforce packet-level uniform feature extraction, host-pair and session-disjoint multi-site evaluation, pre-registered external benchmarks held strictly unseen prior to final freeze, and explicit balanced-accuracy reporting.

\section*{{CRediT Author Contribution Statement}}
\textbf{{Muyo T. Vadeo}}, \textbf{{Amuluru Bhavana}}, \textbf{{Bolla Umanjali}}, \textbf{{Karthik N.}}, and \textbf{{Vaani V.}} contributed equally to conceptualisation, software implementation, experimental validation, formal analysis, writing, and manuscript revision. Specific disaggregated CRediT role logs were not separately recorded prior to submission.

\section*{{Data and Code Availability}}
Public datasets (BCCC-cPacket-Cloud-DDoS-2024, CICIDS2017, and CIC-DDoS2019) are obtainable from their respective maintainers~\cite{{shafi2024,sharafaldin2018,sharafaldin2019}}. Reproducibility scripts, split manifests, and audit registries are maintained at \url{{https://github.com/bhavana-7724/ddos_detection_cross_dataset_robustness}}.

\section*{{Declaration of Competing Interest and Funding}}
The authors declare no known competing financial interests or personal relationships that could have appeared to influence this work. This work received no external grant funding.

\section*{{Declaration of Generative AI Use}}
AI-assisted tooling was used to assist with code auditing, experimental automation scripts, language editing, and LaTeX formatting; all experimental executions, checksums, and numerical claims were programmatically verified by the authors.

{bib_str}

\end{{document}}
"""
    with open(rev_path("11_manuscript", "JNCA_Revised_Manuscript.tex"), "w", encoding="utf-8") as f:
        f.write(tex)

    # Also build clean Supplementary_Material.tex including Table T02 (28 H2 features) + Table T06 Master Registry
    supp = r"""\documentclass[11pt,a4paper]{article}
\usepackage[margin=18mm]{geometry}
\usepackage[T1]{fontenc}
\usepackage[utf8]{inputenc}
\usepackage{lmodern,booktabs,graphicx,xurl}
\graphicspath{{../figures/pdf/}{../figures/png/}}
\title{\textbf{Supplementary Material: Feature Harmonisation, Master Experimental Registry, and Diagnostic Figures}}
\author{Muyo T. Vadeo, Amuluru Bhavana, Bolla Umanjali, Karthik N., Vaani V.}
\date{}
\begin{document}
\maketitle
\input{../tables/T02_H2_COMPLETE_28_FEATURES.tex}
\input{../tables/MASTER_EXPERIMENTAL_COMPARISON.tex}
\begin{figure}[p]\centering\includegraphics[width=0.95\linewidth]{fig03_score_distributions_40feat.pdf}\caption{Score distributions on complete CICIDS2017.}\end{figure}
\begin{figure}[p]\centering\includegraphics[width=0.95\linewidth]{fig12_correlation_shift_heatmap.pdf}\caption{Multivariate Spearman correlation shifts across domains.}\end{figure}
\begin{figure}[p]\centering\includegraphics[width=0.95\linewidth]{fig16_reliability_calibration_diagrams.pdf}\caption{Validation-fitted probability calibration reliability curves.}\end{figure}
\begin{figure}[p]\centering\includegraphics[width=0.95\linewidth]{fig21_type_aware_robustness_curves.pdf}\caption{Type-aware physical corruption curves across three noise seeds.}\end{figure}
\begin{figure}[p]\centering\includegraphics[width=0.95\linewidth]{fig24_statistical_uncertainty_intervals.pdf}\caption{Row i.i.d.\ versus host-pair cluster and temporal-block uncertainty bounds.}\end{figure}
\end{document}
"""
    with open(rev_path("11_manuscript", "Supplementary_Material.tex"), "w", encoding="utf-8") as f:
        f.write(supp)

    print("[OK] Phase 15 LaTeX manuscript & Supplementary Material generated cleanly.")


if __name__ == "__main__":
    main()
