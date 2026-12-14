"""Generate verified inline LaTeX tables directly from audited COMPUTER_NETWORKS_FINAL CSVs."""

from pathlib import Path
import pandas as pd


def build_inline_tables(fin_root: Path) -> dict[str, str]:
    """Return dictionary mapping table keys to complete editable LaTeX table blocks."""
    ext_df = pd.read_csv(fin_root / "01_EXTERNAL_VALIDATION/EXPANDED_EXTERNAL_RESULTS.csv")
    repro_df = pd.read_csv(fin_root / "04_CHECKPOINT_REPRODUCIBILITY/MODEL_REPRODUCTION_COMPARISON.csv")
    m3_rec = pd.read_csv(fin_root / "04_CHECKPOINT_REPRODUCIBILITY/M3_REFIT_RECONCILIATION.csv")
    auc_df = pd.read_csv(fin_root / "03_BELOW_CHANCE_AUC/INDEPENDENT_AUC_RECALCULATION.csv")
    score_df = pd.read_csv(fin_root / "03_BELOW_CHANCE_AUC/SCORE_DISTRIBUTION_STATISTICS.csv")
    s_med = score_df.set_index(["Configuration", "Class"])["Median"].to_dict()

    tabs = {}

    # Table 1: Related Work
    tabs["tab01"] = r"""\begin{table}[htbp]
\centering
\scriptsize
\setlength{\tabcolsep}{3pt}
\caption{Comparison with peer-reviewed cloud and cross-dataset DDoS detection studies. Reported metrics from within-collection studies reflect different splits, label formulations, and feature sets and are not directly commensurable with cross-dataset evaluation.}
\label{tab:related_work}
\resizebox{\textwidth}{!}{%
\begin{tabular}{@{} >{\raggedright\arraybackslash}p{2.35cm} >{\raggedright\arraybackslash}p{2.05cm} >{\raggedright\arraybackslash}p{2.85cm} >{\raggedright\arraybackslash}p{2.05cm} >{\raggedright\arraybackslash}p{1.05cm} >{\raggedright\arraybackslash}p{1.05cm} >{\raggedright\arraybackslash}p{3.0cm} @{}}
\toprule
Study & Dataset(s) & Method & Split Protocol & Ext.\ Val. & Robust. & Reported Result \& Limitation \\
\midrule
Shafi et al.\ (2024a,b)~\cite{shafi2024,shafi2024ntlflowlyzer} & BCCC-2024 & NTLFlowLyzer + RF + ANOVA/IG/ET (316 feats) & Within-dataset split & No & No & RF benchmark $\approx 94\%$ acc.; cross-extractor shift untested \\
Le et al.\ (2025)~\cite{le2025} & BCCC-2024 & DDoSBERT + Mutual Info & Within-dataset random split & No & No & $98.98\%$ acc.\ (cited in~\cite{tawalbeh2026}); leakage/shift untested \\
Tawalbeh et al.\ (2026)~\cite{tawalbeh2026} & BCCC-2024 & 7 ML + 1D-CNN ($273 \to 50$ / $77$ feats) & Within-dataset holdout & No & No & RF $95\%$ acc., $94\%$ prec.; boosting $\approx 93\%$; unseen traffic deferred \\
Abiramasundari \& Ramaswamy (2025)~\cite{abiramasundari2025} & CICIDS2017 / 2018 / 2019 & Supervised ML + PCA/FS ($79 \to 61$ feats) & Within-dataset holdout & No & No & $98.6\%$--$99\%$ in-domain acc.; no cross-extractor alignment \\
Bocu \& Iavich (2024)~\cite{bocu2024lowrate} & Low-rate DDoS benchmarks & ML ensemble detectors & Within-benchmark & No & Partial & Strong low-rate in-domain $F_1$; cross-tool transfer untested \\
Sarhan et al.\ (2022)~\cite{sarhan2022standard} & 4 NetFlow IDS collections & Standardised NetFlow schema & Cross-dataset transfer & Yes & No & Schema alignment alone leaves large cross-domain drops \\
D'hooge et al.\ (2020)~\cite{dhooge2020inter} & CICIDS2017 / CSE-CIC-2018 & Supervised ML classifiers & Inter-dataset transfer & Yes & No & Quantifies severe generalisation drop between collections \\
Elangovan et al.\ (2026)~\cite{elangovan2026} & Multiple IDS benchmarks & Cross-dataset semantic \& temporal eval. & Temporal \& cross-dataset & Yes & Partial & Documents temporal/semantic drops; lacks BCCC-2024 audit \\
Engelen et al.\ (2021)~\cite{engelen2021} & CICIDS2017 & CICFlowMeter reconstruction audit & Artifact diagnosis & N/A & N/A & Exposes extractor bugs, duplicates, and labelling errors \\
Arp et al.\ (2022)~\cite{arp2022dos} & Security ML benchmarks & Leakage \& base-rate pitfall taxonomy & Methodological audit & Across domains & N/A & Formalises spurious correlations and sampling dependence \\
\midrule
Present Study (2026) & BCCC-2024, CICIDS2017 (2.83M), CIC-DDoS2019 (Full 2-Day), Blind IDS2018 & RF, XGB, CatBoost, LightGBM, LR, iForest, Soft Voting, OOF Stacking (28 H2) & $S_0$--$S_4$, Mixed M3, Zero-Shot & Yes (Multi-campaign) & Yes (18 stresses) & 3-class $94.42\%$; M3 $H_{F_1}=94.96\%$; Chrono $63.57\%$; $G_5$ $90.00\%$ corrupt; ext.\ recall $1.685\%$ \\
\bottomrule
\end{tabular}}
\end{table}"""

    # Table 2: Datasets and Pre-Freeze Scope
    tabs["tab02"] = r"""\begin{table}[htbp]
\centering
\scriptsize
\setlength{\tabcolsep}{3.5pt}
\caption{Benchmark collections, flow-extractor provenance, valid sample counts, and pre-freeze exposure status across all evaluated campaigns.}
\label{tab:datasets}
\resizebox{\textwidth}{!}{%
\begin{tabular}{@{} >{\raggedright\arraybackslash}p{3.1cm} >{\raggedright\arraybackslash}p{2.0cm} r r r >{\raggedright\arraybackslash}p{3.6cm} @{}}
\toprule
Collection / Scope & Extractor & Valid Flows & Benign & Attack & Role \& Pre-Freeze Status \\
\midrule
BCCC-cPacket-Cloud-DDoS-2024~\cite{shafi2024} & NTLFlowLyzer & 700,774 & 413,199 & 287,575$^{\dagger}$ & Primary 3-class (228,469 Attack + 59,106 Suspicious) \& M3 train/test \\
CICIDS2017 Complete (8 CSVs)~\cite{sharafaldin2018} & CICFlowMeter & 2,830,743 & 2,273,097 & 557,646 & Full 40-feat zero-shot evaluation target (14 intrusion classes) \\
CICIDS2017 Friday DDoS & CICFlowMeter & 225,745 & 97,718 & 128,027 & Represented M3 binary source/test (1 attack host pair) \\
CIC-DDoS2019 (2-File Subset)~\cite{sharafaldin2019} & CICFlowMeter & 916,859 & 8,802 & 908,057 & Previously inspected external development baseline (NOT blind) \\
CIC-DDoS2019 (Expanded Remaining) & CICFlowMeter & 69,510,778 & 105,026 & 69,405,752 & Newly evaluated Day 03-11 (new) + Day 01-12 files \\
CIC-DDoS2019 (Pooled Both Days) & CICFlowMeter & 70,427,637 & 113,828 & 70,313,809 & Combined 18-file evaluation (all available captures) \\
CSE-CIC-IDS2018 (3 DoS/DDoS Days) & CICFlowMeter & 3,145,724 & 1,803,682 & 1,342,042 & Unexamined pre-frozen blind DoS/DDoS benchmark (Excel $2^{20}$ cap) \\
CSE-CIC-IDS2018 (Day 14-02 Control) & CICFlowMeter & 1,048,575 & 667,626 & 380,949 & Separate BruteForce non-DoS negative control \\
\bottomrule
\multicolumn{6}{@{}p{0.96\textwidth}@{}}{$^{\dagger}$Merged binary Attack+Suspicious on BCCC; exact 3-class splits are $490,541$ train / $105,116$ val / $105,117$ test. Embedded repeated CSV header rows stripped cleanly (1 row on Day 16-02). Planned \texttt{Thuesday-20-02-2018} capture was omitted prior to evaluation and is excluded from pooled IDS2018 totals.}
\end{tabular}}
\end{table}"""

    # Table 3: Model Hyperparameters & Weights
    tabs["tab03"] = r"""\begin{table}[htbp]
\centering
\scriptsize
\setlength{\tabcolsep}{4pt}
\caption{Model architectures, exact verified hyperparameter configurations, and meta-learner weights recovered from codebase and frozen checkpoints.}
\label{tab:models}
\resizebox{\textwidth}{!}{%
\begin{tabular}{@{} >{\raggedright\arraybackslash}p{3.2cm} >{\raggedright\arraybackslash}p{2.7cm} >{\raggedright\arraybackslash}p{5.8cm} >{\raggedright\arraybackslash}p{3.2cm} @{}}
\toprule
Model / Stage & Scope & Verified Configuration & Source / Checksum Note \\
\midrule
Historical 3-Class RF / XGB / CatBoost & BCCC-2024 (319p, Optuna 3 trials) & RF: $n\_est=84$, depth $=17$, min\_split $=3$, balanced; XGB: $n\_est=98$, depth $=6$, $\eta=0.1522$; CatBoost: iter $=94$, depth $=6$, $\eta=0.0970$ & \texttt{run\_experiment.py}; hydrated \texttt{processed\_\allowbreak data.pkl} \\
40-Feat Common Stacking & BCCC $\to$ CICIDS2017 (40 raw) & Same base params + default \texttt{StackingClassifier} 5-fold CV; Meta-LR ($C=1.0$, max\_iter $=1000$) & \texttt{common\_\allowbreak stacking.pkl} (\texttt{1ece75fc...}) \\
Mixed M3 Stacking (RF, XGB, CatBoost $\to$ OOF LR) & H2 28-feat (Frozen M3, $G_1$, $G_5$, $S_0$--$S_4$) & RF: $100$ trees, depth $=15$, min\_split $=10$; XGB: $100$, depth $=6$, $\eta=0.10$, subsamp $=0.8$, col $=0.8$; CatBoost: $100$, depth $=6$, $\eta=0.10$, $\ell_2=5$; 3-fold OOF LR ($C=1.0$, max\_iter $=500$) & Frozen M3 LR coefs $[6.6342, 2.4878, 0.8423]^\top$, intercept $-3.8959$ (\texttt{5f50c177...}) \\
$G_5$ / $G_7$ Robustness Extensions & H2 28-feat (80k $\times 2$ / blend) & $G_5$: concatenates M3 (80k) with $0.05\,\sigma_{\text{BCCC}}$ Gaussian jitter copy (160k, seed 77); $G_7$: probability average $0.5\,p_{G_1} + 0.5\,p_{G_5}$ & \texttt{run\_timing\_\allowbreak and\_robustness\_\allowbreak suite.py} \\
Contemporary Baselines & H2 28-feat (M3 80k / 40k / BCCC 80k) & LR (\texttt{StandardScaler}, $C=1.0$); LightGBM ($100$ trees, $31$ leaves, depth $=6$); Isolation Forest ($100$ trees, contam $=0.05$, 40k Benign); CW-XGB (balanced sample weights); Soft Voting (equal mean) & \texttt{BASELINE\_COMPARISON.csv}; clean rerun timings \\
\bottomrule
\end{tabular}}
\end{table}"""

    # Table 4: Historical Repro + M3 Refit Reconciliation
    repro_rows = []
    for _, r in repro_df.iterrows():
        m_name = str(r["Model"]).replace("_", "\\_")
        st_name = str(r["Stage"]).replace("_", "\\_")
        repro_rows.append(
            f"{m_name} & {st_name} & {r['Accuracy']*100:.4f} & {r['Macro_F1']*100:.4f} & {r['Prediction_Agreement_vs_Orig']*100:.4f} & {r['Mean_Abs_Prob_Diff']:.2e} & {r['Max_Abs_Prob_Diff']:.2e} \\\\"
        )
    # Append per_stratum_seed42 row from m3_rec
    p_row = m3_rec[m3_rec["Sampling_Mode"] == "per_stratum_seed42"].iloc[0]
    repro_rows.append(
        f"M3\\_Refit\\_PerStratumRNG & n\\_jobs={int(p_row['n_jobs'])}, per-stratum seed 42 & --- & --- & {100.0*(1.0 - p_row['BCCC_Flips_0.50']/105117):.4f} & {p_row['BCCC_MAE_dp']:.2e} & {p_row['BCCC_Max_dp']:.2e} \\\\"
    )
    tabs["tab04"] = (
        r"""\begin{table}[htbp]
\centering
\scriptsize
\setlength{\tabcolsep}{3.5pt}
\caption{Hydrated historical three-class checkpoint verification (\texttt{checkpoints/stacking\_model.pkl} and \texttt{tuned\_models.pkl}), clean reconstructions on \texttt{processed\_data.pkl}, and Frozen-vs-Refitted Mixed M3 RNG/threading sensitivity.}
\label{tab:historical_repro}
\resizebox{\textwidth}{!}{%
\begin{tabular}{@{} l l r r r r r @{}}
\toprule
Model & Stage / Environment & Acc.\ (\%) & Macro-$F_1$ (\%) & Agree.\ (\%) & MAE $|\Delta p|$ & Max $|\Delta p|$ \\
\midrule
"""
        + "\n".join(repro_rows)
        + "\n"
        + r"""\midrule
\multicolumn{7}{@{}p{0.96\textwidth}@{}}{\textit{M3 Refit Flip Reconciliation:} Per-stratum \texttt{RandomState(42)} initialization yields $68$ flips at $\tau=0.50$ ($87$ at $\tau^*=0.80$, $\max|\Delta p|=0.1907$, BCCC Test $N=105{,}117$) due solely to XGBoost/library OpenMP summation, whereas sequential shared-state \texttt{rng} yields $590/516$ flips ($n\_jobs=1$) and $628/522$ flips ($n\_jobs=4$); all converge near $H_{F_1}\approx 94.96\%$.} \\
\bottomrule
\end{tabular}}
\end{table}"""
    )

    # Table 5: Strict Splits
    tabs["tab05"] = r"""\begin{table}[htbp]
\centering
\scriptsize
\setlength{\tabcolsep}{3.5pt}
\caption{Controlled strict-split comparison of CatBoost and leakage-free OOF Stacking on BCCC-2024 and CICIDS2017 Friday (separating diagnostic $\tau=0.50$ from validation-calibrated $\tau_{\text{val}}$).}
\label{tab:strict_splits}
\resizebox{\textwidth}{!}{%
\begin{tabular}{@{} l l r r r r r l @{}}
\toprule
Split Protocol & Model & $F_1$ @ 0.50 (\%) & FPR @ 0.50 (\%) & Val $\tau^*$ & $F_1$ @ $\tau^*$ (\%) & ROC-AUC & Primary Behaviour \\
\midrule
S0\_BCCC\_Full & CatBoost & 90.54 & 1.20 & 0.35 & 90.46 & 0.9630 & In-domain upper bound \\
S0\_BCCC\_Full & Stacking & 90.95 & 1.98 & 0.55 & 90.99 & 0.9653 & In-domain upper bound \\
S0\_BCCC\_Match80k & CatBoost & 90.40 & 1.24 & 0.40 & 90.44 & 0.9621 & Size-controlled ref. \\
S0\_BCCC\_Match80k & Stacking & 90.69 & 2.13 & 0.65 & 90.70 & 0.9638 & Size-controlled ref. \\
S1\_BCCC\_FeatDisjoint\_Full & CatBoost & 0.00 & 0.00 & 0.20 & 99.71 & 0.9924 & Cluster shift (0.20 cliff) \\
S1\_BCCC\_FeatDisjoint\_Full & Stacking & 0.00 & 0.00 & 0.20 & 0.00 & 0.9924 & Giant cluster $p=0.1040$ \\
S1\_BCCC\_FeatDisjoint\_Match80k & CatBoost & 0.00 & 0.00 & 0.20 & 99.71 & 0.9924 & Cluster shift (0.20 cliff) \\
S1\_BCCC\_FeatDisjoint\_Match80k & Stacking & 0.00 & 0.00 & 0.20 & 99.71 & 0.9924 & Smaller giant cluster \\
S2\_BCCC\_HostPair\_Full & CatBoost & 81.48 & 0.75 & 0.45 & 81.67 & 0.8528 & Moderate host drop \\
S2\_BCCC\_HostPair\_Full & Stacking & 66.08 & 3.46 & 0.30 & 60.34 & 0.6918 & Group OOF shrinkage \\
S2\_BCCC\_HostPair\_Match80k & CatBoost & 81.46 & 0.78 & 0.45 & 81.65 & 0.8548 & Host-pair disjoint \\
S2\_BCCC\_HostPair\_Match80k & Stacking & 80.62 & 2.06 & 0.80 & 80.32 & 0.8321 & Balanced OOF prior \\
S3\_BCCC\_Chrono\_Full & CatBoost & 67.63 & 2.88 & 0.20 & 68.32 & 0.7963 & Temporal drift drop \\
S3\_BCCC\_Chrono\_Full & Stacking & 63.57 & 100.00 & 0.75 & 70.56 & 0.7869 & OOF intercept $+0.7534$ \\
S4\_BCCC\_Day4\_Holdout & CatBoost & 69.84 & 5.75 & 0.45 & 69.74 & 0.8236 & 5 unseen activities \\
S4\_BCCC\_Day4\_Holdout & Stacking & 69.99 & 13.89 & 0.85 & 70.63 & 0.8348 & 5 unseen activities \\
S3\_CICIDS\_Fri\_Chrono & CatBoost & 99.25 & 0.35 & 0.40 & 99.23 & 0.9998 & 1 shared attack pair \\
S3\_CICIDS\_Fri\_Chrono & Stacking & 99.25 & 0.36 & 0.50 & 99.25 & 0.9998 & 1 shared attack pair \\
\bottomrule
\end{tabular}}
\end{table}"""

    # Table 6: Cross-dataset & AUC Forensics (generated dynamically from verified CSVs!)
    auc_lines = []
    for _, r in auc_df.iterrows():
        cfg = r["Configuration"]
        esc = cfg.replace("_", "\\_")
        mb = s_med.get((cfg, "Benign"), float("nan"))
        ma = s_med.get((cfg, "Attack"), float("nan"))
        auc_lines.append(
            f"{esc} & {r['BCCC_Internal_AUC']:.4f} & {r['CICIDS2017_AUC_Sklearn']:.6f} & {r['CICIDS2017_AUC_MannWhitney_Rank']:.6f} & {r['CICIDS2017_Complement_AUC_1_minus_s']:.4f} & {mb:.4f} & {ma:.4f} \\\\"
        )
    tabs["tab06"] = (
        r"""\begin{table}[htbp]
\centering
\scriptsize
\setlength{\tabcolsep}{3.2pt}
\caption{Complete 40-feature zero-shot cross-dataset evaluation on all $2{,}830{,}743$ CICIDS2017 flows: independent Mann--Whitney rank verification, score-complement symmetry, base-learner ablations, and median score inversion.}
\label{tab:cross_auc_ablation}
\resizebox{\textwidth}{!}{%
\begin{tabular}{@{} l r r r r r r @{}}
\toprule
Model / Ablation Configuration & BCCC Int.\ AUC & CICIDS Sklearn & CICIDS Rank AUC & $1 - s$ AUC & Med.\ Benign & Med.\ Attack \\
\midrule
"""
        + "\n".join(auc_lines)
        + "\n"
        + r"""\bottomrule
\end{tabular}}
\end{table}"""
    )

    # Table 7: Expanded External & Blind Evaluation (read directly from upgraded EXPANDED_EXTERNAL_RESULTS.csv!)
    target_models = [
        "Frozen_M3_Stacking",
        "G5_JitterAug_Stacking",
        "M3_RandomForest",
        "M3_IsolationForest_Raw",
        "M3_IsolationForest_Quantile",
        "Baseline_Always_Benign",
        "Baseline_Always_Attack",
    ]
    pool_labels = [
        ("CICDDoS2019_PrevExamined_2File", "CIC-DDoS2019 (Prev.\\ 2-File)"),
        ("CICDDoS2019_Day03_11_NewOnly", "CIC-DDoS2019 Day 03-11 (New)"),
        ("CICDDoS2019_Day01_12_All", "CIC-DDoS2019 Day 01-12 (All)"),
        ("CICDDoS2019_Expanded_All", "CIC-DDoS2019 Pooled (18 Files)"),
        ("CSE_CIC_IDS2018_Blind_DoS_DDoS_Pooled", "CSE-CIC-IDS2018 Blind DoS/DDoS"),
        ("CSE_CIC_IDS2018_BruteForce_NegControl", "CSE-CIC-IDS2018 BruteForce Ctrl"),
    ]
    t7_lines = []
    for pid, plab in pool_labels:
        sub = ext_df[(ext_df["Pool_ID"] == pid) & (ext_df["Threshold_Mode"].isin(["Val_Selected", "Trivial"]))]
        for mid in target_models:
            mrows = sub[sub["Model_ID"] == mid]
            if len(mrows) == 0:
                continue
            r = mrows.iloc[0]
            prec_s = "---" if pd.isna(r["Attack_Precision"]) else f"{r['Attack_Precision']*100:.2f}"
            auc_s = f"{r['ROC_AUC']:.4f}"
            mlab = mid.replace("_", "\\_")
            t7_lines.append(
                f"{plab} & {mlab} & {int(r['Total_Flows']):,} & {r['Accuracy']*100:.2f} & {prec_s} & {r['Attack_Recall']*100:.2f} & {r['Attack_F1']*100:.2f} & {r['FPR']*100:.2f} & {r['Balanced_Accuracy']*100:.2f} & {auc_s} \\\\"
            )
    tabs["tab07"] = (
        r"""\begin{table}[htbp]
\centering
\scriptsize
\setlength{\tabcolsep}{2.6pt}
\caption{Expanded CIC-DDoS2019 (Day 03-11 and Day 01-12) and genuinely unexamined blind CSE-CIC-IDS2018 evaluation using strictly pre-frozen models at validation-selected thresholds ($\tau^*$).}
\label{tab:expanded_blind_external}
\resizebox{\textwidth}{!}{%
\begin{tabular}{@{} l l r r r r r r r r @{}}
\toprule
External Pool & Model ($\tau^*$) & Flows & Acc.\ (\%) & Prec.\ (\%) & Rec.\ (\%) & $F_1$ (\%) & FPR (\%) & Bal.\ Acc & AUC \\
\midrule
"""
        + "\n".join(t7_lines)
        + "\n"
        + r"""\midrule
\multicolumn{10}{@{}p{0.96\textwidth}@{}}{\textit{AUC Provenance Note:} ROC-AUC values for \texttt{Prev.\ 2-File} ($916{,}859$), \texttt{Blind DoS/DDoS} ($3{,}145{,}724$), and \texttt{BruteForce Ctrl} ($1{,}048{,}575$) are exact full-population computations across $100\%$ of flows; multi-million-row \texttt{Day 03-11}, \texttt{Day 01-12}, and \texttt{18-File} ROC-AUCs reflect chunked strided pool reservoirs ($\le 125{,}000$ stratified/strided rows per capture), while all confusion counts, Recall, Precision, FPR, $F_1$, and Balanced Accuracy cover $100\%$ of $74{,}621{,}936$ flows.} \\
\bottomrule
\end{tabular}}
\end{table}"""
    )

    # Table 8: Dual Extractor
    tabs["tab08"] = r"""\begin{table}[htbp]
\centering
\scriptsize
\setlength{\tabcolsep}{3.2pt}
\caption{Same-PCAP dual-extractor capture-disjoint $2\times 2$ cross-extractor matrix ($\tau=0.50$) and common-extractor generalisation check ($\tau^*=0.80$) using identical UNB CIC-DDoS2019 TCP captures processed with \texttt{NTLFlowLyzer} (\texttt{d99cd53}) and \texttt{CICFlowMeter-4.0} (\texttt{98a5eba}).}
\label{tab:dual_extractor}
\resizebox{\textwidth}{!}{%
\begin{tabular}{@{} l l l r r r r r @{}}
\toprule
\multicolumn{8}{l}{\textit{Panel A: Capture-Disjoint $2\times 2$ Cross-Extractor Transfer Matrix (Domain A: Morning Portmap; Domain B: Midday Syn/UDPLag)}} \\
Direction & Train Extractor & Test Extractor & Train / Test $N$ & Rec.\ (\%) & FPR (\%) & $F_1$ (\%) & ROC-AUC \\
\midrule
A to B & NTLFlowLyzer & NTLFlowLyzer & 3,036 / 16,289 & 57.91 & 12.61 & 71.88 & 0.8425 \\
A to B & NTLFlowLyzer & CICFlowMeter & 3,036 / 12,388 & 40.61 & 1.57 & 57.54 & 0.9263 \\
A to B & CICFlowMeter & NTLFlowLyzer & 2,638 / 16,289 & 28.63 & 1.42 & 44.40 & 0.7141 \\
A to B & CICFlowMeter & CICFlowMeter & 2,638 / 12,388 & 41.66 & 1.73 & 58.57 & 0.8403 \\
B to A & NTLFlowLyzer & NTLFlowLyzer & 16,289 / 3,036 & 85.99 & 5.85 & 87.96 & 0.9675 \\
B to A & NTLFlowLyzer & CICFlowMeter & 16,289 / 2,638 & 71.22 & 7.56 & 72.64 & 0.9009 \\
B to A & CICFlowMeter & NTLFlowLyzer & 12,388 / 3,036 & 48.62 & 10.16 & 58.88 & 0.9090 \\
B to A & CICFlowMeter & CICFlowMeter & 12,388 / 2,638 & 94.15 & 1.29 & 94.92 & 0.9943 \\
\midrule
\multicolumn{8}{l}{\textit{Panel B: Common-Extractor Generalisation on Same Pooled Real CIC-DDoS2019 PCAPs ($\tau^*=0.80$)}} \\
Trained Model & Extracted Target & Test $N$ (Pos/Neg) & Rec.\ (\%) & FPR (\%) & Bal.\ Acc & ROC-AUC & Note \\
\midrule
BCCC\_Only\_NTL\_Trained & NTLFlowLyzer\_Matched & 19,325 (14,137/5,188) & 0.47 & 0.21 & 50.13 & 0.1753 & Zero-shot same tool \\
BCCC\_Only\_NTL\_Trained & CICFlowMeter\_Matched & 15,026 (9,828/5,198) & 0.94 & 2.33 & 49.30 & 0.1557 & Zero-shot cross tool \\
Frozen\_M3\_Mixed & NTLFlowLyzer\_Matched & 19,325 (14,137/5,188) & 0.47 & 0.00 & 50.23 & 0.3723 & Mixed + same tool \\
Frozen\_M3\_Mixed & CICFlowMeter\_Matched & 15,026 (9,828/5,198) & 0.13 & 1.58 & 49.28 & 0.4175 & Mixed + cross tool \\
\bottomrule
\end{tabular}}
\end{table}"""

    # Table 9: Shift & Calibration
    tabs["tab09"] = r"""\begin{table}[htbp]
\centering
\scriptsize
\setlength{\tabcolsep}{3.5pt}
\caption{Quantitative domain-shift metrics across feature extractors and post-hoc validation-fitted probability calibration results.}
\label{tab:shift_calibration}
\resizebox{\textwidth}{!}{%
\begin{tabular}{@{} l r r r r r r @{}}
\toprule
\multicolumn{7}{l}{\textit{Panel A: Post-Hoc Calibration (Fitted Strictly on BCCC\_Val + CICIDS\_Fri\_Val, Evaluated Held-Out at $\tau=0.50$ / $\tau^*=0.80$)}} \\
Domain \& Calibrator & ROC-AUC & Brier & Log-Loss & 15-Bin ECE & $F_1$ @ 0.50 (\%) & $F_1$ @ 0.80 (\%) \\
\midrule
BCCC\_2024\_Test (Uncalibrated\_M3) & 0.9624 & 0.0616 & 0.2121 & 0.0200 & 90.27 & 90.47 \\
BCCC\_2024\_Test (Sigmoid) & 0.9624 & 0.0611 & 0.2100 & 0.0248 & 90.39 & 90.47 \\
BCCC\_2024\_Test (Isotonic) & 0.9624 & 0.0583 & 0.1968 & 0.0025 & 90.30 & 89.74 \\
CICIDS2017\_Friday\_Test (Uncalibrated\_M3) & 0.9999 & 0.0009 & 0.0131 & 0.0105 & 99.92 & 99.92 \\
CICIDS2017\_Friday\_Test (Sigmoid) & 0.9999 & 0.0008 & 0.0119 & 0.0091 & 99.92 & 99.92 \\
CICIDS2017\_Friday\_Test (Isotonic) & 0.9999 & 0.0008 & 0.0042 & 0.0012 & 99.90 & 99.87 \\
CIC-DDoS2019\_External\_2File (Uncalibrated\_M3) & 0.7001 & 0.9079 & 3.4395 & 0.9396 & 3.35 & 3.31 \\
CIC-DDoS2019\_External\_2File (Sigmoid) & 0.7001 & 0.9230 & 3.7001 & 0.9479 & 3.35 & 3.31 \\
CIC-DDoS2019\_External\_2File (Isotonic) & 0.6344 & 0.9334 & 13.7105 & 0.9541 & 3.31 & 1.86 \\
\midrule
\multicolumn{7}{@{}p{0.96\textwidth}@{}}{\textit{Panel B: Cross-Domain Benign Classifier Separability, Header Sanitisation Sensitivity \& Dependency Shift}} \\
\multicolumn{7}{@{}p{0.96\textwidth}@{}}{Benign-Domain Logistic AUC: BCCC vs.\ CICIDS2017 $= 0.9901$; BCCC vs.\ CIC-DDoS2019 $= 0.9854$. TreeSHAP Spearman $\rho$: Within-BCCC $= 0.8522$, Within-CICIDS $= 0.7969$, Cross-Domain $= -0.2961$.} \\
\multicolumn{7}{@{}p{0.96\textwidth}@{}}{Spearman Corr.\ Frobenius Shift: vs.\ CIC Fri $= 16.79$; vs.\ CIC All $= 12.58$; vs.\ CIC-DDoS2019 $= 19.12$ (top KS: \texttt{packet\_length\_min} $=0.9963$, \texttt{bytes\_per\_sec} $=0.9066$). Replacing header $\ge 0$ clipping with training-median imputation ($21.5$\,B/pkt) yields identical external TP $=15{,}301$ ($1.6850\%$ recall, AUC $0.7001$ vs.\ $0.6999$).} \\
\bottomrule
\end{tabular}}
\end{table}"""

    # Table 10: Baselines, Timing & Imbalance Strategies
    tabs["tab10"] = r"""\begin{table}[htbp]
\centering
\scriptsize
\setlength{\tabcolsep}{3.2pt}
\caption{Contemporary baseline comparison, uninterrupted computational efficiency benchmark (8-core CPU), and class-imbalance / domain-balancing ablation.}
\label{tab:baselines_timing}
\resizebox{\textwidth}{!}{%
\begin{tabular}{@{} l l r r r r r r r @{}}
\toprule
Model ID & Train Pop. & Val $\tau^*$ & Fit (s) & Inf.\ ($\mu$s) & Rep.\ $H_{F_1}$ (0.50 / $\tau^*$) & Ext19 Rec.\ @ $\tau^*$ (\%) & Ext19 Bal.\ Acc & Ext19 Exact AUC \\
\midrule
01\_LogisticRegression & M3 (80k) & 0.75 & 1.56 & 0.80 & 91.14 / 86.22 & 1.670 & 47.59 & 0.4658 \\
02\_RandomForest & M3 (80k) & 0.50 & 4.96 & 11.65 & 95.00 / 95.00 & 1.692 & 50.64 & 0.6566 \\
03\_XGBoost & M3 (80k) & 0.55 & 1.30 & 1.71 & 94.84 / 94.84 & 1.697 & 50.68 & 0.5680 \\
04\_CatBoost & M3 (80k) & 0.50 & 4.50 & 0.77 & 94.80 / 94.80 & 2.581 & 50.96 & 0.4883 \\
05\_LightGBM & M3 (80k) & 0.50 & 1.93 & 14.29 & 95.00 / 95.00 & 1.692 & 50.62 & 0.6497 \\
06\_IsolationForest\_BenignOnly & M3 Benign Only (40k) & 0.75 & 1.01 & 6.40 & 1.96 / 0.41 & 33.881$^{a}$ & 63.25 & 0.6823 \\
07\_ClassWeighted\_XGBoost & M3 (80k) & 0.55 & 1.36 & 1.93 & 94.84 / 94.84 & 1.697 & 50.68 & 0.5680 \\
08\_SoftVoting\_RF\_XGB\_CAT & M3 (80k) & 0.50 & 9.08 & 17.70 & 94.89 / 94.89 & 1.697 & 50.64 & 0.5986 \\
09\_Stacking\_3FoldOOF & M3 (80k) & 0.80 & 32.00 & 19.52 & 94.85 / 94.98 & 1.685 & 50.66 & 0.6324 \\
\midrule
\multicolumn{9}{l}{\textit{Class-Imbalance \& Domain-Balancing Strategies (80k Training Pool, Diagnostic $\tau=0.50$, Stacking Architecture):}} \\
IMB\_01\_NoCorrection\_BCCC & Train $N=80,000$ & 0.50 & --- & --- & BCCC $F_1=90.40$\% | Fri $F_1=0.00$\% & 0.0021 & --- & 0.2501 \\
IMB\_02\_ClassWeighted\_BCCC & Train $N=80,000$ & 0.50 & --- & --- & BCCC $F_1=90.40$\% | Fri $F_1=0.00$\% & 0.0112 & --- & 0.1993 \\
IMB\_03\_Undersampled\_BCCC & Train $N=65,658$ & 0.50 & --- & --- & BCCC $F_1=90.43$\% | Fri $F_1=0.01$\% & 0.0121 & --- & 0.2233 \\
IMB\_04\_Oversampled\_BCCC & Train $N=94,342$ & 0.50 & --- & --- & BCCC $F_1=90.48$\% | Fri $F_1=0.00$\% & 0.3583 & --- & 0.2195 \\
IMB\_05\_Mixed\_Uniform\_M2 & Train $N=80,000$ & 0.50 & --- & --- & BCCC $F_1=90.26$\% | Fri $F_1=99.90$\% & 1.6852 & --- & 0.5255 \\
IMB\_06\_DomainClassBalanced\_M3 & Train $N=80,000$ & 0.50 & --- & --- & BCCC $F_1=90.22$\% | Fri $F_1=99.90$\% & 1.6855 & --- & 0.5027 \\
\multicolumn{9}{@{}p{0.96\textwidth}@{}}{{\textit{Note:} Separately, BCCC-only Class-Weighted XGBoost achieves $90.66\%$ BCCC $F_1$ but $0.00\%$ CICIDS Friday $F_1$ ($4.10$\,s). $^{a}$Raw ($0.5-s_{\mathrm{raw}}$) IF scoring yields $36.27\%$ recall ($23.38\%$ $H_{F_1}$ at $0.50$, $10.75\%$ FPR); quantile $[p_1,p_{99}]$ scaling yields $33.881\%$ @ $\tau^*=0.75$ and $1.96\%$ $H_{F_1}$ @ $0.50$. Ext19 AUCs in the top block show full-population exact checks ($N=916{,}859$).}} \\
\bottomrule
\end{tabular}}
\end{table}"""

    # Table 11: Robustness + G5 Grouped OOF
    tabs["tab11"] = r"""\begin{table}[htbp]
\centering
\scriptsize
\setlength{\tabcolsep}{3.0pt}
\caption{Held-out multi-seed corruption robustness verification ($\text{seeds}=\{42,123,2026\}$ across all $18$ stress conditions) and external CIC-DDoS2019 provenance.}
\label{tab:sec15_robustness}
\resizebox{\textwidth}{!}{%
\begin{tabular}{@{} l r r r r r r r r r @{}}
\toprule
Model (Own Val $\tau^*$) & Clean $H_{F_1}$ & Mean Corrupt & Mean Drop (pp) & Gauss $\sigma=0.05$ & Type-Aware $\sigma=0.05$ & Ext.\ Rec.\ (\%) & Ext.\ TP / FP & Ext.\ Bal.\ Acc & Ext.\ AUC \\
\midrule
Frozen\_M3\_Stacking (0.80) & 94.96 & 78.82 & 16.14 & 38.21 & 86.06 & 1.685 & 15,301 / 33 & 50.66 & 0.7001 \\
$G_1$\_MixedM3\_Stacking (0.80) & 94.98 & 79.09 & 15.89 & 40.19 & 85.16 & 1.685 & 15,301 / 33 & 50.66 & 0.6324 \\
$G_5$\_JitterAug\_Stacking (0.80) & 94.84 & 90.00 & 4.84 & 94.51 & 89.74 & 1.685 & 15,299 / 26 & 50.69 & 0.7001 \\
$G_7$\_RobustnessBlend (0.80) & 94.94 & 82.42 & 12.52 & 60.16 & 87.81 & 1.685 & 15,301 / 24 & 50.71 & 0.6581 \\
$G_5$\_GroupedOOF (0.80) & 94.83 & --- & --- & 94.51 & --- & 1.685 & --- & --- & 0.6866 \\
M3\_RF (0.50) & 95.00 & 79.86 & 15.15 & 41.79 & 90.13 & 1.692 & 15,365 / 36 & 50.64 & 0.6566 \\
\midrule
\multicolumn{10}{@{}p{0.96\textwidth}@{}}{\textit{Model-Selection Chronology Note:} Earlier noisy validation ($\sigma=0.05$ at $\tau=0.50$) favoured $G_7$ ($94.38\%$) over $G_5$ ($94.20\%$) and $G_1$ ($67.90\%$); subsequent held-out multi-seed evaluation at validation-selected $\tau^*=0.80$ across all $18$ conditions strongly favours $G_5$ ($90.00\%$ vs.\ $G_7$ $82.42\%$).} \\
\bottomrule
\end{tabular}}
\end{table}"""

    # Table 12: Statistical Uncertainty
    tabs["tab12"] = r"""\begin{table}[htbp]
\centering
\scriptsize
\setlength{\tabcolsep}{3.2pt}
\caption{Resampling sensitivity intervals ($B=1{,}000$ replicates) across i.i.d.\ row, host-pair cluster, and temporal-window block units, plus cluster concentration and paired comparisons.}
\label{tab:uncertainty}
\resizebox{\textwidth}{!}{%
\begin{tabular}{@{} l l r r r r r l @{}}
\toprule
Test Domain & Resampling Method ($\tau$) & Units & Valid Reps & $F_1$ Point (\%) & 95\% Interval (\%) & Width (pp) & Statistical Qualification \\
\midrule
BCCC\_Test & Row\_IID\_Bootstrap (0.50) & 105,117 & 1000 & 90.27 & [90.06, 90.50] & 0.44 & i.i.d.\ violated \\
BCCC\_Test & HostPair\_Cluster\_Bootstrap (0.50) & 13,430 & 1000 & 90.27 & [71.93, 95.56] & 23.64 & Descriptive sensitivity bound \\
BCCC\_Test & TimeWindow\_Block\_Bootstrap (0.50) & 390 & 1000 & 90.27 & [80.88, 94.93] & 14.05 & Descriptive sensitivity bound \\
BCCC\_Test & HostPair\_Cluster\_Bootstrap (0.80) & 13,430 & 1000 & 90.47 & [72.33, 95.64] & 23.30 & Descriptive sensitivity bound \\
CICIDS\_Fri\_Test & Row\_IID\_Bootstrap (0.80) & 33,862 & 1000 & 99.92 & [99.89, 99.95] & 0.06 & i.i.d.\ violated \\
CICIDS\_Fri\_Test & HostPair\_Cluster\_Bootstrap (0.80) & 2,164 & 653 & 99.92 & [99.92, 99.92] & 0.01 & 347/1000 zero-pos dropped \\
CICIDS\_Fri\_Test & TimeWindow\_Block\_Bootstrap (0.80) & 47 & 1000 & 99.92 & [99.87, 99.96] & 0.09 & Descriptive sensitivity bound \\
\midrule
\multicolumn{8}{@{}p{0.96\textwidth}@{}}{\textit{Cluster Concentration:} BCCC Test has 13,430 pairs (max size 19,407, 18.46\% flows, $1/\mathrm{HHI}=21.62$); CICIDS Fri Test has 2,164 pairs (1 attack-bearing pair, 70.51\% flows, $1/\mathrm{HHI}=1.999$).} \\
\multicolumn{8}{@{}p{0.96\textwidth}@{}}{\textit{Cluster-Paired M3 Stacking Diffs (BCCC Test, 0.50):} vs.\ CatBoost $+0.05$ pp [$-0.96, +2.05$]; vs.\ XGB $-0.02$ pp [$-1.10, +1.78$]; vs.\ RF $-0.29$ pp [$-1.65, +0.97$] (all include $0$).} \\
\bottomrule
\end{tabular}}
\end{table}"""

    return tabs
