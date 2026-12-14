"""Full 17-section single-file editable Elsevier Computer Networks LaTeX manuscript builder."""

from pathlib import Path
from src.comnet_final.manuscript_tables import build_inline_tables


def build_full_manuscript_tex(fin_root: Path) -> str:
    tabs = build_inline_tables(fin_root)

    header = r"""\documentclass[preprint,12pt]{elsarticle}
\usepackage[T1]{fontenc}
\usepackage[utf8]{inputenc}
\usepackage{lmodern}
\usepackage{amsmath,amssymb}
\usepackage{booktabs}
\usepackage{graphicx}
\usepackage{array}
\usepackage{enumitem}
\usepackage{xurl}
\usepackage[hidelinks]{hyperref}

\graphicspath{{figures/}}
\emergencystretch=3em

\journal{Computer Networks}

\begin{document}

\begin{frontmatter}

\title{Beyond Random Splits: Cross-Dataset Generalisation, Flow-Extractor Dependence and Robustness in Machine Learning-Based DDoS Detection}

\author[nitpy]{Muyo T. Vadeo}
\author[nitpy]{Amuluru Bhavana\corref{cor1}}
\cortext[cor1]{Corresponding author (institutional email and ORCID to be confirmed prior to final submission; manuscript title subject to final co-author sign-off).}
\author[nitpy]{Bolla Umanjali}
\author[nitpy]{Karthik N.}
\author[nitpy]{Vaani V.}

\address[nitpy]{Department of Computer Science and Engineering, National Institute of Technology Puducherry, Karaikal, India}

\begin{abstract}
Machine learning detectors routinely achieve high in-domain accuracy on Distributed Denial-of-Service (DDoS) benchmarks yet frequently fail under operational cross-network deployment. Rather than proposing a new classifier, this study presents a protocol-separated empirical audit across four campaigns---BCCC-cPacket-Cloud-DDoS-2024 ($700{,}774$ flows), complete CICIDS2017 ($2{,}830{,}743$ flows), all available Day 03-11 and Day 01-12 CIC-DDoS2019 captures ($70{,}427{,}637$ flows), and genuinely unexamined pre-frozen CSE-CIC-IDS2018 captures ($3{,}145{,}724$ DoS/DDoS and $1{,}048{,}575$ BruteForce control flows). Hydrated historical three-class BCCC checkpoints reproduce $94.42\%$ accuracy bit-for-bit, yet strict host-pair ($97.97\%$ random overlap) and chronological splits depress Stacking from $90.95\%$ to $66.08\%$ and $63.57\%$ Attack $F_1$, while clustered resampling widens $95\%$ sensitivity intervals $53.6\times$ ($0.44$ to $23.64$\,pp). Zero-shot external recall remains negligible on expanded CIC-DDoS2019 ($0.18\%$) and blind CSE-CIC-IDS2018 ($10.42\%$), whereas exact Mann--Whitney rank forensics prove below-chance CICIDS2017 ROC-AUC ($0.2987$) arises from embedded XGBoost rank inversion ($0.2523$) compounded by linear meta-learning ($0.4762$ without XGBoost). Compiling \texttt{NTLFlowLyzer} and \texttt{CICFlowMeter-4.0} from source confirms protocol filtering omissions, packet-\#1 payload double-counting, and $15$--$36$\,pp cross-extractor $F_1$ drops on identical PCAPs, yet re-extracting target traces with \texttt{NTLFlowLyzer} leaves recall at $0.47\%$. Source jitter augmentation ($G_5$) reduces represented-domain corruption degradation by $69.54\%$ across $18$ stresses without resolving external transfer; independent third-party human reproduction remains pending.
\end{abstract}

\begin{keyword}
DDoS detection \sep cross-dataset generalisation \sep flow feature extraction \sep split-dependence audit \sep telemetry robustness \sep ensemble stacking
\end{keyword}

\end{frontmatter}
"""

    sec1 = r"""
% =============================================================================
\section{Introduction}\label{sec:intro}
% =============================================================================

Supervised machine learning models regularly achieve $94\%$--$99\%$ classification accuracy on Distributed Denial-of-Service (DDoS) benchmark captures~\cite{tawalbeh2026,le2025,abiramasundari2025}, creating an impression of practical deployment readiness. When identical models are transferred across network topologies, packet exporters, capture epochs, or previously unseen attack families, detection effectiveness frequently deteriorates~\cite{sommer2010outside,dhooge2020inter,sarhan2022standard,arp2022dos}. Distinguishing genuine threat semantics from experimental artefacts requires decomposing three interacting mechanisms: random-split non-independence, structural divergence across network flow extractors, and out-of-distribution (OOD) score and calibration breakdown.

Building directly upon Tawalbeh et al.~\cite{tawalbeh2026}, who evaluated $50$ selected features within BCCC-cPacket-Cloud-DDoS-2024 and identified unseen traffic evaluation as open future work, we investigate five explicit research questions:
\begin{enumerate}[leftmargin=*,itemsep=2pt]
    \item \textbf{RQ1 (Expanded \& Blind External Transfer):} How do strictly pre-frozen mixed-domain models behave across all $18$ available Day 03-11 and Day 01-12 CIC-DDoS2019 captures ($N=70{,}427{,}637$) and genuinely unexamined blind CSE-CIC-IDS2018 captures ($N=4{,}194{,}299$), relative to the previously inspected two-file development subset?
    \item \textbf{RQ2 (Flow-Extractor Mechanics \& Same-PCAP Alignment):} Which implementation differences between \texttt{NTLFlowLyzer}~\cite{shafi2024ntlflowlyzer} and \texttt{CICFlowMeter}~\cite{engelen2021} induce feature shift across identical packet captures, and can same-extractor re-extraction restore zero-shot cross-dataset transfer?
    \item \textbf{RQ3 (Below-Chance Ranking Forensics):} Why did the historical $40$-feature zero-shot ensemble produce $0.2987$ ROC-AUC across complete CICIDS2017 ($N=2{,}830{,}743$), and how do individual base learners and multinomial meta-learning interact?
    \item \textbf{RQ4 (Split Dependence, Checkpoints \& Uncertainty):} How strongly do vector recurrence, undirected host-pair overlap, and temporal adjacency distort standard splits, clustered sensitivity intervals, and checkpoint determinism?
    \item \textbf{RQ5 (Telemetry Corruption Resilience):} Can training-time Gaussian jitter augmentation reduce represented-domain sensitivity across $18$ non-adversarial stress conditions while remaining invariant under grouped-twin out-of-fold validation?
\end{enumerate}

Rather than introducing another novel classifier, our empirical contributions comprise: (i) full protocol-separated verification across $78{,}073{,}453$ network flows spanning four benchmark campaigns with strict pre-freeze governance; (ii) bit-for-bit verification of hydrated historical three-class checkpoints alongside quantitative reconciliation of refit non-determinism; (iii) source-code-level compilation and identical-PCAP comparison of \texttt{NTLFlowLyzer} and \texttt{CICFlowMeter-4.0}; (iv) exact Mann--Whitney rank-sum and base-learner ablation forensics explaining below-chance OOD ROC-AUC; (v) matched-size strict split protocols ($S_0$--$S_4$) and $1{,}000$-replicate cluster resampling bounds; and (vi) multi-seed corruption resilience verification paired with transparent reporting of pending external third-party reproduction. Figure~\ref{fig:arch} summarises this end-to-end experimental architecture.

\begin{figure*}[t]
\centering
\includegraphics[width=0.96\textwidth]{fig01_experimental_architecture.pdf}
\caption{End-to-end empirical verification architecture separating historical three-class recovery, strict-split dependence audits, dual-extractor PCAP forensics, expanded external and blind evaluation, and multi-seed telemetry robustness.}
\label{fig:arch}
\end{figure*}
"""

    sec2 = r"""
% =============================================================================
\section{Related Work}\label{sec:related}
% =============================================================================

Cloud intrusion detection research spans benchmark feature engineering, ensemble classification, cross-dataset domain shift, and measurement artifact forensics~\cite{mishra2017cloud,folino2016ensembles,moustafa2019holistic,ring2019survey,alashhab2022}. Recent neural and transformer architectures such as LSTM-based cloud detectors~\cite{aydin2022}, clustering pipelines~\cite{abdullayeva2022}, deep cloud storage classifiers~\cite{agarwal2022}, and fine-tuned DDoSBERT representations~\cite{le2025} establish high accuracy within single-capture random partitions. Specifically on BCCC-cPacket-Cloud-DDoS-2024, Shafi et al.~\cite{shafi2024} report approximately $94\%$ Random Forest accuracy across $316$ \texttt{NTLFlowLyzer} attributes, while Tawalbeh et al.~\cite{tawalbeh2026} evaluate Kolmogorov--Smirnov, ANOVA, mutual information, and permutation importance feature selection (retaining $50$ or $77$ predictors), attaining $95\%$ accuracy and $94\%$ precision while explicitly deferring unseen traffic validation. Complementary studies on CICIDS2017, CSE-CIC-IDS2018, CIC-DDoS2019, and low-rate DDoS benchmarks~\cite{abiramasundari2025,bocu2024lowrate} similarly report strong within-collection metrics using PCA reduction or tree ensembles.

In contrast, empirical cross-dataset studies demonstrate that schema alignment alone rarely preserves detection capability across network deployments~\cite{gama2014}. D'hooge et al.~\cite{dhooge2020inter} document sharp generalisation drops when transferring supervised models between CICIDS2017 and CSE-CIC-IDS2018, Sarhan et al.~\cite{sarhan2022standard} establish persistent cross-collection degradation despite standardising NetFlow feature representations across four intrusion benchmarks, and Elangovan et al.~\cite{elangovan2026} quantify temporal and semantic drift across multi-benchmark evaluations. From a network measurement standpoint, Engelen et al.~\cite{engelen2021} audit \texttt{CICFlowMeter} source implementations directly and expose packet-length bugs, duplicated traces, and timeout edge cases inside CICIDS2017, whereas Sommer and Paxson~\cite{sommer2010outside}, Axelsson~\cite{axelsson2000base}, and Arp et al.~\cite{arp2022dos} formalise base-rate fallacies, sampling leakage, and spurious lab artefacts. As summarised in Table~\ref{tab:related_work}, existing literature treats in-domain accuracy, extractor reconstruction, and split dependence in isolation. We explicitly refrain from claiming numerical superiority over Tawalbeh et al.~\cite{tawalbeh2026} because target formulations, feature counts ($50$ vs.\ $319$ vs.\ $28$), hyperparameter search budgets, and evaluation partitions differ materially.

""" + tabs["tab01"]

    sec3 = r"""
% =============================================================================
\section{Datasets, Label Semantics, and Pre-Freeze Protocol}\label{sec:datasets}
% =============================================================================

We separate every benchmark collection by extractor origin, task formulation, and prior analytical exposure (Table~\ref{tab:datasets}). Preserving this provenance separation prevents tuning decisions from leaking across target labels.

\paragraph{Represented Source Campaigns}
BCCC-cPacket-Cloud-DDoS-2024~\cite{shafi2024} was collected over four capture days using \texttt{NTLFlowLyzer}~\cite{shafi2024ntlflowlyzer}, yielding $700{,}774$ valid flow records spanning Benign ($413{,}199$; $58.96\%$), Attack ($228{,}469$; $32.60\%$), and Suspicious ($59{,}106$; $8.43\%$) traffic. Historical preprocessing preserves $319$ one-hot encoded and numeric attributes stratified $70/15/15$ into $490{,}541$ training, $105{,}116$ validation, and $105{,}117$ test flows. Second, CICIDS2017~\cite{sharafaldin2018} spans eight \texttt{CICFlowMeter} CSV captures totalling $2{,}830{,}743$ flows ($2{,}273{,}097$ Benign [$80.30\%$] and $557{,}646$ malicious [$19.70\%$] across $14$ intrusion classes). We distinguish complete all-intrusion zero-shot evaluation ($N=2{,}830{,}743$) from the focused Friday afternoon DDoS capture ($N=225{,}745$: $128{,}027$ LOIC DDoS [$56.71\%$] and $97{,}718$ Benign [$43.29\%$]), partitioned $70/15/15$ into $158{,}021 / 33{,}862 / 33{,}862$ flows. Critically, all $128{,}027$ positive Friday DDoS flows traverse a single undirected source--destination IP pair.

\paragraph{Expanded External and Pre-Frozen Blind Targets}
Earlier external testing examined only two Day 03-11 files from CIC-DDoS2019~\cite{sharafaldin2019} (\texttt{Portmap.csv} and \texttt{UDPLag.csv}, $N=916{,}859$: $8{,}802$ Benign [$0.96\%$] and $908{,}057$ Attack [$99.04\%$]). Because aggregate metrics from those two files had already been inspected during early model refinement, they represent an external development baseline rather than a blind trial. To address this limitation without post-hoc leakage, we froze all $12$ model checkpoints, preprocessing transformations, \texttt{H2} column aliases, and validation-calibrated thresholds inside \texttt{FROZEN\_MODEL\_MANIFEST.json} (\texttt{COMNET\_BLIND\_FREEZE\_V1}, UTC \texttt{2026-12-12T16:18:10Z}) prior to downloading or inspecting labels on: (i) all remaining compatible captures across Day 03-11 and Day 01-12 of CIC-DDoS2019 ($69{,}510{,}778$ newly evaluated flows; pooled $18$-file total $70{,}427{,}637$ flows with $99.84\%$ positive prevalence); and (ii) four previously unexamined captures from AWS Open Data CSE-CIC-IDS2018~\cite{sharafaldin2018}: three DoS/DDoS days (\texttt{Thursday-15-02}, \texttt{Friday-16-02}, \texttt{Wednesday-21-02}; $3{,}145{,}724$ valid flows) and a non-DoS BruteForce negative control (\texttt{Wednesday-14-02}; $1{,}048{,}575$ valid flows). Every official AWS S3 CSV evaluated here contains exactly $1{,}048{,}576$ lines ($1$ header plus $1{,}048{,}575$ data records; Friday contains $1$ embedded literal header row leaving $1{,}048{,}574$ flows) matching Excel's $2^{20}$ export limit in UNB's AWS release, while planned \texttt{Thuesday-20-02-2018} was omitted prior to evaluation and is excluded from pooled totals. Furthermore, because CSE-CIC-IDS2018 shares CICFlowMeter-V3 lineage with UNB captures and predictions were executed internally, we classify it as a pre-frozen unexamined benchmark rather than a third-party escrowed blind test.

\paragraph{Binary Label Alignment}
Because CICIDS2017, CIC-DDoS2019, and CSE-CIC-IDS2018 lack a Suspicious category, harmonised binary experiments map $y=0$ for Benign and $y=1$ for Attack, Suspicious, or any non-Benign intrusion label. To verify that merging Suspicious traffic does not artificially induce cross-dataset collapse, we duplicate key single-source transfer runs after excluding all $59{,}106$ BCCC Suspicious rows ($N=641{,}668$).

""" + tabs["tab02"]

    sec4 = r"""
% =============================================================================
\section{Feature Harmonisation, Unit Alignment, and Header Sanitisation}\label{sec:harmonisation}
% =============================================================================

Cross-tool transfer fails trivially if columns differ in naming, time scaling, or boundary arithmetic~\cite{sarhan2022standard,engelen2021}. While historical three-class models consumed $319$ BCCC-specific features and intermediate zero-shot experiments mapped $40$ raw shared columns with median imputation and no unit scaling, our harmonised \texttt{H2} extractor (\texttt{src/jnca\_validation/features.py}) eliminates ten connection identifiers and leakage fields (\texttt{flow\_id}, \texttt{timestamp}, source/destination IPs and ports, \texttt{protocol}, \texttt{activity}, \texttt{SimillarHTTP}, \texttt{Inbound}) before deriving $28$ continuous attributes: $24$ unit-aligned primitives and transmission rates plus $4$ derived structural ratios.

\paragraph{Duration Normalisation and Rate Stabilisation}
\texttt{NTLFlowLyzer} records flow duration $\Delta t_{\mathrm{B}}$ in seconds whereas \texttt{CICFlowMeter} records $\Delta t_{\mathrm{CIC}}$ in microseconds. H2 enforces physical unit parity via
\begin{equation}\label{eq:duration}
\Delta t = \begin{cases}
\max(\Delta t_{\mathrm{B}}, 0), & \text{BCCC-2024 (\texttt{NTLFlowLyzer})},\\
\max(\Delta t_{\mathrm{CIC}}, 0) / 10^6, & \text{CIC targets (\texttt{CICFlowMeter})}.
\end{cases}
\end{equation}
Non-numeric entries and $\pm\infty$ are zero-filled cleanly. Because $47.16\%$ of BCCC flows and $6.60\%$ of CIC-DDoS2019 two-file flows exhibit zero recorded duration, flow rates enforce an effective duration floor $\Delta t_{\mathrm{eff}} = \max(\Delta t, 10^{-4})$\,s, cap packet and byte rates at $10^7$\,pkt/s and $10^9$\,B/s, and apply $\ln(1+\cdot)$ compression. Directional packet and byte ratios employ Laplace $+1$ smoothing, while four derived invariants---absolute payload asymmetry, forward header ratio, backward packet share ($1 - \text{fwd\_packet\_share}$), and packet-length coefficient of variation---are guarded against $0/0$ using a $10^{-6}$ denominator offset. All standardisation scalars, medians, and noise scales are computed strictly on source training partitions.

\paragraph{Negative Header Values Across CIC-DDoS2019 CSVs}
Auditing raw UNB CSV exports with whitespace-trimmed header lookup reveals $8{,}779{,}248$ negative \texttt{Fwd Header Length} entries across the $18$ CIC-DDoS2019 files ($12.47\%$ of $70{,}427{,}637$ flows, including $1{,}785$ in \texttt{Portmap.csv}, $6{,}393$ in \texttt{UDPLag.csv}, $1{,}852{,}956$ in \texttt{DrDoS\_DNS.csv}, and $2{,}352{,}262$ in \texttt{TFTP.csv}, reaching $-2.529\times 10^{11}$) versus $0$ across all $4{,}194{,}299$ CSE-CIC-IDS2018 records. Noticeably, source inspection of \texttt{CICFlowMeter-4.0} commit \texttt{98a5eba} (\texttt{BasicFlow.java:20-21}) shows \texttt{long fHeaderBytes} (64-bit signed), meaning negative CSV magnitudes in UNB's 2019 release reflect UNB's historical build/subtract logic rather than current Java master branch typing. Replacing H2's non-negativity clipping ($\ge 0$) with source-training median imputation ($21.5$\,B/pkt computed on BCCC+CICIDS training data only) yields identical Frozen M3 confusion counts on the two-file external subset ($\text{TP}=15{,}301$, $\text{FP}=33$, recall $1.6850\%$ at $\tau^*=0.80$; ROC-AUC $0.700111$ vs.\ $0.699870$), demonstrating that external transfer failure is not an artefact of negative-header sanitisation.
"""

    sec5 = r"""
% =============================================================================
\section{Models, Ensemble Architecture, and Corruption Formulation}\label{sec:models}
% =============================================================================

Following established tabular intrusion benchmarks~\cite{breiman2001,chen2016xgboost,prokhorenkova2018catboost,ke2017lightgbm}, we evaluate Random Forest (RF), XGBoost, CatBoost, LightGBM, standardised Logistic Regression, benign-only Isolation Forest~\cite{liu2008iforest}, Class-Weighted XGBoost, equal-weight Soft Voting, and regularised Logistic Regression Stacking~\cite{wolpert1992stacked}. Exact model hyperparameters and verified weights are detailed in Table~\ref{tab:models}.

\paragraph{Ensemble Combination Rules}
Given base probability estimates $p_m(\mathbf{x}_i) \in [0,1]$ (or $3$-class probability vectors historically) from $m \in \{\text{RF}, \text{XGB}, \text{CatBoost}\}$, equal Soft Voting computes
\begin{equation}\label{eq:softvote}
p_{\mathrm{SV}}(\mathbf{x}_i) = \frac{1}{3}\sum_{m=1}^{3} p_m(\mathbf{x}_i).
\end{equation}
In Stacking, a logistic meta-learner is fitted strictly on out-of-fold (OOF) base predictions $\mathbf{p}_{\mathrm{OOF}}(\mathbf{x}_i)$ generated inside three-fold stratified, group-disjoint ($S_1, S_2$), or forward-expanding chronological blocks ($S_3$) so validation and test patterns never enter meta-feature fitting:
\begin{equation}\label{eq:stack}
p_{\mathrm{Stack}}(\mathbf{x}_i) = \sigma\!\left(\mathbf{w}^\top \mathbf{p}(\mathbf{x}_i) + b\right), \qquad \sigma(u) = \frac{1}{1+e^{-u}},
\end{equation}
with base learners subsequently refitted across the entire training pool. Frozen mixed-domain \texttt{M3 Stacking} (\texttt{jnca\_val\_selected\_model.pkl}) combines $20{,}000$ samples from each of the four $(\text{domain}\times\text{class})$ cells of BCCC-2024 and CICIDS2017 Friday ($80{,}000$ training rows without SMOTE~\cite{chawla2002smote}), assigning meta-coefficients $\mathbf{w}=[6.6342, 2.4878, 0.8423]^\top$ and intercept $b=-3.8959$. Separately, we compare single-domain BCCC ($M_0$, $80\text{k}$), single-domain CICIDS Friday ($M_1$, $80\text{k}$), uniform domain pooling ($M_2$, $80\text{k}$), natural weights, inverse class weights, $1{:}1$ undersampling ($65{,}658$), and $1{:}1$ oversampling ($94{,}342$). Historical three-class BCCC models used an Optuna budget of three trials per base learner ($\{84, 98, 94\}$ iterations).

\paragraph{Source Jitter Augmentation ($G_5$) and Blending ($G_7$)}
Baseline refit $G_1$ reproduces the clean $80{,}000$-flow M3 Stacking pipeline. To evaluate telemetry noise tolerance, $G_5$ concatenates the clean M3 pool with one Gaussian-perturbed replica generated using source BCCC training feature standard deviations $\boldsymbol{\sigma}_{\mathrm{tr}}$ (floored at $1.0$ where constant) under fixed seed $77$:
\begin{equation}\label{eq:jitter}
\tilde{x}_{i,j} = \max\!\left(x_{i,j} + \epsilon_{i,j}, \, 0\right), \qquad \epsilon_{i,j} \sim \mathcal{N}\!\left(0, (0.05\,\sigma_{\mathrm{tr},j})^2\right),
\end{equation}
training the identical stacking architecture across the balanced $160{,}000$-flow pool. Model $G_7$ averages probabilities $p_{G_7} = 0.5\,p_{G_1} + 0.5\,p_{G_5}$. Prior exploratory variants ($G_0$ BCCC-only, $G_2$ $25$-feature no-header ablation, $G_3$ depth-$4$, $G_4$ inverse-duplicate weights, $G_6$ isotonic-calibrated $G_1$) were screened exclusively on validation partitions.

""" + tabs["tab03"]

    sec6 = r"""
% =============================================================================
\section{Experimental Protocols and Evaluation Criteria}\label{sec:protocols}
% =============================================================================

\paragraph{Classification, Ranking, and Calibration Metrics}
At decision threshold $\tau$, confusion counts $(\mathrm{TP}, \mathrm{FP}, \mathrm{TN}, \mathrm{FN})$ determine Precision, Attack Recall, False-Positive Rate (FPR), Attack $F_1$, Macro-$F_1$, and Balanced Accuracy ($\frac{1}{2}[\mathrm{TPR} + \mathrm{TNR}]$), avoiding accuracy inflation on class-skewed external captures~\cite{saito2015precision}. Represented-domain balance across BCCC Test and CICIDS2017 Friday Test is measured by the harmonic mean
\begin{equation}\label{eq:hf1}
H_{F_1} = \frac{2\,F_{1,\mathrm{BCCC}}\,F_{1,\mathrm{CICIDS}}}{F_{1,\mathrm{BCCC}} + F_{1,\mathrm{CICIDS}}},
\end{equation}
and candidate selection score $S_{\mathrm{val}}$ weights clean $H_{F_1}$ ($0.25$), worst-domain $F_1$ ($0.20$), $\sigma=0.05$ corrupted $H_{F_1}$ ($0.25$), $(1-\overline{\mathrm{FPR}}_{\mathrm{val}})$ ($0.20$), and complexity ($0.10$). Ranking discrimination is quantified via ROC-AUC and Average Precision (AP), equivalently expressed via the non-parametric Mann--Whitney $U$ statistic over positive ranks $R_+$:
\begin{equation}\label{eq:mw}
\mathrm{ROC\text{-}AUC} = \frac{\sum_{i:y_i=1} R_i - \frac{n_1(n_1+1)}{2}}{n_1 n_0}, \qquad \mathrm{AUC}(y, 1-s) = 1 - \mathrm{AUC}(y, s).
\end{equation}
Probability calibration~\cite{niculescu2005cal,guo2017calibration} is assessed using Brier score, log-loss, and $15$-bin Expected Calibration Error ($\mathrm{ECE}_{15}$). Covariate shift is measured via two-sample Kolmogorov--Smirnov (KS) statistics and $10$-bin quantile Population Stability Index (PSI) with a $10^{-6}$ smoothing floor. Operating threshold $\tau^* \in \{0.10, 0.15, \dots, 0.90\}$ is selected strictly on represented validation partitions by maximising $H_{F_1}$ subject to $\overline{\mathrm{FPR}}_{\mathrm{val}} \le 0.05$, yielding $\tau^*=0.80$ for Frozen M3, $G_1$, $G_5$, and $G_7$, and $\tau^*=0.50$ for M3 RF; diagnostic $\tau=0.50$ is reported alongside $\tau^*$.

\paragraph{Strict Splits ($S_0$--$S_4$), Corruption Stresses, and Cluster Resampling}
To prevent training sample count from confounding dependence audits, full outer training sets are paired with size-controlled $80{,}000$-flow matched training subsets across five regimes: $S_0$ stratified random $70/15/15$; $S_1$ H2 feature-vector disjoint via \texttt{StratifiedGroupKFold} ($390{,}597 / 129{,}868 / 180{,}309$); $S_2$ undirected host-pair disjoint grouping $\min(\mathrm{ip}_A,\mathrm{ip}_B)\text{--}\max(\mathrm{ip}_A,\mathrm{ip}_B)$ ($457{,}254 / 121{,}760 / 121{,}760$); $S_3$ chronological forward-expanding OOF blocks ($70/15/15$ BCCC, $65/15/20$ CICIDS Friday); and $S_4$ BCCC Day-4 holdout (Days 1--3 train/val $523{,}000 / 92{,}295$; Day-4 test $85{,}479$). Corruption robustness spans \textbf{$18$ distinct non-adversarial stress conditions} (correcting an earlier arithmetical prose count of \texttt{17}) across three test seeds $\{42, 123, 2026\}$: $4$ Gaussian additive ($\sigma \in \{0.01,0.05,0.10,0.20\}\boldsymbol{\sigma}_{\mathrm{tr}}$), $4$ type-aware physical perturbations recalculating H2 formulas after packet/byte/duration noise, $3$ independent missingness fractions ($5\%,10\%,20\%$), $4$ group-structured block dropouts (rate $10\%, 20\%$; headers $10\%$; length moments $10\%$), and $3$ outlier contamination levels ($1\%, 5\%, 10\%$). Resampling sensitivity runs $B=1{,}000$ bootstrap draws across row i.i.d., host-pair clusters, and contiguous temporal blocks, reporting effective cluster concentration via $1/\mathrm{HHI} = (\sum_c (n_c/N)^2)^{-1}$~\cite{cameron2008cluster}.
"""

    sec7 = r"""
% =============================================================================
\section{Checkpoint Recovery and Determinism Audit (PC4)}\label{sec:repro}
% =============================================================================

Earlier manuscript drafts noted that legacy three-class pickles remained unhydrated cloud stubs, relying solely on clean reconstructions. Full repository verification confirms that all $22$ serialized legacy and frozen artifacts across \texttt{checkpoints/}, \texttt{models/}, \texttt{saved\_models/}, and \texttt{reports/\allowbreak JNCA\_FINAL\_VALIDATION/} are locally hydrated and readable with verified SHA-256 checksums (\texttt{04\_CHECKPOINT\_\allowbreak REPRODUCIBILITY/\allowbreak HISTORICAL\_CHECKPOINT\_\allowbreak INVENTORY.csv}).

Directly evaluating hydrated \texttt{checkpoints/stacking\_model.pkl} ($59.2$\,MB, SHA-256 \texttt{b78ab432...}) on hydrated \texttt{checkpoints/processed\_data.pkl} ($490{,}541 \times 319$ \texttt{float64}) reproduces the historical three-class BCCC Test confusion matrix bit-for-bit ($\text{Accuracy}=94.4205\%$, $\text{Macro-}F_1=87.7477\%$, Suspicious recall $61.87\%$ vs.\ $72.08\%$ Stacking $F_1$). Hydrated \texttt{tuned\_models.pkl} base models likewise reproduce RF ($90.8473\%$), XGBoost ($90.1006\%$), CatBoost ($88.2417\%$), and Soft Voting ($90.3127\%$). Fitting the three-fold \texttt{StratifiedKFold} Stacking specification from scratch directly on \texttt{processed\_data.pkl} in both \texttt{float64} and \texttt{float32} reaches $100.0000\%$ classification agreement ($\max|\Delta p| \le 9.76\times 10^{-13}$, $\mathrm{MAE} \le 2.72\times 10^{-14}$; Table~\ref{tab:historical_repro}), proving that our prior $92.80\%$ reconstruction gap originated in raw CSV coercion and one-hot encoding differences rather than checkpoint corruption or loss.

Across mixed-domain M3 refits, subtle prediction differences relative to Frozen M3 (\texttt{jnca\_val\_selected\_model.pkl}) stem from two quantified sources. First, XGBoost OpenMP parallel summation variance across library environments induces $68$ classification flips at $\tau=0.50$ ($87$ at $\tau^*=0.80$, $\mathrm{MAE}=0.001244$, $\max|\Delta p|=0.1907$ on $105{,}117$ BCCC test flows) when drawing the four M3 strata with independent per-stratum \texttt{RandomState(42)} calls. Second, drawing the four strata sequentially from a single stateful \texttt{RandomState(42)} object alters the sampled training subset, producing $590/516$ flips at $n_{\mathrm{jobs}}=1$ and $628/522$ flips at $n_{\mathrm{jobs}}=4$ ($\mathrm{MAE}=0.00853$--$0.00867$, $|\Delta \text{Acc}| \le 0.00017$), while aggregate clean $H_{F_1}$ remains virtually invariant ($\approx 94.96\%$). We classify all $14$ verification items explicitly to separate bit-exact checkpoint evaluation from approximate cross-library refit equivalence.

""" + tabs["tab04"]

    sec8 = r"""
% =============================================================================
\section{Split Dependence, Structural Anomalies, and Evaluation Reliability}\label{sec:dependence}
% =============================================================================

Random stratified flow splitting violates statistical independence through five measurable dataset structures, evaluated below as structural dependence mechanisms rather than claiming every legitimate TCP keep-alive or reset probe constitutes malicious leakage. Under BCCC random split $S_0$: (1) exact H2 vector recurrence covers $74.0955\%$ of full test flows ($77{,}887 / 105{,}117$, and $70.70\%$ under matched $80\text{k}$ training) inside a dataset containing $72.82\%$ global redundancy ($190{,}469$ unique vectors across $700{,}774$ flows; CICIDS2017 Friday has $6.35\%$ redundancy); (2) undirected host-pair recurrence links $97.97\%$ of BCCC test flows ($11{,}446$ shared pairs) and $98.46\%$ of CICIDS Friday test flows to training endpoints; (3) exact-vector label ambiguity affects $1{,}586$ H2 equivalence groups spanning $56.79\%$ of BCCC ($397{,}995 / 700{,}774$ records carrying both Benign and Attack/Suspicious labels, versus $0.19\%$ on CICIDS Friday); (4) train and test captures interleave across the full $460{,}741$\,s collection span; and (5) random and host-pair splits share $100\%$ of attack categories whereas Day-4 holdout introduces five unseen activities ($90.42\%$ overlap).

Figure~\ref{fig:strict_splits} and Table~\ref{tab:strict_splits} trace performance across $S_0$--$S_4$ using strictly leakage-free OOF meta-learning. Removing host-pair recurrence ($S_2$ Full) drops BCCC Attack $F_1$ ($\tau=0.50$) from $90.54\%$ to $81.48\%$ for CatBoost and from $90.95\%$ to $66.08\%$ for Stacking (while balanced $80\text{k}$ host-pair training restores Stacking to $80.62\%$, exposing OOF class-prior imbalance). Chronological partitioning ($S_3$ Full) degrades CatBoost to $67.63\%$ and collapses Stacking to $63.57\%$ with $100.00\%$ FPR at $\tau=0.50$. Two apparent anomalies resolve cleanly upon inspection:
\begin{itemize}[leftmargin=*,itemsep=2pt]
    \item \textbf{Feature-Disjoint Threshold Cliff ($S_1$):} Grouping identical H2 vectors drops $F_1$ at $\tau=0.50$ to $0.00\%$ despite $0.9924$ ROC-AUC because test partition $S_1$ concentrates a massive identical-vector attack cluster receiving constant scores below $0.50$ ($0.3045$ CatBoost, $0.2353$ Match-$80\text{k}$ Stacking, $0.1040$ Full Stacking under CatBoost meta-weight $-2.833$). Validation calibration ($\tau^*=0.20$) recovers $99.71\%$ $F_1$ on Match-$80\text{k}$ while Full Stacking remains at $0.00\%$.
    \item \textbf{Chronological Meta-Intercept Bias ($S_3$):} Forward-expanding OOF blocks place concentrated attack waves inside validation Day-3 windows, pushing Stacking's meta-LR intercept to $+0.7534$ ($\sigma(0.7534)=0.680 > 0.50$) so every flow triggers positive at $\tau=0.50$; validation selection ($\tau^*=0.75$) recovers $70.56\%$ $F_1$. Simultaneously enforcing vector- and host-pair disjointness merges $>99\%$ of BCCC flows into one bipartite connected component, rendering joint independence ($S_{\mathrm{joint}}$) infeasible without empty partitions. Meanwhile, CICIDS2017 Friday retains $99.25\%$ under $S_3$ purely because its single attack host pair persists throughout the afternoon capture.
\end{itemize}

\begin{figure*}[t]
\centering
\includegraphics[width=0.94\textwidth]{fig04_strict_splits_catboost_vs_stacking.pdf}
\caption{Leakage-free strict-split Attack $F_1$ ($\tau=0.50$) across $S_0$--$S_4$ for CatBoost, RF, XGBoost, and OOF Stacking on BCCC-2024 and CICIDS2017 Friday.}
\label{fig:strict_splits}
\end{figure*}

""" + tabs["tab05"]

    sec9 = r"""
% =============================================================================
\section{Historical Cross-Dataset Failure and Below-Chance Ranking Forensics (PC3)}\label{sec:auc}
% =============================================================================

Evaluating the historical $40$-feature model \texttt{common\_stacking.pkl} zero-shot from BCCC ($N=490{,}541$) onto complete CICIDS2017 ($N=2{,}830{,}743$) using three-class argmax ($\text{pred} \neq 1 \Rightarrow \text{Attack}$) yields $\mathrm{TN}=2{,}123{,}077$, $\mathrm{FP}=150{,}020$, $\mathrm{FN}=556{,}130$, and $\mathrm{TP}=1{,}516$, corresponding to $75.0543\%$ accuracy, $1.0004\%$ precision, $0.2719\%$ recall, $0.4275\%$ Attack $F_1$, and \textbf{$0.298674$ ROC-AUC}. Prior text comparing Stacking ($0.2719\%$ recall) against XGBoost ($16.6668\%$) and CatBoost ($19.0323\%$) reflected differing decision rules: evaluating Stacking with $P(\text{Attack})+P(\text{Suspicious}) \ge 0.50$ raises recall slightly to $1.0017\%$ at the cost of $569{,}060$ false positives.

To address professor feedback regarding why ranking fell systematically below random guessing ($0.50$), Table~\ref{tab:cross_auc_ablation} and Figure~\ref{fig:auc_forensics} report exhaustive mathematical and ablation checks across all $2{,}830{,}743$ flows:
\begin{enumerate}[leftmargin=*,itemsep=2pt]
    \item \textbf{Exact Rank-Sum \& Label-Integrity Verification:} Independent Mann--Whitney rank-sum computation matches \texttt{sklearn} to machine precision ($\max|\Delta| = 1.11\times 10^{-16}$; $\mathrm{AUC}=0.298674$), exact probability conservation holds ($P(\text{Attack})+P(\text{Suspicious}) = 1 - P(\text{Benign})$), and score-complement identity $\mathrm{AUC}(y, 1-s) = 1 - \mathrm{AUC}(y, s) = 0.701326$ holds across all $14$ ablations. Identical checkpoint inference inside BCCC Test yields $0.982770$ ROC-AUC, definitively eliminating inverted label encoding as a bug.
    \item \textbf{Base-Learner Score Inversion:} Decomposing embedded base estimators shows that RF ($0.5250$) and CatBoost ($0.5250$) remain slightly above chance on CICIDS2017, whereas embedded XGBoost collapses to $0.252331$ ROC-AUC, assigning a median intrusion probability of $0.0946$ versus $0.3804$ on Benign flows ($74.77\%$ discordant pair rate; standalone \texttt{common\_xgb.pkl} similarly yields $0.2709$ AUC).
    \item \textbf{Meta-Learner OOD Amplification:} Refitting three-fold OOF Stacking without XGBoost (\texttt{Stacking\_OOF\_RF\_CAT\_NoXGB}) improves Soft Voting above chance ($0.5173$), yet Stacking remains below chance ($0.4762$ AUC) because the unregularised multinomial meta-LR ($C=1.0$) places asymmetric Benign weights ($w_{\mathrm{RF},1}=+1.8876$, $w_{\mathrm{XGB},1}=+1.5811$, $w_{\mathrm{CAT},1}=-0.0880$) that misfire outside the training manifold. Validation-fitted isotonic calibration preserves ranking inversion ($0.3026$ AUC), confirming post-hoc monotonic remapping cannot rescue reversed OOD rankings.
\end{enumerate}

Even after transitioning to the harmonised $28$-feature \texttt{H2} representation, single-source models fail symmetrically across campaigns: $\text{BCCC} \to \text{CICIDS Friday}$ yields $0.00\%$ recall ($0.2040$ AUC, $0.2843$ when excluding Suspicious rows), and $\text{CICIDS Friday} \to \text{BCCC}$ similarly yields $0.00\%$ recall ($0.2449$ AUC). Balanced mixed-domain training (Frozen M3) attains $94.96\%$ represented-domain $H_{F_1}$ at $\tau^*=0.80$ ($90.47\%$ BCCC Test, $99.92\%$ CICIDS Friday Test), but reflects supervised interpolation inside represented distributions rather than zero-shot generalisation.

\begin{figure*}[t]
\centering
\includegraphics[width=0.95\textwidth]{fig_auc01_score_distributions_and_ablation.pdf}
\caption{Complete CICIDS2017 ($N=2{,}830{,}743$) below-chance ROC-AUC forensics: median Benign $>$ Attack score inversion in embedded XGBoost ($0.2523$ AUC) and base-learner ablation recovery without XGBoost.}
\label{fig:auc_forensics}
\end{figure*}

""" + tabs["tab06"]

    sec10 = r"""
% =============================================================================
\section{Expanded Two-Day External and Pre-Frozen Blind Validation (PC1)}\label{sec:external}
% =============================================================================

To move decisively beyond the development-exposed two-file CIC-DDoS2019 subset ($916{,}859$ flows), all $12$ frozen models were executed chunkwise across all $18$ Day 03-11 and Day 01-12 CIC-DDoS2019 captures ($N=70{,}427{,}637$) plus four pre-frozen CSE-CIC-IDS2018 captures ($N=3{,}145{,}724$ DoS/DDoS and $N=1{,}048{,}575$ BruteForce negative control). Full-population ROC-AUC and AP were recomputed across $100\%$ of flows for the two-file subset, blind DoS/DDoS pool, and BruteForce control (superseding strided reservoir approximations where discrepancies existed, e.g., Frozen M3 exact AUC $0.700111$ vs.\ prior strided $0.712588$ on the two-file subset and $0.559548$ vs.\ $0.562317$ on blind IDS2018).

Table~\ref{tab:expanded_blind_external} and Figures~\ref{fig:ext_by_model}--\ref{fig:ext_heatmap} prove that supervised zero-shot failure holds across every unexamined capture and attack family:
\begin{itemize}[leftmargin=*,itemsep=2pt]
    \item \textbf{Expanded CIC-DDoS2019 ($18$ Files):} At $\tau^*=0.80$, Frozen M3 Stacking detects just $0.1849\%$ of $70{,}313{,}809$ attacks ($130{,}032$ TP, concentrated almost entirely inside Day 03-11 SYN floods [$2.52\%$ recall on UDPLag/SYN traces]) with near-chance balanced accuracy ($49.96\%$). Despite AUCs between $0.63$ and $0.89$ against pooled Benign flows on several families (DrDoS\_DNS $0.7070$, DrDoS\_MSSQL $0.8049$, UDP $0.8903$, UDPLag $0.8460$), raw attack scores compress into $[0.021, 0.035]$, rendering threshold sweeps futile ($\tau=0.05$ on the two-file set gives only $11.53\%$ recall at $6.10\%$ FPR).
    \item \textbf{Prevalence Illusion:} In $99.84\%$ attack-skewed CIC-DDoS2019 captures, trivial \texttt{Always-Attack} achieves $99.84\%$ precision and $99.92\%$ $F_1$ with $50.00\%$ balanced accuracy, illustrating why precision and accuracy conceal complete operational failure without recall and balanced accuracy~\cite{axelsson2000base,saito2015precision}.
    \item \textbf{Blind CSE-CIC-IDS2018 Confirmation:} On genuinely unexamined DoS/DDoS captures ($N=3{,}145{,}724$), Frozen M3 Stacking achieves only $10.42\%$ recall ($18.87\%$ $F_1$, $55.19\%$ balanced accuracy, exact ROC-AUC $0.5595$), missing GoldenEye, Slowloris, SlowHTTPTest, and HOIC families while partially responding to HTTP Hulk floods. On the BruteForce control ($1{,}048{,}575$ flows), supervised recall reaches $50.77\%$ ($75.33\%$ balanced accuracy).
    \item \textbf{Campaign-Specific Anomaly Instability:} Benign-only \texttt{M3\_IsolationForest\_\allowbreak Raw} achieves $78.16\%$ attack recall on pooled CIC-DDoS2019 at $2.96\%$ FPR ($90.07\%$ at $5.91\%$ FPR under $[p_1, p_{99}]$ quantile scaling), yet collapses completely to $0.13\%$ recall ($0.2030$ exact full-population AUC vs.\ $0.1908$ strided) on blind CSE-CIC-IDS2018 DoS/DDoS, confirming that outlier sensitivity varies strongly across benign background distributions rather than conferring universal portability.
\end{itemize}

\begin{figure*}[t]
\centering
\includegraphics[width=0.95\textwidth]{fig_ext01_expanded_by_model.pdf}
\caption{Expanded external Attack Recall and ROC-AUC across all $12$ pre-frozen models on the prior $2$-file subset, complete $18$-file CIC-DDoS2019 pool, and blind CSE-CIC-IDS2018 DoS/DDoS captures.}
\label{fig:ext_by_model}
\end{figure*}

\begin{figure*}[t]
\centering
\includegraphics[width=0.95\textwidth]{fig_ext03_attack_family_heatmap.pdf}
\caption{Per-attack-family recall (\%) across expanded CIC-DDoS2019 (Day 03-11 \& Day 01-12) and blind CSE-CIC-IDS2018 attack families for all pre-frozen supervised and anomaly detectors.}
\label{fig:ext_heatmap}
\end{figure*}

""" + tabs["tab07"]

    sec11 = r"""
% =============================================================================
\section{Flow-Extractor Implementation Divergence and Same-PCAP Experiments (PC2)}\label{sec:extractor}
% =============================================================================

Because BCCC-2024 uses \texttt{NTLFlowLyzer}~\cite{shafi2024ntlflowlyzer} while CICIDS2017, CIC-DDoS2019, and CSE-CIC-IDS2018 rely on \texttt{CICFlowMeter}~\cite{engelen2021}, column alignment alone cannot reconcile different flow construction state machines. We cloned and compiled official \texttt{NTLFlowLyzer} (commit \texttt{d99cd53}) and \texttt{CICFlowMeter-4.0} (commit \texttt{98a5eba}) from source, constructed four deterministic corner-case synthetic PCAP fixtures (Figure~\ref{fig:corner_cases}), and executed both tools identically over five real UNB CIC-DDoS2019 PCAP slices ($511{,}063$ Portmap packets, $150{,}000$ PostSyn packets, $25{,}000$ Syn packets, $80{,}000$ UDPLag packets, and $16{,}796$ Day 01-12 Late packets; hashes recorded in \texttt{02\_FEATURE\_EXTRACTOR\_\allowbreak ANALYSIS/\allowbreak PCAP\_INPUT\_\allowbreak PROVENANCE.csv}).

\paragraph{Five Structural Divergence Mechanisms}
\begin{enumerate}[leftmargin=*,itemsep=2pt]
    \item \textbf{Transport Protocol Filtering:} \texttt{NTLFlowLyzer} skips all non-TCP packets inside \texttt{network\_flow\_capturer.py:188-198}. On \texttt{SAT-03-11-2018\_0} (\texttt{Portmap}), \texttt{CICFlowMeter-4.0} emits $190{,}975$ flows ($2{,}638$ TCP, $188{,}253$ UDP, $84$ other), whereas \texttt{NTLFlowLyzer} produces only $3{,}036$ TCP flows, omitting $98.6\%$ of UDP flood records.
    \item \textbf{Packet-\#1 Payload Double-Counting Bug:} Inside \texttt{BasicFlow.java:129,142,156}, \texttt{firstPacket()} inserts the first packet's payload into \texttt{flowLengthStats} twice. On synthetic uniform $16$\,B TCP streams (\texttt{F1\_Uniform\_\allowbreak 16B}), native \texttt{Average Packet Size} inflates from $16.0$\,B to $17.6$\,B (bypassed by H2's explicit payload-sum division); on heterogeneous six-packet flows (\texttt{F2\_Hetero\_\allowbreak 6pkt}), native \texttt{Packet Length Mean} rises from true $55.00$\,B (\texttt{NTLFlowLyzer}) to $61.43$\,B (\texttt{CICFlowMeter}).
    \item \textbf{Population vs.\ Sample Dispersion:} \texttt{NTLFlowLyzer} computes population standard deviation ($1/N$ via Python \texttt{pstdev}), whereas \texttt{CICFlowMeter} computes Apache sample standard deviation ($1/(n-1)$), amplifying dispersion gaps ($28.14$\,B vs.\ $32.88$\,B on \texttt{F2}).
    \item \textbf{Timeouts \& Teardown Logic:} \texttt{CICFlowMeter} applies $120$\,s maximum duration and $5$\,s activity idle timeouts, drops single-packet timeout flows (\texttt{FlowGenerator.java:94}), and exhibits a duplicated \texttt{bwdFIN + bwdFIN == 2} teardown condition (\texttt{FlowGenerator.java:135,166}), whereas \texttt{NTLFlowLyzer} applies $3{,}600$\,s / $300$\,s timeouts and retains $1$-packet flows (\texttt{F4\_Timeouts\_Edge}).
    \item \textbf{Matched-Flow Agreement vs.\ Flow-Segmentation Shift:} Across $5{,}713$ strict $1$-to-$1$ matched TCP flows from our five real PCAP slices, $25$ of $28$ H2 features agree closely ($r \ge 0.9977$, exact-$10^{-3}$ match rate $\ge 99.98\%$), isolating differences primarily to length moments ($\max|\Delta|=63.38$\,B) and timeout tails ($25.04$\,s). Across unmatched multi-flow $5$-tuples, however, timeout splitting fragments flows ($1{,}183$ split keys in Portmap; $3{,}558$ in Syn).
\end{enumerate}

\paragraph{Decoupling Extractor Shift from Environmental Shift}
Because raw BCCC-2024 PCAPs are not distributed alongside the CSV release, we construct a capture-disjoint $2\times 2$ cross-extractor transfer matrix on identical labeled real UNB CIC-DDoS2019 PCAPs (\texttt{Domain A}: Morning Portmap; \texttt{Domain B}: Midday Syn/UDPLag) plus a common-extractor probe evaluating BCCC-trained models directly on \texttt{NTLFlowLyzer}-extracted CIC-DDoS2019 TCP traffic (Table~\ref{tab:dual_extractor}, Figure~\ref{fig:x22}). Two conclusions follow decisively. First, switching extractors between training and test degrades transfer ($B \to A$ Attack $F_1$ drops $36.04$\,pp from $94.92\%$ [\texttt{CFM->CFM}] to $58.88\%$ [\texttt{CFM->NTL}], and $15.32$\,pp from $87.96\%$ [\texttt{NTL->NTL}] to $72.64\%$ [\texttt{NTL->CFM}]). Second, eliminating extractor shift completely by testing BCCC-trained models on external CIC-DDoS2019 traces \emph{re-extracted via \texttt{NTLFlowLyzer} itself} still collapses to $0.47\%$ Attack Recall ($\text{ROC-AUC}=0.1753$; Frozen M3 $0.47\%$, $\text{AUC}=0.3723$). Furthermore, H2 subset ablations show dropping headers collapses represented BCCC $F_1$ ($90.51\% \to 53.87\%$), while restricting to only $13$ Tier-1 high-compatibility attributes reduces represented $H_{F_1}$ to $68.06\%$ and external recall to $0.94\%$. Consequently, extractor alignment is necessary to eliminate tool-induced feature distortion yet remains insufficient to overcome cross-environment background and attack shifts.

\begin{figure*}[t]
\centering
\includegraphics[width=0.94\textwidth]{fig_ext_02_corner_cases.pdf}
\caption{Deterministic corner-case PCAP fixture verification: (a) protocol and timeout flow-count divergence and (b) empirical proof of \texttt{BasicFlow.firstPacket()} payload double-counting inflating \texttt{Packet Length Mean}.}
\label{fig:corner_cases}
\end{figure*}

\begin{figure}[htbp]
\centering
\includegraphics[width=0.88\linewidth]{fig_ext_06_2x2_transfer_heatmap.pdf}
\caption{Capture-disjoint $2\times 2$ cross-extractor ROC-AUC across Morning Portmap (Domain A) and Midday Syn/UDPLag (Domain B) processed identically from raw UNB PCAP traces.}
\label{fig:x22}
\end{figure}

""" + tabs["tab08"]

    sec12 = r"""
% =============================================================================
\section{Domain-Shift Quantification, TreeSHAP Inversion, and Calibration}\label{sec:shift}
% =============================================================================

Quantitative distribution checks across benign baselines explain why neither schema alignment nor post-hoc calibration rescues out-of-distribution scoring (Figures~\ref{fig:ks_psi}--\ref{fig:cal}, Table~\ref{tab:shift_calibration}). A linear classifier trained strictly on Benign flows separates BCCC-2024 from CICIDS2017 at $0.9901$ ROC-AUC and from CIC-DDoS2019 at $0.9854$ ROC-AUC. Individual covariates shift sharply ($\mathrm{KS}=0.9963$ on \texttt{packet\_length\_min}; $\mathrm{KS}=0.9066$, $\mathrm{PSI}=3.90$ on \texttt{bytes\_per\_sec}; $\mathrm{PSI}=7.20$ on \texttt{tot\_packets}; $\mathrm{PSI}=7.85$ on \texttt{fwd\_header\_ratio}), accompanied by Spearman correlation Frobenius shifts of $16.79$ (vs.\ CICIDS Friday), $12.58$ (vs.\ complete CICIDS2017), and $19.12$ (vs.\ CIC-DDoS2019). LightGBM TreeSHAP~\cite{lundberg2020treeshap} feature importance rankings remain stable across internal seeds within each domain ($\rho=0.8522$ within BCCC; $\rho=0.7969$ within CICIDS Friday) yet invert between represented sources ($\rho=-0.2961$; Figure~\ref{fig:shap}): BCCC relies heavily on \texttt{fwd\_hdr\_per\_pkt} ($32.6\%$ normalised $|\mathrm{SHAP}|$), whereas CICIDS Friday prioritises \texttt{fwd\_avg\_packet\_size} ($26.0\%$) and \texttt{abs\_payload\_asym} ($20.6\%$).

Fitting post-hoc Sigmoid (Platt) or Isotonic calibrators strictly on combined represented validation partitions reduces in-domain $\mathrm{ECE}_{15}$ effectively---from $0.0200$ to $0.0025$ on BCCC Test and from $0.0105$ to $0.0012$ on CICIDS Friday Test under isotonic mapping---yet severely degrades external CIC-DDoS2019 two-file probability reliability, pushing isotonic $\mathrm{ECE}_{15}$ to $0.9541$ and dropping ROC-AUC from $0.7001$ to $0.6344$.

\begin{figure*}[t]
\centering
\includegraphics[width=0.94\textwidth]{fig07_ks_psi_heatmap.pdf}
\caption{Kolmogorov--Smirnov (KS) and Population Stability Index (PSI) covariate shift across all $28$ H2 features comparing BCCC-2024 against external CIC targets.}
\label{fig:ks_psi}
\end{figure*}

\begin{figure}[htbp]
\centering
\includegraphics[width=0.88\linewidth]{fig08_treeshap_importance_shift.pdf}
\caption{Normalised $|\text{TreeSHAP}|$ feature importance inversion between BCCC-2024 and CICIDS2017 Friday ($\rho=-0.2961$).}
\label{fig:shap}
\end{figure}

\begin{figure*}[t]
\centering
\includegraphics[width=0.94\textwidth]{fig09_reliability_calibration_diagrams.pdf}
\caption{Validation-fitted calibration reliability curves showing strong in-domain calibration but severe out-of-distribution degradation on external CIC-DDoS2019 traffic.}
\label{fig:cal}
\end{figure*}

""" + tabs["tab09"]

    sec13 = r"""
% =============================================================================
\section{Contemporary Baselines, Imbalance Strategies, and Efficiency}\label{sec:baselines}
% =============================================================================

Table~\ref{tab:baselines_timing} benchmarks nine contemporaneous baselines alongside six imbalance and domain-balancing protocols measured under uninterrupted $8$-core CPU execution. Across balanced represented M3 training ($N=80{,}000$), single tree ensembles match or marginally exceed three-fold OOF Stacking: Random Forest and LightGBM both reach $95.00\%$ represented $H_{F_1}$ (fitting in $4.96$\,s and $1.93$\,s, respectively), compared with $94.85\%$ ($\tau=0.50$) and $94.98\%$ ($\tau^*=0.80$, $32.00$\,s fit) for refitted Stacking ($94.96\%$ Frozen M3), $94.84\%$ for XGBoost ($1.30$\,s), and $94.80\%$ for CatBoost ($4.50$\,s). Standardised Logistic Regression sacrifices represented $H_{F_1}$ ($91.14\%$ / $86.22\%$) for a $2.4$\,KB footprint and $0.80\,\mu$s per-flow inference. We do not claim Stacking outperforms standalone tree learners on clean represented distributions.

Class-weighted XGBoost trained solely on BCCC ($80\text{k}$, $4.10$\,s) collapses to $0.00\%$ CICIDS Friday $F_1$ and $0.35\%$ external recall, whereas under balanced M3 sampling (\texttt{07\_ClassWeighted\_XGBoost}) it matches unweighted XGBoost ($94.84\%$ $H_{F_1}$). Similarly, BCCC class-imbalance techniques---inverse weights, $1{:}1$ undersampling ($N=65{,}658$), and random oversampling ($N=94{,}342$)---improve BCCC $F_1$ slightly ($90.40\% \to 90.48\%$) without enabling cross-domain detection ($0.00\%$--$0.01\%$ CICIDS Friday $F_1$). Reconciling benign-only Isolation Forest ($40\text{k}$ M3 Benign flows, $1.01$\,s), raw thresholding ($0.5 - s_{\mathrm{raw}}$) achieves $36.27\%$ external two-file recall ($23.38\%$ $H_{F_1}$) whereas $[p_1, p_{99}]$ source quantile normalisation yields $33.881\%$ external recall at $\tau^*=0.75$ ($1.96\%$ $H_{F_1}$ at $0.50$), with both scoring modes suffering $10.75\%$ false-alarm rates in mixed represented evaluation.

""" + tabs["tab10"]

    sec14 = r"""
% =============================================================================
\section{Telemetry Corruption Robustness and Grouped-OOF Sensitivity}\label{sec:robustness}
% =============================================================================

Across all \textbf{$18$ verified non-adversarial corruption conditions} averaged over test seeds $\{42, 123, 2026\}$ (Table~\ref{tab:sec15_robustness}, Figure~\ref{fig:sec15}), clean represented performance sits tightly clustered between $94.84\%$ ($G_5$) and $95.00\%$ ($M_3$\_RF), while Frozen M3 achieves $94.96\%$ and $G_1$ achieves $94.98\%$ ($\Delta_{\mathrm{clean}}=-0.14$\,pp for $G_5$ vs.\ $G_1$). Moderate additive Gaussian telemetry noise ($\sigma=0.05$) collapses unaugmented learners cleanly: Frozen M3 drops to $38.21\%$, $G_1$ to $40.19\%$, and $M_3$\_RF to $41.79\%$ $H_{F_1}$, whereas $G_5$ jitter augmentation preserves \textbf{$94.51\%$} ($+54.32$\,pp over $G_1$). Across all $18$ stress scenarios, $G_5$ raises mean corrupted $H_{F_1}$ from $79.09\%$ ($G_1$) to \textbf{$90.00\%$} ($+10.91$\,pp gain), cutting mean robustness degradation by \textbf{$69.54\%$} (from $15.89$\,pp to $4.84$\,pp; $70.03\%$ reduction relative to Frozen M3's $16.14$\,pp drop). Noticeably, under type-aware physical corruption ($\sigma=0.05$) where H2 ratios are recomputed consistently from perturbed raw counts, uncoupled Gaussian gains are smaller ($85.16\%$--$90.13\%$) and $M_3$\_RF ($90.13\%$) edges out $G_5$ ($89.74\%$).

To exclude clean--jitter twin OOF leakage during $G_5$ stacking training, we verify \texttt{G5\_GroupedOOF} using three-fold \texttt{StratifiedGroupKFold} pairing each clean training flow with its jittered replica inside the same fold. Clean represented $H_{F_1}$ ($94.83\%$ vs.\ $94.84\%$) and $\sigma=0.05$ Gaussian robustness ($94.51\%$ vs.\ $94.51\%$) remain virtually identical, proving $G_5$ tolerance reflects genuine decision-boundary smoothing rather than OOF twin memorisation. Early noisy validation ($\sigma=0.05$ at $\tau=0.50$) marginally ranked $G_7$ ($94.38\%$) above $G_5$ ($94.20\%$); multi-seed held-out evaluation across all $18$ conditions at $\tau^*=0.80$ clearly favours $G_5$ ($90.00\%$ vs.\ $G_7$ $82.42\%$). Crucially, $G_5$ improves represented-domain corruption stability without solving external transfer: two-file CIC-DDoS2019 recall stays at $1.685\%$ ($15{,}299$ vs.\ $15{,}301$ TP), $18$-file pooled recall stays at $0.1849\%$, and blind IDS2018 DoS/DDoS recall stays at $10.43\%$.

\begin{figure*}[t]
\centering
\includegraphics[width=0.95\textwidth]{fig12_sec15_robustness_comparison.pdf}
\caption{Multi-seed held-out corruption robustness across represented BCCC and CICIDS2017 test partitions ($18$ verified conditions, seeds $\{42,123,2026\}$).}
\label{fig:sec15}
\end{figure*}

""" + tabs["tab11"]

    sec15 = r"""
% =============================================================================
\section{Statistical Uncertainty and Independent Reproduction Governance (PC5)}\label{sec:uncertainty_repro}
% =============================================================================

Bootstrap resampling assumptions strongly alter empirical error bars (Figure~\ref{fig:uncertainty}, Table~\ref{tab:uncertainty}). On BCCC Test ($N=105{,}117$, $\tau=0.50$), $1{,}000$ invalid flow-level i.i.d.\ draws span just $0.44$\,pp ($90.06\%$--$90.50\%$). Resampling at the undirected host-pair cluster unit ($13{,}430$ pairs) expands $95\%$ bounds $53.6\times$ to $23.64$\,pp ($71.93\%$--$95.56\%$, and $23.30$\,pp at $\tau^*=0.80$), while $390$ contiguous temporal-window blocks span $14.05$\,pp ($80.88\%$--$94.93\%$). Cluster sizes are intensely skewed: the single largest BCCC host pair carries $19{,}407$ flows ($18.46\%$), the top five account for $35.80\%$, and the effective cluster count $1/\mathrm{HHI}$ equals only $21.62$. On CICIDS2017 Friday Test ($2{,}164$ pairs; $1/\mathrm{HHI}=1.999$), one host pair concentrates $70.51\%$ of flows and $100\%$ of attacks, causing $347$ of $1{,}000$ cluster draws to contain zero positives and collapse deterministically. Furthermore, cluster-paired $F_1$ differences between M3 Stacking and base trees all span zero ($+0.05$\,pp [$-0.96,+2.05$] vs.\ CatBoost; $-0.02$\,pp [$-1.10,+1.78$] vs.\ XGBoost; $-0.29$\,pp [$-1.65,+0.97$] vs.\ RF). All cluster and block bounds are therefore reported strictly as descriptive sensitivity bounds rather than exact finite-sample confidence intervals~\cite{cameron2008cluster}.

\paragraph{Reproducibility Tiers and Honest External Disclosure}
We structure clean-checkout reproducibility (\texttt{05\_INDEPENDENT\_REPRODUCTION/}) into Level A ($<5$\,min checksum and checkpoint audit), Level B ($\sim 30$\,min H2, strict split, AUC, and G5 suite), and Level C ($\sim 90$\,min full $22$-file streaming validation and dual-extractor PCAP execution), accompanied by pinned dependency lockfiles and blank evaluator report templates. While the authoring team verified Levels A, B, and C cleanly on a fresh checkout alongside all hydrated checkpoints, \textbf{independent third-party human reproduction outside the authoring group has not yet been completed} and is explicitly disclosed as pending prior to publication.

\begin{figure}[htbp]
\centering
\includegraphics[width=0.88\linewidth]{fig13_statistical_uncertainty_intervals.pdf}
\caption{Resampling sensitivity bounds ($B=1{,}000$) on BCCC Test comparing narrow invalid row-level i.i.d.\ draws against wide host-pair cluster and temporal-window block bounds.}
\label{fig:uncertainty}
\end{figure}

""" + tabs["tab12"]

    sec16 = r"""
% =============================================================================
\section{Discussion and Threats to Validity}\label{sec:discussion}
% =============================================================================

Four operational conclusions emerge across this empirical audit. First, high in-domain benchmark accuracy on random flow splits (whether $94.42\%$ three-class Stacking on $319$ BCCC features or $95\%$--$98.98\%$ literature baselines~\cite{tawalbeh2026,le2025}) primarily measures intra-capture separability across recurring flows and endpoints rather than portable threat detection. Second, physical unit harmonisation across extractors is necessary to remove gross arithmetic artefacts (duration units, $1^{\text{st}}$-packet payload inflation, non-TCP dropping) yet remains insufficient to overcome underlying network background shifts ($0.99$ benign separability) and inverted feature-importance hierarchies ($\rho=-0.2961$). Third, local noise tolerance achieved via source jitter augmentation ($G_5$) cannot extrapolate to unseen target clusters such as UDP amplification or HTTP HOIC floods. Fourth, extreme operational class skewness demands recall, false-positive rate, and balanced accuracy tracking alongside precision, coupled with hybrid anomaly escalation when operating out-of-distribution~\cite{sommer2010outside,axelsson2000base}.

\paragraph{Threats to Validity and Limitations}
(1) Although all $22$ legacy and M3 binary checkpoints are locally hydrated and verified bit-for-bit, minor cross-library refit flips persist under OpenMP threading in Mixed M3 ($68/87$ per-stratum vs.\ $590/516$ sequential RNG); (2) raw BCCC-2024 PCAPs are unavailable locally, confining identical-PCAP dual-extractor execution to five authentic UNB CIC-DDoS2019 TCP captures and four synthetic fixtures; (3) CICIDS2017 Friday places all positive DDoS flows on one host pair, and joint vector+host disjointness merges $>99\%$ of BCCC into one connected component; (4) CSE-CIC-IDS2018 official AWS CSVs reflect Excel's $1{,}048{,}576$-line release cap and exclude omitted \texttt{Thuesday-20-02-2018}, while remaining internal to UNB tooling lineage rather than a third-party escrow blind set; (5) multi-million-row pooled ROC-AUCs on Day 03-11/01-12 CIC-DDoS2019 reflect bounded strided reservoirs whereas \texttt{Prev\_2File}, \texttt{Blind\_IDS2018}, and \texttt{BruteForce} AUCs (and all threshold counts) are exact $100\%$-population evaluations; (6) the $18$ perturbation operators model non-adversarial telemetry corruption rather than white-box gradient or packet-crafting evasion; (7) historical Optuna search was constrained to three trials per base learner; and (8) independent third-party human reproduction outside the authoring team remains explicitly pending.
"""

    sec17 = r"""
% =============================================================================
\section{Conclusion and Future Work}\label{sec:conclusion}
% =============================================================================

High represented-domain performance---$94.4205\%$ accuracy on hydrated historical BCCC-2024 Stacking and $94.96\%$ Mixed-M3 harmonic $F_1$---does not translate into reliable zero-shot DDoS detection across external deployments. Across $70{,}427{,}637$ expanded CIC-DDoS2019 flows ($18$ captures across two days) and $3{,}145{,}724$ pre-frozen blind CSE-CIC-IDS2018 DoS/DDoS flows, Frozen M3 recall falls to $0.18\%$ and $10.42\%$, while strict host-pair ($66.08\%$) and chronological ($63.57\%$) splits expose heavy dependence inside standard random benchmarks. Source compilation and identical-PCAP execution across \texttt{NTLFlowLyzer} (\texttt{d99cd53}) and \texttt{CICFlowMeter-4.0} (\texttt{98a5eba}) prove that UDP exclusion, packet-\#1 double-counting, and timeout boundaries cause $15$--$36$\,pp cross-extractor drops, yet unifying extractors with \texttt{NTLFlowLyzer} leaves external recall at $0.47\%$ ($\text{ROC-AUC}=0.1753$), confirming environmental and attack-mechanism shifts dominate tooling differences. Exact Mann--Whitney rank-sum checks trace historical below-chance AUC ($0.2987$) to embedded XGBoost OOD inversion ($0.2523$) and unregularised meta-LR compounding ($0.4762$), whereas source jitter augmentation ($G_5$, confirmed leak-free under grouped-twin OOF folds) cuts represented corruption drop by $69.54\%$ across $18$ stresses without fixing external transfer. Promising future directions include open-source common flow exporters paired with session-disjoint cross-organisation benchmarks, domain-adaptive feature representations invariant to baseline traffic rates, and calibrated OOD deferral pipelines verified by independent external evaluators.

\section*{CRediT Authorship Contribution Statement}
\textbf{Muyo T. Vadeo}, \textbf{Amuluru Bhavana}, \textbf{Bolla Umanjali}, \textbf{Karthik N.}, and \textbf{Vaani V.}: Conceptualisation, Methodology, Software, Validation, Data curation, Writing -- original draft, Writing -- review \& editing. \emph{(Individual per-author CRediT role granularity, corresponding author email, and ORCID identifiers remain to be confirmed by the authors prior to formal journal submission.)}

\section*{Funding}
No external funding is declared for this study; any institutional funding acknowledgements remain to be confirmed by the authors.

\section*{Declaration of Competing Interest}
The authors declare no known competing financial interests or personal relationships that could have appeared to influence the work reported in this paper.

\section*{Declaration of Generative AI and AI-Assisted Technologies in the Writing Process}
During the preparation of this manuscript, AI-assisted coding and editorial tools were used to format LaTeX tables, refine academic prose, and structure automated verification scripts. All experimental measurements, checksums, statistical intervals, and codebase outputs were independently verified directly against local data and execution logs, and the authors take full responsibility for the content of the publication.

\section*{Data and Code Availability}
Public datasets are distributed by UNB CIC (\url{https://www.unb.ca/cic/datasets/}). Verification scripts, hashed pre-freeze manifests, audited CSV outputs, and reproduction instructions are maintained at \url{https://github.com/bhavana-7724/ddos_detection_cross_dataset_robustness} (preserving release \texttt{v2.0.0-jnca} alongside the \emph{Computer Networks} revision branch). Independent third-party human reproduction outside the authoring team remains explicitly pending prior to submission.

\bibliographystyle{elsarticle-num}
\bibliography{references}

\end{document}
"""

    return header + sec1 + sec2 + sec3 + sec4 + sec5 + sec6 + sec7 + sec8 + sec9 + sec10 + sec11 + sec12 + sec13 + sec14 + sec15 + sec16 + sec17
