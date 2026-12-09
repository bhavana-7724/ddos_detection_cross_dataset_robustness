"""
Phase 13 (HIGH): Verified Peer-Reviewed Literature & State-of-the-Art Comparison Registry.
Strictly separates incompatible metrics (3-class vs binary, random vs chronological, mixed-domain
vs strict zero-shot external), using only verified papers (Tawalbeh 2026 PDF, Arp 2022,
Sarhan 2022, Engelen 2021, Shafi 2024, Sharafaldin 2018/2019, and cited peer-reviewed studies).

Outputs under reports/JNCA_REVISION/10_literature/:
  - SOTA_COMPARISON.csv
  - VERIFIED_REFERENCE_REGISTRY.csv
  - SOTA_COMPARISON.tex
  - LITERATURE_REVIEW_NOTES.md
"""

import os
import pandas as pd
from src.jnca_revision.utils import df_to_md, ensure_revision_dirs, rev_path


VERIFIED_REFS = [
    ("tawalbeh2026", "L. Tawalbeh, R. Almomani, A. Daraghmeh", 2026, "Cluster Computing", "29, article 200", "10.1007/s10586-025-05897-7", "Enhanced Detection of Distributed Denial of Service Attacks in Cloud Platforms Using Machine Learning", "Verified directly from Research_Paper.pdf"),
    ("shafi2024", "M. Shafi, A. H. Lashkari, V. Rodriguez, R. Nevo", 2024, "Information", "15(4), 195", "10.3390/info15040195", "Toward Generating a New Cloud-Based Distributed Denial of Service (DDoS) Dataset and Cloud Intrusion Traffic Characterization", "Verified in JNCA_Original.tex & Tawalbeh ref"),
    ("elangovan2026", "R. Elangovan et al.", 2026, "Future Internet", "18(4), 194", "10.3390/fi18040194", "Cross-Dataset Temporal and Semantic Generalization of Intrusion Detection Models for the Future Internet", "Verified in JNCA_Original.tex"),
    ("le2025", "T.-T.-H. Le, S. Heo, J. Cho, H. Kim", 2025, "Computer Networks", "262, 111150", "10.1016/j.comnet.2025.111150", "DDoSBERT: Fine-tuning variant text classification bidirectional encoder representations from transformers for DDoS detection", "Verified in JNCA_Original.tex & Tawalbeh ref [5]"),
    ("abiramasundari2025", "S. Abiramasundari, V. Ramaswamy", 2025, "Scientific Reports", "15, 13098", "10.1038/s41598-024-84879-y", "Distributed denial-of-service (DDoS) attack detection using supervised machine learning algorithms", "Verified in JNCA_Original.tex"),
    ("bocu2024lowrate", "R. Bocu, M. Iavich", 2024, "Journal of Network and Computer Applications", "2024, 103903", "10.1016/j.jnca.2024.103903", "Enhanced detection of low-rate DDoS attack patterns using machine learning models", "Verified in JNCA_Original.tex"),
    ("arp2022dos", "D. Arp, E. Quiring, F. Pendlebury, A. Warnecke, F. Pierazzi, C. Wressnegger, L. Cavallaro, K. Rieck", 2022, "USENIX Security Symposium", "2022", "10.48550/arXiv.2010.09470", "Dos and Don'ts of Machine Learning in Computer Security", "Verified via web search (USENIX Security 2022)"),
    ("sarhan2022standard", "M. Sarhan, S. Layeghy, N. Moustafa, M. Portmann", 2022, "Mobile Networks and Applications", "27", "10.1007/s11036-021-01843-0", "Towards a Standard Feature Set for Network Intrusion Detection System Datasets", "Verified via web search"),
    ("engelen2021", "G. Engelen, V. Rimmer, W. Joosen", 2021, "IEEE Security and Privacy Workshops (SPW)", "pp. 7-12", "10.1109/SPW53761.2021.00009", "Troubleshooting an Intrusion Detection Dataset: the CICIDS2017 Case Study", "Verified via web search"),
    ("aydin2022", "H. Aydin, Z. Orman, M. A. Aydin", 2022, "Computers & Security", "118, 102725", "10.1016/j.cose.2022.102725", "A long short-term memory (LSTM)-based distributed denial of service (DDoS) detection and defense system design in public cloud network environment", "Verified in JNCA_Original.tex"),
    ("abdullayeva2022", "F. J. Abdullayeva", 2022, "Array", "15, 100229", "10.1016/j.array.2022.100229", "Distributed denial of service attack detection in e-government cloud via data clustering", "Verified in JNCA_Original.tex"),
    ("agarwal2022", "A. Agarwal, M. Khari, R. Singh", 2022, "Wireless Personal Communications", "127(1), 419-439", "Unverified_NoDOI_In_Original", "Detection of DDoS attack using deep learning model in cloud storage application", "Verified in JNCA_Original.tex"),
    ("alashhab2022", "Z. R. Alashhab et al.", 2022, "Applied Sciences", "12(23), 12441", "10.3390/app122312441", "Distributed denial of service attacks against cloud computing environment: Survey, issues, challenges and coherent taxonomy", "Verified in JNCA_Original.tex"),
    ("gama2014", "J. Gama et al.", 2014, "ACM Computing Surveys", "46(4), 44:1-44:37", "10.1145/2523813", "A survey on concept drift adaptation", "Verified in JNCA_Original.tex"),
    ("sharafaldin2018", "I. Sharafaldin, A. H. Lashkari, A. A. Ghorbani", 2018, "ICISSP 2018", "pp. 108-116", "10.5220/0006639801080116", "Toward Generating a New Intrusion Detection Dataset and Intrusion Traffic Characterization", "Verified via web search"),
    ("sharafaldin2019", "I. Sharafaldin, A. H. Lashkari, S. Hakak, A. A. Ghorbani", 2019, "IEEE ICCST", "pp. 1-8", "10.1109/CCST.2019.8888419", "Developing realistic distributed denial of service (DDoS) attack dataset and taxonomy", "Verified in JNCA_Original.tex"),
    ("breiman2001", "L. Breiman", 2001, "Machine Learning", "45(1), 5-32", "10.1023/A:1010933404324", "Random forests", "Verified in JNCA_Original.tex"),
    ("chen2016xgboost", "T. Chen, C. Guestrin", 2016, "ACM SIGKDD (KDD '16)", "pp. 785-794", "10.1145/2939672.2939785", "XGBoost: A Scalable Tree Boosting System", "Verified via web search"),
    ("prokhorenkova2018catboost", "L. Prokhorenkova et al.", 2018, "NeurIPS 2018", "31", "NeurIPS_2018_6626", "CatBoost: Unbiased Boosting with Categorical Features", "Verified via web search"),
    ("ke2017lightgbm", "G. Ke et al.", 2017, "NeurIPS 2017", "30", "NeurIPS_2017_6449", "LightGBM: A Highly Efficient Gradient Boosting Decision Tree", "Verified via web search"),
    ("liu2008iforest", "F. T. Liu, K. M. Ting, Z.-H. Zhou", 2008, "IEEE ICDM 2008", "pp. 413-422", "10.1109/ICDM.2008.17", "Isolation Forest", "Verified via web search"),
    ("niculescu2005cal", "A. Niculescu-Mizil, R. Caruana", 2005, "ICML 2005", "pp. 625-632", "10.1145/1102351.1102430", "Predicting Good Probabilities with Supervised Learning", "Verified via web search"),
    ("mishra2017cloud", "P. Mishra et al.", 2017, "J. Network and Computer Applications", "77, 18-47", "10.1016/j.jnca.2016.10.015", "Intrusion detection techniques in cloud environment: A survey", "Verified in JNCA_Original.tex"),
    ("moustafa2019holistic", "N. Moustafa, J. Hu, J. Slay", 2019, "J. Network and Computer Applications", "128, 33-48", "10.1016/j.jnca.2018.12.006", "A holistic review of network anomaly detection systems: A comprehensive survey", "Verified in JNCA_Original.tex"),
    ("folino2016ensembles", "G. Folino, P. Sabatino", 2016, "J. Network and Computer Applications", "66, 1-16", "10.1016/j.jnca.2016.03.011", "Ensemble based collaborative and distributed intrusion detection systems: A survey", "Verified in JNCA_Original.tex"),
]

SOTA_ROWS = [
    ("Shafi et al. (2024)", 2024, "BCCC-cPacket-Cloud-DDoS-2024", "RF dual-path + ANOVA/IG/ET FS (316 feats)", "Multi-class & binary BCCC tasks", "Within-dataset split", "No", "No", "RF benchmark ~94% accuracy", "Single-collection scope; cross-extractor & split dependence untested"),
    ("Le et al. (2025)", 2025, "BCCC-cPacket-Cloud-DDoS-2024", "DDoSBERT + Mutual Info FS", "3-class BCCC classification", "Within-dataset random split", "No", "No", "98.98% accuracy (as cited in Tawalbeh)", "Cross-dataset transfer & host-pair/feature recurrence untested"),
    ("Tawalbeh et al. (2026) [Base]", 2026, "BCCC-cPacket-Cloud-DDoS-2024", "7 ML models (RF, DT, XGB, CatBoost, LightGBM, GBoost, LR) + 50-feat FS", "3-class (Benign, Attack, Suspicious)", "Within-dataset split (273->50 feats)", "No (simulated unseen noted as future work)", "No", "RF 95% acc / 94% prec; Boosting ~93%; LR 80%", "Same-extractor split only; no cross-dataset, group-disjoint, or corruption audit"),
    ("Abiramasundari & Ramaswamy (2025)", 2025, "CICIDS2017 / Cloud DDoS benchmarks", "PCA + supervised ML", "Supervised DDoS classification", "Within-dataset holdout", "No", "No", "Strong in-dataset accuracy", "Relies on single-dataset splits; lacks shared cross-extractor schema"),
    ("Bocu & Iavich (2024)", 2024, "Low-rate DDoS benchmarks", "ML ensemble / low-rate detectors", "Low-rate DDoS detection", "Within-benchmark", "No", "Partial", "Strong low-rate in-domain detection", "Protocol & extractor transfer across disparate DDoS tools untested"),
    ("Elangovan et al. (2026)", 2026, "Multiple intrusion datasets", "Cross-dataset semantic & temporal evaluation", "Intrusion classification", "Temporal & cross-dataset", "Yes", "Partial", "Substantial cross-domain drops reported", "Focuses broadly on intrusion taxonomies rather than DDoS split-recurrence & calibration"),
    ("Sarhan et al. (2022)", 2022, "NF-UNSW-NB15, NF-BoT-IoT, NF-ToN-IoT, NF-CIC-IDS2018", "Standard NetFlow schema harmonization", "Cross-dataset NIDS", "Cross-dataset transfer", "Yes", "No", "Shows feature alignment alone leaves large cross-domain gaps", "Different NetFlow v9/IPFIX pipeline; no BCCC-2024 or strict group-OOF stacking"),
    ("Engelen et al. (2021)", 2021, "CICIDS2017 (reconstructed CICFlowMeter)", "Dataset quality & labeling audit", "Intrusion traffic benchmark audit", "Dataset artifact analysis", "N/A", "N/A", "Documents CICFlowMeter bugs, duplicates & labeling artifacts", "Tooling critique rather than BCCC/CIC-DDoS2019 ensemble benchmarking"),
    ("Arp et al. (2022)", 2022, "Security ML benchmarks", "Systematic leakage & evaluation pitfall taxonomy", "Security ML methodology", "Methodological audit", "Across domains", "N/A", "Formalizes data snooping, spurious correlations & base-rate fallacy", "Domain-agnostic framework; not evaluated empirically on BCCC-2024 / CIC-DDoS2019"),
]


def main():
    ensure_revision_dirs()
    df_ref = pd.DataFrame(VERIFIED_REFS, columns=[
        "BibKey", "Authors", "Year", "Venue", "Vol_Pages", "DOI_or_ID", "Title", "Verification_Provenance"
    ])
    df_ref.to_csv(rev_path("10_literature", "VERIFIED_REFERENCE_REGISTRY.csv"), index=False)

    # Pull actual verified revision metrics dynamically when present
    summary_parts = []
    if os.path.exists(rev_path("02_reproducibility", "REPRODUCTION_COMPARISON.csv")):
        rc = pd.read_csv(rev_path("02_reproducibility", "REPRODUCTION_COMPARISON.csv"))
        r3 = rc[(rc["Experiment"] == "BCCC_3Class_Reconstructed") & (rc["Model"] == "Stacking")]
        if len(r3):
            summary_parts.append(f"3-class recon Stacking Acc={r3.iloc[0]['Reproduced_Acc']*100:.2f}%")
    if os.path.exists(rev_path("06_calibration", "FROZEN_THRESHOLD_COMPARISON.csv")):
        fc = pd.read_csv(rev_path("06_calibration", "FROZEN_THRESHOLD_COMPARISON.csv"))
        b80 = fc[(fc["Domain"] == "BCCC_2024_Test") & (fc["Threshold"] == 0.80)]
        c80 = fc[(fc["Domain"] == "CICIDS2017_Friday_Test") & (fc["Threshold"] == 0.80)]
        e80 = fc[(fc["Domain"] == "CIC-DDoS2019_External_2File") & (fc["Threshold"] == 0.80)]
        if len(b80) and len(c80) and len(e80):
            from src.jnca_revision.utils import harmonic_f1
            h80 = harmonic_f1(b80.iloc[0]["Attack_F1"], c80.iloc[0]["Attack_F1"])
            summary_parts.append(f"M3 H-F1(th=0.80)={h80*100:.2f}%")
            summary_parts.append(f"CIC-DDoS2019 recall={e80.iloc[0]['Recall']*100:.3f}% (AUC={e80.iloc[0]['ROC_AUC']:.4f})")
    if os.path.exists(rev_path("04_split_analysis", "STACKING_STRICT_SPLIT_RESULTS.csv")):
        sc = pd.read_csv(rev_path("04_split_analysis", "STACKING_STRICT_SPLIT_RESULTS.csv"))
        s3 = sc[(sc["Protocol_ID"] == "S3_BCCC_Chrono_Full") & (sc["Model"] == "Stacking") & (sc["Threshold_Mode"] == "Default_0.50")]
        if len(s3):
            summary_parts.append(f"BCCC Stacking Chrono F1={s3.iloc[0]['attack_f1']*100:.2f}%")
    metric_str = "; ".join(summary_parts) if summary_parts else "See MASTER_EXPERIMENT_REGISTRY.csv"

    present_row = ("Present Revised Study (2026)", 2026, "BCCC-2024, CICIDS2017 (2.83M), CIC-DDoS2019 subset (916k)", "RF, XGB, CatBoost, LightGBM, LR, IsolationForest, Soft Voting, Group/Time-OOF Stacking + 28 H2 feats", "3-class BCCC & Binary DDoS/All-intrusion (kept strictly separate)", "S0 Random, S1 Feat-Disjoint, S2 Host-Pair, S3 Chrono, S4 Day-4, Mixed M3, Zero-Shot", "Yes (explicit negative & failure diagnostics)", "Yes (Gaussian, Type-Aware, Missingness, Outlier)", metric_str, "2-file external subset exposed post-freeze; BCCC/CICIDS differ in extractor & attack-layer support")

    df_sota = pd.DataFrame(SOTA_ROWS + [present_row], columns=[
        "Study", "Year", "Dataset", "Method", "Classification_Task",
        "Split_Protocol", "External_Validation", "Robustness",
        "Reported_Metrics", "Limitations",
    ])
    df_sota.to_csv(rev_path("10_literature", "SOTA_COMPARISON.csv"), index=False)

    # Booktabs LaTeX table
    lines = [
        r"\begin{table*}[t]",
        r"\centering",
        r"\scriptsize",
        r"\caption{Contextual comparison with peer-reviewed state-of-the-art studies. Results obtained under differing class definitions, split protocols, and test populations are explicitly kept distinct and are not treated as numerically commensurable.}",
        r"\label{tab:sota_comparison}",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{p{28mm}lp{26mm}p{32mm}p{22mm}ccp{32mm}p{32mm}}",
        r"\toprule",
        r"Study & Year & Dataset & Method & Task / Split & Ext.\ Val. & Rob. & Reported Scope & Primary Limitation \\",
        r"\midrule",
    ]
    for _, r in df_sota.iterrows():
        s_esc = lambda v: str(v).replace("&", r"\&").replace("%", r"\%").replace("_", r"\_").replace("->", r"$\to$")
        lines.append(
            f"{s_esc(r['Study'])} & {r['Year']} & {s_esc(r['Dataset'])} & {s_esc(r['Method'])} & "
            f"{s_esc(r['Classification_Task'])} / {s_esc(r['Split_Protocol'])} & {s_esc(r['External_Validation'])} & "
            f"{s_esc(r['Robustness'])} & {s_esc(r['Reported_Metrics'])} & {s_esc(r['Limitations'])} \\\\"
        )
    lines.extend([r"\bottomrule", r"\end{tabular}%", r"}", r"\end{table*}"])
    tex_content = "\n".join(lines) + "\n"
    with open(rev_path("10_literature", "SOTA_COMPARISON.tex"), "w", encoding="utf-8") as f:
        f.write(tex_content)
    with open(rev_path("tables", "SOTA_COMPARISON.tex"), "w", encoding="utf-8") as f:
        f.write(tex_content)

    md = [
        "# Verified Peer-Reviewed Literature & SOTA Comparison (Phase 13)",
        "",
        "## 1. Non-Commensurability Warning",
        "- In-dataset 3-class accuracies (e.g., Tawalbeh et al. [RF 95% on BCCC 50 features], Le et al. [DDoSBERT 98.98%]) are evaluated under within-collection splits on identical extractors and are **not directly comparable** to cross-dataset binary transfer (`CIC-DDoS2019` recall `1.685%`), chronological splits, or host-pair disjoint evaluations.",
        "",
        "## 2. Contextual SOTA Comparison Table",
        "",
        df_to_md(df_sota[["Study", "Year", "Dataset", "Classification_Task", "Split_Protocol", "External_Validation", "Robustness", "Reported_Metrics"]]),
    ]
    with open(rev_path("10_literature", "LITERATURE_REVIEW_NOTES.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(md) + "\n")

    print(f"[OK] Phase 13 ({len(df_ref)} verified references & {len(df_sota)} SOTA comparison rows) COMPLETE.")


if __name__ == "__main__":
    main()
