"""
Publication-Grade Figure (21 figures: PNG 300 DPI, Vector PDF, SVG) and
Elsevier/Booktabs LaTeX + CSV Table (12 tables: TABLE_01 to TABLE_12) Generator.
All ROC/PR curves and confusion matrices are plotted directly from raw labels & scores.
"""

import json
import os
import shutil
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import auc, confusion_matrix, precision_recall_curve, roc_curve

OUT_BASE = "reports/JNCA_FINAL_VALIDATION"
METRICS_DIR = os.path.join(OUT_BASE, "metrics")
FIG_PNG = os.path.join(OUT_BASE, "figures", "png")
FIG_PDF = os.path.join(OUT_BASE, "figures", "pdf")
FIG_SVG = os.path.join(OUT_BASE, "figures", "svg")
TABLES_DIR = os.path.join(OUT_BASE, "tables")
PAPER_FIG = os.path.join(OUT_BASE, "paper_ready", "figures")
PAPER_TAB = os.path.join(OUT_BASE, "paper_ready", "tables")

# Colorblind-safe Okabe-Ito inspired palette
PALETTE = ["#0072B2", "#D55E00", "#009E73", "#CC79A7", "#E69F00", "#56B4E9", "#332288"]


def setup_style():
    sns.set_theme(style="whitegrid", context="paper")
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.size": 10,
        "axes.labelsize": 10.5,
        "axes.titlesize": 11.5,
        "legend.fontsize": 9,
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
        "axes.edgecolor": "#333333",
        "axes.linewidth": 0.9,
        "lines.linewidth": 2.0,
    })


def save_fig(fig, name):
    for d, ext in [(FIG_PNG, "png"), (FIG_PDF, "pdf"), (FIG_SVG, "svg")]:
        kwargs = {"bbox_inches": "tight"}
        if ext == "png":
            kwargs["dpi"] = 300
        fig.savefig(os.path.join(d, f"{name}.{ext}"), **kwargs)
    shutil.copy2(os.path.join(FIG_PDF, f"{name}.pdf"), os.path.join(PAPER_FIG, f"{name}.pdf"))
    plt.close(fig)
    print(f"  Exported {name} (png/pdf/svg)")


def export_booktabs(df, table_name, caption="", label=""):
    csv_path = os.path.join(TABLES_DIR, f"{table_name}.csv")
    tex_path = os.path.join(TABLES_DIR, f"{table_name}.tex")
    df.to_csv(csv_path, index=False)

    # Clean numeric formatting for LaTeX
    df_fmt = df.copy()
    for c in df_fmt.columns:
        if pd.api.types.is_float_dtype(df_fmt[c]):
            df_fmt[c] = df_fmt[c].map(lambda x: "N/A" if pd.isna(x) else (f"{x:.4f}" if abs(x) < 10 else f"{x:.2f}"))

    latex_body = df_fmt.to_latex(index=False, escape=True)
    lines = [
        "\\begin{table*}[htbp]",
        "\\centering",
        f"\\caption{{{caption}}}" if caption else "",
        f"\\label{{{label}}}" if label else "",
        "\\resizebox{\\textwidth}{!}{%",
        latex_body.strip(),
        "}",
        "\\end{table*}",
    ]
    tex_str = "\n".join([l for l in lines if l != ""])
    with open(tex_path, "w", encoding="utf-8") as f:
        f.write(tex_str + "\n")

    shutil.copy2(csv_path, os.path.join(PAPER_TAB, f"{table_name}.csv"))
    shutil.copy2(tex_path, os.path.join(PAPER_TAB, f"{table_name}.tex"))
    print(f"  Exported {table_name} (csv + booktabs tex)")


def main():
    setup_style()
    print("=" * 75)
    print("GENERATING JNCA PUBLICATION FIGURES (1-21) AND TABLES (1-12)")
    print("=" * 75)

    with open(os.path.join(OUT_BASE, "manifests", "02_FINAL_MODEL_CONFIG.json"), "r", encoding="utf-8") as f:
        final_cfg = json.load(f)
    with open(os.path.join(OUT_BASE, "manifests", "01_SPLIT_MANIFEST.json"), "r", encoding="utf-8") as f:
        split_manifest = json.load(f)

    df_dup = pd.read_csv(os.path.join(METRICS_DIR, "01_DUPLICATE_OVERLAP.csv"))
    df_grp = pd.read_csv(os.path.join(METRICS_DIR, "01_GROUP_OVERLAP.csv"))
    df_proto = pd.read_csv(os.path.join(METRICS_DIR, "01_SPLIT_PROTOCOL_COMPARISON.csv"))
    df_prov = pd.read_csv(os.path.join(METRICS_DIR, "02_MODEL_PROVENANCE.csv"))
    df_comp = pd.read_csv(os.path.join(METRICS_DIR, "02_MODEL_COMPARISON.csv"))
    df_unseen = pd.read_csv(os.path.join(METRICS_DIR, "03_UNSEEN_DOMAIN_RESULTS.csv"))
    df_fam3 = pd.read_csv(os.path.join(METRICS_DIR, "03_ATTACK_FAMILY_RESULTS.csv"))
    df_fam4 = pd.read_csv(os.path.join(METRICS_DIR, "04_ATTACK_FAMILY_FAILURE.csv"))
    df_shift = pd.read_csv(os.path.join(METRICS_DIR, "04_FEATURE_SHIFT.csv"))
    df_sweep = pd.read_csv(os.path.join(METRICS_DIR, "04_DIAGNOSTIC_THRESHOLD_SWEEP.csv"))
    df_abl = pd.read_csv(os.path.join(METRICS_DIR, "05_CONTROLLED_ABLATION.csv"))
    df_rob_o = pd.read_csv(os.path.join(METRICS_DIR, "06_ROBUSTNESS_ORIGINAL.csv"))
    df_rob_ta = pd.read_csv(os.path.join(METRICS_DIR, "06_ROBUSTNESS_TYPE_AWARE.csv"))
    df_prior = pd.read_csv(os.path.join(METRICS_DIR, "06_PRIOR_SHIFT.csv"))
    df_seeds = pd.read_csv(os.path.join(METRICS_DIR, "06_SEED_STABILITY.csv"))
    df_ci = pd.read_csv(os.path.join(METRICS_DIR, "06_CONFIDENCE_INTERVALS.csv"))

    dat3 = np.load(os.path.join(OUT_BASE, "predictions", "exp3_cicddos2019_preds.npz"), allow_pickle=True)
    dat4 = np.load(os.path.join(OUT_BASE, "predictions", "exp4_failure_samples.npz"), allow_pickle=True)
    winner_id = final_cfg["selected_model_id"]
    dat2_win = np.load(os.path.join(OUT_BASE, "predictions", f"exp2_{winner_id}_preds.npz"))

    # ------------------------------------------------------------------
    # FIG 01: Split Independence Comparison (BCCC & CICIDS)
    # ------------------------------------------------------------------
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.5, 4.6))
    b_p = df_proto[df_proto["Dataset"] == "BCCC-cPacket-2024"].copy()
    labels_b = [s.replace("A_Original_Random_FullTrain", "A2: Random (Full)\n74% overlap")
                  .replace("A_Original_Random", "A1: Random (80k)\n71% overlap")
                  .replace("B_PreSplit_Deduplicated", "B: Pre-Split Dedup\n0% overlap")
                  .replace("C1_Group_Disjoint_IP_Pair", "C1: IP-Pair Disjoint\n0% IP overlap")
                  .replace("C2_Unseen_Attack_Family_With_Benign", "C2: Attack-Fam Holdout\n+ Benign")
                  .replace("D1_BCCC_Capture_Day4_Holdout", "D1: Unseen Day 4\nHoldout")
                  .replace("D2_BCCC_Chronological_70_15_15", "D2: Chronological\nLast 15%")
                for s in b_p["Protocol_ID"]]
    x = np.arange(len(b_p))
    w = 0.27
    ax1.bar(x - w, b_p["Test_Attack_F1"] * 100, w, label="Attack F1 (%)", color=PALETTE[0], edgecolor="black")
    ax1.bar(x, b_p["Test_Recall"] * 100, w, label="Recall (%)", color=PALETTE[1], edgecolor="black")
    ax1.bar(x + w, b_p["Test_FPR"] * 100, w, label="FPR (%)", color=PALETTE[3], edgecolor="black")
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels_b, rotation=28, ha="right", fontsize=8)
    ax1.set_ylabel("Percentage (%)")
    ax1.set_title("(a) BCCC-cPacket-2024 Across Validation Protocols")
    ax1.set_ylim(0, 108)
    ax1.legend(loc="upper right", frameon=True)

    c_p = df_proto[(df_proto["Dataset"] == "CICIDS2017-Friday-DDoS") & (df_proto["Test_Attack_F1"].notna())].copy()
    labels_c = [s.replace("A_Original_Random", "A: Random (80k)")
                  .replace("B_PreSplit_Deduplicated", "B: Pre-Split Dedup")
                  .replace("D_CICIDS_Chronological_65_15_20", "D: Chronological Tail")
                for s in c_p["Protocol_ID"]]
    xc = np.arange(len(c_p))
    ax2.bar(xc - w, c_p["Test_Attack_F1"] * 100, w, label="Attack F1 (%)", color=PALETTE[0], edgecolor="black")
    ax2.bar(xc, c_p["Test_Recall"] * 100, w, label="Recall (%)", color=PALETTE[1], edgecolor="black")
    ax2.bar(xc + w, c_p["Test_FPR"] * 100, w, label="FPR (%)", color=PALETTE[3], edgecolor="black")
    ax2.set_xticks(xc)
    ax2.set_xticklabels(labels_c, rotation=15, ha="right", fontsize=8.5)
    ax2.set_ylabel("Percentage (%)")
    ax2.set_title("(b) CICIDS2017 Friday DDoS (IP-Pair Group Split Infeasible: 1 Attack Pair)")
    ax2.set_ylim(0, 108)
    ax2.legend(loc="center right", frameon=True)
    plt.tight_layout()
    save_fig(fig, "fig01_split_independence")

    # ------------------------------------------------------------------
    # FIG 02: Clean vs Noisy Validation Model Selection
    # ------------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(9.5, 4.8))
    xs = df_comp["Val_Harmonic_F1_Clean"] * 100
    ys = df_comp["Val_Harmonic_F1_Corrupt_s05"] * 100
    sizes = 120 + df_comp["Val_Only_Selection_Score"] * 300
    for i, r in df_comp.iterrows():
        marker = "*" if r["Selected_By_Val_Only"] else "o"
        ms = 260 if r["Selected_By_Val_Only"] else 110
        ax.scatter(
            r["Val_Harmonic_F1_Clean"] * 100,
            r["Val_Harmonic_F1_Corrupt_s05"] * 100,
            s=ms, marker=marker, color=PALETTE[i % len(PALETTE)], edgecolor="black", zorder=4,
            label=f"{r['Model_ID']} (ValScore={r['Val_Only_Selection_Score']:.3f})"
        )
    ax.set_xlabel("Clean Validation Harmonic F1 (%)")
    ax.set_ylabel("Noisy Validation Harmonic F1 at Gaussian sigma=0.05 (%)")
    ax.set_title("Validation-Only Multi-Objective Model Selection Trade-Off")
    ax.legend(bbox_to_anchor=(1.02, 1), loc="upper left", frameon=True)
    plt.tight_layout()
    save_fig(fig, "fig02_clean_vs_noisy_model_selection")

    # ------------------------------------------------------------------
    # FIG 03: Unseen Third-Dataset Performance (CIC-DDoS2019)
    # ------------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(10.5, 4.8))
    u_sub = df_unseen[df_unseen["Subset"].isin(["All", "Dedup"])].copy()
    x = np.arange(len(u_sub))
    w = 0.2
    ax.bar(x - 1.5*w, u_sub["Recall"] * 100, w, label="Attack Recall (%)", color=PALETTE[0], edgecolor="black")
    ax.bar(x - 0.5*w, u_sub["Balanced_Accuracy"] * 100, w, label="Balanced Acc (%)", color=PALETTE[2], edgecolor="black")
    ax.bar(x + 0.5*w, u_sub["Macro_F1"] * 100, w, label="Macro F1 (%)", color=PALETTE[4], edgecolor="black")
    ax.bar(x + 1.5*w, u_sub["FPR"] * 100, w, label="Benign FPR (%)", color=PALETTE[1], edgecolor="black")
    ax.set_xticks(x)
    ax.set_xticklabels(u_sub["Task_ID"], rotation=20, ha="right", fontsize=8.5)
    ax.set_ylabel("Percentage (%)")
    ax.set_title("Independent Third-Dataset Zero-Shot Evaluation: CIC-DDoS2019 (03-11)")
    ax.set_ylim(0, 110)
    ax.legend(frameon=True)
    plt.tight_layout()
    save_fig(fig, "fig03_unseen_domain_performance")

    # ------------------------------------------------------------------
    # FIG 04: Per-Attack-Family Detection on CIC-DDoS2019
    # ------------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(9.5, 4.6))
    piv = df_fam3.pivot(index="Attack_Family", columns="Model", values="Recall") * 100
    piv.plot(kind="bar", ax=ax, color=PALETTE[:len(piv.columns)], edgecolor="black", width=0.72)
    ax.set_ylabel("Zero-Shot Detection Recall (%)")
    ax.set_title("CIC-DDoS2019 Attack-Family Zero-Shot Recall by Training Domain")
    ax.set_xticklabels(ax.get_xticklabels(), rotation=0, fontweight="bold")
    ax.set_ylim(0, 110)
    ax.legend(title="Frozen Model", frameon=True)
    plt.tight_layout()
    save_fig(fig, "fig04_attack_family_detection")

    # ------------------------------------------------------------------
    # FIG 05: Independent Domain Confusion Matrix (from raw predictions)
    # ------------------------------------------------------------------
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.0))
    for ax_c, title, p_arr, th, cmap in [
        (axes[0], f"{winner_id} (Frozen, tau=0.50)", dat3["p_final"], 0.50, "Blues"),
        (axes[1], "G1: BCCC-Only (tau=0.50)", dat3["p_g1"], 0.50, "Greens"),
        (axes[2], "G2: CICIDS-Only (tau=0.50)", dat3["p_g2"], 0.50, "Oranges"),
    ]:
        cm = confusion_matrix(dat3["y_true"], (p_arr >= th).astype(int), labels=[0, 1])
        sns.heatmap(cm, annot=True, fmt=",d", cmap=cmap, ax=ax_c, cbar=False,
                    xticklabels=["Benign", "DDoS"], yticklabels=["Benign", "DDoS"])
        ax_c.set_title(title)
        ax_c.set_xlabel("Predicted Label")
        ax_c.set_ylabel("True Label")
    plt.tight_layout()
    save_fig(fig, "fig05_independent_domain_confusion_matrix")

    # ------------------------------------------------------------------
    # FIG 06: Independent Domain ROC & PR Curves (from raw scores)
    # ------------------------------------------------------------------
    fig, (ax_r, ax_p) = plt.subplots(1, 2, figsize=(11.5, 4.6))
    for i, (lbl, p_arr) in enumerate([
        (f"{winner_id} (Mixed-Domain)", dat3["p_final"]),
        ("G1: BCCC-Only", dat3["p_g1"]),
        ("G2: CICIDS-Only", dat3["p_g2"]),
    ]):
        fpr_v, tpr_v, _ = roc_curve(dat3["y_true"], p_arr)
        pr_v, rec_v, _ = precision_recall_curve(dat3["y_true"], p_arr)
        roc_a = auc(fpr_v, tpr_v)
        # Subsample points smoothly for fast vector PDF/SVG rendering
        idx_r = np.linspace(0, len(fpr_v) - 1, min(1500, len(fpr_v)), dtype=int)
        idx_p = np.linspace(0, len(rec_v) - 1, min(1500, len(rec_v)), dtype=int)
        ax_r.plot(fpr_v[idx_r], tpr_v[idx_r], color=PALETTE[i], label=f"{lbl} (AUC={roc_a:.4f})")
        ax_p.plot(rec_v[idx_p], pr_v[idx_p], color=PALETTE[i], label=f"{lbl} (PR-AUC={auc(rec_v, pr_v):.4f})")
    ax_r.plot([0, 1], [0, 1], "k--", lw=1, alpha=0.6)
    ax_r.set_xlabel("False Positive Rate"); ax_r.set_ylabel("True Positive Rate")
    ax_r.set_title("CIC-DDoS2019 Zero-Shot ROC Curves")
    ax_r.legend(loc="lower right", frameon=True)
    ax_p.set_xlabel("Recall"); ax_p.set_ylabel("Precision")
    ax_p.set_title("CIC-DDoS2019 Zero-Shot Precision-Recall Curves")
    ax_p.legend(loc="lower left", frameon=True)
    plt.tight_layout()
    save_fig(fig, "fig06_independent_domain_roc_pr")

    # ------------------------------------------------------------------
    # FIG 07: Predicted Attack Probability Distributions (Exp 4)
    # ------------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(10.5, 4.8))
    dist_groups = []
    # BCCC Benign & Attack
    pb_raw = dat4["p_bccc_stk"]
    yb_raw = dat4["y_b_te"]
    dist_groups.append(("BCCC Benign\n(40-Feat Stk)", pb_raw[yb_raw == 0]))
    dist_groups.append(("BCCC Attack\n(40-Feat Stk)", pb_raw[yb_raw == 1]))
    lbls_c = dat4["lbls_cic_sample"].astype(str)
    ps_c = dat4["p_stk_sample"]
    for cname, disp in [
        ("BENIGN", "CICIDS Benign\n(40-Feat Stk)"),
        ("DDoS", "CICIDS DDoS\n(40-Feat Stk)"),
        ("DoS Hulk", "CICIDS DoS Hulk\n(40-Feat Stk)"),
        ("PortScan", "CICIDS PortScan\n(40-Feat Stk)"),
    ]:
        m = lbls_c == cname
        if m.sum() > 0:
            dist_groups.append((disp, ps_c[m]))
    # Add H2 G1 DDoS vs PortScan
    ph2_c = dat4["p_h2_sample"]
    if (lbls_c == "DDoS").sum() > 0:
        dist_groups.append(("CICIDS DDoS\n(H2 G1 Cat)", ph2_c[lbls_c == "DDoS"]))
    if (lbls_c == "PortScan").sum() > 0:
        dist_groups.append(("CICIDS PortScan\n(H2 G1 Cat)", ph2_c[lbls_c == "PortScan"]))

    vp = ax.violinplot([g[1][:15000] for g in dist_groups], showmedians=True, showextrema=False)
    for idx_v, body in enumerate(vp["bodies"]):
        body.set_facecolor(PALETTE[idx_v % len(PALETTE)])
        body.set_alpha(0.75)
    ax.axhline(0.50, color="red", linestyle="--", lw=1.4, label="Default Threshold tau=0.50")
    ax.set_xticks(np.arange(1, len(dist_groups) + 1))
    ax.set_xticklabels([g[0] for g in dist_groups], rotation=18, ha="right", fontsize=8.5)
    ax.set_ylabel("Predicted Intrusion Probability")
    ax.set_title("Score Compression Across Source vs. Target Traffic Regimes (Zero-Shot Transfer)")
    ax.legend(frameon=True)
    plt.tight_layout()
    save_fig(fig, "fig07_attack_probability_distributions")

    # ------------------------------------------------------------------
    # FIG 08: Feature Distribution Shift Summary (Top PSI Raw vs H2)
    # ------------------------------------------------------------------
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.5, 4.8))
    s40 = df_shift[df_shift["Schema"] == "40_Raw_Common"].sort_values("PSI", ascending=False).head(10).iloc[::-1]
    sh2 = df_shift[df_shift["Schema"] == "28_H2_Harmonized"].sort_values("PSI", ascending=False).head(10).iloc[::-1]
    ax1.barh(s40["Feature"], s40["PSI"], color=PALETTE[1], edgecolor="black")
    ax1.set_xlabel("Population Stability Index (PSI)")
    ax1.set_title("(a) Top 10 Shifted Raw Common Features (40-Feat)")
    ax2.barh(sh2["Feature"], sh2["PSI"], color=PALETTE[0], edgecolor="black")
    ax2.set_xlabel("Population Stability Index (PSI)")
    ax2.set_title("(b) Top 10 Shifted Harmonized H2 Features (28-Feat)")
    plt.tight_layout()
    save_fig(fig, "fig08_feature_shift_summary")

    # ------------------------------------------------------------------
    # FIG 09: Per-Attack-Family False Negative Rate Across CICIDS2017 (All 14 Families)
    # ------------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(11.5, 5.0))
    f4_plot = df_fam4[
        (~df_fam4["Attack_Family"].str.contains("BENIGN|ALL_INTRUSIONS"))
        & (df_fam4["Model"].isin(["40Feat_Stacking (argmax)", "H2_CatBoost_G1 (th=0.50)"]))
    ]
    piv4 = f4_plot.pivot(index="Attack_Family", columns="Model", values="Recall") * 100
    piv4.sort_values("H2_CatBoost_G1 (th=0.50)").plot(kind="barh", ax=ax, color=[PALETTE[1], PALETTE[0]], edgecolor="black")
    ax.set_xlabel("Zero-Shot Detection Recall (%)")
    ax.set_title("Per-Family Zero-Shot Recall Across All 14 CICIDS2017 Intrusion Classes")
    ax.set_xlim(0, 105)
    ax.legend(frameon=True)
    plt.tight_layout()
    save_fig(fig, "fig09_per_family_false_negative_rate")

    # ------------------------------------------------------------------
    # FIG 10: Diagnostic Threshold Sensitivity (40-Feat Stacking)
    # ------------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(8.2, 4.5))
    ax.plot(df_sweep["Threshold"], df_sweep["recall"] * 100, marker="o", color=PALETTE[0], label="All-Intrusion Recall (%)")
    ax.plot(df_sweep["Threshold"], df_sweep["fpr"] * 100, marker="s", color=PALETTE[1], label="Benign FPR (%)")
    ax.plot(df_sweep["Threshold"], df_sweep["precision"] * 100, marker="^", color=PALETTE[2], label="Precision (%)")
    ax.plot(df_sweep["Threshold"], df_sweep["attack_f1"] * 100, marker="d", color=PALETTE[3], label="Attack F1 (%)")
    ax.set_xlabel("Diagnostic Operating Threshold (tau)")
    ax.set_ylabel("Percentage (%)")
    ax.set_title("Diagnostic Threshold Sensitivity (40-Feat Stacking on Full CICIDS2017)")
    ax.legend(frameon=True)
    plt.tight_layout()
    save_fig(fig, "fig10_threshold_sensitivity")

    # ------------------------------------------------------------------
    # FIG 11: Controlled One-Factor Feature Ablation (A0-A6)
    # ------------------------------------------------------------------
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.6))
    xa = np.arange(len(df_abl))
    ax1.errorbar(xa, df_abl["BCCC_F1_Mean"] * 100, yerr=df_abl["BCCC_F1_Std"] * 100, marker="o", capsize=4, color=PALETTE[0], label="BCCC In-Domain F1 (%)")
    ax1.errorbar(xa, df_abl["CICIDS_ROC_AUC_Mean"] * 100, yerr=df_abl["CICIDS_ROC_AUC_Std"] * 100, marker="s", capsize=4, color=PALETTE[1], label="CICIDS Friday ROC-AUC x 100")
    ax1.errorbar(xa, df_abl["CICDDoS19_ROC_AUC_Mean"] * 100, yerr=df_abl["CICDDoS19_ROC_AUC_Std"] * 100, marker="^", capsize=4, color=PALETTE[2], label="CIC-DDoS2019 ROC-AUC x 100")
    ax1.set_xticks(xa); ax1.set_xticklabels(df_abl["Ablation_ID"])
    ax1.set_ylabel("Score / Percentage")
    ax1.set_title("(a) Controlled Ablation: Source F1 & Target Rank Separation")
    ax1.legend(frameon=True)

    ax2.errorbar(xa, df_abl["CICIDS_Recall_thCal_Mean"] * 100, yerr=df_abl["CICIDS_Recall_thCal_Std"] * 100, marker="s", capsize=4, color=PALETTE[1], label="CICIDS Friday Recall @ Val tau* (%)")
    ax2.errorbar(xa, df_abl["CICDDoS19_Recall_th50_Mean"] * 100, yerr=df_abl["CICDDoS19_Recall_th50_Std"] * 100, marker="^", capsize=4, color=PALETTE[2], label="CIC-DDoS2019 Recall @ 0.50 (%)")
    ax2.errorbar(xa, df_abl["CICDDoS19_FPR_th50_Mean"] * 100, yerr=df_abl["CICDDoS19_FPR_th50_Std"] * 100, marker="d", capsize=4, color=PALETTE[3], linestyle="--", label="CIC-DDoS2019 Benign FPR (%)")
    ax2.set_xticks(xa); ax2.set_xticklabels(df_abl["Ablation_ID"])
    ax2.set_ylabel("Percentage (%)")
    ax2.set_title("(b) External Transfer Recall & Benign FPR Across A0-A6")
    ax2.legend(frameon=True)
    plt.tight_layout()
    save_fig(fig, "fig11_feature_ablation")

    # ------------------------------------------------------------------
    # FIG 12, 13, 14, 15, 16: Robustness & Uncertainty (Exp 6)
    # ------------------------------------------------------------------
    gn = df_rob_o[df_rob_o["Perturbation_Type"] == "Gaussian_Noise"]
    fig, ax = plt.subplots(figsize=(8.0, 4.5))
    ax.errorbar(gn["Severity_Value"], gn["BCCC_F1_Mean"] * 100, yerr=gn["BCCC_F1_Std"] * 100, marker="o", capsize=3, color=PALETTE[0], label="BCCC F1 (%)")
    ax.errorbar(gn["Severity_Value"], gn["CICIDS_F1_Mean"] * 100, yerr=gn["CICIDS_F1_Std"] * 100, marker="s", capsize=3, color=PALETTE[1], label="CICIDS Friday F1 (%)")
    ax.plot(gn["Severity_Value"], gn["CICDDoS19_BalAcc_Mean"] * 100, marker="^", color=PALETTE[2], label="CIC-DDoS2019 BalAcc (%)")
    ax.set_xlabel("Additive Post-Feature Gaussian Std Scale (sigma)")
    ax.set_ylabel("Percentage (%)")
    ax.set_title("Naive Post-Feature Gaussian Noise Degradation Across All Three Datasets")
    ax.set_ylim(0, 108); ax.legend(frameon=True)
    save_fig(fig, "fig12_gaussian_robustness")

    mf = df_rob_o[df_rob_o["Perturbation_Type"] == "Missing_Features"]
    gmf = df_rob_ta[df_rob_ta["Perturbation_Type"] == "Group_Missingness"]
    fig, ax = plt.subplots(figsize=(8.2, 4.5))
    ax.plot(mf["Severity_Value"] * 100, mf["BCCC_F1_Mean"] * 100, marker="o", color=PALETTE[0], label="BCCC F1 (MCAR Individual)")
    ax.plot(mf["Severity_Value"] * 100, mf["CICIDS_F1_Mean"] * 100, marker="s", color=PALETTE[1], label="CICIDS F1 (MCAR Individual)")
    ax.plot(gmf["Severity_Value"] * 100, gmf["BCCC_F1_Mean"] * 100, marker="o", linestyle="--", color=PALETTE[0], label="BCCC F1 (Group Masking)")
    ax.plot(gmf["Severity_Value"] * 100, gmf["CICIDS_F1_Mean"] * 100, marker="s", linestyle="--", color=PALETTE[1], label="CICIDS F1 (Group Masking)")
    ax.set_xlabel("Missingness Rate (%)"); ax.set_ylabel("Attack F1 (%)")
    ax.set_title("Individual MCAR vs. Semantic Feature-Group Missingness Robustness")
    ax.set_ylim(40, 105); ax.legend(frameon=True)
    save_fig(fig, "fig13_missingness_robustness")

    out_d = df_rob_o[df_rob_o["Perturbation_Type"] == "Outliers"]
    fig, ax = plt.subplots(figsize=(8.0, 4.5))
    ax.plot(out_d["Severity_Value"] * 100, out_d["BCCC_F1_Mean"] * 100, marker="o", color=PALETTE[0], label="BCCC F1 (%)")
    ax.plot(out_d["Severity_Value"] * 100, out_d["CICIDS_F1_Mean"] * 100, marker="s", color=PALETTE[1], label="CICIDS Friday F1 (%)")
    ax.plot(out_d["Severity_Value"] * 100, out_d["CICDDoS19_BalAcc_Mean"] * 100, marker="^", color=PALETTE[2], label="CIC-DDoS2019 BalAcc (%)")
    ax.set_xlabel("Outlier Contamination Fraction (%, +5 train std)"); ax.set_ylabel("Percentage (%)")
    ax.set_title("Extreme Outlier Contamination Sensitivity Across Three Datasets")
    ax.set_ylim(40, 105); ax.legend(frameon=True)
    save_fig(fig, "fig14_outlier_robustness")

    ta_n = df_rob_ta[df_rob_ta["Perturbation_Type"] == "TypeAware_Noise"]
    fig, ax = plt.subplots(figsize=(8.5, 4.6))
    ax.plot(gn["Severity_Value"], gn["BCCC_F1_Mean"] * 100, marker="o", linestyle="--", color=PALETTE[0], label="BCCC: Original Post-Feature Gaussian")
    ax.plot(ta_n["Severity_Value"], ta_n["BCCC_F1_Mean"] * 100, marker="o", color=PALETTE[0], label="BCCC: Type-Aware Physical Primitive Jitter")
    ax.plot(gn["Severity_Value"], gn["CICIDS_F1_Mean"] * 100, marker="s", linestyle="--", color=PALETTE[1], label="CICIDS: Original Post-Feature Gaussian")
    ax.plot(ta_n["Severity_Value"], ta_n["CICIDS_F1_Mean"] * 100, marker="s", color=PALETTE[1], label="CICIDS: Type-Aware Physical Primitive Jitter")
    ax.set_xlabel("Perturbation Magnitude (sigma)"); ax.set_ylabel("Attack F1 (%)")
    ax.set_title("Original Additive Noise vs. Physically Consistent Type-Aware Corruption")
    ax.set_ylim(0, 108); ax.legend(frameon=True)
    save_fig(fig, "fig15_type_aware_vs_original_noise")

    fig, ax = plt.subplots(figsize=(8.2, 4.5))
    for i, dom in enumerate(df_prior["Domain"].unique()):
        sub = df_prior[df_prior["Domain"] == dom]
        ax.plot(sub["Attack_Prevalence"] * 100, sub["Analytic_Projected_Precision"] * 100, marker="o", color=PALETTE[i], label=f"{dom} (Analytic Bayes)")
        ax.plot(sub["Attack_Prevalence"] * 100, sub["Empirical_Precision_Mean"] * 100, marker="x", linestyle=":", color=PALETTE[i], label=f"{dom} (Empirical)")
    ax.set_xlabel("Hypothetical Operational Attack Prevalence (%)"); ax.set_ylabel("Operational Precision (%)")
    ax.set_title("Prior Shift Effect on Operational Precision (Base-Rate Fallacy Analysis)")
    ax.set_ylim(0, 105); ax.legend(frameon=True, fontsize=8)
    save_fig(fig, "fig16_precision_vs_prevalence")

    # ------------------------------------------------------------------
    # FIG 17-21: Section 10 Supplementary Architecture, Zero-Shot, Mixed-Domain, CMs
    # ------------------------------------------------------------------
    # Fig 17: Proposed Evaluation Framework Diagram
    fig, ax = plt.subplots(figsize=(11, 3.8))
    ax.axis("off")
    stages = [
        ("1. Raw Traffic\nBCCC-2024\nCICIDS2017\nCIC-DDoS2019", 0.10, "#cfe2f3"),
        ("2. Unit & Schema\nHarmonization (H2)\n28 Invariants\nZero IDs / Clip >=0", 0.30, "#d9d2e9"),
        ("3. Split Audit\nDedup, IP-Pair Group\n& Day-4 Holdouts", 0.50, "#d9ead3"),
        ("4. Val-Only Selection\nMulti-Obj Criterion\nZero Test Exposure", 0.70, "#fce5cd"),
        ("5. Unseen & Stress\nCIC-DDoS2019 + Wed\nType-Aware & Bayes", 0.90, "#f4cccc"),
    ]
    for txt, cx, col in stages:
        rect = plt.Rectangle((cx - 0.085, 0.25), 0.17, 0.50, facecolor=col, edgecolor="black", lw=1.4, transform=ax.transAxes)
        ax.add_patch(rect)
        ax.text(cx, 0.50, txt, ha="center", va="center", fontsize=9, fontweight="bold", transform=ax.transAxes)
    for k in range(len(stages) - 1):
        ax.annotate("", xy=(stages[k + 1][1] - 0.088, 0.50), xytext=(stages[k][1] + 0.088, 0.50),
                    xycoords="axes fraction", textcoords="axes fraction", arrowprops=dict(arrowstyle="->", lw=2, color="black"))
    ax.set_title("End-to-End JNCA Scientific Validation & Leakage-Controlled Evaluation Framework", fontweight="bold")
    save_fig(fig, "fig17_evaluation_framework")

    # Fig 18: Dataset & Split Architecture
    fig, ax = plt.subplots(figsize=(9.5, 4.4))
    ds_names = ["BCCC-2024\n(Cloud L4)", "CICIDS2017 Fri\n(Campus LOIC)", "CICIDS2017 Wed\n(Campus DoS)", "CIC-DDoS2019\n(03-11 Unseen)"]
    ben_cnt = [413199, 97718, 440031, 8802]
    att_cnt = [287575, 128027, 252661, 908057]
    xd = np.arange(len(ds_names))
    ax.bar(xd, np.array(ben_cnt)/1000, label="Benign Flows (k)", color=PALETTE[2], edgecolor="black")
    ax.bar(xd, np.array(att_cnt)/1000, bottom=np.array(ben_cnt)/1000, label="Attack / DDoS Flows (k)", color=PALETTE[1], edgecolor="black")
    ax.set_xticks(xd); ax.set_xticklabels(ds_names, fontweight="bold")
    ax.set_ylabel("Flow Count (Thousands)")
    ax.set_title("Multi-Dataset Class Composition Across Training, Development-Exposed, and Unseen Domains")
    ax.legend(frameon=True)
    save_fig(fig, "fig18_dataset_split_architecture")

    # Fig 19: Zero-Shot Transfer Summary (incl G1, G2, CIC-DDoS2019)
    hist_gen = pd.read_csv("reports/PAPER_FINAL/metrics/FINAL_GENERALIZATION.csv")
    fig, ax = plt.subplots(figsize=(9.5, 4.5))
    g_rows = hist_gen[hist_gen["Paradigm"].str.contains("G1|G2")].copy()
    u_g12 = df_unseen[df_unseen["Task_ID"].isin(["G1_BCCC_Only_th50", "G2_CICIDS_Only_th50"])]
    labels_z = [
        "G1: BCCC->CICIDS Fri", "G1: BCCC->CICIDS Wed", "G2: CICIDS->BCCC",
        "G1: BCCC->DDoS2019", "G2: CICIDS->DDoS2019",
    ]
    rec_z = list(g_rows["Attack_Recall"] * 100) + list(u_g12["Recall"] * 100)
    auc_z = list(g_rows["ROC_AUC"] * 100) + list(u_g12["ROC_AUC"] * 100)
    xz = np.arange(len(labels_z))
    ax.bar(xz - 0.18, rec_z, 0.36, label="Zero-Shot Recall @ 0.50 (%)", color=PALETTE[1], edgecolor="black")
    ax.bar(xz + 0.18, auc_z, 0.36, label="ROC-AUC x 100", color=PALETTE[0], edgecolor="black")
    ax.set_xticks(xz); ax.set_xticklabels(labels_z, rotation=15, ha="right", fontsize=8.5)
    ax.set_ylabel("Percentage / Score x 100")
    ax.set_title("Zero-Shot Single-Source Transfer Across Target Environments")
    ax.set_ylim(0, 108); ax.legend(frameon=True)
    save_fig(fig, "fig19_zero_shot_transfer")

    # Fig 20: Mixed-Domain Performance (M2/M3/M4 + RF/XGB/SV/Stacking)
    fig, ax = plt.subplots(figsize=(10.0, 4.6))
    xm = np.arange(len(df_comp))
    wm = 0.25
    ax.bar(xm - wm, df_comp["BCCC_Test_F1_th50"] * 100, wm, label="BCCC Dev-Exposed Test F1 (%)", color=PALETTE[0], edgecolor="black")
    ax.bar(xm, df_comp["CICIDS_Test_F1_th50"] * 100, wm, label="CICIDS Dev-Exposed Test F1 (%)", color=PALETTE[1], edgecolor="black")
    ax.bar(xm + wm, df_comp["Test_Harmonic_F1_Clean"] * 100, wm, label="Harmonic F1 (%)", color=PALETTE[2], edgecolor="black")
    ax.set_xticks(xm); ax.set_xticklabels(df_comp["Model_ID"], rotation=18, ha="right")
    ax.set_ylabel("Attack F1 Score (%)"); ax.set_ylim(80, 103)
    ax.set_title("Mixed-Domain Candidate Models on Held-Out Represented Domains")
    ax.legend(frameon=True)
    save_fig(fig, "fig20_mixed_domain_performance")

    # Fig 21: Winner Confusion Matrices on BCCC, CICIDS Friday, & CIC-DDoS2019 (from raw predictions)
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.0))
    for ax_c, title, yt, pv, cmap in [
        (axes[0], f"{winner_id}: BCCC Test (Dev-Exposed)", dat2_win["y_b_te"], dat2_win["pb_te"], "Blues"),
        (axes[1], f"{winner_id}: CICIDS Friday (Dev-Exposed)", dat2_win["y_c_te"], dat2_win["pc_te"], "Greens"),
        (axes[2], f"{winner_id}: CIC-DDoS2019 (Unseen 3rd)", dat3["y_true"], dat3["p_final"], "Purples"),
    ]:
        cm = confusion_matrix(yt, (pv >= 0.50).astype(int), labels=[0, 1])
        sns.heatmap(cm, annot=True, fmt=",d", cmap=cmap, ax=ax_c, cbar=False,
                    xticklabels=["Benign", "Attack"], yticklabels=["Benign", "Attack"])
        ax_c.set_title(title); ax_c.set_xlabel("Predicted"); ax_c.set_ylabel("True")
    plt.tight_layout()
    save_fig(fig, "fig21_bidirectional_confusion_matrices")

    # ------------------------------------------------------------------
    # EXPORT 12 ESSENTIAL PAPER TABLES (CSV + CLEAN BOOKTABS LATEX)
    # ------------------------------------------------------------------
    # TABLE 1: Dataset descriptions and class distributions
    t1 = pd.DataFrame([
        {"Dataset": "BCCC-cPacket-Cloud-DDoS-2024", "Environment": "Cloud Testbed (2023-12)", "Role": "Source + Mixed-Dev", "Total_Flows": 700774, "Benign": 413199, "Attack_or_Intrusion": 287575, "Attack_Pct": 41.04, "Raw_Cols": 324},
        {"Dataset": "CICIDS2017 Friday DDoS", "Environment": "Enterprise Campus (2017-07)", "Role": "Target + Mixed-Dev", "Total_Flows": 225745, "Benign": 97718, "Attack_or_Intrusion": 128027, "Attack_Pct": 56.71, "Raw_Cols": 79},
        {"Dataset": "CICIDS2017 Full (All 8 Days)", "Environment": "Enterprise Campus (2017-07)", "Role": "T1 Broad Zero-Shot", "Total_Flows": 2830743, "Benign": 2273097, "Attack_or_Intrusion": 557646, "Attack_Pct": 19.70, "Raw_Cols": 79},
        {"Dataset": "CIC-DDoS2019 (03-11 Portmap+UDPLag)", "Environment": "UNB Reflection/Flood (2018-11)", "Role": "Independent 3rd Domain (Zero-Shot)", "Total_Flows": 916859, "Benign": 8802, "Attack_or_Intrusion": 908057, "Attack_Pct": 99.04, "Raw_Cols": 88},
    ])
    export_booktabs(t1, "TABLE_01_DATASETS", "Benchmark Dataset Characteristics and Class Distributions", "tab:datasets")

    # TABLE 2: Feature harmonization and semantic mapping (top 14 representative + all 28 groups summary)
    t2 = df_shift[df_shift["Schema"] == "28_H2_Harmonized"][["Feature", "BCCC_Median", "CICIDS_Median", "PSI", "SMD"]].copy()
    export_booktabs(t2, "TABLE_02_FEATURE_HARMONIZATION", "28-Feature Mode H2 Harmonization and Source-Target Distribution Shift", "tab:harmonization")

    # TABLE 3: Model and hyperparameter configurations (from provenance CSV)
    t3 = df_prov[["Model_ID", "Algorithm", "Train_Samples", "Random_Seed", "Best_Hyperparameters", "Checkpoint_Loadable"]].copy()
    export_booktabs(t3, "TABLE_03_MODEL_CONFIGURATIONS", "Model Architectures and Hyperparameter Provenance", "tab:model_configs")

    # TABLE 4: BCCC 3-class historical baseline
    t4 = pd.read_csv("reports/model_comparison.csv")
    t4["Evaluation_Type"] = "In-Domain BCCC 3-Class (Historical Baseline)"
    export_booktabs(t4, "TABLE_04_BCCC_3CLASS_COMPARISON", "In-Domain BCCC Three-Class Model Comparison (Historical Baseline)", "tab:bccc_3class")

    # TABLE 5: Zero-shot forward & reverse transfer + CIC-DDoS2019 single-source
    t5_hist = hist_gen[hist_gen["Paradigm"].str.contains("G1|G2")].copy()
    t5_hist["Evaluation_Type"] = "Zero-Shot Source-to-Target"
    export_booktabs(t5_hist, "TABLE_05_ZERO_SHOT_TRANSFER", "Zero-Shot Forward and Reverse Cross-Dataset Transfer", "tab:zero_shot")

    # TABLE 6: Mixed-domain performance (new validation-only audit + development-exposed test)
    t6 = df_comp[["Model_ID", "Val_Harmonic_F1_Clean", "Val_Harmonic_F1_Corrupt_s05", "Val_Only_Selection_Score", "BCCC_Test_F1_th50", "CICIDS_Test_F1_th50", "Test_Harmonic_F1_Clean", "Selected_By_Val_Only", "Evaluation_Tag"]].copy()
    export_booktabs(t6, "TABLE_06_MIXED_DOMAIN_PERFORMANCE", "Mixed-Domain Candidate Ranking (Validation-Only Selection vs. Development-Exposed Test)", "tab:mixed_domain")

    # TABLE 7: Independent third-domain evaluation (CIC-DDoS2019)
    t7 = df_unseen[["Task_ID", "Evaluation_Type", "Sample_Count", "Pos_Support", "Neg_Support", "Recall", "Precision", "Attack_F1", "Macro_F1", "Balanced_Accuracy", "FPR", "ROC_AUC"]].copy()
    export_booktabs(t7, "TABLE_07_THIRD_DOMAIN_EVALUATION", "Independent Unseen Third-Domain Evaluation on CIC-DDoS2019 (Portmap + UDPLag)", "tab:third_domain")

    # TABLE 8: Leakage and split-protocol comparison
    t8 = df_proto[["Protocol_ID", "Dataset", "Train_N", "Test_N", "Train_Test_Feat_Overlap_Pct", "Test_Recall", "Test_Attack_F1", "Test_FPR", "Test_ROC_AUC"]].copy()
    export_booktabs(t8, "TABLE_08_LEAKAGE_SPLIT_COMPARISON", "In-Domain Performance Across Random, Deduplicated, Group-Disjoint, and Day-Separated Splits", "tab:split_protocols")

    # TABLE 9: Controlled feature ablation (A0-A6)
    t9 = df_abl[["Ablation_ID", "N_Features", "BCCC_F1_Mean", "CICIDS_ROC_AUC_Mean", "CICIDS_Recall_thCal_Mean", "CICIDS_FPR_thCal_Mean", "CICDDoS19_Recall_th50_Mean", "CICDDoS19_FPR_th50_Mean", "CICDDoS19_ROC_AUC_Mean"]].copy()
    export_booktabs(t9, "TABLE_09_CONTROLLED_ABLATION", "Controlled One-Factor Feature-Harmonization Ablation (Mean Across Seeds 42, 123, 2026)", "tab:ablation")

    # TABLE 10: Robustness & uncertainty summary
    t10 = pd.concat([
        df_orig_row := df_rob_o[["Protocol", "Perturbation_Type", "Severity_Label", "BCCC_F1_Mean", "BCCC_F1_Std", "CICIDS_F1_Mean", "CICDDoS19_BalAcc_Mean"]],
        df_rob_ta[["Protocol", "Perturbation_Type", "Severity_Label", "BCCC_F1_Mean", "BCCC_F1_Std", "CICIDS_F1_Mean", "CICDDoS19_BalAcc_Mean"]],
    ], ignore_index=True)
    export_booktabs(t10, "TABLE_10_ROBUSTNESS_UNCERTAINTY", "Original Post-Feature vs. Type-Aware Corruption and Missingness Robustness", "tab:robustness")

    # TABLE 11: Attack-family error analysis (CICIDS2017 all 14 families + CIC-DDoS2019 families)
    t11 = df_fam4[df_fam4["Model"].isin(["40Feat_Stacking (argmax)", "H2_CatBoost_G1 (th=0.50)"])][["Model", "Attack_Family", "Support", "TP", "Recall", "AUC_vs_Benign", "Median_Prob"]].copy()
    export_booktabs(t11, "TABLE_11_ATTACK_FAMILY_ERROR", "Per-Attack-Family Zero-Shot Error Analysis Across CICIDS2017 Intrusion Types", "tab:attack_family_error")

    # TABLE 12: Model-selection provenance comparison (Exploratory Historical vs Corrected Val-Only)
    hist_m = pd.read_csv("reports/PAPER_FINAL/metrics/MODEL_SELECTION_BENCHMARK.csv")
    t12 = pd.merge(
        hist_m[["Model_ID", "Harmonic_Mean_F1_Clean", "Wednesday_Untouched_F1", "Multi_Objective_Score"]].rename(columns={"Multi_Objective_Score": "Historical_TestExposed_Score"}),
        df_comp[["Model_ID", "Val_Harmonic_F1_Clean", "Val_Only_Selection_Score", "Selected_By_Val_Only"]],
        on="Model_ID",
        how="outer",
    )
    export_booktabs(t12, "TABLE_12_MODEL_SELECTION_PROVENANCE", "Model-Selection Provenance: Exploratory Test-Exposed Score vs. Strict Validation-Only Score", "tab:model_provenance")

    print("All 21 figures and 12 tables exported successfully.")


if __name__ == "__main__":
    main()
