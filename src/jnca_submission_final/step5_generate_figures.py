"""
Stage 1 Priority 9 & Section 11/13:
Regenerates ALL clean publication figures for JNCA submission from verified outputs & raw prediction arrays.
Visual rules enforced:
  - White background, readable sans-serif typography, uniform font sizes
  - Okabe-Ito colorblind-safe palette + distinct markers/linestyles
  - NO embedded figure numbers and NO redundant internal titles
  - Exported in PDF (vector), SVG (vector), and PNG (300 DPI)
  - Copied to overleaf_ready/figures/ with descriptive jnca_*.pdf filenames + FIGURE_INDEX.md
"""

import json
import os
import shutil
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from sklearn.metrics import auc, average_precision_score, precision_recall_curve, roc_auc_score, roc_curve

from src.jnca_submission_final.common import ensure_dirs, out_path

plt.rcParams.update({
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "savefig.facecolor": "white",
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Arial"],
    "font.size": 9,
    "axes.labelsize": 9.5,
    "xtick.labelsize": 8.5,
    "ytick.labelsize": 8.5,
    "legend.fontsize": 8,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "grid.linestyle": "--",
})

PAL = {
    "blue": "#0072B2",
    "orange": "#D55E00",
    "green": "#009E73",
    "purple": "#CC79A7",
    "amber": "#E69F00",
    "sky": "#56B4E9",
    "indigo": "#332288",
    "gray": "#555555",
}


def save_fig(fig, stem):
    for ext, folder, kw in [
        ("pdf", "pdf", {}),
        ("svg", "svg", {}),
        ("png", "png", {"dpi": 300}),
    ]:
        fig.savefig(out_path("figures", folder, f"{stem}.{ext}"), bbox_inches="tight", pad_inches=0.05, **kw)
    plt.close(fig)


def fig01_threshold_comparison(df_frozen):
    fig, axes = plt.subplots(1, 2, figsize=(7.4, 3.2))
    pops = [
        ("BCCC_2024_TEST", "BCCC Test"),
        ("CICIDS2017_FRI_TEST", "CICIDS Fri Test"),
        ("CICDDOS2019_FULL", "CIC-DDoS2019 Full"),
        ("CICDDOS2019_DEDUP_FIRST", "CIC-DDoS2019 Dedup"),
    ]
    x = np.arange(len(pops))
    w = 0.34
    for ax_i, (metric, ylabel) in enumerate([("Attack_F1", "Attack F1 (%)"), ("FPR", "Benign FPR (%)")]):
        ax = axes[ax_i]
        v50 = [100.0 * df_frozen[(df_frozen["Dataset_ID"] == d) & (df_frozen["Threshold"] == 0.50)][metric].values[0] for d, _ in pops]
        v80 = [100.0 * df_frozen[(df_frozen["Dataset_ID"] == d) & (df_frozen["Threshold"] == 0.80)][metric].values[0] for d, _ in pops]
        b1 = ax.bar(x - w / 2, v50, width=w, color=PAL["sky"], edgecolor="black", linewidth=0.5, label=r"Default $\tau=0.50$")
        b2 = ax.bar(x + w / 2, v80, width=w, color=PAL["blue"], edgecolor="black", linewidth=0.5, label=r"Calibrated $\tau^*=0.80$")
        for bars in (b1, b2):
            for bar in bars:
                h = bar.get_height()
                ax.text(bar.get_x() + bar.get_width() / 2, h + (1.2 if ax_i == 0 else 0.08), f"{h:.2f}", ha="center", va="bottom", fontsize=7.2)
        ax.set_xticks(x)
        ax.set_xticklabels([lbl for _, lbl in pops], rotation=18, ha="right")
        ax.set_ylabel(ylabel)
        if ax_i == 0:
            ax.set_ylim(0, 114)
        else:
            ax.set_ylim(0, max(max(v50), max(v80)) * 1.28)
        ax.legend(frameon=False, loc="upper right")
    fig.tight_layout()
    save_fig(fig, "fig01_threshold_comparison")


def fig02_frozen_cm(df_frozen):
    sub = df_frozen[df_frozen["Threshold"] == 0.80]
    targets = [
        ("BCCC_2024_TEST", "BCCC Test ($N$=105,117)"),
        ("CICIDS2017_FRI_TEST", "CICIDS Fri ($N$=33,862)"),
        ("CICDDOS2019_FULL", "CIC-DDoS2019 ($N$=916,859)"),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(7.6, 2.7))
    for ax, (did, lbl) in zip(axes, targets):
        r = sub[sub["Dataset_ID"] == did].iloc[0]
        cm = np.array([[int(r["TN"]), int(r["FP"])], [int(r["FN"]), int(r["TP"])]], dtype=float)
        cm_pct = cm / cm.sum(axis=1, keepdims=True) * 100.0
        ax.imshow(cm_pct, cmap="Blues", vmin=0, vmax=100, aspect="auto")
        for i in range(2):
            for j in range(2):
                txt_col = "white" if cm_pct[i, j] > 55 else "black"
                ax.text(j, i, f"{int(cm[i, j]):,}\n({cm_pct[i, j]:.2f}%)", ha="center", va="center", color=txt_col, fontsize=7.5)
        ax.set_xticks([0, 1])
        ax.set_yticks([0, 1])
        ax.set_xticklabels(["Pred Benign", "Pred Attack"], fontsize=8)
        ax.set_yticklabels(["True Benign", "True Attack"], fontsize=8)
        ax.set_xlabel(lbl, fontsize=8.5, labelpad=6)
        ax.grid(False)
    fig.tight_layout()
    save_fig(fig, "fig02_frozen_threshold_confusion_matrices")


def fig03_stacking_split_comparison(df_stk):
    order = [
        ("PROTO_A_BCCC_RANDOM", "Default_0.50", "A: BCCC Random\n(0.50)"),
        ("PROTO_B1_BCCC_FEAT_DISJOINT_ALL", "Fixed_0.80_Diagnostic", "B1: Feat-Disjoint\n(0.80)"),
        ("PROTO_B2_BCCC_DEDUP_SENSITIVITY", "Fixed_0.80_Diagnostic", "B2: Pre-Dedup\n(0.80)"),
        ("PROTO_C1_BCCC_IPPAIR_GROUP", "Fixed_0.80_Diagnostic", "C1: IP-Pair Disjoint\n(0.80)"),
        ("PROTO_D_BCCC_DAY4_HOLDOUT", "Fixed_0.80_Diagnostic", "D: Day-4 Holdout\n(0.80)"),
        ("PROTO_E1_BCCC_CHRONO", "Fixed_0.80_Diagnostic", "E1: Chronological\n(0.80)"),
    ]
    labels, f1_vals, rec_vals, fpr_vals = [], [], [], []
    for pid, tmode, lbl in order:
        r = df_stk[(df_stk["Protocol_ID"] == pid) & (df_stk["Threshold_Mode"] == tmode)].iloc[0]
        labels.append(lbl)
        f1_vals.append(100.0 * r["Attack_F1"])
        rec_vals.append(100.0 * r["Recall"])
        fpr_vals.append(100.0 * r["FPR"])

    x = np.arange(len(labels))
    w = 0.27
    fig, ax = plt.subplots(figsize=(7.2, 3.2))
    b1 = ax.bar(x - w, f1_vals, width=w, color=PAL["blue"], edgecolor="black", linewidth=0.5, label="Attack F1 (%)")
    b2 = ax.bar(x, rec_vals, width=w, color=PAL["green"], edgecolor="black", linewidth=0.5, label="Recall (%)")
    b3 = ax.bar(x + w, fpr_vals, width=w, color=PAL["orange"], edgecolor="black", linewidth=0.5, label="Benign FPR (%)")
    for bars in (b1, b2, b3):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 1.0, f"{h:.1f}", ha="center", va="bottom", fontsize=6.8)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8)
    ax.set_ylabel("Percentage (%)")
    ax.set_ylim(0, 108)
    ax.legend(frameon=False, ncol=3, loc="upper right")
    fig.tight_layout()
    save_fig(fig, "fig03_stacking_split_comparison")


def fig04_catboost_vs_stacking(df_stk):
    df_cb = pd.read_csv("reports/JNCA_FINAL_VALIDATION/metrics/01_SPLIT_PROTOCOL_COMPARISON.csv")
    pairs = [
        ("A: Random", "A_Original_Random", "PROTO_A_BCCC_RANDOM", "Default_0.50"),
        ("B: Pre-Dedup", "B_PreSplit_Deduplicated", "PROTO_B2_BCCC_DEDUP_SENSITIVITY", "Default_0.50"),
        ("C1: IP-Pair", "C1_Group_Disjoint_IP_Pair", "PROTO_C1_BCCC_IPPAIR_GROUP", "Default_0.50"),
        ("D: Day-4", "D1_BCCC_Capture_Day4_Holdout", "PROTO_D_BCCC_DAY4_HOLDOUT", "Default_0.50"),
        ("E: Chrono", "D2_BCCC_Chronological_70_15_15", "PROTO_E1_BCCC_CHRONO", "Default_0.50"),
    ]
    cb_v = [100.0 * df_cb[(df_cb["Protocol_ID"] == cpid) & (df_cb["Dataset"] == "BCCC-cPacket-2024")]["Test_Attack_F1"].values[0] for _, cpid, _, _ in pairs]
    st_v50 = [100.0 * df_stk[(df_stk["Protocol_ID"] == spid) & (df_stk["Threshold_Mode"] == "Default_0.50")]["Attack_F1"].values[0] for _, _, spid, _ in pairs]
    st_v80 = [100.0 * df_stk[(df_stk["Protocol_ID"] == spid) & (df_stk["Threshold_Mode"].isin(["Fixed_0.80_Diagnostic", "Default_0.50"]))].iloc[0]["Attack_F1"] if spid == "PROTO_A_BCCC_RANDOM" else 100.0 * df_stk[(df_stk["Protocol_ID"] == spid) & (df_stk["Threshold_Mode"] == "Fixed_0.80_Diagnostic")]["Attack_F1"].values[0] for _, _, spid, _ in pairs]
    # Note: replace st_v80[0] cleanly
    st_v80[0] = 100.0 * df_stk[(df_stk["Protocol_ID"] == "PROTO_A_BCCC_RANDOM") & (df_stk["Threshold_Mode"] == "Fixed_0.80_Diagnostic")]["Attack_F1"].values[0]

    x = np.arange(len(pairs))
    w = 0.27
    fig, ax = plt.subplots(figsize=(6.8, 3.1))
    ax.bar(x - w, cb_v, width=w, color=PAL["sky"], edgecolor="black", linewidth=0.5, label=r"$\mathcal{H}_2$ CatBoost ($\tau=0.50$)")
    ax.bar(x, st_v50, width=w, color=PAL["green"], edgecolor="black", linewidth=0.5, label=r"M3 Stacking ($\tau=0.50$)")
    ax.bar(x + w, st_v80, width=w, color=PAL["blue"], edgecolor="black", linewidth=0.5, label=r"M3 Stacking ($\tau=0.80$)")
    for i in range(len(x)):
        ax.text(x[i] - w, cb_v[i] + 1.0, f"{cb_v[i]:.1f}", ha="center", va="bottom", fontsize=7)
        ax.text(x[i], st_v50[i] + 1.0, f"{st_v50[i]:.1f}", ha="center", va="bottom", fontsize=7)
        ax.text(x[i] + w, st_v80[i] + 1.0, f"{st_v80[i]:.1f}", ha="center", va="bottom", fontsize=7)
    ax.set_xticks(x)
    ax.set_xticklabels([p[0] for p in pairs])
    ax.set_ylabel("BCCC Attack F1 (%)")
    ax.set_ylim(0, 108)
    ax.legend(frameon=False, ncol=3, loc="upper right")
    fig.tight_layout()
    save_fig(fig, "fig04_catboost_vs_stacking_split_comparison")


def fig05_probability_distributions():
    e4 = np.load(os.path.join("reports", "JNCA_FINAL_VALIDATION", "predictions", "exp4_failure_samples.npz"))
    fr = np.load(out_path("audits", "predictions", "frozen_m3_stacking_predictions.npz"))
    fig, axes = plt.subplots(1, 2, figsize=(7.4, 3.2))

    # Left: 40-feat stacking BCCC source vs CICIDS2017 target attack score collapse
    ax = axes[0]
    data_left = [
        e4["p_bccc_stk"][e4["y_b_te"] == 0],
        e4["p_bccc_stk"][e4["y_b_te"] == 1],
        e4["p_stk_sample"][e4["y_cic_full_sample"] == 0],
        e4["p_stk_sample"][e4["y_cic_full_sample"] == 1],
    ]
    bp = ax.boxplot(data_left, positions=[1, 2, 3.3, 4.3], widths=0.55, showfliers=False, patch_artist=True)
    for patch, col in zip(bp["boxes"], [PAL["sky"], PAL["blue"], PAL["amber"], PAL["orange"]]):
        patch.set_facecolor(col)
        patch.set_alpha(0.85)
    for med in bp["medians"]:
        med.set_color("black")
        med.set_linewidth(1.5)
    ax.axhline(0.50, color="black", linestyle="--", linewidth=0.9, label=r"$\tau=0.50$")
    ax.set_xticks([1, 2, 3.3, 4.3])
    ax.set_xticklabels(["BCCC\nBenign", "BCCC\nAttack", "CICIDS17\nBenign", "CICIDS17\nAttack"], fontsize=8)
    ax.set_ylabel("40-Feat Stacking P(Attack)")
    ax.set_ylim(-0.02, 1.05)
    ax.legend(frameon=False, loc="upper right")

    # Right: Frozen M3_Stacking score distributions across 3 domains
    ax2 = axes[1]
    data_r = [
        fr["p_bccc_test"][fr["y_bccc_test"] == 1],
        fr["p_cicids_fri_test"][fr["y_cicids_fri_test"] == 1],
        fr["p_cicddos2019_full"][fr["y_cicddos2019_full"] == 0],
        fr["p_cicddos2019_full"][fr["y_cicddos2019_full"] == 1],
    ]
    bp2 = ax2.boxplot(data_r, positions=[1, 2, 3.3, 4.3], widths=0.55, showfliers=False, patch_artist=True)
    for patch, col in zip(bp2["boxes"], [PAL["blue"], PAL["green"], PAL["sky"], PAL["orange"]]):
        patch.set_facecolor(col)
        patch.set_alpha(0.85)
    for med in bp2["medians"]:
        med.set_color("black")
        med.set_linewidth(1.5)
    ax2.axhline(0.80, color="red", linestyle="-.", linewidth=0.9, label=r"$\tau^*=0.80$")
    ax2.axhline(0.50, color="black", linestyle="--", linewidth=0.9, label=r"$\tau=0.50$")
    ax2.set_xticks([1, 2, 3.3, 4.3])
    ax2.set_xticklabels(["BCCC\nAttack", "CICIDS17\nDDoS", "DDoS19\nBenign", "DDoS19\nAttack"], fontsize=8)
    ax2.set_ylabel("Frozen M3 Stacking P(Attack)")
    ax2.set_ylim(-0.02, 1.05)
    ax2.legend(frameon=False, loc="center left")

    fig.tight_layout()
    save_fig(fig, "fig05_probability_distributions")


def fig06_external_roc_pr():
    fr = np.load(out_path("audits", "predictions", "frozen_m3_stacking_predictions.npz"))
    exp3 = np.load(os.path.join("reports", "JNCA_FINAL_VALIDATION", "predictions", "exp3_cicddos2019_preds.npz"))
    y = fr["y_cicddos2019_full"]
    p_fin = fr["p_cicddos2019_full"]
    dedup = fr["cicddos2019_dedup_first_mask"]
    p_g1 = exp3["p_g1"]

    fig, axes = plt.subplots(1, 2, figsize=(7.4, 3.2))
    curves = [
        ("M3_Stacking Full", y, p_fin, PAL["blue"], "-"),
        ("M3_Stacking Dedup", y[dedup], p_fin[dedup], PAL["green"], "--"),
        ("G1 BCCC-Only Full", y, p_g1, PAL["orange"], "-."),
    ]
    for lbl, yt, pt, col, ls in curves:
        fpr, tpr, _ = roc_curve(yt, pt)
        step = max(1, len(fpr) // 1500)
        roc_v = roc_auc_score(yt, pt)
        axes[0].plot(fpr[::step], tpr[::step], color=col, linestyle=ls, linewidth=1.6, label=f"{lbl} (AUC={roc_v:.3f})")

        prec, rec, _ = precision_recall_curve(yt, pt)
        step_p = max(1, len(rec) // 1500)
        ap_v = average_precision_score(yt, pt)
        axes[1].plot(rec[::step_p], prec[::step_p], color=col, linestyle=ls, linewidth=1.6, label=f"{lbl} (AP={ap_v:.3f})")

    axes[0].plot([0, 1], [0, 1], color="gray", linestyle=":", linewidth=1.0)
    axes[0].set_xlabel("False Positive Rate")
    axes[0].set_ylabel("True Positive Rate")
    axes[0].legend(frameon=False, loc="lower right", fontsize=7.5)

    axes[1].set_xlabel("Recall")
    axes[1].set_ylabel("Precision")
    axes[1].set_ylim(0.0, 1.04)
    axes[1].legend(frameon=False, loc="lower left", fontsize=7.5)

    fig.tight_layout()
    save_fig(fig, "fig06_external_roc_pr")


def fig07_deduplication_sensitivity():
    df_d = pd.read_csv(out_path("metrics", "07_DEDUPLICATION_SENSITIVITY.csv"))
    sub = df_d[df_d["Threshold"] == 0.80]
    policies = [
        ("FULL_RAW_POPULATION", "Raw Full\n(N=916,859)"),
        ("DEDUP_KEEP_FIRST", "Dedup First\n(N=127,629)"),
        ("DEDUP_KEEP_LAST", "Dedup Last\n(N=127,629)"),
        ("DEDUP_EXCL_CONFLICTING", "Excl. Conflict\n(N=127,544)"),
    ]
    x = np.arange(len(policies))
    w = 0.27
    rocs = [100.0 * sub[sub["Population_Policy"] == p]["ROC_AUC"].values[0] for p, _ in policies]
    recs = [100.0 * sub[sub["Population_Policy"] == p]["Recall"].values[0] for p, _ in policies]
    bal = [100.0 * sub[sub["Population_Policy"] == p]["Balanced_Accuracy"].values[0] for p, _ in policies]

    fig, ax = plt.subplots(figsize=(6.8, 3.0))
    b1 = ax.bar(x - w, rocs, width=w, color=PAL["blue"], edgecolor="black", linewidth=0.5, label="ROC-AUC x 100")
    b2 = ax.bar(x, bal, width=w, color=PAL["green"], edgecolor="black", linewidth=0.5, label="Balanced Acc (%)")
    b3 = ax.bar(x + w, recs, width=w, color=PAL["orange"], edgecolor="black", linewidth=0.5, label=r"Recall @ $\tau^*=0.80$ (%)")
    for bars in (b1, b2, b3):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 1.2, f"{h:.1f}", ha="center", va="bottom", fontsize=7)
    ax.set_xticks(x)
    ax.set_xticklabels([l for _, l in policies], fontsize=8)
    ax.set_ylabel("Percentage / Scaled AUC (%)")
    ax.set_ylim(0, 110)
    ax.legend(frameon=False, ncol=3, loc="upper left")
    fig.tight_layout()
    save_fig(fig, "fig07_deduplication_sensitivity")


def fig08_to_11_robustness(df_080, df_orig50):
    # fig08: Gaussian noise (tau=0.80 vs tau=0.50 on BCCC & CICIDS)
    fig, ax = plt.subplots(figsize=(5.4, 3.1))
    g80 = df_080[df_080["Perturbation_Type"] == "Gaussian_Noise"].sort_values("Severity_Value")
    g50 = df_orig50[df_orig50["Perturbation_Type"] == "Gaussian_Noise"].sort_values("Severity_Value")
    ax.plot(g80["Severity_Value"], 100 * g80["BCCC_F1_Mean"], "-o", color=PAL["blue"], label=r"BCCC ($\tau^*=0.80$)")
    ax.plot(g50["Severity_Value"], 100 * g50["BCCC_F1_Mean"], "--s", color=PAL["sky"], label=r"BCCC ($\tau=0.50$)")
    ax.plot(g80["Severity_Value"], 100 * g80["CICIDS_F1_Mean"], "-^", color=PAL["green"], label=r"CICIDS Fri ($\tau^*=0.80$)")
    ax.plot(g80["Severity_Value"], 100 * g80["CICDDoS19_BalAcc_Mean"], "-.D", color=PAL["orange"], label=r"CIC-DDoS2019 BalAcc ($\tau^*=0.80$)")
    ax.set_xlabel(r"Additive Post-Feature Noise Severity ($\sigma$ in Train Std)")
    ax.set_ylabel("Score (%)")
    ax.set_ylim(0, 105)
    ax.legend(frameon=False, fontsize=7.5, loc="lower left")
    fig.tight_layout()
    save_fig(fig, "fig08_gaussian_robustness")

    # fig09: Gaussian vs Type-Aware Physical Perturbation at tau*=0.80 (satisfies Essential #13 too!)
    fig, ax = plt.subplots(figsize=(5.6, 3.1))
    ta80 = df_080[df_080["Perturbation_Type"] == "TypeAware_Noise"].sort_values("Severity_Value")
    ax.plot(ta80["Severity_Value"], 100 * ta80["BCCC_F1_Mean"], "-o", color=PAL["blue"], linewidth=1.8, label=r"Type-Aware Primitive Jitter: BCCC F1 ($\tau^*=0.80$)")
    ax.plot(g80["Severity_Value"], 100 * g80["BCCC_F1_Mean"], "--s", color=PAL["orange"], linewidth=1.6, label=r"Post-Feature Gaussian: BCCC F1 ($\tau^*=0.80$)")
    ax.plot(ta80["Severity_Value"], 100 * ta80["CICIDS_F1_Mean"], "-^", color=PAL["green"], linewidth=1.6, label=r"Type-Aware: CICIDS Fri F1 ($\tau^*=0.80$)")
    ax.plot(g80["Severity_Value"], 100 * g80["CICIDS_F1_Mean"], ":D", color=PAL["amber"], linewidth=1.6, label=r"Post-Feature Gaussian: CICIDS Fri F1 ($\tau^*=0.80$)")
    ax.set_xlabel(r"Operator Severity Parameter ($\sigma$ — note distinct operators)")
    ax.set_ylabel("Attack F1 (%)")
    ax.set_ylim(0, 105)
    ax.legend(frameon=False, fontsize=7.2, loc="lower left")
    fig.tight_layout()
    save_fig(fig, "fig09_type_aware_robustness")

    # fig10: MCAR vs Semantic Group Missingness at tau*=0.80
    fig, ax = plt.subplots(figsize=(5.4, 3.1))
    m_ind = df_080[df_080["Perturbation_Type"] == "Missing_Features"].sort_values("Severity_Value")
    m_grp = df_080[df_080["Perturbation_Type"] == "Group_Missingness"].sort_values("Severity_Value")
    ax.plot(100 * m_ind["Severity_Value"], 100 * m_ind["BCCC_F1_Mean"], "-o", color=PAL["blue"], label="BCCC MCAR Individual")
    ax.plot(100 * m_grp["Severity_Value"], 100 * m_grp["BCCC_F1_Mean"], "--s", color=PAL["orange"], label="BCCC Semantic Group Drop")
    ax.plot(100 * m_ind["Severity_Value"], 100 * m_ind["CICIDS_F1_Mean"], "-^", color=PAL["green"], label="CICIDS Fri MCAR")
    ax.plot(100 * m_grp["Severity_Value"], 100 * m_grp["CICIDS_F1_Mean"], "-.D", color=PAL["purple"], label="CICIDS Fri Group Drop")
    ax.set_xlabel("Missingness Rate (%)")
    ax.set_ylabel(r"Attack F1 at $\tau^*=0.80$ (%)")
    ax.set_ylim(50, 103)
    ax.legend(frameon=False, fontsize=7.5, loc="lower left")
    fig.tight_layout()
    save_fig(fig, "fig10_missingness_robustness")

    # fig11: Outliers 0..20% (+5*std)
    df_out = pd.read_csv(out_path("metrics", "09_OUTLIER_RESULTS.csv"))
    o80 = df_out[df_out["Threshold"] == 0.80].sort_values("Severity_Value")
    o50 = df_out[df_out["Threshold"] == 0.50].sort_values("Severity_Value")
    fig, ax = plt.subplots(figsize=(5.4, 3.1))
    ax.plot(100 * o80["Severity_Value"], 100 * o80["BCCC_F1_Mean"], "-o", color=PAL["blue"], label=r"BCCC ($\tau^*=0.80$)")
    ax.plot(100 * o50["Severity_Value"], 100 * o50["BCCC_F1_Mean"], "--s", color=PAL["sky"], label=r"BCCC ($\tau=0.50$)")
    ax.plot(100 * o80["Severity_Value"], 100 * o80["CICIDS_F1_Mean"], "-^", color=PAL["green"], label=r"CICIDS Fri ($\tau^*=0.80$)")
    ax.plot(100 * o80["Severity_Value"], 100 * o80["CICDDoS19_BalAcc_Mean"], "-.D", color=PAL["orange"], label=r"CIC-DDoS2019 BalAcc ($\tau^*=0.80$)")
    ax.set_xlabel(r"Corrupted Row Fraction ($+5\sigma_{\mathrm{train}}$ Outliers, %)")
    ax.set_ylabel("Score (%)")
    ax.set_ylim(45, 104)
    ax.legend(frameon=False, fontsize=7.5, loc="lower left")
    fig.tight_layout()
    save_fig(fig, "fig11_outlier_robustness")


def fig12_bootstrap_uncertainty():
    df_ci = pd.read_csv(out_path("metrics", "09_CONFIDENCE_INTERVALS.csv"))
    sub = df_ci[df_ci["Threshold"].isin([0.50, 0.80])].copy()
    labels = [
        "BCCC IID (0.50)",
        "BCCC IP-Pair Cluster (0.50)",
        "BCCC IID (0.80)",
        "BCCC IP-Pair Cluster (0.80)",
        "CICIDS Fri IID (0.80)",
        "CIC-DDoS2019 IID (0.80)",
        "CIC-DDoS2019 Cluster (0.80)",
    ]
    sel = [
        sub[(sub["Domain_And_Method"] == "BCCC_Test_IID") & (sub["Threshold"] == 0.50)].iloc[0],
        sub[(sub["Domain_And_Method"] == "BCCC_Test_IPPair_Cluster") & (sub["Threshold"] == 0.50)].iloc[0],
        sub[(sub["Domain_And_Method"] == "BCCC_Test_IID") & (sub["Threshold"] == 0.80)].iloc[0],
        sub[(sub["Domain_And_Method"] == "BCCC_Test_IPPair_Cluster") & (sub["Threshold"] == 0.80)].iloc[0],
        sub[(sub["Domain_And_Method"] == "CICIDS_Friday_Test_IID") & (sub["Threshold"] == 0.80)].iloc[0],
        sub[(sub["Domain_And_Method"] == "CICDDoS2019_Sample_IID") & (sub["Threshold"] == 0.80)].iloc[0],
        sub[(sub["Domain_And_Method"] == "CICDDoS2019_Sample_IPPair_Cluster") & (sub["Threshold"] == 0.80)].iloc[0],
    ]
    fig, ax = plt.subplots(figsize=(6.8, 3.2))
    y = np.arange(len(sel))[::-1]
    for yi, r, lbl in zip(y, sel, labels):
        m = 100.0 * r["F1_Mean"]
        lo = 100.0 * r["F1_CI95_Low"]
        hi = 100.0 * r["F1_CI95_High"]
        col = PAL["orange"] if "Cluster" in lbl else PAL["blue"]
        ax.errorbar(m, yi, xerr=[[m - lo], [hi - m]], fmt="o", color=col, ecolor=col, elinewidth=2.0, capsize=4, markersize=5)
        ax.text(min(hi + 1.5, 99.5), yi, f"{m:.2f} [{lo:.2f}, {hi:.2f}]", va="center", ha="left" if hi < 80 else "right", fontsize=7.2)
    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=8)
    ax.set_xlabel("Attack F1 95% Bootstrap Confidence Interval (%)")
    ax.set_xlim(-2, 108)
    fig.tight_layout()
    save_fig(fig, "fig12_bootstrap_uncertainty")


def fig13_architecture():
    fig, ax = plt.subplots(figsize=(8.6, 3.8))
    ax.axis("off")
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 48)

    def box(x, y, w, h, text, fc="#EEF5FB", ec=PAL["blue"], lw=1.2, fs=7.5):
        p = patches.FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.4", facecolor=fc, edgecolor=ec, linewidth=lw)
        ax.add_patch(p)
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs)

    def arrow(x1, y1, x2, y2):
        ax.annotate("", xy=(x2, y2), xytext=(x1, y1), arrowprops=dict(arrowstyle="->", color="#333333", lw=1.1))

    # Development inputs
    box(1, 32, 18, 13, "BCCC-2024\n(Dev Pool)\nNTLFlowLyzer", fc="#E8F4FA")
    box(1, 15, 18, 13, "CICIDS2017 Fri\n(Dev Pool)\nCICFlowMeter", fc="#E8F4FA")
    box(1, 1, 18, 10, "CIC-DDoS2019 (03-11)\nExternal Test ONLY\n(Never in Train)", fc="#FDF0E8", ec=PAL["orange"])

    # Harmonization
    box(23, 22, 17, 15, "Semantic Mode H2\n28 Harmonized Feats\n(sec, >=1e-4 floor,\nlog1p, header clip>=0)", fc="#F2FBF7", ec=PAL["green"])
    arrow(19.4, 38.5, 22.6, 31)
    arrow(19.4, 21.5, 22.6, 28)
    arrow(19.4, 6, 61.6, 6)

    # Single-source vs Mixed
    box(44, 34, 15, 11, "Single-Source\nG1 (BCCC) / G2 (CIC)\n& Split Audits A-F", fc="#F5F5FA", ec=PAL["indigo"])
    box(44, 16, 15, 14, "Mixed-Domain M3\n(20k x 4 Balanced)\nRF+XGB+Cat -> LR", fc="#EEF5FB", ec=PAL["blue"])
    arrow(40.4, 32, 43.6, 39)
    arrow(40.4, 26, 43.6, 23)

    # Validation-Only Selection
    box(62, 16, 16, 14, "Validation-Only\nSelection S_val\n& tau* = 0.80\n(Freeze SHA-256)", fc="#F2FBF7", ec=PAL["green"])
    arrow(59.4, 23, 61.6, 23)

    # Outputs / Evaluations
    box(82, 34, 17, 11, "Represented Test\n(BCCC + CICIDS Fri)\n& Type-Aware Stress", fc="#EEF5FB")
    box(82, 17, 17, 12, "Split-Disjoint Audit\nFeat / IP-Pair /\nDay-4 / Chrono", fc="#F5F5FA", ec=PAL["indigo"])
    box(62, 1, 37, 10, "Strict Zero-Shot External Inference on CIC-DDoS2019 (916,859 Flows)\nPlus Failure Diagnosis (40-Feat 0.27% Recall, PSI Shift, Cluster CIs)", fc="#FDF0E8", ec=PAL["orange"])

    arrow(78.4, 26, 81.6, 39)
    arrow(59.4, 39, 81.6, 39)
    arrow(59.4, 37, 81.6, 24)
    arrow(70, 15.6, 70, 11.4)

    fig.tight_layout()
    save_fig(fig, "fig13_evaluation_architecture")


def fig14_protocol_taxonomy(df_stk):
    fig, ax = plt.subplots(figsize=(7.6, 3.0))
    ax.axis("off")
    rows = [
        ["Protocol ID", "Independence Guarantee", "Internal OOF", "Status"],
        ["A: Random 70/15/15", "None (70.7% feat, 98% IP overlap)", "StratifiedKFold", "Executed (Ref)"],
        ["B1/B2: Feature-Disjoint", "0% H2 feature-vector overlap", "GroupKFold (hash)", "Executed"],
        ["C1: BCCC IP-Pair", "0% BCCC undirected IP-pair overlap", "GroupKFold (IP pair)", "Executed"],
        ["C2: CICIDS IP-Pair", "100% DDoS on 1 IP pair", "Infeasible", "NOT EXECUTED"],
        ["C3: Mixed (BCCC Grp)", "BCCC disjoint / Global non-disjoint", "GroupKFold (BCCC)", "Executed (Qualified)"],
        ["D: BCCC Day-4 Holdout", "Unseen Dec-19 capture day", "GroupKFold (Days 1-3)", "Executed"],
        ["E1/E2: Chronological", "Strict Train <= Val <= Test time", "Forward-Time Expanding", "Executed"],
        ["F: Joint Feat + IP-Pair", "Giant component absorbs 92.8% flows", "Degenerate classes", "NOT EXECUTED"],
    ]
    tbl = ax.table(cellText=rows[1:], colLabels=rows[0], loc="center", cellLoc="left")
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(7.6)
    tbl.scale(1.0, 1.35)
    for (r, c), cell in tbl.get_celld().items():
        if r == 0:
            cell.set_facecolor(PAL["blue"])
            cell.set_text_props(color="white", weight="bold")
        elif "NOT EXECUTED" in rows[r][3]:
            cell.set_facecolor("#FDECEC")
        elif r % 2 == 0:
            cell.set_facecolor("#F7F9FB")
    fig.tight_layout()
    save_fig(fig, "fig14_evaluation_protocol_taxonomy")


def fig15_historical_baselines():
    # Uses exact reports/model_comparison.csv + verified 40-feat cross-dataset reproduction
    df_3c = pd.read_csv("reports/model_comparison.csv")
    df_re = pd.read_csv(out_path("metrics", "07_RECOMPUTED_CONFUSION_COUNTS.csv"))
    s40 = df_re[df_re["Model_Variant"] == "40Feat_Stacking_MappedArgmax"].iloc[0]

    names = list(df_3c["Model"]) + ["40-Feat Stack\n(CICIDS2017 Zero-Shot)"]
    accs = [100 * v for v in df_3c["Accuracy"]] + [100 * s40["Accuracy"]]
    f1s = [100 * v for v in df_3c["Macro F1"]] + [100 * s40["Attack_F1"]]
    recs = [100 * v for v in df_3c["Recall"]] + [100 * s40["Recall"]]

    x = np.arange(len(names))
    w = 0.27
    fig, ax = plt.subplots(figsize=(7.0, 3.1))
    b1 = ax.bar(x - w, accs, width=w, color=PAL["sky"], edgecolor="black", linewidth=0.5, label="Accuracy (%)")
    b2 = ax.bar(x, f1s, width=w, color=PAL["blue"], edgecolor="black", linewidth=0.5, label="Macro F1 (3-Class) / Attack F1 (%)")
    b3 = ax.bar(x + w, recs, width=w, color=PAL["orange"], edgecolor="black", linewidth=0.5, label="Recall (%)")
    for bars in (b1, b2, b3):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 1.0, f"{h:.1f}", ha="center", va="bottom", fontsize=7)
    ax.set_xticks(x)
    ax.set_xticklabels(names, fontsize=7.8, rotation=10, ha="right")
    ax.set_ylabel("Percentage (%)")
    ax.set_ylim(0, 108)
    ax.legend(frameon=False, ncol=3, loc="upper right", fontsize=7.5)
    fig.tight_layout()
    save_fig(fig, "fig15_historical_baseline_comparison")


def fig16_zero_shot_failure():
    df_r = pd.read_csv(out_path("metrics", "07_RECOMPUTED_CONFUSION_COUNTS.csv"))
    sub = df_r[df_r["Audit_Target"] == "CICIDS2017_Full_8CSVs_40Feat"]
    picks = [
        ("40Feat_Stacking_MappedArgmax", "Stacking\n(Argmax)"),
        ("40Feat_RF_Embedded_BinaryTh50", "RF Emb.\n(>=0.50)"),
        ("40Feat_RF_Standalone_BinaryTh50", "RF Std.\n(>=0.50)"),
        ("40Feat_XGB_Embedded_BinaryTh50", "XGB Emb.\n(>=0.50)"),
        ("40Feat_XGB_Standalone_BinaryTh50", "XGB Std.\n(>=0.50)"),
        ("40Feat_CatBoost_Embedded_BinaryTh50", "Cat Emb.\n(>=0.50)"),
        ("40Feat_CatBoost_Standalone_BinaryTh50", "Cat Std.\n(>=0.50)"),
    ]
    lbls, rec_v, fpr_v, auc_v = [], [], [], []
    for key, lbl in picks:
        r = sub[sub["Model_Variant"] == key].iloc[0]
        lbls.append(lbl)
        rec_v.append(100.0 * r["Recall"])
        fpr_v.append(100.0 * r["FPR"])
        auc_v.append(100.0 * r["ROC_AUC"])

    x = np.arange(len(lbls))
    w = 0.27
    fig, ax = plt.subplots(figsize=(7.4, 3.1))
    b1 = ax.bar(x - w, rec_v, width=w, color=PAL["orange"], edgecolor="black", linewidth=0.5, label="All-Intrusion Recall (%)")
    b2 = ax.bar(x, fpr_v, width=w, color=PAL["sky"], edgecolor="black", linewidth=0.5, label="Benign FPR (%)")
    b3 = ax.bar(x + w, auc_v, width=w, color=PAL["blue"], edgecolor="black", linewidth=0.5, label="ROC-AUC x 100")
    for bars in (b1, b2, b3):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 1.0, f"{h:.2f}", ha="center", va="bottom", fontsize=6.6)
    ax.set_xticks(x)
    ax.set_xticklabels(lbls, fontsize=7.8)
    ax.set_ylabel("Percentage / Scaled AUC (%)")
    ax.set_ylim(0, max(auc_v) * 1.22)
    ax.legend(frameon=False, ncol=3, loc="upper left", fontsize=7.5)
    fig.tight_layout()
    save_fig(fig, "fig16_zero_shot_failure")


def fig17_feature_shift():
    df_sh = pd.read_csv("reports/JNCA_FINAL_VALIDATION/metrics/04_FEATURE_SHIFT.csv")
    top = df_sh.sort_values("PSI", ascending=False).head(12).iloc[::-1]
    y = np.arange(len(top))
    cols = [PAL["orange"] if s == "40_Raw_Common" else PAL["blue"] for s in top["Schema"]]
    fig, ax = plt.subplots(figsize=(6.4, 3.5))
    bars = ax.barh(y, top["PSI"], color=cols, edgecolor="black", linewidth=0.5)
    for bar, (_, r) in zip(bars, top.iterrows()):
        ax.text(bar.get_width() + 0.12, bar.get_y() + bar.get_height() / 2, f"{r['PSI']:.2f}", va="center", fontsize=7.5)
    ax.axvline(0.25, color="black", linestyle="--", linewidth=0.9, label="Severe Shift Threshold (PSI=0.25)")
    ax.set_yticks(y)
    ax.set_yticklabels([f"{r['Feature']} ({'40' if '40' in r['Schema'] else 'H2'})" for _, r in top.iterrows()], fontsize=7.8)
    ax.set_xlabel("Population Stability Index (PSI: BCCC vs CICIDS2017)")
    ax.set_xlim(0, top["PSI"].max() * 1.15)
    ax.legend(frameon=False, loc="lower right", fontsize=7.5)
    fig.tight_layout()
    save_fig(fig, "fig17_feature_distribution_shift")


def fig18_mixed_domain_m0_m4():
    df_c = pd.read_csv(out_path("metrics", "03_VALIDATION_SCORE_RECOMPUTATION.csv"))
    df_exp2 = pd.read_csv("reports/JNCA_FINAL_VALIDATION/metrics/02_MODEL_COMPARISON.csv")
    merged = df_c.merge(df_exp2[["Model_ID", "BCCC_Test_F1_th50", "CICIDS_Test_F1_th50"]], on="Model_ID")
    merged = merged.sort_values("S_val_With_Live_Latency", ascending=True)
    y = np.arange(len(merged))
    h = 0.27
    fig, ax = plt.subplots(figsize=(6.8, 3.4))
    ax.barh(y + h, 100 * merged["Val_Harmonic_F1_Clean_Recomputed"], height=h, color=PAL["blue"], edgecolor="black", linewidth=0.4, label="Clean Val Harmonic F1 (%)")
    ax.barh(y, 100 * merged["Val_Harmonic_F1_Corrupt_Recomputed"], height=h, color=PAL["orange"], edgecolor="black", linewidth=0.4, label=r"Corrupt Val Harmonic F1 ($\sigma=0.05$, %)")
    ax.barh(y - h, 100 * merged["S_val_With_Live_Latency"], height=h, color=PAL["green"], edgecolor="black", linewidth=0.4, label=r"Composite $S_{\mathrm{val}}$ ($\times 100$)")
    for yi, (_, r) in zip(y, merged.iterrows()):
        ax.text(100 * r["S_val_With_Live_Latency"] + 0.8, yi - h, f"{100*r['S_val_With_Live_Latency']:.1f}", va="center", fontsize=6.8)
    ax.set_yticks(y)
    ax.set_yticklabels(merged["Model_ID"], fontsize=8)
    ax.set_xlabel("Validation Performance / Selection Score (%)")
    ax.set_xlim(0, 109)
    ax.legend(frameon=False, loc="lower right", fontsize=7.3)
    fig.tight_layout()
    save_fig(fig, "fig18_mixed_domain_m0_m4")


def fig19_external_families():
    fr = np.load(out_path("audits", "predictions", "frozen_m3_stacking_predictions.npz"))
    exp3 = np.load(os.path.join("reports", "JNCA_FINAL_VALIDATION", "predictions", "exp3_cicddos2019_preds.npz"))
    labels = exp3["labels"]
    y = fr["y_cicddos2019_full"]
    p = fr["p_cicddos2019_full"]
    fams = ["Portmap", "Syn", "UDP", "UDPLag"]
    ben_m = y == 0
    recs_50, recs_80, aucs = [], [], []
    for fam in fams:
        fm = labels == fam
        recs_50.append(100.0 * (p[fm] >= 0.50).mean())
        recs_80.append(100.0 * (p[fm] >= 0.80).mean())
        comb = ben_m | fm
        aucs.append(100.0 * roc_auc_score(y[comb], p[comb]))

    x = np.arange(len(fams))
    w = 0.27
    fig, ax = plt.subplots(figsize=(6.2, 3.0))
    b1 = ax.bar(x - w, aucs, width=w, color=PAL["blue"], edgecolor="black", linewidth=0.5, label="ROC-AUC vs Benign x 100")
    b2 = ax.bar(x, recs_50, width=w, color=PAL["sky"], edgecolor="black", linewidth=0.5, label=r"Recall @ $\tau=0.50$ (%)")
    b3 = ax.bar(x + w, recs_80, width=w, color=PAL["orange"], edgecolor="black", linewidth=0.5, label=r"Recall @ $\tau^*=0.80$ (%)")
    for bars in (b1, b2, b3):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 1.0, f"{h:.2f}", ha="center", va="bottom", fontsize=7)
    ax.set_xticks(x)
    ax.set_xticklabels(fams)
    ax.set_ylabel("Percentage / Scaled AUC (%)")
    ax.set_ylim(0, 105)
    ax.legend(frameon=False, ncol=3, loc="upper left", fontsize=7.3)
    fig.tight_layout()
    save_fig(fig, "fig19_external_attack_families")


def fig20_ablation():
    df_a = pd.read_csv("reports/JNCA_FINAL_VALIDATION/metrics/05_CONTROLLED_ABLATION.csv")
    x = np.arange(len(df_a))
    fig, axes = plt.subplots(1, 2, figsize=(7.4, 3.0))
    axes[0].errorbar(x, 100 * df_a["BCCC_F1_Mean"], yerr=100 * df_a["BCCC_F1_Std"], fmt="-o", color=PAL["blue"], capsize=3, label="BCCC Test F1 (%)")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(df_a["Ablation_ID"])
    axes[0].set_xlabel("Ablation Configuration (Fixed CatBoost, 3 Seeds)")
    axes[0].set_ylabel("BCCC Attack F1 (%)")
    axes[0].set_ylim(68, 96)

    axes[1].errorbar(x, 100 * df_a["CICIDS_ROC_AUC_Mean"], yerr=100 * df_a["CICIDS_ROC_AUC_Std"], fmt="-s", color=PAL["orange"], capsize=3, label="CICIDS2017 Fri ROC-AUC x 100")
    axes[1].errorbar(x, 100 * df_a["CICDDoS19_ROC_AUC_Mean"], yerr=100 * df_a["CICDDoS19_ROC_AUC_Std"], fmt="-^", color=PAL["green"], capsize=3, label="CIC-DDoS2019 ROC-AUC x 100")
    axes[1].axhline(50.0, color="gray", linestyle="--", linewidth=0.9, label="Chance (AUC=0.50)")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(df_a["Ablation_ID"])
    axes[1].set_xlabel("Ablation Configuration")
    axes[1].set_ylabel("Zero-Shot ROC-AUC x 100")
    axes[1].set_ylim(0, 78)
    axes[1].legend(frameon=False, fontsize=7.2, loc="upper left")
    fig.tight_layout()
    save_fig(fig, "fig20_controlled_ablation")


def fig21_prevalence_precision(df_frozen):
    pis = np.linspace(0.01, 0.40, 100)
    fig, ax = plt.subplots(figsize=(5.4, 3.1))
    for did, lbl, col, ls in [
        ("BCCC_2024_TEST", r"BCCC ($\tau=0.50$)", PAL["sky"], "--"),
        ("BCCC_2024_TEST", r"BCCC ($\tau^*=0.80$)", PAL["blue"], "-"),
        ("CICIDS2017_FRI_TEST", r"CICIDS Fri ($\tau^*=0.80$)", PAL["green"], "-."),
        ("CICDDOS2019_FULL", r"CIC-DDoS2019 ($\tau^*=0.80$)", PAL["orange"], ":"),
    ]:
        th = 0.50 if "0.50" in lbl else 0.80
        r = df_frozen[(df_frozen["Dataset_ID"] == did) & (df_frozen["Threshold"] == th)].iloc[0]
        tpr, fpr = r["Recall"], r["FPR"]
        prec = 100.0 * (pis * tpr) / np.clip(pis * tpr + (1.0 - pis) * fpr, 1e-12, None)
        ax.plot(100 * pis, prec, color=col, linestyle=ls, linewidth=1.7, label=lbl)
    ax.set_xlabel("Operational Attack Prevalence (%)")
    ax.set_ylabel("Projected Precision (%)")
    ax.set_ylim(0, 104)
    ax.legend(frameon=False, fontsize=7.5, loc="lower right")
    fig.tight_layout()
    save_fig(fig, "fig21_prevalence_vs_precision")


def copy_overleaf_and_index():
    mapping = [
        ("fig13_evaluation_architecture.pdf", "jnca_architecture.pdf", "Consolidated three-dataset evaluation and verification pipeline showing strict isolation of CIC-DDoS2019.", "STAGE1_ARCH", "manifests/02_FINAL_MODEL_CONFIG.json", "step5_generate_figures.py", "N/A", "Architecture", "Methodology"),
        ("fig14_evaluation_protocol_taxonomy.pdf", "jnca_protocol_taxonomy.pdf", "Taxonomy of split protocols A through F summarizing group/temporal independence guarantees and structural infeasibilities.", "STAGE1_PROTO", "metrics/02_STACKING_SPLIT_VALIDATION.csv", "step5_generate_figures.py", "N/A", "Protocols A-F", "Experimental Setup"),
        ("fig15_historical_baseline_comparison.pdf", "jnca_historical_baselines.pdf", "Historical 3-class BCCC models vs. 40-feature stacking zero-shot collapse on full CICIDS2017.", "EXP_HIST_01_02", "metrics/07_RECOMPUTED_CONFUSION_COUNTS.csv", "step5_generate_figures.py", "argmax", "40-Feat & 3-Class", "Related / Baseline Analysis"),
        ("fig01_threshold_comparison.pdf", "jnca_threshold_comparison.pdf", "Frozen M3 Stacking performance across represented and unseen benchmarks at tau=0.50 vs validation-calibrated tau*=0.80.", "STAGE1_FROZEN", "metrics/01_FROZEN_THRESHOLD_RESULTS.csv", "step5_generate_figures.py", "0.50 & 0.80", "M3_Stacking", "Results"),
        ("fig02_frozen_threshold_confusion_matrices.pdf", "jnca_external_confusion_matrix.pdf", "Confusion matrices for frozen M3 Stacking at tau*=0.80 across BCCC Test, CICIDS2017 Friday Test, and external CIC-DDoS2019.", "STAGE1_FROZEN", "metrics/01_FROZEN_THRESHOLD_RESULTS.csv", "step5_generate_figures.py", "0.80", "M3_Stacking", "Results"),
        ("fig03_stacking_split_comparison.pdf", "jnca_split_comparison.pdf", "M3 Stacking sensitivity across random, feature-disjoint, IP-pair group-disjoint, unseen Day-4, and chronological splits.", "STAGE1_STACK_SPLITS", "metrics/02_STACKING_SPLIT_VALIDATION.csv", "step5_generate_figures.py", "0.50 & 0.80", "EXP_STACK_*", "Split Audit Results"),
        ("fig04_catboost_vs_stacking_split_comparison.pdf", "jnca_catboost_vs_stacking_splits.pdf", "Direct comparison of H2 CatBoost and M3 Stacking under identical stricter validation protocols.", "STAGE1_STACK_SPLITS", "metrics/02_STACKING_SPLIT_VALIDATION.csv", "step5_generate_figures.py", "0.50 & 0.80", "CatBoost & M3_Stacking", "Split Audit Results"),
        ("fig16_zero_shot_failure.pdf", "jnca_zero_shot_failure.pdf", "Zero-shot failure decomposition comparing 40-feature stacking, embedded base learners, and standalone base models on full CICIDS2017.", "EXP_HIST_02", "metrics/07_RECOMPUTED_CONFUSION_COUNTS.csv", "step5_generate_figures.py", "argmax & 0.50", "40-Feat Models", "Failure Analysis"),
        ("fig05_probability_distributions.pdf", "jnca_probability_distributions.pdf", "Predicted attack probability compression on CICIDS2017 (40-feat) and CIC-DDoS2019 (frozen M3 Stacking).", "STAGE1_PROB_AUDIT", "audits/predictions/frozen_m3_stacking_predictions.npz", "step5_generate_figures.py", "continuous", "40-Feat & M3_Stacking", "Failure Analysis"),
        ("fig17_feature_distribution_shift.pdf", "jnca_feature_shift.pdf", "Top Population Stability Index (PSI) shifts between BCCC-2024 and CICIDS2017 across 40 raw and 28 H2 features.", "EXP4_SHIFT", "reports/JNCA_FINAL_VALIDATION/metrics/04_FEATURE_SHIFT.csv", "step5_generate_figures.py", "N/A", "N/A", "Failure Analysis"),
        ("fig18_mixed_domain_m0_m4.pdf", "jnca_mixed_domain_results.pdf", "Validation-only multi-objective ranking across clean validation, corrupted validation (sigma=0.05), and composite S_val.", "STAGE1_VAL_SEL", "metrics/03_VALIDATION_SCORE_RECOMPUTATION.csv", "step5_generate_figures.py", "0.50", "7 Candidates", "Model Selection"),
        ("fig06_external_roc_pr.pdf", "jnca_external_roc_pr.pdf", "ROC and Precision-Recall curves on independent CIC-DDoS2019 across full and deduplicated populations.", "STAGE1_FROZEN", "audits/predictions/frozen_m3_stacking_predictions.npz", "step5_generate_figures.py", "continuous", "M3_Stacking & G1", "External Evaluation"),
        ("fig07_deduplication_sensitivity.pdf", "jnca_deduplication_sensitivity.pdf", "Sensitivity of CIC-DDoS2019 metrics to raw multiplicity vs pre-deduplication and conflict-exclusion policies at tau*=0.80.", "STAGE1_DEDUP", "metrics/07_DEDUPLICATION_SENSITIVITY.csv", "step5_generate_figures.py", "0.80", "M3_Stacking", "External Evaluation"),
        ("fig19_external_attack_families.pdf", "jnca_external_attack_families.pdf", "Per-family zero-shot ROC-AUC vs Recall collapse on unseen Portmap, Syn, UDP, and UDPLag families.", "EXP3_FAMILIES", "audits/predictions/frozen_m3_stacking_predictions.npz", "step5_generate_figures.py", "0.50 & 0.80", "M3_Stacking", "External Evaluation"),
        ("fig20_controlled_ablation.pdf", "jnca_feature_ablation.pdf", "Controlled one-factor ablation A0-A6 with fixed CatBoost hyperparameters across 3 seeds.", "EXP5_ABLATION", "reports/JNCA_FINAL_VALIDATION/metrics/05_CONTROLLED_ABLATION.csv", "step5_generate_figures.py", "0.50", "CatBoost (A0-A6)", "Ablation Study"),
        ("fig08_gaussian_robustness.pdf", "jnca_gaussian_robustness.pdf", "Degradation under post-feature additive Gaussian noise at tau*=0.80 and tau=0.50.", "STAGE1_ROBUST", "metrics/09_ROBUSTNESS_THRESHOLD_080.csv", "step5_generate_figures.py", "0.50 & 0.80", "M3_Stacking", "Robustness"),
        ("fig09_type_aware_robustness.pdf", "jnca_robustness.pdf", "Comparison of post-feature Gaussian noise vs physically consistent type-aware primitive jitter at tau*=0.80.", "STAGE1_ROBUST", "metrics/09_ROBUSTNESS_THRESHOLD_080.csv", "step5_generate_figures.py", "0.80", "M3_Stacking", "Robustness"),
        ("fig10_missingness_robustness.pdf", "jnca_missingness_robustness.pdf", "MCAR individual feature masking vs semantic subsystem group masking at tau*=0.80.", "STAGE1_ROBUST", "metrics/09_ROBUSTNESS_THRESHOLD_080.csv", "step5_generate_figures.py", "0.80", "M3_Stacking", "Robustness"),
        ("fig11_outlier_robustness.pdf", "jnca_outlier_robustness.pdf", "Row-level +5*sigma_train outlier contamination from 0% to 20% at tau*=0.80 and tau=0.50.", "STAGE1_ROBUST", "metrics/09_OUTLIER_RESULTS.csv", "step5_generate_figures.py", "0.50 & 0.80", "M3_Stacking", "Robustness"),
        ("fig21_prevalence_vs_precision.pdf", "jnca_prevalence_precision.pdf", "Projected operational precision across 1%-40% attack prevalence illustrating base-rate effects.", "STAGE1_FROZEN", "metrics/01_FROZEN_THRESHOLD_RESULTS.csv", "step5_generate_figures.py", "0.50 & 0.80", "M3_Stacking", "Robustness / Discussion"),
        ("fig12_bootstrap_uncertainty.pdf", "jnca_bootstrap_ci.pdf", "Record-level IID vs undirected IP-pair cluster 95% bootstrap confidence intervals.", "STAGE1_BOOT", "metrics/09_CONFIDENCE_INTERVALS.csv", "step5_generate_figures.py", "0.50 & 0.80", "M3_Stacking", "Statistical Uncertainty"),
    ]
    md = [
        "# Overleaf Publication Figure Index",
        "",
        "| Local Figure | Overleaf Filename | Experiment ID | Threshold | Source Metric / Cache | Recommended Section | Caption |",
        "|---|---|---|---|---|---|---|",
    ]
    for src_f, ov_f, cap, eid, src_m, scr, th, mod, sec in mapping:
        shutil.copy2(out_path("figures", "pdf", src_f), out_path("overleaf_ready", "figures", ov_f))
        md.append(f"| `{src_f}` | `{ov_f}` | `{eid}` | `{th}` | `{src_m}` | {sec} | {cap} |")
    with open(out_path("overleaf_ready", "FIGURE_INDEX.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(md) + "\n")


def main():
    ensure_dirs()
    print("=" * 76)
    print("STEP 5: REGENERATING CLEAN VECTOR & 300-DPI PUBLICATION FIGURES")
    print("=" * 76)

    df_frozen = pd.read_csv(out_path("metrics", "01_FROZEN_THRESHOLD_RESULTS.csv"))
    df_stk = pd.read_csv(out_path("metrics", "02_STACKING_SPLIT_VALIDATION.csv"))
    df_080 = pd.read_csv(out_path("metrics", "09_ROBUSTNESS_THRESHOLD_080.csv"))
    df_orig50 = pd.read_csv("reports/JNCA_FINAL_VALIDATION/metrics/06_ROBUSTNESS_ORIGINAL.csv")

    fig01_threshold_comparison(df_frozen)
    fig02_frozen_cm(df_frozen)
    fig03_stacking_split_comparison(df_stk)
    fig04_catboost_vs_stacking(df_stk)
    fig05_probability_distributions()
    fig06_external_roc_pr()
    fig07_deduplication_sensitivity()
    fig08_to_11_robustness(df_080, df_orig50)
    fig12_bootstrap_uncertainty()
    fig13_architecture()
    fig14_protocol_taxonomy(df_stk)
    fig15_historical_baselines()
    fig16_zero_shot_failure()
    fig17_feature_shift()
    fig18_mixed_domain_m0_m4()
    fig19_external_families()
    fig20_ablation()
    fig21_prevalence_precision(df_frozen)
    copy_overleaf_and_index()

    print("All 21 Stage 1 publication figures generated across PDF/SVG/PNG and Overleaf package.")


if __name__ == "__main__":
    main()
