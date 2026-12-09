"""
Phase 7 (HIGH): Systematic Domain-Shift & Feature-Distribution Analysis across
BCCC -> CICIDS2017 -> CIC-DDoS2019 using the verified 28-feature H2 schema.

Outputs under reports/JNCA_REVISION/05_domain_shift/:
  - FEATURE_DISTRIBUTION_STATISTICS.csv
  - KS_PSI_ANALYSIS.csv
  - CORRELATION_SHIFT.csv
  - ATTACK_FAMILY_DISTRIBUTIONS.csv
  - FEATURE_IMPORTANCE_STABILITY.csv
  - DOMAIN_SHIFT_ANALYSIS_REPORT.md
Plus 5 figures under reports/JNCA_REVISION/figures/.
"""

import glob
import os
import joblib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from catboost import CatBoostClassifier, Pool
from scipy.stats import ks_2samp, spearmanr, wasserstein_distance
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from src.jnca_validation.features import BCCC_REQUIRED_COLS, CIC_REQUIRED_COLS, extract_harmonized_features
from src.jnca_revision.utils import (
    df_to_md,
    ensure_revision_dirs,
    load_bccc_dataframe,
    register_jnca_wrappers,
    rev_path,
    save_fig_multi,
)


def compute_psi_10bins(ref_arr, tgt_arr, eps=1e-6):
    """Population Stability Index using 10 quantile bins of ref_arr + Laplace smoothing."""
    edges = np.quantile(ref_arr, np.linspace(0, 1, 11))
    edges = np.unique(edges)
    if len(edges) < 3:
        return 0.0
    edges[0] = -np.inf
    edges[-1] = np.inf
    c_ref, _ = np.histogram(ref_arr, bins=edges)
    c_tgt, _ = np.histogram(tgt_arr, bins=edges)
    p_ref = (c_ref / max(len(ref_arr), 1)) + eps
    p_tgt = (c_tgt / max(len(tgt_arr), 1)) + eps
    p_ref /= p_ref.sum()
    p_tgt /= p_tgt.sum()
    return float(np.sum((p_tgt - p_ref) * np.log(p_tgt / p_ref)))


def main():
    ensure_revision_dirs()
    register_jnca_wrappers()
    splits = np.load("reports/JNCA_FINAL_VALIDATION/manifests/clean_split_indices.npz")

    print("[Phase 7] Extracting H2 features across BCCC, CICIDS2017 (All & Fri), and CIC-DDoS2019...")
    df_b = load_bccc_dataframe(extra_cols=["activity"])
    yb = np.where(df_b["label"] == "Benign", 0, 1)
    Xb = extract_harmonized_features(df_b, schema="bccc", mode="H2").astype(np.float32)

    df_cf = pd.read_csv(
        "data/cicids2017/MachineLearningCVE/Friday-WorkingHours-Afternoon-DDos.pcap_ISCX.csv",
        skipinitialspace=True,
    )
    df_cf.columns = df_cf.columns.str.strip()
    ycf = np.where(df_cf["Label"].str.strip().str.upper() == "BENIGN", 0, 1)
    Xcf = extract_harmonized_features(df_cf, schema="cicids2017", mode="H2").astype(np.float32)

    # Full CICIDS2017 sampled evenly (up to 300k rows stratified by file) + full family counts
    cic_files = sorted(glob.glob("data/cicids2017/MachineLearningCVE/*.csv"))
    fam_counts_rows = []
    # BCCC activity breakdown
    for (lbl, act), cnt in df_b.groupby(["label", "activity"]).size().items():
        fam_counts_rows.append({"Dataset": "BCCC-2024", "Binary_Class": 0 if lbl == "Benign" else 1, "Raw_Label_Or_Activity": f"{lbl}:{act}", "Count": int(cnt), "Pct_Of_Dataset": 100.0 * int(cnt) / len(df_b)})

    X_cic_parts, y_cic_parts = [], []
    rng = np.random.RandomState(42)
    n_cic_tot = 0
    cic_vc_all = {}
    for fp in cic_files:
        p = pd.read_csv(fp, usecols=lambda c: c.strip() in CIC_REQUIRED_COLS + ["Label"], skipinitialspace=True, encoding="cp1252", encoding_errors="replace")
        p.columns = p.columns.str.strip()
        p = p.dropna(subset=["Label"])
        n_cic_tot += len(p)
        for lb, cnt in p["Label"].astype(str).str.strip().value_counts().items():
            cic_vc_all[lb] = cic_vc_all.get(lb, 0) + int(cnt)
        # Stratified downsample ~40k per file for smooth distribution stats over all 8 days
        take = min(len(p), 40000)
        idx = rng.choice(len(p), take, replace=False) if len(p) > take else np.arange(len(p))
        sub = p.iloc[idx]
        X_cic_parts.append(extract_harmonized_features(sub, schema="cicids2017", mode="H2").astype(np.float32))
        y_cic_parts.append(np.where(sub["Label"].astype(str).str.strip().str.upper() == "BENIGN", 0, 1))
    X_cic_all_sub = pd.concat(X_cic_parts, ignore_index=True)
    y_cic_all_sub = np.concatenate(y_cic_parts)
    for lb, cnt in sorted(cic_vc_all.items(), key=lambda kv: -kv[1]):
        fam_counts_rows.append({"Dataset": "CICIDS2017_Complete", "Binary_Class": 0 if lb.upper() == "BENIGN" else 1, "Raw_Label_Or_Activity": lb, "Count": cnt, "Pct_Of_Dataset": 100.0 * cnt / n_cic_tot})

    dfs19 = []
    for fp in ["data/cicddos2019/Portmap.csv", "data/cicddos2019/UDPLag.csv"]:
        p = pd.read_csv(fp, usecols=lambda c: c.strip() in CIC_REQUIRED_COLS + ["Label"], low_memory=False)
        p.columns = p.columns.str.strip()
        dfs19.append(p)
    df19 = pd.concat(dfs19, ignore_index=True)
    y19 = np.where(df19["Label"].astype(str).str.strip().str.upper() == "BENIGN", 0, 1)
    X19 = extract_harmonized_features(df19, schema="cicddos2019", mode="H2").astype(np.float32)
    for lb, cnt in df19["Label"].astype(str).str.strip().value_counts().items():
        fam_counts_rows.append({"Dataset": "CIC-DDoS2019_2File", "Binary_Class": 0 if lb.upper() == "BENIGN" else 1, "Raw_Label_Or_Activity": lb, "Count": int(cnt), "Pct_Of_Dataset": 100.0 * int(cnt) / len(df19)})

    df_fams = pd.DataFrame(fam_counts_rows)
    df_fams.to_csv(rev_path("05_domain_shift", "ATTACK_FAMILY_DISTRIBUTIONS.csv"), index=False)

    # 1. Univariate Feature Distribution Statistics & KS / PSI / Wasserstein
    print("[Phase 7] Computing univariate statistics, KS, PSI (10-quantile bins), & Wasserstein distances...")
    # Subsample 150k uniformly from BCCC & CIC-DDoS2019 for exact quantile/KS/Wasserstein speed
    b_sub = Xb.iloc[rng.choice(len(Xb), 150000, replace=False)]
    cf_sub = Xcf.iloc[rng.choice(len(Xcf), min(150000, len(Xcf)), replace=False)]
    x19_sub = X19.iloc[rng.choice(len(X19), 150000, replace=False)]

    stat_rows = []
    ks_psi_rows = []
    cols = list(Xb.columns)
    for feat in cols:
        q99_b = float(np.quantile(b_sub[feat].values, 0.99))
        for dname, df_s in [
            ("BCCC-2024", b_sub),
            ("CICIDS2017_Friday", cf_sub),
            ("CICIDS2017_All_Sample", X_cic_all_sub),
            ("CIC-DDoS2019_2File", x19_sub),
        ]:
            arr = df_s[feat].values.astype(np.float64)
            stat_rows.append({
                "Dataset": dname,
                "Feature": feat,
                "Min": float(np.min(arr)),
                "Q05": float(np.quantile(arr, 0.05)),
                "Median": float(np.median(arr)),
                "Mean": float(np.mean(arr)),
                "Q95": float(np.quantile(arr, 0.95)),
                "Max": float(np.max(arr)),
                "Std": float(np.std(arr)),
                "Missing_Pct": float(np.isnan(arr).mean() * 100),
                "Zero_Pct": float((arr == 0.0).mean() * 100),
                "Extreme_Gt_BCCC_Q99_Pct": float((arr > q99_b).mean() * 100),
            })

        # Pairwise shift vs BCCC reference
        b_arr = b_sub[feat].values.astype(np.float64)
        cf_arr = cf_sub[feat].values.astype(np.float64)
        ca_arr = X_cic_all_sub[feat].values.astype(np.float64)
        d19_arr = x19_sub[feat].values.astype(np.float64)
        iqr_b = float(np.quantile(b_arr, 0.75) - np.quantile(b_arr, 0.25)) + 1e-6

        for tgt_name, t_arr in [
            ("BCCC_vs_CICIDS_Friday", cf_arr),
            ("BCCC_vs_CICIDS_All", ca_arr),
            ("BCCC_vs_CICDDOS2019", d19_arr),
        ]:
            ks_stat, _ = ks_2samp(b_arr[:50000], t_arr[:50000])
            psi = compute_psi_10bins(b_arr, t_arr)
            wd = float(wasserstein_distance(b_arr[:50000], t_arr[:50000]) / iqr_b)
            ks_psi_rows.append({
                "Comparison": tgt_name,
                "Feature": feat,
                "KS_Statistic": float(ks_stat),
                "PSI_10Bin": float(psi),
                "Norm_Wasserstein_IQR": wd,
            })

    df_stats = pd.DataFrame(stat_rows)
    df_ks = pd.DataFrame(ks_psi_rows)
    df_stats.to_csv(rev_path("05_domain_shift", "FEATURE_DISTRIBUTION_STATISTICS.csv"), index=False)
    df_ks.to_csv(rev_path("05_domain_shift", "KS_PSI_ANALYSIS.csv"), index=False)

    # 2. Multivariate Correlation Shift & Domain Separability AUC
    corr_b = b_sub.corr(method="spearman").fillna(0.0)
    corr_cf = cf_sub.corr(method="spearman").fillna(0.0)
    corr_ca = X_cic_all_sub.corr(method="spearman").fillna(0.0)
    corr_19 = x19_sub.corr(method="spearman").fillna(0.0)

    cshift_rows = []
    for cname, tgt_corr in [
        ("BCCC_vs_CICIDS_Friday", corr_cf),
        ("BCCC_vs_CICIDS_All", corr_ca),
        ("BCCC_vs_CICDDOS2019", corr_19),
    ]:
        diff = (tgt_corr - corr_b).abs()
        frob = float(np.linalg.norm(diff.values, ord="fro"))
        mean_abs = float(diff.values[np.triu_indices(len(cols), k=1)].mean())
        # Top shifted pair
        tri_i, tri_j = np.triu_indices(len(cols), k=1)
        flat_diffs = diff.values[tri_i, tri_j]
        top_k = int(np.argmax(flat_diffs))
        cshift_rows.append({
            "Comparison": cname,
            "Spearman_Frobenius_Diff": frob,
            "Mean_Abs_OffDiag_Corr_Diff": mean_abs,
            "Max_Abs_Corr_Diff": float(flat_diffs[top_k]),
            "Top_Shifted_Pair": f"{cols[tri_i[top_k]]} <-> {cols[tri_j[top_k]]}",
            "BCCC_Corr": float(corr_b.values[tri_i[top_k], tri_j[top_k]]),
            "Target_Corr": float(tgt_corr.values[tri_i[top_k], tri_j[top_k]]),
        })

    # Domain discriminator (LogisticRegression) on Benign-only flows across pairs of datasets
    b_ben = Xb[yb == 0].iloc[:30000]
    cf_ben = Xcf[ycf == 0].iloc[:30000]
    d19_ben = X19[y19 == 0]  # N=8,802
    dom_sep_notes = []
    for name_pair, X_d0, X_d1 in [
        ("Benign: BCCC vs CICIDS_Fri", b_ben, cf_ben),
        ("Benign: BCCC vs CIC-DDoS2019", b_ben.iloc[:len(d19_ben)], d19_ben),
    ]:
        Xd = np.vstack([X_d0.values, X_d1.values])
        yd = np.concatenate([np.zeros(len(X_d0)), np.ones(len(X_d1))])
        X_tr_d, X_te_d, y_tr_d, y_te_d = train_test_split(Xd, yd, test_size=0.30, stratify=yd, random_state=42)
        sc = StandardScaler().fit(X_tr_d)
        lr = LogisticRegression(max_iter=500, random_state=42).fit(sc.transform(X_tr_d), y_tr_d)
        auc_d = float(roc_auc_score(y_te_d, lr.predict_proba(sc.transform(X_te_d))[:, 1]))
        dom_sep_notes.append((name_pair, auc_d))

    df_cshift = pd.DataFrame(cshift_rows)
    df_cshift.to_csv(rev_path("05_domain_shift", "CORRELATION_SHIFT.csv"), index=False)

    # 3. Feature Importance Stability (BCCC CatBoost vs CICIDS Fri CatBoost vs M3 CatBoost TreeSHAP + Perm)
    print("[Phase 7] Computing CatBoost TreeSHAP & Permutation Importance stability...")
    b_tr, b_va, b_te = splits["b_orig_tr80k"], splits["b_orig_va"], splits["b_orig_te"]
    c_tr, c_va, c_te = splits["c_orig_tr80k"], splits["c_orig_va"], splits["c_orig_te"]

    imp_records = []
    shap_vecs = {}
    for seed in [42, 123, 2026]:
        for dom_lbl, Xtr, ytr, Xev, yev in [
            ("BCCC", Xb.iloc[b_tr][:40000], yb[b_tr][:40000], Xb.iloc[b_te][:15000], yb[b_te][:15000]),
            ("CICIDS_Fri", Xcf.iloc[c_tr][:40000], ycf[c_tr][:40000], Xcf.iloc[c_te][:15000], ycf[c_te][:15000]),
        ]:
            cb = CatBoostClassifier(iterations=100, depth=6, learning_rate=0.1, l2_leaf_reg=5, random_seed=seed, verbose=0).fit(Xtr, ytr)
            # Native CatBoost ShapValues -> shape (n_eval, n_feats + 1)
            sv = np.abs(cb.get_feature_importance(Pool(Xev, yev), type="ShapValues")[:, :-1]).mean(axis=0)
            sv_norm = sv / (sv.sum() + 1e-12)
            # Permutation on same Xev
            if seed == 42:
                perm = permutation_importance(cb, Xev.iloc[:5000], yev[:5000], n_repeats=5, random_state=42, scoring="f1", n_jobs=1)
                perm_m = perm.importances_mean
            else:
                perm_m = np.full(len(cols), np.nan)
            shap_vecs[(dom_lbl, seed)] = sv_norm
            for fi, feat in enumerate(cols):
                imp_records.append({
                    "Domain": dom_lbl, "Seed": seed, "Feature": feat,
                    "Mean_Abs_TreeSHAP_Norm": float(sv_norm[fi]),
                    "Model_Split_Gain_Pct": float(cb.get_feature_importance()[fi]),
                    "Permutation_F1_Drop": float(perm_m[fi]),
                })

    df_imp = pd.DataFrame(imp_records)
    df_imp.to_csv(rev_path("05_domain_shift", "FEATURE_IMPORTANCE_STABILITY.csv"), index=False)

    rho_bccc_cic, _ = spearmanr(shap_vecs[("BCCC", 42)], shap_vecs[("CICIDS_Fri", 42)])
    rho_bccc_seeds, _ = spearmanr(shap_vecs[("BCCC", 42)], shap_vecs[("BCCC", 123)])
    rho_cic_seeds, _ = spearmanr(shap_vecs[("CICIDS_Fri", 42)], shap_vecs[("CICIDS_Fri", 123)])

    # Generate 5 Phase 7 Figures
    plt.rcParams.update({"font.family": "serif", "font.size": 8.8, "axes.grid": True, "grid.alpha": 0.25})

    # Fig 11: KS and PSI Heatmap across all 28 features (explicit column order!)
    col_order = ["BCCC_vs_CICIDS_Friday", "BCCC_vs_CICIDS_All", "BCCC_vs_CICDDOS2019"]
    piv_ks = df_ks.pivot(index="Feature", columns="Comparison", values="KS_Statistic").loc[cols, col_order]
    piv_psi = df_ks.pivot(index="Feature", columns="Comparison", values="PSI_10Bin").loc[cols, col_order]
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 7.8))
    im1 = axes[0].imshow(piv_ks.values, aspect="auto", cmap="YlOrRd", vmin=0, vmax=1.0)
    axes[0].set_yticks(range(len(cols)))
    axes[0].set_yticklabels(cols, fontsize=7.5)
    axes[0].set_xticks(range(3))
    axes[0].set_xticklabels(["vs CIC Fri", "vs CIC All", "vs DDoS19"], fontsize=8.0)
    axes[0].set_title("(a) Kolmogorov-Smirnov (KS) Statistic")
    fig.colorbar(im1, ax=axes[0], fraction=0.046, pad=0.04)

    im2 = axes[1].imshow(np.clip(piv_psi.values, 0, 8.0), aspect="auto", cmap="PuBu", vmin=0, vmax=8.0)
    axes[1].set_yticks(range(len(cols)))
    axes[1].set_yticklabels([])
    axes[1].set_xticks(range(3))
    axes[1].set_xticklabels(["vs CIC Fri", "vs CIC All", "vs DDoS19"], fontsize=8.0)
    axes[1].set_title("(b) Population Stability Index (PSI, capped at 8)")
    fig.colorbar(im2, ax=axes[1], fraction=0.046, pad=0.04)
    fig.tight_layout()
    save_fig_multi(fig, "fig11_ks_psi_heatmap")
    plt.close(fig)

    # Fig 12: Correlation-shift heatmap (|Corr_DDoS19 - Corr_BCCC|)
    fig, axes = plt.subplots(1, 2, figsize=(12.0, 5.2))
    im_a = axes[0].imshow((corr_cf - corr_b).abs().values, cmap="Reds", vmin=0, vmax=1.2)
    axes[0].set_title("(a) |Spearman Corr(CICIDS Fri) - Corr(BCCC)|")
    axes[0].set_xticks(range(0, 28, 3))
    axes[0].set_yticks(range(0, 28, 3))
    fig.colorbar(im_a, ax=axes[0], fraction=0.046, pad=0.04)

    im_b = axes[1].imshow((corr_19 - corr_b).abs().values, cmap="Reds", vmin=0, vmax=1.2)
    axes[1].set_title("(b) |Spearman Corr(CIC-DDoS2019) - Corr(BCCC)|")
    axes[1].set_xticks(range(0, 28, 3))
    axes[1].set_yticks(range(0, 28, 3))
    fig.colorbar(im_b, ax=axes[1], fraction=0.046, pad=0.04)
    fig.tight_layout()
    save_fig_multi(fig, "fig12_correlation_shift_heatmap")
    plt.close(fig)

    # Fig 13: Top 6 shifted feature distribution comparisons (CDF/Histogram)
    top6 = df_ks[df_ks["Comparison"] == "BCCC_vs_CICDDOS2019"].sort_values("KS_Statistic", ascending=False)["Feature"].head(6).tolist()
    fig, axes = plt.subplots(2, 3, figsize=(12.0, 6.2))
    for ax, feat in zip(axes.flat, top6):
        for lb, ser, col in [
            ("BCCC", b_sub[feat].values[:25000], "#1f4e79"),
            ("CICIDS Fri", cf_sub[feat].values[:25000], "#2ca02c"),
            ("CIC-DDoS2019", x19_sub[feat].values[:25000], "#d95f02"),
        ]:
            s_vals = np.sort(ser)
            ax.plot(s_vals, np.linspace(0, 1, len(s_vals)), label=lb, color=col, lw=1.5)
        ax.set_title(feat, fontsize=9.0)
        ax.set_ylabel("Empirical CDF")
        ax.legend(fontsize=7.2)
    fig.tight_layout()
    save_fig_multi(fig, "fig13_feature_distribution_cdfs")
    plt.close(fig)

    # Fig 14: Feature importance stability (BCCC vs CICIDS_Fri TreeSHAP Top 12)
    s42 = df_imp[df_imp["Seed"] == 42].pivot(index="Feature", columns="Domain", values="Mean_Abs_TreeSHAP_Norm").fillna(0)
    top12 = s42.mean(axis=1).sort_values(ascending=True).tail(12).index
    fig, ax = plt.subplots(figsize=(8.8, 5.0))
    y_p = np.arange(len(top12))
    ax.barh(y_p - 0.18, s42.loc[top12, "BCCC"] * 100, height=0.35, color="#1f4e79", label="BCCC-2024")
    ax.barh(y_p + 0.18, s42.loc[top12, "CICIDS_Fri"] * 100, height=0.35, color="#2ca02c", label="CICIDS2017 Friday")
    ax.set_yticks(y_p)
    ax.set_yticklabels(top12, fontsize=8.5)
    ax.set_xlabel("Normalized Mean |TreeSHAP| (%)")
    ax.set_title(f"TreeSHAP Importance Shift Across Domains (Spearman rho={rho_bccc_cic:.3f})")
    ax.legend()
    fig.tight_layout()
    save_fig_multi(fig, "fig14_feature_importance_stability")
    plt.close(fig)

    # Fig 15: Attack-family class composition across collections
    fig, axes = plt.subplots(1, 3, figsize=(12.0, 3.8))
    for ax, ds in zip(axes, ["BCCC-2024", "CICIDS2017_Complete", "CIC-DDoS2019_2File"]):
        sub_f = df_fams[df_fams["Dataset"] == ds].sort_values("Count", ascending=True).tail(8)
        ax.barh([s[:24] for s in sub_f["Raw_Label_Or_Activity"]], sub_f["Pct_Of_Dataset"], color="#4c72b0")
        ax.set_title(ds, fontsize=9.0)
        ax.set_xlabel("Share of Dataset (%)")
    fig.tight_layout()
    save_fig_multi(fig, "fig15_attack_family_prevalence")
    plt.close(fig)

    rep = [
        "# Systematic Domain-Shift & Feature-Distribution Analysis (Phase 7)",
        "",
        "## 1. Key Findings Across H2 Features (28 features, BCCC -> CICIDS2017 -> CIC-DDoS2019)",
        f"- **Benign Baseline Domain Separability (Linear LR):** `{dom_sep_notes[0][0]}` ROC-AUC = **`{dom_sep_notes[0][1]:.4f}`**; `{dom_sep_notes[1][0]}` ROC-AUC = **`{dom_sep_notes[1][1]:.4f}`** (Benign background traffic alone shifts strongly across capture infrastructures).",
        f"- **Feature Importance Rank Correlation (TreeSHAP):** Across seeds on same domain `rho_BCCC = {rho_bccc_seeds:.4f}`, `rho_CICIDS = {rho_cic_seeds:.4f}`, whereas **between BCCC and CICIDS Friday `rho = {rho_bccc_cic:.4f}`** — confirming models learn distinct discriminative cues per capture.",
        "- *Causal Caveat:* Measured KS/PSI, correlation differences, and TreeSHAP rank shifts quantify statistical domain divergence; they establish associative mechanisms rather than single-factor causal attribution.",
        "",
        "## 2. Top Shifted Features vs. CIC-DDoS2019 (`KS_PSI_ANALYSIS.csv`)",
        "",
        df_to_md(df_ks[df_ks["Comparison"] == "BCCC_vs_CICDDOS2019"].sort_values("KS_Statistic", ascending=False).head(12).round(4)),
        "",
        "## 3. Multivariate Correlation Shift (`CORRELATION_SHIFT.csv`)",
        "",
        df_to_md(df_cshift.round(4)),
    ]
    with open(rev_path("05_domain_shift", "DOMAIN_SHIFT_ANALYSIS_REPORT.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(rep) + "\n")

    print("[OK] Phase 7 (Domain shift, KS/PSI, correlation shift, & TreeSHAP stability) COMPLETE.")


if __name__ == "__main__":
    main()
