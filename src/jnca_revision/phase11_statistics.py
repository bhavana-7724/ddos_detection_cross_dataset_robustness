"""
Phase 11 (Issue 8 — HIGH): Statistical Uncertainty Qualification, Cluster Structure Audit,
1,000-Replicate Row & Undirected Host-Pair Cluster Bootstrap, Effective Sample Size Qualification,
and Paired Model Comparisons on Identical Test Records.

Outputs under reports/JNCA_REVISION/09_statistics/:
  - CLUSTER_STRUCTURE.csv
  - BOOTSTRAP_CONFIGURATIONS.json
  - UNCERTAINTY_INTERVALS.csv
  - PAIRED_MODEL_COMPARISONS.csv
  - EFFECTIVE_SAMPLE_SIZE_ANALYSIS.md
  - STATISTICAL_VALIDATION_REPORT.md
Plus figures in reports/JNCA_REVISION/figures/.
"""

import json
import os
import zipfile
import joblib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from catboost import CatBoostClassifier
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier

from src.jnca_validation.features import BCCC_REQUIRED_COLS, extract_harmonized_features
from src.jnca_revision.utils import (
    compute_all_binary_metrics,
    df_to_md,
    ensure_revision_dirs,
    load_bccc_dataframe,
    make_canonical_host_pair,
    register_jnca_wrappers,
    rev_path,
    save_fig_multi,
)


def fast_f1_rec_fpr(y_t, y_p):
    tp = int(((y_t == 1) & (y_p == 1)).sum())
    fp = int(((y_t == 0) & (y_p == 1)).sum())
    fn = int(((y_t == 1) & (y_p == 0)).sum())
    tn = int(((y_t == 0) & (y_p == 0)).sum())
    f1 = (2 * tp / (2 * tp + fp + fn)) if (2 * tp + fp + fn) > 0 else np.nan
    rec = (tp / (tp + fn)) if (tp + fn) > 0 else np.nan
    fpr = (fp / (fp + tn)) if (fp + tn) > 0 else np.nan
    return f1, rec, fpr


def cluster_bootstrap_vectorized(y_t, y_p, clusters, n_boot=1000, seed=42):
    """
    Uniform cluster bootstrap resampling complete host-pair clusters with replacement.
    Pre-aggregates per-cluster (tp, fp, fn, tn) counts so 1,000+ replicates run in <1 second!
    """
    df_c = pd.DataFrame({
        "c": clusters,
        "tp": ((y_t == 1) & (y_p == 1)).astype(np.int64),
        "fp": ((y_t == 0) & (y_p == 1)).astype(np.int64),
        "fn": ((y_t == 1) & (y_p == 0)).astype(np.int64),
        "tn": ((y_t == 0) & (y_p == 0)).astype(np.int64),
    })
    agg = df_c.groupby("c", sort=False).sum()
    tp_v = agg["tp"].values
    fp_v = agg["fp"].values
    fn_v = agg["fn"].values
    tn_v = agg["tn"].values
    G = len(agg)

    rng = np.random.RandomState(seed)
    f1s, recs, fprs = [], [], []
    zero_pos_reps = 0
    for _ in range(n_boot):
        draw = rng.randint(0, G, size=G)
        tp = int(tp_v[draw].sum())
        fp = int(fp_v[draw].sum())
        fn = int(fn_v[draw].sum())
        tn = int(tn_v[draw].sum())
        if (tp + fn) == 0:
            zero_pos_reps += 1
            continue
        f1 = (2 * tp / (2 * tp + fp + fn)) if (2 * tp + fp + fn) > 0 else 0.0
        rec = tp / (tp + fn)
        fpr = (fp / (fp + tn)) if (fp + tn) > 0 else np.nan
        f1s.append(f1)
        recs.append(rec)
        fprs.append(fpr)
    return np.array(f1s), np.array(recs), np.array(fprs), zero_pos_reps, G


def row_bootstrap_vectorized(y_t, y_p, n_boot=1000, seed=42):
    """Exact multinomial row-wise i.i.d. bootstrap in vectorized numpy."""
    rng = np.random.RandomState(seed)
    n = len(y_t)
    # 4 outcome categories: 0=TN, 1=FP, 2=FN, 3=TP
    cat = (2 * y_t + y_p).astype(int)
    probs = np.bincount(cat, minlength=4) / n
    draws = rng.multinomial(n, probs, size=n_boot)
    tn, fp, fn, tp = draws[:, 0], draws[:, 1], draws[:, 2], draws[:, 3]
    f1 = 2 * tp / np.clip(2 * tp + fp + fn, 1, None)
    rec = tp / np.clip(tp + fn, 1, None)
    fpr = fp / np.clip(fp + tn, 1, None)
    return f1, rec, fpr


def main():
    ensure_revision_dirs()
    register_jnca_wrappers()
    splits = np.load("reports/JNCA_FINAL_VALIDATION/manifests/clean_split_indices.npz")
    frozen_m3 = joblib.load("reports/JNCA_FINAL_VALIDATION/models/jnca_val_selected_model.pkl")
    frozen_m3.base_clfs[0].n_jobs = 1
    frozen_m3.base_clfs[1].n_jobs = 1

    print("[Phase 11] Loading BCCC & CICIDS Friday Test populations with host pairs & timestamps...")
    df_b = load_bccc_dataframe(extra_cols=["src_ip", "dst_ip", "timestamp"])
    yb = np.where(df_b["label"] == "Benign", 0, 1)
    b_te = splits["b_orig_te"]
    b_tr = splits["b_orig_tr80k"]
    c_tr = splits["c_orig_tr80k"]
    c_te = splits["c_orig_te"]

    df_b_te = df_b.iloc[b_te].reset_index(drop=True)
    yb_te = yb[b_te]
    Xb_te = extract_harmonized_features(df_b_te, schema="bccc", mode="H2").astype(np.float32)
    b_pairs_te = make_canonical_host_pair(df_b_te["src_ip"], df_b_te["dst_ip"]).values
    b_ts_te = pd.to_datetime(df_b_te["timestamp"], errors="coerce")

    z = zipfile.ZipFile("GeneratedLabelledFlows.zip")
    df_cf = pd.read_csv(
        z.open("TrafficLabelling /Friday-WorkingHours-Afternoon-DDos.pcap_ISCX.csv"),
        encoding="latin1",
        low_memory=False,
    )
    df_cf.columns = df_cf.columns.str.strip()
    df_cf = df_cf.dropna(subset=["Label"]).reset_index(drop=True)
    ycf = np.where(df_cf["Label"].str.strip().str.upper() == "BENIGN", 0, 1)
    df_c_te = df_cf.iloc[c_te].reset_index(drop=True)
    yc_te = ycf[c_te]
    Xc_te = extract_harmonized_features(df_c_te, schema="cicids2017", mode="H2").astype(np.float32)
    c_pairs_te = make_canonical_host_pair(df_c_te["Source IP"], df_c_te["Destination IP"]).values
    c_ts_te = pd.to_datetime(df_c_te["Timestamp"], dayfirst=True, errors="coerce")

    # 1. Cluster Audit across BCCC Full, BCCC Test, CICIDS Fri Full, CICIDS Fri Test
    cl_rows = []
    cluster_sizes_store = {}
    for dname, prs, yy in [
        ("BCCC_2024_Full", make_canonical_host_pair(df_b["src_ip"], df_b["dst_ip"]).values, yb),
        ("BCCC_2024_Test", b_pairs_te, yb_te),
        ("CICIDS_Fri_Full", make_canonical_host_pair(df_cf["Source IP"], df_cf["Destination IP"]).values, ycf),
        ("CICIDS_Fri_Test", c_pairs_te, yc_te),
    ]:
        g = pd.DataFrame({"p": prs, "y": yy}).groupby("p").agg(sz=("y", "size"), pos=("y", "sum"))
        sz_v = g["sz"].values
        cluster_sizes_store[dname] = sz_v
        shares = sz_v / len(yy)
        hhi = float(np.sum(shares ** 2))  # Herfindahl-Hirschman concentration index
        ess_kish = float(1.0 / hhi) if hhi > 0 else np.nan  # Kish cluster-size weight approximation only!
        cl_rows.append({
            "Domain": dname,
            "Records": len(yy),
            "Positives": int(yy.sum()),
            "Distinct_Host_Pairs": len(g),
            "Attack_Bearing_Pairs": int((g["pos"] > 0).sum()),
            "Benign_Bearing_Pairs": int(((g["sz"] - g["pos"]) > 0).sum()),
            "Median_Cluster_Size": float(np.median(sz_v)),
            "P95_Cluster_Size": float(np.quantile(sz_v, 0.95)),
            "Max_Cluster_Size": int(np.max(sz_v)),
            "Largest_Cluster_Flow_Pct": 100.0 * float(np.max(sz_v)) / len(yy),
            "Top5_Clusters_Flow_Pct": 100.0 * float(np.sort(sz_v)[-5:].sum()) / len(yy),
            "Size_CV": float(np.std(sz_v) / max(np.mean(sz_v), 1e-12)),
            "HHI_Concentration": hhi,
            "Cluster_Size_Equiv_Count_1_Over_HHI": ess_kish,
        })
    df_cl = pd.DataFrame(cl_rows)
    df_cl.to_csv(rev_path("09_statistics", "CLUSTER_STRUCTURE.csv"), index=False)

    # 2. Run 1,000-Replicate Bootstrap Uncertainty Intervals (th=0.50 and th=0.80)
    pb_te = frozen_m3.predict_proba(Xb_te)[:, 1]
    pc_te = frozen_m3.predict_proba(Xc_te)[:, 1]

    # Sequential 5-minute capture blocks on BCCC Test
    b_blk_5m = b_ts_te.dt.floor("5min").astype(str).values
    c_blk_2m = c_ts_te.dt.floor("2min").astype(str).values

    n_boot = 1000
    ui_rows = []
    for dom, yt, pt, pairs, blks in [
        ("BCCC_Test", yb_te, pb_te, b_pairs_te, b_blk_5m),
        ("CICIDS_Fri_Test", yc_te, pc_te, c_pairs_te, c_blk_2m),
    ]:
        for th in [0.50, 0.80]:
            yp = (pt >= th).astype(int)
            f1_pt, rec_pt, fpr_pt = fast_f1_rec_fpr(yt, yp)

            # Row bootstrap
            rf1, rrec, rfpr = row_bootstrap_vectorized(yt, yp, n_boot=n_boot, seed=42)
            ui_rows.append(_ui_row(dom, "Row_IID_Bootstrap", th, n_boot, 0, len(yt), f1_pt, rf1, rrec, rfpr, "Assumes i.i.d. flows (violated by recurrence & bursts)"))

            # Host-pair cluster bootstrap
            cf1, crec, cfpr, zpos, n_grp = cluster_bootstrap_vectorized(yt, yp, pairs, n_boot=n_boot, seed=42)
            note_hp = (
                "DEGENERATE on CICIDS_Fri (100% positives in 1 host pair; zero-positive draws dropped)"
                if dom == "CICIDS_Fri_Test"
                else "Descriptive cluster sensitivity (unequal cluster sizes; clusters may still share day/session dependence)"
            )
            ui_rows.append(_ui_row(dom, "HostPair_Cluster_Bootstrap", th, n_boot, zpos, n_grp, f1_pt, cf1, crec, cfpr, note_hp))

            # Time-window block bootstrap
            bf1, brec, bfpr, zpos_t, n_blk = cluster_bootstrap_vectorized(yt, yp, blks, n_boot=n_boot, seed=42)
            ui_rows.append(_ui_row(dom, "TimeWindow_Block_Bootstrap", th, n_boot, zpos_t, n_blk, f1_pt, bf1, brec, bfpr, "Temporal window block resampling (adjacent windows still autocorrelated)"))

    df_ui = pd.DataFrame(ui_rows)
    df_ui.to_csv(rev_path("09_statistics", "UNCERTAINTY_INTERVALS.csv"), index=False)

    # 3. Paired Model Comparison (M3_Stacking vs M3_CatBoost, M3_XGBoost, M3_RandomForest on identical BCCC_Test)
    Xb_tr_raw = extract_harmonized_features(df_b.iloc[b_tr], schema="bccc", mode="H2").astype(np.float32)
    Xc_tr_raw = extract_harmonized_features(df_cf.iloc[c_tr], schema="cicids2017", mode="H2").astype(np.float32)
    rng_m3 = np.random.RandomState(42)
    X_m3 = pd.concat([
        Xb_tr_raw.iloc[rng_m3.choice(np.where(yb[b_tr] == 0)[0], 20000, replace=False)],
        Xb_tr_raw.iloc[rng_m3.choice(np.where(yb[b_tr] == 1)[0], 20000, replace=False)],
        Xc_tr_raw.iloc[rng_m3.choice(np.where(ycf[c_tr] == 0)[0], 20000, replace=False)],
        Xc_tr_raw.iloc[rng_m3.choice(np.where(ycf[c_tr] == 1)[0], 20000, replace=False)],
    ], axis=0).reset_index(drop=True)
    y_m3 = np.concatenate([np.zeros(20000), np.ones(20000), np.zeros(20000), np.ones(20000)]).astype(int)

    xgb_m3 = XGBClassifier(n_estimators=100, max_depth=6, learning_rate=0.1, subsample=0.8, colsample_bytree=0.8, random_state=42, n_jobs=4, eval_metric="logloss").fit(X_m3, y_m3)
    xgb_m3.n_jobs = 1
    rf_m3 = RandomForestClassifier(n_estimators=100, max_depth=15, min_samples_split=10, random_state=42, n_jobs=4).fit(X_m3, y_m3)
    rf_m3.n_jobs = 1
    base_comps = [
        ("M3_CatBoost", CatBoostClassifier(iterations=100, depth=6, learning_rate=0.1, l2_leaf_reg=5, random_seed=42, verbose=0).fit(X_m3, y_m3)),
        ("M3_XGBoost", xgb_m3),
        ("M3_RandomForest", rf_m3),
    ]

    # Paired cluster-bootstrap delta F1 between M3_Stacking and each base model on BCCC_Test (th=0.50)
    yp_stk = (pb_te >= 0.50).astype(int)
    paired_rows = []
    for mname, mod in base_comps:
        p_alt = mod.predict_proba(Xb_te)[:, 1]
        yp_alt = (p_alt >= 0.50).astype(int)

        # Aggregate counts per host pair simultaneously for paired draws
        df_p = pd.DataFrame({
            "c": b_pairs_te,
            "tpA": ((yb_te == 1) & (yp_stk == 1)).astype(np.int64),
            "fpA": ((yb_te == 0) & (yp_stk == 1)).astype(np.int64),
            "fnA": ((yb_te == 1) & (yp_stk == 0)).astype(np.int64),
            "tpB": ((yb_te == 1) & (yp_alt == 1)).astype(np.int64),
            "fpB": ((yb_te == 0) & (yp_alt == 1)).astype(np.int64),
            "fnB": ((yb_te == 1) & (yp_alt == 0)).astype(np.int64),
        }).groupby("c", sort=False).sum()
        v = df_p.values
        G = len(v)
        rng_p = np.random.RandomState(42)
        deltas_cl = []
        for _ in range(1000):
            d = rng_p.randint(0, G, size=G)
            s = v[d].sum(axis=0)
            if (s[0] + s[2]) == 0:
                continue
            fA = 2 * s[0] / max(2 * s[0] + s[1] + s[2], 1)
            fB = 2 * s[3] / max(2 * s[3] + s[4] + s[5], 1)
            deltas_cl.append(fA - fB)
        deltas_cl = np.array(deltas_cl)
        f1_stk_pt, _, _ = fast_f1_rec_fpr(yb_te, yp_stk)
        f1_alt_pt, _, _ = fast_f1_rec_fpr(yb_te, yp_alt)
        n10 = int(((yp_stk == yb_te) & (yp_alt != yb_te)).sum())
        n01 = int(((yp_stk != yb_te) & (yp_alt == yb_te)).sum())
        paired_rows.append({
            "Comparison": f"M3_Stacking vs {mname} (BCCC_Test, tau=0.50)",
            "F1_Stacking": f1_stk_pt,
            "F1_Baseline": f1_alt_pt,
            "Point_Diff_F1": f1_stk_pt - f1_alt_pt,
            "Cluster_Paired_Diff_CI95_Lo": float(np.quantile(deltas_cl, 0.025)),
            "Cluster_Paired_Diff_CI95_Hi": float(np.quantile(deltas_cl, 0.975)),
            "Cluster_Units": G,
            "McNemar_Stack_Right_Base_Wrong": n10,
            "McNemar_Stack_Wrong_Base_Right": n01,
            "Zero_In_Cluster_CI95": bool(np.quantile(deltas_cl, 0.025) <= 0.0 <= np.quantile(deltas_cl, 0.975)),
        })
    df_paired = pd.DataFrame(paired_rows)
    df_paired.to_csv(rev_path("09_statistics", "PAIRED_MODEL_COMPARISONS.csv"), index=False)

    cfg_boot = {
        "n_replicates_requested": n_boot,
        "seed": 42,
        "percentile_ci_level": 0.95,
        "cluster_weighting_rule": "Uniform draw across unique clusters with replacement; global micro-sum F1/Recall/FPR per replicate",
        "zero_positive_replicate_policy": "Excluded from conditional empirical percentiles and exact count logged in Zero_Pos_Skipped_Replicates",
    }
    with open(rev_path("09_statistics", "BOOTSTRAP_CONFIGURATIONS.json"), "w", encoding="utf-8") as f:
        json.dump(cfg_boot, f, indent=2)

    # Plots: Uncertainty Interval Comparison & Cluster-Size Distribution
    plt.rcParams.update({"font.family": "serif", "font.size": 9.0, "axes.grid": True, "grid.alpha": 0.25})
    fig, ax = plt.subplots(figsize=(9.0, 4.2))
    b_sub_ui = df_ui[(df_ui["Domain"] == "BCCC_Test") & (df_ui["Threshold"] == 0.50)]
    y_pos = np.arange(len(b_sub_ui))
    means = b_sub_ui["F1_Point"].values * 100
    lo = b_sub_ui["F1_CI95_Lo"].values * 100
    hi = b_sub_ui["F1_CI95_Hi"].values * 100
    ax.errorbar(means, y_pos, xerr=[means - lo, hi - means], fmt="o", color="#1f4e79", ecolor="#d62728", elinewidth=2.2, capsize=5)
    ax.set_yticks(y_pos)
    ax.set_yticklabels([m.replace("_", " ") for m in b_sub_ui["Resampling_Method"]])
    ax.set_xlabel("BCCC Test Attack F1 (%) [95% Interval, 1,000 replicates]")
    ax.set_title("Comparison of i.i.d. Row, Host-Pair Cluster, and Temporal-Block Resampling Intervals")
    fig.tight_layout()
    save_fig_multi(fig, "fig24_statistical_uncertainty_intervals")
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.0))
    for ax, (dname, col) in zip(axes, [("BCCC_2024_Test", "#1f4e79"), ("CICIDS_Fri_Test", "#2ca02c")]):
        s_sorted = np.sort(cluster_sizes_store[dname])[::-1]
        cum_pct = np.cumsum(s_sorted) / s_sorted.sum() * 100
        ax.plot(np.arange(1, len(s_sorted) + 1), cum_pct, color=col, lw=2.0)
        ax.set_xscale("log")
        ax.set_xlabel("Top-k Undirected Host Pairs (log scale)")
        ax.set_ylabel("Cumulative Flows Covered (%)")
        ax.set_title(f"{dname.replace('_', ' ')} (G={len(s_sorted):,})")
    fig.suptitle("Cumulative Host-Pair Flow Concentration", y=1.02)
    fig.tight_layout()
    save_fig_multi(fig, "fig25_cluster_size_concentration")
    plt.close(fig)

    ess_md = [
        "# Effective Sample Size (ESS) & Statistical Validity Qualification",
        "",
        "## 1. Cluster Size & Concentration Audit (`CLUSTER_STRUCTURE.csv`)",
        "",
        df_to_md(df_cl[["Domain", "Records", "Positives", "Distinct_Host_Pairs", "Attack_Bearing_Pairs", "Largest_Cluster_Flow_Pct", "Top5_Clusters_Flow_Pct", "HHI_Concentration", "Cluster_Size_Equiv_Count_1_Over_HHI"]].round(4)),
        "",
        "## 2. Why Valid F1-Specific Effective Sample Size Cannot Be Claimed Without Strong Assumptions",
        "- Kish's effective cluster count `1 / sum(w_g^2)` (`1 / HHI`) reflects unequal cluster-size weighting *alone* assuming zero intra-cluster correlation mismatch and independent clusters.",
        "- Because flow records inside capture sessions and days also exhibit temporal autocorrelation and shared attacker campaigns across multiple destination/source pairs, even host-pair clusters are **not strictly statistically independent**.",
        "- On **CICIDS2017 Friday**, 100% of positives lie inside **1** attack host pair; therefore cluster resampling either replicates that pair or drops all positives (`DEGENERATE`).",
        "- Consequently, the host-pair and time-block bootstrap intervals are explicitly reported as **descriptive resampling sensitivity bounds**, not exact frequentist population confidence intervals.",
    ]
    with open(rev_path("09_statistics", "EFFECTIVE_SAMPLE_SIZE_ANALYSIS.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(ess_md) + "\n")

    stat_md = [
        "# Statistical Uncertainty & Paired Comparison Report (Phase 11 — Issue 8)",
        "",
        "## 1. 1,000-Replicate Bootstrap Uncertainty Intervals (`UNCERTAINTY_INTERVALS.csv`)",
        "",
        df_to_md(df_ui[["Domain", "Resampling_Method", "Threshold", "Units_Resampled", "Zero_Pos_Skipped", "F1_Point", "F1_CI95_Lo", "F1_CI95_Hi", "F1_Width_pp"]].round(4)),
        "",
        "## 2. Cluster-Paired Model Comparisons on Identical `BCCC_Test` Flows (`PAIRED_MODEL_COMPARISONS.csv`)",
        "",
        df_to_md(df_paired.round(5)),
    ]
    with open(rev_path("09_statistics", "STATISTICAL_VALIDATION_REPORT.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(stat_md) + "\n")

    print("[OK] Phase 11 (1,000-rep bootstrap, cluster audit, ESS qualification & paired tests) COMPLETE.")


def _ui_row(dom, meth, th, nb, zpos, n_u, pt, f1s, recs, fprs, note):
    lo, hi = (float(np.quantile(f1s, 0.025)), float(np.quantile(f1s, 0.975))) if len(f1s) else (np.nan, np.nan)
    return {
        "Domain": dom, "Resampling_Method": meth, "Threshold": th,
        "Replicates_Requested": nb, "Replicates_Valid": len(f1s), "Zero_Pos_Skipped": zpos, "Units_Resampled": n_u,
        "F1_Point": pt, "F1_Mean": float(np.mean(f1s)), "F1_Std": float(np.std(f1s)),
        "F1_CI95_Lo": lo, "F1_CI95_Hi": hi, "F1_Width_pp": 100.0 * (hi - lo),
        "Recall_CI95_Lo": float(np.quantile(recs, 0.025)), "Recall_CI95_Hi": float(np.quantile(recs, 0.975)),
        "FPR_CI95_Lo": float(np.nanquantile(fprs, 0.025)), "FPR_CI95_Hi": float(np.nanquantile(fprs, 0.975)),
        "Method_Note": note,
    }


if __name__ == "__main__":
    main()
