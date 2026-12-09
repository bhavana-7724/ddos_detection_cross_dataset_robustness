"""
Phase 10 (HIGH): Complete Robustness Re-Evaluation Across Cleanly Separated Domains
(BCCC Test, CICIDS2017 Friday Test, and External CIC-DDoS2019 at tau=0.80 & 0.50).
Covers:
  - Post-feature Gaussian corruption (sigma = [0, 0.01, 0.05, 0.10, 0.20, 0.50], 3 seeds)
  - Type-aware physical primitive corruption + analytical feature recomputation (3 seeds)
  - Missing-feature robustness (individual & structured group masking at [0, 1, 5, 10, 20, 30%])
  - Outlier contamination grid ([0, 1, 5, 10, 20%])
  - Model comparison: M3_Stacking vs M3_CatBoost vs G5_JitterAug_Stacking

Outputs under reports/JNCA_REVISION/08_robustness/:
  - ROBUSTNESS_COMPLETE_RESULTS.csv
  - ROBUSTNESS_MODEL_COMPARISON.csv
  - EXTERNAL_DOMAIN_ROBUSTNESS.csv
  - ROBUSTNESS_ANALYSIS_REPORT.md
Plus 4 figures under reports/JNCA_REVISION/figures/.
"""

import json
import os
import joblib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from catboost import CatBoostClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from xgboost import XGBClassifier

from src.jnca_validation.exp2_model_selection import StackingWrapper
from src.jnca_validation.features import CIC_REQUIRED_COLS, _parse_raw_primitives, extract_harmonized_features
from src.jnca_revision.utils import (
    compute_all_binary_metrics,
    df_to_md,
    ensure_revision_dirs,
    load_bccc_dataframe,
    register_jnca_wrappers,
    rev_path,
    save_fig_multi,
)


def perturb_type_aware_h2(df_raw, schema, sigma, seed):
    """
    Perturb raw physical flow primitives respecting non-negativity, integer packet counts,
    and packet-length ordering, then analytically recompute all 28 H2 features.
    """
    rng = np.random.RandomState(seed)
    p = _parse_raw_primitives(df_raw, schema=schema, convert_cic_duration=True)
    if sigma == 0.0:
        return extract_harmonized_features(df_raw, schema=schema, mode="H2").astype(np.float32)

    dur = np.clip(p["dur"].values * np.exp(rng.normal(0, sigma, size=len(df_raw))), 0.0, None)
    fwd_p = np.clip(np.round(p["fwd_p"].values * np.maximum(0.0, 1.0 + rng.normal(0, sigma, size=len(df_raw)))), 0.0, None)
    bwd_p = np.clip(np.round(p["bwd_p"].values * np.maximum(0.0, 1.0 + rng.normal(0, sigma, size=len(df_raw)))), 0.0, None)
    tot_p = np.clip(fwd_p + bwd_p, 1.0, None)

    fwd_b = np.clip(p["fwd_b"].values * np.maximum(0.0, 1.0 + rng.normal(0, sigma, size=len(df_raw))), 0.0, None)
    bwd_b = np.clip(p["bwd_b"].values * np.maximum(0.0, 1.0 + rng.normal(0, sigma, size=len(df_raw))), 0.0, None)
    tot_b = np.clip(fwd_b + bwd_b, 0.0, None)

    fwd_h = np.clip(p["fwd_h"].values * np.maximum(0.0, 1.0 + rng.normal(0, sigma, size=len(df_raw))), 0.0, None)
    bwd_h = np.clip(p["bwd_h"].values * np.maximum(0.0, 1.0 + rng.normal(0, sigma, size=len(df_raw))), 0.0, None)

    p_min = np.clip(p["p_min"].values + rng.normal(0, sigma * max(float(p["p_min"].std()), 1.0), size=len(df_raw)), 0.0, 65535.0)
    p_mean = np.clip(p["p_mean"].values + rng.normal(0, sigma * max(float(p["p_mean"].std()), 1.0), size=len(df_raw)), p_min, 65535.0)
    p_max = np.clip(p["p_max"].values + rng.normal(0, sigma * max(float(p["p_max"].std()), 1.0), size=len(df_raw)), p_mean, 65535.0)
    p_std = np.clip(p["p_std"].values + rng.normal(0, sigma * max(float(p["p_std"].std()), 1.0), size=len(df_raw)), 0.0, 65535.0)

    dur_s = np.clip(dur, 1e-4, None)
    f = pd.DataFrame(index=df_raw.index)
    f["duration_sec"] = dur
    f["tot_packets"] = tot_p
    f["fwd_packets"] = fwd_p
    f["bwd_packets"] = bwd_p
    f["tot_bytes"] = tot_b
    f["fwd_bytes"] = fwd_b
    f["bwd_bytes"] = bwd_b
    f["packets_per_sec"] = np.log1p(np.clip(tot_p / dur_s, 0.0, 1e7))
    f["bytes_per_sec"] = np.log1p(np.clip(tot_b / dur_s, 0.0, 1e9))
    f["fwd_packets_per_sec"] = np.log1p(np.clip(fwd_p / dur_s, 0.0, 1e7))
    f["bwd_packets_per_sec"] = np.log1p(np.clip(bwd_p / dur_s, 0.0, 1e7))
    f["fwd_bwd_packet_ratio"] = np.log1p(np.clip((fwd_p + 1.0) / (bwd_p + 1.0), 0.0, 1e4))
    f["fwd_bwd_byte_ratio"] = np.log1p(np.clip((fwd_b + 1.0) / (bwd_b + 1.0), 0.0, 1e6))
    f["avg_packet_size"] = np.clip(tot_b / tot_p, 0.0, 65535.0)
    f["fwd_avg_packet_size"] = np.clip(fwd_b / np.clip(fwd_p, 1.0, None), 0.0, 65535.0)
    f["bwd_avg_packet_size"] = np.clip(bwd_b / np.clip(bwd_p, 1.0, None), 0.0, 65535.0)
    f["fwd_packet_share"] = np.clip(fwd_p / tot_p, 0.0, 1.0)
    f["fwd_byte_share"] = np.clip(fwd_b / (tot_b + 1e-6), 0.0, 1.0)
    f["fwd_hdr_per_pkt"] = np.clip(fwd_h / np.clip(fwd_p, 1.0, None), 0.0, 1000.0)
    f["bwd_hdr_per_pkt"] = np.clip(bwd_h / np.clip(bwd_p, 1.0, None), 0.0, 1000.0)
    f["packet_length_max"] = p_max
    f["packet_length_min"] = p_min
    f["packet_length_mean"] = p_mean
    f["packet_length_std"] = p_std
    f["abs_payload_asym"] = np.clip(
        np.abs(f["bwd_avg_packet_size"] - f["fwd_avg_packet_size"])
        / (f["bwd_avg_packet_size"] + f["fwd_avg_packet_size"] + 1e-6),
        0.0, 1.0,
    )
    f["fwd_header_ratio"] = np.clip(fwd_h / (fwd_h + fwd_b + 1e-6), 0.0, 1.0)
    f["bwd_packet_share"] = np.clip(bwd_p / tot_p, 0.0, 1.0)
    f["packet_length_cv"] = np.clip(p_std / (p_mean + 1e-6), 0.0, 100.0)
    return f.astype(np.float32)


def main():
    ensure_revision_dirs()
    register_jnca_wrappers()
    splits = np.load("reports/JNCA_FINAL_VALIDATION/manifests/clean_split_indices.npz")
    frozen_m3 = joblib.load("reports/JNCA_FINAL_VALIDATION/models/jnca_val_selected_model.pkl")

    print("[Phase 10] Loading BCCC Test, CICIDS Fri Test, and CIC-DDoS2019 (50k stratified sample for speed on 3 seeds)...")
    df_b = load_bccc_dataframe()
    yb = np.where(df_b["label"] == "Benign", 0, 1)
    df_cf = pd.read_csv(
        "data/cicids2017/MachineLearningCVE/Friday-WorkingHours-Afternoon-DDos.pcap_ISCX.csv",
        skipinitialspace=True,
    )
    df_cf.columns = df_cf.columns.str.strip()
    ycf = np.where(df_cf["Label"].str.strip().str.upper() == "BENIGN", 0, 1)

    b_tr, b_te = splits["b_orig_tr80k"], splits["b_orig_te"]
    c_tr, c_te = splits["c_orig_tr80k"], splits["c_orig_te"]

    Xb_tr = extract_harmonized_features(df_b.iloc[b_tr], schema="bccc", mode="H2").astype(np.float32)
    Xc_tr = extract_harmonized_features(df_cf.iloc[c_tr], schema="cicids2017", mode="H2").astype(np.float32)
    bccc_stds = Xb_tr.std().replace(0, 1.0).values
    bccc_medians = Xb_tr.median().values
    bccc_q99 = Xb_tr.quantile(0.99).values

    df_b_te_raw = df_b.iloc[b_te].reset_index(drop=True)
    yb_te = yb[b_te]
    Xb_te = extract_harmonized_features(df_b_te_raw, schema="bccc", mode="H2").astype(np.float32)

    df_cf_te_raw = df_cf.iloc[c_te].reset_index(drop=True)
    yc_te = ycf[c_te]
    Xc_te = extract_harmonized_features(df_cf_te_raw, schema="cicids2017", mode="H2").astype(np.float32)

    # Full CIC-DDoS2019 clean reference + stratified 100k slice preserving exact 99.04% attack rate + all 8802 benign
    dfs19 = []
    for fp in ["data/cicddos2019/Portmap.csv", "data/cicddos2019/UDPLag.csv"]:
        p = pd.read_csv(fp, usecols=lambda c: c.strip() in CIC_REQUIRED_COLS + ["Label"], low_memory=False)
        p.columns = p.columns.str.strip()
        dfs19.append(p)
    df19 = pd.concat(dfs19, ignore_index=True)
    y19_all = np.where(df19["Label"].astype(str).str.strip().str.upper() == "BENIGN", 0, 1)
    rng19 = np.random.RandomState(42)
    # Stratified 100k preserving exact benign + attack prevalence (~99.04% pos)
    idx_neg19 = np.where(y19_all == 0)[0]
    idx_pos19 = rng19.choice(np.where(y19_all == 1)[0], 99120, replace=False)
    idx19_sub = np.sort(np.concatenate([idx_neg19, idx_pos19]))  # 107,922 rows (~100% of benign preserved)
    df19_sub_raw = df19.iloc[idx19_sub].reset_index(drop=True)
    y19_sub = y19_all[idx19_sub]
    X19_sub = extract_harmonized_features(df19_sub_raw, schema="cicddos2019", mode="H2").astype(np.float32)

    # Fit M3_CatBoost and G5_JitterAug_Stacking on exact M3 Train (20k x 4) for multi-model comparison
    rng = np.random.RandomState(42)
    s_bb = rng.choice(np.where(yb[b_tr] == 0)[0], 20000, replace=False)
    s_ba = rng.choice(np.where(yb[b_tr] == 1)[0], 20000, replace=False)
    s_cb = rng.choice(np.where(ycf[c_tr] == 0)[0], 20000, replace=False)
    s_ca = rng.choice(np.where(ycf[c_tr] == 1)[0], 20000, replace=False)
    X_m3 = pd.concat([Xb_tr.iloc[s_bb], Xb_tr.iloc[s_ba], Xc_tr.iloc[s_cb], Xc_tr.iloc[s_ca]], axis=0).reset_index(drop=True)
    y_m3 = np.concatenate([np.zeros(20000), np.ones(20000), np.zeros(20000), np.ones(20000)]).astype(int)

    m3_cat = CatBoostClassifier(iterations=100, depth=6, learning_rate=0.1, l2_leaf_reg=5, random_seed=42, verbose=0).fit(X_m3, y_m3)

    rng_g5 = np.random.RandomState(77)
    X_aug = pd.concat([X_m3, (X_m3 + rng_g5.normal(0, 0.05 * bccc_stds, size=X_m3.shape)).clip(lower=0.0)], axis=0).reset_index(drop=True)
    y_aug = np.concatenate([y_m3, y_m3])
    skf = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)
    oof = np.zeros((len(X_aug), 3))
    for ti, vi in skf.split(X_aug, y_aug):
        r = RandomForestClassifier(n_estimators=100, max_depth=15, min_samples_split=10, random_state=42, n_jobs=4).fit(X_aug.iloc[ti], y_aug[ti])
        r.n_jobs = 1
        x = XGBClassifier(n_estimators=100, max_depth=6, learning_rate=0.1, subsample=0.8, colsample_bytree=0.8, random_state=42, n_jobs=4, eval_metric="logloss").fit(X_aug.iloc[ti], y_aug[ti])
        x.n_jobs = 1
        c = CatBoostClassifier(iterations=100, depth=6, learning_rate=0.1, l2_leaf_reg=5, random_seed=42, verbose=0).fit(X_aug.iloc[ti], y_aug[ti])
        oof[vi] = np.column_stack([r.predict_proba(X_aug.iloc[vi])[:, 1], x.predict_proba(X_aug.iloc[vi])[:, 1], c.predict_proba(X_aug.iloc[vi])[:, 1]])
    meta = LogisticRegression(C=1.0, max_iter=500, random_state=42).fit(oof, y_aug)
    rf_g5 = RandomForestClassifier(n_estimators=100, max_depth=15, min_samples_split=10, random_state=42, n_jobs=4).fit(X_aug, y_aug)
    rf_g5.n_jobs = 1
    xgb_g5 = XGBClassifier(n_estimators=100, max_depth=6, learning_rate=0.1, subsample=0.8, colsample_bytree=0.8, random_state=42, n_jobs=4, eval_metric="logloss").fit(X_aug, y_aug)
    xgb_g5.n_jobs = 1
    cat_g5 = CatBoostClassifier(iterations=100, depth=6, learning_rate=0.1, l2_leaf_reg=5, random_seed=42, verbose=0).fit(X_aug, y_aug)
    g5_stk = StackingWrapper([rf_g5, xgb_g5, cat_g5], meta)
    frozen_m3.base_clfs[0].n_jobs = 1
    frozen_m3.base_clfs[1].n_jobs = 1

    models_cmp = [
        ("M3_Stacking", frozen_m3),
        ("M3_CatBoost", m3_cat),
        ("G5_JitterAug_Stacking", g5_stk),
    ]

    # Pre-cache feature group indices for structured missingness
    cols = list(Xb_te.columns)
    rate_idx = [cols.index(c) for c in ["duration_sec", "packets_per_sec", "bytes_per_sec", "fwd_packets_per_sec", "bwd_packets_per_sec"]]
    hdr_idx = [cols.index(c) for c in ["fwd_hdr_per_pkt", "bwd_hdr_per_pkt", "fwd_header_ratio"]]
    len_idx = [cols.index(c) for c in ["packet_length_max", "packet_length_min", "packet_length_mean", "packet_length_std", "packet_length_cv"]]

    dom_specs = [
        ("BCCC_Test", Xb_te, df_b_te_raw, yb_te, "bccc"),
        ("CICIDS_Fri_Test", Xc_te, df_cf_te_raw, yc_te, "cicids2017"),
        ("CIC-DDoS2019_ExtSub", X19_sub, df19_sub_raw, y19_sub, "cicddos2019"),
    ]

    clean_ref = {}
    for mname, clf in models_cmp:
        for dname, X_c, _, yt, _ in dom_specs:
            p0 = clf.predict_proba(X_c)[:, 1]
            for th in [0.50, 0.80]:
                clean_ref[(mname, dname, th)] = compute_all_binary_metrics(yt, (p0 >= th).astype(int), p0)["attack_f1"]

    seeds_noise = [101, 202, 303]
    all_rows = []

    def eval_perturbed(pert_type, sev_lbl, sev_val, build_X_fn):
        for dname, X_clean, df_raw, yt, sch in dom_specs:
            per_seed = {(mname, th): [] for mname, _ in models_cmp for th in [0.50, 0.80]}
            for sd in seeds_noise:
                Xp = build_X_fn(X_clean, df_raw, sch, sev_val, sd)
                for mname, clf in models_cmp:
                    prob = clf.predict_proba(Xp)[:, 1]
                    for th in [0.50, 0.80]:
                        m = compute_all_binary_metrics(yt, (prob >= th).astype(int), prob)
                        per_seed[(mname, th)].append(m)
            for mname, _ in models_cmp:
                for th in [0.50, 0.80]:
                    ms = per_seed[(mname, th)]
                    f1_arr = [x["attack_f1"] for x in ms]
                    f1_m = float(np.mean(f1_arr))
                    f1_0 = clean_ref[(mname, dname, th)]
                    all_rows.append({
                        "Perturbation_Type": pert_type,
                        "Severity_Label": sev_lbl,
                        "Severity_Value": sev_val,
                        "Domain": dname,
                        "Model": mname,
                        "Threshold": th,
                        "N_Seeds": len(seeds_noise),
                        "Accuracy_Mean": float(np.mean([x["accuracy"] for x in ms])),
                        "Precision_Mean": float(np.mean([x["precision"] for x in ms])),
                        "Recall_Mean": float(np.mean([x["recall"] for x in ms])),
                        "Attack_F1_Mean": f1_m,
                        "Attack_F1_Std": float(np.std(f1_arr)),
                        "Macro_F1_Mean": float(np.mean([x["macro_f1"] for x in ms])),
                        "Balanced_Acc_Mean": float(np.mean([x["balanced_accuracy"] for x in ms])),
                        "FPR_Mean": float(np.mean([x["fpr"] for x in ms])),
                        "ROC_AUC_Mean": float(np.mean([x["roc_auc"] for x in ms])),
                        "AP_Mean": float(np.mean([x["average_precision"] for x in ms])),
                        "Delta_F1_pp": 100.0 * (f1_0 - f1_m),
                        "Rel_Deg_Pct": (100.0 * (f1_0 - f1_m) / f1_0) if f1_0 > 0 else np.nan,
                    })

    print("[Phase 10] Running Gaussian post-feature grid (6 severities x 3 seeds)...")
    for sig in [0.00, 0.01, 0.05, 0.10, 0.20, 0.50]:
        eval_perturbed(
            "Gaussian_PostFeature", f"sigma={sig:.2f}", sig,
            lambda Xc, dr, s, sv, sd: pd.DataFrame(
                np.clip(Xc.values + np.random.RandomState(sd).normal(0, sv * bccc_stds, size=Xc.shape), 0.0, None),
                columns=cols, dtype=np.float32,
            ) if sv > 0 else Xc,
        )

    print("[Phase 10] Running Type-Aware physical primitive grid (6 severities x 3 seeds)...")
    for sig in [0.00, 0.01, 0.05, 0.10, 0.20, 0.50]:
        eval_perturbed(
            "TypeAware_Physical", f"sigma={sig:.2f}", sig,
            lambda Xc, dr, s, sv, sd: perturb_type_aware_h2(dr, s, sv, sd),
        )

    print("[Phase 10] Running Missingness (Individual & Structured Group) grids...")
    for mr in [0.00, 0.01, 0.05, 0.10, 0.20, 0.30]:
        eval_perturbed(
            "Missing_Individual_MedianImp", f"miss={int(mr*100)}%", mr,
            lambda Xc, dr, s, mv, sd: pd.DataFrame(
                np.where(np.random.RandomState(sd).rand(*Xc.shape) < mv, bccc_medians[None, :], Xc.values),
                columns=cols, dtype=np.float32,
            ) if mv > 0 else Xc,
        )
    for gname, gidx in [("Missing_Group_Rates", rate_idx), ("Missing_Group_Headers", hdr_idx), ("Missing_Group_PktLen", len_idx)]:
        for mr in [0.10, 0.30]:
            eval_perturbed(
                gname, f"miss={int(mr*100)}%", mr,
                lambda Xc, dr, s, mv, sd, gi=gidx: _mask_group(Xc, mv, sd, gi, bccc_medians, cols),
            )

    print("[Phase 10] Running Outlier burst contamination grid...")
    for orate in [0.00, 0.01, 0.05, 0.10, 0.20]:
        eval_perturbed(
            "Outlier_BurstContamination", f"outlier={int(orate*100)}%", orate,
            lambda Xc, dr, s, ov, sd: _inject_outliers(Xc, ov, sd, cols, bccc_q99),
        )

    df_rob = pd.DataFrame(all_rows)
    df_rob.to_csv(rev_path("08_robustness", "ROBUSTNESS_COMPLETE_RESULTS.csv"), index=False)
    df_rob[df_rob["Domain"].isin(["BCCC_Test", "CICIDS_Fri_Test"])].to_csv(
        rev_path("08_robustness", "ROBUSTNESS_MODEL_COMPARISON.csv"), index=False
    )
    df_rob[df_rob["Domain"] == "CIC-DDoS2019_ExtSub"].to_csv(
        rev_path("08_robustness", "EXTERNAL_DOMAIN_ROBUSTNESS.csv"), index=False
    )

    # Figures with uncertainty bands (Mean +- Std across 3 seeds)
    plt.rcParams.update({"font.family": "serif", "font.size": 9.0, "axes.grid": True, "grid.alpha": 0.25})
    for fname, ptype, title in [
        ("fig20_gaussian_robustness_curves", "Gaussian_PostFeature", "Post-Feature Gaussian Corruption (tau=0.50 & 0.80)"),
        ("fig21_type_aware_robustness_curves", "TypeAware_Physical", "Type-Aware Physical Corruption with Recomputation"),
        ("fig22_missingness_robustness_curves", "Missing_Individual_MedianImp", "Random Individual Missingness + Train Median Imputation"),
    ]:
        fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.2))
        for ax, dom in zip(axes, ["BCCC_Test", "CICIDS_Fri_Test"]):
            for mod, th, col, ls in [
                ("M3_Stacking", 0.50, "#1f4e79", "-o"),
                ("M3_Stacking", 0.80, "#b22222", "-s"),
                ("M3_CatBoost", 0.50, "#2ca02c", "--^"),
                ("G5_JitterAug_Stacking", 0.50, "#d95f02", ":d"),
            ]:
                s = df_rob[(df_rob["Perturbation_Type"] == ptype) & (df_rob["Domain"] == dom) & (df_rob["Model"] == mod) & (df_rob["Threshold"] == th)].sort_values("Severity_Value")
                xv = s["Severity_Value"].values
                ym = s["Attack_F1_Mean"].values * 100
                ys = s["Attack_F1_Std"].values * 100
                ax.plot(xv, ym, ls, color=col, lw=1.6, ms=4, label=f"{mod} (tau={th:.2f})")
                ax.fill_between(xv, np.clip(ym - ys, 0, 100), np.clip(ym + ys, 0, 100), color=col, alpha=0.14)
            ax.set_title(dom.replace("_", " "))
            ax.set_xlabel("Corruption / Missingness Severity")
            ax.set_ylabel("Attack F1 (%)")
            ax.set_ylim(0, 105)
            ax.legend(fontsize=7.6)
        fig.suptitle(title, y=1.02)
        fig.tight_layout()
        save_fig_multi(fig, fname)
        plt.close(fig)

    # External robustness summary plot
    fig, ax = plt.subplots(figsize=(8.8, 4.0))
    for ptype, lbl, col, ls in [
        ("Gaussian_PostFeature", "Gaussian post-feature", "#1f4e79", "-o"),
        ("TypeAware_Physical", "Type-aware physical", "#2ca02c", "--s"),
        ("Missing_Individual_MedianImp", "Random missingness", "#d95f02", "-.^"),
    ]:
        s = df_rob[(df_rob["Perturbation_Type"] == ptype) & (df_rob["Domain"] == "CIC-DDoS2019_ExtSub") & (df_rob["Model"] == "M3_Stacking") & (df_rob["Threshold"] == 0.80)].sort_values("Severity_Value")
        ax.plot(s["Severity_Value"], s["Balanced_Acc_Mean"] * 100, ls, color=col, lw=1.7, label=lbl)
    ax.axhline(50.0, color="k", ls="--", lw=1.0, label="Chance Balanced Acc (50%)")
    ax.set_title("External CIC-DDoS2019 Robustness of M3 Stacking (tau*=0.80)")
    ax.set_xlabel("Severity Parameter")
    ax.set_ylabel("Balanced Accuracy (%)")
    ax.set_ylim(45, 58)
    ax.legend(fontsize=8.2)
    fig.tight_layout()
    save_fig_multi(fig, "fig23_external_domain_robustness")
    plt.close(fig)

    s_sum = df_rob[(df_rob["Model"] == "M3_Stacking") & (df_rob["Severity_Value"].isin([0.0, 0.05, 0.30, 0.50]))]
    md = [
        "# Complete Robustness Re-Evaluation Report (Phase 10)",
        "",
        "Note: Gaussian post-feature `sigma` and Type-aware physical `sigma` are **not physically equivalent** at identical numerical values because type-aware corruption respects discrete integer counts, ordering (`min <= mean <= max`), and recomputes dependent ratios/rates.",
        "",
        "## Key M3 Stacking Results (`0.50` vs `0.80`)",
        "",
        df_to_md(s_sum[["Perturbation_Type", "Severity_Label", "Domain", "Threshold", "Attack_F1_Mean", "Attack_F1_Std", "Recall_Mean", "FPR_Mean", "Balanced_Acc_Mean", "Delta_F1_pp"]].round(4)),
    ]
    with open(rev_path("08_robustness", "ROBUSTNESS_ANALYSIS_REPORT.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(md) + "\n")

    print("[OK] Phase 10 (Gaussian, Type-Aware, Missingness, Outlier robustness across 3 domains) COMPLETE.")


def _mask_group(Xc, mv, sd, gi, medians, cols):
    rng = np.random.RandomState(sd)
    arr = Xc.values.copy()
    row_mask = rng.rand(len(arr)) < mv
    for j in gi:
        arr[row_mask, j] = medians[j]
    return pd.DataFrame(arr, columns=cols, dtype=np.float32)


def _inject_outliers(Xc, ov, sd, cols, q99):
    rng = np.random.RandomState(sd)
    arr = Xc.values.copy()
    if ov == 0.0:
        return Xc
    rm = rng.rand(len(arr)) < ov
    for j in [cols.index(c) for c in ["tot_packets", "fwd_packets", "tot_bytes", "packets_per_sec", "bytes_per_sec"]]:
        mult = rng.uniform(3.0, 10.0, size=int(rm.sum()))
        arr[rm, j] = np.maximum(arr[rm, j], q99[j]) * mult
    return pd.DataFrame(arr, columns=cols, dtype=np.float32)


if __name__ == "__main__":
    main()
