"""
Phase 4 (Issue 4 — CRITICAL): Five-Phenomena Data-Dependence, Feature Recurrence,
Host-Pair Recurrence, Label Ambiguity, Temporal Overlap, and Attack-Family Overlap Audit.
Phase 5 (CRITICAL): Strict-Split Evaluation of Stacking vs. Base Learners (S0-S5)
with Group/Forward-Time OOF Meta-Features and Matched-Size Comparison.

Outputs under reports/JNCA_REVISION/04_split_analysis/:
  - UNIFIED_DEPENDENCE_TABLE.csv
  - FEATURE_VECTOR_RECURRENCE.csv
  - HOST_PAIR_RECURRENCE.csv
  - LABEL_AMBIGUITY.csv
  - TEMPORAL_AND_ATTACK_FAMILY_OVERLAP.csv
  - STACKING_STRICT_SPLIT_RESULTS.csv
  - CATBOOST_VS_STACKING.csv
  - DATA_DEPENDENCE_REPORT.md
  - SPLIT_FEASIBILITY_REPORT.md
Plus figures in reports/JNCA_REVISION/figures/.
"""

import os
import time
import zipfile
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from catboost import CatBoostClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold
from xgboost import XGBClassifier

from src.jnca_validation.exp2_model_selection import SoftVotingWrapper, StackingWrapper
from src.jnca_validation.features import BCCC_REQUIRED_COLS, CIC_REQUIRED_COLS, extract_harmonized_features
from src.jnca_revision.utils import (
    append_registry_rows,
    compute_all_binary_metrics,
    df_to_md,
    ensure_revision_dirs,
    load_bccc_dataframe,
    make_canonical_host_pair,
    rev_path,
    row_hashes,
    save_fig_multi,
)


def make_base_estimators(seed=42):
    rf = RandomForestClassifier(
        n_estimators=100, max_depth=15, min_samples_split=10, random_state=seed, n_jobs=4
    )
    xgb = XGBClassifier(
        n_estimators=100, max_depth=6, learning_rate=0.1,
        subsample=0.8, colsample_bytree=0.8, random_state=seed,
        n_jobs=4, eval_metric="logloss",
    )
    cat = CatBoostClassifier(
        iterations=100, depth=6, learning_rate=0.1, l2_leaf_reg=5,
        random_seed=seed, verbose=0,
    )
    return rf, xgb, cat


def fit_all_models_on_split(
    X_tr, y_tr, X_va, y_va, X_te, y_te,
    oof_mode="stratified", oof_groups=None, oof_time=None, seed=42
):
    """
    Fit CatBoost, RF, XGBoost, SoftVoting, and leakage-free OOF Stacking on the IDENTICAL
    outer Train/Val/Test split and evaluate at tau=0.50, tau=0.80, and Val-recalibrated threshold.
    """
    X_tr_r = X_tr.reset_index(drop=True)
    y_tr_r = np.asarray(y_tr, dtype=int)

    if oof_mode == "stratified":
        splitter = StratifiedKFold(n_splits=3, shuffle=True, random_state=seed)
        folds = list(splitter.split(X_tr_r, y_tr_r))
        oof_overlap = 0
        oof_desc = "3-fold StratifiedKFold"
    elif oof_mode == "group":
        g_arr = np.asarray(oof_groups)
        splitter = StratifiedGroupKFold(n_splits=3)
        folds = list(splitter.split(X_tr_r, y_tr_r, groups=g_arr))
        oof_overlap = max(len(set(g_arr[ti]) & set(g_arr[vi])) for ti, vi in folds)
        assert oof_overlap == 0, f"OOF group overlap {oof_overlap}"
        oof_desc = "3-fold StratifiedGroupKFold (0 overlap)"
    elif oof_mode == "forward_time":
        ord_idx = np.argsort(np.asarray(oof_time), kind="mergesort") if oof_time is not None else np.arange(len(y_tr_r))
        y_ord = y_tr_r[ord_idx]
        pos_pos = np.where(y_ord == 1)[0]
        min_start = max(int(pos_pos[min(500, len(pos_pos) // 4)]), int(0.45 * len(ord_idx)))
        min_start = min(min_start, int(0.70 * len(ord_idx)))
        rem = len(ord_idx) - min_start
        cuts = [min_start, min_start + rem // 3, min_start + 2 * (rem // 3), len(ord_idx)]
        folds = [(ord_idx[:cuts[k]], ord_idx[cuts[k]:cuts[k + 1]]) for k in range(3)]
        folds = [(ti, vi) for ti, vi in folds if len(np.unique(y_tr_r[ti])) == 2 and len(vi) > 0]
        oof_overlap = 0
        oof_desc = f"Expanding-window forward-time ({len(folds)} blocks)"
    else:
        raise ValueError(oof_mode)

    oof_z, oof_y = [], []
    for ti, vi in folds:
        r_f, x_f, c_f = make_base_estimators(seed)
        Xt_i, yt_i = X_tr_r.iloc[ti], y_tr_r[ti]
        Xv_i = X_tr_r.iloc[vi]
        r_f.fit(Xt_i, yt_i)
        r_f.n_jobs = 1
        x_f.fit(Xt_i, yt_i)
        x_f.n_jobs = 1
        c_f.fit(Xt_i, yt_i)
        oof_z.append(np.column_stack([
            r_f.predict_proba(Xv_i)[:, 1],
            x_f.predict_proba(Xv_i)[:, 1],
            c_f.predict_proba(Xv_i)[:, 1],
        ]))
        oof_y.append(y_tr_r[vi])

    meta_lr = LogisticRegression(C=1.0, max_iter=500, random_state=seed).fit(np.vstack(oof_z), np.concatenate(oof_y))

    rf_full, xgb_full, cat_full = make_base_estimators(seed)
    rf_full.fit(X_tr_r, y_tr_r)
    rf_full.n_jobs = 1
    xgb_full.fit(X_tr_r, y_tr_r)
    xgb_full.n_jobs = 1
    cat_full.fit(X_tr_r, y_tr_r)

    sv = SoftVotingWrapper([rf_full, xgb_full, cat_full])
    stk = StackingWrapper([rf_full, xgb_full, cat_full], meta_lr)

    out = []
    for mname, clf in [
        ("CatBoost", cat_full),
        ("RandomForest", rf_full),
        ("XGBoost", xgb_full),
        ("SoftVoting", sv),
        ("Stacking", stk),
    ]:
        p_va = clf.predict_proba(X_va)[:, 1]
        p_te = clf.predict_proba(X_te)[:, 1]
        # Calibrate strictly on Val maximizing Attack F1 subject to FPR <= 0.05
        best_th, best_vf1 = 0.50, -1.0
        for th in np.round(np.arange(0.20, 0.86, 0.05), 2):
            mv = compute_all_binary_metrics(y_va, (p_va >= th).astype(int))
            if mv["fpr"] is not None and mv["fpr"] <= 0.05 and mv["attack_f1"] > best_vf1:
                best_vf1 = mv["attack_f1"]
                best_th = float(th)
        if best_vf1 < 0:
            for th in np.round(np.arange(0.20, 0.86, 0.05), 2):
                mv = compute_all_binary_metrics(y_va, (p_va >= th).astype(int))
                if mv["attack_f1"] > best_vf1:
                    best_vf1 = mv["attack_f1"]
                    best_th = float(th)

        for th_mode, th_val in [("Default_0.50", 0.50), ("Fixed_0.80", 0.80), ("Val_Calibrated", best_th)]:
            md = compute_all_binary_metrics(y_te, (p_te >= th_val).astype(int), p_te)
            out.append({
                "Model": mname,
                "Threshold_Mode": th_mode,
                "Threshold": th_val,
                "OOF_Strategy": oof_desc,
                "OOF_Overlap": oof_overlap,
                **md,
            })
    return out


def build_union_find_components(hashes, pairs):
    n = len(hashes)
    parent = np.arange(n, dtype=np.int32)

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            if ra < rb:
                parent[rb] = ra
            else:
                parent[ra] = rb

    first_h = pd.Series(np.arange(n, dtype=np.int32)).groupby(hashes).transform("first").values
    for i in range(n):
        if first_h[i] != i:
            union(i, int(first_h[i]))
    first_p = pd.Series(np.arange(n, dtype=np.int32)).groupby(pairs).transform("first").values
    for i in range(n):
        if first_p[i] != i:
            union(i, int(first_p[i]))
    return np.array([find(i) for i in range(n)], dtype=np.int32)


def audit_label_ambiguity(hashes, y_bin, y_raw_str, dataset_name):
    df_g = pd.DataFrame({"h": hashes, "yb": y_bin, "yr": y_raw_str})
    grp = df_g.groupby("h").agg(n_rows=("yb", "size"), n_bin=("yb", "nunique"), n_raw=("yr", "nunique"))
    total_unique = len(grp)
    dup_groups = grp[grp["n_rows"] > 1]
    conf_bin = grp[grp["n_bin"] > 1]
    conf_raw = grp[grp["n_raw"] > 1]
    return {
        "Dataset": dataset_name,
        "Total_Flows": len(df_g),
        "Unique_H2_Vectors": total_unique,
        "Repeated_Vector_Groups": len(dup_groups),
        "Redundant_Rows_Beyond_First_Pct": 100.0 * (len(df_g) - total_unique) / len(df_g),
        "Binary_Conflicting_Groups": len(conf_bin),
        "Binary_Conflicting_Rows": int(conf_bin["n_rows"].sum()),
        "Binary_Conflicting_Rows_Pct": 100.0 * int(conf_bin["n_rows"].sum()) / len(df_g),
        "MultiClass_Conflicting_Groups": len(conf_raw),
        "MultiClass_Conflicting_Rows": int(conf_raw["n_rows"].sum()),
        "MultiClass_Conflicting_Rows_Pct": 100.0 * int(conf_raw["n_rows"].sum()) / len(df_g),
        "Max_Duplicate_Cluster_Size": int(grp["n_rows"].max()),
        "P99_Duplicate_Cluster_Size": float(np.quantile(grp["n_rows"], 0.99)),
    }


def compute_split_dependence_metrics(split_id, ds_name, feat_rep, tr_idx, te_idx, hashes, pairs, ts, act):
    s_tr_h, s_te_h = set(hashes[tr_idx]), set(hashes[te_idx])
    h_ov_rows = int(pd.Series(hashes[te_idx]).isin(s_tr_h).sum())
    s_tr_p, s_te_p = set(pairs[tr_idx]), set(pairs[te_idx])
    p_ov_rows = int(pd.Series(pairs[te_idx]).isin(s_tr_p).sum())

    if ts is not None:
        tr_min, tr_max = pd.Timestamp(ts[tr_idx].min()), pd.Timestamp(ts[tr_idx].max())
        te_min, te_max = pd.Timestamp(ts[te_idx].min()), pd.Timestamp(ts[te_idx].max())
        overlap_sec = max(0.0, (min(tr_max, te_max) - max(tr_min, te_min)).total_seconds())
        temp_desc = f"Overlap {overlap_sec:.0f}s (Tr [{tr_min:%m-%d %H:%M}..{tr_max:%m-%d %H:%M}], Te [{te_min:%m-%d %H:%M}..{te_max:%m-%d %H:%M}])"
    else:
        temp_desc = "Unavailable"

    if act is not None:
        s_tr_a = set(act[tr_idx].astype(str))
        s_te_a = set(act[te_idx].astype(str))
        unseen_act = sorted(list(s_te_a - s_tr_a))
        act_ov_pct = 100.0 * pd.Series(act[te_idx].astype(str)).isin(s_tr_a).mean()
        act_desc = f"{act_ov_pct:.2f}% test rows in train activities (unseen={len(unseen_act)})"
    else:
        act_desc = "N/A"

    return {
        "Dataset": ds_name,
        "Feature_Rep": feat_rep,
        "Split_Protocol": split_id,
        "Train_Size": len(tr_idx),
        "Test_Size": len(te_idx),
        "Feature_Vector_Overlap_Rows": h_ov_rows,
        "Feature_Vector_Overlap_Pct": 100.0 * h_ov_rows / len(te_idx),
        "Host_Pair_Shared_Unique": len(s_tr_p & s_te_p),
        "Host_Pair_Overlap_Rows_Pct": 100.0 * p_ov_rows / len(te_idx),
        "Temporal_Overlap": temp_desc,
        "Attack_Family_Overlap": act_desc,
    }


def main():
    ensure_revision_dirs()
    splits = np.load("reports/JNCA_FINAL_VALIDATION/manifests/clean_split_indices.npz")

    print("[Phase 4/5] Loading BCCC + metadata & CICIDS2017 Friday + CIC-DDoS2019...")
    df_b = load_bccc_dataframe(extra_cols=["src_ip", "dst_ip", "timestamp", "activity"])
    y_b = np.where(df_b["label"] == "Benign", 0, 1)
    Xb_h2 = extract_harmonized_features(df_b, schema="bccc", mode="H2").astype(np.float32)
    bh_h2 = row_hashes(Xb_h2)
    b_pairs = make_canonical_host_pair(df_b["src_ip"], df_b["dst_ip"]).values
    b_ts = pd.to_datetime(df_b["timestamp"], errors="coerce")
    b_date = df_b["timestamp"].astype(str).str[:10].values
    b_act = df_b["activity"].fillna("UNKNOWN").astype(str).values

    z = zipfile.ZipFile("GeneratedLabelledFlows.zip")
    df_c = pd.read_csv(
        z.open("TrafficLabelling /Friday-WorkingHours-Afternoon-DDos.pcap_ISCX.csv"),
        encoding="latin1",
        low_memory=False,
    )
    df_c.columns = df_c.columns.str.strip()
    df_c = df_c.dropna(subset=["Label"]).reset_index(drop=True)
    y_c = np.where(df_c["Label"].str.strip().str.upper() == "BENIGN", 0, 1)
    Xc_h2 = extract_harmonized_features(df_c, schema="cicids2017", mode="H2").astype(np.float32)
    ch_h2 = row_hashes(Xc_h2)
    c_pairs = make_canonical_host_pair(df_c["Source IP"], df_c["Destination IP"]).values
    c_ts = pd.to_datetime(df_c["Timestamp"], dayfirst=True, errors="coerce")
    c_act = df_c["Label"].astype(str).str.strip().values

    # CIC-DDoS2019 H2 + labels
    dfs19 = []
    for p, fn in [("data/cicddos2019/Portmap.csv", "Portmap"), ("data/cicddos2019/UDPLag.csv", "UDPLag")]:
        d = pd.read_csv(p, usecols=lambda c: c.strip() in CIC_REQUIRED_COLS + ["Label"], low_memory=False)
        d.columns = d.columns.str.strip()
        dfs19.append(d)
    df19 = pd.concat(dfs19, ignore_index=True)
    y_19 = np.where(df19["Label"].astype(str).str.strip().str.upper() == "BENIGN", 0, 1)
    X19_h2 = extract_harmonized_features(df19, schema="cicddos2019", mode="H2").astype(np.float32)
    h19_h2 = row_hashes(X19_h2)

    # ---- PHASE 4: 5 Phenomena ----
    print("[Phase 4] Computing feature recurrence & label ambiguity across BCCC, CICIDS2017 Fri, CIC-DDoS2019...")
    amb_rows = [
        audit_label_ambiguity(bh_h2, y_b, df_b["label"].values, "BCCC-2024 (H2 28-feat)"),
        audit_label_ambiguity(ch_h2, y_c, df_c["Label"].astype(str).values, "CICIDS2017_Friday (H2 28-feat)"),
        audit_label_ambiguity(h19_h2, y_19, df19["Label"].astype(str).values, "CIC-DDoS2019_2File (H2 28-feat)"),
    ]
    df_amb = pd.DataFrame(amb_rows)
    df_amb.to_csv(rev_path("04_split_analysis", "LABEL_AMBIGUITY.csv"), index=False)
    df_amb[["Dataset", "Total_Flows", "Unique_H2_Vectors", "Repeated_Vector_Groups", "Redundant_Rows_Beyond_First_Pct", "Max_Duplicate_Cluster_Size", "P99_Duplicate_Cluster_Size"]].to_csv(
        rev_path("04_split_analysis", "FEATURE_VECTOR_RECURRENCE.csv"), index=False
    )

    # Host-pair recurrence & cluster distribution
    hp_rows = []
    for dname, prs, yy in [("BCCC-2024", b_pairs, y_b), ("CICIDS2017_Friday", c_pairs, y_c)]:
        g = pd.DataFrame({"p": prs, "y": yy}).groupby("p").agg(sz=("y", "size"), pos=("y", "sum"))
        hp_rows.append({
            "Dataset": dname,
            "Total_Flows": len(yy),
            "Unique_Host_Pairs": len(g),
            "Attack_Bearing_Host_Pairs": int((g["pos"] > 0).sum()),
            "Pure_Attack_Pairs": int((g["pos"] == g["sz"]).sum()),
            "Mixed_Label_Pairs": int(((g["pos"] > 0) & (g["pos"] < g["sz"])).sum()),
            "Benign_Bearing_Pairs": int(((g["sz"] - g["pos"]) > 0).sum()),
            "Median_Pair_Size": float(g["sz"].median()),
            "P95_Pair_Size": float(np.quantile(g["sz"], 0.95)),
            "Max_Pair_Size": int(g["sz"].max()),
            "Largest_Cluster_Flow_Pct": 100.0 * int(g["sz"].max()) / len(yy),
            "Top1_Attack_Pair_Share_Pct": 100.0 * int(g["pos"].max()) / max(int(yy.sum()), 1),
        })
    df_hp = pd.DataFrame(hp_rows)
    df_hp.to_csv(rev_path("04_split_analysis", "HOST_PAIR_RECURRENCE.csv"), index=False)

    # Construct S0..S5 exact splits on BCCC + Chronological on CICIDS Friday
    # S0 Full Random Stratified (70/15/15) + S0_Matched_80k
    b_idx = np.arange(len(df_b))
    s0_tr, s0_tmp = train_test_split_idx(b_idx, y_b, test_size=0.30, seed=42)
    s0_va, s0_te = train_test_split_idx(s0_tmp, y_b[s0_tmp], test_size=0.50, seed=42)
    s0_tr80k = splits["b_orig_tr80k"]

    # S1 Feature-Vector-Group Disjoint (StratifiedGroupKFold on bh_h2)
    sg_feat = list(StratifiedGroupKFold(n_splits=5).split(Xb_h2, y_b, groups=bh_h2))
    s1_te, s1_va = sg_feat[0][1], sg_feat[1][1]
    s1_tr = np.concatenate([sg_feat[2][1], sg_feat[3][1], sg_feat[4][1]])

    # S2 Undirected Host-Pair Disjoint (clean_split_indices b_grp_tr/va/te)
    s2_tr, s2_va, s2_te = splits["b_grp_tr"], splits["b_grp_va"], splits["b_grp_te"]

    # S3 Chronological 70/15/15
    b_ord = np.argsort(b_ts.fillna(pd.Timestamp("1970-01-01")).values, kind="mergesort")
    n_b = len(b_ord)
    s3_tr, s3_va, s3_te = b_ord[:int(0.70 * n_b)], b_ord[int(0.70 * n_b):int(0.85 * n_b)], b_ord[int(0.85 * n_b):]

    # S4 Day-4 Holdout
    s4_tr, s4_va, s4_te = splits["b_day4_tr"], splits["b_day4_va"], splits["b_day4_te"]

    # S5 Joint Feature + Host-Pair Connected Components + Chronological Feasibility
    comp_roots = build_union_find_components(bh_h2, b_pairs)
    comp_stats = pd.DataFrame({"c": comp_roots, "y": y_b}).groupby("c").agg(sz=("y", "size"), pos=("y", "sum")).sort_values("sz", ascending=False)
    giant_sz = int(comp_stats.iloc[0]["sz"])
    giant_pos = int(comp_stats.iloc[0]["pos"])

    # Also build Matched-80k outer train versions for S1, S2, S3, S4
    rng_m = np.random.RandomState(42)
    s1_tr80k = rng_m.choice(s1_tr, min(80000, len(s1_tr)), replace=False)
    s2_tr80k = rng_m.choice(s2_tr, min(80000, len(s2_tr)), replace=False)
    # Chronological matched-80k keeps last or uniform within Past Train
    s3_tr80k = np.sort(rng_m.choice(s3_tr, min(80000, len(s3_tr)), replace=False))
    s4_tr80k = rng_m.choice(s4_tr, min(80000, len(s4_tr)), replace=False)

    # Unified Dependence Table (S0..S4 + CICIDS S0 & Chronological + Dedup sensitivity)
    dep_rows = [
        compute_split_dependence_metrics("S0_Random_70_15_15", "BCCC-2024", "H2 (28-feat)", s0_tr, s0_te, bh_h2, b_pairs, b_ts, b_act),
        compute_split_dependence_metrics("S0_Random_Matched80k", "BCCC-2024", "H2 (28-feat)", s0_tr80k, s0_te, bh_h2, b_pairs, b_ts, b_act),
        compute_split_dependence_metrics("S1_FeatureVector_Disjoint", "BCCC-2024", "H2 (28-feat)", s1_tr, s1_te, bh_h2, b_pairs, b_ts, b_act),
        compute_split_dependence_metrics("S2_HostPair_Disjoint", "BCCC-2024", "H2 (28-feat)", s2_tr, s2_te, bh_h2, b_pairs, b_ts, b_act),
        compute_split_dependence_metrics("S3_Chronological_70_15_15", "BCCC-2024", "H2 (28-feat)", s3_tr, s3_te, bh_h2, b_pairs, b_ts, b_act),
        compute_split_dependence_metrics("S4_Day4_Holdout", "BCCC-2024", "H2 (28-feat)", s4_tr, s4_te, bh_h2, b_pairs, b_ts, b_act),
        compute_split_dependence_metrics("Dedup_Sensitivity_ExclConflict", "BCCC-2024", "H2 (28-feat)", splits["b_dedup_tr"], splits["b_dedup_te"], bh_h2, b_pairs, b_ts, b_act),
        compute_split_dependence_metrics("S0_Random_Matched80k", "CICIDS2017_Friday", "H2 (28-feat)", splits["c_orig_tr80k"], splits["c_orig_te"], ch_h2, c_pairs, c_ts, c_act),
    ]
    c_ord = pd.DataFrame({"ts": c_ts, "orig": np.arange(len(df_c))}).sort_values(["ts", "orig"])["orig"].values
    n_c = len(c_ord)
    ce_tr, ce_va, ce_te = c_ord[:int(0.65 * n_c)], c_ord[int(0.65 * n_c):int(0.80 * n_c)], c_ord[int(0.80 * n_c):]
    dep_rows.append(compute_split_dependence_metrics("S3_Chronological_65_15_20", "CICIDS2017_Friday", "H2 (28-feat)", ce_tr, ce_te, ch_h2, c_pairs, c_ts, c_act))
    df_dep = pd.DataFrame(dep_rows)
    df_dep.to_csv(rev_path("04_split_analysis", "UNIFIED_DEPENDENCE_TABLE.csv"), index=False)
    df_dep[["Dataset", "Split_Protocol", "Train_Size", "Test_Size", "Temporal_Overlap", "Attack_Family_Overlap"]].to_csv(
        rev_path("04_split_analysis", "TEMPORAL_AND_ATTACK_FAMILY_OVERLAP.csv"), index=False
    )

    # ---- PHASE 5: Strict-Split Stacking vs Base Learners (S0..S4 Full & Matched-80k) ----
    protocols = [
        ("S0_BCCC_Full", "Random Stratified (Full 490k)", s0_tr, s0_va, s0_te, "stratified", None, None, "BCCC"),
        ("S0_BCCC_Match80k", "Random Stratified (Matched 80k)", s0_tr80k, splits["b_orig_va"], splits["b_orig_te"], "stratified", None, None, "BCCC"),
        ("S1_BCCC_FeatDisjoint_Full", "Feature-Vector Disjoint (Full)", s1_tr, s1_va, s1_te, "group", bh_h2[s1_tr], None, "BCCC"),
        ("S1_BCCC_FeatDisjoint_Match80k", "Feature-Vector Disjoint (Matched 80k)", s1_tr80k, s1_va, s1_te, "group", bh_h2[s1_tr80k], None, "BCCC"),
        ("S2_BCCC_HostPair_Full", "Host-Pair Disjoint (Full)", s2_tr, s2_va, s2_te, "group", b_pairs[s2_tr], None, "BCCC"),
        ("S2_BCCC_HostPair_Match80k", "Host-Pair Disjoint (Matched 80k)", s2_tr80k, s2_va, s2_te, "group", b_pairs[s2_tr80k], None, "BCCC"),
        ("S3_BCCC_Chrono_Full", "Chronological Forward-OOF (Full)", s3_tr, s3_va, s3_te, "forward_time", None, np.arange(len(s3_tr)), "BCCC"),
        ("S3_BCCC_Chrono_Match80k", "Chronological Forward-OOF (Matched 80k)", s3_tr80k, s3_va, s3_te, "forward_time", None, np.arange(len(s3_tr80k)), "BCCC"),
        ("S4_BCCC_Day4_Holdout", "Capture-Day 4 Holdout (Days 1-3 Train/Val -> Day 4 Test)", s4_tr, s4_va, s4_te, "group", b_pairs[s4_tr], None, "BCCC"),
        ("S4_BCCC_Day4_Match80k", "Capture-Day 4 Holdout (Matched 80k)", s4_tr80k, s4_va, s4_te, "group", b_pairs[s4_tr80k], None, "BCCC"),
    ]

    all_res = []
    dep_lookup = df_dep.set_index("Split_Protocol")
    for pid, desc, tr_i, va_i, te_i, oof_m, oof_g, oof_t, dom in protocols:
        t0 = time.perf_counter()
        print(f"[Phase 5] Fitting 5 models on {pid} (Train={len(tr_i):,}, Val={len(va_i):,}, Test={len(te_i):,})...")
        # Compute exact Tr-Te feature & host-pair overlap for this protocol
        fov_pct = 100.0 * float(pd.Series(bh_h2[te_i]).isin(set(bh_h2[tr_i])).mean())
        pov_pct = 100.0 * float(pd.Series(b_pairs[te_i]).isin(set(b_pairs[tr_i])).mean())
        res_list = fit_all_models_on_split(
            Xb_h2.iloc[tr_i], y_b[tr_i],
            Xb_h2.iloc[va_i], y_b[va_i],
            Xb_h2.iloc[te_i], y_b[te_i],
            oof_mode=oof_m, oof_groups=oof_g, oof_time=oof_t, seed=42
        )
        el = time.perf_counter() - t0
        for r in res_list:
            all_res.append({
                "Protocol_ID": pid,
                "Description": desc,
                "Dataset": "BCCC-2024",
                "Features": "H2 (28)",
                "Train_Size": len(tr_i),
                "Val_Size": len(va_i),
                "Test_Size": len(te_i),
                "Feat_Overlap_Pct": fov_pct,
                "HostPair_Overlap_Pct": pov_pct,
                "Protocol_Runtime_s": round(el, 2),
                **r,
            })

    # CICIDS Friday S0 & S3 Chronological
    c_tr80, c_va, c_te = splits["c_orig_tr80k"], splits["c_orig_va"], splits["c_orig_te"]
    for pid, desc, tr_i, va_i, te_i, oof_m, oof_t in [
        ("S0_CICIDS_Fri_Match80k", "CICIDS Friday Random (80k)", c_tr80, c_va, c_te, "stratified", None),
        ("S3_CICIDS_Fri_Chrono", "CICIDS Friday Chronological (65/15/20)", ce_tr, ce_va, ce_te, "forward_time", np.arange(len(ce_tr))),
    ]:
        print(f"[Phase 5] Fitting 5 models on {pid} (Train={len(tr_i):,}, Test={len(te_i):,})...")
        fov_pct = 100.0 * float(pd.Series(ch_h2[te_i]).isin(set(ch_h2[tr_i])).mean())
        pov_pct = 100.0 * float(pd.Series(c_pairs[te_i]).isin(set(c_pairs[tr_i])).mean())
        res_list = fit_all_models_on_split(
            Xc_h2.iloc[tr_i], y_c[tr_i],
            Xc_h2.iloc[va_i], y_c[va_i],
            Xc_h2.iloc[te_i], y_c[te_i],
            oof_mode=oof_m, oof_time=oof_t, seed=42
        )
        for r in res_list:
            all_res.append({
                "Protocol_ID": pid,
                "Description": desc,
                "Dataset": "CICIDS2017_Friday",
                "Features": "H2 (28)",
                "Train_Size": len(tr_i),
                "Val_Size": len(va_i),
                "Test_Size": len(te_i),
                "Feat_Overlap_Pct": fov_pct,
                "HostPair_Overlap_Pct": pov_pct,
                "Protocol_Runtime_s": np.nan,
                **r,
            })

    df_splits = pd.DataFrame(all_res)
    df_splits.to_csv(rev_path("04_split_analysis", "STACKING_STRICT_SPLIT_RESULTS.csv"), index=False)

    # CatBoost vs Stacking focused comparison at Default 0.50 & Val_Calibrated
    c_vs_s = df_splits[(df_splits["Model"].isin(["CatBoost", "Stacking"])) & (df_splits["Threshold_Mode"].isin(["Default_0.50", "Val_Calibrated"]))].copy()
    c_vs_s.to_csv(rev_path("04_split_analysis", "CATBOOST_VS_STACKING.csv"), index=False)

    # Plots: Strict split comparison (Full vs Matched-80k, CatBoost vs Stacking vs RF vs XGB vs Voting)
    plt.rcParams.update({"font.family": "serif", "font.size": 9.5, "axes.grid": True, "grid.alpha": 0.25})
    fig, axes = plt.subplots(1, 2, figsize=(12.0, 4.4))
    sub50 = df_splits[(df_splits["Threshold_Mode"] == "Default_0.50") & (df_splits["Dataset"] == "BCCC-2024")]
    full_pids = ["S0_BCCC_Full", "S1_BCCC_FeatDisjoint_Full", "S2_BCCC_HostPair_Full", "S3_BCCC_Chrono_Full", "S4_BCCC_Day4_Holdout"]
    m80_pids = ["S0_BCCC_Match80k", "S1_BCCC_FeatDisjoint_Match80k", "S2_BCCC_HostPair_Match80k", "S3_BCCC_Chrono_Match80k", "S4_BCCC_Day4_Match80k"]
    x_lbls = ["S0\nRandom", "S1\nFeat-Disj", "S2\nHost-Pair", "S3\nChrono", "S4\nDay-4"]
    models_plot = [("CatBoost", "#1f77b4", "-o"), ("RandomForest", "#2ca02c", "--s"), ("XGBoost", "#ff7f0e", "-.^"), ("Stacking", "#b22222", "-D")]

    for ax, plist, title in [
        (axes[0], full_pids, "(a) BCCC Full Outer Train (~420k-490k)"),
        (axes[1], m80_pids, "(b) BCCC Matched Training Size (80,000 flows)"),
    ]:
        for mname, col, fmt in models_plot:
            vals = [sub50[(sub50["Protocol_ID"] == pid) & (sub50["Model"] == mname)]["attack_f1"].iloc[0] * 100 for pid in plist]
            ax.plot(range(len(plist)), vals, fmt, color=col, lw=1.8, markersize=6, label=mname)
        ax.set_xticks(range(len(plist)))
        ax.set_xticklabels(x_lbls)
        ax.set_ylim(-4, 105)
        ax.set_ylabel("BCCC Attack F1 (%) [tau=0.50]")
        ax.set_title(title)
        ax.legend(loc="lower left", fontsize=8.0)
    fig.tight_layout()
    save_fig_multi(fig, "fig07_catboost_vs_stacking_strict_splits")
    plt.close(fig)

    # Recurrence bar plot
    fig, ax = plt.subplots(figsize=(9.2, 4.2))
    dep_b = df_dep[df_dep["Dataset"] == "BCCC-2024"].copy()
    x = np.arange(len(dep_b))
    w = 0.35
    ax.bar(x - w / 2, dep_b["Feature_Vector_Overlap_Pct"], width=w, color="#1f4e79", label="Test rows matching Train feature vector (%)")
    ax.bar(x + w / 2, dep_b["Host_Pair_Overlap_Rows_Pct"], width=w, color="#d95f02", label="Test rows sharing Train host pair (%)")
    ax.set_xticks(x)
    ax.set_xticklabels([s.replace("_", "\n") for s in dep_b["Split_Protocol"]], fontsize=7.5)
    ax.set_ylim(0, 118)
    ax.set_ylabel("Test Row Overlap (%)")
    ax.set_title("Feature-Vector vs. Undirected Host-Pair Overlap Across BCCC Split Protocols")
    ax.legend(loc="upper right", fontsize=8.0)
    fig.tight_layout()
    save_fig_multi(fig, "fig08_recurrence_overlap_protocols")
    plt.close(fig)

    # Reports
    feas_md = [
        "# Split Feasibility Report (Protocols S0-S5 & Cross-Domain Constraints)",
        "",
        "1. **S2 Undirected Host-Pair Disjointness on CICIDS2017 Friday (`NOT FEASIBLE`):** Verified directly from `TrafficLabelling /Friday-WorkingHours-Afternoon-DDos.pcap_ISCX.csv`: all **128,027** DDoS attack flows occur across **`1`** unique undirected host pair (`Top1_Attack_Pair_Share_Pct = 100.00%`). Any host-pair-disjoint train/test split therefore places 100% of attacks on one side and 0% on the other.",
        f"2. **S5 Joint Feature-Vector AND Host-Pair Disjointness via Bipartite Connected Components on BCCC (`INFEASIBLE FOR NON-DEGENERATE SPLIT`):** Union-Find over shared H2 feature hashes OR shared host pairs collapses **`{giant_sz:,}` flows ({100*giant_sz/len(df_b):.2f}%)** and **`{giant_pos:,}` attacks ({100*giant_pos/y_b.sum():.2f}%)** into a single giant component linked by recurring common/handshake vectors.",
        "3. **Matched-Size vs. Full-Train Separation:** Comparing Matched-80k (`S0_BCCC_Match80k`..`S4_BCCC_Day4_Match80k`) against full-train protocols isolates genuine split-protocol shifts from training sample-size reductions.",
    ]
    with open(rev_path("04_split_analysis", "SPLIT_FEASIBILITY_REPORT.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(feas_md) + "\n")

    sub_cat_stk = df_splits[(df_splits["Threshold_Mode"] == "Default_0.50") & (df_splits["Model"].isin(["CatBoost", "Stacking"]))][
        ["Protocol_ID", "Model", "Train_Size", "Test_Size", "Feat_Overlap_Pct", "HostPair_Overlap_Pct", "attack_f1", "recall", "fpr", "roc_auc"]
    ]
    dep_md = [
        "# Data Dependence & Strict-Split Stacking Validation Report (Phases 4 & 5)",
        "",
        "## 1. Label Ambiguity & Feature-Vector Recurrence",
        "",
        df_to_md(df_amb),
        "",
        "## 2. Host-Pair Cluster Concentration",
        "",
        df_to_md(df_hp),
        "",
        "## 3. Unified Five-Phenomena Overlap Summary",
        "",
        df_to_md(df_dep[["Dataset", "Split_Protocol", "Train_Size", "Test_Size", "Feature_Vector_Overlap_Pct", "Host_Pair_Overlap_Rows_Pct", "Temporal_Overlap", "Attack_Family_Overlap"]]),
        "",
        "## 4. Actual Stacking vs. CatBoost Across Strict Splits (`tau = 0.50`)",
        "",
        df_to_md(sub_cat_stk.round(4)),
    ]
    with open(rev_path("04_split_analysis", "DATA_DEPENDENCE_REPORT.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(dep_md) + "\n")

    # Register key Stacking & CatBoost strict split rows in MASTER_EXPERIMENT_REGISTRY
    reg_rows = []
    for _, r in df_splits[df_splits["Threshold_Mode"].isin(["Default_0.50", "Val_Calibrated"])].iterrows():
        if r["Model"] not in ("Stacking", "CatBoost"):
            continue
        reg_rows.append({
            "Experiment_ID": f"REV_SPLIT_{r['Protocol_ID']}_{r['Model']}_{r['Threshold_Mode']}",
            "Status_Tag": "Revised_New",
            "Category": "Strict_Split_Stacking" if r["Model"] == "Stacking" else "Strict_Split_CatBoost",
            "Model": r["Model"],
            "Checkpoint_ID": "Fit_In_Phase5 (seed=42)",
            "Training_Dataset": r["Dataset"],
            "Validation_Dataset": f"{r['Dataset']} Val",
            "Test_Dataset": f"{r['Dataset']} Test ({r['Protocol_ID']})",
            "Classification_Task": "Binary (Benign=0 vs Attack/Suspicious=1)",
            "Label_Mapping": "Benign=0, Attack/Suspicious=1",
            "Feature_Representation": "H2",
            "Num_Features": 28,
            "Outer_Split_Protocol": r["Description"],
            "Inner_CV_Protocol": r["OOF_Strategy"] if r["Model"] == "Stacking" else "N/A",
            "Train_Size": int(r["Train_Size"]),
            "Val_Size": int(r["Val_Size"]),
            "Test_Size": int(r["Test_Size"]),
            "Test_Population_Description": r["Protocol_ID"],
            "Threshold": f"{r['Threshold']:.2f} ({r['Threshold_Mode']})",
            "Calibration_Method": "None",
            "Random_Seed": 42,
            "Accuracy": f"{r['accuracy']:.6f}",
            "Attack_Precision": f"{r['precision']:.6f}",
            "Attack_Recall": f"{r['recall']:.6f}",
            "Attack_F1": f"{r['attack_f1']:.6f}",
            "Macro_F1": f"{r['macro_f1']:.6f}",
            "Balanced_Accuracy": f"{r['balanced_accuracy']:.6f}",
            "FPR": f"{r['fpr']:.6f}",
            "ROC_AUC": f"{r['roc_auc']:.6f}",
            "Average_Precision": f"{r['average_precision']:.6f}",
            "Feature_Vector_Overlap_Pct": f"{r['Feat_Overlap_Pct']:.2f}",
            "Host_Pair_Overlap_Pct": f"{r['HostPair_Overlap_Pct']:.2f}",
            "Source_Artifact": "reports/JNCA_REVISION/04_split_analysis/STACKING_STRICT_SPLIT_RESULTS.csv",
            "Reproducibility_Status": "Executed in revision (seed=42)",
            "Notes": f"OOF_Overlap={r['OOF_Overlap']}",
        })
    append_registry_rows(reg_rows)
    print("[OK] Phase 4 & Phase 5 COMPLETE.")


def train_test_split_idx(idx, y, test_size, seed):
    from sklearn.model_selection import train_test_split
    return train_test_split(idx, test_size=test_size, stratify=y, random_state=seed)


if __name__ == "__main__":
    main()
