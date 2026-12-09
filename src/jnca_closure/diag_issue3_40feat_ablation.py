"""
Issue 3 Controlled Ablation & ROC/PR Verification:
Eliminates unsupported causal attribution regarding XGBoost by running a controlled
leave-one-base-learner-out and subset ablation on the historical 40-feature BCCC pipeline
plus direct embedded/standalone predictions across all 2,830,743 CICIDS2017 flows.
"""

import glob
import json
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score, roc_curve
from sklearn.model_selection import StratifiedKFold, train_test_split
from catboost import CatBoostClassifier
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier

from src.jnca_revision.utils import compute_all_binary_metrics, df_to_md, save_fig_multi

OUT_DIR = Path("reports/JNCA_FINAL_REVIEWER_CLOSURE/03_AUC_VERIFICATION")
FIG_DIR = OUT_DIR / "figures"
OUT_DIR.mkdir(parents=True, exist_ok=True)
FIG_DIR.mkdir(parents=True, exist_ok=True)


def run_ablation():
    print("[Issue 3] Running controlled 40-feature base-learner removal ablation...")
    stk = joblib.load("checkpoints/cross_dataset/common_stacking.pkl")
    imputer = joblib.load("checkpoints/cross_dataset/common_imputer.pkl")
    feats = joblib.load("checkpoints/cross_dataset/common_features_list.pkl")
    feats_df = pd.read_csv("reports/JNCA_REVISION/01_auc_investigation/CLASS_MAPPING_AUDIT.csv") if False else None
    summary_df = pd.read_csv("reports/cross_dataset/common_feature_summary.csv")
    bccc_40 = summary_df["BCCC"].tolist()
    cic_to_bccc = dict(zip(summary_df["CICIDS"], summary_df["BCCC"]))

    # Load saved CICIDS2017 2.83M 40-feat predictions from Phase 1
    npz_cic = np.load("reports/JNCA_REVISION/predictions/cicids2017_40feat_scores.npz")
    y_cic = npz_cic["y_true"]
    p_cic_stk = npz_cic["p_stacking"]
    p_cic_rf = npz_cic["p_rf_emb"]
    p_cic_xgb = npz_cic["p_xgb_emb"]
    p_cic_cat = npz_cic["p_cat_emb"]

    # Wait: cicids2017_40feat_scores.npz stores scalar p_att_susp = P(Attack) + P(Suspicious) = 1 - P(Benign).
    # For re-weighting 2-learner Stacking meta-LR exactly from 9-col probabilities, we need 3-class probabilities
    # of RF, XGB, CAT on BCCC Train (OOF), BCCC Test, and CICIDS2017 All 2.83M.
    df_b = pd.read_csv("merged_CSVs.csv", usecols=bccc_40 + ["label"], low_memory=False)
    df_b = df_b[df_b["label"] != "label"].copy().reset_index(drop=True)
    for col in ["delta_start", "handshake_duration"]:
        if col in df_b.columns:
            df_b[col] = pd.to_numeric(df_b[col].replace("not a complete handshake", np.nan), errors="coerce")
    class_map = {"Attack": 0, "Benign": 1, "Suspicious": 2}
    y_b = df_b["label"].map(class_map).values
    X_b = df_b[bccc_40]
    del df_b

    X_tr, X_tmp, y_tr, y_tmp = train_test_split(X_b, y_b, test_size=0.30, stratify=y_b, random_state=42)
    _, X_te, _, y_te = train_test_split(X_tmp, y_tmp, test_size=0.50, stratify=y_tmp, random_state=42)
    del X_b, X_tmp, y_tmp
    X_tr = X_tr.apply(pd.to_numeric, errors="coerce").replace([np.inf, -np.inf], np.nan)
    X_te = X_te.apply(pd.to_numeric, errors="coerce").replace([np.inf, -np.inf], np.nan)
    X_tr_p = imputer.transform(X_tr).astype(np.float32)
    X_te_p = imputer.transform(X_te).astype(np.float32)
    del X_tr, X_te

    # Recover exact embedded estimator configs inside common_stacking.pkl
    rf_emb = stk.named_estimators_["rf"]
    xgb_emb = stk.named_estimators_["xgb"]
    cat_emb = stk.named_estimators_["cat"]
    if hasattr(rf_emb, "n_jobs"):
        rf_emb.n_jobs = 1
    if hasattr(xgb_emb, "n_jobs"):
        xgb_emb.n_jobs = 1

    # BCCC Test base 3-class probabilities
    pb_te = {
        "rf": rf_emb.predict_proba(X_te_p),
        "xgb": xgb_emb.predict_proba(X_te_p),
        "cat": cat_emb.predict_proba(X_te_p),
    }

    # Build 3-fold OOF matrix on X_tr_p using identical clones of common_stacking base estimators
    rf_p = {k: v for k, v in rf_emb.get_params().items() if k != "n_jobs"}
    rf_p["n_jobs"] = 4
    xgb_p = {k: v for k, v in xgb_emb.get_params().items() if k != "n_jobs"}
    xgb_p["n_jobs"] = 4
    cat_p = cat_emb.get_params()

    skf = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)
    oof_dict = {k: np.zeros((len(y_tr), 3), dtype=np.float32) for k in ["rf", "xgb", "cat"]}
    print("  [Issue 3] Computing 3-fold OOF 3-class probs on 40-feat BCCC Train for ablation meta-LR...", flush=True)
    for fi, (ti, vi) in enumerate(skf.split(X_tr_p, y_tr), 1):
        print(f"    Fold {fi}/3...", flush=True)
        m_r = RandomForestClassifier(**rf_p).fit(X_tr_p[ti], y_tr[ti]); m_r.n_jobs = 1
        m_x = XGBClassifier(**xgb_p).fit(X_tr_p[ti], y_tr[ti]); m_x.n_jobs = 1
        m_c = CatBoostClassifier(**cat_p).fit(X_tr_p[ti], y_tr[ti])
        oof_dict["rf"][vi] = m_r.predict_proba(X_tr_p[vi])
        oof_dict["xgb"][vi] = m_x.predict_proba(X_tr_p[vi])
        oof_dict["cat"][vi] = m_c.predict_proba(X_tr_p[vi])
    del X_tr_p, X_te_p

    # Load CICIDS2017 2.83M in streaming chunks for exact 3-class base probabilities
    csv_files = sorted(glob.glob("data/cicids2017/MachineLearningCVE/*.csv"))
    p_cic_3 = {"rf": [], "xgb": [], "cat": []}
    y_cic_chk = []
    print("  [Issue 3] Streaming CICIDS2017 2.83M 3-class base probabilities...", flush=True)
    for fp in csv_files:
        dfc = pd.read_csv(fp, skipinitialspace=True, encoding="cp1252", encoding_errors="replace", low_memory=False)
        dfc.columns = dfc.columns.str.strip()
        lbl_col = "Label" if "Label" in dfc.columns else dfc.columns[-1]
        dfc = dfc.rename(columns=cic_to_bccc).dropna(subset=[lbl_col])
        y_cic_chk.append(np.where(dfc[lbl_col].astype(str).str.strip().str.upper() == "BENIGN", 0, 1))
        Xc_df = dfc[bccc_40].apply(pd.to_numeric, errors="coerce").replace([np.inf, -np.inf], np.nan)
        Xc_arr = imputer.transform(Xc_df).astype(np.float32)
        p_cic_3["rf"].append(rf_emb.predict_proba(Xc_arr))
        p_cic_3["xgb"].append(xgb_emb.predict_proba(Xc_arr))
        p_cic_3["cat"].append(cat_emb.predict_proba(Xc_arr))
        del dfc, Xc_df, Xc_arr
    y_cic_chk = np.concatenate(y_cic_chk)
    assert np.array_equal(y_cic_chk, y_cic), "CICIDS2017 label order mismatch!"
    for k in p_cic_3:
        p_cic_3[k] = np.vstack(p_cic_3[k])

    yb_bin = np.where(y_te == 1, 0, 1)

    combos = [
        ("Single_RF_Embedded", ["rf"], "Single"),
        ("Single_XGB_Embedded", ["xgb"], "Single"),
        ("Single_CatBoost_Embedded", ["cat"], "Single"),
        ("Ablation_NoXGB_Stacking_RF+CAT", ["rf", "cat"], "Stacking_MetaLR"),
        ("Ablation_NoCAT_Stacking_RF+XGB", ["rf", "xgb"], "Stacking_MetaLR"),
        ("Ablation_NoRF_Stacking_XGB+CAT", ["xgb", "cat"], "Stacking_MetaLR"),
        ("Ablation_RefitAll_Stacking_RF+XGB+CAT", ["rf", "xgb", "cat"], "Stacking_MetaLR"),
        ("Ablation_NoXGB_SoftVoting_RF+CAT", ["rf", "cat"], "SoftVoting"),
        ("Full_Frozen_common_stacking_pkl", ["rf", "xgb", "cat"], "Frozen_Checkpoint"),
    ]

    rows = []
    roc_curves_data = {}
    for name, keys, mode in combos:
        if mode == "Single":
            pb_3 = pb_te[keys[0]]
            pc_3 = p_cic_3[keys[0]]
        elif mode == "SoftVoting":
            pb_3 = sum(pb_te[k] for k in keys) / len(keys)
            pc_3 = sum(p_cic_3[k] for k in keys) / len(keys)
        elif mode == "Stacking_MetaLR":
            Z_tr = np.hstack([oof_dict[k] for k in keys])
            Z_bte = np.hstack([pb_te[k] for k in keys])
            Z_cte = np.hstack([p_cic_3[k] for k in keys])
            meta_sub = LogisticRegression(max_iter=1000).fit(Z_tr, y_tr)
            pb_3 = meta_sub.predict_proba(Z_bte)
            pc_3 = meta_sub.predict_proba(Z_cte)
        else:
            pb_3 = stk.final_estimator_.predict_proba(np.hstack([pb_te["rf"], pb_te["xgb"], pb_te["cat"]]))
            pc_3 = stk.final_estimator_.predict_proba(np.hstack([p_cic_3["rf"], p_cic_3["xgb"], p_cic_3["cat"]]))

        pb_bin_score = np.clip(1.0 - pb_3[:, 1], 0.0, 1.0)
        pc_bin_score = np.clip(1.0 - pc_3[:, 1], 0.0, 1.0)
        pb_pred = np.where(np.argmax(pb_3, axis=1) == 1, 0, 1)
        pc_pred = np.where(np.argmax(pc_3, axis=1) == 1, 0, 1)

        mb = compute_all_binary_metrics(yb_bin, pb_pred, pb_bin_score)
        mc = compute_all_binary_metrics(y_cic, pc_pred, pc_bin_score)

        rows.append({
            "Model_Config": name,
            "Mode": mode,
            "Base_Learners": "+".join(keys),
            "BCCC_Internal_ROC_AUC": mb["roc_auc"],
            "BCCC_Internal_Recall": mb["recall"],
            "CICIDS_2.83M_ROC_AUC": mc["roc_auc"],
            "CICIDS_2.83M_AP": mc["average_precision"],
            "CICIDS_2.83M_Recall_Argmax": mc["recall"],
            "CICIDS_2.83M_FPR_Argmax": mc["fpr"],
            "CICIDS_Med_Score_Pos": float(np.median(pc_bin_score[y_cic == 1])),
            "CICIDS_Med_Score_Neg": float(np.median(pc_bin_score[y_cic == 0])),
        })
        if name in ["Single_RF_Embedded", "Single_XGB_Embedded", "Single_CatBoost_Embedded", "Ablation_NoXGB_Stacking_RF+CAT", "Full_Frozen_common_stacking_pkl"]:
            roc_curves_data[name] = pc_bin_score

    # Meta-LR coefficients inspection from frozen common_stacking.pkl
    meta = stk.final_estimator_
    col_names = [f"{b}_P({c})" for b in ["RF", "XGB", "CAT"] for c in ["Attack", "Benign", "Suspicious"]]
    coef_df = pd.DataFrame(meta.coef_, columns=col_names, index=["Class0_Attack", "Class1_Benign", "Class2_Suspicious"])
    coef_df["Intercept"] = meta.intercept_
    coef_df.to_csv(OUT_DIR / "COMMON_STACKING_META_WEIGHTS.csv")

    df_ab = pd.DataFrame(rows)
    df_ab.to_csv(OUT_DIR / "STACKING_ABLATION_40FEAT.csv", index=False)

    # Generate crisp publication figures (ROC, PR, Density) without causal overclaims
    plt.rcParams.update({"font.family": "serif", "font.size": 9.5, "axes.grid": True, "grid.alpha": 0.25})
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.6))
    palette = {
        "Full_Frozen_common_stacking_pkl": ("Full Stacking (RF+XGB+CAT)", "#d62728", "-", 2.1),
        "Single_XGB_Embedded": ("XGBoost (Embedded)", "#9467bd", "--", 1.7),
        "Single_RF_Embedded": ("Random Forest (Embedded)", "#1f77b4", "-.", 1.6),
        "Single_CatBoost_Embedded": ("CatBoost (Embedded)", "#2ca02c", ":", 1.8),
        "Ablation_NoXGB_Stacking_RF+CAT": ("Ablation Stacking (RF+CAT, no XGB)", "#ff7f0e", "-", 1.9),
    }
    for k, (lbl, col, ls, lw) in palette.items():
        sc = roc_curves_data[k]
        fpr, tpr, _ = roc_curve(y_cic, sc)
        auc_v = roc_auc_score(y_cic, sc)
        axes[0].plot(fpr, tpr, color=col, linestyle=ls, linewidth=lw, label=f"{lbl} (AUC={auc_v:.3f})")
        prec, rec, _ = precision_recall_curve(y_cic, sc)
        ap_v = average_precision_score(y_cic, sc)
        axes[1].plot(rec, prec, color=col, linestyle=ls, linewidth=lw, label=f"{lbl} (AP={ap_v:.3f})")
    axes[0].plot([0, 1], [0, 1], "k:", linewidth=1.0, label="Random Chance (AUC=0.500)")
    axes[0].set_xlabel("False Positive Rate")
    axes[0].set_ylabel("True Positive Rate")
    axes[0].set_title("(a) Zero-Shot ROC on CICIDS2017 (N=2,830,743)")
    axes[0].legend(loc="lower right", fontsize=7.6)

    prev = float(y_cic.mean())
    axes[1].axhline(prev, color="k", linestyle=":", linewidth=1.0, label=f"No-Skill Baseline ({prev:.3f})")
    axes[1].set_xlabel("Recall")
    axes[1].set_ylabel("Precision")
    axes[1].set_title("(b) Zero-Shot Precision-Recall on CICIDS2017")
    axes[1].legend(loc="upper right", fontsize=7.6)
    plt.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(FIG_DIR / f"fig_issue3_40feat_ablation_roc_pr.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig)

    print("=== Controlled 40-Feature Ablation Results ===")
    print(df_to_md(df_ab))
    print("=== Meta-LR Weights ===")
    print(coef_df.round(4).to_string())


if __name__ == "__main__":
    run_ablation()
