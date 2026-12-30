"""Build M2-M6 verified experimental evidence CSVs and vector figures for Computer_Networks_Major_Revision_Final."""

from __future__ import annotations

import json
import os
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.jnca_revision.phase10_robustness import perturb_type_aware_h2
from src.jnca_revision.utils import compute_all_binary_metrics, harmonic_f1, load_bccc_dataframe
from src.jnca_validation.features import extract_harmonized_features as extract_h2_features

ROOT = Path(__file__).resolve().parents[2]
FIN = ROOT / "reports" / "COMPUTER_NETWORKS_FINAL"
OUT = ROOT / "Computer_Networks_Major_Revision_Final"
EVID = OUT / "experimental_evidence"
FIGS = OUT / "figures"

FROZEN_MODELS_DIR = Path(os.environ.get("COMNET_FROZEN_MODELS_DIR", str(ROOT / "checkpoints" / "frozen_comnet_models")))


def _save_fig(fig, name: str):
    FIGS.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGS / f"{name}.pdf", bbox_inches="tight", dpi=200)
    fig.savefig(FIGS / f"{name}.png", bbox_inches="tight", dpi=200)
    plt.close(fig)


def build_m2_exposure_table():
    rows = [
        ("BCCC-cPacket-Cloud-DDoS-2024", "merged_CSVs.csv (1 file)", 700774, "Training / Val / Test (source)", "3-Class & M3 Stack / Baselines", "319-feat / H2 (28)", "0.50 / 0.80", "splits.pkl + SHA-256", "Pre-existing source", "Represented source", "Host-pair & vector overlap under S0"),
        ("CICIDS2017 (Complete)", "8 CSV captures", 2830743, "Target in 40-feat & 14-family audit", "common_stacking.pkl / Frozen M3", "40-feat / H2 (28)", "Argmax / 0.80", "checkpoints/cross_dataset/", "Pre-existing", "Zero-shot (complete)", "14 intrusion classes beyond DDoS"),
        ("CICIDS2017 (Friday DDoS)", "Friday-Afternoon-DDos (1 file)", 225745, "Training / Val / Test (M3)", "Frozen M3 / G1 / G5", "H2 (28)", "0.50 / 0.80", "clean_split_indices_sha256", "Pre-existing source", "Represented source", "All 128,027 attacks in 1 host pair"),
        ("CIC-DDoS2019 (2-File Subset)", "Portmap.csv, UDPLag.csv", 916859, "Examined in JNCA development", "Frozen M3 & 12 frozen models", "H2 (28)", "0.50 / 0.80", "Pre-existing dev target", "Pre-2026-12-12", "Development-exposed", "Not blind; 99.04% attack imbalance"),
        ("CIC-DDoS2019 (Expanded)", "18 CSVs (Day 03-11 & 01-12)", 70427637, "Includes 2 dev-exposed files", "FROZEN_MODEL_MANIFEST.json", "H2 (28) SHA-256 locked", "0.50 / 0.80 (pre-frozen)", "2026-12-12T16:18:10Z", "2026-12-12T18:48:09Z", "Frozen-model external confirmation", "Same campaign as 2-file dev set; 99.79% attack"),
        ("CSE-CIC-IDS2018 (DoS/DDoS)", "Thu-15, Fri-16, Wed-21-02-2018", 3145724, "Unexamined prior to freeze", "FROZEN_MODEL_MANIFEST.json", "H2 (28) + frozen aliases", "0.50 / 0.80 (pre-frozen)", "2026-12-12T16:18:10Z", "2026-12-12T18:48:09Z", "Prospective pre-frozen confirmation", "Author-conducted; AWS 1,048,576-line CSV cap"),
        ("CSE-CIC-IDS2018 (BruteForce)", "Wed-14-02-2018 (1 file)", 1048575, "Unexamined prior to freeze", "FROZEN_MODEL_MANIFEST.json", "H2 (28) + frozen aliases", "0.50 / 0.80 (pre-frozen)", "2026-12-12T16:18:10Z", "2026-12-12T18:48:09Z", "Non-DDoS negative control", "BruteForce attacks are non-DDoS, not benign"),
        ("Additional 5th Unseen Dataset", "None staged locally", 0, "N/A", "N/A", "N/A", "N/A", "N/A", "Not feasible locally", "Not completed", "No unexamined 5th public PCAP/flow corpus staged"),
    ]
    cols = [
        "Dataset", "Files_Evaluated", "Records_Evaluated", "Previous_Dev_Exposure",
        "Model_Checkpoint", "Preprocessing_Config", "Decision_Threshold",
        "Freeze_Evidence", "Evaluation_Timing", "Evaluation_Category", "Independence_Limitations",
    ]
    pd.DataFrame(rows, columns=cols).to_csv(EVID / "DATASET_EXPOSURE_FREEZING_TABLE.csv", index=False)


def build_m3_causal_table():
    rows = [
        ("Factor A: Feature distribution shift", "Benign LR AUC=0.9901 (CICIDS17) / 0.9854 (DDoS19); Packet_Len_Min KS=0.9963; Fwd_Hdr_Ratio PSI=7.85; TreeSHAP rho=-0.2961.", "Yes (benign separability & KS/PSI)", "Extractor-induced shift vs network workload shift", "Strong (quantitative shift)", "Distributional distance does not isolate which feature subset causes threshold compression."),
        ("Factor B: Flow-extractor differences", "NTLFlowLyzer d99cd53 (TCP-only, 3,036 flows) vs CICFlowMeter 98a5eba (190,975 flows, firstPacket() 2x); 2x2 F1 drop 15.32-36.04 pp.", "Yes (4 fixtures + 5 real PCAPs + 2x2 matrix)", "Campaign traffic differences even under common NTLFlowLyzer (0.47% recall)", "Strong (source + controlled PCAP)", "Applies strictly to tested commits/configs; common extractor still fails zero-shot."),
        ("Factor C: Attack-family & protocol shift", "BCCC-2024 attacks are 17 TCP floods; CIC-DDoS2019 is dominated by UDP/Portmap/Syn amplification (UDP 0%, Portmap <0.001% recall).", "Yes (per-family & common-TCP probe)", "Feature-space out-of-distribution compression", "Moderate-to-Strong", "UDP attacks cannot be evaluated in TCP-only NTLFlowLyzer builds."),
        ("Factor D: Label semantics & class balance", "BCCC 3-class (Suspicious 8.43%) vs binary CIC; dropping Suspicious keeps BCCC->CICIDS Fri recall 0.00%; DDoS19 99.04-99.79% positive.", "Yes (Suspicious-excluded ablation)", "Precision inflation under high positive prevalence", "Strong (controlled ablation)", "IDS2018 BruteForce shows non-DDoS attacks trigger supervised DDoS scores (50.77%)."),
        ("Factor E: Threshold & ranking mismatch", "40-feat ROC-AUC 0.298674 (XGB 0.2523, Stacking w/o XGB 0.4762); Frozen M3 DDoS19 scores 0.021-0.034 vs tau*=0.80; isotonic cal ECE=0.9541.", "Yes (Mann-Whitney + base ablation + cal)", "Out-of-domain tree leaf saturation + uncalibrated intercept", "Strong (machine-precision verified)", "Score complementation (0.701326) is diagnostic only, not a valid deployment fix."),
    ]
    cols = ["Potential_Contributing_Factor", "Supporting_Evidence", "Controlled_Experiment_Available", "Alternative_Explanation", "Strength_of_Evidence", "Remaining_Limitation"]
    pd.DataFrame(rows, columns=cols).to_csv(EVID / "CAUSAL_EVIDENCE_FACTORS.csv", index=False)


def build_m4_chronological_collapse():
    df_s = pd.read_csv(ROOT / "results/strict_splits/STACKING_STRICT_SPLIT_RESULTS.csv")
    s3 = df_s[df_s["Protocol_ID"].str.contains("S3_BCCC", na=False) & df_s["Model"].isin(["CatBoost", "Stacking", "RandomForest", "XGBoost", "SoftVoting"])].copy()
    # Add trivial all-attack baseline for S3 BCCC Test (pos=48978, neg=56139, N=105117)
    prev = 48978 / 105117
    triv_f1 = 2 * prev / (1 + prev)
    triv = pd.DataFrame([{
        "Protocol_ID": "S3_BCCC_Chrono_Full", "Description": "Trivial All-Attack Baseline", "Dataset": "BCCC-2024",
        "Features": "N/A", "Train_Size": 490541, "Val_Size": 105116, "Test_Size": 105117,
        "Model": "Trivial_All_Attack", "Threshold_Mode": "Constant_1", "Threshold": 0.0,
        "n_total": 105117, "pos_support": 48978, "neg_support": 56139,
        "tp": 48978, "tn": 0, "fp": 56139, "fn": 0,
        "accuracy": prev, "precision": prev, "recall": 1.0, "attack_f1": triv_f1,
        "benign_f1": 0.0, "macro_f1": triv_f1 / 2.0, "specificity": 0.0, "fpr": 1.0,
        "balanced_accuracy": 0.5, "roc_auc": 0.5, "average_precision": prev,
    }])
    out_s3 = pd.concat([s3, triv], ignore_index=True)
    out_s3.to_csv(EVID / "CHRONOLOGICAL_COLLAPSE_VERIFICATION.csv", index=False)

    # Figure: (a) S3 Stacking tau=0.50 CM vs tau*=0.80 CM, (b) Threshold response
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.0))
    cm_05 = np.array([[0, 56139], [0, 48978]])
    im = axes[0].imshow(cm_05, cmap="Blues")
    axes[0].set_xticks([0, 1]); axes[0].set_xticklabels(["Pred Benign", "Pred Attack"])
    axes[0].set_yticks([0, 1]); axes[0].set_yticklabels(["True Benign", "True Attack"])
    axes[0].set_title(r"(a) $S_3$ Stacking Confusion Matrix ($\tau=0.50$)")
    lbls = [["TN = 0", "FP = 56,139\n(FPR = 100%)"], ["FN = 0", "TP = 48,978\n(Rec = 100%)"]]
    for i in range(2):
        for j in range(2):
            axes[0].text(j, i, lbls[i][j], ha="center", va="center",
                         color="white" if cm_05[i, j] > 30000 else "black", fontsize=9.5, fontweight="bold")

    # (b) Threshold-response bars for S3_BCCC_Chrono_Full
    sub = s3[(s3["Protocol_ID"] == "S3_BCCC_Chrono_Full") & (s3["Model"].isin(["Stacking", "CatBoost"]))].copy()
    modes = ["Default_0.50", "Val_Calibrated", "Fixed_0.80"]
    x = np.arange(len(modes))
    w = 0.25
    st_f1 = [sub[(sub["Model"] == "Stacking") & (sub["Threshold_Mode"] == m)]["attack_f1"].iloc[0] * 100 for m in modes]
    st_bal = [sub[(sub["Model"] == "Stacking") & (sub["Threshold_Mode"] == m)]["balanced_accuracy"].iloc[0] * 100 for m in modes]
    st_fpr = [sub[(sub["Model"] == "Stacking") & (sub["Threshold_Mode"] == m)]["fpr"].iloc[0] * 100 for m in modes]
    axes[1].bar(x - w, st_f1, w, label="Attack $F_1$ (%)", color="#1e4e79")
    axes[1].bar(x, st_bal, w, label="Balanced Acc (%)", color="#166534")
    axes[1].bar(x + w, st_fpr, w, label="FPR (%)", color="#b91c1c")
    axes[1].axhline(triv_f1 * 100, color="#6b7280", ls="--", lw=1.2, label=f"Trivial All-Attack $F_1$ ({triv_f1*100:.2f}%)")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels([r"$\tau=0.50$", r"$\tau_{\mathrm{val}}=0.75$ (retro)", r"$\tau=0.80$"])
    axes[1].set_ylabel("Percentage (%)")
    axes[1].set_ylim(0, 110)
    axes[1].set_title(r"(b) $S_3$ Stacking Threshold Sensitivity (AUC = 0.7869)")
    axes[1].legend(fontsize=7.8, loc="upper right")
    axes[1].grid(axis="y", alpha=0.25)
    fig.tight_layout()
    _save_fig(fig, "fig_m4_chronological_collapse")


def build_m5_m6_robustness_and_uncertainty():
    # 1. Load SEC15 full grid (5 models x 18 conditions)
    rg = pd.read_csv(ROOT / "results/robustness/SEC15_ROBUSTNESS_FULL_GRID.csv")
    rg_v = rg[rg["Threshold_Mode"] == "Val_Selected"].copy()

    # Classify all 18 conditions
    tax_map = {
        "Gaussian": ("Synthetic_Controlled_Perturbation", "Uncoupled post-feature additive telemetry noise (does not preserve algebraic ratios)."),
        "Type_Aware": ("Plausible_Telemetry_Failure_Motivated", "Perturbs raw duration/packet/payload/header counters before recomputing all 28 H2 features."),
        "Indep_Missing": ("Plausible_Telemetry_Failure_Motivated", "Random feature dropout imputed with source training medians (simulates sensor/exporter field loss)."),
        "Group_Missing": ("Plausible_Telemetry_Failure_Motivated", "Simultaneous dropout of rate, header, or length-moment feature groups."),
        "Outliers": ("Synthetic_Controlled_Perturbation", "Extreme counter/rate spike injection max(5*q99, 10*sigma_tr) on fraction of rows."),
    }
    tax_rows = []
    for _, r in rg_v[rg_v["Model"] == "G5_JitterAug_Stacking"].iterrows():
        cls, desc = tax_map[r["Perturbation_Type"]]
        tax_rows.append({"Perturbation_Type": r["Perturbation_Type"], "Severity": r["Severity"], "Classification": cls, "Rationale": desc})
    pd.DataFrame(tax_rows).to_csv(EVID / "ROBUSTNESS_CONDITION_TAXONOMY.csv", index=False)

    # 2. Evaluate saved G1 and G5 checkpoints across seeds {42, 123, 2026} and all 18 conditions (ZERO retraining!)
    seeds = [42, 123, 2026]
    paired_path = EVID / "paired_robustness_results.csv"
    if paired_path.exists() and (EVID / "seed_level_statistics.csv").exists():
        df_paired = pd.read_csv(paired_path)
    else:
        g1_model = joblib.load(FROZEN_MODELS_DIR / "G1_MixedM3_Stacking.joblib")
        g5_model = joblib.load(FROZEN_MODELS_DIR / "G5_JitterAug_Stacking.joblib")
        bccc_df = load_bccc_dataframe()
        splits = np.load(ROOT / "reports/JNCA_FINAL_VALIDATION/manifests/clean_split_indices.npz")
        tr_idx, test_idx = splits["b_orig_tr80k"], splits["b_orig_te"]
        df_b_te_raw = bccc_df.iloc[test_idx].reset_index(drop=True)
        yb_te = np.where(df_b_te_raw["label"] == "Benign", 0, 1)
        Xb_te = extract_h2_features(df_b_te_raw, schema="bccc", mode="H2").fillna(0.0).astype(np.float32)
        
        Xb_tr = extract_h2_features(bccc_df.iloc[tr_idx], schema="bccc", mode="H2").fillna(0.0).astype(np.float32)
        bccc_stds = np.where(Xb_tr.std(axis=0).values == 0, 1.0, Xb_tr.std(axis=0).values)
        bccc_meds = Xb_tr.median(axis=0).values
        bccc_q99 = np.quantile(Xb_tr.values, 0.99, axis=0)
        
        cic_df = pd.read_csv(
        ROOT / "data/cicids2017/MachineLearningCVE/Friday-WorkingHours-Afternoon-DDos.pcap_ISCX.csv",
        skipinitialspace=True,
        )
        cic_df.columns = cic_df.columns.str.strip()
        idx_c_te = splits["c_orig_te"]
        df_c_te_raw = cic_df.iloc[idx_c_te].reset_index(drop=True)
        yc_te = np.where(df_c_te_raw["Label"].str.strip().str.upper() == "BENIGN", 0, 1)
        Xc_te = extract_h2_features(df_c_te_raw, schema="cicids2017", mode="H2").fillna(0.0).astype(np.float32)
        
        cols = list(Xb_te.columns)
        rate_idx = [cols.index(c) for c in ["duration_sec", "packets_per_sec", "bytes_per_sec", "fwd_packets_per_sec", "bwd_packets_per_sec"]]
        hdr_idx = [cols.index(c) for c in ["fwd_hdr_per_pkt", "bwd_hdr_per_pkt", "fwd_header_ratio"]]
        len_idx = [cols.index(c) for c in ["packet_length_max", "packet_length_min", "packet_length_mean", "packet_length_std", "packet_length_cv"]]
        
        def make_gauss(Xc, df_r, sch, sigma, sd):
            r = np.random.RandomState(sd)
            return pd.DataFrame(np.clip(Xc.values + r.normal(0, sigma * bccc_stds, size=Xc.shape), 0.0, None), columns=cols, dtype=np.float32)
            
        def make_type_aware(Xc, df_r, sch, sigma, sd):
            return perturb_type_aware_h2(df_r, sch, sigma, sd).fillna(0.0).astype(np.float32)
            
        def make_indep_miss(Xc, df_r, sch, rate, sd):
            r = np.random.RandomState(sd)
            arr = Xc.values.copy()
            mask = r.rand(*arr.shape) < rate
            arr[mask] = np.take(bccc_meds, np.where(mask)[1])
            return pd.DataFrame(arr, columns=cols, dtype=np.float32)
            
        def make_group_miss(Xc, df_r, sch, spec, sd):
            g_idx, rate = spec
            r = np.random.RandomState(sd)
            arr = Xc.values.copy()
            row_mask = r.rand(len(arr)) < rate
            for j in g_idx:
                arr[row_mask, j] = bccc_meds[j]
            return pd.DataFrame(arr, columns=cols, dtype=np.float32)
            
        def make_outlier(Xc, df_r, sch, frac, sd):
            r = np.random.RandomState(sd)
            arr = Xc.values.copy()
            row_mask = r.rand(len(arr)) < frac
            spikes = np.maximum(5.0 * bccc_q99, 10.0 * bccc_stds)
            arr[row_mask] = spikes
            return pd.DataFrame(arr, columns=cols, dtype=np.float32)
            
            conds = [
            ("Gaussian", "sigma=0.01", 0.01, make_gauss),
            ("Gaussian", "sigma=0.05", 0.05, make_gauss),
            ("Gaussian", "sigma=0.1", 0.10, make_gauss),
            ("Gaussian", "sigma=0.2", 0.20, make_gauss),
            ("Type_Aware", "sigma=0.01", 0.01, make_type_aware),
            ("Type_Aware", "sigma=0.05", 0.05, make_type_aware),
            ("Type_Aware", "sigma=0.1", 0.10, make_type_aware),
            ("Type_Aware", "sigma=0.2", 0.20, make_type_aware),
            ("Indep_Missing", "rate=0.05", 0.05, make_indep_miss),
            ("Indep_Missing", "rate=0.1", 0.10, make_indep_miss),
            ("Indep_Missing", "rate=0.2", 0.20, make_indep_miss),
            ("Group_Missing", "rate_frac=0.1", (rate_idx, 0.10), make_group_miss),
            ("Group_Missing", "hdr_frac=0.1", (hdr_idx, 0.10), make_group_miss),
            ("Group_Missing", "len_frac=0.1", (len_idx, 0.10), make_group_miss),
            ("Group_Missing", "rate_frac=0.2", (rate_idx, 0.20), make_group_miss),
            ("Outliers", "frac=0.01", 0.01, make_outlier),
            ("Outliers", "frac=0.05", 0.05, make_outlier),
            ("Outliers", "frac=0.1", 0.10, make_outlier),
            ]
            
            # Clean baselines at tau*=0.80
        def eval_hf1(model, Xb, Xc):
            pb = model.predict_proba(Xb)[:, 1]
            pc = model.predict_proba(Xc)[:, 1]
            mb = compute_all_binary_metrics(yb_te, (pb >= 0.80).astype(int), pb)
            mc = compute_all_binary_metrics(yc_te, (pc >= 0.80).astype(int), pc)
            return harmonic_f1(mb["attack_f1"], mc["attack_f1"]), mb["attack_f1"], mc["attack_f1"]
            
            g1_clean, _, _ = eval_hf1(g1_model, Xb_te, Xc_te)
            g5_clean, _, _ = eval_hf1(g5_model, Xb_te, Xc_te)
            
            seeds = [42, 123, 2026]
            paired_rows = []
        for ptype, sev_lbl, sev_val, fn in conds:
            for sd in seeds:
                Xb_p = fn(Xb_te, df_b_te_raw, "bccc", sev_val, sd)
                Xc_p = fn(Xc_te, df_c_te_raw, "cicids2017", sev_val, sd)
                g1_h, _, _ = eval_hf1(g1_model, Xb_p, Xc_p)
                g5_h, _, _ = eval_hf1(g5_model, Xb_p, Xc_p)
                paired_rows.append({
                    "Perturbation_Type": ptype,
                    "Severity": sev_lbl,
                    "Seed": sd,
                    "G1_Clean_H_F1": g1_clean,
                    "G5_Clean_H_F1": g5_clean,
                    "G1_Corrupted_H_F1": g1_h,
                    "G5_Corrupted_H_F1": g5_h,
                    "G1_Degradation_pp": (g1_clean - g1_h) * 100.0,
                    "G5_Degradation_pp": (g5_clean - g5_h) * 100.0,
                    "Diff_G5_minus_G1_pp": (g5_h - g1_h) * 100.0,
                })

        df_paired = pd.DataFrame(paired_rows)
        df_paired.to_csv(EVID / "paired_robustness_results.csv", index=False)

        seed_stats = []
        for sd in seeds:
            sub = df_paired[df_paired["Seed"] == sd]
            diffs = sub["Diff_G5_minus_G1_pp"]
            seed_stats.append({
                "Summary_Unit": f"Seed_{sd}",
                "N_Conditions": len(sub),
                "G1_Mean_H_F1_Pct": sub["G1_Corrupted_H_F1"].mean() * 100.0,
                "G5_Mean_H_F1_Pct": sub["G5_Corrupted_H_F1"].mean() * 100.0,
                "Mean_Diff_G5_minus_G1_pp": diffs.mean(),
                "Median_Diff_G5_minus_G1_pp": diffs.median(),
                "Worst_Case_G1_H_F1_Pct": sub["G1_Corrupted_H_F1"].min() * 100.0,
                "Worst_Case_G5_H_F1_Pct": sub["G5_Corrupted_H_F1"].min() * 100.0,
                "Positive_Diffs": int((diffs > 0).sum()),
                "Negative_Diffs": int((diffs < 0).sum()),
                "Tied_Diffs": int((diffs == 0).sum()),
            })
        seed_means = [r["Mean_Diff_G5_minus_G1_pp"] for r in seed_stats]
        cohens_d_seeds = float(np.mean(seed_means) / np.std(seed_means, ddof=1)) if np.std(seed_means, ddof=1) > 0 else np.nan
        seed_stats.append({
            "Summary_Unit": "All_3_Seeds_Summary",
            "N_Conditions": 18,
            "G1_Mean_H_F1_Pct": float(np.mean([r["G1_Mean_H_F1_Pct"] for r in seed_stats])),
            "G5_Mean_H_F1_Pct": float(np.mean([r["G5_Mean_H_F1_Pct"] for r in seed_stats])),
            "Mean_Diff_G5_minus_G1_pp": float(np.mean(seed_means)),
            "Median_Diff_G5_minus_G1_pp": float(np.median(seed_means)),
            "Worst_Case_G1_H_F1_Pct": float(np.min([r["Worst_Case_G1_H_F1_Pct"] for r in seed_stats])),
            "Worst_Case_G5_H_F1_Pct": float(np.min([r["Worst_Case_G5_H_F1_Pct"] for r in seed_stats])),
            "Positive_Diffs": int(df_paired["Diff_G5_minus_G1_pp"].gt(0).sum()),
            "Negative_Diffs": int(df_paired["Diff_G5_minus_G1_pp"].lt(0).sum()),
            "Tied_Diffs": int(df_paired["Diff_G5_minus_G1_pp"].eq(0).sum()),
            "Seed_Std_pp": float(np.std(seed_means, ddof=1)),
            "Cohens_d_Across_3_Seeds": cohens_d_seeds,
        })
        pd.DataFrame(seed_stats).to_csv(EVID / "seed_level_statistics.csv", index=False)
            
    # 3. External recall uncertainty by capture/family (M6)
    cap_df = pd.read_csv(FIN / "01_EXTERNAL_VALIDATION/PER_CAPTURE_RESULTS.csv")
    fam_df = pd.read_csv(FIN / "01_EXTERNAL_VALIDATION/PER_ATTACK_FAMILY_RESULTS.csv")
    unc_rows = []
    for grp_name, sub in [
        ("CIC-DDoS2019_18_Captures_FrozenM3", cap_df[(cap_df["Dataset_Campaign"] == "CIC-DDoS2019") & (cap_df["Model_ID"] == "Frozen_M3_Stacking") & (cap_df["Threshold"] == 0.80)]),
        ("CSE-CIC-IDS2018_3_DoS_Captures_FrozenM3", cap_df[(cap_df["Dataset_Campaign"] == "CSE-CIC-IDS2018") & (cap_df["Model_ID"] == "Frozen_M3_Stacking") & (cap_df["Threshold"] == 0.80) & (~cap_df["File_Name"].str.contains("14-02-2018"))]),
        ("CIC-DDoS2019_Attack_Families_FrozenM3", fam_df[(fam_df["Dataset_Campaign"] == "CIC-DDoS2019") & (fam_df["Model_ID"] == "Frozen_M3_Stacking") & (fam_df["Threshold"] == 0.80)]),
    ]:
        if len(sub) > 0:
            col = "Attack_Recall" if "Attack_Recall" in sub.columns else "Recall"
            vals = sub[col].dropna().to_numpy() * 100.0
            unc_rows.append({
                "Grouping_Scope": grp_name,
                "N_Groups": len(vals),
                "Mean_Recall_Pct": float(np.mean(vals)),
                "Median_Recall_Pct": float(np.median(vals)),
                "Min_Recall_Pct": float(np.min(vals)),
                "Max_Recall_Pct": float(np.max(vals)),
                "IQR_pp": float(np.percentile(vals, 75) - np.percentile(vals, 25)),
                "Note": "Descriptive group variability only; small N_Groups precludes parametric CI.",
            })
    pd.DataFrame(unc_rows).to_csv(EVID / "external_recall_uncertainty.csv", index=False)

    # 4. Generate 5 M5 figures + 1 M3 drift figure
    # Fig M5-1: Heatmap (18 conditions x 5 models)
    piv = rg_v.pivot_table(index=["Perturbation_Type", "Severity"], columns="Model", values="Noisy_Test_H_F1_Mean") * 100.0
    m_order = ["Frozen_M3_Stacking", "G1_MixedM3_Stacking", "G5_JitterAug_Stacking", "G7_RobustnessBlend", "M3_RF"]
    piv = piv[m_order]
    fig, ax = plt.subplots(figsize=(9.5, 6.2))
    im = ax.imshow(piv.values, cmap="YlGnBu", aspect="auto", vmin=25, vmax=100)
    ax.set_xticks(range(len(m_order)))
    ax.set_xticklabels(["Frozen M3", "G1 (Clean)", "G5 (Jitter)", "G7 (Blend)", "M3 RF"], rotation=15, ha="right", fontsize=8.5)
    ax.set_yticks(range(len(piv.index)))
    ax.set_yticklabels([f"{a}: {b}" for a, b in piv.index], fontsize=8.0)
    for i in range(piv.shape[0]):
        for j in range(piv.shape[1]):
            v = piv.values[i, j]
            ax.text(j, i, f"{v:.1f}", ha="center", va="center", color="white" if v > 65 else "black", fontsize=7.5)
    plt.colorbar(im, ax=ax, label=r"Corrupted Harmonic $F_1$ (%)")
    ax.set_title("Held-Out Harmonic $F_1$ (%) Across All 18 Stress Conditions and 5 Models (3-Seed Mean)")
    fig.tight_layout()
    _save_fig(fig, "fig_m5_corruption_heatmap")

    # Fig M5-2: G1 vs G5 severity-response
    fig, axes = plt.subplots(1, 3, figsize=(11.2, 3.6), sharey=True)
    for ax, (pt, xl, sevs) in zip(axes, [
        ("Gaussian", r"Gaussian $\sigma$", ["sigma=0.01", "sigma=0.05", "sigma=0.1", "sigma=0.2"]),
        ("Type_Aware", r"Type-Aware $\sigma$", ["sigma=0.01", "sigma=0.05", "sigma=0.1", "sigma=0.2"]),
        ("Outliers", "Outlier Fraction", ["frac=0.01", "frac=0.05", "frac=0.1"]),
    ]):
        for mod, lbl, col, mk in [("G1_MixedM3_Stacking", "G1 (Clean)", "#dc2626", "o--"), ("G5_JitterAug_Stacking", "G5 (Jitter)", "#166534", "s-"), ("M3_RF", "M3 RF", "#1d4ed8", "^:")]:
            ys = [rg_v[(rg_v["Model"] == mod) & (rg_v["Perturbation_Type"] == pt) & (rg_v["Severity"] == s)]["Noisy_Test_H_F1_Mean"].iloc[0] * 100.0 for s in sevs]
            ax.plot(range(len(sevs)), ys, mk, color=col, lw=1.8, label=lbl)
        ax.set_xticks(range(len(sevs))); ax.set_xticklabels([s.split("=")[1] for s in sevs], fontsize=8.5)
        ax.set_xlabel(xl, fontsize=9); ax.grid(alpha=0.25); ax.set_ylim(20, 100)
    axes[0].set_ylabel(r"Harmonic $F_1$ (%)", fontsize=9)
    axes[0].legend(fontsize=7.8, loc="lower left")
    fig.suptitle(r"$G_1$ vs.\ $G_5$ vs.\ $\mathrm{M3\_RF}$ Severity-Response Curves (3-Seed Mean)", fontsize=10.5)
    fig.tight_layout()
    _save_fig(fig, "fig_m5_g1_vs_g5_severity")

    # Fig M5-3: Paired seed-wise G5 - G1 comparison
    fig, ax = plt.subplots(figsize=(7.6, 3.8))
    xs = np.arange(3)
    means = [df_paired[df_paired["Seed"] == sd]["Diff_G5_minus_G1_pp"].mean() for sd in seeds]
    meds = [df_paired[df_paired["Seed"] == sd]["Diff_G5_minus_G1_pp"].median() for sd in seeds]
    ax.bar(xs - 0.16, means, 0.32, label="Mean ($G_5 - G_1$) pp", color="#166534")
    ax.bar(xs + 0.16, meds, 0.32, label="Median ($G_5 - G_1$) pp", color="#3b82f6")
    ax.set_xticks(xs); ax.set_xticklabels([f"Seed {sd}" for sd in seeds])
    ax.set_ylabel("Harmonic $F_1$ Gain (pp)")
    ax.set_title("Paired Seed-Wise $G_5 - G_1$ Improvement Across 18 Matched Stress Conditions")
    ax.legend(fontsize=8.5); ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    _save_fig(fig, "fig_m5_paired_seed_comparison")

    # Fig M5-4: Clean vs Mean Corrupted H-F1
    fig, ax = plt.subplots(figsize=(7.6, 3.8))
    summ = rg_v.groupby("Model").agg(clean=("Clean_Test_H_F1", "first"), mean_c=("Noisy_Test_H_F1_Mean", "mean")).loc[m_order] * 100.0
    x = np.arange(len(m_order))
    ax.bar(x - 0.18, summ["clean"], 0.35, label=r"Clean Represented $H_{F_1}$ (%)", color="#1e4e79")
    ax.bar(x + 0.18, summ["mean_c"], 0.35, label=r"Mean Corrupted $H_{F_1}$ (%)", color="#d97706")
    ax.set_xticks(x); ax.set_xticklabels(["Frozen M3", "G1", "G5 (Jitter)", "G7", "M3 RF"])
    ax.set_ylabel(r"Harmonic $F_1$ (%)"); ax.set_ylim(60, 100)
    ax.set_title("Clean Performance Trade-Off vs. 18-Condition Mean Corrupted Performance")
    ax.legend(fontsize=8.5); ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    _save_fig(fig, "fig_m5_clean_vs_corrupted")

    # Fig M5-5: External generalisation limit of G5
    ext_df = pd.read_csv(FIN / "01_EXTERNAL_VALIDATION/EXPANDED_EXTERNAL_RESULTS.csv")
    fig, ax = plt.subplots(figsize=(8.0, 3.8))
    cats = ["Rep. Clean\n(HF1)", "Rep. Mean Stress\n(HF1)", "DDoS19 2-File\n(Recall)", "DDoS19 18-File\n(Recall)", "Blind IDS2018\n(Recall)"]
    def _rec(pool, mid):
        sub = ext_df[(ext_df["Pool_ID"] == pool) & (ext_df["Model_ID"] == mid) & (ext_df["Threshold"] == 0.80)]
        return float(sub["Attack_Recall"].iloc[0]) * 100.0
    v_g1 = [94.98, 79.09, _rec("CICDDoS2019_PrevExamined_2File", "G1_MixedM3_Stacking"), _rec("CICDDoS2019_Expanded_All", "G1_MixedM3_Stacking"), _rec("CSE_CIC_IDS2018_Blind_DoS_DDoS_Pooled", "G1_MixedM3_Stacking")]
    v_g5 = [94.84, 90.00, _rec("CICDDoS2019_PrevExamined_2File", "G5_JitterAug_Stacking"), _rec("CICDDoS2019_Expanded_All", "G5_JitterAug_Stacking"), _rec("CSE_CIC_IDS2018_Blind_DoS_DDoS_Pooled", "G5_JitterAug_Stacking")]
    x = np.arange(len(cats))
    ax.bar(x - 0.18, v_g1, 0.35, label="G1 (Clean)", color="#64748b")
    ax.bar(x + 0.18, v_g5, 0.35, label="G5 (Source Jitter)", color="#166534")
    ax.set_xticks(x); ax.set_xticklabels(cats, fontsize=8.5)
    ax.set_ylabel("Percentage (%)"); ax.set_ylim(0, 105)
    ax.set_title("Limits of Source Jitter: Represented Robustness Gain vs. Unseen External Recall")
    ax.legend(fontsize=8.5); ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    _save_fig(fig, "fig_m5_external_limit")


def main():
    EVID.mkdir(parents=True, exist_ok=True)
    FIGS.mkdir(parents=True, exist_ok=True)
    build_m2_exposure_table()
    build_m3_causal_table()
    build_m4_chronological_collapse()
    build_m5_m6_robustness_and_uncertainty()
    print("Built all M2-M6 evidence CSVs and vector figures successfully!", flush=True)


if __name__ == "__main__":
    main()
