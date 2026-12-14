"""Build the consolidated Computer Networks MASTER_EXPERIMENT_REGISTRY.csv."""

from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
COMNET = ROOT / "reports/COMPUTER_NETWORKS_REVISION"
OUT07 = COMNET / "07_MASTER_RESULTS"
OUT07.mkdir(parents=True, exist_ok=True)


def main():
    hist_reg_path = ROOT / "reports/JNCA_FINAL_REVIEWER_CLOSURE/05_PROTOCOL_CONSISTENCY/MASTER_REGISTRY_30FIELDS.csv"
    df_hist = pd.read_csv(hist_reg_path)
    cols = list(df_hist.columns)

    new_rows = []

    def add_row(**kwargs):
        r = {c: "" for c in cols}
        for k, v in kwargs.items():
            if k in r:
                r[k] = v
        new_rows.append(r)

    # 1. Hydrated Historical 3-Class Direct Evaluation (Correction 4)
    p4 = COMNET / "04_CHECKPOINT_REPRODUCIBILITY/MODEL_REPRODUCTION_COMPARISON.csv"
    if p4.exists():
        d4 = pd.read_csv(p4)
        for _, row in d4.iterrows():
            add_row(
                Experiment_ID=f"CN_REPRO_{row['Model']}",
                Status_Tag="Verified_Local_Hydrated" if "Orig" in str(row["Model"]) or "Stacking_Refit" in str(row["Model"]) else "Verified_Sensitivity",
                Category="Checkpoint_Repro_Audit",
                Model=str(row["Model"]),
                Checkpoint_ID=str(row["Stage"]),
                Training_Dataset="BCCC-2024" if "3Class" in str(row["Experiment_Group"]) else "M3 (BCCC+CICIDS17)",
                Test_Dataset="BCCC Test (105,117)" if "3Class" in str(row["Experiment_Group"]) else "BCCC Test + CICIDS17 Fri Test",
                Accuracy=row["Accuracy"],
                Macro_F1=row["Macro_F1"],
                Source_Artifact="04_CHECKPOINT_REPRODUCIBILITY/MODEL_REPRODUCTION_COMPARISON.csv",
                Notes=str(row["Notes"]),
            )

    # 2. Expanded External CIC-DDoS2019 & Blind CSE-CIC-IDS2018 (Correction 1)
    p1 = COMNET / "01_EXTERNAL_VALIDATION/EXPANDED_EXTERNAL_RESULTS.csv"
    if p1.exists():
        d1 = pd.read_csv(p1)
        sub1 = d1[(d1["Model_ID"].isin(["Frozen_M3_Stacking", "G5_JitterAug_Stacking", "M3_IsolationForest_Raw", "Baseline_Always_Benign", "Baseline_Always_Attack"])) & (d1["Threshold_Mode"].isin(["Val_Selected", "Trivial"]))]
        for _, row in sub1.iterrows():
            add_row(
                Experiment_ID=f"CN_EXT_{row['Pool_ID']}_{row['Model_ID']}",
                Status_Tag="PreFrozen_Blind_Evaluated" if "IDS2018" in str(row["Pool_ID"]) else "Expanded_External_Evaluated",
                Category="Expanded_And_Blind_External",
                Model=str(row["Model_ID"]),
                Training_Dataset="M3 (BCCC+CICIDS17) pre-frozen",
                Test_Dataset=str(row["Pool_ID"]),
                Test_Size=row["Total_Flows"],
                Threshold=row["Threshold"],
                Accuracy=row["Accuracy"],
                Attack_Precision=row["Attack_Precision"],
                Attack_Recall=row["Attack_Recall"],
                Attack_F1=row["Attack_F1"],
                Macro_F1=row["Macro_F1"],
                Balanced_Accuracy=row["Balanced_Accuracy"],
                FPR=row["FPR"],
                ROC_AUC=row["ROC_AUC"],
                Average_Precision=row["Average_Precision"],
                Source_Artifact="01_EXTERNAL_VALIDATION/EXPANDED_EXTERNAL_RESULTS.csv",
            )

    # 3. Controlled 2x2 Cross-Extractor & Common-Extractor (Correction 2)
    p2_2x2 = COMNET / "02_FEATURE_EXTRACTOR_ANALYSIS/CROSS_EXTRACTOR_TRANSFER_RESULTS.csv"
    if p2_2x2.exists():
        d2 = pd.read_csv(p2_2x2)
        for _, row in d2[d2["Threshold"] == 0.50].iterrows():
            add_row(
                Experiment_ID=f"CN_EXT2X2_{row['Direction']}_{row['Train_Extractor']}_to_{row['Test_Extractor']}",
                Status_Tag="Verified_SamePCAP_DualExtractor",
                Category="Dual_Extractor_Transfer",
                Model="M3_Stacking_Arch",
                Training_Dataset=f"{row['Direction'].split('_to_')[0]} ({row['Train_Extractor']})",
                Test_Dataset=f"{row['Direction'].split('_to_')[1]} ({row['Test_Extractor']})",
                Train_Size=row["Train_N"],
                Test_Size=row["Test_N"],
                Threshold=0.50,
                Accuracy=row["accuracy"],
                Attack_Recall=row["recall"],
                Attack_F1=row["attack_f1"],
                Balanced_Accuracy=row["balanced_accuracy"],
                FPR=row["fpr"],
                ROC_AUC=row["roc_auc"],
                Source_Artifact="02_FEATURE_EXTRACTOR_ANALYSIS/CROSS_EXTRACTOR_TRANSFER_RESULTS.csv",
            )

    p2_com = COMNET / "02_FEATURE_EXTRACTOR_ANALYSIS/COMMON_EXTRACTOR_RESULTS.csv"
    if p2_com.exists():
        dc = pd.read_csv(p2_com)
        for _, row in dc[dc["Threshold"] == 0.80].iterrows():
            add_row(
                Experiment_ID=f"CN_COMMONEXT_{row['Model']}_{row['Target_Extractor']}",
                Status_Tag="Verified_CommonExtractor",
                Category="Common_Extractor_Check",
                Model=str(row["Model"]),
                Test_Dataset=f"Real 03-11 PCAPs ({row['Target_Extractor']})",
                Test_Size=row["Test_N"],
                Threshold=0.80,
                Attack_Recall=row["recall"],
                Attack_F1=row["attack_f1"],
                Balanced_Accuracy=row["balanced_accuracy"],
                FPR=row["fpr"],
                ROC_AUC=row["roc_auc"],
                Source_Artifact="02_FEATURE_EXTRACTOR_ANALYSIS/COMMON_EXTRACTOR_RESULTS.csv",
            )

    # 4. Below-Chance AUC Diagnostics (Correction 3)
    p3 = COMNET / "03_BELOW_CHANCE_AUC/INDEPENDENT_AUC_RECALCULATION.csv"
    if p3.exists():
        d3 = pd.read_csv(p3)
        for _, row in d3.iterrows():
            add_row(
                Experiment_ID=f"CN_AUC40F_{row['Configuration']}",
                Status_Tag="Verified_Exact_RankSum",
                Category="Below_Chance_AUC_Forensics",
                Model=str(row["Configuration"]),
                Training_Dataset="BCCC 40-Feat Train (490,541)",
                Test_Dataset="Complete CICIDS2017 (2,830,743)",
                Test_Size=2830743,
                ROC_AUC=row["CICIDS2017_AUC_Sklearn"],
                Average_Precision=row["CICIDS2017_AP"],
                Source_Artifact="03_BELOW_CHANCE_AUC/INDEPENDENT_AUC_RECALCULATION.csv",
                Notes=f"MW_diff={row['Max_Sklearn_vs_Rank_Diff']}, Comp_AUC={row['CICIDS2017_Complement_AUC_1_minus_s']:.6f}",
            )

    # 5. G5 Grouped-OOF Sensitivity
    p5 = OUT07 / "G5_GROUPED_OOF_SENSITIVITY.csv"
    if p5.exists():
        d5 = pd.read_csv(p5)
        for _, row in d5[d5["Threshold_Mode"] == "Val_Selected"].iterrows():
            add_row(
                Experiment_ID=f"CN_{row['Variant']}",
                Status_Tag="Verified_Sensitivity",
                Category="Robustness_GroupedOOF_Audit",
                Model=str(row["Variant"]),
                Training_Dataset="M3 + 0.05*std jitter (160k)",
                Test_Dataset="BCCC+CICIDS17 Represented + Gauss0.05",
                Threshold=row["Threshold"],
                Attack_F1=row["Clean_Rep_HF1"],
                Attack_Recall=row["Ext19_2File_Recall"],
                FPR=row["Ext19_2File_FPR"],
                ROC_AUC=row["Ext19_2File_AUC"],
                Source_Artifact="07_MASTER_RESULTS/G5_GROUPED_OOF_SENSITIVITY.csv",
                Notes=f"Gauss_0.05_HF1={row['Gaussian_005_HF1_3SeedMean']:.6f}",
            )

    df_out = pd.concat([df_hist, pd.DataFrame(new_rows)], ignore_index=True)
    df_out.to_csv(OUT07 / "MASTER_EXPERIMENT_REGISTRY.csv", index=False)
    print(f"[MasterRegistry] Historical={len(df_hist)} + ComNetNew={len(new_rows)} -> Total={len(df_out)} rows saved.", flush=True)


if __name__ == "__main__":
    main()
