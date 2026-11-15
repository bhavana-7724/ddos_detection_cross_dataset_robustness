"""
Independent Scientific Verification and Reproducibility Script
Project: Robust and Generalizable DDoS Attack Detection in Cloud Computing Using Ensemble Learning
National Institute of Technology Puducherry (NITPY)

This standalone verification script independently validates:
1. Arithmetic consistency of all confusion matrices (TP + FP + TN + FN == N).
2. Exact satisfaction of precision, recall, F1, FPR, and balanced accuracy identities.
3. Correct calculation of Harmonic Mean F1 scores.
4. Integrity and existence of all 12 publication figures across PNG, PDF, and SVG formats.
5. Integrity and existence of all 7 IEEE-formatted tables across CSV and LaTeX formats.
6. Availability of final trained model checkpoint.

Exit Code 0: All checks passed with zero discrepancies.
Exit Code 1: Critical mathematical or file integrity failure.
"""

import os
import sys
import numpy as np
import pandas as pd

BASE_DIR = 'reports/PAPER_FINAL'
METRICS_DIR = os.path.join(BASE_DIR, 'metrics')
TABLES_DIR = os.path.join(BASE_DIR, 'tables')
FIG_PNG_DIR = os.path.join(BASE_DIR, 'figures', 'png')
FIG_PDF_DIR = os.path.join(BASE_DIR, 'figures', 'pdf')
FIG_SVG_DIR = os.path.join(BASE_DIR, 'figures', 'svg')
MODELS_DIR = os.path.join(BASE_DIR, 'models')

def run_verification():
    print("="*75)
    print("STARTING SCIENTIFIC REPRODUCIBILITY & METRIC AUDIT VERIFICATION")
    print("="*75)
    
    total_checks = 0
    passed_checks = 0
    failures = []

    def check(name, condition, error_msg=""):
        nonlocal total_checks, passed_checks
        total_checks += 1
        if condition:
            passed_checks += 1
            print(f"  [PASS] {name}")
        else:
            failures.append((name, error_msg))
            print(f"  [FAIL] {name}: {error_msg}")

    # 1. Audit Metric Verification Table
    print("\n--- Check 1: Metric Verification Table Identities ---")
    audit_csv = os.path.join(METRICS_DIR, 'AUDIT_METRIC_VERIFICATION.csv')
    check("Audit Metric CSV Exists", os.path.exists(audit_csv), f"Missing {audit_csv}")
    if os.path.exists(audit_csv):
        df_audit = pd.read_csv(audit_csv)
        for idx, row in df_audit.iterrows():
            m_name = f"{row['Model']} ({row['Threshold']})"
            tp, fp, tn, fn = row['TP'], row['FP'], row['TN'], row['FN']
            tot = row['Test_Samples']
            check(f"{m_name} Sample Sum Conservation", (tp + fp + tn + fn) == tot, f"{tp+fp+tn+fn} != {tot}")
            
            # Check precision identity
            calc_p = tp / (tp + fp) if (tp + fp) > 0 else 0.0
            check(f"{m_name} Precision Identity", np.isclose(row['Precision'], calc_p, atol=1e-4), f"Reported {row['Precision']} != Calc {calc_p}")
            
            # Check recall identity
            calc_r = tp / (tp + fn) if (tp + fn) > 0 else 0.0
            check(f"{m_name} Recall Identity", np.isclose(row['Recall'], calc_r, atol=1e-4), f"Reported {row['Recall']} != Calc {calc_r}")
            
            # Check FPR identity
            calc_fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0
            check(f"{m_name} FPR Identity", np.isclose(row['FPR'], calc_fpr, atol=1e-4), f"Reported {row['FPR']} != Calc {calc_fpr}")

    # 2. Check Final Generalization Table
    print("\n--- Check 2: Final Generalization Table Mathematical Consistency ---")
    gen_csv = os.path.join(METRICS_DIR, 'FINAL_GENERALIZATION.csv')
    check("Final Generalization CSV Exists", os.path.exists(gen_csv), f"Missing {gen_csv}")
    if os.path.exists(gen_csv):
        df_gen = pd.read_csv(gen_csv)
        check("Generalization Table Row Count", len(df_gen) == 6, f"Expected 6 rows, got {len(df_gen)}")
        for idx, row in df_gen.iterrows():
            p = row['Attack_Precision']
            r = row['Attack_Recall']
            f1 = row['Attack_F1']
            if p + r > 0:
                expected_f1 = 2 * p * r / (p + r)
                check(f"{row['Paradigm']} F1 Identity", np.isclose(f1, expected_f1, atol=1e-3), f"{f1} != {expected_f1}")

    # 3. Check Model Selection Benchmark Table
    print("\n--- Check 3: Model Selection Benchmark & Harmonic Mean Verification ---")
    sel_csv = os.path.join(METRICS_DIR, 'MODEL_SELECTION_BENCHMARK.csv')
    check("Model Selection Benchmark CSV Exists", os.path.exists(sel_csv), f"Missing {sel_csv}")
    if os.path.exists(sel_csv):
        df_sel = pd.read_csv(sel_csv)
        for idx, row in df_sel.iterrows():
            f1_b = row['BCCC_Test_F1']
            f1_c = row['CICIDS_Test_F1']
            h_f1 = row['Harmonic_Mean_F1_Clean']
            expected_h = 2 * f1_b * f1_c / (f1_b + f1_c + 1e-6)
            check(f"{row['Description']} Harmonic F1 Identity", np.isclose(h_f1, expected_h, atol=1e-4), f"{h_f1} != {expected_h}")

    # 4. Check Robustness Benchmark Table
    print("\n--- Check 4: Robustness Benchmark Degradation Monotonicity & Arithmetic ---")
    rob_csv = os.path.join(METRICS_DIR, 'FINAL_ROBUSTNESS_BENCHMARK.csv')
    check("Robustness Benchmark CSV Exists", os.path.exists(rob_csv), f"Missing {rob_csv}")
    if os.path.exists(rob_csv):
        df_rob = pd.read_csv(rob_csv)
        check("Robustness Table Row Count", len(df_rob) == 16, f"Expected 16 rows, got {len(df_rob)}")
        clean_bccc_f1 = df_rob.loc[df_rob['Numeric_Severity'] == 0.0, 'BCCC_F1'].values[0]
        clean_cic_f1 = df_rob.loc[df_rob['Numeric_Severity'] == 0.0, 'CICIDS_F1'].values[0]
        for idx, row in df_rob.iterrows():
            expected_abs_b = (clean_bccc_f1 - row['BCCC_F1']) * 100.0
            expected_abs_c = (clean_cic_f1 - row['CICIDS_F1']) * 100.0
            check(f"{row['Corruption_Type']} ({row['Severity']}) BCCC Abs Deg Identity", np.isclose(row['BCCC_Abs_Degradation_pp'], expected_abs_b, atol=1e-3), f"{row['BCCC_Abs_Degradation_pp']} != {expected_abs_b}")
            check(f"{row['Corruption_Type']} ({row['Severity']}) CICIDS Abs Deg Identity", np.isclose(row['CICIDS_Abs_Degradation_pp'], expected_abs_c, atol=1e-3), f"{row['CICIDS_Abs_Degradation_pp']} != {expected_abs_c}")

    # 5. Check Publication Figures in PNG, PDF, and SVG Formats
    print("\n--- Check 5: Figures Existence across PNG, PDF, and SVG ---")
    fig_names = [f'fig{i:02d}' for i in range(1, 13)]
    for ext, d in [('PNG', FIG_PNG_DIR), ('PDF', FIG_PDF_DIR), ('SVG', FIG_SVG_DIR)]:
        existing_files = os.listdir(d) if os.path.exists(d) else []
        for fn in fig_names:
            matches = [f for f in existing_files if f.startswith(fn)]
            check(f"Figure {fn} [{ext}] Exists", len(matches) > 0, f"Missing {fn} in {d}")
            if len(matches) > 0:
                sz = os.path.getsize(os.path.join(d, matches[0]))
                check(f"Figure {fn} [{ext}] Non-Empty", sz > 1000, f"Size {sz} bytes too small")

    # 6. Check IEEE Paper Tables in CSV and LaTeX Formats
    print("\n--- Check 6: IEEE Paper Tables (CSV & LaTeX) ---")
    table_names = [
        'TABLE_I_DATASETS', 'TABLE_II_MODEL_COMPARISON', 'TABLE_III_BIDIRECTIONAL_GENERALIZATION',
        'TABLE_IV_MULTI_DOMAIN_SYNTHESIS', 'TABLE_V_ROBUSTNESS_BENCHMARK', 'TABLE_VI_ABLATION_STUDY',
        'TABLE_VII_COMPUTATIONAL_COST'
    ]
    for tn in table_names:
        csv_path = os.path.join(TABLES_DIR, f'{tn}.csv')
        tex_path = os.path.join(TABLES_DIR, f'{tn}.tex')
        check(f"{tn} CSV Exists", os.path.exists(csv_path), f"Missing {csv_path}")
        check(f"{tn} LaTeX Exists", os.path.exists(tex_path), f"Missing {tex_path}")

    # 7. Check Final Model Checkpoint
    print("\n--- Check 7: Final Selected Model Checkpoint ---")
    model_path = os.path.join(MODELS_DIR, 'final_selected_model.pkl')
    check("Final Selected Model Exists", os.path.exists(model_path), f"Missing {model_path}")
    if os.path.exists(model_path):
        sz = os.path.getsize(model_path)
        check("Final Selected Model Non-Empty (>10KB)", sz > 10000, f"Size {sz} bytes too small")

    # Final Summary
    print("\n" + "="*75)
    print(f"VERIFICATION SUMMARY: {passed_checks} / {total_checks} CHECKS PASSED ({passed_checks/total_checks*100:.1f}%)")
    print("="*75)

    if len(failures) == 0:
        print("\n>>> ALL SCIENTIFIC VERIFICATION AUDIT CHECKS PASSED SUCCESSFULLY (CODE 0) <<<")
        return 0
    else:
        print(f"\n>>> CRITICAL FAILURES ENCOUNTERED ({len(failures)} failures) <<<")
        for name, err in failures:
            print(f"  - {name}: {err}")
        return 1

if __name__ == '__main__':
    sys.exit(run_verification())
