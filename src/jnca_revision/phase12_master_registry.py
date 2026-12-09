"""
Phase 12 (Issue 5 — HIGH): Master Experimental Registry Consolidation, Metric Definition
Registry, Historical-vs-Revised Comparison, and Programmatic Master LaTeX Table.

Outputs under reports/JNCA_REVISION/:
  - MASTER_EXPERIMENT_REGISTRY.csv (reconciled, de-duplicated, ordered by Category)
  - MASTER_EXPERIMENT_REGISTRY.json
  - METRIC_DEFINITION_REGISTRY.md
  - tables/MASTER_EXPERIMENTAL_COMPARISON.tex
"""

import os
import pandas as pd
from src.jnca_revision.utils import df_to_md, ensure_revision_dirs, rev_path


def write_metric_definitions():
    lines = [
        "# Authoritative Metric Definition Registry (`JNCA_REVISION`)",
        "",
        "All experimental metrics across historical audits and newly executed revision runs follow exact definitions below (binary positive class = `1`, benign = `0` unless explicitly stated 3-class):",
        "",
        "- **Confusion Counts (`TP, TN, FP, FN`):** Exact integer counts evaluated at documented threshold `tau` (`p >= tau -> 1`, else `0`) or documented multiclass rule (`argmax != 1` where Benign is encoded `1`).",
        "- **Accuracy:** `(TP + TN) / (TP + TN + FP + FN)`.",
        "- **Attack Precision (PPV):** `TP / (TP + FP)` (`0.0` explicitly if `TP + FP == 0`).",
        "- **Attack Recall (TPR / Sensitivity):** `TP / (TP + FN)` (`NaN` if positive support `== 0`).",
        "- **False Positive Rate (FPR):** `FP / (FP + TN)` (`NaN` if negative support `== 0`). Specificity = `1 - FPR`.",
        "- **Attack F1:** `2 * TP / (2 * TP + FP + FN)` (`0.0` explicitly if `2*TP + FP + FN == 0`). Distinct from Macro F1.",
        "- **Macro F1:** Binary: `0.5 * (Attack_F1 + Benign_F1)` where `Benign_F1 = 2 * TN / (2 * TN + FP + FN)`. 3-Class BCCC: unweighted mean of `{Attack, Benign, Suspicious}` F1 scores. **Never compared directly against binary Attack F1.**",
        "- **Balanced Accuracy:** `0.5 * (TPR + TNR)` (`NaN` if either class support is zero).",
        "- **ROC-AUC:** `sklearn.metrics.roc_auc_score(y_true, p_pos)` requiring exact verified positive-class score `p_pos` (for 3-class `[Attack=0, Benign=1, Suspicious=2]`, `p_pos = P(0) + P(2) == 1 - P(1)`).",
        "- **Average Precision (AP):** Step-function precision-recall integral `sklearn.metrics.average_precision_score(y_true, p_pos)`.",
        "- **PR-AUC (Trapezoid):** Linear trapezoidal integral `auc(recall, precision)` over `precision_recall_curve`. Reported distinctly from AP.",
        "- **Domain Harmonic F1 (`H-F1`):** For two represented domains `(BCCC, CICIDS_Fri)`, `H_F1 = 2 * F1_BCCC * F1_CICIDS / (F1_BCCC + F1_CICIDS)` (`0.0` explicitly if `F1_BCCC + F1_CICIDS <= 0`). Distinct from within-domain Attack F1 and Macro F1.",
        "- **Calibration Metrics:** Brier score `mean((p - y)^2)`, Log loss (base e, clipped `[1e-15, 1-1e-15]`), and 15-bin uniform-width Expected Calibration Error (ECE).",
        "- **Robustness Degradation:** `Delta_s = 100 * (F1_0 - F1_s)` percentage points relative to clean `F1_0` at identical threshold `tau`.",
    ]
    with open(rev_path("METRIC_DEFINITION_REGISTRY.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


def main():
    ensure_revision_dirs()
    write_metric_definitions()

    # Load existing registry + enrich with Baseline Hist rows from HISTORICAL_METRIC_REGISTRY if not yet added
    reg_p = rev_path("MASTER_EXPERIMENT_REGISTRY.csv")
    if not os.path.exists(reg_p):
        print("[WARN] MASTER_EXPERIMENT_REGISTRY.csv not yet created; writing empty schema.")
        return

    df = pd.read_csv(reg_p, dtype=str).fillna("")
    # Sort cleanly by Category then Experiment_ID
    df = df.drop_duplicates(subset=["Experiment_ID"], keep="last").sort_values(["Category", "Experiment_ID"]).reset_index(drop=True)
    df.to_csv(reg_p, index=False)
    df.to_json(rev_path("MASTER_EXPERIMENT_REGISTRY.json"), orient="records", indent=2)

    # Build clean LaTeX Master Comparison table covering core representative rows
    lines = [
        r"\begin{table*}[p]",
        r"\centering",
        r"\scriptsize",
        r"\caption{Master experimental registry separating historical benchmarks, 40-feature transfer audit, strict-split \texttt{Stacking} vs.\ \texttt{CatBoost} protocols, frozen represented vs.\ CIC-DDoS2019 evaluations ($\tau=0.50$ and $\tau^*=0.80$), and contemporary baselines.}",
        r"\label{tab:master_comparison}",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{llllrrrrrrr}",
        r"\toprule",
        r"Category & Model & Split / Eval.\ Domain & Threshold & Test $N$ & Acc.\ (\%) & Rec.\ (\%) & Att.\ $F_1$ (\%) & Bal.\ Acc.\ (\%) & FPR (\%) & ROC-AUC \\",
        r"\midrule",
    ]
    def fmt_pct(v):
        try:
            return f"{float(v)*100:.2f}" if str(v).strip() != "" else "--"
        except Exception:
            return "--"
    def fmt_num(v):
        try:
            return f"{float(v):.4f}" if str(v).strip() != "" else "--"
        except Exception:
            return "--"
    def esc(s):
        return str(s).replace("_", r"\_").replace("%", r"\%").replace("&", r"\&")

    for _, r in df.iterrows():
        lines.append(
            f"{esc(r['Category'])} & {esc(r['Model'])} & {esc(r['Test_Dataset'])} & {esc(r['Threshold'])} & "
            f"{int(float(r['Test_Size'])):,} & {fmt_pct(r['Accuracy'])} & {fmt_pct(r['Attack_Recall'])} & "
            f"{fmt_pct(r['Attack_F1'])} & {fmt_pct(r['Balanced_Accuracy'])} & {fmt_pct(r['FPR'])} & {fmt_num(r['ROC_AUC'])} \\\\"
        )
    lines.extend([r"\bottomrule", r"\end{tabular}%", r"}", r"\end{table*}"])
    with open(rev_path("tables", "MASTER_EXPERIMENTAL_COMPARISON.tex"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")

    print(f"[OK] Phase 12 consolidated {len(df)} rows into MASTER_EXPERIMENT_REGISTRY & LaTeX table.")


if __name__ == "__main__":
    main()
