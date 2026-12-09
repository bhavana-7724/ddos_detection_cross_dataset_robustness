# Authoritative Metric Definition Registry (`JNCA_REVISION`)

All experimental metrics across historical audits and newly executed revision runs follow exact definitions below (binary positive class = `1`, benign = `0` unless explicitly stated 3-class):

- **Confusion Counts (`TP, TN, FP, FN`):** Exact integer counts evaluated at documented threshold `tau` (`p >= tau -> 1`, else `0`) or documented multiclass rule (`argmax != 1` where Benign is encoded `1`).
- **Accuracy:** `(TP + TN) / (TP + TN + FP + FN)`.
- **Attack Precision (PPV):** `TP / (TP + FP)` (`0.0` explicitly if `TP + FP == 0`).
- **Attack Recall (TPR / Sensitivity):** `TP / (TP + FN)` (`NaN` if positive support `== 0`).
- **False Positive Rate (FPR):** `FP / (FP + TN)` (`NaN` if negative support `== 0`). Specificity = `1 - FPR`.
- **Attack F1:** `2 * TP / (2 * TP + FP + FN)` (`0.0` explicitly if `2*TP + FP + FN == 0`). Distinct from Macro F1.
- **Macro F1:** Binary: `0.5 * (Attack_F1 + Benign_F1)` where `Benign_F1 = 2 * TN / (2 * TN + FP + FN)`. 3-Class BCCC: unweighted mean of `{Attack, Benign, Suspicious}` F1 scores. **Never compared directly against binary Attack F1.**
- **Balanced Accuracy:** `0.5 * (TPR + TNR)` (`NaN` if either class support is zero).
- **ROC-AUC:** `sklearn.metrics.roc_auc_score(y_true, p_pos)` requiring exact verified positive-class score `p_pos` (for 3-class `[Attack=0, Benign=1, Suspicious=2]`, `p_pos = P(0) + P(2) == 1 - P(1)`).
- **Average Precision (AP):** Step-function precision-recall integral `sklearn.metrics.average_precision_score(y_true, p_pos)`.
- **PR-AUC (Trapezoid):** Linear trapezoidal integral `auc(recall, precision)` over `precision_recall_curve`. Reported distinctly from AP.
- **Domain Harmonic F1 (`H-F1`):** For two represented domains `(BCCC, CICIDS_Fri)`, `H_F1 = 2 * F1_BCCC * F1_CICIDS / (F1_BCCC + F1_CICIDS)` (`0.0` explicitly if `F1_BCCC + F1_CICIDS <= 0`). Distinct from within-domain Attack F1 and Macro F1.
- **Calibration Metrics:** Brier score `mean((p - y)^2)`, Log loss (base e, clipped `[1e-15, 1-1e-15]`), and 15-bin uniform-width Expected Calibration Error (ECE).
- **Robustness Degradation:** `Delta_s = 100 * (F1_0 - F1_s)` percentage points relative to clean `F1_0` at identical threshold `tau`.
