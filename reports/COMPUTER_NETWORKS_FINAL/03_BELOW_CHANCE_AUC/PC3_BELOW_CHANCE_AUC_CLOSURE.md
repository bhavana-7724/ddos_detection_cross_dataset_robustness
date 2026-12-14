# PC3 Closure Report: Mathematical & Experimental Explanation of Below-Chance ROC-AUC (0.2987)

- **Status:** COMPLETE (`N = 2,830,743` complete CICIDS2017 verification)
- **Findings:** Independent Mann--Whitney rank-sum matches `sklearn` (`0.298674`, max diff `0.0`), complement identity holds (`0.701326`), embedded XGBoost ranks benign higher than intrusion (`0.252331`, median `0.3804` vs `0.0946`), removing XGBoost restores Soft Voting (`0.517329`), while OOF meta-LR keeps Stacking below chance (`0.476193`).
