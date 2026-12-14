# Model Card: Historical & Revised Ensembles

- **Historical 3-Class Stack (`checkpoints/stacking_model.pkl`):** 319 `float64` BCCC features (`RF + XGB + CatBoost -> 3-fold OOF LogisticRegression`), `Acc = 0.944205`, `Macro-F1 = 0.877477`.
- **Historical 40-Feature Common Stack (`checkpoints/cross_dataset/common_stacking.pkl`):** 40 raw aligned features (`SimpleImputer`), zero-shot CICIDS2017 `ROC-AUC = 0.298674`.
- **Frozen Mixed-Domain M3 (`jnca_val_selected_model.pkl`):** 28 harmonized `H2` features, `tau*=0.80`, `HF1 = 94.96%` represented, `1.685%` recall on external CIC-DDoS2019.
- **G5 Jitter-Augmented M3:** Concatenates clean `80,000`-flow pool with `N(0, (0.05*sigma_BCCC)^2)` noisy copy (`160,000` flows), improving 18-condition mean corrupted `HF1` from `79.09%` (`G1`) to `90.00%` without resolving external shift.
