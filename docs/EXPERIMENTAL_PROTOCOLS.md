# Experimental Protocols

All protocols are strictly indexed in the 76-row Master Experimental Registry ([`results/reproducibility/MASTER_REGISTRY_30FIELDS.csv`](../results/reproducibility/MASTER_REGISTRY_30FIELDS.csv)) and parameterized under [`configs/experiments/protocols.yaml`](../configs/experiments/protocols.yaml).

## 1. Label Formulations
- **Historical 3-Class (BCCC-2024):** `0: Attack`, `1: Benign`, `2: Suspicious` (`490,541` train / `105,116` val / `105,117` test).
- **Harmonised Binary (`H2`):** `y = 1` encodes `{Attack, Suspicious}` on BCCC or `Label != BENIGN` on CIC datasets; `y = 0` encodes `Benign`. A sensitivity check excluding all `59,106` BCCC Suspicious flows (`N=641,668`) confirms zero-shot CICIDS Friday recall remains `0.00%` ([`STRICT_BENIGN_VS_ATTACK_AUDIT.csv`](../results/cross_dataset/STRICT_BENIGN_VS_ATTACK_AUDIT.csv)).

## 2. Strict-Split Protocols (`S0`–`S4`)
To decouple split leakage from training sample size (`490k` vs. `80k`), both full outer splits and `80,000`-flow subsamples are evaluated for **both CatBoost and OOF Stacking**:
- **`S0` Random Stratified (`70/15/15`):** Standard row-level split (`490,541 / 105,116 / 105,117`).
- **`S1` Feature-Vector Disjoint:** `StratifiedGroupKFold` grouped by canonical rounded `H2` row hash (`0` test or internal OOF vector overlap).
- **`S2` Host-Pair Disjoint:** `StratifiedGroupKFold` grouped by undirected `min(ip_A, ip_B)--max(ip_A, ip_B)` (`457,254 / 121,760 / 121,760`, `0` OOF host-pair leakage).
- **`S3` Chronological:** Timestamp-ordered splits (`70/15/15` BCCC; `65/15/20` CICIDS Fri) with forward-time expanding-block OOF stacking so future traffic never informs earlier OOF predictions.
- **`S4` Capture-Day 4 Holdout:** Trains/validates on BCCC Days 1–3 (`523,000 / 92,295`) and tests exclusively on unseen Day 4 (`85,479`), holding out `5` unseen attack activities.

## 3. Mixed-Domain Sampling (`M0`–`M4`) & Threshold Lock (`tau* = 0.80`)
- **`M0` / `M1`:** Single-source `80k` BCCC-only or CICIDS-Friday-only.
- **`M2` / `M4`:** `40k` BCCC + `40k` CICIDS Friday (`M4` adds inverse domain weights).
- **`M3` (Represented Balance):** `20,000` flows per `(domain x class)` cell (`80,000` total) with zero synthetic oversampling.
- **Validation Threshold Selection:** Pre-test sweep `tau in {0.10, 0.15, ..., 0.90}` on `BCCC_Val + CICIDS_Fri_Val` selects `tau* = 0.80` maximising `H_F1` (`94.96%`) subject to `mean FPR <= 0.05`. Diagnostic `tau = 0.50` is reported alongside everywhere.

## 4. Multi-Seed Corruption Robustness Suite (`17` Conditions)
Five models (`Frozen_M3_Stacking`, `G1_MixedM3_Stacking`, `G5_JitterAug_Stacking`, `G7_RobustnessBlend`, `M3_RF`) are evaluated across seeds `{42, 123, 2026}` at each model's own validation threshold under:
1. Post-feature additive Gaussian noise (`sigma in {0.01, 0.05, 0.10, 0.20}` * BCCC `sigma_tr`, clipped `>= 0`).
2. Type-aware physical corruption (`sigma in {0.01, 0.05, 0.10, 0.20}` on raw counters before deterministic `H2` recomputation).
3. Independent MCAR missingness (`rate in {0.05, 0.10, 0.20}`, training-median imputed).
4. Group-structured missingness (`rates 0.10/0.20`, `headers 0.10`, `length_moments 0.10`).
5. Outlier contamination (`frac in {0.01, 0.05, 0.10}`).
External robustness uses a stratified `100,000`-row `CIC-DDoS2019` slice preserving all `8,802` Benign rows, kept distinct from full `N=916,859` clean external evaluation. These operators simulate telemetry faults, not white-box adversarial attacks.
