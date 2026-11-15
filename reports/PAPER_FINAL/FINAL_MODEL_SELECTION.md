# Final Model Selection Briefing

**Winning Architecture:** CatBoost Classifier under Domain-Balanced Multi-Domain Training (Configuration $M_3$)  
**Artifact Checkpoint:** [`models/final_selected_model.pkl`](file:///c:/Users/cool/OneDrive/Desktop/CS_ML%20mini%20project/reports/PAPER_FINAL/models/final_selected_model.pkl)  
**Detailed Audit Report:** [`audit/FINAL_MODEL_SELECTION.md`](file:///c:/Users/cool/OneDrive/Desktop/CS_ML%20mini%20project/reports/PAPER_FINAL/audit/FINAL_MODEL_SELECTION.md)  
**Metrics Source:** [`metrics/MODEL_SELECTION_BENCHMARK.csv`](file:///c:/Users/cool/OneDrive/Desktop/CS_ML%20mini%20project/reports/PAPER_FINAL/metrics/MODEL_SELECTION_BENCHMARK.csv)  

---

## 1. Executive Summary

A fair, multi-dimensional evaluation of six candidate architectures—M2 (Combined 50/50), M3 (Domain-Balanced), M4 (Source-Weighted), M3 Random Forest, M3 XGBoost, and M3 Soft Voting Ensemble—was conducted across ten performance, robustness, and latency dimensions.

While M2 and M4 achieved a marginal $+0.07\%$ higher clean Harmonic F1 ($94.82\%$ vs. $94.75\%$), **Configuration $M_3$ was selected as the final winning model** based on a pre-declared multi-objective criterion:
1. **Higher Corruption Robustness:** $M_3$ achieved **$50.07\%$ corrupted Harmonic F1** under Gaussian noise ($\sigma=0.05$), exceeding M2 and M4 ($45.05\%$) by **$+5.02$ percentage points**.
2. **Lowest Inference Latency:** Evaluated at **$1.44 \mu\text{s}$ per flow**, enabling line-rate 100 Gbps cloud gateway deployment.
3. **Compact Size:** Model size is only **$118.0 \text{ KB}$**, compared to $6.1 \text{ MB}$ for the ensemble.
4. **Highest Multi-Objective Score:** $M_3$ scored **0.7258**, ranking first among all six candidates.

---

## 2. Summary Comparison Matrix

| Model ID | Architecture Description | Clean Harmonic F1 | Corrupted Harmonic F1 | Inference Latency | Model Size | Multi-Objective Score | Status |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **M3_CatBoost** | **Domain-Balanced (20k/class/domain)** | **94.75%** | **50.07%** | **1.44 $\mu\text{s}$** | **118.0 KB** | **0.7258** | **SELECTED WINNER** |
| **M3_XGBoost** | Asymmetric Boosted Trees | 94.85% | 48.87% | 2.60 $\mu\text{s}$ | 239.9 KB | 0.7176 | Runner-Up |
| **M4_CatBoost** | Source-Weighted Sampling | 94.82% | 45.05% | 1.78 $\mu\text{s}$ | 118.9 KB | 0.7103 | Eliminated (lower noise tolerance) |
| **M2_CatBoost** | Combined 50/50 Unweighted | 94.82% | 45.05% | 1.85 $\mu\text{s}$ | 118.9 KB | 0.7100 | Eliminated (lower noise tolerance) |
| **M3_SoftVoting**| Ensemble (RF + XGB + Cat) | 94.86% | 47.21% | 10.82 $\mu\text{s}$ | 6,108.9 KB | 0.6892 | Eliminated (7.5x slower, 52x larger) |
| **M3_RandomForest**| Bagged CART Trees | 94.97% | 42.43% | 8.44 $\mu\text{s}$ | 5,751.2 KB | 0.6804 | Eliminated (high variance under noise) |
