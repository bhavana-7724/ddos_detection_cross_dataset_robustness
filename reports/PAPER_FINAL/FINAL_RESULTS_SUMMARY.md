# Final Scientific Results Summary

**Project:** Robust and Generalizable DDoS Attack Detection in Cloud Computing Using Ensemble Learning  
**Institution:** National Institute of Technology Puducherry (NITPY)  
**File Path:** `reports/PAPER_FINAL/FINAL_RESULTS_SUMMARY.md`  

---

## 1. Master Performance Overview

This document summarizes the verified performance metrics across all experimental phases of the project. All numbers have been verified from raw predictions with strict sample conservation assertions ($\text{TP} + \text{FP} + \text{TN} + \text{FN} = N_{\text{total}}$).

```
[ IN-DOMAIN BCCC ]    ──>  Accuracy: 92.41%  |  Attack Recall: 84.38%  |  Attack F1: 90.12%  |  FPR: 2.01%
[ IN-DOMAIN CICIDS ]  ──>  Accuracy: 99.88%  |  Attack Recall: 99.85%  |  Attack F1: 99.89%  |  FPR: 0.09%
[ G1 TRANSFER ]       ──>  Target Recall @ tau=0.50: 0.00%  |  Target Recall @ tau=0.25: 21.35% (FPR: 60.32%)
[ G2 TRANSFER ]       ──>  Target Recall @ tau=0.50: 0.00%  |  Target Recall @ tau=0.10: 0.02% (FPR: 0.27%)
[ M3 MULTI-DOMAIN ]   ──>  Harmonic Mean F1: 94.75%  |  BCCC F1: 90.12%  |  CICIDS F1: 99.89%  |  CICIDS FPR: 0.089%
[ DEDUPLICATED ]      ──>  BCCC Dedup F1: 92.24%  |  CICIDS Dedup F1: 99.91%
[ GROUP HOLDOUT ]     ──>  Held-Out Attack Families F1: 84.68%  |  Recall: 73.44%
[ UNTOUCHED DoS ]     ──>  Wednesday DoS ROC-AUC: 0.8853  |  PR-AUC: 0.7430
```

---

## 2. Bidirectional Generalization Results (Table III)

Evaluated across $138,979$ held-out test flows ($N=105,117$ for BCCC; $N=33,862$ for CICIDS Friday DDoS):

| Transfer Direction | Architecture | In-Domain Source Acc | In-Domain Source F1 | Target Acc ($\tau=0.50$) | Target Recall ($\tau=0.50$) | Target F1 ($\tau=0.50$) | Target FPR ($\tau=0.50$) | Target Recall (Calibrated) | Target Precision (Calibrated) | Target F1 (Calibrated) | Target FPR (Calibrated) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **$G_1$: BCCC $\to$ CICIDS** | Random Forest | 92.90% | 90.73% | 39.97% | 0.00% | 0.00% | **7.66%** | **21.35%** | **31.68%** | **25.51%** | 60.32% |
| **$G_1$: BCCC $\to$ CICIDS** | XGBoost | 92.85% | 90.65% | 38.23% | 0.01% | 0.01% | 11.70% | 0.09% | 0.24% | 0.13% | 51.63% |
| **$G_1$: BCCC $\to$ CICIDS** | CatBoost | 92.68% | 90.40% | 37.09% | 0.00% | 0.00% | 14.31% | 0.05% | 0.15% | 0.07% | 40.48% |
| **$G_1$: BCCC $\to$ CICIDS** | Soft Voting (Equal) | 92.87% | 90.67% | 38.29% | 0.00% | 0.00% | 11.55% | 0.05% | 0.12% | 0.07% | 53.23% |
| **$G_1$: BCCC $\to$ CICIDS** | Soft Voting (Gen-Aware)| 92.77% | 90.52% | 37.77% | 0.00% | 0.00% | 12.76% | 0.03% | 0.07% | 0.04% | 49.80% |
| **$G_1$: BCCC $\to$ CICIDS** | Stacking Ensemble | 92.81% | 90.70% | 35.07% | 0.00% | 0.00% | 18.99% | 0.03% | 0.08% | 0.04% | 53.55% |
| **$G_2$: CICIDS $\to$ BCCC** | Random Forest | **99.94%** | **99.95%** | **58.96%** | 0.00% | 0.00% | **0.00%** | 0.02% | 5.59% | 0.05% | 0.27% |
| **$G_2$: CICIDS $\to$ BCCC** | XGBoost | 99.93% | 99.94% | 58.92% | 0.005% | 0.009% | 0.07% | 0.005% | 2.56% | 0.009% | 0.12% |
| **$G_2$: CICIDS $\to$ BCCC** | CatBoost | 99.94% | 99.95% | 58.89% | 0.002% | 0.005% | 0.12% | 0.016% | 5.30% | 0.032% | 0.20% |
| **$G_2$: CICIDS $\to$ BCCC** | Soft Voting (Equal) | 99.93% | 99.94% | 58.94% | 0.000% | 0.000% | 0.04% | 0.009% | 3.33% | 0.018% | 0.19% |
| **$G_2$: CICIDS $\to$ BCCC** | Soft Voting (Gen-Aware)| 99.94% | 99.95% | 58.92% | 0.002% | 0.005% | 0.06% | 0.012% | 4.13% | 0.023% | 0.19% |
| **$G_2$: CICIDS $\to$ BCCC** | Stacking Ensemble | 99.94% | 99.95% | 58.92% | 0.002% | 0.005% | 0.08% | 0.005% | 2.53% | 0.009% | 0.12% |

---

## 3. Multi-Domain Telemetry Synthesis (Table IV)

| Paradigm ID | Training Distribution Strategy | BCCC Test F1 | BCCC Test FPR | CICIDS Friday F1 | CICIDS Friday FPR | Harmonic Mean F1 ($H_{\text{F1}}$) | Deduplicated BCCC F1 | Deduplicated CICIDS F1 | Multi-Objective Score |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **$M_0$** | BCCC-Only ($80\text{k}$) | 90.40% | 1.24% | 0.00% | 14.31% | **0.00%** | N/A | N/A | N/A |
| **$M_1$** | CICIDS-Only ($80\text{k}$) | 0.005% | **0.12%** | 99.95% | **0.04%** | **0.01%** | N/A | N/A | N/A |
| **$M_2$** | Combined ($40\text{k} + 40\text{k}$) | 90.24% | 1.31% | 99.90% | 0.07% | **94.82%** | 92.56% | 99.91% | 0.7100 |
| **$M_3$** | Domain-Balanced ($20\text{k}$/class/domain) | **90.12%** | 2.01% | **99.89%** | 0.089% | **94.75%** | **92.24%** | **99.91%** | **0.7258 (WINNER)** |
| **$M_4$** | Source-Weighted ($40\text{k} + 40\text{k}$) | 90.24% | 1.31% | 99.90% | 0.07% | **94.82%** | 92.56% | 99.91% | 0.7103 |

---

## 4. Robustness Stress-Testing Results (Table V)

Evaluated on the final selected model (CatBoost $M_3$) across 3-trial averages ($\mu \pm \sigma$):

### A. Gaussian Jitter Perturbation ($\sigma \in [0.0, 0.50]$)
- $\sigma = 0.00$: BCCC F1 = $90.12\%$, CICIDS F1 = $99.89\%$, BCCC FPR = $2.01\%$, CICIDS FPR = $0.089\%$
- $\sigma = 0.01$: BCCC F1 = $50.35\%$, CICIDS F1 = $92.53\%$, BCCC FPR = $1.85\%$, CICIDS FPR = $0.105\%$
- $\sigma = 0.05$: BCCC F1 = $36.23\%$, CICIDS F1 = $80.62\%$, BCCC FPR = $1.05\%$, CICIDS FPR = $0.132\%$
- $\sigma = 0.10$: BCCC F1 = $30.06\%$, CICIDS F1 = $71.76\%$, BCCC FPR = $0.84\%$, CICIDS FPR = $0.136\%$
- $\sigma = 0.20$: BCCC F1 = $23.92\%$, CICIDS F1 = $61.12\%$, BCCC FPR = $0.72\%$, CICIDS FPR = $0.164\%$
- $\sigma = 0.50$: BCCC F1 = $14.38\%$, CICIDS F1 = $43.37\%$, BCCC FPR = $0.69\%$, CICIDS FPR = $0.364\%$

### B. Telemetry Missingness (MCAR Imputed)
- Missing $0\%$: BCCC F1 = $90.12\%$, CICIDS F1 = $99.89\%$
- Missing $5\%$: BCCC F1 = $88.44\%$, CICIDS F1 = $99.60\%$
- Missing $10\%$: BCCC F1 = $86.47\%$, CICIDS F1 = $98.62\%$
- Missing $20\%$: BCCC F1 = $80.78\%$, CICIDS F1 = $93.77\%$
- Missing $30\%$: BCCC F1 = $71.76\%$, CICIDS F1 = $83.98\%$

### C. Extreme Outliers ($\pm 5\sigma$ Contamination)
- Contamination $0\%$: BCCC F1 = $90.12\%$, CICIDS F1 = $99.89\%$
- Contamination $1\%$: BCCC F1 = $89.65\%$, CICIDS F1 = $99.37\%$
- Contamination $5\%$: BCCC F1 = $87.68\%$, CICIDS F1 = $97.31\%$
- Contamination $10\%$: BCCC F1 = $85.06\%$, CICIDS F1 = $94.59\%$
- Contamination $20\%$: BCCC F1 = $79.53\%$, CICIDS F1 = $88.66\%$

---

## 5. Computational Profiling (Table VII)

- **Training Time (80,000 flows):** $3.48\text{ seconds}$
- **Inference Latency:** **$1.44 \mu\text{s}$ per flow** ($>694,000\text{ flows/second}$ on single core)
- **Model Size on Disk:** **$118.0\text{ KB}$**
- **RAM Footprint:** $<15\text{ MB}$
- **Wire-Speed Line-Rate Feasibility:** Supported on 100 Gbps network interfaces via kernel-bypass (eBPF / XDP).
