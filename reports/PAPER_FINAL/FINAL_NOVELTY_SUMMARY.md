# Final Methodological Novelty & Contribution Summary

**Project:** Robust and Generalizable DDoS Attack Detection in Cloud Computing Using Ensemble Learning  
**Institution:** National Institute of Technology Puducherry (NITPY)  
**File Path:** `reports/PAPER_FINAL/FINAL_NOVELTY_SUMMARY.md`  

---

## 1. Executive Summary of Contributions

This project establishes three rigorously validated, publication-grade contributions to machine-learning-based cloud network security. We explicitly distinguish empirical findings from promotional claims, providing verified bounds for each contribution.

```
                    [ CORE METHODOLOGICAL CONTRIBUTIONS ]
                                      │
     ┌────────────────────────────────┼────────────────────────────────┐
     ▼                                ▼                                ▼
Contribution 1:                  Contribution 2:                  Contribution 3:
Bidirectional Transfer           Multi-Domain Telemetry           Dual-Domain Physical
Asymmetry ($G_1$ vs $G_2$)       Synthesis ($M_0 - M_4$)          Robustness Benchmark
(Structural Protocol Shift)      (Harmonic F1: 94.75%)            (5 Real-World Stress Axes)
```

---

## 2. Contribution 1: Bidirectional Protocol Transfer Asymmetry

### The Core Finding
We conduct the first bidirectional cross-layer transfer evaluation between Cloud Provider Infrastructure (BCCC-cPacket: Layer-4 transport floods) and Enterprise Campus Networks (CICIDS2017: Layer-7 LOIC HTTP application floods).

### Empirical & Theoretical Proof
- **Forward Transfer $G_1$ (BCCC $\to$ CICIDS):** Models experience **probability suppression** ($P_{\max} \le 0.48$). Attack flows complete full TCP handshakes and receive multi-kilobyte HTTP server responses ($B_{\text{bwd}} \gg 0$). The model, trained on unidirectional spoofed traffic ($B_{\text{bwd}} = 0$), misinterprets backward traffic as benign communication.
- **Reverse Transfer $G_2$ (CICIDS $\to$ BCCC):** Models experience **complete detection blindness** ($0.002\%$ recall in CatBoost; $0.000\%$ in RF). The model learns that attacks are sustained, high-volume dialogs, categorizing 1–2 packet L4 micro-bursts as benign background noise with near-100% confidence.
- **Academic Bound:** Proves that zero-shot cross-layer transfer is fundamentally bounded by disjoint feature support. We do not claim zero-shot transfer is solvable purely through threshold heuristics.

---

## 3. Contribution 2: Multi-Domain Telemetry Synthesis ($M_0 - M_4$)

### The Core Finding
To overcome the information-theoretic boundaries of single-source training, we formulated domain-balanced multi-source learning ($M_3$: 20,000 flows per class per domain), eliminating cross-environment failure without negative transfer.

### Empirical Evidence & Model Selection Nuance
- **Harmonic Mean Breakthrough:** Elevates Harmonic Mean F1 across 138,979 held-out test flows from **$0.00\%$ ($M_0$) to $94.75\%$ ($M_3$)**.
- **Preserved In-Domain Defense:** Achieves **$90.12\%$ F1 on BCCC** and **$99.89\%$ F1 on CICIDS Friday**, with an ultra-low target FPR of **$0.0887\%$**.
- **Model Selection Nuance:** Ordinary combined training ($M_2$) and source-weighted training ($M_4$) achieved $0.07\text{ pp}$ higher clean F1 ($94.82\%$). However, $M_3$ was selected based on superior **noise resilience** ($50.07\%$ corrupted F1 vs. $45.05\%$) and lower inference latency ($1.44 \mu\text{s}$ vs. $1.85 \mu\text{s}$).
- **Academic Bound:** We explicitly clarify that $M_3$ represents mixed-domain synthesis evaluated on held-out test partitions from the trained environments, **not zero-shot transfer to an unseen third environment**.

---

## 4. Contribution 3: Dual-Domain Robustness Benchmark

### The Core Finding
We established the first 5-axis dual-domain empirical stress-testing suite evaluating decision tree ensembles under realistic network telemetry corruptions.

### Documented Strengths vs. Honest Weaknesses
- **Strengths:**
  - **Packet Missingness (MCAR):** Maintains $>71.7\%$ F1 on BCCC and $>83.9\%$ F1 on CICIDS even with $30\%$ of features dropped.
  - **Extreme Outliers:** Tree step-thresholds naturally cap extreme spikes ($\pm 5\sigma$), maintaining $79.53\%$ F1 on BCCC and $88.66\%$ F1 on CICIDS at $20\%$ outlier injection.
  - **Prior Probability Shift:** An ultra-low FPR ($0.0887\%$) preserves **$91.93\%$ precision even at $1.0\%$ attack prevalence**, defeating the Base-Rate Fallacy.
  - **Seed Stability:** Variance across seeds 42, 123, 2026 is $\le \pm 0.05\%$.
- **Documented Weaknesses (Limitations):**
  - **Gaussian Noise Sensitivity:** On BCCC, F1 drops steeply to $14.38\%$ at $\sigma=0.50$ due to discrete packet header quantization. We do not claim Gaussian noise robustness is strong on transport floods.
  - **Low-and-Slow Attack Bounds:** Models trained on LOIC achieve only $0.10\%$ recall on untouched Wednesday DoS (Slowloris/Slowhttptest), proving that slow-rate attacks require specialized volumetric profiles.
