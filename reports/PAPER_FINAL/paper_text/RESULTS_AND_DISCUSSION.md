# Section IV: Experimental Results and Discussion

**Project:** Robust and Generalizable DDoS Attack Detection in Cloud Computing Using Ensemble Learning  
**Institution:** National Institute of Technology Puducherry (NITPY)  
**File Path:** `reports/PAPER_FINAL/paper_text/RESULTS_AND_DISCUSSION.md`  

---

## 1. Experimental Setup

### A. Telemetry Datasets and Problem Formulation
We evaluate our detection framework across two distinct network benchmark datasets reflecting divergent infrastructure architectures:
1. **BCCC-cPacket-Cloud-DDoS-2024:** Collected in a cloud computing testbed by the Canadian Institute for Cybersecurity (CIC) and cPacket Networks. The dataset comprises $700,774$ labeled flows spanning Layer-4 transport floods (TCP SYN, ACK, RST, and UDP floods) and genuine cloud enterprise traffic.
2. **CICIDS2017 Friday Afternoon DDoS:** Collected on an enterprise campus testbed at the University of New Brunswick, comprising $225,745$ flows characterized by Low Orbit Ion Cannon (LOIC) Layer-7 HTTP application-layer floods.
3. **CICIDS2017 Wednesday Afternoon DoS:** Utilized as an untouched external benchmark ($50,000$ stratified flow sample from $692,703$ total flows) containing low-and-slow DoS attacks (DoS Hulk, GoldenEye, Slowloris, Slowhttptest).

### B. Split Protocol and Feature Harmonization
Each dataset was partitioned using a strict 70/15/15 stratified train/validation/test split with random seed $42$. To maintain experimental control and computational parity within local disk constraints ($1.99\text{ GB}$ available), models were trained on fixed $80,000$-sample training partitions. Preprocessing parameters (median values, clipping limits) were fitted strictly on training partitions.

Features were harmonized into a 28-dimensional invariant representation ($\mathcal{H}_2$) that resolves semantic and unit discrepancies between datasets:
- Flow durations are standardized to seconds.
- Volumetric counters are stabilized via logarithmic rate transformations ($\log_{10}(1 + \text{rate})$).
- Non-generalizable identifiers (IP addresses, ports, timestamps, flow IDs) were audited and strictly excluded.
- Protocol-invariant behavioral metrics—including byte symmetry ratio ($R_{\text{byte}} = \frac{B_{\text{fwd}}}{B_{\text{tot}}}$), packet symmetry ratio ($R_{\text{pkt}}$), average packet size, and forward header volume ratios—were engineered to capture structural traffic properties.

---

## 2. Baseline In-Domain Classification

When evaluated under traditional Independent and Identically Distributed (i.i.d.) assumptions, all three baseline classifier architectures (Random Forest, XGBoost, and CatBoost) demonstrate strong in-domain detection performance on the held-out test partitions ($N=105,117$ for BCCC; $N=33,862$ for CICIDS Friday).

As detailed in Table II, CatBoost achieves an in-domain Accuracy of $92.41\%$, an Attack Recall of $84.38\%$, an Attack Precision of $96.69\%$, an Attack F1 of $90.12\%$, and a False Positive Rate (FPR) of $2.01\%$ on BCCC. On CICIDS2017, all models achieve $>99.8\%$ Accuracy and $>99.89\%$ Attack F1, with false positive rates below $0.09\%$. The soft-voting ensemble marginally improves in-domain accuracy ($92.51\%$ on BCCC, $99.89\%$ on CICIDS), while the stacking meta-classifier achieves comparable metrics.

---

## 3. Bidirectional Cross-Dataset Generalization

To investigate cross-environment transfer, we conducted bidirectional experiments between cloud infrastructure and enterprise campus environments:
- **Forward Transfer $G_1$ (BCCC $\to$ CICIDS2017):** Classifiers trained strictly on BCCC were evaluated on held-out CICIDS Friday DDoS flows.
- **Reverse Transfer $G_2$ (CICIDS2017 $\to$ BCCC):** Classifiers trained strictly on CICIDS Friday DDoS were evaluated on held-out BCCC flows.

### A. Forward Transfer Failure Mode (Probability Compression)
In the $G_1$ direction, all models experience severe performance degradation under the default classification threshold ($\tau=0.50$):
- Random Forest: Attack Recall drops to **$0.00\%$** (F1 = $0.00\%$, FPR = $7.66\%$).
- XGBoost: Attack Recall is **$0.01\%$** (F1 = $0.01\%$, FPR = $11.70\%$).
- CatBoost: Attack Recall is **$0.00\%$** (F1 = $0.00\%$, FPR = $14.31\%$).

This failure stems from protocol divergence. In BCCC (Layer-4 transport floods), attacks consist of spoofed, unidirectional packets where backward bytes are strictly zero ($B_{\text{bwd}} = 0$). In CICIDS2017 (Layer-7 LOIC), the attack completes full TCP handshakes and receives large HTTP server responses ($B_{\text{bwd}} \gg 0$). The presence of return traffic causes tree splits to suppress predicted attack probabilities below $0.50$ ($P_{\max} \le 0.48$). Lowering the operating threshold to $\tau=0.25$ recovers attack recall up to $21.35\%$ in Random Forest, but at the cost of an unacceptable $60.32\%$ false alarm rate.

### B. Reverse Transfer Failure Mode (Complete Blindness)
In the $G_2$ direction, the degradation is even more pronounced:
- Random Forest: Attack Recall is **$0.00\%$** (F1 = $0.00\%$, FPR = $0.00\%$).
- CatBoost: Attack Recall is **$0.002\%$** (F1 = $0.005\%$, FPR = $0.12\%$).

Classifiers trained on Layer-7 HTTP floods learn that attacks are high-volume, multi-packet client-server exchanges. When presented with BCCC Layer-4 attacks (consisting of 1–2 packet micro-bursts), the model categorizes these flows as transient benign background traffic with near-certainty. Even when the decision threshold is lowered to $\tau=0.10$, recall remains below $0.02\%$.

These empirical findings demonstrate that cross-dataset generalization between transport and application layers is **asymmetric** and structurally bounded by the support of the training data.

---

## 4. Mixed-Domain Learning Performance

To overcome the boundaries of zero-shot single-domain transfer, we evaluated five training configurations ($M_0$ through $M_4$):
- $M_0$: BCCC-Only ($N=80,000$).
- $M_1$: CICIDS-Only ($N=80,000$).
- $M_2$: Combined Multi-Domain ($40,000$ BCCC + $40,000$ CICIDS, unweighted).
- $M_3$: Domain-Balanced Multi-Domain ($20,000$ per class per domain, stratified).
- $M_4$: Source-Weighted Multi-Domain (domain balancing weights).

### Quantitative Multi-Domain Results
To evaluate cross-domain performance without favoring the source domain, we evaluate the Harmonic Mean F1 Score ($H_{\text{F1}}$):
$$H_{\text{F1}} = \frac{2 \cdot F_{1,\text{BCCC}} \cdot F_{1,\text{CICIDS}}}{F_{1,\text{BCCC}} + F_{1,\text{CICIDS}}}$$

As shown in Table IV and Figure 3:
- Single-source models collapse on the opposite domain: $M_0$ achieves $H_{\text{F1}} = 0.00\%$, while $M_1$ achieves $H_{\text{F1}} = 0.01\%$.
- In contrast, $M_2$, $M_3$, and $M_4$ preserve in-domain detection on BCCC ($90.12\% - 90.24\%$ F1) while simultaneously achieving near-perfect detection on CICIDS Friday ($99.89\% - 99.90\%$ F1).
- Harmonic Mean F1 increases to **$94.75\%$ in $M_3$** and **$94.82\%$ in $M_2$ and $M_4$**.
- False positive rates remain low: $2.01\%$ on BCCC and **$0.0887\%$ on CICIDS Friday**.

*Important Clarification:* We explicitly emphasize that $M_2 - M_4$ represent mixed-domain training evaluated on held-out records from the trained environments, **not zero-shot transfer to an unseen third environment**.

---

## 5. Dual-Domain Robustness and Stress Testing

We stress-tested the domain-balanced model ($M_3$) and baseline configurations across five operational degradation axes on both held-out test sets:

### A. Continuous Gaussian Sensor Noise ($\sigma \in [0.0, 0.50]$)
Adding Gaussian noise $\epsilon \sim \mathcal{N}(0, \sigma^2 \cdot \mathbf{s}_{\text{train}})$ degrades detection performance significantly on BCCC:
- At $\sigma=0.01$, BCCC F1 drops from $90.12\%$ to $50.35\%$, and at $\sigma=0.50$, it reaches $14.38\%$.
- On CICIDS, degradation is more gradual: F1 remains $92.53\%$ at $\sigma=0.01$ and $43.37\%$ at $\sigma=0.50$.
- *FPR Conservation:* Importantly, Gaussian noise does not trigger a false alarm explosion. BCCC FPR decreases monotonically from $2.01\%$ to $0.69\%$ at $\sigma=0.50$, while CICIDS FPR remains below $0.36\%$. The model responds to uncertainty by classifying perturbed flows as benign.

### B. Telemetry Packet Missingness ($p \in [0\%, 30\%]$)
Simulating Missing Completely at Random (MCAR) telemetry loss with training-median imputation reveals linear degradation:
- At $10\%$ feature loss, BCCC F1 is $86.47\%$ (a $3.65\text{ pp}$ drop) and CICIDS F1 is $98.62\%$ ($1.27\text{ pp}$ drop).
- At $30\%$ feature loss, BCCC F1 remains at $71.76\%$ and CICIDS F1 remains at $83.98\%$, with FPR remaining below $1.26\%$ on BCCC and $0.26\%$ on CICIDS.

### C. Extreme Outlier Contamination ($p \in [0\%, 20\%]$)
Injecting extreme $\pm 5\sigma$ feature spikes demonstrates the inherent robustness of decision tree step functions:
- At $5\%$ outlier contamination, BCCC F1 drops only $2.44\text{ pp}$ to $87.68\%$, and CICIDS F1 drops $2.58\text{ pp}$ to $97.31\%$.
- Even at $20\%$ contamination, BCCC F1 remains at $79.53\%$ and CICIDS F1 remains at $88.66\%$.

### D. Prior Probability Shift ($1\%$ to $40\%$ Attack Prevalence)
Evaluating attack prevalence variation on the CICIDS test partition demonstrates that Balanced Accuracy remains $\ge 99.83\%$ across all regimes. Because our model achieves an FPR of $0.0887\%$, Precision remains **$91.93\%$ even when attack prevalence drops to $1.0\%$**, mitigating the classic Base-Rate Fallacy.

### E. Repeatability Across Random Seeds
Evaluating seeds $42, 123, 2026$ yields negligible variance: BCCC F1 is $90.17\% \pm 0.05\%$ and CICIDS F1 is $99.90\% \pm 0.01\%$.

---

## 6. Systematic Ablation Study

Table VI summarizes our nine-stage ablation sequence ($A_0 - A_8$):
1. **$A_0 \to A_1$ (Unit Harmonization):** Standardizing time and byte scales improves target transfer F1 from $0.43\%$ to $12.18\%$.
2. **$A_1 \to A_2$ (Log-Rate Stabilization):** Applying $\log_{10}(1 + \text{rate})$ stabilizes heavy-tailed rate metrics, increasing zero-shot precision to $36.85\%$ and F1 to $14.27\%$.
3. **$A_2 \to A_3$ (Behavioral Invariants):** Incorporating directional symmetry ratios formalizes protocol structure while preserving in-domain accuracy ($92.83\%$).
4. **$A_4, A_5, A_6$ (Classifier & Ensemble Tuning):** Evaluated single-source models and ensembles under $\mathcal{H}_2$. All single-source configurations hit an information-theoretic ceiling (zero-shot target F1 $\le 0.11\%$).
5. **$A_7$ (Multi-Domain Training):** Introducing domain-balanced training creates the decisive inflection point, elevating target F1 to $99.89\%$ and Harmonic F1 to $94.75\%$.
6. **$A_8$ (Robustness Augmentation):** Adding $10\%$ feature masking during training improves corrupted in-domain validation Macro F1 from $89.26\%$ to $90.21\%$, but does not improve cross-domain transfer ($0.00\%$ recall).

---

## 7. Discussion

### A. Why Single-Source Zero-Shot Transfer Fails
The empirical failure of zero-shot transfer is not a flaw in Random Forest, XGBoost, or CatBoost; it is an inevitable consequence of disjoint feature support across protocol layers. When a model trained exclusively on unidirectional L4 SYN floods encounters bidirectional L7 HTTP dialogs, the presence of backward traffic ($B_{\text{bwd}} > 0$) acts as an unobserved covariate shift that suppresses attack probabilities. Conversely, models trained on L7 HTTP dialogs interpret 1-packet L4 floods as benign background noise.

### B. What Multi-Domain Training Achieves
Exposing the model to samples from both environments ($M_3$) enables tree induction algorithms to establish split partitions that accommodate both unidirectional transport floods and bidirectional application floods. Crucially, this is achieved without negative transfer: in-domain detection on BCCC ($90.12\%$) and CICIDS ($99.89\%$) remains on par with dedicated single-domain models.

### C. Individual Classifiers vs. Ensembles
Our multi-objective benchmark (Table IV) reveals that individual CatBoost models trained under Configuration $M_3$ outperform soft-voting ensembles in composite scoring ($0.7258$ vs. $0.6892$). CatBoost achieves an inference latency of **$1.44 \mu\text{s}$ per flow** and a model size of **$118 \text{ KB}$**, whereas the ensemble requires $10.82 \mu\text{s}$ and $6.1 \text{ MB}$ while providing no statistically meaningful gain in accuracy ($94.86\%$ vs. $94.75\%$) and demonstrating lower noise tolerance ($47.21\%$ vs. $50.07\%$).

---

## 8. Limitations and Threats to Validity

1. **Protocol Coverage:** While BCCC and CICIDS2017 cover major transport and application floods, evaluating on the untouched CICIDS Wednesday DoS dataset revealed that models trained on LOIC do not detect low-and-slow DoS attacks (Slowloris/Slowhttptest) at standard thresholds ($0.10\%$ recall), despite maintaining a reasonable ranking capability ($\text{ROC-AUC} = 0.8853$).
2. **Synthetic Telemetry Artifacts:** Synthetic flood generation tools generate repeated identical 1-packet flows, causing feature duplication across random train/test splits. However, our deduplicated evaluation confirmed that performance remains $\ge 92.2\%$ on BCCC and $\ge 99.9\%$ on CICIDS without duplicates.
3. **Noise Sensitivity:** We explicitly report that while the framework is resilient to telemetry missingness and extreme outliers, detection performance degrades sharply under additive continuous Gaussian noise ($\sigma \ge 0.05$) on BCCC, due to the discrete quantization of handshake features.
