# Final Scientific Research Report — JNCA Submission Revision

**Manuscript Title:** *When DDoS Detectors Fail to Transfer: Flow Harmonization, Ensemble Learning, and Robustness Across Network Datasets*  
**Target Venue:** *Journal of Network and Computer Applications* (Elsevier)  
**Verification Layer:** [`07_VERIFICATION_REPORT.md`](07_VERIFICATION_REPORT.md) (**104 / 104 checks passed**, Exit Code `0`)

---

## 1. Executive Summary of Verified Scientific Findings

This validation suite resolves all methodological weaknesses identified during manuscript revision across three distinct network telemetry benchmarks (`BCCC-cPacket-Cloud-DDoS-2024`, `CICIDS2017`, and `CIC-DDoS2019`):

### Finding 1 — In-Domain Random-Split Accuracy Overstates Generalization Under Leakage & Temporal Drift
- Exact 64-bit canonical row hashing reveals **72.82%** duplicate feature vectors across all `700,774` BCCC rows under Mode $\mathcal{H}_2$ (28 features), including **1,586 unique vectors (397,995 flows, 56.79%)** with conflicting Benign/Attack labels due to identical single-packet handshake traffic.
- Under the original 80k random split, **70.70%** of BCCC test rows match an exact training feature vector and **97.97%** share an undirected IP pair with training (`99.59%` in CICIDS2017 Friday).
- Evaluated identically with CatBoost $\mathcal{H}_2$:
  - **Protocol A (Random Split):** `90.40%` Attack F1 (`83.95%` Recall, `1.24%` FPR).
  - **Protocol B (Pre-Split Deduplicated, 0% Overlap):** `93.09%` Attack F1 (`89.72%` Recall, `3.65%` FPR).
  - **Protocol C1 (IP-Pair Group-Disjoint 5-Fold):** Drops to **`81.48%` Attack F1** (`69.83%` Recall, `0.75%` FPR) — an **-8.92 pp** drop.
  - **Protocol D1 (Unseen Capture Day 4, 2023-12-19):** Drops to **`69.84%` Attack F1** (`58.00%` Recall, `5.75%` FPR) — a **-20.56 pp** drop.
- **Metadata Confinement Discovery:** In CICIDS2017 Friday DDoS (`GeneratedLabelledFlows.zip`), **100.0% of DDoS attacks (`128,027 / 128,027`)** traverse one single undirected host pair (`172.16.0.1 <-> 192.168.10.50`) over 21 minutes, making IP-pair group splitting on Friday DDoS mathematically impossible.

### Finding 2 — Why the 40-Feature Baseline Collapsed to 0.27% Attack Recall (`CICIDS2017`, $N=2,830,743$)
- Reproducing `checkpoints/cross_dataset/common_stacking.pkl` across all 8 CICIDS2017 CSVs verifies **75.0543% Accuracy**, **0.2719% Recall** (`1,516 / 557,646` TPs), **0.4275% F1**, **6.5998% FPR**, and **ROC-AUC = 0.2987**.
- Root-cause decomposition across base learners reveals three coupled failure mechanisms:
  1. **Tool Unit & Semantic Mismatch (H1/H4):** Uncorrected duration units ($\mu s$ vs $s$), cumulative vs binary flag counts (`syn_flag_counts` PSI = `6.63`), and socket-buffer shifts (`fwd_init_win_bytes` PSI = `1.97`).
  2. **Protocol-Layer Disjointness (H2):** **53.9%** of BCCC test attacks have `bwd_packets == 0` (unidirectional L4 floods) vs **20.7%** in CICIDS2017 (`abs_payload_asym` PSI = `2.69`). On 28-feature $\mathcal{H}_2$ `G1` CatBoost, `DDoS` yields `0.00%` recall (`AUC = 0.1070`) while non-DDoS `PortScan` reaches `AUC = 0.6317`.
  3. **Meta-Learner Probability Suppression (H6):** Base `40Feat_CatBoost` detects **19.03%** of all CICIDS2017 attacks (**45.39%** on `DDoS`, `AUC = 0.6974`) and `40Feat_XGB` detects **16.67%**, yet meta-logistic calibration squashes **99.00%** of attacks below `0.50` (`median = 0.0792`), collapsing final stacking recall to `0.27%`.

### Finding 3 — Validation-Only Model Selection Identifies `M3_Stacking` Over Exploratory `M3_CatBoost`
- Auditing `src/paper_final/execute_final_pipeline.py` proves prior selection of `M3_CatBoost` (`0.7258`) exposed both Clean Test and Wednesday DoS metrics inside its ranking formula and omitted `M3_Stacking`.
- Under our pre-declared strict validation-only criterion ($S_{\text{val}}$), **`M3_Stacking` wins (`0.8474` vs `0.8364` for `M3_CatBoost`)** because its validation corrupted Harmonic F1 at $\sigma=0.05$ (`68.62%`) exceeds `M3_CatBoost` (`50.07%`) by **+18.55 pp**, alongside `94.89%` clean validation Harmonic F1. On development-exposed held-out splits from the two represented domains, `M3_Stacking` attains **90.27% BCCC F1** and **99.92% CICIDS2017 Friday F1** (`Harmonic F1 = 94.85%`).

### Finding 4 — Mixed-Domain High Scores Do Not Transfer Zero-Shot to Unseen `CIC-DDoS2019` (`N=916,859`)
- Evaluated strictly zero-shot on `CIC-DDoS2019` `03-11` (`Portmap.csv` + `UDPLag.csv`, 99.04% attack prevalence, negative `Fwd Header Length` overflows deterministically clipped $\ge 0$):
  - **Full `CIC-DDoS2019` ($\tau=0.50$):** Recall drops to **1.70%** (`1.69%` at validation-calibrated $\tau^*=0.80$), Balanced Accuracy = **50.58%**, Benign FPR = **0.55%**, Precision = **99.69%**, ROC-AUC = **0.7001**.
  - **Pre-Deduplicated `CIC-DDoS2019` ($N=127,629$):** Ranking separation reaches **ROC-AUC = 0.9418**, with recall improving to **12.76%** (`Attack F1 = 22.63%`, Balanced Accuracy = `56.04%`).
  - **Per-Family Breakdown (`T3`):** Unseen `UDP` (`AUC = 0.8903`) and `UDPLag` (`AUC = 0.8460`) exhibit strong relative separability vs Benign yet yield `0.00%–0.05%` recall at $\tau=0.50$; `Portmap` yields `0.0005%` recall (`AUC = 0.7228`) and `Syn` yields `2.55%` recall (`AUC = 0.6574`).

### Finding 5 — Realistic Robustness, Base-Rate Sensitivity, and Cluster Uncertainty
- **Type-Aware vs Naive Noise:** Naive post-feature Gaussian noise breaks flow-conservation bounds, exaggerating degradation (`BCCC F1 = 58.31%` at $\sigma=0.05$; `30.04%` at $\sigma=0.50$). Physically consistent type-aware primitive jitter preserves **`79.53%`** (`\sigma=0.05`) and **`49.48%`** (`\sigma=0.50`), yet still confirms non-trivial vulnerability under severe timing/count distortion.
- **Controlled Ablation (`A0–A6`, 3 seeds):** Unit normalization (`A0 -> A1`) improves CICIDS Friday ROC-AUC (`0.074 -> 0.179`) without hurting BCCC F1 (`90.43%`), whereas dropping header features (`A4 -> A5`) reduces BCCC F1 by **-14.42 pp** (`76.01%`).
- **Base-Rate Fallacy & Cluster Uncertainty:** At 1% operational attack prevalence, BCCC's `3.11%` FPR yields **`21.83%`** analytic precision (`21.75%` empirical). Moreover, IP-pair cluster bootstrapping on BCCC yields a 95% Attack F1 CI of **`[0.7098, 0.9551]`** — **53x wider** than naive IID record bootstrapping (`[0.9004, 0.9049]`).
