# Systematic Domain-Shift & Feature-Distribution Analysis (Phase 7)

## 1. Key Findings Across H2 Features (28 features, BCCC -> CICIDS2017 -> CIC-DDoS2019)
- **Benign Baseline Domain Separability (Linear LR):** `Benign: BCCC vs CICIDS_Fri` ROC-AUC = **`0.9901`**; `Benign: BCCC vs CIC-DDoS2019` ROC-AUC = **`0.9854`** (Benign background traffic alone shifts strongly across capture infrastructures).
- **Feature Importance Rank Correlation (TreeSHAP):** Across seeds on same domain `rho_BCCC = 0.8522`, `rho_CICIDS = 0.7969`, whereas **between BCCC and CICIDS Friday `rho = -0.2961`** — confirming models learn distinct discriminative cues per capture.
- *Causal Caveat:* Measured KS/PSI, correlation differences, and TreeSHAP rank shifts quantify statistical domain divergence; they establish associative mechanisms rather than single-factor causal attribution.

## 2. Top Shifted Features vs. CIC-DDoS2019 (`KS_PSI_ANALYSIS.csv`)

| Comparison | Feature | KS_Statistic | PSI_10Bin | Norm_Wasserstein_IQR |
| --- | --- | --- | --- | --- |
| BCCC_vs_CICDDOS2019 | packet_length_min | 0.9963 | 0.0 | 96658580.0 |
| BCCC_vs_CICDDOS2019 | bytes_per_sec | 0.9066 | 3.8974 | 10255534.0554 |
| BCCC_vs_CICDDOS2019 | fwd_byte_share | 0.8256 | 5.2857 | 761427.1235 |
| BCCC_vs_CICDDOS2019 | fwd_packets_per_sec | 0.814 | 1.3944 | 0.2999 |
| BCCC_vs_CICDDOS2019 | fwd_avg_packet_size | 0.7728 | 0.4365 | 72148722.4237 |
| BCCC_vs_CICDDOS2019 | avg_packet_size | 0.7723 | 0.822 | 66810582.959 |
| BCCC_vs_CICDDOS2019 | packet_length_mean | 0.7723 | 0.8155 | 66520833.3765 |
| BCCC_vs_CICDDOS2019 | fwd_bytes | 0.7721 | 0.1539 | 10487302720.0074 |
| BCCC_vs_CICDDOS2019 | tot_bytes | 0.7719 | 0.4383 | 123346774900.0728 |
| BCCC_vs_CICDDOS2019 | packet_length_max | 0.7719 | 0.8645 | 125128280.0 |
| BCCC_vs_CICDDOS2019 | fwd_bwd_byte_ratio | 0.7647 | 1.9402 | 2720252.0386 |
| BCCC_vs_CICDDOS2019 | packets_per_sec | 0.7226 | 5.5418 | 0.2654 |

## 3. Multivariate Correlation Shift (`CORRELATION_SHIFT.csv`)

| Comparison | Spearman_Frobenius_Diff | Mean_Abs_OffDiag_Corr_Diff | Max_Abs_Corr_Diff | Top_Shifted_Pair | BCCC_Corr | Target_Corr |
| --- | --- | --- | --- | --- | --- | --- |
| BCCC_vs_CICIDS_Friday | 16.7938 | 0.474 | 1.7943 | bwd_bytes <-> fwd_byte_share | 0.9664 | -0.8279 |
| BCCC_vs_CICIDS_All | 12.5837 | 0.3385 | 1.3391 | packets_per_sec <-> bytes_per_sec | -0.7042 | 0.6348 |
| BCCC_vs_CICDDOS2019 | 19.1152 | 0.5626 | 1.7994 | bwd_avg_packet_size <-> abs_payload_asym | 0.9775 | -0.8219 |
