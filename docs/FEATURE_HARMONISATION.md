# Feature Harmonisation (`H2`, 28 Continuous Features)

To bridge NTLFlowLyzer (`BCCC-cPacket-Cloud-DDoS-2024`) and CICFlowMeter (`CICIDS2017`, `CIC-DDoS2019`), [`src/jnca_validation/features.py`](../src/jnca_validation/features.py) removes ten identifier and leakage-prone metadata columns (`flow_id`, `timestamp`, `src_ip`, `dst_ip`, `src_port`, `dst_port`, `protocol`, `activity`, `SimillarHTTP`, `Inbound`) and deterministically constructs **28 continuous attributes**: **24 base primitives/rates** and **4 derived behavioural ratios**.

Complete column-by-column definitions, source names, clipping bounds, and extractor compatibility caveats are stored in [`results/domain_shift/H2_COMPLETE_FEATURE_MAPPING.csv`](../results/domain_shift/H2_COMPLETE_FEATURE_MAPPING.csv).

## Core Alignment & Guarding Rules
- **Duration Unit Alignment:** NTLFlowLyzer records seconds; CICFlowMeter records microseconds (`div 1e6`). Both are coerced to numeric (`NaN -> 0.0`) and clipped `>= 0.0`.
- **Rate Stabilisation (`10^-4 s` Floor) & Log Compression:** Because `47.16%` of BCCC flows and `6.60%` of CIC-DDoS2019 flows report zero duration, rates apply `dur_eff = max(dur, 1e-4)` followed by `ln(1 + min(rate, cap))`:
  - `packets_per_sec`, `fwd_packets_per_sec`, `bwd_packets_per_sec`: capped at `1e7` before `log1p`.
  - `bytes_per_sec`: capped at `1e9` before `log1p`.
- **Laplace-Smoothed Directional Ratios:** `fwd_bwd_packet_ratio = ln(1 + clip((fwd_p + 1) / (bwd_p + 1), 0, 1e4))` and `fwd_bwd_byte_ratio = ln(1 + clip((fwd_b + 1) / (bwd_b + 1), 0, 1e6))`.
- **Header Clipping & Negative Overflow Audit:** Raw `Fwd Header Length` and `Bwd Header Length` are clipped `>= 0.0` before normalising per packet (`[0, 1000]` B/pkt). Across CIC-DDoS2019, `8,178` rows (`0.8920%`) exhibit signed 32-bit wraparound down to `-1.488e10` (median `-2.125e9`); [`results/domain_shift/NEG_HEADER_SENSITIVITY.csv`](../results/domain_shift/NEG_HEADER_SENSITIVITY.csv) shows that `clip >= 0` vs. no-leakage training-median imputation produces identical external detections (`TP=15,301`, `FP=33` at threshold `0.80`).

## Exact Formulas for the 4 Derived Behavioural Features

```text
abs_payload_asym = clip_{[0,1]}( |bwd_avg_pkt - fwd_avg_pkt| / (bwd_avg_pkt + fwd_avg_pkt + 1e-6) )
fwd_header_ratio = clip_{[0,1]}( fwd_h / (fwd_h + fwd_b + 1e-6) )
bwd_packet_share = clip_{[0,1]}( bwd_p / max(fwd_p + bwd_p, 1.0) )
packet_length_cv = clip_{[0,100]}( p_std / (p_mean + 1e-6) )
```

*(Note: `bwd_packet_share = 1 - fwd_packet_share` whenever `fwd_p + bwd_p >= 1`, representing exact linear complementarity benign for tree splits.)*

## Distinction from Historical Pipelines
- **Historical 3-Class Representation:** `319` numeric + one-hot engineered columns from `merged_CSVs.csv` (`run_experiment.py`).
- **Historical 40-Feature Transfer Pipeline:** Unharmonised raw column intersection with median imputation (`src/cross_dataset/`), intentionally preserved separately without retrospective `H2` substitution.
