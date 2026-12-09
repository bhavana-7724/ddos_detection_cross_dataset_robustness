# Feature Compatibility & Raw Extractor Anomalies Report

## 1. Empirical Raw Anomalies Observed Across the Three Collections

| Dataset | N_Rows | Dur_Zero_Pct | Neg_Fwd_Hdr_Cnt | Neg_Bwd_Hdr_Cnt | Max_Fwd_Hdr | Min_Dur_Raw | Median_Dur_Raw |
| --- | --- | --- | --- | --- | --- | --- | --- |
| BCCC-2024 | 700774 | 47.161709766629464 | 0 | 0 | 62289448.0 | 0.0 | 4.506111145019531e-05 |
| CICIDS2017_Friday | 225745 | 0.0159471970586281 | 0 | 0 | 39396.0 | -1.0 | 1452333.0 |
| CIC-DDoS2019_2File | 916859 | 6.59883362654454 | 8178 | 0 | 429016.0 | 0.0 | 2.0 |

## 2. Key Compatibility Conclusions
1. **Negative `Fwd Header Length` in CIC-DDoS2019:** Raw `CIC-DDoS2019` (`Portmap.csv + UDPLag.csv`) contains **`8,178`** negative header-byte entries due to CICFlowMeter 32-bit integer overflow; `features.py` clips these to `0.0` before computing `fwd_hdr_per_pkt` and `fwd_header_ratio`, avoiding negative ratios but compressing flooded header magnitude information to zero.
2. **Zero-Duration Flows:** Both CICIDS2017 Friday (`0.02%`) and CIC-DDoS2019 (`6.60%`) exhibit substantial zero-duration flows (single-packet or sub-microsecond bursts) clamped to `dur_s = 1e-4s` during rate computation.
3. **Extractor Timeout & Flow Termination:** NTLFlowLyzer (`BCCC`) vs CICFlowMeter (`CICIDS2017`, `CIC-DDoS2019`) apply different idle/active timeout boundaries, causing even identically defined rate and total-count features to shift distributions across captures.
