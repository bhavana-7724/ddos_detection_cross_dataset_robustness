# Verification of the Four H2 Derived Features

All four derived features are defined in `src/jnca_validation/features.py` lines 136–144:

1. **Absolute Payload Asymmetry (`abs_payload_asym`):**
   - Formula: `clip(|bwd_avg_packet_size - fwd_avg_packet_size| / (bwd_avg_packet_size + fwd_avg_packet_size + 1e-6), 0, 1)`
   - Range & Zero Guard: `[0, 1]`; `+1e-6` denominator prevents `0/0` on zero-payload ACK/SYN flows (evaluates to `0.0`).
2. **Forward Header Overhead Ratio (`fwd_header_ratio`):**
   - Implemented Formula: `clip(fwd_h / (fwd_h + bwd_h*0.0 + fwd_b + 1e-6), 0, 1)` = `clip(fwd_h / (fwd_h + fwd_b + 1e-6), 0, 1)`
   - Negative Header Guard: `fwd_h = clip(raw_fwd_header, lower=0.0)` prevents negative ratios caused by signed 32-bit integer overflows in CIC-DDoS2019 `Fwd Header Length`.
3. **Backward Packet Share (`bwd_packet_share`):**
   - Formula: `clip(bwd_p / max(fwd_p + bwd_p, 1.0), 0, 1)`
   - Note: Exact complement `1 - fwd_packet_share` whenever `fwd_p + bwd_p >= 1`; linearly redundant for linear models but harmless for tree splits.
4. **Packet Length Coefficient of Variation (`packet_length_cv`):**
   - Formula: `clip(p_std / (p_mean + 1e-6), 0, 100)`
   - Range & Zero Guard: `[0, 100]`; `+1e-6` prevents `0/0` on uniform 0-byte packet bursts.
