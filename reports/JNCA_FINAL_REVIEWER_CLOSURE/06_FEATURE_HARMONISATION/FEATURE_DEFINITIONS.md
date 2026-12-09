# H2 Complete Feature Harmonisation Specification (28 Features)

## 1. Overview & Verification Against Implementation
- **Implementation Source:** `src/jnca_validation/features.py` (`extract_harmonized_features(df, schema=..., mode='H2')`), matching `src/paper_final/execute_final_pipeline.py` bit-for-bit.
- **Schema Composition:** 24 common unit-aligned features (`duration_sec` through `packet_length_std`) + 4 derived behavioural/structural features (`abs_payload_asym`, `fwd_header_ratio`, `bwd_packet_share`, `packet_length_cv`).

## 2. Complete 28-Feature Mapping Table

| Canonical_Feature | BCCC_Source | CICIDS2017_Source | Canonical_Unit | Transformation_Formula | Compatibility_Status |
| --- | --- | --- | --- | --- | --- |
| duration_sec | duration | Flow Duration | seconds | BCCC: clip(x,0); CIC: clip(x,0)/1e6 | Verified (after us->s) |
| tot_packets | fwd_packets_count + bwd_packets_count | Total Fwd Packets + Total Backward Packets | packets | clip(fwd_p + bwd_p, lower=1.0) | Verified |
| fwd_packets | fwd_packets_count | Total Fwd Packets | packets | clip(fwd_p, lower=0.0) | Verified |
| bwd_packets | bwd_packets_count | Total Backward Packets | packets | clip(bwd_p, lower=0.0) | Verified |
| tot_bytes | fwd_total_payload_bytes + bwd_total_payload_bytes | Total Length of Fwd Packets + Total Length of Bwd Packets | bytes | clip(fwd_b + bwd_b, lower=0.0) | Verified (payload bytes sum) |
| fwd_bytes | fwd_total_payload_bytes | Total Length of Fwd Packets | bytes | clip(fwd_b, lower=0.0) | Verified |
| bwd_bytes | bwd_total_payload_bytes | Total Length of Bwd Packets | bytes | clip(bwd_b, lower=0.0) | Verified |
| packets_per_sec | fwd_packets_count, bwd_packets_count, duration | Total Fwd/Bwd Packets, Flow Duration | log(1 + pkt/s) | log1p(clip(tot_p / max(dur, 1e-4), 0, 1e7)) | Approximate (extractor timeout dependent) |
| bytes_per_sec | fwd_total_payload_bytes, bwd_total_payload_bytes, duration | Total Length of Fwd/Bwd Packets, Flow Duration | log(1 + B/s) | log1p(clip(tot_b / max(dur, 1e-4), 0, 1e9)) | Approximate (payload vs wire bytes) |
| fwd_packets_per_sec | fwd_packets_count, duration | Total Fwd Packets, Flow Duration | log(1 + pkt/s) | log1p(clip(fwd_p / max(dur, 1e-4), 0, 1e7)) | Approximate (extractor timeout dependent) |
| bwd_packets_per_sec | bwd_packets_count, duration | Total Backward Packets, Flow Duration | log(1 + pkt/s) | log1p(clip(bwd_p / max(dur, 1e-4), 0, 1e7)) | Approximate (extractor timeout dependent) |
| fwd_bwd_packet_ratio | fwd_packets_count, bwd_packets_count | Total Fwd/Backward Packets | log(1 + ratio) | log1p(clip((fwd_p + 1) / (bwd_p + 1), 0, 1e4)) | Verified |
| fwd_bwd_byte_ratio | fwd_total_payload_bytes, bwd_total_payload_bytes | Total Length of Fwd/Bwd Packets | log(1 + ratio) | log1p(clip((fwd_b + 1) / (bwd_b + 1), 0, 1e6)) | Verified |
| avg_packet_size | fwd/bwd_total_payload_bytes, fwd/bwd_packets_count | Total Length Fwd/Bwd, Total Fwd/Bwd Packets | bytes/pkt | clip(tot_b / max(tot_p, 1.0), 0, 65535) | Verified |
| fwd_avg_packet_size | fwd_total_payload_bytes, fwd_packets_count | Total Length of Fwd Packets, Total Fwd Packets | bytes/pkt | clip(fwd_b / max(fwd_p, 1.0), 0, 65535) | Verified |
| bwd_avg_packet_size | bwd_total_payload_bytes, bwd_packets_count | Total Length of Bwd Packets, Total Backward Packets | bytes/pkt | clip(bwd_b / max(bwd_p, 1.0), 0, 65535) | Verified |
| fwd_packet_share | fwd_packets_count, bwd_packets_count | Total Fwd/Backward Packets | [0, 1] | clip(fwd_p / tot_p, 0, 1) | Verified |
| fwd_byte_share | fwd_total_payload_bytes, bwd_total_payload_bytes | Total Length of Fwd/Bwd Packets | [0, 1] | clip(fwd_b / (tot_b + 1e-6), 0, 1) | Verified |
| fwd_hdr_per_pkt | fwd_total_header_bytes, fwd_packets_count | Fwd Header Length, Total Fwd Packets | bytes/pkt | clip(clip(fwd_h,0) / max(fwd_p, 1.0), 0, 1000) | Approximate (extractor header bugs) |
| bwd_hdr_per_pkt | bwd_total_header_bytes, bwd_packets_count | Bwd Header Length, Total Backward Packets | bytes/pkt | clip(clip(bwd_h,0) / max(bwd_p, 1.0), 0, 1000) | Approximate (extractor header bugs) |
| packet_length_max | payload_bytes_max | Max Packet Length | bytes [0,65535] | clip(p_max, 0, 65535) | Approximate (payload vs packet len) |
| packet_length_min | payload_bytes_min | Min Packet Length | bytes [0,65535] | clip(p_min, 0, 65535) | Approximate (payload vs packet len) |
| packet_length_mean | payload_bytes_mean | Packet Length Mean | bytes [0,65535] | clip(p_mean, 0, 65535) | Approximate (payload vs packet len) |
| packet_length_std | payload_bytes_std | Packet Length Std | bytes [0,65535] | clip(p_std, 0, 65535) | Approximate (payload vs packet len) |
| abs_payload_asym | derived (bwd_avg_pkt, fwd_avg_pkt) | derived (Avg Bwd/Fwd Packet Size) | [0, 1] | clip(\|bwd_avg - fwd_avg\| / (bwd_avg + fwd_avg + 1e-6), 0, 1) | Verified (exact derived formula) |
| fwd_header_ratio | derived (fwd_total_header_bytes, fwd_total_payload_bytes) | derived (Fwd Header Length, Total Length of Fwd Packets) | [0, 1] | clip(fwd_h / (fwd_h + fwd_b + 1e-6), 0, 1)  [bwd_h*0 omitted] | Approximate (header definition & zero bwd_h term) |
| bwd_packet_share | derived (bwd_packets_count, tot_packets) | derived (Total Backward Packets, tot_packets) | [0, 1] | clip(bwd_p / tot_p, 0, 1) | Verified |
| packet_length_cv | derived (payload_bytes_std, payload_bytes_mean) | derived (Packet Length Std, Packet Length Mean) | [0, 100] | clip(p_std / (p_mean + 1e-6), 0, 100) | Approximate (inherits payload vs packet len) |

## 3. Critical Semantic Notes Requested in Review
- **Flow Duration (`duration_sec`):** BCCC reports `duration` in seconds; CICIDS2017/CIC-DDoS2019 report `Flow Duration` in microseconds (`10^-6 s`). H2 converts CIC durations via `max(Flow Duration, 0) / 1e6`, whereas zero/sub-100us durations are floored at `1e-4 s` *only* inside rate denominators (`dur_s = clip(dur, lower=1e-4)`), keeping `duration_sec` itself unfloored (`>= 0`).
- **Forward & Backward Packet Rates (`fwd_packets_per_sec`, `bwd_packets_per_sec`):** Computed analytically from `fwd_p / dur_s` and `bwd_p / dur_s` (clipped to `[0, 1e7]`, then `log1p`-transformed) rather than trusting pre-computed extractor rate columns (`packets_rate` vs `Flow Packets/s`), ensuring identical zero-duration denominator clamping.
- **Header Size Ratio (`fwd_header_ratio`):** Notice the exact implemented expression at `features.py` L141 is `clip(fwd_h / (fwd_h + 0.0*bwd_h + fwd_b + 1e-6), 0, 1)` — i.e., **forward header overhead relative to total forward bytes (`fwd_h + fwd_b`)**, *not* forward-to-backward header balance. This audit documents the implemented equation faithfully.
- **Payload vs. Wire Length Discrepancy:** NTLFlowLyzer exports `payload_bytes_*` and `*_total_payload_bytes`, whereas CICFlowMeter exports `Packet Length *` and `Total Length of Fwd/Bwd Packets` (payload in CICFlowMeter versions, packet length statistics subject to extractor framing rules). Therefore size moments carry `Approximate` cross-extractor equivalence.
