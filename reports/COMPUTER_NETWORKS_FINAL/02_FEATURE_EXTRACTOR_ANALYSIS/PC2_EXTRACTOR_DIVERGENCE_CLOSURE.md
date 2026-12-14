# PC2 Closure Report: Flow-Extractor Mechanics & Same-PCAP Dual-Extractor Analysis

- **Status:** COMPLETE (Source commits `NTLFlowLyzer d99cd53` & `CICFlowMeter-4.0 98a5eba`)
- **Java Type Finding:** Audited `BasicFlow.java:20-21` in `CICFlowMeter-4.0 (98a5eba)` declares `long fHeaderBytes`/`bHeaderBytes`, whereas UNB historical CIC-DDoS2019 CSVs contain negative `-2^31`-scale header entries (`8,178` rows in 2-file subset); H2 `clip(lower=0)` and `21.5 B/pkt` source-median imputation yield identical Frozen M3 recall (`1.6850%`, `15,301` TP).
- **Artifacts Delivered:** Full 28 x 18 `H2_SEMANTIC_EQUIVALENCE_COMPLETE.csv`, `PCAP_INPUT_PROVENANCE.csv` (all 5 real slices + 4 synthetic fixtures), `2x2` capture-disjoint matrix (`B_to_A` drops `94.92% -> 58.88%` across extractors), and common-extractor `NTLFlowLyzer` test (`0.47%` recall, `0.1753` ROC-AUC).
