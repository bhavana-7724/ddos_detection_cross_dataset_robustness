# Verified Literature Comparison

Comparison of related studies on DDoS detection evaluation (`"Not reported"` indicates aspects not established in the cited publication; no cross-protocol numerical superiority is claimed).

| Study | Datasets | Split Protocol | External Evaluation | Extractor Consistency | Robustness / Calibration | Research Gap Addressed Here |
|---|---|---|---|---|---|---|
| **Shafi et al. (2024)** (`10.3390/info15040195`) | BCCC-cPacket-Cloud-DDoS-2024 | Within-dataset random split | Not reported | Introduces NTLFlowLyzer | Not reported | Single-extractor random splits leave transfer, leakage, and noise unexamined |
| **Tawalbeh et al. (2026)** (`10.1007/s10586-025-05897-7`) | BCCC-cPacket-Cloud-DDoS-2024 (3-class) | Within-dataset 80/20 split | Not reported (future work) | Not reported (NTLFlowLyzer) | Not reported | No strict-split, cross-dataset, cross-extractor, or corruption audit |
| **Le et al. (2025)** (`10.1016/j.comnet.2025.111150`) | Multi-dataset (incl. BCCC-2024, CIC-DDoS2019) | Within-dataset splits | Not reported (per-dataset) | Not reported | Not reported | No cross-extractor transfer, host/time splits, or calibration/noise audit |
| **D'hooge et al. (2020)** (`10.1016/j.jisa.2020.102564`) | CICIDS2017, CSE-CIC-IDS2018 | Intra- vs. inter-dataset transfer | Evaluated (zero-shot) | Not reported (both CICFlowMeter) | Not reported | Same-extractor pair; lacks NTLFlowLyzer comparison, AUC forensics, and jitter tests |
| **Engelen et al. (2021)** (`10.1109/SPW53761.2021.00009`) | CICIDS2017 | Dataset & label-quality audit | Not reported | CICFlowMeter flow-reconstruction audit | Not reported | Single-dataset audit; lacks NTLFlowLyzer same-PCAP comparison and noise stress |
| **Present study** (*Computer Networks*, under revision) | BCCC-2024, CICIDS2017, CIC-DDoS2019 (18 files), CSE-CIC-IDS2018 | Random, feature/host-disjoint, chronological, Day-4 | Dev-exposed & pre-frozen confirmation | Controlled same-PCAP NTLFlowLyzer vs. CICFlowMeter | 18-stress suite, ECE/Brier, cluster/time resampling | Joint dependence, extractor, AUC-inversion, and corruption-robustness audit |
