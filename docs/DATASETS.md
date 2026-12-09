# Dataset Documentation & Provenance

This repository investigates three public network-flow benchmark collections without redistributing raw CSVs or PCAPs. Full SHA-256 checksums, byte counts, and per-file class breakdowns are stored in [`data/dataset_manifest.json`](../data/dataset_manifest.json) and documented in [`data/README.md`](../data/README.md).

## Summary Comparison

| Collection | Extractor | Raw Cols | Valid Records | Role in Study | Official Source |
|---|---|---:|---:|---|---|
| **BCCC-cPacket-Cloud-DDoS-2024** | NTLFlowLyzer | 324 | 700,774 | Primary 3-class source & represented H2 domain | https://www.unb.ca/cic/datasets/ |
| **CICIDS2017 (Complete, 8 CSVs)** | CICFlowMeter | 79 | 2,830,743 | Historical 40-feat zero-shot target & 14-family audit | https://www.unb.ca/cic/datasets/ids-2017.html |
| **CICIDS2017 (Friday DDoS)** | CICFlowMeter | 79 | 225,745 | Represented binary LOIC DDoS domain (`M3`, `S0`, `S3`) | Same as above (`Friday-WorkingHours-Afternoon-DDos.pcap_ISCX.csv`) |
| **CIC-DDoS2019 (2-File Subset)** | CICFlowMeter | 88 | 916,859 | External non-training test subset (`Portmap.csv`, `UDPLag.csv`) | https://www.unb.ca/cic/datasets/ddos-2019.html |

## Important Dataset Properties
1. **BCCC-2024 Temporal Confinement:** Validated after stripping 2 duplicate header rows (`413,199` Benign, `228,469` Attack, `59,106` Suspicious). Attack and Suspicious flows occur exclusively on December 18–19, 2023 (Days 1–2 contain only Benign traffic).
2. **CICIDS2017 Friday Host-Pair Concentration:** All `128,027` LOIC DDoS flows traverse one undirected endpoint pair (`172.16.0.1 <-> 192.168.10.50`).
3. **CIC-DDoS2019 Subset Scope & Prevalence:** Evaluates two testing-day (`03-11`) files rather than all CIC-DDoS2019 captures. Class balance is `99.04%` positive (`908,057` Attack vs. `8,802` Benign), making raw precision misleading without recall, FPR, and balanced accuracy.
