# Independent Reproduction Protocol (Levels A, B, and C)

**Current Status:**
- Clean-checkout self-reproduction by the authoring team: **VERIFIED** (`src/comnet_revision/exp4_checkpoint_repro.py` & isolated directory scripts).
- Independent third-party human reproduction (external evaluator outside authoring group): **PENDING** (package prepared below; no external evaluator run is fabricated).

## Verification Levels
- **Level A (Minimal Fast Audit, <5 min, ~2 GB RAM):** Verify hydrated checksums against `FROZEN_MODEL_MANIFEST.json`, evaluate `Frozen_M3_Stacking` on represented test indices, run `pytest -v`.
- **Level B (Full Core Representation & Transfer Suite, ~30 min, 16 GB RAM):** Recreate H2 extraction from raw BCCC-2024 & CICIDS2017 CSVs, fit M3 / G1 / G5 / G7 / Strict Splits / Ablations / AUC checks.
- **Level C (Extended PCAP Dual-Extractor + Blind External Evaluation, ~90 min, ~20 GB free disk):** Download official `CIC-DDoS2019` Day 03-11/01-12 CSVs & PCAPs and `CSE-CIC-IDS2018` captures, build `NTLFlowLyzer` + `CICFlowMeter-4.0`, execute full streaming evaluation (`exp1`..`exp5`).
