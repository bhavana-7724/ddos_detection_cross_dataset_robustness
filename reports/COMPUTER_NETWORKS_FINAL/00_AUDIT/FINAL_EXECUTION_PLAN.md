# Computer Networks Revision Execution Plan

Execution strictly obeys the scientific priority order (no tuning against new external targets):

1. **Phase 0 (`00_AUDIT/`):** Audit git/release (`v2.0.0-jnca`), hydrated checkpoints, consistency items (11A–H), hardware, and prior external exposure.
2. **Protocol Freeze (`01_EXTERNAL_VALIDATION/` pre-step):** Freeze model checkpoints, SHA-256s, H2 feature pipeline, label mapping, thresholds (`0.50`, `0.80`), and population rules into `BLIND_EVALUATION_PROTOCOL.md` & `FROZEN_MODEL_MANIFEST.json` BEFORE opening new external datasets.
3. **Correction 1 (`01_EXTERNAL_VALIDATION/`):**
   - Download & audit full CIC-DDoS2019 CSV archives (`03-11` & `01-12`), explicitly separating previously examined `Portmap.csv`/`UDPLag.csv` from expanded files.
   - Evaluate genuinely unexamined **CSE-CIC-IDS2018** DoS/DDoS+Benign captures under the pre-frozen protocol in chunked memory-safe mode.
   - Report overall, per-capture, and per-attack-family metrics plus 7 external evaluation figures.
4. **Correction 2 (`02_FEATURE_EXTRACTOR_ANALYSIS/`):**
   - Ground every H2 feature in `ahlashkari/NTLFlowLyzer` Python source and `ahlashkari/CICFlowMeter` Java source.
   - Execute BOTH extractors cleanly on identical raw PCAP capture(s) (and synthetic edge-case PCAPs for zero-duration/overflow/timeout verification), match flows by 5-tuple+time, and run capture-disjoint 2x2 cross-extractor transfer + H2 feature subset ablations.
5. **Correction 3 (`03_BELOW_CHANCE_AUC/`):**
   - Independent rank-based Mann-Whitney U recalculation, `AUC(1-s) = 1 - AUC(s)` complement check, complete single/pair/ensemble refitted OOF stacking ablations with exact 40-feat meta-LR weights, and per-family CICIDS2017 score distributions.
6. **Correction 4 (`04_CHECKPOINT_REPRODUCIBILITY/`):**
   - Audit all 22 newly hydrated checkpoints, compare original `stacking_model.pkl` vs `processed_data.pkl` refit vs raw reconstruction, and dissect Frozen vs Refitted M3 XGBoost OpenMP/thread/float sensitivity.
7. **Correction 5 & Consistency (`05_INDEPENDENT_REPRODUCTION/` .. `07_MASTER_RESULTS/`):**
   - Run G5 grouped-OOF sensitivity test (keeping original & jittered siblings in the same fold), build Levels A/B/C reproduction guide + blank evaluator template, verify Tawalbeh et al. (2026) & Computer Networks literature table, and consolidate `MASTER_EXPERIMENT_REGISTRY.csv`.
8. **Manuscript, Compilation & GitHub (`08_MANUSCRIPT/` .. `12_FINAL_VERIFICATION/`):**
   - Verify Elsevier Computer Networks Author Guide compliance, draft complete revised LaTeX manuscript + Supplementary + Professor Response + Cover Letter + Highlights, compile all PDFs with Tectonic `0.15.0`, verify standalone Overleaf ZIP build in an isolated dir, run full `pytest`, and push cleanly to `release/computer-networks-revision` without overwriting `v2.0.0-jnca`.
