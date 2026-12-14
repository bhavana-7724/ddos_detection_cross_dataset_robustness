# Independent Reproduction Guide (`PC5`)

> **Current Status:** Automated unit/artifact verification (`48/48` pytest), numerical audit (`18/18` checks), and standalone Overleaf compilation succeeded locally. **Independent third-party human reproduction outside the authoring team remains PENDING.**

---

## Reproduction Levels

### Level A — Artifact & Registry Verification (< 5 min, zero raw datasets required)
Verify all published CSVs, SHA-256 manifests, and unit/consistency tests:
```bash
pip install -r requirements.txt
pip install pytest>=8.0 pyyaml
python scripts/prepare_datasets.py --print-config
python -m pytest -v tests/test_release_reproducibility.py tests/test_jnca_revision.py -k "not frozen_artifacts_integrity"
```

### Level B — Checkpoint & Pre-Frozen Evaluation (~30 min)
Hydrate or reconstruct checkpoints, verify SHA-256 hashes against `reports/COMPUTER_NETWORKS_FINAL/01_EXTERNAL_VALIDATION/FROZEN_MODEL_MANIFEST.json`, and re-score saved test splits:
```bash
python -m src.comnet_revision.exp4_checkpoint_recovery
python -m src.comnet_revision.exp3_below_chance_auc
python -m src.comnet_final.verify_remaining_gaps
```

### Level C — Full Multi-Dataset & Same-PCAP Pipeline (~90+ min)
Requires downloading official UNB datasets (`BCCC-cPacket-Cloud-DDoS-2024`, `CICIDS2017`, `CIC-DDoS2019`, `CSE-CIC-IDS2018`) and setting environment variables per `.env.example` and `data/README.md`:
```bash
python -m src.comnet_revision.exp1_external_validation
python -m src.comnet_revision.exp2_extractor_analysis
python -m src.comnet_revision.exp5_g5_grouped_oof_and_consistency
python -m pytest -v
```

---

## Independent Evaluator Report Template (Blank)

| Field | Value |
|---|---|
| Evaluation Date | `<YYYY-MM-DD>` |
| Evaluator Name / Affiliation | `<Independent Researcher>` |
| Repository URL & Commit Hash | `https://github.com/bhavana-7724/ddos_detection_cross_dataset_robustness` / `<commit>` |
| Hardware (CPU / RAM / Storage) | `<e.g., 8-core x86_64, 32 GB RAM>` |
| Operating System & Python Version | `<e.g., Ubuntu 22.04, Python 3.11.9>` |
| Level Executed (`A` / `B` / `C`) | `<Level>` |
| Commands Executed & Exit Codes | `<List commands and exit codes>` |
| Measured vs. Expected Metrics | `<Report 3-class Acc, M3 HF1, External Recall/AUC, G5 HF1>` |
| Observed Deviations | `<None / Describe>` |
| Reproduction Status | `PENDING` |
