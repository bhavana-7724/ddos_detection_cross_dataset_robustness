# Exact Clean-Checkout Reproduction Commands (Cross-Platform)

```bash
# 1. Clone clean checkout and install pinned environment
git clone https://github.com/bhavana-7724/ddos_detection_cross_dataset_robustness.git
cd ddos_detection_cross_dataset_robustness
python -m venv .venv
# Activate venv (.venv/Scripts/activate on Windows; source .venv/bin/activate on Linux/macOS)
pip install -r requirements.txt

# 2. Level A (<5 min): Verify frozen checkpoints, historical hydration & automated tests
python -m src.comnet_revision.exp4_checkpoint_repro
pytest -v

# 3. Level B (~30 min): Below-chance AUC diagnostics & G5 grouped-OOF sensitivity
python -m src.comnet_revision.exp3_below_chance_auc
python -m src.comnet_revision.exp5_g5_grouped_oof_and_consistency

# 4. Level C (~90 min): Full expanded external validation & dual-extractor PCAP suite
export DDOS_SCRATCH_DIR=/path/to/external_scratch   # or set DDOS_SCRATCH_DIR in PowerShell
python -m src.comnet_revision.exp1_external_validation
python -m src.comnet_revision.exp2_feature_extractor_analysis
python -m src.comnet_final.verify_remaining_gaps
```
