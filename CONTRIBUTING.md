# Contributing & Reproduction Feedback

Contributions, independent third-party reproduction reports (Experiment `E10`), and issue reports are welcome via pull requests or GitHub Issues.

## Guidelines
1. Keep `.env`, raw CSV datasets, and large checkpoints (`*.pkl`, `*.npz`, `*.zip`) out of commits (enforced by `.gitignore`).
2. Preserve existing experimental protocols (`historical`, `40-feat`, `S0–S4`, `M0–M4`, `G1/G5/G7`) under strict separation; never merge incompatible populations or tune thresholds on external test sets.
3. Run the lightweight CI suite before opening a PR:
   ```bash
   python -m pytest -v tests/test_release_reproducibility.py tests/test_jnca_revision.py -k "not frozen_artifacts_integrity"
   ```
