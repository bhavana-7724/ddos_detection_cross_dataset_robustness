# PC4 Closure Report: Historical Checkpoint Recovery & Determinism Audit

- **Status:** COMPLETE (`22/22` hydrated `.pkl` files verified via SHA-256)
- **Exact Recovery:** `checkpoints/stacking_model.pkl` (`b78ab432...`) reproduces historical BCCC Test (`Acc = 0.944205`, `Macro-F1 = 0.877477`) bit-for-bit.
- **M3 Refit Reconciliation:** Reconciled prior `68/87` flips (`diag_issue1_repro_forensics.py` using per-stratum `RandomState(42)`) against `590/516` (`n_jobs=1`) and `628/522` (`n_jobs=4`) in `exp4_checkpoint_repro.py` (sequential shared `rng`). Both configurations yield identical aggregate `HF1 ~ 94.96%` while differing from bit-level frozen checkpoint predictions (`M3_REFIT_RECONCILIATION.csv`).
