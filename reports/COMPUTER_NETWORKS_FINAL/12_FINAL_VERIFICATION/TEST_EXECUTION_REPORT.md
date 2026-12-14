# Final Automated Test Execution Report (*Computer Networks* Final Audit)

- **Command:** `pytest -v`
- **Python Environment:** Python 3.11.9, pytest-9.2.0 (`win32`)
- **Result:** **48 / 48 PASSED** in `20.71s` (`0` failed, `0` skipped)

## Breakdown by Test Suite

| Test File | Passed | Scope Covered |
|---|---:|---|
| `tests/test_comnet_final.py` | 4 / 4 | `00_AUDIT`–`12_FINAL_VERIFICATION` completeness, `8,779,248` negative `Fwd Header Length` rows (`Portmap=1,785`), 36 exact full-population AUC rows (`0.700111` / `0.559548`), `28 x 18` H2 semantic matrix, `Engelen et al.` DOI (`.00009`), 4 M3 refit rows, 14 PC4 artifact rows, single-file editable LaTeX (`12` figures, `12` tables), Overleaf standalone ZIP, `18/18` numerical audit |
| `tests/test_comnet_revision.py` | 6 / 6 | Phase 0 audit artifacts, pre-blind SHA-256 manifest, negative header clipping invariants, Mann–Whitney AUC symmetry, hydrated historical `stacking_model.pkl`, Computer Networks deliverables |
| `tests/test_end_to_end_outputs.py` | 9 / 9 | End-to-end phase outputs across `JNCA_FINAL_REVIEWER_CLOSURE` |
| `tests/test_jnca_closure.py` | 12 / 12 | Master trackers, 3-class/M3 forensics, per-family confusion matrices, 40-feature ablation, split disjointness, master registry, H2 invariance, ESS/uncertainty, clean timing, robustness suite, highlights/PDFs |
| `tests/test_jnca_revision.py` | 12 / 12 | Unit tests for ROC-AUC, class order, metrics, unit conversion, clipping, host-pair symmetry, type-aware corruption, leakage-free OOF stacking, bootstrap, ECE, frozen artifacts |
| `tests/test_release_reproducibility.py` | 5 / 5 | Core module imports, YAML/JSON configs, dataset manifest, CLI discovery, public results/figures, path hygiene |

- **Total:** `48 passed in 20.71s`.
