# Reproducibility Manifest Inside `JNCA_FINAL_VALIDATION`

Run standalone zero-data verification from the repository root:
```bash
python -m src.jnca_validation.verify_final_results
```
Or via the master reproducibility script:
```bash
python scripts/reproduce_jnca_results.py --verify-only
```
Expected result: `VERIFICATION SUMMARY: 104 / 104 CHECKS PASSED` (Exit Code 0).
See root [`REPRODUCIBILITY.md`](../../../REPRODUCIBILITY.md) for complete dataset staging and full-pipeline execution instructions.
