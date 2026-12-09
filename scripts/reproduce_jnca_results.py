"""
Master Reproducibility Runner for JNCA Manuscript Validation Suite.
Executes Experiments 0 through 7, generates all 21 figures and 12 booktabs tables,
and runs the standalone 100% mathematical verification audit.

Usage:
  python scripts/reproduce_jnca_results.py --verify-only   # Zero-data verification of saved predictions & CSVs
  python scripts/reproduce_jnca_results.py --full          # Re-run full pipeline from raw datasets
"""

import argparse
import subprocess
import sys


MODULES = [
    "src.jnca_validation.exp0_provenance_audit",
    "src.jnca_validation.exp1_leakage_audit",
    "src.jnca_validation.exp2_model_selection",
    "src.jnca_validation.exp3_third_dataset",
    "src.jnca_validation.exp4_failure_analysis",
    "src.jnca_validation.exp5_controlled_ablation",
    "src.jnca_validation.exp6_robustness_uncertainty",
    "src.jnca_validation.generate_figures_and_tables",
    "src.jnca_validation.verify_final_results",
]


def run_mod(mod_name):
    print(f"\n>>> Running {mod_name}...")
    res = subprocess.run([sys.executable, "-u", "-m", mod_name], check=False)
    if res.returncode != 0:
        print(f"ERROR: {mod_name} exited with code {res.returncode}")
        sys.exit(res.returncode)


def main():
    parser = argparse.ArgumentParser(description="Reproduce JNCA Validation Results")
    parser.add_argument("--verify-only", action="store_true", help="Verify saved raw predictions, CSVs, figures, and tables")
    parser.add_argument("--full", action="store_true", help="Execute full end-to-end experiments from datasets")
    args = parser.parse_args()

    if args.full:
        for mod in MODULES:
            run_mod(mod)
    else:
        # Default: regenerate figures/tables from saved predictions/CSVs? No, verify-only is safest default
        if args.verify_only or not args.full:
            run_mod("src.jnca_validation.verify_final_results")


if __name__ == "__main__":
    main()
