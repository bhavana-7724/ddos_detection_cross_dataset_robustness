"""
Master CLI Entrypoint for JNCA Revision Reproducibility Suite (reports/JNCA_REVISION/).
Usage:
  python -u -m src.jnca_revision.reproduce_revision --full         # Run Phases 0-13 + pytest end-to-end
  python -u -m src.jnca_revision.reproduce_revision --verify-only  # Run pytest + artifact & registry verification without retraining
"""

import argparse
import subprocess
import sys

MODULES = [
    "src.jnca_revision.phase0_audit",
    "src.jnca_revision.phase1_auc_investigation",
    "src.jnca_revision.phase2_reproducibility",
    "src.jnca_revision.phase3_feature_harmonisation",
    "src.jnca_revision.phase4_5_dependence_and_splits",
    "src.jnca_revision.phase6_cross_dataset_analysis",
    "src.jnca_revision.phase7_domain_shift",
    "src.jnca_revision.phase8_calibration_threshold",
    "src.jnca_revision.phase9_baselines_generalisation",
    "src.jnca_revision.phase10_robustness",
    "src.jnca_revision.phase11_statistics",
    "src.jnca_revision.phase12_master_registry",
    "src.jnca_revision.phase13_literature",
]


def run_step(cmd):
    print(f"\n>>> Executing: {' '.join(cmd)}", flush=True)
    res = subprocess.run(cmd, check=False)
    if res.returncode != 0:
        print(f"FAILED with exit code {res.returncode}: {' '.join(cmd)}", flush=True)
        sys.exit(res.returncode)


def main():
    parser = argparse.ArgumentParser(description="JNCA Revision Reproducibility Runner")
    parser.add_argument("--full", action="store_true", help="Run all revision phases end-to-end from raw datasets")
    parser.add_argument("--verify-only", action="store_true", help="Verify saved artifacts and unit/E2E tests only")
    args = parser.parse_args()

    if args.full:
        for mod in MODULES:
            run_step([sys.executable, "-u", "-m", mod])
        run_step([sys.executable, "-m", "pytest", "-v", "tests/test_jnca_revision.py", "tests/test_end_to_end_outputs.py"])
    else:
        run_step([sys.executable, "-m", "pytest", "-v", "tests/test_jnca_revision.py", "tests/test_end_to_end_outputs.py"])


if __name__ == "__main__":
    main()
