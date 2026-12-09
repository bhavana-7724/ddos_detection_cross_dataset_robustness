"""
Lightweight public repository, config, data-manifest, results, figures, and hygiene checks.
Designed to run cleanly in GitHub Actions or any clean checkout without raw datasets or large checkpoints.
"""

import json
import pathlib
import subprocess
import sys
import pandas as pd
import yaml


ROOT = pathlib.Path(__file__).resolve().parents[1]


def test_core_module_imports():
    import src.data_preprocessing  # noqa: F401
    import src.ensemble  # noqa: F401
    import src.models  # noqa: F401
    import src.robustness  # noqa: F401
    from src.jnca_validation.features import extract_harmonized_features  # noqa: F401
    from src.jnca_validation.metrics_utils import compute_binary_metrics  # noqa: F401
    from src.jnca_revision.utils import compute_all_binary_metrics, harmonic_f1  # noqa: F401


def test_yaml_and_json_configs_load():
    for rel in [
        "configs/datasets/datasets.yaml",
        "configs/models/ensembles.yaml",
        "configs/experiments/protocols.yaml",
        "configs/robustness/corruption_grid.yaml",
    ]:
        data = yaml.safe_load((ROOT / rel).read_text(encoding="utf-8"))
        assert isinstance(data, dict) and len(data) > 0, f"Invalid YAML: {rel}"

    jcfg = json.loads((ROOT / "configs/jnca_validation_config.json").read_text(encoding="utf-8"))
    assert jcfg["feature_schema"]["num_features"] == 28
    assert jcfg["random_seeds"] == [42, 123, 2026]


def test_dataset_manifest_and_cli_discovery():
    manifest = json.loads((ROOT / "data/dataset_manifest.json").read_text(encoding="utf-8"))
    assert len(manifest["files"]) == 11
    total_bccc = sum(e["valid_rows"] for e in manifest["files"] if e["dataset"] == "BCCC-cPacket-Cloud-DDoS-2024")
    total_cic = sum(e["valid_rows"] for e in manifest["files"] if e["dataset"] == "CICIDS2017")
    total_19 = sum(e["valid_rows"] for e in manifest["files"] if e["dataset"] == "CIC-DDoS2019_Subset")
    assert total_bccc == 700774
    assert total_cic == 2830743
    assert total_19 == 916859

    res = subprocess.run(
        [sys.executable, str(ROOT / "scripts/prepare_datasets.py"), "--print-config"],
        capture_output=True, text=True, check=False,
    )
    assert res.returncode == 0, res.stderr
    assert "700,774" in res.stdout and "916,859" in res.stdout


def test_public_results_and_figures_present():
    idx = pd.read_csv(ROOT / "results/RESULT_INDEX.csv")
    assert len(idx) >= 50
    for rel in idx["Public_File"]:
        p = ROOT / rel
        assert p.exists() and p.stat().st_size > 0, f"Missing public result: {rel}"

    fig_readme = (ROOT / "figures/README.md").read_text(encoding="utf-8")
    for stem in [
        "architecture/fig01_experimental_architecture",
        "performance/fig02_historical_3class_and_repro",
        "generalisation/fig03_recurrence_overlap_protocols",
        "generalisation/fig04_strict_splits_catboost_vs_stacking",
        "generalisation/fig05_40feat_ablation_roc_pr",
        "generalisation/fig06_cicddos2019_family_roc_pr",
        "generalisation/fig07_ks_psi_heatmap",
        "generalisation/fig08_treeshap_importance_shift",
        "generalisation/fig09_reliability_calibration_diagrams",
        "generalisation/fig10_threshold_sensitivity_curves",
        "performance/fig11_contemporary_baselines_efficiency",
        "robustness/fig12_sec15_robustness_comparison",
        "statistics/fig13_statistical_uncertainty_intervals",
    ]:
        assert (ROOT / "figures" / f"{stem}.png").exists()
        assert (ROOT / "figures" / f"{stem}.pdf").exists()
        assert f"{stem}.png" in fig_readme


def test_docs_citation_and_hygiene():
    for doc_name in [
        "DATASETS.md",
        "FEATURE_HARMONISATION.md",
        "EXPERIMENTAL_PROTOCOLS.md",
        "MODEL_CONFIGURATIONS.md",
        "REPRODUCIBILITY.md",
        "RESULTS.md",
        "LIMITATIONS.md",
        "PAPER_ARTIFACT_MAPPING.md",
    ]:
        p = ROOT / "docs" / doc_name
        assert p.exists() and p.stat().st_size > 100

    cff = yaml.safe_load((ROOT / "CITATION.cff").read_text(encoding="utf-8"))
    assert "Beyond Random Splits" in cff["title"]
    assert len(cff["authors"]) == 5

    # Verify zero hardcoded private machine paths in public code, configs, or docs
    for folder in ["src", "scripts", "configs", "docs", "results", "data"]:
        for f in (ROOT / folder).rglob("*"):
            if f.is_file() and f.suffix in {".py", ".md", ".yaml", ".yml", ".json"}:
                txt = f.read_text(encoding="utf-8", errors="ignore")
                assert "Users\\cool" not in txt and "Users/cool" not in txt, f"Hardcoded local path in {f}"
                assert "D:\\jnca_tmp" not in txt and "D:/jnca_tmp" not in txt, f"Hardcoded scratch path in {f}"
