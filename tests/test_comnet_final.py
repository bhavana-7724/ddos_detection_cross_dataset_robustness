"""Comprehensive automated verification tests for reports/COMPUTER_NETWORKS_FINAL/."""

import re
import zipfile
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
FIN = ROOT / "reports/COMPUTER_NETWORKS_FINAL"


def test_final_directory_structure_and_closures():
    required = [
        FIN / "00_AUDIT/FINAL_RESEARCH_AUDIT.md",
        FIN / "00_AUDIT/PROFESSOR_CORRECTION_MASTER_TRACKER.csv",
        FIN / "00_AUDIT/MISSING_EVIDENCE_REGISTRY.csv",
        FIN / "01_EXTERNAL_VALIDATION/COMPLETE_EXTERNAL_DATASET_MANIFEST.csv",
        FIN / "01_EXTERNAL_VALIDATION/EXACT_FULL_POPULATION_AUC_VERIFICATION.csv",
        FIN / "01_EXTERNAL_VALIDATION/EXPANDED_EXTERNAL_RESULTS.csv",
        FIN / "01_EXTERNAL_VALIDATION/PC1_EXTERNAL_VALIDATION_CLOSURE.md",
        FIN / "02_FEATURE_EXTRACTOR_ANALYSIS/H2_SEMANTIC_EQUIVALENCE_COMPLETE.csv",
        FIN / "02_FEATURE_EXTRACTOR_ANALYSIS/PCAP_INPUT_PROVENANCE.csv",
        FIN / "02_FEATURE_EXTRACTOR_ANALYSIS/PC2_EXTRACTOR_DIVERGENCE_CLOSURE.md",
        FIN / "03_BELOW_CHANCE_AUC/INDEPENDENT_AUC_RECALCULATION.csv",
        FIN / "03_BELOW_CHANCE_AUC/PC3_BELOW_CHANCE_AUC_CLOSURE.md",
        FIN / "04_CHECKPOINT_REPRODUCIBILITY/ARTIFACTS_14ITEM_AUDIT.csv",
        FIN / "04_CHECKPOINT_REPRODUCIBILITY/M3_REFIT_RECONCILIATION.csv",
        FIN / "04_CHECKPOINT_REPRODUCIBILITY/PC4_CHECKPOINT_RECOVERY_CLOSURE.md",
        FIN / "05_INDEPENDENT_REPRODUCTION/PC5_INDEPENDENT_REPRODUCTION_CLOSURE.md",
        FIN / "06_LITERATURE/BASE_PAPER_COMPARISON.md",
        FIN / "06_LITERATURE/LITERATURE_REVIEW_VERIFICATION.md",
        FIN / "07_MASTER_RESULTS/MASTER_EXPERIMENT_REGISTRY.csv",
        FIN / "08_FINAL_MANUSCRIPT/Computer_Networks_Final_Manuscript.tex",
        FIN / "08_FINAL_MANUSCRIPT/Computer_Networks_Final_Manuscript.pdf",
        FIN / "08_FINAL_MANUSCRIPT/Computer_Networks_Final_Overleaf.zip",
        FIN / "09_SUPPLEMENTARY/Supplementary_Material.pdf",
        FIN / "10_PROFESSOR_RESPONSE/PROFESSOR_CORRECTION_RESPONSE.pdf",
        FIN / "11_SUBMISSION_DOCUMENTS/Highlights.txt",
        FIN / "11_SUBMISSION_DOCUMENTS/Cover_Letter.pdf",
        FIN / "11_SUBMISSION_DOCUMENTS/Graphical_Abstract.pdf",
        FIN / "12_FINAL_VERIFICATION/MANUSCRIPT_NUMERICAL_AUDIT.csv",
        FIN / "12_FINAL_VERIFICATION/SCIENTIFIC_CLAIM_EVIDENCE_MATRIX.csv",
        FIN / "12_FINAL_VERIFICATION/OVERLEAF_COMPILATION_LOG.txt",
        FIN / "12_FINAL_VERIFICATION/FINAL_SUBMISSION_READINESS_REPORT.md",
    ]
    for p in required:
        assert p.exists() and p.stat().st_size > 0, f"Missing or empty deliverable: {p}"


def test_negative_fwd_header_and_exact_auc_fixes():
    man = pd.read_csv(FIN / "01_EXTERNAL_VALIDATION/COMPLETE_EXTERNAL_DATASET_MANIFEST.csv")
    assert len(man) == 22
    assert int(man["Negative_FwdHdr_Rows"].sum()) == 8779248
    port = man[man["File_Name"] == "Portmap.csv"].iloc[0]
    assert int(port["Negative_FwdHdr_Rows"]) == 1785

    ex = pd.read_csv(FIN / "01_EXTERNAL_VALIDATION/EXACT_FULL_POPULATION_AUC_VERIFICATION.csv")
    assert len(ex) == 36  # 3 pools x 12 frozen models
    m3_2f = ex[(ex["Pool_ID"] == "CICDDoS2019_PrevExamined_2File") & (ex["Model_ID"] == "Frozen_M3_Stacking")].iloc[0]
    assert abs(float(m3_2f["Exact_Full_ROC_AUC"]) - 0.700111) < 1e-5


def test_h2_complete_matrix_and_doi_and_reconciliation():
    h2 = pd.read_csv(FIN / "02_FEATURE_EXTRACTOR_ANALYSIS/H2_SEMANTIC_EQUIVALENCE_COMPLETE.csv")
    assert len(h2) == 28
    assert len(h2.columns) >= 15

    lit = (FIN / "06_LITERATURE/LITERATURE_REVIEW_VERIFICATION.md").read_text(encoding="utf-8")
    assert "10.1109/SPW53761.2021.00009" in lit
    assert "10.1109/SPW53761.2021.00008" not in lit

    m3_rec = pd.read_csv(FIN / "04_CHECKPOINT_REPRODUCIBILITY/M3_REFIT_RECONCILIATION.csv")
    assert len(m3_rec) == 4
    art14 = pd.read_csv(FIN / "04_CHECKPOINT_REPRODUCIBILITY/ARTIFACTS_14ITEM_AUDIT.csv")
    assert len(art14) == 14


def test_single_file_editable_manuscript_and_overleaf_zip():
    tex = (FIN / "08_FINAL_MANUSCRIPT/Computer_Networks_Final_Manuscript.tex").read_text(encoding="utf-8")
    assert "\\input{" not in tex, "Final manuscript must be single-file editable with inline tables"
    assert "\\journal{Computer Networks}" in tex
    assert "Journal of Network and Computer Applications" not in tex
    assert tex.count("\\begin{figure") == 12
    assert tex.count("\\begin{table") == 12

    hl = [l.strip() for l in (FIN / "11_SUBMISSION_DOCUMENTS/Highlights.txt").read_text(encoding="utf-8").splitlines() if l.strip()]
    assert 3 <= len(hl) <= 5
    assert all(len(l) <= 85 for l in hl)

    zip_p = FIN / "08_FINAL_MANUSCRIPT/Computer_Networks_Final_Overleaf.zip"
    with zipfile.ZipFile(zip_p) as zf:
        names = set(zf.namelist())
        assert "Computer_Networks_Final_Manuscript.tex" in names
        assert "references.bib" in names
        figs = [n for n in names if n.startswith("figures/") and n.endswith(".pdf")]
        assert len(figs) == 12

    audit = pd.read_csv(FIN / "12_FINAL_VERIFICATION/MANUSCRIPT_NUMERICAL_AUDIT.csv")
    assert (audit["Status"] == "PASS").all()
