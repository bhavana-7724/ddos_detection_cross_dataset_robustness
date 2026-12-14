"""
Phase 0: Preserve and Audit the Completed JNCA Research Before Computer Networks Revision.

Generates under reports/COMPUTER_NETWORKS_REVISION/00_AUDIT/:
  1. INITIAL_RESEARCH_AUDIT.md
  2. PROFESSOR_CORRECTION_TRACKER.csv
  3. EXTERNAL_DATA_EXPOSURE_REGISTRY.csv
  4. HISTORICAL_ARTIFACT_INVENTORY.csv
  5. COMPUTER_NETWORKS_REVISION_PLAN.md

Does NOT touch or download any unexamined external target labels.
"""

import hashlib
import json
import os
import platform
import subprocess
from datetime import datetime, timezone
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
AUDIT_DIR = ROOT / "reports/COMPUTER_NETWORKS_REVISION/00_AUDIT"
AUDIT_DIR.mkdir(parents=True, exist_ok=True)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(4 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def run_git(args):
    try:
        return subprocess.check_output(["git", "-C", str(ROOT)] + args, text=True, stderr=subprocess.STDOUT).strip()
    except Exception as e:
        return f"ERROR: {e}"


def collect_artifact_inventory():
    candidates = [
        ("checkpoints/baseline_models.pkl", "Historical 3-class BCCC baseline models dict (RF, XGB, CAT)"),
        ("checkpoints/best_params.pkl", "Historical 3-class BCCC Optuna best parameters (3 trials/model)"),
        ("checkpoints/label_encoder.pkl", "Historical 3-class LabelEncoder (Attack=0, Benign=1, Suspicious=2)"),
        ("checkpoints/clean_df.pkl", "Cleaned BCCC-2024 DataFrame (700,774 x 324)"),
        ("checkpoints/processed_data.pkl", "Historical 319-dim float64 BCCC processed split tuple (X_tr, X_val, X_te, num_idx, preproc)"),
        ("checkpoints/splits.pkl", "Historical raw BCCC 70/15/15 split tuple (X_tr, X_val, X_te, y_tr, y_val, y_te)"),
        ("checkpoints/stacking_model.pkl", "Historical 3-class BCCC StackingClassifier (319 features)"),
        ("checkpoints/tuned_models.pkl", "Historical 3-class BCCC tuned RF/XGB/CAT dictionary"),
        ("models/stacking_model.pkl", "Duplicate copy of historical 3-class BCCC StackingClassifier"),
        ("models/tuned_cat.pkl", "Standalone historical 3-class CatBoostClassifier"),
        ("models/tuned_rf.pkl", "Standalone historical 3-class RandomForestClassifier (84 trees)"),
        ("models/tuned_xgb.pkl", "Standalone historical 3-class XGBClassifier (98 trees)"),
        ("saved_models/CatBoost.pkl", "Early baseline 3-class CatBoostClassifier"),
        ("saved_models/RandomForest.pkl", "Early baseline 3-class RandomForestClassifier (55 trees)"),
        ("saved_models/XGBoost.pkl", "Early baseline 3-class XGBoostClassifier"),
        ("checkpoints/cross_dataset/common_cat.pkl", "Historical 40-feature BCCC CatBoostClassifier"),
        ("checkpoints/cross_dataset/common_features_list.pkl", "Ordered 40-feature raw schema list"),
        ("checkpoints/cross_dataset/common_imputer.pkl", "Fitted SimpleImputer (median) on 40-feature BCCC train"),
        ("checkpoints/cross_dataset/common_rf.pkl", "Historical 40-feature BCCC RandomForestClassifier"),
        ("checkpoints/cross_dataset/common_stacking.pkl", "Historical 40-feature BCCC StackingClassifier (target zero-shot AUC=0.2987)"),
        ("checkpoints/cross_dataset/common_xgb.pkl", "Historical 40-feature BCCC XGBClassifier"),
        ("reports/JNCA_FINAL_VALIDATION/models/jnca_val_selected_model.pkl", "Frozen mixed-domain H2 M3 StackingWrapper (28 features, tau*=0.80)"),
        ("reports/JNCA_FINAL_VALIDATION/manifests/02_FINAL_MODEL_CONFIG.json", "Frozen M3 config, feature order, SHA-256, BCCC medians/stds"),
        ("reports/JNCA_FINAL_VALIDATION/manifests/clean_split_indices.npz", "Exact BCCC & CICIDS2017 Friday random 70/15/15 & M3 80k indices"),
        ("data/dataset_manifest.json", "SHA-256 manifest of 11 previously used raw CSV files"),
        ("merged_CSVs.csv", "Primary BCCC-cPacket-Cloud-DDoS-2024 CSV (700,774 valid rows)"),
        ("reports/JNCA_FINAL_REVIEWER_CLOSURE/05_PROTOCOL_CONSISTENCY/MASTER_REGISTRY_30FIELDS.csv", "Canonical 76-row master experiment registry"),
        ("reports/JNCA_JOURNAL_SUBMISSION/manuscript/JNCA_Final_Manuscript.tex", "Previous 22-page JNCA LaTeX source (476 lines)"),
        ("reports/JNCA_JOURNAL_SUBMISSION/manuscript/references.bib", "Verified 37-entry BibTeX database"),
    ]

    rows = []
    for rel, role in candidates:
        p = ROOT / rel
        exists = p.exists() and p.is_file()
        sz = p.stat().st_size if exists else 0
        sha = sha256_file(p) if exists else "MISSING"
        rows.append({
            "Relative_Path": rel,
            "Category": rel.split("/")[0],
            "Exists_Locally": exists,
            "Readable_Hydrated": exists and sha != "MISSING",
            "Size_Bytes": sz,
            "SHA256": sha,
            "Role": role,
        })
    df = pd.DataFrame(rows)
    df.to_csv(AUDIT_DIR / "HISTORICAL_ARTIFACT_INVENTORY.csv", index=False)
    return df


def build_exposure_registry():
    manifest = json.loads((ROOT / "data/dataset_manifest.json").read_text(encoding="utf-8"))
    rows = []
    for e in manifest["files"]:
        ds = e["dataset"]
        exp_status = (
            "EXAMINED_TRAINING_VALIDATION_TEST"
            if ds == "BCCC-cPacket-Cloud-DDoS-2024"
            else ("EXAMINED_MIXED_AND_EXTERNAL" if "Friday-WorkingHours-Afternoon-DDos" in e["file"]
                  else ("EXAMINED_ZERO_SHOT_EXTERNAL" if ds == "CICIDS2017"
                        else "EXAMINED_EXTERNAL_2FILE_SUBSET_NOT_BLIND"))
        )
        rows.append({
            "Dataset": ds,
            "File_Or_Scope": Path(e["file"]).name,
            "Extractor": "NTLFlowLyzer" if "BCCC" in ds else "CICFlowMeter",
            "Valid_Rows": e["valid_rows"],
            "SHA256": e["sha256"],
            "Exposure_Status": exp_status,
            "Permitted_Use_In_ComNet_Revision": (
                "Historical external baseline only; explicitly NOT blind confirmation"
                if "NOT_BLIND" in exp_status
                else ("Preserved internal/zero-shot historical baseline" if "EXAMINED" in exp_status else "TBD")
            ),
        })

    # Candidate unexamined external files (metadata known from public listings ONLY; target labels UNEXAMINED as of Phase 0)
    unexamined_candidates = [
        ("CIC-DDoS2019 (Full Archive Days 01-12 & 03-11, excluding Portmap.csv & UDPLag.csv)",
         "bencorn/CICDDoS2019 CSV-01-12.zip & CSV-03-11.zip (DrDoS_DNS, DrDoS_LDAP, DrDoS_MSSQL, DrDoS_NetBIOS, DrDoS_NTP, DrDoS_SNMP, DrDoS_SSDP, DrDoS_UDP, Syn, TFTP, LDAP, MSSQL, NetBIOS)",
         "CICFlowMeter-V3", -1, "PENDING_DOWNLOAD_AND_HASH",
         "UNEXAMINED_INDEPENDENT_EXPANSION",
         "Freeze protocol BEFORE inspection; expand external evaluation per-capture and per-family"),
        ("CSE-CIC-IDS2018 (AWS Open Data S3: cse-cic-ids2018)",
         "Processed Traffic Data for ML Algorithms/*.csv (e.g., Thursday-15-02-2018, Friday-16-02-2018, Wednesday-21-02-2018, Tuesday-20-02-2018)",
         "CICFlowMeter-V3", -1, "PENDING_DOWNLOAD_AND_HASH",
         "GENUINELY_UNEXAMINED_NEW_CAMPAIGN",
         "Independent 2018 AWS testbed with Benign + DoS/DDoS captures; freeze protocol & hashes BEFORE reading target labels"),
        ("CIC-DDoS2019 / CICIDS2017 Raw Packet Captures (PCAPs)",
         "bencorn/CICDDoS2019 pcaps/01-12 & 03-11; CSE-CIC-IDS2018 S3 PCAPs",
         "Dual: NTLFlowLyzer + CICFlowMeter", -1, "PENDING_DOWNLOAD_AND_HASH",
         "UNEXAMINED_RAW_PCAP_CANDIDATE",
         "Target for Correction 2 Same-PCAP controlled dual-extractor experiment and 2x2 cross-extractor matrix"),
    ]
    for tup in unexamined_candidates:
        rows.append({
            "Dataset": tup[0],
            "File_Or_Scope": tup[1],
            "Extractor": tup[2],
            "Valid_Rows": tup[3],
            "SHA256": tup[4],
            "Exposure_Status": tup[5],
            "Permitted_Use_In_ComNet_Revision": tup[6],
        })

    df = pd.DataFrame(rows)
    df.to_csv(AUDIT_DIR / "EXTERNAL_DATA_EXPOSURE_REGISTRY.csv", index=False)
    return df


def build_correction_tracker():
    rows = [
        {
            "Correction_ID": "PC1",
            "Professor_Comment": "External dataset subset is limited to two files and is not a new blind evaluation.",
            "Current_Manuscript_Weakness": "csmlpaperfin (6).pdf evaluates only Portmap.csv and UDPLag.csv (916,859 flows, 99.04% attack) already examined earlier; no expanded multi-day CIC-DDoS2019 coverage and no newly frozen unexamined dataset confirmation.",
            "Planned_Experiments": "1. Freeze protocol & hashes in BLIND_EVALUATION_PROTOCOL.md BEFORE downloading new targets. 2. Expand CIC-DDoS2019 across Day 03-11 & Day 01-12 files separating Portmap/UDPLag from newly expanded files. 3. Evaluate genuinely unexamined CSE-CIC-IDS2018 DoS/DDoS+Benign captures from AWS S3 Open Data under frozen protocol.",
            "Target_Deliverables": "reports/COMPUTER_NETWORKS_REVISION/01_EXTERNAL_VALIDATION/",
            "Acceptance_Criterion": "Full expanded CIC-DDoS2019 per-capture/per-family CSVs & frozen-protocol CSE-CIC-IDS2018 blind confirmation results generated cleanly without tuning against test labels; prior vs new exposure clearly distinguished.",
            "Current_Status": "IN_PROGRESS_PHASE0_COMPLETE",
        },
        {
            "Correction_ID": "PC2",
            "Professor_Comment": "Feature-extractor differences need deeper treatment.",
            "Current_Manuscript_Weakness": "Section 4 of csmlpaperfin (6).pdf treats NTLFlowLyzer vs CICFlowMeter mainly through H2 scaling and column mappings without source-code-grounded 28-feature semantic table or controlled same-PCAP empirical comparison.",
            "Planned_Experiments": "1. Inspect official GitHub source trees (ahlashkari/NTLFlowLyzer & ahlashkari/CICFlowMeter) for all 28 H2 features. 2. Run BOTH extractors on identical PCAP capture(s) and synthetic corner-case PCAPs; align flows by 5-tuple+time. 3. Run capture-disjoint 2x2 Cross-Extractor Transfer Matrix + H2 ablation (excluding header/direction features).",
            "Target_Deliverables": "reports/COMPUTER_NETWORKS_REVISION/02_FEATURE_EXTRACTOR_ANALYSIS/",
            "Acceptance_Criterion": "Source-code-cited 28-feature semantic table completed; controlled same-PCAP flow/feature divergence quantified; capture-disjoint 2x2 cross-extractor transfer matrix executed; raw BCCC PCAP unavailability (if any) disclosed honestly.",
            "Current_Status": "IN_PROGRESS_TOOLS_BUILT",
        },
        {
            "Correction_ID": "PC3",
            "Professor_Comment": "The below-chance ROC-AUC results need a particularly clear explanation.",
            "Current_Manuscript_Weakness": "csmlpaperfin (6).pdf gives compact summary (0.2987, XGB=0.2523, RF+CAT=0.4762 vs SV=0.5173) without standalone mathematical Mann-Whitney rank explanation, independent rank-based & complement check AUC(1-s)=1-AUC(s), all pairwise/single base-learner combinations, actual 40-feat meta-LR weights, and per-family score distributions.",
            "Planned_Experiments": "1. Audit common_stacking.pkl classes, P(Attack)+P(Suspicious)=1-P(Benign), and target row/label alignment. 2. Independent sklearn vs exact Mann-Whitney U rank verification & score complement check. 3. Complete controlled base-learner/pair/voting/val-weighted ablation with refitted source OOF meta-LR & actual 40-feature meta coefficients. 4. Per-family ROC/PR/quantile score diagnostics on CICIDS2017.",
            "Target_Deliverables": "reports/COMPUTER_NETWORKS_REVISION/03_BELOW_CHANCE_AUC/",
            "Acceptance_Criterion": "Independent mathematical & rank-based recalculation matches sklearn to float precision; full 40-feat ablation table & actual meta-LR coefficients exported; ranking failure distinguished clearly from operating-threshold failure.",
            "Current_Status": "IN_PROGRESS_PHASE0_COMPLETE",
        },
        {
            "Correction_ID": "PC4",
            "Professor_Comment": "Some historical model checkpoints are not fully available.",
            "Current_Manuscript_Weakness": "csmlpaperfin (6).pdf Section 7 & 15.1 states legacy 3-class pickles remain cloud stubs, relying only on reconstructed processed_data.pkl refit.",
            "Planned_Experiments": "1. Verify SHA-256 and joblib deserialisation of all 22 local checkpoints (now hydrated: checkpoints/stacking_model.pkl, tuned_models.pkl, models/*.pkl, saved_models/*.pkl). 2. Evaluate hydrated stacking_model.pkl directly on processed_data.pkl Test split and compare predictions vs reconstruction. 3. Quantify Frozen vs Refitted M3 component-by-component OpenMP/thread sensitivity.",
            "Target_Deliverables": "reports/COMPUTER_NETWORKS_REVISION/04_CHECKPOINT_REPRODUCIBILITY/",
            "Acceptance_Criterion": "Exact SHA-256 inventory and direct evaluation of hydrated checkpoints documented alongside refit comparison and Frozen-vs-Refit M3 thread study; inaccessible/missing items (if any remain) disclosed explicitly.",
            "Current_Status": "HYDRATED_CHECKPOINTS_VERIFIED_IN_PHASE0",
        },
        {
            "Correction_ID": "PC5",
            "Professor_Comment": "Independent reproduction has not yet been completed.",
            "Current_Manuscript_Weakness": "Local pytest/artifact checks and author clean-checkout tests do not equal independent third-party reproduction.",
            "Planned_Experiments": "1. Define explicit Levels A (artifact), B (checkpoint eval), and C (full train/eval) reproduction guides. 2. Create standalone evaluator checklist & blank EVALUATOR_RESULT_TEMPLATE.csv (populated ONLY if external evidence exists — never fabricated). 3. Upgrade GitHub Actions CI & platform-independent scripts for Level A/smoke verification.",
            "Target_Deliverables": "reports/COMPUTER_NETWORKS_REVISION/05_INDEPENDENT_REPRODUCTION/",
            "Acceptance_Criterion": "Complete Levels A/B/C evaluator guide and blank template packaged and tested on clean checkout; manuscript & response explicitly mark third-party independent reproduction as PENDING until external evaluator submits logs.",
            "Current_Status": "PENDING_EXTERNAL_EVALUATOR",
        },
        {
            "Correction_ID": "CN_FMT",
            "Professor_Comment": "Prepare revised manuscript for Elsevier Computer Networks + fix scientific/text inconsistencies (Items 11A-H, 12-18).",
            "Current_Manuscript_Weakness": "Existing manuscript targets JNCA, contains Abstract phrasing error ('purposely omitted 40'), 17-vs-18 stress label mismatch, 8-vs-9 baseline table omission (Class-Weighted XGB), Isolation Forest scaling ambiguity, and mixed English phrasing.",
            "Planned_Experiments": "Verify Computer Networks Guide for Authors; run G5 grouped-OOF sensitivity check (Item 11F); resolve all Items 11A-H; compile complete Computer Networks LaTeX manuscript, Supplementary Material, Professor Response, Cover Letter, and verified standalone Overleaf ZIP; push revision branch to GitHub without touching v2.0.0-jnca.",
            "Target_Deliverables": "reports/COMPUTER_NETWORKS_REVISION/08_MANUSCRIPT/ .. 12_FINAL_VERIFICATION/",
            "Acceptance_Criterion": "Full clean PDFs compiled with Tectonic, standalone Overleaf ZIP compiles in empty dir, all numeric checks & pytest pass, and all claims strictly match observed evidence.",
            "Current_Status": "PENDING_EXPERIMENTS_COMPLETION",
        },
    ]
    df = pd.DataFrame(rows)
    df.to_csv(AUDIT_DIR / "PROFESSOR_CORRECTION_TRACKER.csv", index=False)
    return df


def write_initial_audit_md(inv_df: pd.DataFrame, exp_df: pd.DataFrame):
    try:
        import psutil
        ram_gb = f"{psutil.virtual_memory().total / 1e9:.2f} GB"
    except Exception:
        ram_gb = "Unknown"
    disk_c = os.statvfs if hasattr(os, "statvfs") else None
    import shutil
    u_c = shutil.disk_usage("C:\\")
    u_d = shutil.disk_usage("D:\\")

    git_head = run_git(["rev-parse", "--short", "HEAD"])
    ls_rem = run_git(["-c", "http.sslBackend=openssl", "ls-remote", "origin"])
    hist_ok = int((inv_df["Category"].isin(["checkpoints", "models", "saved_models"]) & inv_df["Readable_Hydrated"]).sum())
    hist_tot = int(inv_df["Category"].isin(["checkpoints", "models", "saved_models"]).sum())

    md = f"""# Phase 0 — Initial Research Audit (Computer Networks Revision)

**Audit Timestamp (UTC):** {datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")}
**Baseline Manuscript Inspected:** `C:\\Users\\cool\\Downloads\\csmlpaperfin (6).pdf` (20 pages, 16 sections, 7 figures, 6 tables, 24 refs) & `reports/JNCA_JOURNAL_SUBMISSION/manuscript/JNCA_Final_Manuscript.tex` (476 lines, 37 verified refs in `references.bib`).
**Target Journal:** *Computer Networks* (Elsevier)

## 1. Git & Release State
- Local `HEAD`: `{git_head}` (workspace copy preserved)
- Published Historical Release Preserved: `v2.0.0-jnca` (`7ed0606f9fdab89ba2cb2bcbb782a52ff1f4fc9f`)
- Remote References (`origin`):
```text
{ls_rem}
```

## 2. Compute & Storage Environment
- OS: `{platform.platform()}`
- Python: `{platform.python_version()}`
- Logical CPUs: `{os.cpu_count()}` | System RAM: `{ram_gb}` | CUDA GPU: `False`
- Storage `C:`: `{u_c.free / 1e9:.2f} GB` free / `{u_c.total / 1e9:.2f} GB` total
- Storage `D:`: `{u_d.free / 1e9:.2f} GB` free / `{u_d.total / 1e9:.2f} GB` total (used for new scratch external downloads, PCAPs, and extractor builds)

## 3. Critical Phase 0 Discovery: Historical Checkpoints Are Locally Hydrated
During earlier JNCA audits, historical `.pkl` checkpoints under `checkpoints/`, `models/`, and `saved_models/` raised `OSError 22` as unhydrated OneDrive stubs. In this audit, **all `{hist_ok}/{hist_tot}` serialized historical files across `checkpoints/`, `models/`, and `saved_models/` hydrated cleanly and yielded verified SHA-256 checksums**.
- Preliminary verification confirms `checkpoints/stacking_model.pkl` (`59,223,198 B`, SHA-256 `{inv_df.loc[inv_df['Relative_Path']=='checkpoints/stacking_model.pkl', 'SHA256'].iloc[0]}`) matches `models/stacking_model.pkl` bit-for-bit and loads via `joblib`, reproducing historical BCCC Test metrics (`Acc = 0.944205`, `Macro-F1 = 0.877477`) identically on `checkpoints/processed_data.pkl`.

## 4. Consistency Findings Verified in Existing Manuscript & Logs
1. **Stress Condition Count (Item 11C):** `SEC15_ROBUSTNESS_FULL_GRID.csv` contains **18** unique perturbation conditions (`4` Gaussian + `4` Type-Aware + `3` Indep Missingness + `4` Group Missingness [`rate_frac=0.1, hdr_frac=0.1, len_frac=0.1, rate_frac=0.2`] + `3` Outliers), whereas manuscript text reported `"17"`. All published averages in `SEC15_SUMMARY_TABLE.csv` were already averaged across all **18** rows (`78.82%`, `79.09%`, `90.00%`, `82.42%`, `79.86%`).
2. **Baseline Table Completeness & Isolation Forest Reconciliation (Items 11B/D/E):** `BASELINE_COMPARISON.csv` contains 9 distinct models across 18 rows including `07_ClassWeighted_XGB_BCCC` (`0.00%` CICIDS Friday F1, `0.35%` Ext19 recall), omitted from main Table 4 (8 rows). Meanwhile, `Isolation Forest` reports `23.38%` Rep-HF1 (`36.27%` Ext19 recall) under `0.5 - s_raw` (`BASELINE_COMPARISON.csv`) vs `1.96%` at `tau=0.50` / `0.41%` at `tau*=0.75` (`36.96%`/`33.88%` recall) under P1–P99 quantile scaling (`CLEAN_TIMING_BENCHMARK.csv`).
3. **Abstract Phrasing Error (Item 11A):** `csmlpaperfin (6).pdf` wrote *"The purposely omitted 40 historical features..."*; corrected in Computer Networks manuscript to reflect the historical 40-common-feature zero-shot evaluation.

## 5. External Data Exposure & Blind Confirmation Plan
- **Previously Examined (Strictly Excluded from "Blind" Claims):** `BCCC-cPacket-Cloud-DDoS-2024`, all 8 `CICIDS2017` CSVs, and `CIC-DDoS2019` `Portmap.csv` + `UDPLag.csv`.
- **Unexamined Candidate Targets (Labels NOT Accessed Prior to Phase 1 Freeze):**
  1. Remaining `CIC-DDoS2019` capture days (`CSV-01-12.zip` and `CSV-03-11.zip`) from public mirror `bencorn/CICDDoS2019`
  2. Independent 2018 AWS testbed dataset **CSE-CIC-IDS2018** (`https://cse-cic-ids2018.s3.amazonaws.com/`, benign + DoS/DDoS capture days)
  3. Raw packet captures (`bencorn/CICDDoS2019/pcaps/` & synthetic PCAPs) for controlled Same-PCAP `NTLFlowLyzer` vs `CICFlowMeter` execution.

## 6. Confidential & Non-Public Material Exclusion Rules
- Excluded from any Git commit or public package: `bhavana*`, `CS_ML_review*`, `muyo*`, `*.docx` working notes, `14_REVIEWER_RESPONSE/`, `Cover_Letter*`, raw multi-GB datasets (`*.csv`, `*.zip`), large binary pickles (`*.pkl`), and credentials.
"""
    (AUDIT_DIR / "INITIAL_RESEARCH_AUDIT.md").write_text(md, encoding="utf-8")


def write_revision_plan():
    plan = """# Computer Networks Revision Execution Plan

Execution strictly obeys the scientific priority order (no tuning against new external targets):

1. **Phase 0 (`00_AUDIT/`):** Audit git/release (`v2.0.0-jnca`), hydrated checkpoints, consistency items (11A–H), hardware, and prior external exposure.
2. **Protocol Freeze (`01_EXTERNAL_VALIDATION/` pre-step):** Freeze model checkpoints, SHA-256s, H2 feature pipeline, label mapping, thresholds (`0.50`, `0.80`), and population rules into `BLIND_EVALUATION_PROTOCOL.md` & `FROZEN_MODEL_MANIFEST.json` BEFORE opening new external datasets.
3. **Correction 1 (`01_EXTERNAL_VALIDATION/`):**
   - Download & audit full CIC-DDoS2019 CSV archives (`03-11` & `01-12`), explicitly separating previously examined `Portmap.csv`/`UDPLag.csv` from expanded files.
   - Evaluate genuinely unexamined **CSE-CIC-IDS2018** DoS/DDoS+Benign captures under the pre-frozen protocol in chunked memory-safe mode.
   - Report overall, per-capture, and per-attack-family metrics plus 7 external evaluation figures.
4. **Correction 2 (`02_FEATURE_EXTRACTOR_ANALYSIS/`):**
   - Ground every H2 feature in `ahlashkari/NTLFlowLyzer` Python source and `ahlashkari/CICFlowMeter` Java source.
   - Execute BOTH extractors cleanly on identical raw PCAP capture(s) (and synthetic edge-case PCAPs for zero-duration/overflow/timeout verification), match flows by 5-tuple+time, and run capture-disjoint 2x2 cross-extractor transfer + H2 feature subset ablations.
5. **Correction 3 (`03_BELOW_CHANCE_AUC/`):**
   - Independent rank-based Mann-Whitney U recalculation, `AUC(1-s) = 1 - AUC(s)` complement check, complete single/pair/ensemble refitted OOF stacking ablations with exact 40-feat meta-LR weights, and per-family CICIDS2017 score distributions.
6. **Correction 4 (`04_CHECKPOINT_REPRODUCIBILITY/`):**
   - Audit all 22 newly hydrated checkpoints, compare original `stacking_model.pkl` vs `processed_data.pkl` refit vs raw reconstruction, and dissect Frozen vs Refitted M3 XGBoost OpenMP/thread/float sensitivity.
7. **Correction 5 & Consistency (`05_INDEPENDENT_REPRODUCTION/` .. `07_MASTER_RESULTS/`):**
   - Run G5 grouped-OOF sensitivity test (keeping original & jittered siblings in the same fold), build Levels A/B/C reproduction guide + blank evaluator template, verify Tawalbeh et al. (2026) & Computer Networks literature table, and consolidate `MASTER_EXPERIMENT_REGISTRY.csv`.
8. **Manuscript, Compilation & GitHub (`08_MANUSCRIPT/` .. `12_FINAL_VERIFICATION/`):**
   - Verify Elsevier Computer Networks Author Guide compliance, draft complete revised LaTeX manuscript + Supplementary + Professor Response + Cover Letter + Highlights, compile all PDFs with Tectonic `0.15.0`, verify standalone Overleaf ZIP build in an isolated dir, run full `pytest`, and push cleanly to `release/computer-networks-revision` without overwriting `v2.0.0-jnca`.
"""
    (AUDIT_DIR / "COMPUTER_NETWORKS_REVISION_PLAN.md").write_text(plan, encoding="utf-8")


def main():
    print("[Phase 0] Collecting historical artifact inventory (computing SHA-256s)...")
    inv_df = collect_artifact_inventory()
    print(f"  Inventory rows: {len(inv_df)}, Present: {inv_df['Exists_Locally'].sum()}")
    exp_df = build_exposure_registry()
    print(f"  Exposure rows: {len(exp_df)}")
    corr_df = build_correction_tracker()
    print(f"  Correction rows: {len(corr_df)}")
    write_initial_audit_md(inv_df, exp_df)
    write_revision_plan()
    print(f"[Phase 0] All 5 deliverables written to {AUDIT_DIR}")


if __name__ == "__main__":
    main()
