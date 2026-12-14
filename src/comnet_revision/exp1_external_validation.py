"""
Correction 1: Expanded CIC-DDoS2019 (Day 03-11 & Day 01-12) and Pre-Frozen Unexamined
CSE-CIC-IDS2018 DoS/DDoS Evaluation.

Outputs under reports/COMPUTER_NETWORKS_REVISION/01_EXTERNAL_VALIDATION/:
  - COMPLETE_EXTERNAL_DATASET_MANIFEST.csv
  - EXPANDED_EXTERNAL_RESULTS.csv
  - PER_CAPTURE_RESULTS.csv
  - PER_ATTACK_FAMILY_RESULTS.csv
  - PREDICTION_PROVENANCE.json
  - EXTERNAL_GENERALISATION_REPORT.md
  - figures/ (7 required external evaluation figures in PNG+PDF)

Strictly reads pre-frozen models and H2 alias rules from FROZEN_MODEL_MANIFEST.json.
Never modifies model weights, hyperparameters, or thresholds against external test labels.
"""

import gc
import hashlib
import json
import os
import tempfile
import time
import zipfile
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

from src.jnca_revision.utils import register_jnca_wrappers, save_fig_multi
from src.jnca_validation.features import extract_harmonized_features

ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = ROOT / "reports/COMPUTER_NETWORKS_REVISION/01_EXTERNAL_VALIDATION"
FIG_DIR = OUT_DIR / "figures"
OUT_DIR.mkdir(parents=True, exist_ok=True)
FIG_DIR.mkdir(parents=True, exist_ok=True)
_SCRATCH = Path(os.environ.get("DDOS_SCRATCH_DIR", tempfile.gettempdir()))
EXT_BASE = Path(os.environ.get("DDOS_EXT_DATA_DIR", str(_SCRATCH / "ext_data")))
CACHE_DIR = _SCRATCH / "ext_cache"
CACHE_DIR.mkdir(parents=True, exist_ok=True)

CHUNK_SIZE = 400_000


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(4 * 1024 * 1024), b""):
            h.update(b)
    return h.hexdigest()


def sha256_stream(zf: zipfile.ZipFile, member: str) -> str:
    h = hashlib.sha256()
    with zf.open(member) as f:
        for b in iter(lambda: f.read(4 * 1024 * 1024), b""):
            h.update(b)
    return h.hexdigest()


def normalize_chunk_for_h2(df_chunk: pd.DataFrame, col_aliases: dict) -> tuple[pd.DataFrame, np.ndarray, np.ndarray, int]:
    """Map CIC2017/2019 or CSE-CIC-IDS2018 columns cleanly to CIC_REQUIRED_COLS and valid binary labels."""
    df_chunk = df_chunk.copy()
    df_chunk.columns = [str(c).strip() for c in df_chunk.columns]

    # Rename abbreviated IDS2018 columns if present
    rename_map = {}
    for canonical, alias in col_aliases.items():
        if canonical not in df_chunk.columns and alias in df_chunk.columns:
            rename_map[alias] = canonical
    if rename_map:
        df_chunk = df_chunk.rename(columns=rename_map)

    raw_n = len(df_chunk)
    lbl = df_chunk["Label"].astype(str).str.strip()
    # Filter malformed repeated CSV header rows ('Label') or empty/nan labels
    valid_mask = (~lbl.str.lower().isin({"label", "nan", "", "none"})) & lbl.notna()
    invalid_n = int((~valid_mask).sum())
    if invalid_n:
        df_chunk = df_chunk.loc[valid_mask].reset_index(drop=True)
        lbl = lbl.loc[valid_mask].reset_index(drop=True)

    y_bin = (lbl.str.lower() != "benign").astype(np.int64).values
    X_h2 = extract_harmonized_features(df_chunk, schema="cic", mode="H2").astype(np.float32)
    return X_h2, y_bin, lbl.values, invalid_n


def compute_metrics_from_counts(tp, tn, fp, fn, y_all=None, p_all=None):
    tot = tp + tn + fp + fn
    pos = tp + fn
    neg = tn + fp
    acc = (tp + tn) / tot if tot > 0 else np.nan
    prec = tp / (tp + fp) if (tp + fp) > 0 else np.nan
    rec = tp / pos if pos > 0 else np.nan
    f1 = (2 * tp) / (2 * tp + fp + fn) if (2 * tp + fp + fn) > 0 else np.nan
    spec = tn / neg if neg > 0 else np.nan
    fpr = fp / neg if neg > 0 else np.nan
    fnr = fn / pos if pos > 0 else np.nan
    bal_acc = 0.5 * (rec + spec) if (not np.isnan(rec) and not np.isnan(spec)) else np.nan
    # Macro F1
    f1_neg = (2 * tn) / (2 * tn + fp + fn) if (2 * tn + fp + fn) > 0 else np.nan
    macro_f1 = 0.5 * (f1 + f1_neg) if (not np.isnan(f1) and not np.isnan(f1_neg)) else np.nan
    prev = pos / tot if tot > 0 else np.nan

    auc = np.nan
    ap = np.nan
    if y_all is not None and p_all is not None and pos > 0 and neg > 0:
        try:
            auc = float(roc_auc_score(y_all, p_all))
            ap = float(average_precision_score(y_all, p_all))
        except Exception:
            pass
    return {
        "Total_Flows": int(tot),
        "Benign_Support": int(neg),
        "Attack_Support": int(pos),
        "Prevalence": float(prev) if not np.isnan(prev) else np.nan,
        "TP": int(tp),
        "TN": int(tn),
        "FP": int(fp),
        "FN": int(fn),
        "Accuracy": float(acc) if not np.isnan(acc) else np.nan,
        "Attack_Precision": float(prec) if not np.isnan(prec) else np.nan,
        "Attack_Recall": float(rec) if not np.isnan(rec) else np.nan,
        "Attack_F1": float(f1) if not np.isnan(f1) else np.nan,
        "Macro_F1": float(macro_f1) if not np.isnan(macro_f1) else np.nan,
        "Balanced_Accuracy": float(bal_acc) if not np.isnan(bal_acc) else np.nan,
        "Specificity": float(spec) if not np.isnan(spec) else np.nan,
        "FPR": float(fpr) if not np.isnan(fpr) else np.nan,
        "FNR": float(fnr) if not np.isnan(fnr) else np.nan,
        "ROC_AUC": auc,
        "Average_Precision": ap,
    }


def load_frozen_suite():
    register_jnca_wrappers()
    manifest_path = OUT_DIR / "FROZEN_MODEL_MANIFEST.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    models = []
    for m in manifest["models"]:
        obj = joblib.load(m["checkpoint_path"])
        # Use 8 parallel workers safely during inference on 8-core CPU
        if hasattr(obj, "base_clfs"):
            for b in obj.base_clfs:
                if hasattr(b, "n_jobs"):
                    b.n_jobs = 8
        elif hasattr(obj, "models"):
            for b in obj.models:
                if hasattr(b, "n_jobs"):
                    b.n_jobs = 8
        elif hasattr(obj, "m1"):
            for sub_m in [obj.m1, obj.m2]:
                for b in getattr(sub_m, "base_clfs", []):
                    if hasattr(b, "n_jobs"):
                        b.n_jobs = 8
        elif hasattr(obj, "model") and hasattr(obj.model, "n_jobs"):
            obj.model.n_jobs = 8
        elif hasattr(obj, "n_jobs"):
            obj.n_jobs = 8
        models.append((m["model_id"], obj, float(m["diagnostic_threshold"]), float(m["val_selected_threshold"]), m["sha256"]))
    return manifest, models


def iter_csv_sources():
    """Yield standardized descriptors for Previously Examined, Expanded CIC-DDoS2019, and Blind IDS2018 captures."""
    # 1. Previously examined local 2-file subset
    for fname in ["Portmap.csv", "UDPLag.csv"]:
        p = ROOT / "data/cicddos2019" / fname
        yield {
            "Dataset_Campaign": "CIC-DDoS2019",
            "Capture_Day": "Day_03_11",
            "File_Name": fname,
            "Exposure_Category": "Previously_Examined_2File",
            "Source_Type": "csv",
            "Path": p,
            "Member": None,
        }

    # 2. Expanded CIC-DDoS2019 Day 03-11 (ZIP streaming, skip duplicates already counted or tag them explicitly)
    z0311 = EXT_BASE / "cicddos2019/CSV-03-11.zip"
    if z0311.exists():
        with zipfile.ZipFile(z0311) as zf:
            for mem in sorted(zf.namelist()):
                if not mem.lower().endswith(".csv"):
                    continue
                bname = Path(mem).name
                if bname in {"Portmap.csv", "UDPLag.csv"}:
                    # Previously examined local files came from these exact 03-11 captures; mark as Expanded_03_11_OverlapCheck vs New
                    continue
                yield {
                    "Dataset_Campaign": "CIC-DDoS2019",
                    "Capture_Day": "Day_03_11",
                    "File_Name": bname,
                    "Exposure_Category": "Expanded_CICDDoS2019_Day03_11_New",
                    "Source_Type": "zip",
                    "Path": z0311,
                    "Member": mem,
                }

    # 3. Expanded CIC-DDoS2019 Day 01-12
    z0112 = EXT_BASE / "cicddos2019/CSV-01-12.zip"
    if z0112.exists():
        with zipfile.ZipFile(z0112) as zf:
            for mem in sorted(zf.namelist()):
                if not mem.lower().endswith(".csv"):
                    continue
                bname = Path(mem).name
                yield {
                    "Dataset_Campaign": "CIC-DDoS2019",
                    "Capture_Day": "Day_01_12",
                    "File_Name": bname,
                    "Exposure_Category": "Expanded_CICDDoS2019_Day01_12_New",
                    "Source_Type": "zip",
                    "Path": z0112,
                    "Member": mem,
                }

    # 4. Pre-frozen Blind Campaign CSE-CIC-IDS2018
    ids18_specs = [
        ("Thursday-15-02-2018_TrafficForML_CICFlowMeter.csv", "Day_15_02_2018", "Blind_IDS2018_DoS_GoldenEye_Slowloris"),
        ("Friday-16-02-2018_TrafficForML_CICFlowMeter.csv", "Day_16_02_2018", "Blind_IDS2018_DoS_Hulk_SlowHTTPTest"),
        ("Wednesday-21-02-2018_TrafficForML_CICFlowMeter.csv", "Day_21_02_2018", "Blind_IDS2018_DDoS_HOIC_LOIC_UDP"),
        ("Wednesday-14-02-2018_TrafficForML_CICFlowMeter.csv", "Day_14_02_2018", "Blind_IDS2018_NegativeControl_BruteForce"),
    ]
    for fname, day, exp_cat in ids18_specs:
        p = EXT_BASE / "cse_cic_ids2018" / fname
        if p.exists():
            yield {
                "Dataset_Campaign": "CSE-CIC-IDS2018",
                "Capture_Day": day,
                "File_Name": fname,
                "Exposure_Category": exp_cat,
                "Source_Type": "csv",
                "Path": p,
                "Member": None,
            }


def main():
    manifest, models = load_frozen_suite()
    col_aliases = manifest["cicids2018_column_aliases"]
    req_cols_union = set(
        [
            "Flow Duration", "Total Fwd Packets", "Total Backward Packets",
            "Total Length of Fwd Packets", "Total Length of Bwd Packets",
            "Fwd Header Length", "Bwd Header Length", "Max Packet Length",
            "Min Packet Length", "Packet Length Mean", "Packet Length Std", "Label",
        ]
        + list(col_aliases.values())
    )

    manifest_rows = []
    per_capture_rows = []
    # Aggregate pools for pooled summaries & per-family breakdowns
    # Pool key: (pool_name, model_id, th_mode) -> {tp, tn, fp, fn, y_chunks, p_chunks}
    pool_acc = defaultdict(lambda: {"tp": 0, "tn": 0, "fp": 0, "fn": 0, "y": [], "p": []})
    # Family key: (campaign, family_name, model_id, th_mode) -> attack stats + benign ref per campaign!
    fam_atk_acc = defaultdict(lambda: {"tp": 0, "fn": 0, "p": []})
    ben_ref_acc = defaultdict(lambda: {"tn": 0, "fp": 0, "p": []})

    sources = list(iter_csv_sources())
    print(f"[Exp1 External] Frozen suite loaded ({len(models)} models). Processing {len(sources)} external files in {CHUNK_SIZE:,}-row chunks...", flush=True)

    for src in sources:
        fname = src["File_Name"]
        exp_cat = src["Exposure_Category"]
        camp = src["Dataset_Campaign"]
        day = src["Capture_Day"]

        cache_path = CACHE_DIR / f"{camp}__{day}__{exp_cat}__{fname.replace('/', '_')}.pkl"
        if cache_path.exists():
            cached = joblib.load(cache_path)
            manifest_rows.append(cached["manifest_row"])
            per_capture_rows.extend(cached["per_capture_rows"])
            for k, (tp, tn, fp, fn) in cached["pool_counts"].items():
                pa = pool_acc[k]
                pa["tp"] += tp; pa["tn"] += tn; pa["fp"] += fp; pa["fn"] += fn
            for k, (yv, pv) in cached["pool_res"].items():
                pa = pool_acc[k]
                if len(yv) > 0:
                    pa["y"].append(yv); pa["p"].append(pv)
            for k, (tn, fp) in cached["ben_counts"].items():
                ba = ben_ref_acc[k]
                ba["tn"] += tn; ba["fp"] += fp
            for k, pv in cached["ben_res"].items():
                if len(pv) > 0:
                    ben_ref_acc[k]["p"].append(pv)
            for k, (tp, fn) in cached["fam_counts"].items():
                fa_k = fam_atk_acc[k]
                fa_k["tp"] += tp; fa_k["fn"] += fn
            for k, pv in cached["fam_res"].items():
                if len(pv) > 0:
                    fam_atk_acc[k]["p"].append(pv)
            mr = cached["manifest_row"]
            print(f"  [CACHED | {camp} | {day} | {fname:40s}] valid={mr['Valid_Rows']:,} (ben={mr['Benign_Count']:,}, atk={mr['Attack_Count']:,})", flush=True)
            continue

        t_file = time.time()
        # Compute exact SHA-256 of stream/file
        if src["Source_Type"] == "csv":
            fsha = sha256_file(src["Path"])
            reader = pd.read_csv(
                src["Path"],
                usecols=lambda c: str(c).strip() in req_cols_union,
                chunksize=CHUNK_SIZE,
                low_memory=False,
            )
        else:
            zf = zipfile.ZipFile(src["Path"])
            fsha = sha256_stream(zf, src["Member"])
            stream = zf.open(src["Member"])
            reader = pd.read_csv(
                stream,
                usecols=lambda c: str(c).strip() in req_cols_union,
                chunksize=CHUNK_SIZE,
                low_memory=False,
            )

        raw_total = 0
        valid_total = 0
        invalid_total = 0
        ben_total = 0
        atk_total = 0
        neg_hdr_total = 0
        fam_counts = defaultdict(int)
        dup_chunks = []
        # File-level & file-cache delta accumulators
        file_acc = defaultdict(lambda: {"tp": 0, "tn": 0, "fp": 0, "fn": 0, "y": [], "p": []})
        loc_pool_counts = defaultdict(lambda: [0, 0, 0, 0])
        loc_pool_res = defaultdict(lambda: {"y": [], "p": []})
        loc_ben_counts = defaultdict(lambda: [0, 0])
        loc_ben_res = defaultdict(list)
        loc_fam_counts = defaultdict(lambda: [0, 0])
        loc_fam_res = defaultdict(list)

        for ci, chunk in enumerate(reader):
            raw_total += len(chunk)
            # Count raw negative Fwd Header Length before H2 clipping
            for hc in ["Fwd Header Length", "Fwd Header Len"]:
                if hc in chunk.columns:
                    neg_hdr_total += int((pd.to_numeric(chunk[hc], errors="coerce") < 0).sum())
                    break

            X_h2, y_bin, lbls, inv_n = normalize_chunk_for_h2(chunk, col_aliases)
            invalid_total += inv_n
            if len(X_h2) == 0:
                continue
            valid_total += len(X_h2)
            ben_total += int((y_bin == 0).sum())
            atk_total += int((y_bin == 1).sum())
            for fval, cnt in pd.Series(lbls).value_counts().items():
                fam_counts[str(fval)] += int(cnt)
            # Hash unique H2 rows (memory-safe uint64 numpy chunks)
            h_vals = pd.util.hash_pandas_object(X_h2.round(4), index=False).values.astype(np.uint64)
            dup_chunks.append(h_vals)

            # Evaluate all 12 frozen models (reuse exact deterministic combinations & shared IF raw decision scores)
            chunk_probs = {}
            if_raw_dec = None
            for mid, mobj, th_diag, th_val, _ in models:
                if mid == "G7_RobustnessBlend" and "G1_MixedM3_Stacking" in chunk_probs and "G5_JitterAug_Stacking" in chunk_probs:
                    probs = (0.5 * chunk_probs["G1_MixedM3_Stacking"] + 0.5 * chunk_probs["G5_JitterAug_Stacking"]).astype(np.float32)
                elif mid == "M3_SoftVoting" and all(k in chunk_probs for k in ["M3_RandomForest", "M3_XGBoost", "M3_CatBoost"]):
                    probs = ((chunk_probs["M3_RandomForest"] + chunk_probs["M3_XGBoost"] + chunk_probs["M3_CatBoost"]) / 3.0).astype(np.float32)
                elif mid in ("M3_IsolationForest_Raw", "M3_IsolationForest_Quantile"):
                    if if_raw_dec is None:
                        if_raw_dec = mobj.model.decision_function(X_h2)
                    if mobj.mode == "raw":
                        probs = np.clip(0.5 - if_raw_dec, 0.0, 1.0).astype(np.float32)
                    else:
                        probs = np.clip((-if_raw_dec - mobj.p1) / max(mobj.p99 - mobj.p1, 1e-8), 0.0, 1.0).astype(np.float32)
                else:
                    probs = np.asarray(mobj.predict_proba(X_h2)[:, 1], dtype=np.float32)
                chunk_probs[mid] = probs

                for th_mode, th in [("Diag_0.50", th_diag), ("Val_Selected", th_val)]:
                    preds = (probs >= th).astype(np.int64)
                    tp = int(((preds == 1) & (y_bin == 1)).sum())
                    tn = int(((preds == 0) & (y_bin == 0)).sum())
                    fp = int(((preds == 1) & (y_bin == 0)).sum())
                    fn = int(((preds == 0) & (y_bin == 1)).sum())

                    fa = file_acc[(mid, th_mode)]
                    fa["tp"] += tp; fa["tn"] += tn; fa["fp"] += fp; fa["fn"] += fn
                    if th_mode == "Diag_0.50":
                        cur_n = sum(len(x) for x in fa["y"])
                        if cur_n < 1_500_000:
                            fa["y"].append(y_bin.astype(np.uint8))
                            fa["p"].append(probs)
                        elif len(y_bin) > 0:
                            step = max(1, len(y_bin) // 50_000)
                            fa["y"].append(y_bin[::step].astype(np.uint8))
                            fa["p"].append(probs[::step])

                    # Add to campaign pools
                    pool_names = []
                    if exp_cat == "Previously_Examined_2File":
                        pool_names = ["CICDDoS2019_PrevExamined_2File", "CICDDoS2019_Day03_11_All", "CICDDoS2019_Expanded_All"]
                    elif exp_cat == "Expanded_CICDDoS2019_Day03_11_New":
                        pool_names = ["CICDDoS2019_Day03_11_NewOnly", "CICDDoS2019_Day03_11_All", "CICDDoS2019_Expanded_All"]
                    elif exp_cat == "Expanded_CICDDoS2019_Day01_12_New":
                        pool_names = ["CICDDoS2019_Day01_12_All", "CICDDoS2019_Expanded_All"]
                    elif exp_cat.startswith("Blind_IDS2018_D") and "NegativeControl" not in exp_cat:
                        pool_names = ["CSE_CIC_IDS2018_Blind_DoS_DDoS_Pooled"]
                    elif "NegativeControl" in exp_cat:
                        pool_names = ["CSE_CIC_IDS2018_BruteForce_NegControl"]

                    for pn in pool_names:
                        pk = (pn, mid, th_mode)
                        lp = loc_pool_counts[pk]
                        lp[0] += tp; lp[1] += tn; lp[2] += fp; lp[3] += fn
                        if th_mode == "Diag_0.50" and len(y_bin) > 0:
                            lpr = loc_pool_res[(pn, mid, th_mode)]
                            if sum(len(x) for x in lpr["y"]) < 120_000:
                                step = max(1, len(y_bin) // 25_000)
                                lpr["y"].append(y_bin[::step].astype(np.uint8))
                                lpr["p"].append(probs[::step])

                    # Family & benign breakdown
                    ben_mask = y_bin == 0
                    if ben_mask.any():
                        bk = (camp, mid, th_mode)
                        bc = loc_ben_counts[bk]
                        bc[0] += int((preds[ben_mask] == 0).sum())
                        bc[1] += int((preds[ben_mask] == 1).sum())
                        if th_mode == "Diag_0.50" and sum(len(x) for x in loc_ben_res[bk]) < 60_000:
                            step_b = max(1, int(ben_mask.sum()) // 15_000)
                            loc_ben_res[bk].append(probs[ben_mask][::step_b])

                    for fam in np.unique(lbls):
                        if str(fam).strip().lower() == "benign":
                            continue
                        fmask = lbls == fam
                        fk = (camp, str(fam), mid, th_mode)
                        fc = loc_fam_counts[fk]
                        fc[0] += int((preds[fmask] == 1).sum())
                        fc[1] += int((preds[fmask] == 0).sum())
                        if th_mode == "Diag_0.50" and sum(len(x) for x in loc_fam_res[fk]) < 60_000:
                            step_f = max(1, int(fmask.sum()) // 15_000)
                            loc_fam_res[fk].append(probs[fmask][::step_f])

            if (ci + 1) % 5 == 0:
                print(f"    [{fname}] chunk {ci+1}: {raw_total:,} rows ({time.time()-t_file:.1f}s)", flush=True)

        if src["Source_Type"] == "zip":
            stream.close()
            zf.close()

        n_unique_h2 = int(len(np.unique(np.concatenate(dup_chunks)))) if dup_chunks else 0
        dup_chunks.clear()
        dup_rate = 1.0 - (n_unique_h2 / valid_total) if valid_total > 0 else 0.0
        single_cls = (ben_total == 0) or (atk_total == 0)
        mrow = {
            "Dataset_Campaign": camp,
            "Capture_Day": day,
            "File_Name": fname,
            "Exposure_Category": exp_cat,
            "SHA256": fsha,
            "Raw_Rows": raw_total,
            "Invalid_Or_Header_Rows": invalid_total,
            "Valid_Rows": valid_total,
            "Benign_Count": ben_total,
            "Attack_Count": atk_total,
            "Attack_Prevalence": atk_total / valid_total if valid_total else np.nan,
            "Single_Class_File": single_cls,
            "H2_Duplicate_Rate": dup_rate,
            "Negative_FwdHdr_Rows": neg_hdr_total,
            "Attack_Families": json.dumps(dict(sorted(fam_counts.items()))),
        }
        manifest_rows.append(mrow)
        print(f"  [{camp} | {day} | {fname:45s}] valid={valid_total:,} (ben={ben_total:,}, atk={atk_total:,}, single_cls={single_cls}, dt={time.time()-t_file:.1f}s)", flush=True)

        # Compute file-level ROC-AUC once per model, then store both threshold modes
        file_auc_ap = {}
        file_cap_rows = []
        for mid, _, th_diag, th_val, _ in models:
            fa0 = file_acc[(mid, "Diag_0.50")]
            y_full = np.concatenate(fa0["y"]) if fa0["y"] else np.array([], dtype=np.uint8)
            p_full = np.concatenate(fa0["p"]) if fa0["p"] else np.array([], dtype=np.float32)
            auc_v, ap_v = np.nan, np.nan
            if (y_full == 1).any() and (y_full == 0).any():
                auc_v = float(roc_auc_score(y_full, p_full))
                ap_v = float(average_precision_score(y_full, p_full))
            file_auc_ap[mid] = (auc_v, ap_v)
            fa0["y"].clear(); fa0["p"].clear()

            for th_mode, th in [("Diag_0.50", th_diag), ("Val_Selected", th_val)]:
                fa = file_acc[(mid, th_mode)]
                m = compute_metrics_from_counts(fa["tp"], fa["tn"], fa["fp"], fa["fn"])
                m.update({
                    "Dataset_Campaign": camp,
                    "Capture_Day": day,
                    "File_Name": fname,
                    "Exposure_Category": exp_cat,
                    "Model_ID": mid,
                    "Threshold_Mode": th_mode,
                    "Threshold": th,
                    "ROC_AUC": auc_v,
                    "Average_Precision": ap_v,
                })
                file_cap_rows.append(m)

        # Always-Benign and Always-Attack baselines per capture
        for bname, pred_pos in [("Baseline_Always_Benign", False), ("Baseline_Always_Attack", True)]:
            tp = atk_total if pred_pos else 0
            fn = 0 if pred_pos else atk_total
            fp = ben_total if pred_pos else 0
            tn = 0 if pred_pos else ben_total
            mb = compute_metrics_from_counts(tp, tn, fp, fn)
            mb.update({
                "Dataset_Campaign": camp, "Capture_Day": day, "File_Name": fname,
                "Exposure_Category": exp_cat, "Model_ID": bname, "Threshold_Mode": "Trivial", "Threshold": np.nan,
                "ROC_AUC": 0.5, "Average_Precision": atk_total / valid_total if valid_total else np.nan,
            })
            file_cap_rows.append(mb)

        per_capture_rows.extend(file_cap_rows)

        # Merge local accumulators into global pools & persist per-file cache
        pool_res_out = {}
        for k, (tp, tn, fp, fn) in loc_pool_counts.items():
            pa = pool_acc[k]
            pa["tp"] += tp; pa["tn"] += tn; pa["fp"] += fp; pa["fn"] += fn
        for k, v in loc_pool_res.items():
            yv = np.concatenate(v["y"]) if v["y"] else np.array([], dtype=np.uint8)
            pv = np.concatenate(v["p"]) if v["p"] else np.array([], dtype=np.float32)
            pool_res_out[k] = (yv, pv)
            if len(yv) > 0:
                pool_acc[k]["y"].append(yv); pool_acc[k]["p"].append(pv)

        ben_res_out = {}
        for k, (tn, fp) in loc_ben_counts.items():
            ba = ben_ref_acc[k]
            ba["tn"] += tn; ba["fp"] += fp
        for k, lst in loc_ben_res.items():
            pv = np.concatenate(lst) if lst else np.array([], dtype=np.float32)
            ben_res_out[k] = pv
            if len(pv) > 0:
                ben_ref_acc[k]["p"].append(pv)

        fam_res_out = {}
        for k, (tp, fn) in loc_fam_counts.items():
            fa_k = fam_atk_acc[k]
            fa_k["tp"] += tp; fa_k["fn"] += fn
        for k, lst in loc_fam_res.items():
            pv = np.concatenate(lst) if lst else np.array([], dtype=np.float32)
            fam_res_out[k] = pv
            if len(pv) > 0:
                fam_atk_acc[k]["p"].append(pv)

        joblib.dump({
            "manifest_row": mrow,
            "per_capture_rows": file_cap_rows,
            "pool_counts": {k: tuple(v) for k, v in loc_pool_counts.items()},
            "pool_res": pool_res_out,
            "ben_counts": {k: tuple(v) for k, v in loc_ben_counts.items()},
            "ben_res": ben_res_out,
            "fam_counts": {k: tuple(v) for k, v in loc_fam_counts.items()},
            "fam_res": fam_res_out,
        }, cache_path, compress=3)
        gc.collect()

    df_man = pd.DataFrame(manifest_rows)
    df_man.to_csv(OUT_DIR / "COMPLETE_EXTERNAL_DATASET_MANIFEST.csv", index=False)

    df_cap = pd.DataFrame(per_capture_rows)
    df_cap.to_csv(OUT_DIR / "PER_CAPTURE_RESULTS.csv", index=False)

    # Pooled summaries
    exp_rows = []
    pool_order = [
        "CICDDoS2019_PrevExamined_2File",
        "CICDDoS2019_Day03_11_NewOnly",
        "CICDDoS2019_Day03_11_All",
        "CICDDoS2019_Day01_12_All",
        "CICDDoS2019_Expanded_All",
        "CSE_CIC_IDS2018_Blind_DoS_DDoS_Pooled",
        "CSE_CIC_IDS2018_BruteForce_NegControl",
    ]
    for pn in pool_order:
        # Collect AUC/AP once per model from Diag_0.50 reservoir
        for mid, _, th_diag, th_val, _ in models:
            pa0 = pool_acc[(pn, mid, "Diag_0.50")]
            y_p = np.concatenate(pa0["y"]) if pa0["y"] else np.array([])
            p_p = np.concatenate(pa0["p"]) if pa0["p"] else np.array([])
            auc_v, ap_v = np.nan, np.nan
            if (y_p == 1).any() and (y_p == 0).any():
                auc_v = float(roc_auc_score(y_p, p_p))
                ap_v = float(average_precision_score(y_p, p_p))
            for th_mode, th in [("Diag_0.50", th_diag), ("Val_Selected", th_val)]:
                pa = pool_acc[(pn, mid, th_mode)]
                if (pa["tp"] + pa["tn"] + pa["fp"] + pa["fn"]) == 0:
                    continue
                m = compute_metrics_from_counts(pa["tp"], pa["tn"], pa["fp"], pa["fn"])
                m.update({
                    "Pool_ID": pn,
                    "Model_ID": mid,
                    "Threshold_Mode": th_mode,
                    "Threshold": th,
                    "ROC_AUC": auc_v,
                    "Average_Precision": ap_v,
                })
                exp_rows.append(m)

        # Always-Benign & Always-Attack trivial baselines on each pool
        ref = pool_acc[(pn, models[0][0], "Diag_0.50")]
        pos_tot = ref["tp"] + ref["fn"]
        neg_tot = ref["tn"] + ref["fp"]
        tot = pos_tot + neg_tot
        if tot > 0:
            for bname, pred_pos in [("Baseline_Always_Benign", False), ("Baseline_Always_Attack", True)]:
                m = compute_metrics_from_counts(
                    pos_tot if pred_pos else 0,
                    0 if pred_pos else neg_tot,
                    neg_tot if pred_pos else 0,
                    0 if pred_pos else pos_tot,
                )
                m.update({
                    "Pool_ID": pn, "Model_ID": bname, "Threshold_Mode": "Trivial", "Threshold": np.nan,
                    "ROC_AUC": 0.5, "Average_Precision": pos_tot / tot,
                })
                exp_rows.append(m)

    df_exp = pd.DataFrame(exp_rows)
    df_exp.to_csv(OUT_DIR / "EXPANDED_EXTERNAL_RESULTS.csv", index=False)

    # Per-attack-family metrics (against each campaign's pooled benign reference!)
    fam_rows = []
    fams_unique = sorted({(k[0], k[1]) for k in fam_atk_acc.keys()})
    for camp, fam in fams_unique:
        for mid, _, th_diag, th_val, _ in models:
            ba0 = ben_ref_acc[(camp, mid, "Diag_0.50")]
            fa0 = fam_atk_acc[(camp, fam, mid, "Diag_0.50")]
            p_b = np.concatenate(ba0["p"]) if ba0["p"] else np.array([])
            p_f = np.concatenate(fa0["p"]) if fa0["p"] else np.array([])
            auc_v, ap_v = np.nan, np.nan
            if len(p_b) > 0 and len(p_f) > 0:
                y_pf = np.concatenate([np.zeros(len(p_b)), np.ones(len(p_f))])
                s_pf = np.concatenate([p_b, p_f])
                auc_v = float(roc_auc_score(y_pf, s_pf))
                ap_v = float(average_precision_score(y_pf, s_pf))
            for th_mode, th in [("Diag_0.50", th_diag), ("Val_Selected", th_val)]:
                ba = ben_ref_acc[(camp, mid, th_mode)]
                fa = fam_atk_acc[(camp, fam, mid, th_mode)]
                if (fa["tp"] + fa["fn"]) == 0:
                    continue
                m = compute_metrics_from_counts(fa["tp"], ba["tn"], ba["fp"], fa["fn"])
                m.update({
                    "Dataset_Campaign": camp,
                    "Attack_Family": fam,
                    "Model_ID": mid,
                    "Threshold_Mode": th_mode,
                    "Threshold": th,
                    "ROC_AUC_vs_Campaign_Benign": auc_v,
                    "AP_vs_Campaign_Benign": ap_v,
                    "Attack_Mean_Score": float(np.mean(p_f)) if len(p_f) > 0 else np.nan,
                    "Attack_Median_Score": float(np.median(p_f)) if len(p_f) > 0 else np.nan,
                    "Benign_Median_Score": float(np.median(p_b)) if len(p_b) > 0 else np.nan,
                })
                fam_rows.append(m)
    df_fam = pd.DataFrame(fam_rows)
    df_fam.to_csv(OUT_DIR / "PER_ATTACK_FAMILY_RESULTS.csv", index=False)

    # Save provenance JSON
    prov = {
        "execution_timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "manifest_sha256": sha256_file(OUT_DIR / "FROZEN_MODEL_MANIFEST.json"),
        "protocol_sha256": sha256_file(OUT_DIR / "BLIND_EVALUATION_PROTOCOL.md"),
        "files_evaluated": len(df_man),
        "total_external_flows": int(df_man["Valid_Rows"].sum()),
        "models_evaluated": [m[0] for m in models],
    }
    (OUT_DIR / "PREDICTION_PROVENANCE.json").write_text(json.dumps(prov, indent=2), encoding="utf-8")

    # Generate 7 publication figures
    generate_external_figures(df_exp, df_cap, df_fam, models, pool_acc, fam_atk_acc, ben_ref_acc)

    # Write detailed report
    write_external_report(df_man, df_exp, df_fam)
    print(f"[Exp1 COMPLETE] Total external flows evaluated: {prov['total_external_flows']:,}")


def generate_external_figures(df_exp, df_cap, df_fam, models, pool_acc, fam_atk_acc, ben_ref_acc):
    plt.rcParams.update({"font.family": "serif", "font.size": 8.5, "axes.grid": True, "grid.alpha": 0.25})
    from sklearn.metrics import roc_curve, precision_recall_curve

    # Fig 1: Expanded external evaluation by model (Pools vs Val_Selected recall & ROC-AUC)
    sub = df_exp[(df_exp["Threshold_Mode"] == "Val_Selected") & (df_exp["Pool_ID"].isin([
        "CICDDoS2019_PrevExamined_2File", "CICDDoS2019_Expanded_All", "CSE_CIC_IDS2018_Blind_DoS_DDoS_Pooled"
    ]))]
    if len(sub) > 0:
        piv_r = sub.pivot(index="Model_ID", columns="Pool_ID", values="Attack_Recall") * 100.0
        piv_a = sub.pivot(index="Model_ID", columns="Pool_ID", values="ROC_AUC")
        fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.8))
        piv_r.plot(kind="barh", ax=axes[0], width=0.75)
        axes[0].set_title("(a) External Attack Recall (%) at Validation Threshold")
        axes[0].set_xlabel("Attack Recall (%)")
        piv_a.plot(kind="barh", ax=axes[1], width=0.75, legend=False)
        axes[1].axvline(0.5, color="black", ls="--", lw=1.0, label="Chance (0.50)")
        axes[1].set_title("(b) External ROC-AUC Across Expanded & Unexamined Campaigns")
        axes[1].set_xlabel("ROC-AUC")
        plt.tight_layout()
        save_fig_multi(fig, FIG_DIR / "fig_ext01_expanded_by_model")
        plt.close(fig)

    # Fig 2: Per-capture attack recall for Frozen M3 & G5 & RF & IF_Quantile
    key_m = ["Frozen_M3_Stacking", "G5_JitterAug_Stacking", "M3_RandomForest", "M3_IsolationForest_Raw"]
    sub_c = df_cap[(df_cap["Threshold_Mode"] == "Val_Selected") & (df_cap["Model_ID"].isin(key_m))].copy()
    sub_c["ShortCap"] = (
        sub_c["Dataset_Campaign"].str.replace("CSE-CIC-", "")
        + " (" + sub_c["Capture_Day"] + "): "
        + sub_c["File_Name"].str.replace("_TrafficForML_CICFlowMeter.csv", "").str.replace(".csv", "")
    )
    piv_c = sub_c.pivot(index="ShortCap", columns="Model_ID", values="Attack_Recall") * 100.0
    fig, ax = plt.subplots(figsize=(11.5, max(5.0, 0.34 * len(piv_c))))
    piv_c.plot(kind="barh", ax=ax, width=0.8)
    ax.set_xlabel("Attack Recall (%) at Frozen Threshold")
    ax.set_title("Per-Capture External Attack Recall Across CIC-DDoS2019 (01-12, 03-11) & CSE-CIC-IDS2018")
    plt.tight_layout()
    save_fig_multi(fig, FIG_DIR / "fig_ext02_per_capture_recall")
    plt.close(fig)

    # Fig 3: Per-attack-family detection heatmap
    sfam = df_fam[(df_fam["Threshold_Mode"] == "Val_Selected") & (~df_fam["Model_ID"].str.contains("Baseline"))].copy()
    sfam["FamLbl"] = sfam["Dataset_Campaign"].str.replace("CSE-CIC-", "") + " | " + sfam["Attack_Family"]
    piv_hm = sfam.pivot(index="FamLbl", columns="Model_ID", values="Attack_Recall") * 100.0
    fig, ax = plt.subplots(figsize=(12.5, max(5.5, 0.36 * len(piv_hm))))
    im = ax.imshow(piv_hm.values, aspect="auto", cmap="YlGnBu", vmin=0, vmax=100)
    ax.set_yticks(range(len(piv_hm.index)))
    ax.set_yticklabels(piv_hm.index)
    ax.set_xticks(range(len(piv_hm.columns)))
    ax.set_xticklabels(piv_hm.columns, rotation=35, ha="right")
    for i in range(len(piv_hm.index)):
        for j in range(len(piv_hm.columns)):
            v = piv_hm.values[i, j]
            if not np.isnan(v):
                ax.text(j, i, f"{v:.1f}", ha="center", va="center", color="white" if v > 55 else "black", fontsize=7.0)
    plt.colorbar(im, ax=ax, label="Recall (%)")
    ax.set_title("Per-Attack-Family Recall (%) Heatmap Across Models (Validation-Selected Thresholds)")
    plt.tight_layout()
    save_fig_multi(fig, FIG_DIR / "fig_ext03_attack_family_heatmap")
    plt.close(fig)

    # Fig 4: ROC and PR curves across expanded pools for Frozen M3 vs G5 vs RF vs IF_Raw
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.8))
    for pn, ls in [("CICDDoS2019_Expanded_All", "-"), ("CSE_CIC_IDS2018_Blind_DoS_DDoS_Pooled", "--")]:
        for mid, col in [("Frozen_M3_Stacking", "#1f77b4"), ("G5_JitterAug_Stacking", "#2ca02c"), ("M3_RandomForest", "#ff7f0e"), ("M3_IsolationForest_Raw", "#d62728")]:
            pa0 = pool_acc[(pn, mid, "Diag_0.50")]
            if not pa0["y"]:
                continue
            yy = np.concatenate(pa0["y"])
            pp = np.concatenate(pa0["p"])
            if (yy == 1).any() and (yy == 0).any():
                fpr, tpr, _ = roc_curve(yy, pp)
                pr, rc, _ = precision_recall_curve(yy, pp)
                short_p = "DDoS19-All" if "DDoS" in pn else "IDS18-DoS/DDoS"
                axes[0].plot(fpr, tpr, ls=ls, color=col, lw=1.4, label=f"{short_p} {mid.replace('M3_', '').replace('_Stacking', '')} ({roc_auc_score(yy, pp):.3f})")
                axes[1].plot(rc, pr, ls=ls, color=col, lw=1.4, label=f"{short_p} {mid.replace('M3_', '').replace('_Stacking', '')}")
    axes[0].plot([0, 1], [0, 1], "k:", lw=1)
    axes[0].set_xlabel("False Positive Rate"); axes[0].set_ylabel("True Positive Rate"); axes[0].set_title("(a) ROC Curves")
    axes[0].legend(fontsize=7.2, loc="lower right")
    axes[1].set_xlabel("Recall"); axes[1].set_ylabel("Precision"); axes[1].set_title("(b) Precision-Recall Curves")
    axes[1].legend(fontsize=7.2, loc="lower left")
    plt.tight_layout()
    save_fig_multi(fig, FIG_DIR / "fig_ext04_roc_pr_curves")
    plt.close(fig)

    # Fig 5: External score distributions (Frozen M3)
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.4))
    for ax, camp, title in [
        (axes[0], "CIC-DDoS2019", "(a) Frozen M3 Score Distribution — CIC-DDoS2019"),
        (axes[1], "CSE-CIC-IDS2018", "(b) Frozen M3 Score Distribution — CSE-CIC-IDS2018"),
    ]:
        pb = np.concatenate(ben_ref_acc[(camp, "Frozen_M3_Stacking", "Diag_0.50")]["p"]) if ben_ref_acc[(camp, "Frozen_M3_Stacking", "Diag_0.50")]["p"] else np.array([])
        if len(pb):
            ax.hist(pb, bins=40, density=True, alpha=0.55, label="Benign", color="#1f77b4")
        fams = [k[1] for k in fam_atk_acc if k[0] == camp and k[2] == "Frozen_M3_Stacking" and k[3] == "Diag_0.50"]
        atk_ps = [np.concatenate(fam_atk_acc[(camp, fm, "Frozen_M3_Stacking", "Diag_0.50")]["p"]) for fm in fams if fam_atk_acc[(camp, fm, "Frozen_M3_Stacking", "Diag_0.50")]["p"]]
        if atk_ps:
            pa = np.concatenate(atk_ps)
            ax.hist(pa, bins=40, density=True, alpha=0.5, label="All Attacks", color="#d62728")
        ax.axvline(0.50, color="gray", ls="--", label="tau=0.50")
        ax.axvline(0.80, color="black", ls="-", label="tau*=0.80")
        ax.set_xlabel("Predicted Attack Score p"); ax.set_ylabel("Density"); ax.set_title(title)
        ax.legend(fontsize=7.5)
    plt.tight_layout()
    save_fig_multi(fig, FIG_DIR / "fig_ext05_score_distributions")
    plt.close(fig)

    # Fig 6: FPR vs Recall trade-off across models
    sub_fp = df_exp[df_exp["Pool_ID"].isin(["CICDDoS2019_Expanded_All", "CSE_CIC_IDS2018_Blind_DoS_DDoS_Pooled"]) & (~df_exp["Model_ID"].str.contains("Baseline"))]
    fig, ax = plt.subplots(figsize=(8.5, 4.8))
    for pn, mk in [("CICDDoS2019_Expanded_All", "o"), ("CSE_CIC_IDS2018_Blind_DoS_DDoS_Pooled", "^")]:
        sp = sub_fp[(sub_fp["Pool_ID"] == pn) & (sub_fp["Threshold_Mode"] == "Val_Selected")]
        ax.scatter(sp["FPR"] * 100.0, sp["Attack_Recall"] * 100.0, marker=mk, s=75, label=pn)
        for _, r in sp.iterrows():
            ax.annotate(r["Model_ID"].replace("M3_", "").replace("_Stacking", ""), (r["FPR"] * 100.0, r["Attack_Recall"] * 100.0), fontsize=7.0, xytext=(3, 3), textcoords="offset points")
    ax.axvline(5.0, color="red", ls=":", label="5% FPR Ops Limit")
    ax.set_xlabel("False Positive Rate (%)"); ax.set_ylabel("Attack Recall (%)")
    ax.set_title("External False-Positive vs. Recall Trade-Off Across Frozen Models")
    ax.legend(fontsize=7.5)
    plt.tight_layout()
    save_fig_multi(fig, FIG_DIR / "fig_ext06_fpr_vs_recall")
    plt.close(fig)

    # Fig 7: Original 2-file vs Expanded CIC-DDoS2019 vs Blind CSE-CIC-IDS2018 comparison
    comp_pools = ["CICDDoS2019_PrevExamined_2File", "CICDDoS2019_Day03_11_NewOnly", "CICDDoS2019_Day01_12_All", "CSE_CIC_IDS2018_Blind_DoS_DDoS_Pooled"]
    sub7 = df_exp[(df_exp["Pool_ID"].isin(comp_pools)) & (df_exp["Model_ID"] == "Frozen_M3_Stacking") & (df_exp["Threshold_Mode"] == "Val_Selected")]
    fig, ax = plt.subplots(figsize=(9.5, 4.4))
    sub7 = sub7.set_index("Pool_ID").loc[[p for p in comp_pools if p in sub7["Pool_ID"].values]]
    x = np.arange(len(sub7))
    w = 0.25
    ax.bar(x - w, sub7["Attack_Recall"] * 100.0, w, label="Attack Recall (%)")
    ax.bar(x, sub7["Balanced_Accuracy"] * 100.0, w, label="Balanced Accuracy (%)")
    ax.bar(x + w, sub7["ROC_AUC"] * 100.0, w, label="ROC-AUC (x100)")
    ax.set_xticks(x); ax.set_xticklabels(["Prev 2-File\n(Portmap+UDPLag)", "Day 03-11\n(New Files)", "Day 01-12\n(All Files)", "CSE-CIC-IDS2018\n(Blind DoS/DDoS)"], fontsize=8)
    ax.set_ylabel("Percentage / Score x100"); ax.set_title("Frozen M3 Stacking (tau*=0.80): Original 2-File vs. Expanded CIC-DDoS2019 & Blind IDS2018")
    ax.legend()
    plt.tight_layout()
    save_fig_multi(fig, FIG_DIR / "fig_ext07_orig_vs_expanded_vs_blind")
    plt.close(fig)


def write_external_report(df_man, df_exp, df_fam):
    m3_sub = df_exp[(df_exp["Model_ID"] == "Frozen_M3_Stacking") & (df_exp["Threshold_Mode"] == "Val_Selected")]
    lines = [
        "# Correction 1: Expanded External & Pre-Frozen Blind Campaign Evaluation Report",
        "",
        f"**Total External Flows Evaluated:** {int(df_man['Valid_Rows'].sum()):,} across {len(df_man)} files.",
        "",
        "## 1. Exposure Separation Summary",
        "- **Previously Examined (Not Blind):** CIC-DDoS2019 `Portmap.csv` + `UDPLag.csv` (916,859 valid flows).",
        "- **Expanded CIC-DDoS2019:** Day `03-11` new files + Day `01-12` full archive files (streamed cleanly via chunked ZIP reader).",
        "- **Pre-Frozen Blind Campaign:** CSE-CIC-IDS2018 AWS Open Data (`Thursday-15-02-2018`, `Friday-16-02-2018`, `Wednesday-21-02-2018` DoS/DDoS + Benign captures; plus `Wednesday-14-02-2018` BruteForce negative control kept separate).",
        "",
        "## 2. Frozen M3 Stacking (`tau* = 0.80`) Across Pooled Targets",
        m3_sub[["Pool_ID", "Total_Flows", "Benign_Support", "Attack_Support", "Attack_Recall", "Attack_Precision", "Attack_F1", "Balanced_Accuracy", "FPR", "ROC_AUC", "Average_Precision"]].to_markdown(index=False),
        "",
        "## 3. All Frozen Models on Expanded & Blind Pools (Val_Selected Thresholds)",
        df_exp[(df_exp["Threshold_Mode"].isin(["Val_Selected", "Trivial"])) & (df_exp["Pool_ID"].isin(["CICDDoS2019_Expanded_All", "CSE_CIC_IDS2018_Blind_DoS_DDoS_Pooled"]))][
            ["Pool_ID", "Model_ID", "Threshold", "Attack_Recall", "Attack_Precision", "Attack_F1", "Balanced_Accuracy", "FPR", "ROC_AUC"]
        ].to_markdown(index=False),
    ]
    (OUT_DIR / "EXTERNAL_GENERALISATION_REPORT.md").write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    main()
