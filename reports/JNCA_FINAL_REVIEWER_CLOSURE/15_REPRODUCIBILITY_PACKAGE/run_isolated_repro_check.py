"""Isolated clean-workspace verification check against frozen M3 checkpoint and H2 feature extractor."""
import json, os, tempfile
from pathlib import Path
import joblib, numpy as np, pandas as pd
from src.jnca_validation.features import extract_harmonized_features
from src.jnca_revision.utils import compute_all_binary_metrics, file_sha256, register_jnca_wrappers

def main():
    repo = Path(os.getcwd()).resolve()
    register_jnca_wrappers()
    with tempfile.TemporaryDirectory() as tmpd:
        os.chdir(tmpd)
        try:
            cfg_p = repo / "reports/JNCA_FINAL_VALIDATION/manifests/02_FINAL_MODEL_CONFIG.json"
            cfg = json.loads(cfg_p.read_text(encoding="utf-8"))
            ckpt_p = repo / cfg["checkpoint_path"]
            assert file_sha256(str(ckpt_p)) == cfg["checkpoint_sha256"], "Checkpoint SHA-256 mismatch!"
            m3 = joblib.load(str(ckpt_p))
            m3.base_clfs[0].n_jobs = 1
            m3.base_clfs[1].n_jobs = 1
            # Verify against saved CICIDS Friday raw test manifest slice in isolated CWD
            sp = np.load(str(repo / "reports/JNCA_FINAL_VALIDATION/manifests/clean_split_indices.npz"))
            df_cf = pd.read_csv(repo / "data/cicids2017/MachineLearningCVE/Friday-WorkingHours-Afternoon-DDos.pcap_ISCX.csv", skipinitialspace=True)
            df_cf.columns = df_cf.columns.str.strip()
            Xc_te = extract_harmonized_features(df_cf.iloc[sp["c_orig_te"]], schema="cicids2017", mode="H2").astype(np.float32)
            yc_te = np.where(df_cf.iloc[sp["c_orig_te"]]["Label"].str.strip().str.upper() == "BENIGN", 0, 1)
            probs = m3.predict_proba(Xc_te)[:, 1]
            m80 = compute_all_binary_metrics(yc_te, (probs >= 0.80).astype(int), probs)
            assert abs(m80["attack_f1"] - 0.99921834) < 1e-5, f"Unexpected CICIDS Fri F1: {m80['attack_f1']}"
            res = {"isolated_cwd": tmpd, "sha256_verified": True, "cicids_fri_f1_0.80": m80["attack_f1"], "status": "CLEAN_WORKSPACE_SELF_REPRO_PASS"}
            print(json.dumps(res, indent=2))
        finally:
            os.chdir(repo)

if __name__ == "__main__":
    main()
