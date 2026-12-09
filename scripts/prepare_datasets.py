"""
Environment-independent dataset verification and path-resolution helper for the JNCA DDoS study.
Reads configs/datasets/datasets.yaml and data/dataset_manifest.json without hardcoding local paths.

Usage:
  python scripts/prepare_datasets.py --print-config
  python scripts/prepare_datasets.py --check
  python scripts/prepare_datasets.py --check --verify-hashes
"""

import argparse
import hashlib
import json
import os
from pathlib import Path


DEFAULT_PATHS = {
    "BCCC_MERGED_CSV": "merged_CSVs.csv",
    "CICIDS2017_DATA_DIR": "data/cicids2017/MachineLearningCVE",
    "CICIDS2017_GENERATED_ZIP": "GeneratedLabelledFlows.zip",
    "CICDDOS2019_DATA_DIR": "data/cicddos2019",
}


def resolve_path(env_key, default_rel, cli_override=None):
    val = cli_override or os.environ.get(env_key) or default_rel
    return Path(val)


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def load_manifest(manifest_path="data/dataset_manifest.json"):
    with open(manifest_path, "r", encoding="utf-8") as f:
        return json.load(f)


def check_datasets(manifest, bccc_path=None, cicids_dir=None, cicddos19_dir=None, verify_hashes=False):
    bccc_csv = resolve_path("BCCC_MERGED_CSV", DEFAULT_PATHS["BCCC_MERGED_CSV"], bccc_path)
    cic_dir = resolve_path("CICIDS2017_DATA_DIR", DEFAULT_PATHS["CICIDS2017_DATA_DIR"], cicids_dir)
    d19_dir = resolve_path("CICDDOS2019_DATA_DIR", DEFAULT_PATHS["CICDDOS2019_DATA_DIR"], cicddos19_dir)

    results = []
    for entry in manifest["files"]:
        ds = entry["dataset"]
        rel = entry["file"]
        fname = Path(rel).name
        if ds == "BCCC-cPacket-Cloud-DDoS-2024":
            p = bccc_csv if bccc_csv.suffix == ".csv" else bccc_csv / fname
        elif ds == "CICIDS2017":
            p = cic_dir / fname
        else:
            p = d19_dir / fname

        exists = p.exists() and p.is_file()
        size_ok = exists and (p.stat().st_size == entry["size_bytes"])
        hash_ok = None
        if exists and verify_hashes:
            hash_ok = sha256_file(p) == entry["sha256"]
        results.append({
            "dataset": ds,
            "file": fname,
            "resolved_path": str(p),
            "present": exists,
            "size_ok": size_ok,
            "hash_ok": hash_ok,
        })
    return results


def main():
    parser = argparse.ArgumentParser(description="Verify external DDoS dataset staging for JNCA reproduction.")
    parser.add_argument("--manifest", default="data/dataset_manifest.json")
    parser.add_argument("--bccc", default=None, help="Override BCCC merged_CSVs.csv path")
    parser.add_argument("--cicids", default=None, help="Override CICIDS2017 MachineLearningCVE directory")
    parser.add_argument("--cicddos2019", default=None, help="Override CIC-DDoS2019 directory")
    parser.add_argument("--verify-hashes", action="store_true", help="Compute full SHA-256 checksums")
    parser.add_argument("--print-config", action="store_true", help="Print expected dataset manifest summary")
    parser.add_argument("--check", action="store_true", help="Check whether local files match manifest")
    args = parser.parse_args()

    manifest = load_manifest(args.manifest)
    if args.print_config or not args.check:
        print(f"Manifest: {manifest['manifest_version']} ({len(manifest['files'])} files)")
        totals = {}
        for e in manifest["files"]:
            ds = e["dataset"]
            totals[ds] = totals.get(ds, 0) + e["valid_rows"]
            print(f"  - [{ds}] {Path(e['file']).name}: {e['valid_rows']:,} valid rows ({e['size_bytes']:,} B)")
        print("Dataset totals:")
        for ds, tot in totals.items():
            print(f"  * {ds}: {tot:,} valid rows")

    if args.check:
        res = check_datasets(
            manifest,
            bccc_path=args.bccc,
            cicids_dir=args.cicids,
            cicddos19_dir=args.cicddos2019,
            verify_hashes=args.verify_hashes,
        )
        missing = [r for r in res if not r["present"]]
        for r in res:
            st = "OK" if (r["present"] and r["size_ok"] and (r["hash_ok"] is not False)) else "MISSING/MISMATCH"
            print(f"  [{st}] {r['file']} -> {r['resolved_path']}")
        print(f"Summary: {len(res) - len(missing)}/{len(res)} files found locally.")


if __name__ == "__main__":
    main()
