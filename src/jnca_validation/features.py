"""
Canonical feature harmonization extractors for BCCC-cPacket-Cloud-DDoS-2024,
CICIDS2017, and CIC-DDoS2019, plus controlled ablation variants A0-A6.
"""

import numpy as np
import pandas as pd

BCCC_REQUIRED_COLS = [
    "duration",
    "fwd_packets_count",
    "bwd_packets_count",
    "packets_count",
    "fwd_total_payload_bytes",
    "bwd_total_payload_bytes",
    "total_payload_bytes",
    "payload_bytes_max",
    "payload_bytes_min",
    "payload_bytes_mean",
    "payload_bytes_std",
    "fwd_total_header_bytes",
    "bwd_total_header_bytes",
]

CIC_REQUIRED_COLS = [
    "Flow Duration",
    "Total Fwd Packets",
    "Total Backward Packets",
    "Total Length of Fwd Packets",
    "Total Length of Bwd Packets",
    "Fwd Header Length",
    "Bwd Header Length",
    "Max Packet Length",
    "Min Packet Length",
    "Packet Length Mean",
    "Packet Length Std",
]


def _parse_raw_primitives(df, schema="bccc", convert_cic_duration=True):
    """Parse raw flow primitives uniformly across BCCC and CICFlowMeter schemas."""
    if schema == "bccc":
        dur = pd.to_numeric(df["duration"], errors="coerce").fillna(0.0).clip(lower=0.0)
        fwd_p = pd.to_numeric(df["fwd_packets_count"], errors="coerce").fillna(0.0).clip(lower=0.0)
        bwd_p = pd.to_numeric(df["bwd_packets_count"], errors="coerce").fillna(0.0).clip(lower=0.0)
        fwd_b = pd.to_numeric(df["fwd_total_payload_bytes"], errors="coerce").fillna(0.0).clip(lower=0.0)
        bwd_b = pd.to_numeric(df["bwd_total_payload_bytes"], errors="coerce").fillna(0.0).clip(lower=0.0)
        fwd_h = pd.to_numeric(df["fwd_total_header_bytes"], errors="coerce").fillna(0.0).clip(lower=0.0)
        bwd_h = pd.to_numeric(df["bwd_total_header_bytes"], errors="coerce").fillna(0.0).clip(lower=0.0)
        p_max = pd.to_numeric(df["payload_bytes_max"], errors="coerce").fillna(0.0).clip(lower=0.0, upper=65535.0)
        p_min = pd.to_numeric(df["payload_bytes_min"], errors="coerce").fillna(0.0).clip(lower=0.0, upper=65535.0)
        p_mean = pd.to_numeric(df["payload_bytes_mean"], errors="coerce").fillna(0.0).clip(lower=0.0, upper=65535.0)
        p_std = pd.to_numeric(df["payload_bytes_std"], errors="coerce").fillna(0.0).clip(lower=0.0, upper=65535.0)
    elif schema in ("cicids2017", "cicddos2019", "cic"):
        raw_dur = pd.to_numeric(df["Flow Duration"], errors="coerce").fillna(0.0).clip(lower=0.0)
        dur = (raw_dur / 1e6) if convert_cic_duration else raw_dur
        fwd_p = pd.to_numeric(df["Total Fwd Packets"], errors="coerce").fillna(0.0).clip(lower=0.0)
        bwd_p = pd.to_numeric(df["Total Backward Packets"], errors="coerce").fillna(0.0).clip(lower=0.0)
        fwd_b = pd.to_numeric(df["Total Length of Fwd Packets"], errors="coerce").fillna(0.0).clip(lower=0.0)
        bwd_b = pd.to_numeric(df["Total Length of Bwd Packets"], errors="coerce").fillna(0.0).clip(lower=0.0)
        # Note: CIC-DDoS2019 contains int32 negative overflows in Fwd Header Length; clip(0) prevents negative header ratios
        fwd_h = pd.to_numeric(df["Fwd Header Length"], errors="coerce").fillna(0.0).clip(lower=0.0)
        bwd_h = pd.to_numeric(df["Bwd Header Length"], errors="coerce").fillna(0.0).clip(lower=0.0)
        p_max = pd.to_numeric(df["Max Packet Length"], errors="coerce").fillna(0.0).clip(lower=0.0, upper=65535.0)
        p_min = pd.to_numeric(df["Min Packet Length"], errors="coerce").fillna(0.0).clip(lower=0.0, upper=65535.0)
        p_mean = pd.to_numeric(df["Packet Length Mean"], errors="coerce").fillna(0.0).clip(lower=0.0, upper=65535.0)
        p_std = pd.to_numeric(df["Packet Length Std"], errors="coerce").fillna(0.0).clip(lower=0.0, upper=65535.0)
    else:
        raise ValueError(f"Unknown schema: {schema}")

    tot_p = (fwd_p + bwd_p).clip(lower=1.0)
    tot_b = (fwd_b + bwd_b).clip(lower=0.0)
    return {
        "dur": dur,
        "fwd_p": fwd_p,
        "bwd_p": bwd_p,
        "tot_p": tot_p,
        "fwd_b": fwd_b,
        "bwd_b": bwd_b,
        "tot_b": tot_b,
        "fwd_h": fwd_h,
        "bwd_h": bwd_h,
        "p_max": p_max,
        "p_min": p_min,
        "p_mean": p_mean,
        "p_std": p_std,
    }


def extract_harmonized_features(df, schema="bccc", mode="H2"):
    """
    Extract exact historical H0 (24), H1 (24), or H2 (28) features.
    Matches src/paper_final/execute_final_pipeline.py bit-for-bit.
    """
    p = _parse_raw_primitives(df, schema=schema, convert_cic_duration=True)
    dur_s = p["dur"].clip(lower=1e-6 if mode == "H0" else 1e-4)

    f = pd.DataFrame(index=df.index)
    f["duration_sec"] = p["dur"]
    f["tot_packets"] = p["tot_p"]
    f["fwd_packets"] = p["fwd_p"]
    f["bwd_packets"] = p["bwd_p"]
    f["tot_bytes"] = p["tot_b"]
    f["fwd_bytes"] = p["fwd_b"]
    f["bwd_bytes"] = p["bwd_b"]

    if mode == "H0":
        f["packets_per_sec"] = (p["tot_p"] / dur_s).clip(0, 1e7)
        f["bytes_per_sec"] = (p["tot_b"] / dur_s).clip(0, 1e9)
        f["fwd_packets_per_sec"] = (p["fwd_p"] / dur_s).clip(0, 1e7)
        f["bwd_packets_per_sec"] = (p["bwd_p"] / dur_s).clip(0, 1e7)
        f["fwd_bwd_packet_ratio"] = ((p["fwd_p"] + 1.0) / (p["bwd_p"] + 1.0)).clip(0, 1e4)
        f["fwd_bwd_byte_ratio"] = ((p["fwd_b"] + 1.0) / (p["bwd_b"] + 1.0)).clip(0, 1e6)
    else:
        f["packets_per_sec"] = np.log1p((p["tot_p"] / dur_s).clip(0, 1e7))
        f["bytes_per_sec"] = np.log1p((p["tot_b"] / dur_s).clip(0, 1e9))
        f["fwd_packets_per_sec"] = np.log1p((p["fwd_p"] / dur_s).clip(0, 1e7))
        f["bwd_packets_per_sec"] = np.log1p((p["bwd_p"] / dur_s).clip(0, 1e7))
        f["fwd_bwd_packet_ratio"] = np.log1p(((p["fwd_p"] + 1.0) / (p["bwd_p"] + 1.0)).clip(0, 1e4))
        f["fwd_bwd_byte_ratio"] = np.log1p(((p["fwd_b"] + 1.0) / (p["bwd_b"] + 1.0)).clip(0, 1e6))

    f["avg_packet_size"] = (p["tot_b"] / p["tot_p"]).clip(0, 65535)
    f["fwd_avg_packet_size"] = (p["fwd_b"] / p["fwd_p"].clip(lower=1.0)).clip(0, 65535)
    f["bwd_avg_packet_size"] = (p["bwd_b"] / p["bwd_p"].clip(lower=1.0)).clip(0, 65535)
    f["fwd_packet_share"] = (p["fwd_p"] / p["tot_p"]).clip(0, 1)
    f["fwd_byte_share"] = (p["fwd_b"] / (p["tot_b"] + 1e-6)).clip(0, 1)

    f["fwd_hdr_per_pkt"] = (p["fwd_h"] / p["fwd_p"].clip(lower=1.0)).clip(0, 1000)
    f["bwd_hdr_per_pkt"] = (p["bwd_h"] / p["bwd_p"].clip(lower=1.0)).clip(0, 1000)

    f["packet_length_max"] = p["p_max"]
    f["packet_length_min"] = p["p_min"]
    f["packet_length_mean"] = p["p_mean"]
    f["packet_length_std"] = p["p_std"]

    if mode == "H2":
        f["abs_payload_asym"] = (
            np.abs(f["bwd_avg_packet_size"] - f["fwd_avg_packet_size"])
            / (f["bwd_avg_packet_size"] + f["fwd_avg_packet_size"] + 1e-6)
        ).clip(0, 1)
        f["fwd_header_ratio"] = (p["fwd_h"] / (p["fwd_h"] + p["bwd_h"] * 0.0 + p["fwd_b"] + 1e-6)).clip(0, 1)
        f["bwd_packet_share"] = (p["bwd_p"] / p["tot_p"]).clip(0, 1)
        f["packet_length_cv"] = (p["p_std"] / (p["p_mean"] + 1e-6)).clip(0, 100)

    return f


def extract_ablation_features(df, schema="bccc", ablation_id="A0"):
    """
    Controlled one-factor feature ablation extractor (Experiment 5):
      A0: Raw-compatible features WITHOUT unit corrections (CIC duration kept in us, clip=1e-6, raw rates/ratios)
      A1: Unit-corrected compatible features (duration in sec, dur_clip=1e-4, raw rates/ratios)
      A2: A1 + controlled rate log1p transformations (4 rate columns logged)
      A3: A2 + log1p transformations on ratios & heavy-tailed counters
      A4: A3 + behavioral invariants (abs_payload_asym, fwd_header_ratio, bwd_packet_share, packet_length_cv)
      A5: A4 without header-derived features (removes fwd_hdr_per_pkt, bwd_hdr_per_pkt, fwd_header_ratio)
      A6: A4 with only directly equivalent physical features (no engineered ratios/shares/rates)
    """
    convert_dur = ablation_id != "A0"
    p = _parse_raw_primitives(df, schema=schema, convert_cic_duration=convert_dur)
    dur_clip = 1e-6 if ablation_id == "A0" else 1e-4
    dur_s = p["dur"].clip(lower=dur_clip)

    f = pd.DataFrame(index=df.index)
    if ablation_id in ("A0", "A1", "A2"):
        f["duration_sec"] = p["dur"]
        f["tot_packets"] = p["tot_p"]
        f["fwd_packets"] = p["fwd_p"]
        f["bwd_packets"] = p["bwd_p"]
        f["tot_bytes"] = p["tot_b"]
        f["fwd_bytes"] = p["fwd_b"]
        f["bwd_bytes"] = p["bwd_b"]
    else:
        # A3, A4, A5, A6 apply log1p stabilization to skewed raw volume/duration counters
        f["duration_sec"] = np.log1p(p["dur"]) if ablation_id != "A6" else np.log1p(p["dur"])
        f["tot_packets"] = np.log1p(p["tot_p"])
        f["fwd_packets"] = np.log1p(p["fwd_p"])
        f["bwd_packets"] = np.log1p(p["bwd_p"])
        f["tot_bytes"] = np.log1p(p["tot_b"])
        f["fwd_bytes"] = np.log1p(p["fwd_b"])
        f["bwd_bytes"] = np.log1p(p["bwd_b"])

    if ablation_id != "A6":
        raw_pps = (p["tot_p"] / dur_s).clip(0, 1e7)
        raw_bps = (p["tot_b"] / dur_s).clip(0, 1e9)
        raw_fpps = (p["fwd_p"] / dur_s).clip(0, 1e7)
        raw_bpps = (p["bwd_p"] / dur_s).clip(0, 1e7)

        if ablation_id in ("A0", "A1"):
            f["packets_per_sec"] = raw_pps
            f["bytes_per_sec"] = raw_bps
            f["fwd_packets_per_sec"] = raw_fpps
            f["bwd_packets_per_sec"] = raw_bpps
        else:
            f["packets_per_sec"] = np.log1p(raw_pps)
            f["bytes_per_sec"] = np.log1p(raw_bps)
            f["fwd_packets_per_sec"] = np.log1p(raw_fpps)
            f["bwd_packets_per_sec"] = np.log1p(raw_bpps)

        raw_pr = ((p["fwd_p"] + 1.0) / (p["bwd_p"] + 1.0)).clip(0, 1e4)
        raw_br = ((p["fwd_b"] + 1.0) / (p["bwd_b"] + 1.0)).clip(0, 1e6)
        if ablation_id in ("A0", "A1", "A2"):
            f["fwd_bwd_packet_ratio"] = raw_pr
            f["fwd_bwd_byte_ratio"] = raw_br
        else:
            f["fwd_bwd_packet_ratio"] = np.log1p(raw_pr)
            f["fwd_bwd_byte_ratio"] = np.log1p(raw_br)

        f["avg_packet_size"] = (p["tot_b"] / p["tot_p"]).clip(0, 65535)
        f["fwd_avg_packet_size"] = (p["fwd_b"] / p["fwd_p"].clip(lower=1.0)).clip(0, 65535)
        f["bwd_avg_packet_size"] = (p["bwd_b"] / p["bwd_p"].clip(lower=1.0)).clip(0, 65535)
        f["fwd_packet_share"] = (p["fwd_p"] / p["tot_p"]).clip(0, 1)
        f["fwd_byte_share"] = (p["fwd_b"] / (p["tot_b"] + 1e-6)).clip(0, 1)

        if ablation_id != "A5":
            f["fwd_hdr_per_pkt"] = (p["fwd_h"] / p["fwd_p"].clip(lower=1.0)).clip(0, 1000)
            f["bwd_hdr_per_pkt"] = (p["bwd_h"] / p["bwd_p"].clip(lower=1.0)).clip(0, 1000)

    f["packet_length_max"] = p["p_max"]
    f["packet_length_min"] = p["p_min"]
    f["packet_length_mean"] = p["p_mean"]
    f["packet_length_std"] = p["p_std"]

    if ablation_id in ("A4", "A5"):
        avg_fwd = (p["fwd_b"] / p["fwd_p"].clip(lower=1.0)).clip(0, 65535)
        avg_bwd = (p["bwd_b"] / p["bwd_p"].clip(lower=1.0)).clip(0, 65535)
        f["abs_payload_asym"] = (np.abs(avg_bwd - avg_fwd) / (avg_bwd + avg_fwd + 1e-6)).clip(0, 1)
        if ablation_id == "A4":
            f["fwd_header_ratio"] = (p["fwd_h"] / (p["fwd_h"] + p["fwd_b"] + 1e-6)).clip(0, 1)
        f["bwd_packet_share"] = (p["bwd_p"] / p["tot_p"]).clip(0, 1)
        f["packet_length_cv"] = (p["p_std"] / (p["p_mean"] + 1e-6)).clip(0, 100)

    return f
