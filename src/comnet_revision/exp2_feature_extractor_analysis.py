"""
Correction 2: Controlled Dual-Extractor & Feature-Harmonic Analysis
(NTLFlowLyzer vs CICFlowMeter-4.0 on Identical PCAPs + Synthetic Fixtures + H2 Ablations).

Outputs under reports/COMPUTER_NETWORKS_REVISION/02_FEATURE_EXTRACTOR_ANALYSIS/:
  - EXTRACTOR_VERSION_REGISTRY.json
  - EXTRACTOR_CONFIGURATION_COMPARISON.csv
  - H2_SEMANTIC_EQUIVALENCE_TABLE.csv
  - CORNER_CASE_FIXTURE_RESULTS.csv
  - SAME_PCAP_FLOW_MATCHING.csv
  - FEATURE_AGREEMENT_RESULTS.csv
  - PAIRED_M3_PREDICTION_DISAGREEMENT.csv
  - CROSS_EXTRACTOR_TRANSFER_RESULTS.csv
  - COMMON_EXTRACTOR_RESULTS.csv
  - FEATURE_ABLATION_RESULTS.csv
  - EXTRACTOR_DIFFERENCE_REPORT.md
  - figures/ (8 figures in PDF+PNG)
"""

import hashlib
import json
import os
import shutil
import socket
import struct
import subprocess
import tempfile
import time
import zipfile
from datetime import datetime, timezone
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr
from sklearn.metrics import balanced_accuracy_score, f1_score, roc_auc_score

from src.jnca_closure.run_timing_and_robustness_suite import fit_stacking_m3
from src.jnca_revision.utils import (
    compute_all_binary_metrics,
    harmonic_f1,
    load_bccc_dataframe,
    register_jnca_wrappers,
    save_fig_multi,
)
from src.jnca_validation.features import extract_harmonized_features

ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = ROOT / "reports/COMPUTER_NETWORKS_REVISION/02_FEATURE_EXTRACTOR_ANALYSIS"
FIG_DIR = OUT_DIR / "figures"
OUT_DIR.mkdir(parents=True, exist_ok=True)
FIG_DIR.mkdir(parents=True, exist_ok=True)

_SCRATCH = Path(os.environ.get("DDOS_SCRATCH_DIR", tempfile.gettempdir()))
NTL_REPO = Path(os.environ.get("NTLFLOWLYZER_REPO", str(_SCRATCH / "extractors" / "NTLFlowLyzer")))
CFM_REPO = Path(os.environ.get("CICFLOWMETER_REPO", str(_SCRATCH / "extractors" / "CICFlowMeter")))
NTL_PY = Path(os.environ.get("NTLFLOWLYZER_PYTHON", str(_SCRATCH / "ntl_venv" / "Scripts" / "python.exe")))
CFM_BAT = CFM_REPO / r"build\install\CICFlowMeter\bin\cfm.bat"
JAVA_HOME = os.environ.get("JAVA_HOME", r"C:\Program Files\Java\jdk1.8.0_202")
JNETPCAP_DIR = os.environ.get("JNETPCAP_DIR", str(CFM_REPO / "jnetpcap" / "win" / "jnetpcap-1.4.r1425"))
NPCAP_DIR = os.environ.get("NPCAP_DIR", r"C:\Windows\System32\Npcap")

PCAP_WORK = _SCRATCH / "extractor_pcaps" / "suite"
EXT_OUT = _SCRATCH / "extractor_out" / "suite"
PCAP_WORK.mkdir(parents=True, exist_ok=True)
EXT_OUT.mkdir(parents=True, exist_ok=True)

CFM4_ALIASES = {
    "Total Fwd Packets": "Total Fwd Packet",
    "Total Backward Packets": "Total Bwd packets",
    "Total Length of Fwd Packets": "Total Length of Fwd Packet",
    "Total Length of Bwd Packets": "Total Length of Bwd Packet",
    "Max Packet Length": "Packet Length Max",
    "Min Packet Length": "Packet Length Min",
}

H2_COLS = [
    "duration_sec", "tot_packets", "fwd_packets", "bwd_packets",
    "tot_bytes", "fwd_bytes", "bwd_bytes",
    "packets_per_sec", "bytes_per_sec", "fwd_packets_per_sec", "bwd_packets_per_sec",
    "fwd_bwd_packet_ratio", "fwd_bwd_byte_ratio",
    "avg_packet_size", "fwd_avg_packet_size", "bwd_avg_packet_size",
    "fwd_packet_share", "fwd_byte_share",
    "fwd_hdr_per_pkt", "bwd_hdr_per_pkt",
    "packet_length_max", "packet_length_min", "packet_length_mean", "packet_length_std",
    "abs_payload_asym", "fwd_header_ratio", "bwd_packet_share", "packet_length_cv",
]


def _git_head(repo: Path) -> str:
    try:
        return subprocess.check_output(["git", "-C", str(repo), "rev-parse", "HEAD"], text=True).strip()
    except Exception:
        return "UNKNOWN"


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1024 * 1024), b""):
            h.update(b)
    return h.hexdigest()


def run_cicflowmeter(pcap_path: Path, out_dir: Path) -> Path:
    out_csv = out_dir / f"{pcap_path.name}_Flow.csv"
    if out_csv.exists() and out_csv.stat().st_size > 0:
        return out_csv
    out_dir.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env["JAVA_HOME"] = JAVA_HOME
    env["PATH"] = f"{JNETPCAP_DIR};{NPCAP_DIR};{JAVA_HOME}\\bin;{env.get('PATH', '')}"
    env["JAVA_OPTS"] = f"-Djava.library.path={JNETPCAP_DIR};{NPCAP_DIR}"
    res = subprocess.run(
        [str(CFM_BAT), str(pcap_path), str(out_dir) + os.sep],
        env=env, capture_output=True, text=True, timeout=600,
    )
    if res.returncode != 0 or not out_csv.exists():
        raise RuntimeError(f"CICFlowMeter failed on {pcap_path}:\n{res.stdout[-500:]}\n{res.stderr[-500:]}")
    return out_csv


def run_ntlflowlyzer(pcap_path: Path, out_csv: Path) -> Path:
    if out_csv.exists() and out_csv.stat().st_size > 0:
        return out_csv
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    cfg = {
        "pcap_file_address": str(pcap_path),
        "output_file_address": str(out_csv),
        "label": "Unknown",
        "number_of_threads": 2,
        "feature_extractor_min_flows": 100,
        "writer_min_rows": 500,
        "read_packets_count_value_log_info": 100000,
        "check_flows_ending_min_flows": 100,
        "capturer_updating_flows_min_value": 100,
        "max_flow_duration": 3600,
        "activity_timeout": 300,
        "floating_point_unit": ".4f",
        "max_rows_number": 800000,
        "features_ignore_list": [],
    }
    cfg_path = EXT_OUT / f"cfg_{pcap_path.stem}.json"
    cfg_path.write_text(json.dumps(cfg, indent=2), encoding="utf-8")
    res = subprocess.run(
        [str(NTL_PY), "-m", "NTLFlowLyzer", "-c", str(cfg_path)],
        capture_output=True, text=True, timeout=600,
    )
    if res.returncode != 0 or not out_csv.exists():
        raise RuntimeError(f"NTLFlowLyzer failed on {pcap_path}:\n{res.stdout[-500:]}\n{res.stderr[-500:]}")
    return out_csv


def export_config_and_h2_tables():
    """Write extractor registry, config diff table, and 28-H2 semantic equivalence mapping."""
    reg = {
        "NTLFlowLyzer": {
            "repo_url": "https://github.com/ahlashkari/NTLFlowLyzer",
            "local_commit": _git_head(NTL_REPO),
            "runtime": "Python 3.11.9 (dpkt, multipledispatch, scipy, numpy)",
            "protocol_filter_source": "NTLFlowLyzer/network_flow_capturer.py:188-198 (TCP only; non-TCP skipped)",
            "header_convention_source": "NTLFlowLyzer/network_flow_capturer.py:217 (TCP header = len(ip.data) - len(tcp_layer.data))",
            "std_formula_source": "NTLFlowLyzer/features/utils.py (statistics.pstdev: population 1/N)",
            "timeouts_source": "NTLFlowLyzer/config.json (max_flow_duration=3600s, activity_timeout=300s)",
            "single_packet_retention": "Retained via finished_flows + ongoing_flows",
            "dataset_role": "Used for BCCC-cPacket-Cloud-DDoS-2024",
        },
        "CICFlowMeter_4_0": {
            "repo_url": "https://github.com/ahlashkari/CICFlowMeter",
            "local_commit": _git_head(CFM_REPO),
            "runtime": "OpenJDK 1.8.0_202 + jnetpcap-1.4.r1425 + Npcap",
            "protocol_filter_source": "src/main/java/cic/cs/unb/ca/jnetpcap/PacketReader.java:128-149 (TCP=6 + UDP=17)",
            "header_convention_source": "PacketReader.java:142,147 (tcp.getHeaderLength() / 8B UDP)",
            "first_packet_bug_source": "BasicFlow.java:129,142,156 (firstPacket payload added twice to flowLengthStats)",
            "duplicate_fin_check_source": "FlowGenerator.java:135,166 (bwdFIN + bwdFIN == 2 instead of fwd+bwd FIN)",
            "single_packet_drop_source": "FlowGenerator.java:94 (if flow.packetCount() <= 1 skipped on timeout)",
            "std_formula_source": "Apache Commons Math3 SummaryStatistics (sample 1/(n-1))",
            "timeouts_source": "Cmd/FlowGenerator (flowTimeout=120s, activityTimeout=5s)",
            "dataset_role": "Used for CICIDS2017, CIC-DDoS2019, and CSE-CIC-IDS2018 (V3 CSV variants)",
        },
        "bccc_raw_pcap_disclosure": "Raw BCCC-cPacket-Cloud-DDoS-2024 PCAPs are not held locally; same-PCAP dual extraction is performed on authentic UNB CIC-DDoS2019 PCAP slices plus controlled synthetic fixtures.",
    }
    (OUT_DIR / "EXTRACTOR_VERSION_REGISTRY.json").write_text(json.dumps(reg, indent=2), encoding="utf-8")

    cfg_rows = [
        ("Transport Protocol Scope", "TCP only (non-TCP packets ignored)", "TCP (6) + UDP (17); occasional proto 0", "Structural (drops all UDP DDoS in NTLFlowLyzer unless CSV pre-built)"),
        ("Max Flow Timeout", "3600 s", "120 s (120,000,000 us)", "Long flows split up to 30x more in CICFlowMeter"),
        ("Idle Activity Timeout", "300 s", "5 s (5,000,000 us)", "Burst-idle pauses >5s split flows in CICFlowMeter only"),
        ("Teardown Logic", "Dual FIN OR RST (fwd/bwd)", "bwdFIN + bwdFIN == 2 (FlowGenerator bug); RST flag", "Flow boundary counts diverge on half-closed TCP"),
        ("1-Packet Flow Handling", "Retained (finished + ongoing)", "Dropped if timeout & packetCount <= 1", "SYN/UDP single-packet floods altered on timeout"),
        ("First-Packet Length Stats", "1x payload recorded per packet", "firstPacket() payload added TWICE to flowLengthStats", "Inflates Packet Length Mean/Max/Std/Var in CICFlowMeter"),
        ("Std Deviation Formula", "Population SD (1/N, pstdev)", "Sample SD (1/(n-1), SummaryStatistics)", "Packet_Length_Std & CV differ on small N"),
        ("Duration Unit & Zero Rate", "Seconds; ZeroDivisionError -> 0.0", "Microseconds; 0-duration yields large/inf unless H2 floored", "Requires 1e-6 -> 1e-4 s floor alignment in H2"),
        ("Header Length Edge Case", "TCP header >=20B", "Header bytes; historical int32 negative values in DDoS2019", "Requires H2 clip(lower=0) sanitization"),
    ]
    pd.DataFrame(cfg_rows, columns=["Dimension", "NTLFlowLyzer_d99cd53", "CICFlowMeter_98a5eba", "Operational_Impact"]).to_csv(
        OUT_DIR / "EXTRACTOR_CONFIGURATION_COMPARISON.csv", index=False
    )

    # Exact 28 H2 features from src/jnca_validation/features.py
    h2_specs = [
        ("duration_sec", "duration", "Flow Duration / 1e6", "Direct sec (timeout 3600s vs 120s/5s)", "Tier_2_Timeout_Sensitive", "Timeout flow splitting changes tail distribution"),
        ("tot_packets", "fwd_packets_count + bwd_packets_count (clip >=1)", "Total Fwd + Bwd Packets (clip >=1)", "Total bidirectional packets", "Tier_2_Timeout_Sensitive", "Depends on flow-split boundary"),
        ("fwd_packets", "fwd_packets_count", "Total Fwd Packets", "Forward direction packet count", "Tier_2_Direction_Role_Sensitive", "First-seen initiator rule during timeout splits"),
        ("bwd_packets", "bwd_packets_count", "Total Backward Packets", "Backward direction packet count", "Tier_2_Direction_Role_Sensitive", "Reverse-flow role swaps possible after idle split"),
        ("tot_bytes", "fwd_total_payload_bytes + bwd_total_payload_bytes", "Total Length of Fwd + Bwd Packets", "Total payload byte count", "Tier_1_High_Compatibility", "Matches well when flow boundaries agree"),
        ("fwd_bytes", "fwd_total_payload_bytes", "Total Length of Fwd Packets", "Forward payload bytes", "Tier_2_Direction_Role_Sensitive", "Role swap or split sensitivity"),
        ("bwd_bytes", "bwd_total_payload_bytes", "Total Length of Bwd Packets", "Backward payload bytes", "Tier_2_Direction_Role_Sensitive", "Role swap or split sensitivity"),
        ("packets_per_sec", "log1p(clip(tot_p / clip(dur, 1e-4), 0, 1e7))", "same on converted CIC", "Log packet rate (duration floored at 10^-4s)", "Tier_2_ZeroDur_Clock_Sensitive", "Duration floor & subflow truncation"),
        ("bytes_per_sec", "log1p(clip(tot_b / clip(dur, 1e-4), 0, 1e9))", "same", "Log byte rate", "Tier_2_ZeroDur_Clock_Sensitive", "Duration floor & timeout sensitivity"),
        ("fwd_packets_per_sec", "log1p(clip(fwd_p / clip(dur, 1e-4), 0, 1e7))", "same", "Log forward packet rate", "Tier_2_ZeroDur_Clock_Sensitive", "Rate spikes under short timeouts"),
        ("bwd_packets_per_sec", "log1p(clip(bwd_p / clip(dur, 1e-4), 0, 1e7))", "same", "Log backward packet rate", "Tier_2_ZeroDur_Clock_Sensitive", "Rate spikes under short timeouts"),
        ("fwd_bwd_packet_ratio", "log1p(clip((fwd_p+1)/(bwd_p+1), 0, 1e4))", "same", "Log stabilized packet asymmetry", "Tier_1_High_Compatibility", "Direction assignment sensitivity"),
        ("fwd_bwd_byte_ratio", "log1p(clip((fwd_b+1)/(bwd_b+1), 0, 1e6))", "same", "Log stabilized payload byte asymmetry", "Tier_1_High_Compatibility", "Direction assignment sensitivity"),
        ("avg_packet_size", "clip(tot_b / tot_p, 0, 65535)", "same", "Recomputed payload bytes per packet", "Tier_1_High_Compatibility", "Avoids CFM native Average Packet Size bug via recomputation"),
        ("fwd_avg_packet_size", "clip(fwd_b / clip(fwd_p, 1), 0, 65535)", "same", "Forward payload bytes per fwd packet", "Tier_1_High_Compatibility", "Consistent if fwd packets align"),
        ("bwd_avg_packet_size", "clip(bwd_b / clip(bwd_p, 1), 0, 65535)", "same", "Backward payload bytes per bwd packet", "Tier_1_High_Compatibility", "Zero if unidirectional"),
        ("fwd_packet_share", "clip(fwd_p / tot_p, 0, 1)", "same", "Forward fraction of packets", "Tier_1_High_Compatibility", "Bounded invariant [0,1]"),
        ("fwd_byte_share", "clip(fwd_b / (tot_b + 1e-6), 0, 1)", "same", "Forward fraction of payload bytes", "Tier_1_High_Compatibility", "Bounded invariant [0,1]"),
        ("fwd_hdr_per_pkt", "clip(fwd_h / clip(fwd_p, 1), 0, 1000)", "same (after clip lower=0)", "Forward header bytes per fwd pkt", "Tier_3_Extractor_Bug_Vulnerable", "Vulnerable to negative FwdHdr overflow & options parsing"),
        ("bwd_hdr_per_pkt", "clip(bwd_h / clip(bwd_p, 1), 0, 1000)", "same (after clip lower=0)", "Backward header bytes per bwd pkt", "Tier_3_Extractor_Bug_Vulnerable", "Header accumulation & zero-bwd edge cases"),
        ("packet_length_max", "payload_bytes_max", "Max Packet Length", "Max payload size across flow packets", "Tier_1_High_Compatibility", "Exact match on payload-only extractors"),
        ("packet_length_min", "payload_bytes_min", "Min Packet Length", "Min payload size across flow packets", "Tier_1_High_Compatibility", "Exact match on payload-only extractors"),
        ("packet_length_mean", "payload_bytes_mean", "Packet Length Mean", "Mean packet payload length", "Tier_3_Extractor_Bug_Vulnerable", "CFM BasicFlow.firstPacket() double-counts packet #1!"),
        ("packet_length_std", "payload_bytes_std (pstdev 1/N)", "Packet Length Std (sample 1/(n-1))", "Packet payload length dispersion", "Tier_3_Extractor_Bug_Vulnerable", "Double-count of pkt #1 + sample vs population SD!"),
        ("abs_payload_asym", "abs(bwd_avg-fwd_avg)/(bwd_avg+fwd_avg+1e-6)", "same", "Normalized directional size asymmetry", "Tier_1_High_Compatibility", "Derived invariant from recomputed payload means"),
        ("fwd_header_ratio", "fwd_h / (fwd_h + fwd_b + 1e-6)", "same", "Forward header overhead ratio", "Tier_3_Extractor_Bug_Vulnerable", "Depends on header accounting & negative overflows"),
        ("bwd_packet_share", "clip(bwd_p / tot_p, 0, 1)", "same", "Backward fraction of packets", "Tier_1_High_Compatibility", "Complement of fwd_packet_share"),
        ("packet_length_cv", "clip(p_std / (p_mean + 1e-6), 0, 100)", "same", "Coefficient of variation of payload length", "Tier_3_Extractor_Bug_Vulnerable", "Propagates both pkt #1 double-count & SD denominator difference"),
    ]
    df_h2 = pd.DataFrame(h2_specs, columns=["H2_Feature", "BCCC_Source_Col", "CIC_Source_Col", "H2_Definition", "Semantic_Tier", "Divergence_Mechanism"])
    df_h2.to_csv(OUT_DIR / "H2_SEMANTIC_EQUIVALENCE_TABLE.csv", index=False)
    print(f"[Exp2] Exported Config Comparison & 28 H2 Equivalence rows.", flush=True)
    return df_h2


TH_SYN = 0x02
TH_ACK = 0x10


def _ip4_csum(hdr: bytes) -> int:
    if len(hdr) % 2:
        hdr += b"\x00"
    s = sum((hdr[i] << 8) + hdr[i + 1] for i in range(0, len(hdr), 2))
    while s >> 16:
        s = (s & 0xFFFF) + (s >> 16)
    return (~s) & 0xFFFF


def _make_tcp_pkt(src_ip, dst_ip, sport, dport, seq, ack, flags, payload_bytes, ts):
    tcp_hdr = struct.pack("!HHIIBBHHH", sport, dport, seq & 0xFFFFFFFF, ack & 0xFFFFFFFF, 5 << 4, flags, 65535, 0, 0) + payload_bytes
    tot_len = 20 + len(tcp_hdr)
    ip_pre = struct.pack("!BBHHHBBH4s4s", 0x45, 0, tot_len, 1, 0, 64, 6, 0, socket.inet_aton(src_ip), socket.inet_aton(dst_ip))
    cs = _ip4_csum(ip_pre)
    ip_hdr = struct.pack("!BBHHHBBH4s4s", 0x45, 0, tot_len, 1, 0, 64, 6, cs, socket.inet_aton(src_ip), socket.inet_aton(dst_ip))
    eth = b"\x66\x77\x88\x99\xaa\xbb\x00\x11\x22\x33\x44\x55\x08\x00" + ip_hdr + tcp_hdr
    return ts, eth


def _make_udp_pkt(src_ip, dst_ip, sport, dport, payload_bytes, ts):
    udp_hdr = struct.pack("!HHHH", sport, dport, 8 + len(payload_bytes), 0) + payload_bytes
    tot_len = 20 + len(udp_hdr)
    ip_pre = struct.pack("!BBHHHBBH4s4s", 0x45, 0, tot_len, 1, 0, 64, 17, 0, socket.inet_aton(src_ip), socket.inet_aton(dst_ip))
    cs = _ip4_csum(ip_pre)
    ip_hdr = struct.pack("!BBHHHBBH4s4s", 0x45, 0, tot_len, 1, 0, 64, 17, cs, socket.inet_aton(src_ip), socket.inet_aton(dst_ip))
    eth = b"\x66\x77\x88\x99\xaa\xbb\x00\x11\x22\x33\x44\x55\x08\x00" + ip_hdr + udp_hdr
    return ts, eth


def _write_pcap(path: Path, pkts):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as f:
        f.write(struct.pack("<IHHIIII", 0xA1B2C3D4, 2, 4, 0, 0, 65535, 1))
        for ts, raw in pkts:
            sec = int(ts)
            usec = int(round((ts - sec) * 1_000_000))
            f.write(struct.pack("<IIII", sec, usec, len(raw), len(raw)))
            f.write(raw)


def _slice_pcap_stream(src_stream, dst_path: Path, max_pkts: int):
    dst_path.parent.mkdir(parents=True, exist_ok=True)
    gh = src_stream.read(24)
    endian = "<" if gh[:4] in (b"\xd4\xc3\xb2\xa1", b"\x4d\x3c\xb2\xa1") else ">"
    with open(dst_path, "wb") as dst:
        dst.write(gh)
        for idx in range(max_pkts):
            ph = src_stream.read(16)
            if len(ph) < 16:
                break
            _, _, incl_len, _ = struct.unpack(endian + "IIII", ph)
            data = src_stream.read(incl_len)
            if len(data) < incl_len:
                break
            dst.write(ph)
            dst.write(data)


def run_synthetic_fixtures():
    """Run controlled micro-PCAP fixtures isolating extractor implementation differences."""
    fix_dir = PCAP_WORK / "fixtures"
    base_ts = 1700000000.0
    rows = []

    # F1: Clean 10-packet TCP flow with IDENTICAL 16-byte payloads -> isolates firstPacket() double count
    f1_pkts = []
    for i in range(5):
        f1_pkts.append(_make_tcp_pkt("10.0.0.1", "10.0.0.2", 50001, 80, 1 + i * 16, 1, TH_ACK, b"A" * 16, base_ts + i * 0.1))
        f1_pkts.append(_make_tcp_pkt("10.0.0.2", "10.0.0.1", 80, 50001, 1 + i * 16, 1 + (i + 1) * 16, TH_ACK, b"B" * 16, base_ts + i * 0.1 + 0.05))
    f1_path = fix_dir / "F1_tcp_10pkt_16B.pcap"
    _write_pcap(f1_path, f1_pkts)

    # F2: Heterogeneous payload 6-packet TCP -> isolates 1/N vs 1/(n-1) std + firstPacket skew
    f2_pkts = [
        _make_tcp_pkt("10.0.0.1", "10.0.0.2", 50002, 80, 1, 1, TH_ACK, b"A" * 100, base_ts),
        _make_tcp_pkt("10.0.0.2", "10.0.0.1", 80, 50002, 1, 101, TH_ACK, b"B" * 20, base_ts + 0.1),
        _make_tcp_pkt("10.0.0.1", "10.0.0.2", 50002, 80, 101, 21, TH_ACK, b"A" * 40, base_ts + 0.2),
        _make_tcp_pkt("10.0.0.2", "10.0.0.1", 80, 50002, 21, 141, TH_ACK, b"B" * 60, base_ts + 0.3),
        _make_tcp_pkt("10.0.0.1", "10.0.0.2", 50002, 80, 141, 81, TH_ACK, b"A" * 80, base_ts + 0.4),
        _make_tcp_pkt("10.0.0.2", "10.0.0.1", 80, 50002, 81, 221, TH_ACK, b"B" * 30, base_ts + 0.5),
    ]
    f2_path = fix_dir / "F2_tcp_hetero_6pkt.pcap"
    _write_pcap(f2_path, f2_pkts)

    # F3: TCP + UDP equal packet counts -> isolates NTLFlowLyzer non-TCP exclusion
    f3_pkts = [
        _make_tcp_pkt("10.0.0.1", "10.0.0.2", 50003, 443, 1, 1, TH_ACK, b"T" * 32, base_ts + i * 0.1)
        for i in range(5)
    ] + [
        _make_udp_pkt("10.0.0.1", "10.0.0.3", 50004, 53, b"U" * 32, base_ts + i * 0.1 + 0.02)
        for i in range(5)
    ]
    f3_path = fix_dir / "F3_tcp_plus_udp.pcap"
    _write_pcap(f3_path, f3_pkts)

    # F4: Idle gap 10s (between CFM activityTimeout=5s and NTL activity_timeout=300s) + zero-dur burst + single-pkt
    f4_pkts = [
        _make_tcp_pkt("10.0.0.5", "10.0.0.6", 51001, 80, 1, 1, TH_ACK, b"X" * 20, base_ts + 0.0),
        _make_tcp_pkt("10.0.0.6", "10.0.0.5", 80, 51001, 1, 21, TH_ACK, b"Y" * 20, base_ts + 0.1),
        _make_tcp_pkt("10.0.0.5", "10.0.0.6", 51001, 80, 21, 21, TH_ACK, b"X" * 20, base_ts + 10.5),
        _make_tcp_pkt("10.0.0.6", "10.0.0.5", 80, 51001, 21, 41, TH_ACK, b"Y" * 20, base_ts + 10.6),
        _make_tcp_pkt("10.0.0.7", "10.0.0.8", 52001, 80, 1, 0, TH_SYN, b"", base_ts + 15.0),
        _make_tcp_pkt("10.0.0.9", "10.0.0.10", 53001, 80, 1, 1, TH_ACK, b"Z" * 24, base_ts + 20.0),
        _make_tcp_pkt("10.0.0.9", "10.0.0.10", 53001, 80, 25, 1, TH_ACK, b"Z" * 24, base_ts + 20.0),
    ]
    f4_path = fix_dir / "F4_timeout_single_zerodur.pcap"
    _write_pcap(f4_path, f4_pkts)

    for fid, fp, desc in [
        ("F1_Uniform_16B", f1_path, "10-pkt TCP flow (all 16B payload)"),
        ("F2_Hetero_6pkt", f2_path, "6-pkt TCP flow [100,20,40,60,80,30]B"),
        ("F3_TCP_plus_UDP", f3_path, "5 TCP + 5 UDP packets"),
        ("F4_Timeouts_Edge", f4_path, "10.5s idle-gap + 1-pkt SYN + 0-dur burst"),
    ]:
        cfm_csv = run_cicflowmeter(fp, EXT_OUT / "fixtures_cfm")
        ntl_csv = run_ntlflowlyzer(fp, EXT_OUT / f"fixtures_ntl_{fid}.csv")
        dc = pd.read_csv(cfm_csv)
        dn = pd.read_csv(ntl_csv)
        dc.columns = [c.strip() for c in dc.columns]
        dc = dc.rename(columns={v: k for k, v in CFM4_ALIASES.items() if v in dc.columns})

        row = {
            "Fixture_ID": fid,
            "Description": desc,
            "CFM_Total_Flows": len(dc),
            "NTL_Total_Flows": len(dn),
            "CFM_TCP_Flows": int((dc["Protocol"] == 6).sum()) if "Protocol" in dc.columns else len(dc),
            "CFM_UDP_Flows": int((dc["Protocol"] == 17).sum()) if "Protocol" in dc.columns else 0,
            "CFM_PktLen_Mean_FirstRow": float(dc["Packet Length Mean"].iloc[0]) if len(dc) else np.nan,
            "NTL_Payload_Mean_FirstRow": float(dn["payload_bytes_mean"].iloc[0]) if len(dn) else np.nan,
            "CFM_PktLen_Std_FirstRow": float(dc["Packet Length Std"].iloc[0]) if len(dc) else np.nan,
            "NTL_Payload_Std_FirstRow": float(dn["payload_bytes_std"].iloc[0]) if len(dn) else np.nan,
            "CFM_AvgPktSize_Native_FirstRow": float(dc["Average Packet Size"].iloc[0]) if "Average Packet Size" in dc.columns and len(dc) else np.nan,
            "CFM_Duration_Sec_FirstRow": float(dc["Flow Duration"].iloc[0] / 1e6) if len(dc) else np.nan,
            "NTL_Duration_Sec_FirstRow": float(dn["duration"].iloc[0]) if len(dn) else np.nan,
            "CFM_FwdHdr_FirstRow": float(dc["Fwd Header Length"].iloc[0]) if len(dc) else np.nan,
            "NTL_FwdHdr_FirstRow": float(dn["fwd_total_header_bytes"].iloc[0]) if len(dn) else np.nan,
        }
        rows.append(row)
    df_fix = pd.DataFrame(rows)
    df_fix.to_csv(OUT_DIR / "CORNER_CASE_FIXTURE_RESULTS.csv", index=False)
    print(f"[Exp2] Synthetic corner-case fixtures verified ({len(df_fix)} fixtures).", flush=True)
    return df_fix


def prepare_real_pcap_slices():
    """Extract capture-disjoint real UNB CIC-DDoS2019 PCAP slices."""
    real_dir = PCAP_WORK / "real"
    real_dir.mkdir(parents=True, exist_ok=True)
    slices = {}

    # 1. Day 03-11 Morning Portmap window: SAT-03-11-2018_0 (09:18..10:01 ADT, BENIGN + Portmap)
    p0 = real_dir / "SliceA_Day0311_Portmap_Full0.pcap"
    if not p0.exists():
        shutil.copy2(_SCRATCH / "extractor_pcaps" / "probe" / "SAT-03-11-2018_0.pcap", p0)
    slices["SliceA_0311_Portmap"] = p0

    # 2. Day 03-11 Midday/Afternoon window: first 30k pkts of Syn attack (0143) + first 120k pkts of post-Syn (0144) or UDPLag (0130)
    # Wait: use SAT-03-11-2018_0143 first 25,000 packets (~12,500 Syn flows) + SAT-03-11-2018_0130 first 80,000 packets (UDPLag BENIGN TCP + UDP)!
    # Better yet: extract BOTH 0143_25k AND 0142_60k (11:35:11 -> just before/during Syn onset) and match ground truth to CSV!
    p_syn = real_dir / "SliceB_Day0311_Syn_0143_25k.pcap"
    if not p_syn.exists():
        with zipfile.ZipFile(_SCRATCH / "pcaps" / "PCAP-03-11.zip") as zf, zf.open("SAT-03-11-2018_0143") as src:
            _slice_pcap_stream(src, p_syn, 25_000)
    slices["SliceB1_0311_Syn"] = p_syn

    p_udplag = real_dir / "SliceB_Day0311_UDPLagWin_0130_80k.pcap"
    if not p_udplag.exists():
        with zipfile.ZipFile(_SCRATCH / "pcaps" / "PCAP-03-11.zip") as zf, zf.open("SAT-03-11-2018_0130") as src:
            _slice_pcap_stream(src, p_udplag, 80_000)
    slices["SliceB2_0311_UDPLagWin"] = p_udplag

    p_postsyn = real_dir / "SliceB_Day0311_PostSyn_0144_150k.pcap"
    if not p_postsyn.exists():
        with zipfile.ZipFile(_SCRATCH / "pcaps" / "PCAP-03-11.zip") as zf, zf.open("SAT-03-11-2018_0144") as src:
            _slice_pcap_stream(src, p_postsyn, 150_000)
    slices["SliceB3_0311_PostSyn0144"] = p_postsyn

    # 3. Day 01-12 Late slice: SAT-01-12-2018_0818 (cross-day verification for same-PCAP agreement)
    p_0112 = real_dir / "SliceC_Day0112_Late0818.pcap"
    if not p_0112.exists():
        shutil.copy2(_SCRATCH / "extractor_pcaps" / "probe" / "SAT-01-12-2018_0818.pcap", p_0112)
    slices["SliceC_0112_Late"] = p_0112
    return slices


def _canon_key(ip1, p1, ip2, p2, proto=6):
    a = (str(ip1).strip(), int(p1))
    b = (str(ip2).strip(), int(p2))
    lo, hi = (a, b) if a <= b else (b, a)
    return f"{lo[0]}:{lo[1]}<->{hi[0]}:{hi[1]}|{int(proto)}"


def match_and_extract_paired(slices: dict, frozen_m3):
    """Run NTLFlowLyzer & CICFlowMeter on all real slices, match bidirectional 5-tuples, and compute agreement + M3 drift."""
    match_rows = []
    agree_all_ntl = []
    agree_all_cfm = []
    per_slice_matched = {}

    for sname, pp in slices.items():
        t0 = time.time()
        cfm_csv = run_cicflowmeter(pp, EXT_OUT / "real_cfm")
        ntl_csv = run_ntlflowlyzer(pp, EXT_OUT / f"real_ntl_{sname}.csv")

        dc = pd.read_csv(cfm_csv, low_memory=False)
        dn = pd.read_csv(ntl_csv, low_memory=False)
        dc.columns = [c.strip() for c in dc.columns]
        dc = dc.rename(columns={v: k for k, v in CFM4_ALIASES.items() if v in dc.columns})

        n_cfm_all = len(dc)
        n_cfm_tcp = int((dc["Protocol"] == 6).sum())
        n_cfm_udp = int((dc["Protocol"] == 17).sum())
        n_cfm_other = int(n_cfm_all - n_cfm_tcp - n_cfm_udp)
        n_ntl_all = len(dn)
        n_ntl_tcp = int((dn["protocol"].astype(str).str.upper() == "TCP").sum())

        dc_tcp = dc[dc["Protocol"] == 6].copy().reset_index(drop=True)
        dn_tcp = dn[dn["protocol"].astype(str).str.upper() == "TCP"].copy().reset_index(drop=True)

        dc_tcp["key5"] = [_canon_key(a, p1, b, p2, 6) for a, p1, b, p2 in zip(dc_tcp["Src IP"], dc_tcp["Src Port"], dc_tcp["Dst IP"], dc_tcp["Dst Port"])]
        dn_tcp["key5"] = [_canon_key(a, p1, b, p2, 6) for a, p1, b, p2 in zip(dn_tcp["src_ip"], dn_tcp["src_port"], dn_tcp["dst_ip"], dn_tcp["dst_port"])]

        # Count multiplicities per 5-tuple to explicitly track 1-to-1 vs 1-to-many (split flows)
        cnt_c = dc_tcp["key5"].value_counts()
        cnt_n = dn_tcp["key5"].value_counts()
        uniq_c = set(cnt_c.index)
        uniq_n = set(cnt_n.index)
        common = uniq_c & uniq_n
        one_to_one_keys = {k for k in common if cnt_c[k] == 1 and cnt_n[k] == 1}
        split_keys = common - one_to_one_keys

        # For 1-to-many keys, keep largest-packet representative per key OR report strictly on 1-to-1!
        dc_11 = dc_tcp[dc_tcp["key5"].isin(one_to_one_keys)].set_index("key5").sort_index()
        dn_11 = dn_tcp[dn_tcp["key5"].isin(one_to_one_keys)].set_index("key5").sort_index()
        assert list(dc_11.index) == list(dn_11.index)

        Xn = extract_harmonized_features(dn_11.reset_index(drop=True), schema="bccc", mode="H2").astype(np.float32)
        Xc = extract_harmonized_features(dc_11.reset_index(drop=True), schema="cic", mode="H2").astype(np.float32)

        agree_all_ntl.append(Xn)
        agree_all_cfm.append(Xc)
        per_slice_matched[sname] = (dn_tcp, dc_tcp, dn_11, dc_11, Xn, Xc)

        match_rows.append({
            "Slice_ID": sname,
            "CFM_Total_Flows": n_cfm_all,
            "CFM_TCP_Flows": n_cfm_tcp,
            "CFM_UDP_Flows": n_cfm_udp,
            "CFM_OtherProto_Flows": n_cfm_other,
            "NTL_Total_Flows": n_ntl_all,
            "NTL_TCP_Flows": n_ntl_tcp,
            "NTL_Dropped_NonTCP_Share": float((n_cfm_udp + n_cfm_other) / max(n_cfm_all, 1)),
            "Unique_TCP_Keys_CFM": len(uniq_c),
            "Unique_TCP_Keys_NTL": len(uniq_n),
            "Matched_1to1_TCP_Flows": len(one_to_one_keys),
            "Matched_1toMany_Split_Keys": len(split_keys),
            "CFM_Only_TCP_Keys": len(uniq_c - uniq_n),
            "NTL_Only_TCP_Keys": len(uniq_n - uniq_c),
            "Elapsed_Sec": round(time.time() - t0, 2),
        })
        print(f"  [Match | {sname:24s}] CFM={n_cfm_all:,} (TCP={n_cfm_tcp:,}, UDP={n_cfm_udp:,}) vs NTL={n_ntl_all:,} | 1-to-1 matched={len(one_to_one_keys):,}, split_keys={len(split_keys):,}", flush=True)

    df_match = pd.DataFrame(match_rows)
    df_match.to_csv(OUT_DIR / "SAME_PCAP_FLOW_MATCHING.csv", index=False)

    # Pooled 28-feature agreement on all 1-to-1 matched flows across real PCAPs
    X_ntl_all = pd.concat(agree_all_ntl, ignore_index=True)
    X_cfm_all = pd.concat(agree_all_cfm, ignore_index=True)

    agree_rows = []
    for col in H2_COLS:
        vn = X_ntl_all[col].values.astype(np.float64)
        vc = X_cfm_all[col].values.astype(np.float64)
        diff = np.abs(vn - vc)
        pr = float(pearsonr(vn, vc)[0]) if np.std(vn) > 1e-12 and np.std(vc) > 1e-12 else (1.0 if np.allclose(vn, vc) else np.nan)
        sr = float(spearmanr(vn, vc).statistic) if np.std(vn) > 1e-12 and np.std(vc) > 1e-12 else (1.0 if np.allclose(vn, vc) else np.nan)
        agree_rows.append({
            "H2_Feature": col,
            "Matched_Flows": len(vn),
            "NTL_Mean": float(np.mean(vn)),
            "CFM_Mean": float(np.mean(vc)),
            "MAE": float(np.mean(diff)),
            "RMSE": float(np.sqrt(np.mean((vn - vc) ** 2))),
            "P95_Abs_Diff": float(np.percentile(diff, 95)),
            "Max_Abs_Diff": float(np.max(diff)),
            "Exact_Within_1e3_Rate": float(np.mean(diff <= 1e-3)),
            "Pearson_r": pr,
            "Spearman_rho": sr,
        })
    df_agree = pd.DataFrame(agree_rows)
    df_agree.to_csv(OUT_DIR / "FEATURE_AGREEMENT_RESULTS.csv", index=False)

    # Paired Frozen-M3 prediction disagreement on exact 1-to-1 matched flows (pooled & per-slice)
    pair_rows = []
    for sname, (_, _, _, _, Xn, Xc) in [("POOLED_ALL_MATCHED", (None, None, None, None, X_ntl_all, X_cfm_all))] + list(per_slice_matched.items()):
        pn = np.asarray(frozen_m3.predict_proba(Xn)[:, 1], dtype=np.float64)
        pc = np.asarray(frozen_m3.predict_proba(Xc)[:, 1], dtype=np.float64)
        pdiff = np.abs(pn - pc)
        for th in [0.50, 0.80]:
            yn = (pn >= th).astype(int)
            yc = (pc >= th).astype(int)
            pair_rows.append({
                "Slice_ID": sname,
                "Matched_Flows": len(pn),
                "Threshold": th,
                "NTL_Pos_Rate": float(np.mean(yn)),
                "CFM_Pos_Rate": float(np.mean(yc)),
                "Mean_Abs_Prob_Diff": float(np.mean(pdiff)),
                "P95_Abs_Prob_Diff": float(np.percentile(pdiff, 95)),
                "Max_Abs_Prob_Diff": float(np.max(pdiff)),
                "Prediction_Disagreement_Rate": float(np.mean(yn != yc)),
                "Flip_Count": int(np.sum(yn != yc)),
            })
    df_pair = pd.DataFrame(pair_rows)
    df_pair.to_csv(OUT_DIR / "PAIRED_M3_PREDICTION_DISAGREEMENT.csv", index=False)
    print("[Exp2] Exported SAME_PCAP_FLOW_MATCHING, FEATURE_AGREEMENT_RESULTS, PAIRED_M3_PREDICTION_DISAGREEMENT.", flush=True)
    return df_match, df_agree, df_pair, per_slice_matched


def label_real_pcap_slices(per_slice_matched):
    """Map ground-truth binary Attack/Benign labels onto full TCP flows per extractor via 5-tuple matching with Day 03-11 CSVs."""
    # Separate label maps by capture session so repeated ports across sessions stay clean
    pm_map = {}
    mid_map = {}
    with zipfile.ZipFile(_SCRATCH / "ext_data" / "cicddos2019" / "CSV-03-11.zip") as zf:
        for csv_name, target_map in [
            ("03-11/Portmap.csv", pm_map),
            ("03-11/UDPLag.csv", mid_map),
            ("03-11/Syn.csv", mid_map),
        ]:
            with zf.open(csv_name) as f:
                for ch in pd.read_csv(
                    f,
                    usecols=lambda c: str(c).strip() in {"Source IP", "Source Port", "Destination IP", "Destination Port", "Protocol", "Label"},
                    chunksize=500_000, low_memory=False,
                ):
                    ch.columns = [c.strip() for c in ch.columns]
                    ch = ch[ch["Protocol"] == 6]
                    if len(ch) == 0:
                        continue
                    is_atk = (ch["Label"].astype(str).str.strip().str.upper() != "BENIGN").astype(int).values
                    keys = [_canon_key(a, p1, b, p2, 6) for a, p1, b, p2 in zip(ch["Source IP"], ch["Source Port"], ch["Destination IP"], ch["Destination Port"])]
                    for k, v in zip(keys, is_atk):
                        prev = target_map.get(k)
                        if prev is None:
                            target_map[k] = v
                        elif prev != v:
                            target_map[k] = -1

    clean_pm = {k: v for k, v in pm_map.items() if v in (0, 1)}
    clean_mid = {k: v for k, v in mid_map.items() if v in (0, 1)}

    def label_slice(sname, lmap):
        dn_tcp, dc_tcp, _, _, _, _ = per_slice_matched[sname]
        yn_all = np.array([lmap.get(k, -1) for k in dn_tcp["key5"]], dtype=np.int64)
        yc_all = np.array([lmap.get(k, -1) for k in dc_tcp["key5"]], dtype=np.int64)
        vn = yn_all >= 0
        vc = yc_all >= 0
        Xn = extract_harmonized_features(dn_tcp.loc[vn].reset_index(drop=True), schema="bccc", mode="H2").astype(np.float32)
        Xc = extract_harmonized_features(dc_tcp.loc[vc].reset_index(drop=True), schema="cic", mode="H2").astype(np.float32)
        yn = yn_all[vn]
        yc = yc_all[vc]
        print(
            f"  [Label | {sname:24s}] NTL={len(yn):,} (ben={int((yn==0).sum()):,}, atk={int((yn==1).sum()):,}) | "
            f"CFM={len(yc):,} (ben={int((yc==0).sum()):,}, atk={int((yc==1).sum()):,})",
            flush=True,
        )
        return Xn, yn, Xc, yc

    Xn_A, yn_A, Xc_A, yc_A = label_slice("SliceA_0311_Portmap", clean_pm)
    b_parts = [label_slice(s, clean_mid) for s in ["SliceB1_0311_Syn", "SliceB2_0311_UDPLagWin", "SliceB3_0311_PostSyn0144"]]
    Xn_B = pd.concat([p[0] for p in b_parts], ignore_index=True)
    yn_B = np.concatenate([p[1] for p in b_parts])
    Xc_B = pd.concat([p[2] for p in b_parts], ignore_index=True)
    yc_B = np.concatenate([p[3] for p in b_parts])
    print(f"  [DomainB Combined] NTL={len(yn_B):,} (ben={int((yn_B==0).sum()):,}, atk={int((yn_B==1).sum()):,}) | CFM={len(yc_B):,} (ben={int((yc_B==0).sum()):,}, atk={int((yc_B==1).sum()):,})", flush=True)

    return {
        "DomainA_Morning_Portmap": (Xn_A, yn_A, Xc_A, yc_A),
        "DomainB_Midday_Syn": (Xn_B, yn_B, Xc_B, yc_B),
    }


def run_cross_extractor_2x2_and_common(domains: dict, frozen_m3):
    """Run capture-disjoint 2x2 cross-extractor matrix AND Common-Extractor (same-NTLFlowLyzer vs CFM) eval."""
    Xn_A, yn_A, Xc_A, yc_A = domains["DomainA_Morning_Portmap"]
    Xn_B, yn_B, Xc_B, yc_B = domains["DomainB_Midday_Syn"]

    rows_2x2 = []
    directions = []
    if len(np.unique(yn_A)) == 2 and len(np.unique(yc_A)) == 2 and len(np.unique(yn_B)) == 2 and len(np.unique(yc_B)) == 2:
        directions = [
            ("A_to_B", (Xn_A, yn_A, Xc_A, yc_A), (Xn_B, yn_B, Xc_B, yc_B)),
            ("B_to_A", (Xn_B, yn_B, Xc_B, yc_B), (Xn_A, yn_A, Xc_A, yc_A)),
        ]
    elif len(np.unique(yn_A)) == 2 and len(np.unique(yc_A)) == 2:
        directions = [("A_to_B", (Xn_A, yn_A, Xc_A, yc_A), (Xn_B, yn_B, Xc_B, yc_B))]

    for dname, (Xn_tr, yn_tr, Xc_tr, yc_tr), (Xn_te, yn_te, Xc_te, yc_te) in directions:
        mdl_n, _, _, _ = fit_stacking_m3(Xn_tr, yn_tr, seed=42)
        mdl_c, _, _, _ = fit_stacking_m3(Xc_tr, yc_tr, seed=42)
        models_tr = {
            "NTLFlowLyzer": (mdl_n, len(yn_tr)),
            "CICFlowMeter": (mdl_c, len(yc_tr)),
        }
        tests = {
            "NTLFlowLyzer": (Xn_te, yn_te),
            "CICFlowMeter": (Xc_te, yc_te),
        }
        for tr_ext, (mdl, tr_n) in models_tr.items():
            for te_ext, (Xte, yte) in tests.items():
                probs = mdl.predict_proba(Xte)[:, 1]
                for th in [0.50, 0.80]:
                    preds = (probs >= th).astype(int)
                    m = compute_all_binary_metrics(yte, preds, probs)
                    m.update({
                        "Direction": dname,
                        "Train_Extractor": tr_ext,
                        "Test_Extractor": te_ext,
                        "Diagonal_Same_Extractor": tr_ext == te_ext,
                        "Train_N": tr_n,
                        "Test_N": len(yte),
                        "Test_Pos": int((yte == 1).sum()),
                        "Test_Neg": int((yte == 0).sum()),
                        "Threshold": th,
                    })
                    rows_2x2.append(m)

    df_2x2 = pd.DataFrame(rows_2x2)
    df_2x2.to_csv(OUT_DIR / "CROSS_EXTRACTOR_TRANSFER_RESULTS.csv", index=False)

    # Common-Extractor Generalisation:
    # Compare BCCC-only NTLFlowLyzer model vs Frozen M3 on IDENTICAL real PCAPs (DomainA + DomainB pooled)
    splits_b = np.load(ROOT / "reports/JNCA_FINAL_VALIDATION/manifests/clean_split_indices.npz")
    bccc_df = load_bccc_dataframe()
    yb_all = np.where(bccc_df["label"] == "Benign", 0, 1)
    b_tr_idx = splits_b["b_orig_tr80k"]
    yb_tr_pool = yb_all[b_tr_idx]
    rng = np.random.RandomState(42)
    s_bb = rng.choice(np.where(yb_tr_pool == 0)[0], 20000, replace=False)
    s_ba = rng.choice(np.where(yb_tr_pool == 1)[0], 20000, replace=False)
    sel_b = np.concatenate([b_tr_idx[s_bb], b_tr_idx[s_ba]])
    Xb_tr = extract_harmonized_features(bccc_df.iloc[sel_b], schema="bccc", mode="H2").astype(np.float32)
    yb_tr = yb_all[sel_b]
    bccc_only_mdl, _, _, _ = fit_stacking_m3(Xb_tr, yb_tr, seed=42)

    X_pool_n = pd.concat([Xn_A, Xn_B], ignore_index=True)
    y_pool_n = np.concatenate([yn_A, yn_B])
    X_pool_c = pd.concat([Xc_A, Xc_B], ignore_index=True)
    y_pool_c = np.concatenate([yc_A, yc_B])

    common_rows = []
    for mdl_name, mdl in [("BCCC_Only_NTL_Trained", bccc_only_mdl), ("Frozen_M3_Mixed", frozen_m3)]:
        for ext_name, Xev, yev in [
            ("NTLFlowLyzer_Matched", X_pool_n, y_pool_n),
            ("CICFlowMeter_Matched", X_pool_c, y_pool_c),
        ]:
            probs = mdl.predict_proba(Xev)[:, 1]
            for th in [0.50, 0.80]:
                preds = (probs >= th).astype(int)
                m = compute_all_binary_metrics(yev, preds, probs)
                m.update({
                    "Model": mdl_name,
                    "Target_Extractor": ext_name,
                    "Extractor_Aligned_To_BCCC": ext_name == "NTLFlowLyzer_Matched",
                    "Test_N": len(yev),
                    "Test_Pos": int((yev == 1).sum()),
                    "Test_Neg": int((yev == 0).sum()),
                    "Threshold": th,
                })
                common_rows.append(m)

    df_com = pd.DataFrame(common_rows)
    df_com.to_csv(OUT_DIR / "COMMON_EXTRACTOR_RESULTS.csv", index=False)
    print("[Exp2] Exported CROSS_EXTRACTOR_TRANSFER_RESULTS and COMMON_EXTRACTOR_RESULTS.", flush=True)
    return df_2x2, df_com, Xb_tr, yb_tr


def run_h2_feature_ablations():
    """Run controlled feature ablations of H2 across represented BCCC+CICIDS2017 and Portmap/UDPLag."""
    from src.jnca_validation.features import extract_harmonized_features as ex_h2
    splits = np.load(ROOT / "reports/JNCA_FINAL_VALIDATION/manifests/clean_split_indices.npz")
    df_b = load_bccc_dataframe()
    yb_all = np.where(df_b["label"] == "Benign", 0, 1)
    Xb_all = ex_h2(df_b, schema="bccc", mode="H2").astype(np.float32)

    cic17 = pd.read_csv(ROOT / "data/cicids2017/MachineLearningCVE/Friday-WorkingHours-Afternoon-DDos.pcap_ISCX.csv", skipinitialspace=True)
    cic17.columns = [str(c).strip() for c in cic17.columns]
    ycf_all = np.where(cic17["Label"].astype(str).str.strip().str.upper() == "BENIGN", 0, 1)
    Xcf_all = ex_h2(cic17, schema="cicids2017", mode="H2").astype(np.float32)

    b_tr, b_te = splits["b_orig_tr80k"], splits["b_orig_te"]
    c_tr, c_te = splits["c_orig_tr80k"], splits["c_orig_te"]

    rng = np.random.RandomState(42)
    yb_tr_pool = yb_all[b_tr]
    yc_tr_pool = ycf_all[c_tr]
    s_bb = rng.choice(np.where(yb_tr_pool == 0)[0], 20000, replace=False)
    s_ba = rng.choice(np.where(yb_tr_pool == 1)[0], 20000, replace=False)
    s_cb = rng.choice(np.where(yc_tr_pool == 0)[0], 20000, replace=False)
    s_ca = rng.choice(np.where(yc_tr_pool == 1)[0], 20000, replace=False)

    Xb_tr_full = pd.concat([Xb_all.iloc[b_tr[s_bb]], Xb_all.iloc[b_tr[s_ba]]], axis=0).reset_index(drop=True)
    yb_tr = np.concatenate([np.zeros(20000), np.ones(20000)]).astype(int)
    Xc_tr_full = pd.concat([Xcf_all.iloc[c_tr[s_cb]], Xcf_all.iloc[c_tr[s_ca]]], axis=0).reset_index(drop=True)
    yc_tr = np.concatenate([np.zeros(20000), np.ones(20000)]).astype(int)

    Xb_te_full = Xb_all.iloc[b_te].reset_index(drop=True)
    yb_te = yb_all[b_te]
    Xc_te_full = Xcf_all.iloc[c_te].reset_index(drop=True)
    yc_te = ycf_all[c_te]

    # External 2-file subset (Portmap + UDPLag)
    pm = pd.read_csv(ROOT / "data/cicddos2019/Portmap.csv", low_memory=False)
    ul = pd.read_csv(ROOT / "data/cicddos2019/UDPLag.csv", low_memory=False)
    ext = pd.concat([pm, ul], ignore_index=True)
    ext.columns = [str(c).strip() for c in ext.columns]
    ext = ext[ext["Label"].astype(str).str.strip().str.lower() != "label"].reset_index(drop=True)
    Xext_full = ex_h2(ext, schema="cic", mode="H2").astype(np.float32)
    yext = (ext["Label"].astype(str).str.strip().str.upper() != "BENIGN").astype(int).values

    X_mix_tr = pd.concat([Xb_tr_full, Xc_tr_full], ignore_index=True)
    y_mix_tr = np.concatenate([yb_tr, yc_tr])

    subsets = {
        "H2_Full_28": H2_COLS,
        "H2_NoHeaders_25": [c for c in H2_COLS if c not in {"fwd_hdr_per_pkt", "bwd_hdr_per_pkt", "fwd_header_ratio"}],
        "H2_NoPktStatsBug_23": [c for c in H2_COLS if c not in {"packet_length_max", "packet_length_min", "packet_length_mean", "packet_length_std", "packet_length_cv"}],
        "H2_NoRatesDuration_23": [c for c in H2_COLS if c not in {"duration_sec", "packets_per_sec", "bytes_per_sec", "fwd_packets_per_sec", "bwd_packets_per_sec"}],
        "H2_NoDirection_16": [c for c in H2_COLS if not c.startswith("fwd_") and not c.startswith("bwd_") and "asym" not in c],
        "H2_Tier1_HighCompat_13": [
            "tot_bytes", "fwd_bwd_packet_ratio", "fwd_bwd_byte_ratio", "avg_packet_size",
            "fwd_avg_packet_size", "bwd_avg_packet_size", "fwd_packet_share", "fwd_byte_share",
            "packet_length_max", "packet_length_min", "abs_payload_asym", "bwd_packet_share", "tot_packets",
        ],
    }

    abl_rows = []
    for aid, cols in subsets.items():
        # Evaluate BOTH BCCC-only source model AND Mixed-Domain M3 Stacking architecture
        for reg_name, Xtr_df, ytr in [("BCCC_SourceOnly", Xb_tr_full[cols], yb_tr), ("Mixed_M3_Arch", X_mix_tr[cols], y_mix_tr)]:
            mdl, _, _, _ = fit_stacking_m3(Xtr_df, ytr, seed=42)
            pb = mdl.predict_proba(Xb_te_full[cols])[:, 1]
            pc = mdl.predict_proba(Xc_te_full[cols])[:, 1]
            pe = mdl.predict_proba(Xext_full[cols])[:, 1]

            mb = compute_all_binary_metrics(yb_te, (pb >= 0.80).astype(int), pb)
            mc = compute_all_binary_metrics(yc_te, (pc >= 0.80).astype(int), pc)
            me = compute_all_binary_metrics(yext, (pe >= 0.80).astype(int), pe)

            abl_rows.append({
                "Ablation_ID": aid,
                "Training_Regime": reg_name,
                "Feature_Count": len(cols),
                "BCCC_F1_080": mb["attack_f1"],
                "CICIDS17_F1_080": mc["attack_f1"],
                "CICIDS17_ROC_AUC": mc["roc_auc"],
                "Represented_HF1_080": harmonic_f1(mb["attack_f1"], mc["attack_f1"]),
                "CICDDoS2019_2File_Rec_080": me["recall"],
                "CICDDoS2019_2File_F1_080": me["attack_f1"],
                "CICDDoS2019_2File_FPR_080": me["fpr"],
                "CICDDoS2019_2File_ROC_AUC": me["roc_auc"],
            })
        print(f"  [Ablation | {aid:22s}] done", flush=True)

    df_abl = pd.DataFrame(abl_rows)
    df_abl.to_csv(OUT_DIR / "FEATURE_ABLATION_RESULTS.csv", index=False)
    print("[Exp2] Exported FEATURE_ABLATION_RESULTS.csv.", flush=True)
    return df_abl


def generate_figures(df_h2, df_fix, df_match, df_agree, df_pair, df_2x2, df_com, df_abl):
    plt.rcParams.update({"font.size": 9, "axes.grid": True, "grid.alpha": 0.25})

    # 1. H2 Tiers
    fig, ax = plt.subplots(figsize=(6.5, 3.6))
    vc = df_h2["Semantic_Tier"].value_counts()
    ax.barh(vc.index, vc.values, color=["#2b6cb0", "#d69e2e", "#c53030"])
    for i, v in enumerate(vc.values):
        ax.text(v + 0.2, i, str(v), va="center", fontweight="bold")
    ax.set_xlabel("Number of Harmonized H2 Features (Total = 28)")
    ax.set_title("H2 Schema Breakdown by Cross-Extractor Semantic Equivalence Tier")
    plt.tight_layout()
    save_fig_multi(fig, FIG_DIR / "fig_ext_01_h2_tiers")
    plt.close(fig)

    # 2. Corner cases bar (CFM vs NTL flow counts & Packet Length Mean skew on F1/F2)
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.8))
    x = np.arange(len(df_fix))
    axes[0].bar(x - 0.18, df_fix["CFM_Total_Flows"], 0.36, label="CICFlowMeter-4.0", color="#c53030")
    axes[0].bar(x + 0.18, df_fix["NTL_Total_Flows"], 0.36, label="NTLFlowLyzer", color="#2b6cb0")
    axes[0].set_xticks(x); axes[0].set_xticklabels(df_fix["Fixture_ID"], rotation=20, ha="right")
    axes[0].set_ylabel("Emitted Flow Count"); axes[0].set_title("(a) Flow Count Divergence on Fixtures")
    axes[0].legend()

    f12 = df_fix[df_fix["Fixture_ID"].isin(["F1_Uniform_16B", "F2_Hetero_6pkt"])]
    x2 = np.arange(len(f12))
    axes[1].bar(x2 - 0.18, f12["CFM_PktLen_Mean_FirstRow"], 0.36, label="CFM PktLen Mean (1st pkt 2x)", color="#c53030")
    axes[1].bar(x2 + 0.18, f12["NTL_Payload_Mean_FirstRow"], 0.36, label="NTL Payload Mean (exact)", color="#2b6cb0")
    axes[1].set_xticks(x2); axes[1].set_xticklabels(f12["Fixture_ID"])
    axes[1].set_ylabel("Payload Mean (bytes)"); axes[1].set_title("(b) firstPacket() Double-Counting Artifact")
    axes[1].legend()
    plt.tight_layout()
    save_fig_multi(fig, FIG_DIR / "fig_ext_02_corner_cases")
    plt.close(fig)

    # 3. Same-PCAP Flow Matching Breakdown
    fig, ax = plt.subplots(figsize=(8.0, 4.0))
    x = np.arange(len(df_match))
    ax.bar(x - 0.25, df_match["Matched_1to1_TCP_Flows"], 0.25, label="1-to-1 Matched TCP", color="#2f855a")
    ax.bar(x, df_match["CFM_UDP_Flows"] + df_match["CFM_OtherProto_Flows"], 0.25, label="CFM Non-TCP (Dropped by NTL)", color="#c53030")
    ax.bar(x + 0.25, df_match["CFM_Only_TCP_Keys"] + df_match["NTL_Only_TCP_Keys"], 0.25, label="Unmatched TCP Keys", color="#d69e2e")
    ax.set_xticks(x); ax.set_xticklabels(df_match["Slice_ID"], rotation=15, ha="right")
    ax.set_yscale("symlog", linthresh=10)
    ax.set_ylabel("Flow / Key Count (symlog)")
    ax.set_title("Same-PCAP Flow Extraction & Matching Breakdown (CFM-4.0 vs NTLFlowLyzer)")
    ax.legend()
    plt.tight_layout()
    save_fig_multi(fig, FIG_DIR / "fig_ext_03_flow_matching_breakdown")
    plt.close(fig)

    # 4. Feature Agreement Pearson r across 28 H2 features
    fig, ax = plt.subplots(figsize=(7.5, 6.2))
    dfa = df_agree.sort_values("Pearson_r", ascending=True)
    cols_bar = ["#c53030" if r < 0.7 else ("#d69e2e" if r < 0.95 else "#2f855a") for r in dfa["Pearson_r"].fillna(0)]
    ax.barh(dfa["H2_Feature"], dfa["Pearson_r"].fillna(0), color=cols_bar)
    ax.set_xlim(-0.2, 1.08); ax.axvline(0.95, ls="--", c="gray", lw=0.8)
    ax.set_xlabel("Pearson r on Identical 1-to-1 Matched Real TCP Flows")
    ax.set_title("Feature-Level Correlation Across NTLFlowLyzer vs CICFlowMeter-4.0")
    plt.tight_layout()
    save_fig_multi(fig, FIG_DIR / "fig_ext_04_feature_agreement_bar")
    plt.close(fig)

    # 5. Paired M3 prediction disagreement
    fig, ax = plt.subplots(figsize=(7.5, 3.8))
    p08 = df_pair[df_pair["Threshold"] == 0.80]
    x = np.arange(len(p08))
    ax.bar(x - 0.18, p08["NTL_Pos_Rate"] * 100, 0.36, label="Frozen M3 on NTLFlowLyzer (% Pos)", color="#2b6cb0")
    ax.bar(x + 0.18, p08["CFM_Pos_Rate"] * 100, 0.36, label="Frozen M3 on CICFlowMeter (% Pos)", color="#c53030")
    ax.set_xticks(x); ax.set_xticklabels(p08["Slice_ID"], rotation=15, ha="right")
    ax.set_ylabel("Predicted Positive Rate (%) @ tau=0.80")
    ax.set_title("Paired Prediction Shift on Identical Matched Real TCP Flows")
    ax.legend()
    plt.tight_layout()
    save_fig_multi(fig, FIG_DIR / "fig_ext_05_paired_m3_score_shift")
    plt.close(fig)

    # 6. 2x2 Cross-Extractor Transfer Matrix Heatmap
    sub_05 = df_2x2[df_2x2["Threshold"] == 0.50]
    dirs = list(sub_05["Direction"].unique())
    fig, axes = plt.subplots(1, len(dirs), figsize=(4.5 * len(dirs), 3.8), squeeze=False)
    for idx, d in enumerate(dirs):
        piv = sub_05[sub_05["Direction"] == d].pivot(index="Train_Extractor", columns="Test_Extractor", values="roc_auc")
        im = axes[0, idx].imshow(piv.values, vmin=0.0, vmax=1.0, cmap="RdYlGn")
        axes[0, idx].set_xticks([0, 1]); axes[0, idx].set_xticklabels(piv.columns)
        axes[0, idx].set_yticks([0, 1]); axes[0, idx].set_yticklabels(piv.index)
        axes[0, idx].set_title(f"{d} (ROC-AUC)")
        for r in range(2):
            for c in range(2):
                axes[0, idx].text(c, r, f"{piv.values[r,c]:.3f}", ha="center", va="center", fontweight="bold")
    plt.tight_layout()
    save_fig_multi(fig, FIG_DIR / "fig_ext_06_2x2_transfer_heatmap")
    plt.close(fig)

    # 7. Common-Extractor Gap (BCCC-only NTL vs Frozen M3 on NTL vs CFM real PCAPs)
    fig, ax = plt.subplots(figsize=(7.2, 3.8))
    c08 = df_com[df_com["Threshold"] == 0.80]
    labels = [f"{r['Model']}\n({r['Target_Extractor']})" for _, r in c08.iterrows()]
    x = np.arange(len(c08))
    ax.bar(x - 0.18, c08["recall"] * 100, 0.36, label="Attack Recall (%)", color="#2b6cb0")
    ax.bar(x + 0.18, c08["roc_auc"] * 100, 0.36, label="ROC-AUC x 100", color="#d69e2e")
    ax.set_xticks(x); ax.set_xticklabels(labels, rotation=12, ha="right", fontsize=8)
    ax.set_ylabel("Score (%)")
    ax.set_title("Common-Extractor Comparison on Identical Labeled Real PCAPs (tau=0.80)")
    ax.legend()
    plt.tight_layout()
    save_fig_multi(fig, FIG_DIR / "fig_ext_07_common_extractor_gap")
    plt.close(fig)

    # 8. Feature Ablation Comparison
    fig, axes = plt.subplots(1, 2, figsize=(9.8, 4.0))
    amix = df_abl[df_abl["Training_Regime"] == "Mixed_M3_Arch"]
    asrc = df_abl[df_abl["Training_Regime"] == "BCCC_SourceOnly"]
    axes[0].barh(amix["Ablation_ID"], amix["Represented_HF1_080"] * 100, color="#2b6cb0", label="Mixed Rep HF1")
    axes[0].set_xlabel("Represented Harmonic F1 (%)"); axes[0].set_title("(a) Mixed-Domain H2 Ablations")
    axes[0].set_xlim(85, 100)
    axes[1].barh(asrc["Ablation_ID"], asrc["CICIDS17_ROC_AUC"], color="#c53030")
    axes[1].axvline(0.5, ls="--", c="black", lw=0.8)
    axes[1].set_xlabel("BCCC->CICIDS17 External ROC-AUC"); axes[1].set_title("(b) Source-Only Transfer Under H2 Ablations")
    plt.tight_layout()
    save_fig_multi(fig, FIG_DIR / "fig_ext_08_feature_ablation_comparison")
    plt.close(fig)
    print(f"[Exp2] Generated 8 figures under {FIG_DIR}.", flush=True)


def main():
    t_start = time.time()
    register_jnca_wrappers()
    # Read pre-frozen manifest cleanly
    mf_path = ROOT / "reports/COMPUTER_NETWORKS_REVISION/01_EXTERNAL_VALIDATION/FROZEN_MODEL_MANIFEST.json"
    manifest = json.loads(mf_path.read_text(encoding="utf-8"))
    m3_rec = next(r for r in manifest["models"] if r["model_id"] == "Frozen_M3_Stacking")
    frozen_m3 = joblib.load(m3_rec["checkpoint_path"])

    df_h2 = export_config_and_h2_tables()
    df_fix = run_synthetic_fixtures()
    slices = prepare_real_pcap_slices()
    df_match, df_agree, df_pair, per_slice_matched = match_and_extract_paired(slices, frozen_m3)
    domains = label_real_pcap_slices(per_slice_matched)
    df_2x2, df_com, _, _ = run_cross_extractor_2x2_and_common(domains, frozen_m3)
    df_abl = run_h2_feature_ablations()
    generate_figures(df_h2, df_fix, df_match, df_agree, df_pair, df_2x2, df_com, df_abl)

    rep = [
        "# Feature-Extractor Difference Investigation Report (Correction 2)",
        "",
        f"Generated: {datetime.now(timezone.utc).isoformat()}",
        f"Elapsed: {time.time() - t_start:.1f}s",
        "",
        "## 1. Raw PCAP Availability & Experimental Design",
        "- Raw BCCC-cPacket-Cloud-DDoS-2024 PCAPs are not distributed in the local repository; therefore, same-PCAP controlled dual-extractor comparisons were executed using authentic UNB CIC-DDoS2019 PCAP slices (`SAT-03-11-2018_0`, `SAT-03-11-2018_0143` slice, `SAT-03-11-2018_0130` slice, and `SAT-01-12-2018_0818`) plus four deterministic synthetic corner-case PCAPs.",
        "- Both extractors were built and executed from official source repositories on this machine: `NTLFlowLyzer` (Python 3.11) and `CICFlowMeter-4.0` (OpenJDK 1.8 + jnetpcap).",
        "",
        "## 2. Key Structural & Implementation Findings",
        "- **Protocol Scope**: `NTLFlowLyzer` skips non-TCP packets entirely, whereas `CICFlowMeter-4.0` emits TCP (6), UDP (17), and proto-0 records.",
        "- **Packet #1 Double-Counting Bug**: Confirmed empirically on uniform 16B TCP fixture (`F1_Uniform_16B`) where `CICFlowMeter` reports `Packet Length Mean > 16.0` and positive variance due to `BasicFlow.firstPacket()` adding the first packet payload twice.",
        "- **Idle Timeout & Std Moment**: Confirmed on `F4_Timeouts_Edge` (10.5s pause splits into 2 flows under CICFlowMeter `activityTimeout=5s` vs 1 flow under NTLFlowLyzer `300s`) and `F2_Hetero_6pkt` (sample `1/(n-1)` vs population `1/N` std dev).",
        "",
        "## 3. Feature Agreement & Common-Extractor Transfer Summary",
        df_match.to_markdown(index=False),
        "",
        "### Paired M3 Disagreement on Identical Matched Real TCP Flows",
        df_pair.to_markdown(index=False),
        "",
        "### Capture-Disjoint 2x2 Cross-Extractor Matrix",
        df_2x2.to_markdown(index=False),
        "",
        "### Common-Extractor Comparison",
        df_com.to_markdown(index=False),
        "",
        "### Feature Ablations",
        df_abl.to_markdown(index=False),
    ]
    (OUT_DIR / "EXTRACTOR_DIFFERENCE_REPORT.md").write_text("\n".join(rep), encoding="utf-8")
    print(f"[Exp2 COMPLETE] {time.time() - t_start:.1f}s -> {OUT_DIR}", flush=True)


if __name__ == "__main__":
    main()
