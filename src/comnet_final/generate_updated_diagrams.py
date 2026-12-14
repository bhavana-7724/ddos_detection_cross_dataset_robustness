"""Regenerate up-to-date fig01_experimental_architecture.pdf and Graphical_Abstract.pdf for Computer Networks."""

from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch


def _box(ax, x, y, w, h, title, bullets, fc, ec, title_c):
    p = FancyBboxPatch(
        (x, y), w, h,
        boxstyle="round,pad=0.015,rounding_size=0.025",
        facecolor=fc, edgecolor=ec, linewidth=1.8,
    )
    ax.add_patch(p)
    ax.text(
        x + w / 2, y + h - 0.042, title,
        ha="center", va="top", fontsize=9.1, fontweight="bold", color=title_c, family="serif",
    )
    body = "\n".join(bullets)
    ax.text(
        x + 0.014, y + h - 0.092, body,
        ha="left", va="top", fontsize=7.8, color="#1f2937", family="sans-serif", linespacing=1.40,
    )


def build_fig01_architecture(out_pdf: Path):
    fig, ax = plt.subplots(figsize=(12.2, 5.4))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    ax.text(
        0.5, 0.965,
        "Protocol-Separated Verification & Blind Evaluation Architecture (Computer Networks)",
        ha="center", va="top", fontsize=12.5, fontweight="bold", color="#111827", family="serif",
    )

    _box(
        ax, 0.02, 0.52, 0.295, 0.37,
        "1. Source & Hydrated Legacy Audit",
        [
            "- BCCC-2024: 700,774 flows (NTLFlowLyzer)",
            "  * 22/22 hydrated pickles (SHA-256 exact)",
            "  * 3-Class Stacking = 94.4205% bit-exact",
            "- 40-Feat -> CICIDS17 (2.83M): AUC 0.2987",
            "- CICIDS17 Fri DDoS: 225,745 (1 attack pair)",
        ],
        fc="#eef5fb", ec="#1e4e79", title_c="#1e4e79",
    )
    _box(
        ax, 0.352, 0.52, 0.295, 0.37,
        "2. H2 Alignment & Dual-Extractor PCAPs",
        [
            "- 28 H2 features (dur us->s floor 1e-4 s)",
            "- Source builds: NTLFlowLyzer d99cd53",
            "  vs. CICFlowMeter-4.0 98a5eba",
            "- 8.78M neg FwdHdr rows audited in DDoS19",
            "- Same-PCAP: 4 fixtures + 5 real traces",
        ],
        fc="#eef5fb", ec="#1e4e79", title_c="#1e4e79",
    )
    _box(
        ax, 0.685, 0.52, 0.295, 0.37,
        "3. Expanded & Pre-Frozen Blind Targets",
        [
            "- Freeze SHA-256 lock BEFORE label access",
            "- Prev 2-File Dev Set: 916,859 (non-blind)",
            "- Expanded CIC-DDoS2019: 18 files (70.43M)",
            "- Blind IDS2018 DoS/DDoS: 3.15M (AWS)",
            "- BruteForce Negative Ctrl: 1.05M (AWS)",
        ],
        fc="#fdf3e7", ec="#b45309", title_c="#b45309",
    )

    _box(
        ax, 0.02, 0.11, 0.295, 0.35,
        "4. Strict Splits & Dependence Checks",
        [
            "- S0 Random vs S1 Vector-Disjoint (0.20 cliff)",
            "- S2 Host-Pair Disjoint (BCCC: 66.08% Stack)",
            "- S3 Forward Chronological (63.57% F1)",
            "- S4 Day-4 Holdout (5 unseen attacks)",
            "- 1,000x Cluster & Time-Block Bounds",
        ],
        fc="#eef7ee", ec="#166534", title_c="#166534",
    )
    _box(
        ax, 0.352, 0.11, 0.295, 0.35,
        "5. Mixed M3 Lock & Stress Training",
        [
            "- Balanced M3 Pool (20k x 4 cells = 80k)",
            "- Frozen M3 tau*=0.80 (Rep H-F1 = 94.96%)",
            "- 9 Baselines + 6 Imbalance + Calib ECE",
            "- G5 Source Jitter (seed 77, 160k) & G7",
            "- Grouped-OOF Twin Leakage Check",
        ],
        fc="#eef7ee", ec="#166534", title_c="#166534",
    )
    _box(
        ax, 0.685, 0.11, 0.295, 0.35,
        "6. Held-Out Multi-Seed Diagnostics",
        [
            "- 18 verified stress conditions x 3 seeds",
            "- 100%-pop exact AUC/AP on Prev & Blind",
            "- 2x2 Cross-Extractor & NTL-External Check",
            "- KS/PSI Covariate & TreeSHAP Inversion",
            "- External Third-Party Repro: PENDING",
        ],
        fc="#fcefef", ec="#991b1b", title_c="#991b1b",
    )

    # Arrows
    akw = dict(arrowstyle="->,head_width=0.25,head_length=0.25", lw=1.6, color="#374151")
    ax.annotate("", xy=(0.348, 0.70), xytext=(0.318, 0.70), arrowprops=akw)
    ax.annotate("", xy=(0.681, 0.70), xytext=(0.651, 0.70), arrowprops=akw)
    ax.annotate("", xy=(0.167, 0.468), xytext=(0.167, 0.514), arrowprops=akw)
    ax.annotate("", xy=(0.500, 0.468), xytext=(0.500, 0.514), arrowprops=akw)
    ax.annotate("", xy=(0.832, 0.468), xytext=(0.832, 0.514), arrowprops=akw)
    ax.annotate("", xy=(0.348, 0.28), xytext=(0.318, 0.28), arrowprops=akw)
    ax.annotate("", xy=(0.681, 0.28), xytext=(0.651, 0.28), arrowprops=akw)

    foot = FancyBboxPatch((0.02, 0.012), 0.96, 0.068, boxstyle="round,pad=0.008,rounding_size=0.015",
                          facecolor="#f3f4f6", edgecolor="#4b5563", linewidth=1.2)
    ax.add_patch(foot)
    ax.text(
        0.5, 0.046,
        "Authoritative 150-Row Master Registry: Preserves Historical Track, Strict Splits,\n"
        "Extractor Audits, Pre-Frozen Blind Evaluations & Grouped-OOF Sensitivity Checks",
        ha="center", va="center", fontsize=8.1, fontweight="medium", color="#111827", family="serif", linespacing=1.35,
    )

    out_pdf.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_pdf, bbox_inches="tight", dpi=200)
    plt.close(fig)


def build_graphical_abstract(out_pdf: Path):
    fig, ax = plt.subplots(figsize=(11.8, 4.5))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    _box(
        ax, 0.02, 0.24, 0.295, 0.70,
        "1. Corpus & Extractor Audits",
        [
            "- BCCC-2024 (700,774; NTLFlowLyzer)",
            "- CICIDS2017 (2.83M; Fri 225,745)",
            "- CIC-DDoS2019 (70.43M; 18 files)",
            "- Blind IDS2018 (3.15M DoS + 1.05M Ctrl)",
            "- Source NTLFlowLyzer vs CFM-4.0 PCAPs",
        ],
        fc="#eef5fb", ec="#1e4e79", title_c="#1e4e79",
    )
    _box(
        ax, 0.352, 0.24, 0.295, 0.70,
        "2. Forensic & Split Diagnostics",
        [
            "- 22/22 Checkpoints Bit-Exact (94.42%)",
            "- 40F AUC 0.2987 (XGB Inv + Meta-LR)",
            "- Recurrence: 74.1% vec | 98.0% host pair",
            "- Pre-Frozen Blind IDS2018 Evaluation",
            "- 18-Stress Noise & Grouped-OOF Check",
        ],
        fc="#eef7ee", ec="#166534", title_c="#166534",
    )
    _box(
        ax, 0.685, 0.24, 0.295, 0.70,
        "3. Key Empirical Findings",
        [
            "- Rep H-F1 94.96% -> Chrono 63.57%",
            "- Ext Recall: 0.18% (19) | 10.42% (18)",
            "- 2x2 Extractor Shift (-36 pp) & Same-Tool",
            "  NTLFlowLyzer External Recall Still 0.47%",
            "- G5 Cuts Noise Drop 69.54% (90.00%)",
        ],
        fc="#fdf3e7", ec="#b45309", title_c="#b45309",
    )

    akw = dict(arrowstyle="->,head_width=0.25,head_length=0.25", lw=1.8, color="#374151")
    ax.annotate("", xy=(0.348, 0.59), xytext=(0.318, 0.59), arrowprops=akw)
    ax.annotate("", xy=(0.681, 0.59), xytext=(0.651, 0.59), arrowprops=akw)

    foot = FancyBboxPatch((0.02, 0.02), 0.96, 0.165, boxstyle="round,pad=0.01,rounding_size=0.02",
                          facecolor="#f3f4f6", edgecolor="#4b5563", linewidth=1.3)
    ax.add_patch(foot)
    ax.text(
        0.5, 0.102,
        "Core Finding: High in-domain DDoS accuracy masks severe split dependence and collapses zero-shot across\n"
        "unseen campaigns (0.18%-10.42% recall), even under identical NTLFlowLyzer PCAP extraction (0.47%).\n"
        "Source jitter (G5) cuts local telemetry corruption degradation by 69.54% (grouped-OOF verified).",
        ha="center", va="center", fontsize=7.8, fontweight="bold", color="#111827", family="serif", linespacing=1.38,
    )

    out_pdf.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_pdf, bbox_inches="tight", dpi=200)
    plt.close(fig)
