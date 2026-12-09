# Manuscript & Public Release Policy

**Title:** *Beyond Random Splits: An Empirical Study of Cross-Dataset Generalisation and Robustness in Machine Learning-Based DDoS Detection*  
**Target Journal:** *Journal of Network and Computer Applications* (Elsevier) — *Prepared for submission (not yet published or accepted).*

**Authors:**  
Muyo T. Vadeo, Amuluru Bhavana, Bolla Umanjali, Karthik N., Vaani V.  
Department of Computer Science and Engineering, National Institute of Technology Puducherry, Karaikal, India.

## Public Highlights (`<= 85` characters each)
- Audits reproducibility across BCCC-2024, CICIDS2017 (2.83M), and CIC-DDoS2019.
- Vector (72.82%) and host-pair (97.97%) overlaps explain high random-split scores.
- Ablations confirm 40-feature 0.2987 AUC reflects OOD meta-learning, not label flips.
- Cluster resampling widens 95% intervals from 0.44 pp (row i.i.d.) to 23.64 pp.
- Source jitter (G5) lifts corrupted harmonic F1 by +10.91 pp on represented domains.

## Public vs. Non-Public Materials
This directory and the public repository provide all verified source code, configurations, CSV/JSON metrics (`../results/`), 13 publication figures (`../figures/`), LaTeX tables, and technical traceability guides (`../docs/`). Confidential reviewer correspondence, cover letters, author checklists, and pre-submission full manuscript PDFs are intentionally excluded from Git tracking pending journal editorial processes.
