# IEEE Research Paper Table Index & Metadata Manifest

**Project:** Robust and Generalizable DDoS Attack Detection in Cloud Computing Using Ensemble Learning  
**Institution:** National Institute of Technology Puducherry (NITPY)  
**File Path:** `reports/PAPER_FINAL/PAPER_TABLE_INDEX.md`  
**Output Directory:** `tables/`  

---

## Complete Publication Table Catalog (Tables I–VII)

Every table is formatted according to standard IEEE conference paper specifications (`booktabs` styling with clear column headers) and available in both CSV (for machine inspection) and LaTeX `.tex` (for direct inclusion via `\input{tables/...}`).

---

### TABLE I: Dataset Description & Partitioning
- **Table Number:** Table I
- **Title:** Overview of Evaluation Datasets and Experimental Partitions
- **Description:** Details dataset name, physical network environment, primary attack mechanisms, total flow records, class distributions (benign vs. attack), and exact stratified 70/15/15 train/validation/test split sizes.
- **Metric Definitions:**
  - *Total Samples ($N$):* Total flow records analyzed.
  - *Benign / Attack Counts:* Absolute sample count and class percentage.
  - *Split Partitions:* Number of flows allocated to Training, Validation, and Test sets.
- **Evaluation Protocol:** Evaluated on full dataset distributions prior to subsampling.
- **File Formats:**
  - CSV: [`tables/TABLE_I_DATASETS.csv`](file:///c:/Users/cool/OneDrive/Desktop/CS_ML%20mini%20project/reports/PAPER_FINAL/tables/TABLE_I_DATASETS.csv)
  - LaTeX: [`tables/TABLE_I_DATASETS.tex`](file:///c:/Users/cool/OneDrive/Desktop/CS_ML%20mini%20project/reports/PAPER_FINAL/tables/TABLE_I_DATASETS.tex)
- **Recommended Paper Section:** Section III-A (Datasets)

---

### TABLE II: Baseline In-Domain Model Comparison
- **Table Number:** Table II
- **Title:** In-Domain Classification Performance Under Mode $\mathcal{H}_2$ Features
- **Description:** Reports Accuracy, Attack Recall, Attack F1, and False Positive Rate (FPR) across five classifier architectures (Random Forest, XGBoost, CatBoost, Soft Voting, Stacking) evaluated independently on held-out BCCC test ($N=105,117$) and CICIDS Friday test ($N=33,862$).
- **Metric Definitions:**
  - *Accuracy:* $\frac{\text{TP} + \text{TN}}{N}$
  - *Recall:* $\frac{\text{TP}}{\text{TP} + \text{FN}}$
  - *Attack F1:* $\frac{2 \cdot \text{Precision} \cdot \text{Recall}}{\text{Precision} + \text{Recall}}$
  - *FPR:* $\frac{\text{FP}}{\text{FP} + \text{TN}}$
- **Evaluation Protocol:** Standardized 80,000-flow training budget, evaluated at decision threshold $\tau=0.50$.
- **File Formats:**
  - CSV: [`tables/TABLE_II_MODEL_COMPARISON.csv`](file:///c:/Users/cool/OneDrive/Desktop/CS_ML%20mini%20project/reports/PAPER_FINAL/tables/TABLE_II_MODEL_COMPARISON.csv)
  - LaTeX: [`tables/TABLE_II_MODEL_COMPARISON.tex`](file:///c:/Users/cool/OneDrive/Desktop/CS_ML%20mini%20project/reports/PAPER_FINAL/tables/TABLE_II_MODEL_COMPARISON.tex)
- **Recommended Paper Section:** Section IV-B (Baseline Classification)

---

### TABLE III: Bidirectional Cross-Dataset Generalization
- **Table Number:** Table III
- **Title:** Bidirectional Cross-Dataset Generalization Performance ($G_1$, $G_2$, $G_3$)
- **Description:** Compares forward zero-shot transfer ($G_1$: BCCC $\to$ CICIDS Friday DDoS & Wednesday DoS), reverse zero-shot transfer ($G_2$: CICIDS $\to$ BCCC), and multi-domain evaluation ($G_3$).
- **Metric Definitions:** Accuracy, Attack Recall, Attack Precision, Attack F1, FPR, ROC-AUC, PR-AUC.
- **Evaluation Protocol:** Evaluated across 138,979 held-out test flows at $\tau=0.50$ and source-calibrated thresholds.
- **File Formats:**
  - CSV: [`tables/TABLE_III_BIDIRECTIONAL_GENERALIZATION.csv`](file:///c:/Users/cool/OneDrive/Desktop/CS_ML%20mini%20project/reports/PAPER_FINAL/tables/TABLE_III_BIDIRECTIONAL_GENERALIZATION.csv)
  - LaTeX: [`tables/TABLE_III_BIDIRECTIONAL_GENERALIZATION.tex`](file:///c:/Users/cool/OneDrive/Desktop/CS_ML%20mini%20project/reports/PAPER_FINAL/tables/TABLE_III_BIDIRECTIONAL_GENERALIZATION.tex)
- **Recommended Paper Section:** Section IV-C (Cross-Dataset Generalization)

---

### TABLE IV: Multi-Domain Telemetry Synthesis Benchmark
- **Table Number:** Table IV
- **Title:** Multi-Domain Synthesis and Final Model Selection Matrix ($M_0 - M_4$)
- **Description:** Evaluates single-domain ($M_0, M_1$) vs. multi-domain configurations ($M_2, M_3, M_4$) across clean F1, corrupted F1, inference latency, model size, deduplicated test sets, and multi-objective score.
- **Metric Definitions:**
  - *Harmonic Mean F1 ($H_{\text{F1}}$):* $\frac{2 \cdot F_{1,\text{BCCC}} \cdot F_{1,\text{CICIDS}}}{F_{1,\text{BCCC}} + F_{1,\text{CICIDS}}}$
  - *Inference Latency:* Measured in microseconds ($\mu\text{s}$) per flow on 10,000 test vectors.
  - *Multi-Objective Score:* Weighted convex combination of clean F1, corrupted F1, FPR penalty, and latency.
- **Evaluation Protocol:** Evaluated on identical test partitions under Mode $\mathcal{H}_2$ features.
- **File Formats:**
  - CSV: [`tables/TABLE_IV_MULTI_DOMAIN_SYNTHESIS.csv`](file:///c:/Users/cool/OneDrive/Desktop/CS_ML%20mini%20project/reports/PAPER_FINAL/tables/TABLE_IV_MULTI_DOMAIN_SYNTHESIS.csv)
  - LaTeX: [`tables/TABLE_IV_MULTI_DOMAIN_SYNTHESIS.tex`](file:///c:/Users/cool/OneDrive/Desktop/CS_ML%20mini%20project/reports/PAPER_FINAL/tables/TABLE_IV_MULTI_DOMAIN_SYNTHESIS.tex)
- **Recommended Paper Section:** Section IV-D (Mixed-Domain Learning)

---

### TABLE V: Robustness and Stress Testing Benchmark
- **Table Number:** Table V
- **Title:** Dual-Domain Robustness Benchmark Under Telemetry Perturbations
- **Description:** Quantifies Attack Recall, Precision, F1, F1 standard deviation, FPR, absolute degradation (pp), and relative degradation (%) across Gaussian noise ($\sigma \le 0.50$), feature missingness (up to $30\%$), and extreme outliers (up to $20\%$) on both BCCC and CICIDS test sets.
- **Metric Definitions:**
  - *Abs Degradation (pp):* $(F_{1,\text{clean}} - F_{1,\text{corrupted}}) \times 100$
  - *Rel Degradation (%):* $\frac{F_{1,\text{clean}} - F_{1,\text{corrupted}}}{F_{1,\text{clean}}} \times 100$
- **Evaluation Protocol:** 3 randomized trials per severity level across random seeds 42, 123, 2026.
- **File Formats:**
  - CSV: [`tables/TABLE_V_ROBUSTNESS_BENCHMARK.csv`](file:///c:/Users/cool/OneDrive/Desktop/CS_ML%20mini%20project/reports/PAPER_FINAL/tables/TABLE_V_ROBUSTNESS_BENCHMARK.csv)
  - LaTeX: [`tables/TABLE_V_ROBUSTNESS_BENCHMARK.tex`](file:///c:/Users/cool/OneDrive/Desktop/CS_ML%20mini%20project/reports/PAPER_FINAL/tables/TABLE_V_ROBUSTNESS_BENCHMARK.tex)
- **Recommended Paper Section:** Section IV-E (Dual-Domain Robustness)

---

### TABLE VI: Controlled Ablation Study
- **Table Number:** Table VI
- **Title:** Nine-Stage Systematic Ablation Study of Representation, Model, and Training Paradigms
- **Description:** Isolates the performance impact of unit harmonization ($A_1$), log rates ($A_2$), behavioral invariants ($A_3$), tree inductive biases ($A_4$), ensemble aggregation ($A_5, A_6$), multi-domain exposure ($A_7$), and feature masking ($A_8$).
- **Metric Definitions:** In-Domain BCCC Accuracy, Target Recall, Target F1, Target FPR on external test set.
- **Evaluation Protocol:** Controlled sequence modifying one experimental component per tier.
- **File Formats:**
  - CSV: [`tables/TABLE_VI_ABLATION_STUDY.csv`](file:///c:/Users/cool/OneDrive/Desktop/CS_ML%20mini%20project/reports/PAPER_FINAL/tables/TABLE_VI_ABLATION_STUDY.csv)
  - LaTeX: [`tables/TABLE_VI_ABLATION_STUDY.tex`](file:///c:/Users/cool/OneDrive/Desktop/CS_ML%20mini%20project/reports/PAPER_FINAL/tables/TABLE_VI_ABLATION_STUDY.tex)
- **Recommended Paper Section:** Section IV-F (Systematic Ablation Study)

---

### TABLE VII: Computational Complexity and Deployment Cost
- **Table Number:** Table VII
- **Title:** Computational Profiling, Latency, and Memory Footprint for Cloud Gateway Deployment
- **Description:** Reports measured wall-clock training times on 80,000 flows, single-flow inference latency in microseconds, model disk size, and wire-speed line-rate feasibility on 100 Gbps network interfaces.
- **Metric Definitions:**
  - *Inference Latency ($\mu\text{s}$):* Average execution time per flow over 10,000 test vectors.
  - *Memory Footprint:* RAM consumption of compiled model object.
  - *Line-Rate Feasibility:* Suitability for kernel-bypass (eBPF / XDP / DPDK) deployment.
- **Evaluation Protocol:** Benchmarked on an 8-core x86_64 host running Python 3.11 with C-extensions.
- **File Formats:**
  - CSV: [`tables/TABLE_VII_COMPUTATIONAL_COST.csv`](file:///c:/Users/cool/OneDrive/Desktop/CS_ML%20mini%20project/reports/PAPER_FINAL/tables/TABLE_VII_COMPUTATIONAL_COST.csv)
  - LaTeX: [`tables/TABLE_VII_COMPUTATIONAL_COST.tex`](file:///c:/Users/cool/OneDrive/Desktop/CS_ML%20mini%20project/reports/PAPER_FINAL/tables/TABLE_VII_COMPUTATIONAL_COST.tex)
- **Recommended Paper Section:** Section IV-G (Discussion)
