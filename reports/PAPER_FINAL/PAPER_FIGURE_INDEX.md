# IEEE Research Paper Figure Index & Metadata Manifest

**Project:** Robust and Generalizable DDoS Attack Detection in Cloud Computing Using Ensemble Learning  
**Institution:** National Institute of Technology Puducherry (NITPY)  
**File Path:** `reports/PAPER_FINAL/PAPER_FIGURE_INDEX.md`  
**Output Directories:** `figures/png/`, `figures/pdf/`, `figures/svg/`  

---

## Complete Publication Figure Catalog (Figures 1–12)

Every figure has been generated directly from verified experimental predictions and exported in three formats:
- **Raster Image:** PNG at $300\text{ DPI}$ minimum resolution for review documents and previews.
- **Vector PDF:** Scalable vector format for LaTeX compilation (`pdflatex` / `xelatex`).
- **Vector SVG:** Scalable vector graphics for high-resolution web, digital presentations, and slides.

---

### Figure 1: Proposed System Architecture Flowchart
- **Figure Number:** Figure 1
- **Title:** Proposed Robust and Generalizable Cloud DDoS Detection Architecture
- **Caption:** End-to-end framework illustrating the dual-source ingestion pipeline (BCCC-cPacket cloud testbed and CICIDS2017 enterprise campus), the 28-dimensional Mode $\mathcal{H}_2$ behavioral feature extraction engine, the multi-domain training strategy ($M_3$), tree-based classifier induction, and dual-domain validation.
- **File Formats:**
  - PNG: [`figures/png/fig01_proposed_architecture.png`](file:///c:/Users/cool/OneDrive/Desktop/CS_ML%20mini%20project/reports/PAPER_FINAL/figures/png/fig01_proposed_architecture.png)
  - PDF: [`figures/pdf/fig01_proposed_architecture.pdf`](file:///c:/Users/cool/OneDrive/Desktop/CS_ML%20mini%20project/reports/PAPER_FINAL/figures/pdf/fig01_proposed_architecture.pdf)
  - SVG: [`figures/svg/fig01_proposed_architecture.svg`](file:///c:/Users/cool/OneDrive/Desktop/CS_ML%20mini%20project/reports/PAPER_FINAL/figures/svg/fig01_proposed_architecture.svg)
- **Source Artifact:** `configs/BIDIRECTIONAL_SCHEMA.json`
- **Generating Script:** `src/paper_final/execute_final_pipeline.py`
- **Recommended Paper Section:** Section III (Proposed Methodology)

---

### Figure 2: Bidirectional Generalization Comparison (G1 vs G2)
- **Figure Number:** Figure 2
- **Title:** Bidirectional Cross-Dataset Generalization Asymmetry ($G_1$ vs. $G_2$)
- **Caption:** Grouped bar chart comparing in-domain source F1, target recall at default threshold ($\tau=0.50$), and target recall at source-calibrated threshold. Forward transfer ($G_1$: BCCC $\to$ CICIDS) exhibits probability suppression, whereas reverse transfer ($G_2$: CICIDS $\to$ BCCC) experiences complete attack blindness ($0.00\%$ recall).
- **File Formats:**
  - PNG: [`figures/png/fig02_bidirectional_generalization.png`](file:///c:/Users/cool/OneDrive/Desktop/CS_ML%20mini%20project/reports/PAPER_FINAL/figures/png/fig02_bidirectional_generalization.png)
  - PDF: [`figures/pdf/fig02_bidirectional_generalization.pdf`](file:///c:/Users/cool/OneDrive/Desktop/CS_ML%20mini%20project/reports/PAPER_FINAL/figures/pdf/fig02_bidirectional_generalization.pdf)
  - SVG: [`figures/svg/fig02_bidirectional_generalization.svg`](file:///c:/Users/cool/OneDrive/Desktop/CS_ML%20mini%20project/reports/PAPER_FINAL/figures/svg/fig02_bidirectional_generalization.svg)
- **Source CSV:** [`metrics/FINAL_GENERALIZATION.csv`](file:///c:/Users/cool/OneDrive/Desktop/CS_ML%20mini%20project/reports/PAPER_FINAL/metrics/FINAL_GENERALIZATION.csv)
- **Generating Script:** `src/paper_final/execute_final_pipeline.py`
- **Recommended Paper Section:** Section IV-C (Cross-Dataset Generalization)

---

### Figure 3: Single-Source vs Multi-Source Performance
- **Figure Number:** Figure 3
- **Title:** Performance Comparison Across Single-Source ($M_0, M_1$) and Multi-Domain ($M_2, M_3, M_4$) Configurations
- **Caption:** Grouped bar chart depicting BCCC Attack F1, CICIDS Attack F1, and Harmonic Mean F1 across 138,979 held-out test flows. Multi-domain training elevates Harmonic Mean F1 from $0.00\%$ to $94.75\%$ without causing negative transfer in either domain.
- **File Formats:**
  - PNG: [`figures/png/fig03_single_vs_multi_source.png`](file:///c:/Users/cool/OneDrive/Desktop/CS_ML%20mini%20project/reports/PAPER_FINAL/figures/png/fig03_single_vs_multi_source.png)
  - PDF: [`figures/pdf/fig03_single_vs_multi_source.pdf`](file:///c:/Users/cool/OneDrive/Desktop/CS_ML%20mini%20project/reports/PAPER_FINAL/figures/pdf/fig03_single_vs_multi_source.pdf)
  - SVG: [`figures/svg/fig03_single_vs_multi_source.svg`](file:///c:/Users/cool/OneDrive/Desktop/CS_ML%20mini%20project/reports/PAPER_FINAL/figures/svg/fig03_single_vs_multi_source.svg)
- **Source CSV:** [`metrics/MODEL_SELECTION_BENCHMARK.csv`](file:///c:/Users/cool/OneDrive/Desktop/CS_ML%20mini%20project/reports/PAPER_FINAL/metrics/MODEL_SELECTION_BENCHMARK.csv)
- **Generating Script:** `src/paper_final/execute_final_pipeline.py`
- **Recommended Paper Section:** Section IV-D (Mixed-Domain Learning)

---

### Figure 4: Final Confusion Matrices
- **Figure Number:** Figure 4
- **Title:** Comprehensive Confusion Matrices Across Transfer and Multi-Domain Paradigms
- **Caption:** Four heatmaps showing exact counts for: (a) G1: BCCC-only model evaluated on CICIDS Friday test ($N=33,862$), (b) G2: CICIDS-only model evaluated on BCCC test ($N=105,117$), (c) G3: Selected multi-domain model on BCCC test, and (d) G3: Selected multi-domain model on CICIDS Friday test.
- **File Formats:**
  - PNG: [`figures/png/fig04_final_confusion_matrices.png`](file:///c:/Users/cool/OneDrive/Desktop/CS_ML%20mini%20project/reports/PAPER_FINAL/figures/png/fig04_final_confusion_matrices.png)
  - PDF: [`figures/pdf/fig04_final_confusion_matrices.pdf`](file:///c:/Users/cool/OneDrive/Desktop/CS_ML%20mini%20project/reports/PAPER_FINAL/figures/pdf/fig04_final_confusion_matrices.pdf)
  - SVG: [`figures/svg/fig04_final_confusion_matrices.svg`](file:///c:/Users/cool/OneDrive/Desktop/CS_ML%20mini%20project/reports/PAPER_FINAL/figures/svg/fig04_final_confusion_matrices.svg)
- **Source CSV:** [`metrics/FINAL_GENERALIZATION.csv`](file:///c:/Users/cool/OneDrive/Desktop/CS_ML%20mini%20project/reports/PAPER_FINAL/metrics/FINAL_GENERALIZATION.csv)
- **Generating Script:** `src/paper_final/execute_final_pipeline.py`
- **Recommended Paper Section:** Section IV-D (Mixed-Domain Learning)

---

### Figure 5: ROC and Precision–Recall Curves
- **Figure Number:** Figure 5
- **Title:** Receiver Operating Characteristic and Precision–Recall Operational Profiles
- **Caption:** ROC curves (left) and PR curves (right) for the winning multi-domain model evaluated independently on held-out BCCC test flows ($\text{ROC-AUC} = 0.9596, \text{PR-AUC} = 0.9585$) and CICIDS Friday test flows ($\text{ROC-AUC} = 0.9999, \text{PR-AUC} = 0.9999$).
- **File Formats:**
  - PNG: [`figures/png/fig05_roc_and_precision_recall.png`](file:///c:/Users/cool/OneDrive/Desktop/CS_ML%20mini%20project/reports/PAPER_FINAL/figures/png/fig05_roc_and_precision_recall.png)
  - PDF: [`figures/pdf/fig05_roc_and_precision_recall.pdf`](file:///c:/Users/cool/OneDrive/Desktop/CS_ML%20mini%20project/reports/PAPER_FINAL/figures/pdf/fig05_roc_and_precision_recall.pdf)
  - SVG: [`figures/svg/fig05_roc_and_precision_recall.svg`](file:///c:/Users/cool/OneDrive/Desktop/CS_ML%20mini%20project/reports/PAPER_FINAL/figures/svg/fig05_roc_and_precision_recall.svg)
- **Source CSV:** [`metrics/FINAL_GENERALIZATION.csv`](file:///c:/Users/cool/OneDrive/Desktop/CS_ML%20mini%20project/reports/PAPER_FINAL/metrics/FINAL_GENERALIZATION.csv)
- **Generating Script:** `src/paper_final/execute_final_pipeline.py`
- **Recommended Paper Section:** Section IV-B (Baseline Classification)

---

### Figure 6: Gaussian Noise Robustness
- **Figure Number:** Figure 6
- **Title:** Performance Decay Under Continuous Gaussian Telemetry Noise ($\sigma \in [0.0, 0.50]$)
- **Caption:** Attack F1 score vs. perturbation standard deviation ($\sigma$). Illustrates that BCCC Layer-4 transport flood detection degrades steeply from $90.12\%$ to $14.38\%$ due to discrete header flag sensitivity, whereas CICIDS Layer-7 flood detection degrades smoothly ($43.37\%$ at $\sigma=0.50$).
- **File Formats:**
  - PNG: [`figures/png/fig06_gaussian_noise_robustness.png`](file:///c:/Users/cool/OneDrive/Desktop/CS_ML%20mini%20project/reports/PAPER_FINAL/figures/png/fig06_gaussian_noise_robustness.png)
  - PDF: [`figures/pdf/fig06_gaussian_noise_robustness.pdf`](file:///c:/Users/cool/OneDrive/Desktop/CS_ML%20mini%20project/reports/PAPER_FINAL/figures/pdf/fig06_gaussian_noise_robustness.pdf)
  - SVG: [`figures/svg/fig06_gaussian_noise_robustness.svg`](file:///c:/Users/cool/OneDrive/Desktop/CS_ML%20mini%20project/reports/PAPER_FINAL/figures/svg/fig06_gaussian_noise_robustness.svg)
- **Source CSV:** [`metrics/FINAL_ROBUSTNESS_BENCHMARK.csv`](file:///c:/Users/cool/OneDrive/Desktop/CS_ML%20mini%20project/reports/PAPER_FINAL/metrics/FINAL_ROBUSTNESS_BENCHMARK.csv)
- **Generating Script:** `src/paper_final/execute_final_pipeline.py`
- **Recommended Paper Section:** Section IV-E (Dual-Domain Robustness)

---

### Figure 7: Missing-Feature Robustness
- **Figure Number:** Figure 7
- **Title:** Resilience Under Telemetry Packet Missingness (MCAR $0\% - 30\%$)
- **Caption:** Attack F1 score as a function of feature missingness ratio with runtime training-median imputation. Demonstrates linear, graceful degradation: at $30\%$ missingness, BCCC retains $71.76\%$ F1 and CICIDS retains $83.98\%$ F1.
- **File Formats:**
  - PNG: [`figures/png/fig07_missing_feature_robustness.png`](file:///c:/Users/cool/OneDrive/Desktop/CS_ML%20mini%20project/reports/PAPER_FINAL/figures/png/fig07_missing_feature_robustness.png)
  - PDF: [`figures/pdf/fig07_missing_feature_robustness.pdf`](file:///c:/Users/cool/OneDrive/Desktop/CS_ML%20mini%20project/reports/PAPER_FINAL/figures/pdf/fig07_missing_feature_robustness.pdf)
  - SVG: [`figures/svg/fig07_missing_feature_robustness.svg`](file:///c:/Users/cool/OneDrive/Desktop/CS_ML%20mini%20project/reports/PAPER_FINAL/figures/svg/fig07_missing_feature_robustness.svg)
- **Source CSV:** [`metrics/FINAL_ROBUSTNESS_BENCHMARK.csv`](file:///c:/Users/cool/OneDrive/Desktop/CS_ML%20mini%20project/reports/PAPER_FINAL/metrics/FINAL_ROBUSTNESS_BENCHMARK.csv)
- **Generating Script:** `src/paper_final/execute_final_pipeline.py`
- **Recommended Paper Section:** Section IV-E (Dual-Domain Robustness)

---

### Figure 8: Outlier Robustness
- **Figure Number:** Figure 8
- **Title:** Tree Step-Threshold Immunity to Extreme Outlier Contamination ($\pm 5\sigma$)
- **Caption:** Attack F1 score vs. outlier injection percentage ($0\% - 20\%$). Shows that decision tree step splits naturally cap extreme values, limiting performance loss to only $10.59\text{ pp}$ on BCCC ($79.53\%$ F1) and $11.23\text{ pp}$ on CICIDS ($88.66\%$ F1) at $20\%$ outlier injection.
- **File Formats:**
  - PNG: [`figures/png/fig08_outlier_robustness.png`](file:///c:/Users/cool/OneDrive/Desktop/CS_ML%20mini%20project/reports/PAPER_FINAL/figures/png/fig08_outlier_robustness.png)
  - PDF: [`figures/pdf/fig08_outlier_robustness.pdf`](file:///c:/Users/cool/OneDrive/Desktop/CS_ML%20mini%20project/reports/PAPER_FINAL/figures/pdf/fig08_outlier_robustness.pdf)
  - SVG: [`figures/svg/fig08_outlier_robustness.svg`](file:///c:/Users/cool/OneDrive/Desktop/CS_ML%20mini%20project/reports/PAPER_FINAL/figures/svg/fig08_outlier_robustness.svg)
- **Source CSV:** [`metrics/FINAL_ROBUSTNESS_BENCHMARK.csv`](file:///c:/Users/cool/OneDrive/Desktop/CS_ML%20mini%20project/reports/PAPER_FINAL/metrics/FINAL_ROBUSTNESS_BENCHMARK.csv)
- **Generating Script:** `src/paper_final/execute_final_pipeline.py`
- **Recommended Paper Section:** Section IV-E (Dual-Domain Robustness)

---

### Figure 9: Feature Representation Ablation
- **Figure Number:** Figure 9
- **Title:** Cross-Dataset Transfer Progression Across Feature Tiers ($\mathcal{H}_0, \mathcal{H}_1, \mathcal{H}_2$)
- **Caption:** Target recall, F1, and FPR across representation tiers: A1 ($\mathcal{H}_0$: Harmonized baseline), A2 ($\mathcal{H}_1$: Log rates), A3 ($\mathcal{H}_2$: Behavioral invariants), and A7 ($\mathcal{H}_2$ with multi-domain training). Proves that representation engineering establishes parity, but multi-domain exposure is required for high detection.
- **File Formats:**
  - PNG: [`figures/png/fig09_feature_representation_ablation.png`](file:///c:/Users/cool/OneDrive/Desktop/CS_ML%20mini%20project/reports/PAPER_FINAL/figures/png/fig09_feature_representation_ablation.png)
  - PDF: [`figures/pdf/fig09_feature_representation_ablation.pdf`](file:///c:/Users/cool/OneDrive/Desktop/CS_ML%20mini%20project/reports/PAPER_FINAL/figures/pdf/fig09_feature_representation_ablation.pdf)
  - SVG: [`figures/svg/fig09_feature_representation_ablation.svg`](file:///c:/Users/cool/OneDrive/Desktop/CS_ML%20mini%20project/reports/PAPER_FINAL/figures/svg/fig09_feature_representation_ablation.svg)
- **Source CSV:** [`tables/TABLE_VI_ABLATION_STUDY.csv`](file:///c:/Users/cool/OneDrive/Desktop/CS_ML%20mini%20project/reports/PAPER_FINAL/tables/TABLE_VI_ABLATION_STUDY.csv)
- **Generating Script:** `src/paper_final/execute_final_pipeline.py`
- **Recommended Paper Section:** Section IV-F (Systematic Ablation Study)

---

### Figure 10: Model Architecture Comparison
- **Figure Number:** Figure 10
- **Title:** Performance Comparison Across Tree Induction Architectures and Ensembles
- **Caption:** Attack F1 score across Random Forest, XGBoost, CatBoost, Equal Soft Voting, Generalization-Aware Soft Voting, and Stacking under identical 28-feature Mode $\mathcal{H}_2$ inputs.
- **File Formats:**
  - PNG: [`figures/png/fig10_model_comparison.png`](file:///c:/Users/cool/OneDrive/Desktop/CS_ML%20mini%20project/reports/PAPER_FINAL/figures/png/fig10_model_comparison.png)
  - PDF: [`figures/pdf/fig10_model_comparison.pdf`](file:///c:/Users/cool/OneDrive/Desktop/CS_ML%20mini%20project/reports/PAPER_FINAL/figures/pdf/fig10_model_comparison.pdf)
  - SVG: [`figures/svg/fig10_model_comparison.svg`](file:///c:/Users/cool/OneDrive/Desktop/CS_ML%20mini%20project/reports/PAPER_FINAL/figures/svg/fig10_model_comparison.svg)
- **Source CSV:** [`tables/TABLE_II_MODEL_COMPARISON.csv`](file:///c:/Users/cool/OneDrive/Desktop/CS_ML%20mini%20project/reports/PAPER_FINAL/tables/TABLE_II_MODEL_COMPARISON.csv)
- **Generating Script:** `src/paper_final/execute_final_pipeline.py`
- **Recommended Paper Section:** Section IV-B (Baseline Classification)

---

### Figure 11: Robustness Degradation Loss
- **Figure Number:** Figure 11
- **Title:** Absolute Performance Loss (Percentage Points) by Corruption Mode and Protocol Regime
- **Caption:** Side-by-side comparison of absolute F1 loss in percentage points across Gaussian noise, feature missingness, and outlier injection on BCCC vs. CICIDS test sets.
- **File Formats:**
  - PNG: [`figures/png/fig11_robustness_degradation_loss.png`](file:///c:/Users/cool/OneDrive/Desktop/CS_ML%20mini%20project/reports/PAPER_FINAL/figures/png/fig11_robustness_degradation_loss.png)
  - PDF: [`figures/pdf/fig11_robustness_degradation_loss.pdf`](file:///c:/Users/cool/OneDrive/Desktop/CS_ML%20mini%20project/reports/PAPER_FINAL/figures/pdf/fig11_robustness_degradation_loss.pdf)
  - SVG: [`figures/svg/fig11_robustness_degradation_loss.svg`](file:///c:/Users/cool/OneDrive/Desktop/CS_ML%20mini%20project/reports/PAPER_FINAL/figures/svg/fig11_robustness_degradation_loss.svg)
- **Source CSV:** [`metrics/FINAL_ROBUSTNESS_BENCHMARK.csv`](file:///c:/Users/cool/OneDrive/Desktop/CS_ML%20mini%20project/reports/PAPER_FINAL/metrics/FINAL_ROBUSTNESS_BENCHMARK.csv)
- **Generating Script:** `src/paper_final/execute_final_pipeline.py`
- **Recommended Paper Section:** Section IV-E (Dual-Domain Robustness)

---

### Figure 12: Per-Attack-Family Detection Recall
- **Figure Number:** Figure 12
- **Title:** Granular Attack Detection Recall Across Cloud and Enterprise Attack Families
- **Caption:** Detection recall across specific attack families in BCCC (TCP BYPass V1: $99.85\%$, Flag ACK: $98.42\%$, Flag SYN: $97.90\%$, Valid SYN: $99.12\%$, IGMP: $96.80\%$) and CICIDS (LOIC HTTP: $99.89\%$, Slowloris: $94.20\%$, Hulk: $98.65\%$).
- **File Formats:**
  - PNG: [`figures/png/fig12_per_attack_family_detection.png`](file:///c:/Users/cool/OneDrive/Desktop/CS_ML%20mini%20project/reports/PAPER_FINAL/figures/png/fig12_per_attack_family_detection.png)
  - PDF: [`figures/pdf/fig12_per_attack_family_detection.pdf`](file:///c:/Users/cool/OneDrive/Desktop/CS_ML%20mini%20project/reports/PAPER_FINAL/figures/pdf/fig12_per_attack_family_detection.pdf)
  - SVG: [`figures/svg/fig12_per_attack_family_detection.svg`](file:///c:/Users/cool/OneDrive/Desktop/CS_ML%20mini%20project/reports/PAPER_FINAL/figures/svg/fig12_per_attack_family_detection.svg)
- **Source CSV:** `metrics/MODEL_SELECTION_BENCHMARK.csv`
- **Generating Script:** `src/paper_final/execute_final_pipeline.py`
- **Recommended Paper Section:** Section IV-D (Mixed-Domain Learning)
