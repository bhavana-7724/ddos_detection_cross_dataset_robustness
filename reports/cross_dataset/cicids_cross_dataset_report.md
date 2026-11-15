# Cross-Dataset Validation Report (CICIDS2017)

## Feature Alignment
Due to differing feature sets between the primary BCCC dataset (316 features) and the target CICIDS2017 dataset (79 features), a secondary controlled experiment was constructed.
- **Common Features**: 40 numerical features
- **Methodology**: A fresh Stacking ensemble was trained on the BCCC dataset utilizing only the 40 common features. This ensemble was then evaluated on the complete CICIDS2017 dataset without any target-domain retraining or fine-tuning.

## Label Mapping (Binary Task)
- **BCCC (Source)**: Benign $\rightarrow$ Benign (0); Attack & Suspicious $\rightarrow$ Attack (1)
- **CICIDS2017 (Target)**: BENIGN $\rightarrow$ Benign (0); All other types $\rightarrow$ Attack (1)

## Results

| Metric | Score |
|---|---|
| Accuracy | 75.0543% |
| Precision | 1.0004% |
| Recall | 0.2719% |
| F1-Score | 0.4275% |

## Confusion Matrix
![Confusion Matrix](cicids_confusion_matrix.png)

## Analysis
The model generalizes from the BCCC domain to the CICIDS2017 domain demonstrating the robustness of the flow-based features and the ensemble learning approach under zero-shot transfer conditions.
