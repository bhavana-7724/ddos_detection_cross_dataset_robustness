# Speaker Notes - Final Review Presentation

**Slide 1: Title**
"Good morning everyone. Our project is 'Robust and Generalizable DDoS Attack Detection in Cloud Computing Using Ensemble Learning'. This is our Final Review presentation."

**Slide 2: Project Progress & Final-Review Status**
"To recap, Review-1 established our research gap, and Review-II covered dataset processing and model tuning. Today, we will discuss final system validation, noise-based robustness, our cross-dataset experiment on CICIDS2017, and our final conclusions and documentation."

**Slide 3: Final System Architecture**
"Here is the complete architecture. The BCCC dataset underwent imputation, encoding, and splitting. We tuned three tree-based models, ensembled them using Soft Voting and Stacking, and subjected the system to noise-based robustness and a strict 40-feature cross-dataset evaluation."

**Slide 4: Dataset and Experimental Setup**
"We used over 700,000 valid BCCC records. Our preprocessing carefully handled invalid strings by casting to numeric and applying median imputation for numericals, and most-frequent imputation for categoricals. We applied one-hot encoding and algorithmically handled class imbalance without utilizing data normalization like StandardScaler."

**Slide 5: Models and Optuna Optimization**
"We implemented Random Forest, XGBoost, and CatBoost. To combat severe class imbalance, we optimized for Validation Macro F1 using Optuna."

**Slide 6: Ensemble Implementation**
"We explored Soft Voting, which averages probabilities, and Stacking, which uses a Logistic Regression meta-classifier trained via 3-fold cross-validation to prevent data leakage."

**Slide 7: Working Prototype**
"Our execution is fully automated in Python, progressing autonomously from data ingestion to metric extraction and model checkpointing."

**Slide 8: Final Experimental Results — BCCC Test Set**
"Here are our aggregate results. Stacking provided the strongest overall performance on the test set, achieving 94.42% accuracy and 87.75% Macro F1."

**Slide 9: Per-Class Performance Analysis**
"Breaking down the Stacking performance, we see excellent metrics for Attack and Benign traffic. However, the minority Suspicious class—with a support of just 8,866—highlights a precision-recall trade-off, achieving 86% precision but only 61% recall."

**Slide 10: Confusion Matrix — Stacking Ensemble**
"This is visible in our confusion matrix. While Benign and Attack classes are well separated, the highest source of error is the 2,612 actual Suspicious records mispredicted as Attacks."

**Slide 11: Noise-Based Robustness Evaluation**
"To test system resilience, we subjected numerical features to random Gaussian noise. The accuracy and Macro F1 steadily declined as noise increased, confirming expected degradation boundaries under numerical perturbation."

**Slide 12: Cross-Dataset Validation Protocol**
"For our external evaluation, we encountered severe feature incompatibility between BCCC and CICIDS2017. We ran a secondary, strict evaluation using only the 40 common numerical features. Internally on BCCC, this 40-feature model still achieved 91% accuracy."

**Slide 13: External Evaluation on CICIDS2017**
"We evaluated this model strictly zero-shot on 2.8 million CICIDS2017 records using a binary mapping. While accuracy was 75%, this was solely due to correctly predicting 2.1 million Benign records. The positive Attack F1-score was near zero."

**Slide 14: Cross-Dataset Generalization Analysis**
"The extreme drop in Attack detection provides strong empirical evidence of poor zero-shot cross-dataset generalization. Dataset and domain differences contribute significantly to this degradation, emphasizing the challenge of real-world model transfer."

**Slide 15: Comparison with Base Paper**
"Compared to our base paper, which focused heavily on single models and ANOVA feature selection, we extended the pipeline to a strict 3-class problem, implemented stacking ensembles, and executed a controlled zero-shot cross-dataset protocol."

**Slide 16: Research Contributions**
"Our contributions include a fully optimized multiclass pipeline, systematic noise-based robustness testing, and a rigorous demonstration of domain-shift limitations across network environments."

**Slide 17: Final Documentation & Reproducibility**
"All our experiments are documented with reproducible Python scripts, detailed Markdown reports, and saved visual artifacts, completing the requirements for our final project paper."

**Slide 18: Conclusion & Future Work**
"In conclusion, Stacking proved highly effective internally, but cross-dataset testing showed extreme domain shift. Future work could evaluate newer datasets like CICIDS2018 or explore domain adaptation."

**Slide 19: System Demonstration**
"We will now transition to the system demonstration. Thank you."
