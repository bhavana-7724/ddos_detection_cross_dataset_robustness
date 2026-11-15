import numpy as np
from sklearn.metrics import f1_score

def apply_gaussian_noise_to_numerical(X, num_feature_indices, noise_level=0.1):
    """
    Adds Gaussian noise ONLY to numerical features to test robustness.
    noise_level: standard deviation of the Gaussian noise.
    """
    X_noisy = X.copy()
    
    # Create noise array only for the numerical columns
    noise = np.random.normal(0, noise_level, (X.shape[0], len(num_feature_indices)))
    
    # Add noise
    X_noisy[:, num_feature_indices] += noise
    
    return X_noisy

def test_robustness(model, X_test, y_test, num_feature_indices, noise_levels=[0.01, 0.05, 0.1, 0.2, 0.5]):
    print(f"Evaluating Noise-Based Robustness Evaluation for {type(model).__name__}...")
    
    results = {}
    
    # Baseline
    baseline_preds = model.predict(X_test)
    baseline_f1 = f1_score(y_test, baseline_preds, average='macro')
    results[0.0] = baseline_f1
    print(f"Baseline Macro F1 (0 noise): {baseline_f1:.4f}")
    
    for noise in noise_levels:
        X_test_noisy = apply_gaussian_noise_to_numerical(X_test, num_feature_indices, noise_level=noise)
        preds = model.predict(X_test_noisy)
        f1 = f1_score(y_test, preds, average='macro')
        results[noise] = f1
        print(f"Macro F1 with noise level {noise}: {f1:.4f} (Degradation: {baseline_f1 - f1:.4f})")
        
    return results

def cross_dataset_evaluation(model, X_other_dataset, y_other_dataset):
    """
    Evaluates the model on an entirely unseen/different dataset 
    to test cross-dataset generalization.
    """
    print(f"Running Cross-Dataset Validation for {type(model).__name__}...")
    preds = model.predict(X_other_dataset)
    acc = f1_score(y_other_dataset, preds, average='macro')
    print(f"Cross-dataset Macro F1: {acc:.4f}")
    return acc
