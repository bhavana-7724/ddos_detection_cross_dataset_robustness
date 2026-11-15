import os
import sys
import matplotlib.pyplot as plt

# Ensure src modules can be imported
sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))

from src.data_preprocessing import load_and_preprocess_data
from src.models import train_individual_models
from src.ensemble import build_and_evaluate_ensemble, evaluate_test_set
from src.robustness import test_robustness

def main():
    dataset_path = 'merged_CSVs.csv'
    
    if not os.path.exists(dataset_path):
        print(f"Error: Dataset {dataset_path} not found.")
        return
        
    print("="*50)
    print("1. Data Preprocessing & Feature Engineering")
    print("="*50)
    # Using sample_size=100000 for smoke test.
    # Set remove_duplicates=False for now as requested.
    X_train, y_train, X_val, y_val, X_test, y_test, le, metadata = load_and_preprocess_data(
        dataset_path, 
        sample_size=100000, 
        remove_duplicates=False
    )
    
    print("\n" + "="*50)
    print("2. Training Base Models (RF, XGBoost, CatBoost) & Hyperparameter Tuning")
    print("="*50)
    # Set do_optimize=True to run Optuna (takes longer)
    models = train_individual_models(X_train, y_train, X_val, y_val, do_optimize=True)
    
    print("\n" + "="*50)
    print("3. Ensemble Layer (Soft Voting)")
    print("="*50)
    ensemble_model = build_and_evaluate_ensemble(models, X_train, y_train, X_val, y_val, ensemble_type='soft_voting')
    
    print("\n" + "="*50)
    print("4. Robustness Testing")
    print("="*50)
    robustness_results = test_robustness(ensemble_model, X_test, y_test, metadata['num_feature_indices'])
    
    # Plot robustness
    plt.figure(figsize=(8,5))
    plt.plot(list(robustness_results.keys()), list(robustness_results.values()), marker='o', linestyle='-')
    plt.title('Ensemble Model Robustness against Gaussian Noise (Macro F1)')
    plt.xlabel('Noise Level (Std Dev)')
    plt.ylabel('Macro F1 Score')
    plt.grid(True)
    plt.savefig('robustness_plot.png')
    print("Robustness plot saved to 'robustness_plot.png'")
    
    # Final Test Set Evaluation
    evaluate_test_set(ensemble_model, X_test, y_test, target_names=le.classes_)
    
    print("\n" + "="*50)
    print("5. Cross-Dataset Validation")
    print("="*50)
    print("Note: To perform true cross-dataset validation, please provide a secondary dataset file.")
    print("You can implement this by loading the second dataset, applying the SAME scaling and feature selection,")
    print("and using src.robustness.cross_dataset_evaluation(ensemble_model, X_secondary, y_secondary).")
    
if __name__ == "__main__":
    main()

