from sklearn.ensemble import StackingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score, precision_score, recall_score
import joblib
import numpy as np

class CustomSoftVoting:
    def __init__(self, models_dict, weights=None):
        self.models_dict = models_dict
        self.model_names = list(models_dict.keys())
        self.weights = weights if weights else [1.0] * len(self.model_names)
        
        # Verify class ordering matches
        base_classes = None
        for name, model in self.models_dict.items():
            if base_classes is None:
                base_classes = model.classes_
            else:
                if not np.array_equal(base_classes, model.classes_):
                    raise ValueError(f"Class ordering mismatch in {name}")
        self.classes_ = base_classes

    def predict_proba(self, X):
        probas = []
        for name in self.model_names:
            probas.append(self.models_dict[name].predict_proba(X))
            
        avg_proba = np.average(probas, axis=0, weights=self.weights)
        return avg_proba
        
    def predict(self, X):
        avg_proba = self.predict_proba(X)
        return self.classes_[np.argmax(avg_proba, axis=1)]

def build_and_evaluate_ensemble(models_dict, X_train, y_train, X_val, y_val, ensemble_type='soft_voting'):
    print(f"Building Ensemble Model: {ensemble_type}")
    
    if ensemble_type == 'soft_voting':
        # Custom voting to avoid retraining already-fitted models
        print("Using custom pre-fitted soft voting...")
        weights = [1.0, 1.0, 1.0]
        ensemble_model = CustomSoftVoting(models_dict, weights=weights)
        
    elif ensemble_type == 'stacking':
        print("Training stacking ensemble (this will re-train via CV out-of-fold)...")
        estimators = [(name, model) for name, model in models_dict.items()]
        ensemble_model = StackingClassifier(estimators=estimators, final_estimator=LogisticRegression(), n_jobs=-1)
        ensemble_model.fit(X_train, y_train)
    else:
        raise ValueError("Invalid ensemble type.")
        
    preds = ensemble_model.predict(X_val)
    mac_f1 = f1_score(y_val, preds, average='macro')
    
    print(f"--- Ensemble ({ensemble_type}) Validation Performance ---")
    print(f"Macro F1: {mac_f1:.4f}")
    
    # joblib cannot cleanly dump the custom class without importing it, but for script execution it's fine.
    if ensemble_type != 'soft_voting':
        joblib.dump(ensemble_model, f'saved_models/{ensemble_type}_ensemble.pkl')
        
    return ensemble_model

def evaluate_test_set(model, X_test, y_test, target_names):
    print("\n" + "="*50)
    print("FINAL TEST SET EVALUATION")
    print("="*50)
    preds = model.predict(X_test)
    
    acc = accuracy_score(y_test, preds)
    mac_p = precision_score(y_test, preds, average='macro')
    mac_r = recall_score(y_test, preds, average='macro')
    mac_f1 = f1_score(y_test, preds, average='macro')
    wt_f1 = f1_score(y_test, preds, average='weighted')
    
    print(f"Accuracy:        {acc:.4f}")
    print(f"Macro Precision: {mac_p:.4f}")
    print(f"Macro Recall:    {mac_r:.4f}")
    print(f"Macro F1:        {mac_f1:.4f}")
    print(f"Weighted F1:     {wt_f1:.4f}")
    
    print("\nConfusion Matrix:")
    print(confusion_matrix(y_test, preds))
    
    print("\nPer-class Metrics:")
    print(classification_report(y_test, preds, target_names=target_names))
