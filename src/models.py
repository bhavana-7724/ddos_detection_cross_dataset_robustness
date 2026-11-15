import optuna
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from catboost import CatBoostClassifier
from sklearn.metrics import accuracy_score, f1_score, classification_report
from sklearn.utils.class_weight import compute_sample_weight, compute_class_weight
import os
import joblib
import numpy as np

def optimize_rf(X_train, y_train, X_val, y_val, n_trials=2):
    def objective(trial):
        params = {
            'n_estimators': trial.suggest_int('n_estimators', 50, 100),
            'max_depth': trial.suggest_int('max_depth', 5, 20),
            'min_samples_split': trial.suggest_int('min_samples_split', 2, 5),
            'random_state': 42,
            'n_jobs': -1,
            'class_weight': 'balanced'
        }
        model = RandomForestClassifier(**params)
        model.fit(X_train, y_train)
        preds = model.predict(X_val)
        return f1_score(y_val, preds, average='macro')
    
    study = optuna.create_study(direction='maximize')
    study.optimize(objective, n_trials=n_trials)
    print(f"Best RF Params: {study.best_params}")
    return study.best_params

def optimize_xgb(X_train, y_train, X_val, y_val, sample_weight_train=None, n_trials=2):
    def objective(trial):
        params = {
            'n_estimators': trial.suggest_int('n_estimators', 50, 150),
            'max_depth': trial.suggest_int('max_depth', 3, 8),
            'learning_rate': trial.suggest_float('learning_rate', 0.05, 0.2),
            'eval_metric': 'mlogloss',
            'random_state': 42,
            'n_jobs': -1,
            'early_stopping_rounds': 10
        }
        model = XGBClassifier(**params)
        model.fit(X_train, y_train, eval_set=[(X_val, y_val)], sample_weight=sample_weight_train, verbose=False)
        preds = model.predict(X_val)
        return f1_score(y_val, preds, average='macro')
    
    study = optuna.create_study(direction='maximize')
    study.optimize(objective, n_trials=n_trials)
    print(f"Best XGB Params: {study.best_params}")
    return study.best_params

def optimize_catboost(X_train, y_train, X_val, y_val, class_weights=None, n_trials=2):
    def objective(trial):
        params = {
            'iterations': trial.suggest_int('iterations', 50, 150),
            'depth': trial.suggest_int('depth', 4, 8),
            'learning_rate': trial.suggest_float('learning_rate', 0.05, 0.2),
            'verbose': 0,
            'random_state': 42,
            'class_weights': class_weights,
            'early_stopping_rounds': 10
        }
        model = CatBoostClassifier(**params)
        model.fit(X_train, y_train, eval_set=(X_val, y_val))
        preds = model.predict(X_val)
        return f1_score(y_val, preds, average='macro')
    
    study = optuna.create_study(direction='maximize')
    study.optimize(objective, n_trials=n_trials)
    print(f"Best CatBoost Params: {study.best_params}")
    return study.best_params

def train_individual_models(X_train, y_train, X_val, y_val, do_optimize=False):
    print("Training models on Train set, using Val set for early stopping and tuning...")
    
    # Calculate sample weights for XGBoost
    sample_weight_train = compute_sample_weight(class_weight='balanced', y=y_train)
    
    # Calculate class weights for CatBoost
    classes = np.unique(y_train)
    cw = compute_class_weight('balanced', classes=classes, y=y_train)
    catboost_class_weights = dict(zip(classes, cw))
    
    rf_params = {'random_state': 42, 'n_jobs': -1, 'class_weight': 'balanced'}
    xgb_params = {'random_state': 42, 'eval_metric': 'mlogloss', 'n_jobs': -1, 'early_stopping_rounds': 10}
    cat_params = {'verbose': 0, 'random_state': 42, 'class_weights': catboost_class_weights, 'early_stopping_rounds': 10}
    
    if do_optimize:
        print("Optimizing Random Forest...")
        rf_opt = optimize_rf(X_train, y_train, X_val, y_val, n_trials=2)
        rf_params.update(rf_opt)
        
        print("Optimizing XGBoost...")
        xgb_opt = optimize_xgb(X_train, y_train, X_val, y_val, sample_weight_train, n_trials=2)
        xgb_params.update(xgb_opt)
        
        print("Optimizing CatBoost...")
        cat_opt = optimize_catboost(X_train, y_train, X_val, y_val, catboost_class_weights, n_trials=2)
        cat_params.update(cat_opt)

    rf_model = RandomForestClassifier(**rf_params)
    xgb_model = XGBClassifier(**xgb_params)
    cat_model = CatBoostClassifier(**cat_params)
    
    print("Fitting RF...")
    rf_model.fit(X_train, y_train)
    
    print("Fitting XGB...")
    xgb_model.fit(X_train, y_train, eval_set=[(X_val, y_val)], sample_weight=sample_weight_train, verbose=False)
    
    print("Fitting CatBoost...")
    cat_model.fit(X_train, y_train, eval_set=(X_val, y_val))
    
    models = {
        'RandomForest': rf_model,
        'XGBoost': xgb_model,
        'CatBoost': cat_model
    }
    
    # Save models
    os.makedirs('saved_models', exist_ok=True)
    for name, model in models.items():
        joblib.dump(model, f'saved_models/{name}.pkl')
        preds = model.predict(X_val)
        mac_f1 = f1_score(y_val, preds, average='macro')
        print(f"--- {name} Validation Performance ---")
        print(f"Macro F1: {mac_f1:.4f}")
        
    return models

