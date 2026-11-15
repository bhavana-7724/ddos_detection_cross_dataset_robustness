import os
import sys
import json
import logging
import joblib
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from datetime import datetime

from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.preprocessing import LabelEncoder, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, classification_report
from sklearn.ensemble import RandomForestClassifier, StackingClassifier
from sklearn.linear_model import LogisticRegression
from xgboost import XGBClassifier
from catboost import CatBoostClassifier
import optuna
from sklearn.utils.class_weight import compute_sample_weight, compute_class_weight

# Ensure directories exist
os.makedirs('reports/figures', exist_ok=True)
os.makedirs('models', exist_ok=True)
os.makedirs('checkpoints', exist_ok=True)

# Set up logging
logging.basicConfig(
    filename='reports/experiment.log',
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
console = logging.StreamHandler()
console.setLevel(logging.INFO)
logging.getLogger('').addHandler(console)

def log_and_print(msg):
    logging.info(msg)

def save_checkpoint(obj, name):
    joblib.dump(obj, f'checkpoints/{name}.pkl')

def load_checkpoint(name):
    path = f'checkpoints/{name}.pkl'
    if os.path.exists(path):
        log_and_print(f"Loading checkpoint {name}...")
        return joblib.load(path)
    return None

def calc_metrics(y_true, y_pred, name, classes):
    acc = accuracy_score(y_true, y_pred)
    p_macro = precision_score(y_true, y_pred, average='macro', zero_division=0)
    r_macro = recall_score(y_true, y_pred, average='macro', zero_division=0)
    f1_macro = f1_score(y_true, y_pred, average='macro', zero_division=0)
    f1_weighted = f1_score(y_true, y_pred, average='weighted', zero_division=0)
    
    res = {
        'Model': name,
        'Accuracy': acc,
        'Macro_Precision': p_macro,
        'Macro_Recall': r_macro,
        'Macro_F1': f1_macro,
        'Weighted_F1': f1_weighted
    }
    
    per_class = {}
    p_class = precision_score(y_true, y_pred, average=None, zero_division=0)
    r_class = recall_score(y_true, y_pred, average=None, zero_division=0)
    f1_class = f1_score(y_true, y_pred, average=None, zero_division=0)
    
    for idx, c in enumerate(classes):
        per_class[f"{name}_{c}_Precision"] = p_class[idx]
        per_class[f"{name}_{c}_Recall"] = r_class[idx]
        per_class[f"{name}_{c}_F1"] = f1_class[idx]
        
    return res, per_class

def plot_confusion_matrix(y_true, y_pred, classes, title, filename):
    cm = confusion_matrix(y_true, y_pred)
    fig, ax = plt.subplots()
    cax = ax.matshow(cm, cmap=plt.cm.Blues)
    plt.title(title, pad=20)
    fig.colorbar(cax)
    ax.set_xticks(np.arange(len(classes)))
    ax.set_yticks(np.arange(len(classes)))
    ax.set_xticklabels(classes)
    ax.set_yticklabels(classes)
    plt.xlabel('Predicted')
    plt.ylabel('True')
    
    for i in range(len(classes)):
        for j in range(len(classes)):
            ax.text(j, i, str(cm[i, j]), va='center', ha='center', color='black')
            
    plt.savefig(f'reports/figures/{filename}')
    plt.close()

def main():
    log_and_print("==================================================")
    log_and_print("Starting Full DDoS Detection Experiment")
    log_and_print("==================================================")

    # ---------------------------------------------------------
    # PHASE 1 & 2: Dataset validation & Data cleaning
    # ---------------------------------------------------------
    log_and_print("PHASE 1 & 2: Loading and cleaning data...")
    df = load_checkpoint('clean_df')
    if df is None:
        df = pd.read_csv('merged_CSVs.csv', low_memory=False)
        df = df[df['label'] != 'label'].copy()
        
        # Replace 'not a complete handshake' with np.nan in numeric cols
        for col in ['delta_start', 'handshake_duration']:
            if col in df.columns:
                df[col] = pd.to_numeric(df[col].replace('not a complete handshake', np.nan), errors='coerce')
        
        save_checkpoint(df, 'clean_df')
    
    # ---------------------------------------------------------
    # PHASE 3: Train/Validation/Test split
    # ---------------------------------------------------------
    log_and_print("PHASE 3: Splitting dataset...")
    splits = load_checkpoint('splits')
    if splits is None:
        cols_to_drop = ['flow_id', 'timestamp', 'src_ip', 'dst_ip', 'src_port', 'dst_port']
        cols_to_drop = [c for c in cols_to_drop if c in df.columns]
        
        y_label = df['label']
        X = df.drop(columns=['label'] + cols_to_drop)
        if 'activity' in X.columns:
            X = X.drop(columns=['activity'])
            
        le = LabelEncoder()
        # Ensure ordering
        class_mapping = {'Attack': 0, 'Benign': 1, 'Suspicious': 2}
        y = y_label.map(class_mapping).values
        le.classes_ = np.array(['Attack', 'Benign', 'Suspicious'])
        
        log_and_print(f"Classes ordering: {le.classes_}")
        
        X_train, X_temp, y_train, y_temp = train_test_split(
            X, y, test_size=0.30, stratify=y, random_state=42
        )
        X_val, X_test, y_val, y_test = train_test_split(
            X_temp, y_temp, test_size=0.50, stratify=y_temp, random_state=42
        )
        splits = (X_train, X_val, X_test, y_train, y_val, y_test)
        save_checkpoint(splits, 'splits')
        save_checkpoint(le, 'label_encoder')
    else:
        X_train, X_val, X_test, y_train, y_val, y_test = splits
        le = load_checkpoint('label_encoder')

    log_and_print(f"Split sizes: Train={len(X_train)}, Val={len(X_val)}, Test={len(X_test)}")
    
    # ---------------------------------------------------------
    # PHASE 4: Fit preprocessing on Train
    # ---------------------------------------------------------
    log_and_print("PHASE 4: Preprocessing...")
    processed = load_checkpoint('processed_data')
    if processed is None:
        explicit_cat_cols = ['protocol', 'handshake_state']
        cat_cols = [c for c in explicit_cat_cols if c in X_train.columns]
        num_cols = [c for c in X_train.columns if c not in cat_cols]
        
        log_and_print("Forcing numeric conversion...")
        for col in num_cols:
            X_train[col] = pd.to_numeric(X_train[col], errors='coerce').replace([np.inf, -np.inf], np.nan)
            X_val[col] = pd.to_numeric(X_val[col], errors='coerce').replace([np.inf, -np.inf], np.nan)
            X_test[col] = pd.to_numeric(X_test[col], errors='coerce').replace([np.inf, -np.inf], np.nan)
            
        num_pipeline = SimpleImputer(strategy='median')
        cat_pipeline = Pipeline([
            ('imputer', SimpleImputer(strategy='most_frequent')),
            ('ohe', OneHotEncoder(handle_unknown='ignore', sparse_output=False))
        ])
        
        preprocessor = ColumnTransformer(
            transformers=[
                ('num', num_pipeline, num_cols),
                ('cat', cat_pipeline, cat_cols)
            ]
        )
        
        X_train_p = preprocessor.fit_transform(X_train)
        X_val_p = preprocessor.transform(X_val)
        X_test_p = preprocessor.transform(X_test)
        
        num_feature_indices = list(range(len(num_cols)))
        
        processed = (X_train_p, X_val_p, X_test_p, num_feature_indices, preprocessor)
        save_checkpoint(processed, 'processed_data')
    else:
        X_train_p, X_val_p, X_test_p, num_feature_indices, preprocessor = processed

    log_and_print(f"Processed features dims: Train={X_train_p.shape[1]}")

    classes = le.classes_
    sample_weight_train = compute_sample_weight(class_weight='balanced', y=y_train)
    cw = compute_class_weight('balanced', classes=np.unique(y_train), y=y_train)
    catboost_class_weights = {int(k): float(v) for k, v in zip(np.unique(y_train), cw)}

    # ---------------------------------------------------------
    # PHASE 5, 6, 7: Baseline Models
    # ---------------------------------------------------------
    log_and_print("PHASES 5-7: Baseline Models...")
    baselines = load_checkpoint('baseline_models')
    if baselines is None:
        log_and_print("Training Baseline RF...")
        rf_base = RandomForestClassifier(random_state=42, n_jobs=-1, class_weight='balanced')
        rf_base.fit(X_train_p, y_train)
        
        log_and_print("Training Baseline XGB...")
        xgb_base = XGBClassifier(random_state=42, eval_metric='mlogloss', n_jobs=-1, early_stopping_rounds=10)
        xgb_base.fit(X_train_p, y_train, eval_set=[(X_val_p, y_val)], sample_weight=sample_weight_train, verbose=False)
        
        log_and_print("Training Baseline CAT...")
        cat_base = CatBoostClassifier(verbose=0, random_state=42, auto_class_weights='Balanced', early_stopping_rounds=10)
        cat_base.fit(X_train_p, y_train, eval_set=(X_val_p, y_val))
        
        baselines = {'RF': rf_base, 'XGB': xgb_base, 'CAT': cat_base}
        save_checkpoint(baselines, 'baseline_models')
    
    # ---------------------------------------------------------
    # PHASE 8, 9, 10: Optuna Tuning
    # ---------------------------------------------------------
    log_and_print("PHASES 8-10: Optuna Tuning...")
    N_TRIALS = 3
    best_params = load_checkpoint('best_params')
    if best_params is None:
        def rf_objective(trial):
            params = {
                'n_estimators': trial.suggest_int('n_estimators', 50, 100),
                'max_depth': trial.suggest_int('max_depth', 5, 20),
                'min_samples_split': trial.suggest_int('min_samples_split', 2, 5),
                'random_state': 42, 'n_jobs': -1, 'class_weight': 'balanced'
            }
            model = RandomForestClassifier(**params)
            model.fit(X_train_p, y_train)
            return f1_score(y_val, model.predict(X_val_p), average='macro')

        def xgb_objective(trial):
            params = {
                'n_estimators': trial.suggest_int('n_estimators', 50, 100),
                'max_depth': trial.suggest_int('max_depth', 3, 8),
                'learning_rate': trial.suggest_float('learning_rate', 0.05, 0.2),
                'random_state': 42, 'n_jobs': -1, 'early_stopping_rounds': 10, 'eval_metric': 'mlogloss'
            }
            model = XGBClassifier(**params)
            model.fit(X_train_p, y_train, eval_set=[(X_val_p, y_val)], sample_weight=sample_weight_train, verbose=False)
            return f1_score(y_val, model.predict(X_val_p), average='macro')

        def cat_objective(trial):
            params = {
                'iterations': trial.suggest_int('iterations', 50, 100),
                'depth': trial.suggest_int('depth', 4, 8),
                'learning_rate': trial.suggest_float('learning_rate', 0.05, 0.2),
                'verbose': 0, 'random_state': 42, 'auto_class_weights': 'Balanced', 'early_stopping_rounds': 10
            }
            model = CatBoostClassifier(**params)
            model.fit(X_train_p, y_train, eval_set=(X_val_p, y_val))
            return f1_score(y_val, model.predict(X_val_p), average='macro')

        log_and_print("Optuna RF...")
        rf_study = optuna.create_study(direction='maximize')
        rf_study.optimize(rf_objective, n_trials=N_TRIALS)
        
        log_and_print("Optuna XGB...")
        xgb_study = optuna.create_study(direction='maximize')
        xgb_study.optimize(xgb_objective, n_trials=N_TRIALS)
        
        log_and_print("Optuna CAT...")
        cat_study = optuna.create_study(direction='maximize')
        cat_study.optimize(cat_objective, n_trials=N_TRIALS)
        
        best_params = {'RF': rf_study.best_params, 'XGB': xgb_study.best_params, 'CAT': cat_study.best_params}
        save_checkpoint(best_params, 'best_params')
        
        try:
            from optuna.visualization import matplotlib as optuna_plt
            optuna_plt.plot_optimization_history(rf_study)
            plt.savefig('reports/figures/optuna_rf_history.png')
            optuna_plt.plot_optimization_history(xgb_study)
            plt.savefig('reports/figures/optuna_xgb_history.png')
            optuna_plt.plot_optimization_history(cat_study)
            plt.savefig('reports/figures/optuna_cat_history.png')
        except Exception as e:
            log_and_print(f"Could not plot optuna history: {e}")

    log_and_print(f"Best Params: {best_params}")

    # ---------------------------------------------------------
    # PHASE 11: Final Tuned Models
    # ---------------------------------------------------------
    log_and_print("PHASE 11: Final Tuned Models...")
    tuned_models = load_checkpoint('tuned_models')
    if tuned_models is None:
        rf_final_params = {'random_state': 42, 'n_jobs': -1, 'class_weight': 'balanced'}
        rf_final_params.update(best_params['RF'])
        rf_tuned = RandomForestClassifier(**rf_final_params)
        log_and_print("Training final tuned RF...")
        rf_tuned.fit(X_train_p, y_train)
        
        xgb_final_params = {'random_state': 42, 'n_jobs': -1, 'early_stopping_rounds': 10, 'eval_metric': 'mlogloss'}
        xgb_final_params.update(best_params['XGB'])
        xgb_tuned = XGBClassifier(**xgb_final_params)
        log_and_print("Training final tuned XGB...")
        xgb_tuned.fit(X_train_p, y_train, eval_set=[(X_val_p, y_val)], sample_weight=sample_weight_train, verbose=False)
        
        cat_final_params = {'verbose': 0, 'random_state': 42, 'auto_class_weights': 'Balanced', 'early_stopping_rounds': 10}
        cat_final_params.update(best_params['CAT'])
        cat_tuned = CatBoostClassifier(**cat_final_params)
        log_and_print("Training final tuned CAT...")
        cat_tuned.fit(X_train_p, y_train, eval_set=(X_val_p, y_val))
        
        tuned_models = {'RF': rf_tuned, 'XGB': xgb_tuned, 'CAT': cat_tuned}
        save_checkpoint(tuned_models, 'tuned_models')
        
        joblib.dump(rf_tuned, 'models/tuned_rf.pkl')
        joblib.dump(xgb_tuned, 'models/tuned_xgb.pkl')
        joblib.dump(cat_tuned, 'models/tuned_cat.pkl')

    # ---------------------------------------------------------
    # PHASE 12: Soft Voting
    # ---------------------------------------------------------
    log_and_print("PHASE 12: Soft Voting...")
    rf_probs = tuned_models['RF'].predict_proba(X_test_p)
    xgb_probs = tuned_models['XGB'].predict_proba(X_test_p)
    cat_probs = tuned_models['CAT'].predict_proba(X_test_p)
    
    soft_voting_probs = (rf_probs + xgb_probs + cat_probs) / 3.0
    soft_voting_preds = np.argmax(soft_voting_probs, axis=1)

    # ---------------------------------------------------------
    # PHASE 13: Stacking
    # ---------------------------------------------------------
    log_and_print("PHASE 13: Stacking...")
    stacking_model = load_checkpoint('stacking_model')
    if stacking_model is None:
        estimators = [
            ('rf', RandomForestClassifier(**{k:v for k,v in {**{'random_state': 42, 'n_jobs': -1, 'class_weight': 'balanced'}, **best_params['RF']}.items()})),
            ('xgb', XGBClassifier(**{k:v for k,v in {**{'random_state': 42, 'n_jobs': -1, 'eval_metric': 'mlogloss'}, **best_params['XGB']}.items() if k != 'early_stopping_rounds'})),
            ('cat', CatBoostClassifier(**{k:v for k,v in {**{'verbose': 0, 'random_state': 42, 'auto_class_weights': 'Balanced'}, **best_params['CAT']}.items() if k != 'early_stopping_rounds'}))
        ]
        
        stacking_model = StackingClassifier(
            estimators=estimators,
            final_estimator=LogisticRegression(max_iter=1000),
            cv=StratifiedKFold(n_splits=3, shuffle=True, random_state=42),
            n_jobs=1
        )
        stacking_model.fit(X_train_p, y_train)
        save_checkpoint(stacking_model, 'stacking_model')
        joblib.dump(stacking_model, 'models/stacking_model.pkl')
        
    stacking_preds = stacking_model.predict(X_test_p)

    # ---------------------------------------------------------
    # PHASE 14, 16, 17: Clean Test Evaluation & Metrics
    # ---------------------------------------------------------
    log_and_print("PHASE 14, 16, 17: Evaluating on Clean Test Data...")
    
    results = []
    per_class_results = {}
    
    for name, model in tuned_models.items():
        preds = model.predict(X_test_p)
        r, pc = calc_metrics(y_test, preds, name, classes)
        results.append(r)
        per_class_results.update(pc)
        plot_confusion_matrix(y_test, preds, classes, f'{name} Confusion Matrix', f'cm_{name}.png')
        
    r, pc = calc_metrics(y_test, soft_voting_preds, 'SoftVoting', classes)
    results.append(r)
    per_class_results.update(pc)
    plot_confusion_matrix(y_test, soft_voting_preds, classes, 'Soft Voting Confusion Matrix', 'cm_softvoting.png')
    
    r, pc = calc_metrics(y_test, stacking_preds, 'Stacking', classes)
    results.append(r)
    per_class_results.update(pc)
    plot_confusion_matrix(y_test, stacking_preds, classes, 'Stacking Confusion Matrix', 'cm_stacking.png')
    
    pd.DataFrame(results).to_csv('reports/model_comparison.csv', index=False)
    
    pc_df = pd.DataFrame([per_class_results]).T.reset_index()
    pc_df.columns = ['Metric', 'Value']
    pc_df.to_csv('reports/per_class_metrics.csv', index=False)

    # ---------------------------------------------------------
    # PHASE 15: Noise-Based Robustness
    # ---------------------------------------------------------
    log_and_print("PHASE 15: Noise-Based Robustness...")
    noise_levels = [0.00, 0.01, 0.05, 0.10, 0.20, 0.50]
    robustness_results = []
    
    for noise in noise_levels:
        if noise == 0.0:
            X_test_noisy = X_test_p
        else:
            np.random.seed(42)
            X_test_noisy = X_test_p.copy()
            noise_matrix = np.random.normal(0, noise, size=(X_test_noisy.shape[0], len(num_feature_indices)))
            X_test_noisy[:, num_feature_indices] += noise_matrix
            
        preds = stacking_model.predict(X_test_noisy)
        acc = accuracy_score(y_test, preds)
        f1_m = f1_score(y_test, preds, average='macro')
        f1_w = f1_score(y_test, preds, average='weighted')
        p_m = precision_score(y_test, preds, average='macro', zero_division=0)
        r_m = recall_score(y_test, preds, average='macro', zero_division=0)
        
        robustness_results.append({
            'Noise_Level': noise,
            'Accuracy': acc,
            'Macro_Precision': p_m,
            'Macro_Recall': r_m,
            'Macro_F1': f1_m,
            'Weighted_F1': f1_w
        })
        
    rob_df = pd.DataFrame(robustness_results)
    rob_df.to_csv('reports/robustness_results.csv', index=False)
    
    clean_f1 = rob_df.loc[rob_df['Noise_Level'] == 0.0, 'Macro_F1'].values[0]
    rob_df['Degradation'] = clean_f1 - rob_df['Macro_F1']
    
    plt.figure()
    plt.plot(rob_df['Noise_Level'], rob_df['Macro_F1'], marker='o')
    plt.title('Robustness Curve: Noise Level vs Macro F1')
    plt.xlabel('Noise Level')
    plt.ylabel('Macro F1')
    plt.savefig('reports/figures/robustness_curve.png')
    
    plt.figure()
    plt.plot(rob_df['Noise_Level'], rob_df['Degradation'], marker='o', color='red')
    plt.title('Robustness Degradation')
    plt.xlabel('Noise Level')
    plt.ylabel('Degradation (Clean F1 - Noisy F1)')
    plt.savefig('reports/figures/robustness_degradation.png')

    # Feature Importance for tuned models
    log_and_print("Generating feature importance...")
    for name, model in tuned_models.items():
        if hasattr(model, 'feature_importances_'):
            importances = model.feature_importances_
            plt.figure(figsize=(10, 6))
            idx = np.argsort(importances)[-20:]
            plt.barh(range(20), importances[idx])
            plt.title(f'Top 20 Feature Importances ({name})')
            plt.savefig(f'reports/figures/feature_importance_{name}.png')
            plt.close()

    # ---------------------------------------------------------
    # PHASE 18: Reproducibility Artifacts
    # ---------------------------------------------------------
    log_and_print("PHASE 18: Reproducibility...")
    exp_config = {
        'seed': 42,
        'python_version': sys.version,
        'pandas_version': pd.__version__,
        'numpy_version': np.__version__,
        'os': os.name,
        'N_TRIALS': N_TRIALS,
        'best_params': best_params
    }
    with open('reports/experiment_config.json', 'w') as f:
        json.dump(exp_config, f, indent=4)
        
    log_and_print("Experiment finished successfully.")

if __name__ == "__main__":
    main()
