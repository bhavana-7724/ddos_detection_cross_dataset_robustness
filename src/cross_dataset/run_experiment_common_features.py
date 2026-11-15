import os
import joblib
import pandas as pd
import numpy as np
import logging
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.impute import SimpleImputer
from sklearn.compose import ColumnTransformer
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from sklearn.ensemble import RandomForestClassifier, StackingClassifier
from sklearn.linear_model import LogisticRegression
from xgboost import XGBClassifier
from catboost import CatBoostClassifier
from sklearn.utils.class_weight import compute_sample_weight, compute_class_weight

os.makedirs('../../models/cross_dataset', exist_ok=True)
os.makedirs('../../checkpoints/cross_dataset', exist_ok=True)
os.makedirs('../../reports/cross_dataset', exist_ok=True)

logging.basicConfig(
    filename='../../reports/cross_dataset/common_experiment.log',
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
console = logging.StreamHandler()
console.setLevel(logging.INFO)
logging.getLogger('').addHandler(console)

def log_and_print(msg):
    logging.info(msg)

def save_checkpoint(obj, name):
    joblib.dump(obj, f'../../checkpoints/cross_dataset/{name}.pkl')

def load_checkpoint(name):
    path = f'../../checkpoints/cross_dataset/{name}.pkl'
    if os.path.exists(path):
        return joblib.load(path)
    return None

def run():
    log_and_print("Starting BCCC Common-Feature Experiment")
    
    # Load feature alignment
    summary_df = pd.read_csv('../../reports/cross_dataset/common_feature_summary.csv')
    bccc_features = summary_df['BCCC'].tolist()
    
    # Load dataset
    log_and_print("Loading BCCC dataset...")
    df = pd.read_csv('../../merged_CSVs.csv', low_memory=False)
    df = df[df['label'] != 'label'].copy()
    
    # Clean up garbage in potential numeric features
    for col in ['delta_start', 'handshake_duration']:
        if col in df.columns and col in bccc_features:
            df[col] = pd.to_numeric(df[col].replace('not a complete handshake', np.nan), errors='coerce')
    
    # Select common features + label
    X = df[bccc_features].copy()
    y_label = df['label']
    
    # Label encode
    le = LabelEncoder()
    class_mapping = {'Attack': 0, 'Benign': 1, 'Suspicious': 2}
    y = y_label.map(class_mapping).values
    le.classes_ = np.array(['Attack', 'Benign', 'Suspicious'])
    
    # Split
    X_train, X_temp, y_train, y_temp = train_test_split(X, y, test_size=0.30, stratify=y, random_state=42)
    X_val, X_test, y_val, y_test = train_test_split(X_temp, y_temp, test_size=0.50, stratify=y_temp, random_state=42)
    
    log_and_print(f"Sizes -> Train: {len(X_train)}, Val: {len(X_val)}, Test: {len(X_test)}")
    
    # Force numeric conversion
    for col in bccc_features:
        X_train[col] = pd.to_numeric(X_train[col], errors='coerce').replace([np.inf, -np.inf], np.nan)
        X_val[col] = pd.to_numeric(X_val[col], errors='coerce').replace([np.inf, -np.inf], np.nan)
        X_test[col] = pd.to_numeric(X_test[col], errors='coerce').replace([np.inf, -np.inf], np.nan)
        
    # Preprocess (SimpleImputer only, no categorical vars)
    imputer = SimpleImputer(strategy='median')
    X_train_p = imputer.fit_transform(X_train)
    X_val_p = imputer.transform(X_val)
    X_test_p = imputer.transform(X_test)
    
    save_checkpoint(imputer, 'common_imputer')
    save_checkpoint(bccc_features, 'common_features_list')
    
    # Load Best Params
    log_and_print("Loading optuna best params from original pipeline...")
    best_params = joblib.load('../../checkpoints/best_params.pkl')
    
    # Train Models
    classes = np.unique(y_train)
    class_weights = compute_class_weight('balanced', classes=classes, y=y_train)
    sample_weight_train = compute_sample_weight('balanced', y_train)
    
    # RF
    rf_params = {'random_state': 42, 'n_jobs': -1, 'class_weight': 'balanced'}
    rf_params.update(best_params['RF'])
    rf = RandomForestClassifier(**rf_params)
    log_and_print("Training RF...")
    rf.fit(X_train_p, y_train)
    save_checkpoint(rf, 'common_rf')
    
    # XGB
    xgb_params = {'random_state': 42, 'n_jobs': -1, 'early_stopping_rounds': 10, 'eval_metric': 'mlogloss'}
    xgb_params.update(best_params['XGB'])
    xgb = XGBClassifier(**xgb_params)
    log_and_print("Training XGB...")
    xgb.fit(X_train_p, y_train, eval_set=[(X_val_p, y_val)], sample_weight=sample_weight_train, verbose=False)
    save_checkpoint(xgb, 'common_xgb')
    
    # CAT
    cat_params = {'verbose': 0, 'random_state': 42, 'auto_class_weights': 'Balanced', 'early_stopping_rounds': 10}
    cat_params.update(best_params['CAT'])
    cat = CatBoostClassifier(**cat_params)
    log_and_print("Training CAT...")
    cat.fit(X_train_p, y_train, eval_set=(X_val_p, y_val))
    save_checkpoint(cat, 'common_cat')
    
    # Stacking
    estimators = [
        ('rf', RandomForestClassifier(**{k:v for k,v in {**{'random_state': 42, 'n_jobs': -1, 'class_weight': 'balanced'}, **best_params['RF']}.items()})),
        ('xgb', XGBClassifier(**{k:v for k,v in {**{'random_state': 42, 'n_jobs': -1, 'eval_metric': 'mlogloss'}, **best_params['XGB']}.items() if k != 'early_stopping_rounds'})),
        ('cat', CatBoostClassifier(**{k:v for k,v in {**{'verbose': 0, 'random_state': 42, 'auto_class_weights': 'Balanced'}, **best_params['CAT']}.items() if k != 'early_stopping_rounds'}))
    ]
    stacking_model = StackingClassifier(
        estimators=estimators,
        final_estimator=LogisticRegression(max_iter=1000),
        n_jobs=-1
    )
    log_and_print("Training Stacking...")
    stacking_model.fit(X_train_p, y_train)
    save_checkpoint(stacking_model, 'common_stacking')
    
    # Evaluate Stacking on BCCC Test
    preds = stacking_model.predict(X_test_p)
    acc = accuracy_score(y_test, preds)
    macro_f1 = f1_score(y_test, preds, average='macro')
    log_and_print(f"BCCC Test (Common Features) -> Acc: {acc:.4f}, Macro F1: {macro_f1:.4f}")
    
    log_and_print("Done.")

if __name__ == '__main__':
    run()
