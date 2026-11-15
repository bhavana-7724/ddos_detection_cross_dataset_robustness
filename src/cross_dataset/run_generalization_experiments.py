"""
Master Generalization and Robustness Experiment Suite
=====================================================
Evaluates feature harmonization, stable feature selection, generalization preprocessing,
regularized base learners, stacking ensembles, source-side data augmentation,
and multi-scenario robustness testing across BCCC and CICIDS2017.
"""

import os
import glob
import time
import json
import logging
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    balanced_accuracy_score, confusion_matrix, classification_report
)
from sklearn.ensemble import RandomForestClassifier, StackingClassifier
from sklearn.linear_model import LogisticRegression
from xgboost import XGBClassifier
from catboost import CatBoostClassifier

# Configure directories
BASE_DIR = 'reports/generalization_improvement'
METRICS_DIR = os.path.join(BASE_DIR, 'metrics')
FIGURES_DIR = os.path.join(BASE_DIR, 'figures')
MODELS_DIR = os.path.join(BASE_DIR, 'models')
EXP_DIR = os.path.join(BASE_DIR, 'experiments')

for d in [METRICS_DIR, FIGURES_DIR, MODELS_DIR, EXP_DIR]:
    os.makedirs(d, exist_ok=True)

# Setup logging
LOG_PATH = os.path.join(EXP_DIR, 'generalization_experiments.log')
logging.basicConfig(
    filename=LOG_PATH,
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
console = logging.StreamHandler()
console.setLevel(logging.INFO)
logging.getLogger('').addHandler(console)

def log(msg):
    logging.info(msg)


# =====================================================================
# 1. FEATURE EXTRACTION AND HARMONIZATION
# =====================================================================

def extract_harmonized_features_bccc(df):
    """Extracts 24 harmonized behavioral features from BCCC."""
    feats = pd.DataFrame(index=df.index)
    
    # 1. Flow Duration (seconds)
    duration = pd.to_numeric(df['duration'], errors='coerce').fillna(0).clip(lower=0)
    dur_safe = duration.clip(lower=1e-6)
    feats['duration_sec'] = duration
    
    # 2. Packet counts
    fwd_pkts = pd.to_numeric(df['fwd_packets_count'], errors='coerce').fillna(0).clip(lower=0)
    bwd_pkts = pd.to_numeric(df['bwd_packets_count'], errors='coerce').fillna(0).clip(lower=0)
    tot_pkts = pd.to_numeric(df['packets_count'], errors='coerce').fillna(fwd_pkts + bwd_pkts).clip(lower=1)
    feats['tot_packets'] = tot_pkts
    feats['fwd_packets'] = fwd_pkts
    feats['bwd_packets'] = bwd_pkts
    
    # 3. Payload bytes
    fwd_bytes = pd.to_numeric(df['fwd_total_payload_bytes'], errors='coerce').fillna(0).clip(lower=0)
    bwd_bytes = pd.to_numeric(df['bwd_total_payload_bytes'], errors='coerce').fillna(0).clip(lower=0)
    tot_bytes = pd.to_numeric(df['total_payload_bytes'], errors='coerce').fillna(fwd_bytes + bwd_bytes).clip(lower=0)
    feats['tot_bytes'] = tot_bytes
    feats['fwd_bytes'] = fwd_bytes
    feats['bwd_bytes'] = bwd_bytes
    
    # 4. Rates
    feats['packets_per_sec'] = (tot_pkts / dur_safe).clip(lower=0, upper=1e7)
    feats['bytes_per_sec'] = (tot_bytes / dur_safe).clip(lower=0, upper=1e9)
    feats['fwd_packets_per_sec'] = (fwd_pkts / dur_safe).clip(lower=0, upper=1e7)
    feats['bwd_packets_per_sec'] = (bwd_pkts / dur_safe).clip(lower=0, upper=1e7)
    
    # 5. Packet size distributions
    feats['avg_packet_size'] = (tot_bytes / tot_pkts).clip(lower=0, upper=65535)
    feats['fwd_avg_packet_size'] = (fwd_bytes / fwd_pkts.clip(lower=1)).clip(lower=0, upper=65535)
    feats['bwd_avg_packet_size'] = (bwd_bytes / bwd_pkts.clip(lower=1)).clip(lower=0, upper=65535)
    
    # 6. Ratios and shares
    feats['fwd_packet_share'] = (fwd_pkts / tot_pkts).clip(lower=0, upper=1)
    feats['fwd_byte_share'] = (fwd_bytes / (tot_bytes + 1e-6)).clip(lower=0, upper=1)
    feats['fwd_bwd_packet_ratio'] = ((fwd_pkts + 1) / (bwd_pkts + 1)).clip(lower=0, upper=1e4)
    feats['fwd_bwd_byte_ratio'] = ((fwd_bytes + 1) / (bwd_bytes + 1)).clip(lower=0, upper=1e6)
    
    # 7. Header features
    fwd_hdr = pd.to_numeric(df['fwd_total_header_bytes'], errors='coerce').fillna(0).clip(lower=0)
    bwd_hdr = pd.to_numeric(df['bwd_total_header_bytes'], errors='coerce').fillna(0).clip(lower=0)
    feats['fwd_hdr_per_pkt'] = (fwd_hdr / fwd_pkts.clip(lower=1)).clip(lower=0, upper=1000)
    feats['bwd_hdr_per_pkt'] = (bwd_hdr / bwd_pkts.clip(lower=1)).clip(lower=0, upper=1000)
    
    # 8. Packet length statistics
    feats['packet_length_max'] = pd.to_numeric(df['payload_bytes_max'], errors='coerce').fillna(0).clip(lower=0, upper=65535)
    feats['packet_length_min'] = pd.to_numeric(df['payload_bytes_min'], errors='coerce').fillna(0).clip(lower=0, upper=65535)
    feats['packet_length_mean'] = pd.to_numeric(df['payload_bytes_mean'], errors='coerce').fillna(0).clip(lower=0, upper=65535)
    feats['packet_length_std'] = pd.to_numeric(df['payload_bytes_std'], errors='coerce').fillna(0).clip(lower=0, upper=65535)
    return feats

def extract_harmonized_features_cicids(df):
    """Extracts 24 harmonized behavioral features from CICIDS2017."""
    feats = pd.DataFrame(index=df.index)
    
    # 1. Flow Duration: CICIDS is in microseconds -> convert to seconds
    raw_dur = pd.to_numeric(df['Flow Duration'], errors='coerce').fillna(0).clip(lower=0)
    duration = raw_dur / 1e6
    dur_safe = duration.clip(lower=1e-6)
    feats['duration_sec'] = duration
    
    # 2. Packet counts
    fwd_pkts = pd.to_numeric(df['Total Fwd Packets'], errors='coerce').fillna(0).clip(lower=0)
    bwd_pkts = pd.to_numeric(df['Total Backward Packets'], errors='coerce').fillna(0).clip(lower=0)
    tot_pkts = (fwd_pkts + bwd_pkts).clip(lower=1)
    feats['tot_packets'] = tot_pkts
    feats['fwd_packets'] = fwd_pkts
    feats['bwd_packets'] = bwd_pkts
    
    # 3. Payload bytes
    fwd_bytes = pd.to_numeric(df['Total Length of Fwd Packets'], errors='coerce').fillna(0).clip(lower=0)
    bwd_bytes = pd.to_numeric(df['Total Length of Bwd Packets'], errors='coerce').fillna(0).clip(lower=0)
    tot_bytes = (fwd_bytes + bwd_bytes).clip(lower=0)
    feats['tot_bytes'] = tot_bytes
    feats['fwd_bytes'] = fwd_bytes
    feats['bwd_bytes'] = bwd_bytes
    
    # 4. Rates
    feats['packets_per_sec'] = (tot_pkts / dur_safe).clip(lower=0, upper=1e7)
    feats['bytes_per_sec'] = (tot_bytes / dur_safe).clip(lower=0, upper=1e9)
    feats['fwd_packets_per_sec'] = (fwd_pkts / dur_safe).clip(lower=0, upper=1e7)
    feats['bwd_packets_per_sec'] = (bwd_pkts / dur_safe).clip(lower=0, upper=1e7)
    
    # 5. Packet size distributions
    feats['avg_packet_size'] = (tot_bytes / tot_pkts).clip(lower=0, upper=65535)
    feats['fwd_avg_packet_size'] = (fwd_bytes / fwd_pkts.clip(lower=1)).clip(lower=0, upper=65535)
    feats['bwd_avg_packet_size'] = (bwd_bytes / bwd_pkts.clip(lower=1)).clip(lower=0, upper=65535)
    
    # 6. Ratios and shares
    feats['fwd_packet_share'] = (fwd_pkts / tot_pkts).clip(lower=0, upper=1)
    feats['fwd_byte_share'] = (fwd_bytes / (tot_bytes + 1e-6)).clip(lower=0, upper=1)
    feats['fwd_bwd_packet_ratio'] = ((fwd_pkts + 1) / (bwd_pkts + 1)).clip(lower=0, upper=1e4)
    feats['fwd_bwd_byte_ratio'] = ((fwd_bytes + 1) / (bwd_bytes + 1)).clip(lower=0, upper=1e6)
    
    # 7. Header features
    fwd_hdr = pd.to_numeric(df['Fwd Header Length'], errors='coerce').fillna(0).clip(lower=0)
    bwd_hdr = pd.to_numeric(df['Bwd Header Length'], errors='coerce').fillna(0).clip(lower=0)
    feats['fwd_hdr_per_pkt'] = (fwd_hdr / fwd_pkts.clip(lower=1)).clip(lower=0, upper=1000)
    feats['bwd_hdr_per_pkt'] = (bwd_hdr / bwd_pkts.clip(lower=1)).clip(lower=0, upper=1000)
    
    # 8. Packet length statistics
    feats['packet_length_max'] = pd.to_numeric(df['Max Packet Length'], errors='coerce').fillna(0).clip(lower=0, upper=65535)
    feats['packet_length_min'] = pd.to_numeric(df['Min Packet Length'], errors='coerce').fillna(0).clip(lower=0, upper=65535)
    feats['packet_length_mean'] = pd.to_numeric(df['Packet Length Mean'], errors='coerce').fillna(0).clip(lower=0, upper=65535)
    feats['packet_length_std'] = pd.to_numeric(df['Packet Length Std'], errors='coerce').fillna(0).clip(lower=0, upper=65535)
    return feats

# Stable feature subset (eliminates collinear and shortcut features)
STABLE_FEATURES = [
    'duration_sec',
    'fwd_packets',
    'bwd_packets',
    'fwd_bytes',
    'bwd_bytes',
    'packets_per_sec',
    'bytes_per_sec',
    'fwd_packets_per_sec',
    'bwd_packets_per_sec',
    'avg_packet_size',
    'fwd_avg_packet_size',
    'bwd_avg_packet_size',
    'fwd_packet_share',
    'fwd_byte_share',
    'fwd_bwd_packet_ratio',
    'fwd_bwd_byte_ratio',
    'packet_length_max',
    'packet_length_min',
    'packet_length_mean',
    'packet_length_std'
]

RATE_COLS = ['packets_per_sec', 'bytes_per_sec', 'fwd_packets_per_sec', 'bwd_packets_per_sec', 'fwd_bytes', 'bwd_bytes', 'duration_sec']


# =====================================================================
# 2. PREPROCESSING TRANSFORMERS
# =====================================================================

class GeneralizationPreprocessor:
    """Robust source-fitted clipping and log-transformation."""
    def __init__(self, clip_quantile=0.995):
        self.clip_quantile = clip_quantile
        self.upper_bounds_ = {}
        
    def fit(self, X):
        X_df = pd.DataFrame(X)
        for col in X_df.columns:
            self.upper_bounds_[col] = X_df[col].quantile(self.clip_quantile)
        return self
        
    def transform(self, X):
        X_df = pd.DataFrame(X).copy()
        for col, ubound in self.upper_bounds_.items():
            if col in X_df.columns:
                X_df[col] = X_df[col].clip(upper=ubound)
                if col in RATE_COLS:
                    X_df[col] = np.log1p(X_df[col].clip(lower=0))
        return X_df.values


# =====================================================================
# 3. EVALUATION HELPERS
# =====================================================================

def compute_metrics(y_true, y_pred, y_prob=None):
    """Computes comprehensive metrics including balanced accuracy and FPR."""
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel()
    
    acc = accuracy_score(y_true, y_pred)
    prec = precision_score(y_true, y_pred, zero_division=0)
    rec = recall_score(y_true, y_pred, zero_division=0)
    f1 = f1_score(y_true, y_pred, zero_division=0)
    bal_acc = balanced_accuracy_score(y_true, y_pred)
    fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0
    
    return {
        'Accuracy': acc,
        'Attack_Precision': prec,
        'Attack_Recall': rec,
        'Attack_F1': f1,
        'Balanced_Accuracy': bal_acc,
        'False_Positive_Rate': fpr,
        'TN': int(tn),
        'FP': int(fp),
        'FN': int(fn),
        'TP': int(tp)
    }

def evaluate_cicids_streaming(model, feature_extractor, preprocessor=None, feature_subset=None):
    """Streams all 8 CICIDS CSVs to compute Protocols A, B, and C without OOM."""
    files = glob.glob('data/cicids2017/MachineLearningCVE/*.csv')
    
    y_true_A, y_pred_A = [], []
    y_true_B, y_pred_B = [], []
    y_true_C, y_pred_C = [], []
    
    # Specific DoS labels for Protocol C
    dos_labels = {'DOS HULK', 'DOS GOLDENEYE', 'DOS SLOWLORIS', 'DOS SLOWHTTPTEST', 'DDOS'}
    
    for f in sorted(files):
        df_part = pd.read_csv(f, skipinitialspace=True, encoding='cp1252', encoding_errors='replace')
        df_part.columns = df_part.columns.str.strip()
        label_col = 'Label' if 'Label' in df_part.columns else df_part.columns[-1]
        labels = df_part[label_col].astype(str).str.strip().str.upper()
        
        feats_part = feature_extractor(df_part)
        if feature_subset is not None:
            feats_part = feats_part[feature_subset]
            
        X_mat = preprocessor.transform(feats_part) if preprocessor else feats_part.values
        preds = model.predict(X_mat)
        
        # Protocol A: All Intrusions
        y_A = np.where(labels == 'BENIGN', 0, 1)
        y_true_A.extend(y_A)
        y_pred_A.extend(preds)
        
        # Protocol B: DDoS Only
        mask_B = (labels == 'BENIGN') | (labels == 'DDOS')
        if mask_B.sum() > 0:
            y_B = np.where(labels[mask_B] == 'BENIGN', 0, 1)
            y_true_B.extend(y_B)
            y_pred_B.extend(preds[mask_B])
            
        # Protocol C: DoS / DDoS
        mask_C = (labels == 'BENIGN') | (labels.isin(dos_labels))
        if mask_C.sum() > 0:
            y_C = np.where(labels[mask_C] == 'BENIGN', 0, 1)
            y_true_C.extend(y_C)
            y_pred_C.extend(preds[mask_C])
            
    res_A = compute_metrics(np.array(y_true_A), np.array(y_pred_A))
    res_B = compute_metrics(np.array(y_true_B), np.array(y_pred_B))
    res_C = compute_metrics(np.array(y_true_C), np.array(y_pred_C))
    
    return res_A, res_B, res_C


# =====================================================================
# 4. MAIN EXPERIMENTAL SUITE EXECUTION
# =====================================================================

def run_suite():
    log("=====================================================================")
    log("STARTING MASTER GENERALIZATION & ROBUSTNESS EXPERIMENT SUITE")
    log("=====================================================================")
    
    # 1. Load BCCC Data
    t0 = time.time()
    log("Loading BCCC dataset (14 raw columns)...")
    cols = [
        'duration', 'fwd_packets_count', 'bwd_packets_count', 'packets_count',
        'fwd_total_payload_bytes', 'bwd_total_payload_bytes', 'total_payload_bytes',
        'payload_bytes_max', 'payload_bytes_min', 'payload_bytes_mean', 'payload_bytes_std',
        'fwd_total_header_bytes', 'bwd_total_header_bytes', 'label'
    ]
    df_bccc = pd.read_csv('merged_CSVs.csv', usecols=cols, low_memory=False)
    df_bccc = df_bccc[df_bccc['label'] != 'label'].copy()
    log(f"Loaded {len(df_bccc):,} BCCC rows in {time.time()-t0:.2f}s.")
    
    # Extract 24 harmonized features
    X_harmonized_all = extract_harmonized_features_bccc(df_bccc)
    y_binary_all = np.where(df_bccc['label'] == 'Benign', 0, 1)
    
    # Stratified 70/15/15 Split (Seed 42)
    X_train_24, X_temp_24, y_train, y_temp = train_test_split(
        X_harmonized_all, y_binary_all, test_size=0.30, stratify=y_binary_all, random_state=42
    )
    X_val_24, X_test_24, y_val, y_test = train_test_split(
        X_temp_24, y_temp, test_size=0.50, stratify=y_temp, random_state=42
    )
    log(f"Splits -> Train: {len(X_train_24):,}, Val: {len(X_val_24):,}, Test: {len(X_test_24):,}")
    
    ablation_results = []
    
    # -------------------------------------------------------------
    # A0: Historical Baseline (from verified artifacts)
    # -------------------------------------------------------------
    ablation_results.append({
        'Ablation_ID': 'A0',
        'Configuration': 'Historical 40-Feature Baseline',
        'Features': 40,
        'Internal_Acc': 0.9103,
        'Internal_MacroF1': 0.8009,
        'CICIDS_ProtA_Acc': 0.7505,
        'CICIDS_ProtA_Recall': 0.0027,
        'CICIDS_ProtA_F1': 0.0043,
        'CICIDS_ProtB_Recall': 0.0001,
        'CICIDS_ProtC_Recall': 0.0039,
        'Description': 'Original naive feature alignment with window size shortcut and unit bugs'
    })
    
    # -------------------------------------------------------------
    # A1: 24 Harmonized Behavioral Features (Standard RF)
    # -------------------------------------------------------------
    log("\n--- Running Ablation A1: 24 Harmonized Features ---")
    rf_A1 = RandomForestClassifier(n_estimators=100, max_depth=12, min_samples_leaf=10, class_weight='balanced', random_state=42, n_jobs=-1)
    rf_A1.fit(X_train_24, y_train)
    p_bccc_A1 = rf_A1.predict(X_test_24)
    m_bccc_A1 = compute_metrics(y_test, p_bccc_A1)
    
    resA_A1, resB_A1, resC_A1 = evaluate_cicids_streaming(rf_A1, extract_harmonized_features_cicids)
    ablation_results.append({
        'Ablation_ID': 'A1',
        'Configuration': '24 Harmonized Features',
        'Features': 24,
        'Internal_Acc': m_bccc_A1['Accuracy'],
        'Internal_MacroF1': m_bccc_A1['Attack_F1'],
        'CICIDS_ProtA_Acc': resA_A1['Accuracy'],
        'CICIDS_ProtA_Recall': resA_A1['Attack_Recall'],
        'CICIDS_ProtA_F1': resA_A1['Attack_F1'],
        'CICIDS_ProtB_Recall': resB_A1['Attack_Recall'],
        'CICIDS_ProtC_Recall': resC_A1['Attack_Recall'],
        'Description': 'Unit parity and behavioral reconstruction without shortcut window sizes'
    })
    log(f"A1 CICIDS Prot A -> Recall: {resA_A1['Attack_Recall']:.4f}, F1: {resA_A1['Attack_F1']:.4f}")
    
    # -------------------------------------------------------------
    # A2: Stable Feature Selection (20 Features)
    # -------------------------------------------------------------
    log("\n--- Running Ablation A2: Stable Feature Selection ---")
    X_train_20 = X_train_24[STABLE_FEATURES]
    X_val_20 = X_val_24[STABLE_FEATURES]
    X_test_20 = X_test_24[STABLE_FEATURES]
    
    rf_A2 = RandomForestClassifier(n_estimators=100, max_depth=12, min_samples_leaf=10, class_weight='balanced', random_state=42, n_jobs=-1)
    rf_A2.fit(X_train_20, y_train)
    p_bccc_A2 = rf_A2.predict(X_test_20)
    m_bccc_A2 = compute_metrics(y_test, p_bccc_A2)
    
    resA_A2, resB_A2, resC_A2 = evaluate_cicids_streaming(rf_A2, extract_harmonized_features_cicids, feature_subset=STABLE_FEATURES)
    ablation_results.append({
        'Ablation_ID': 'A2',
        'Configuration': 'A1 + Stable Feature Selection',
        'Features': 20,
        'Internal_Acc': m_bccc_A2['Accuracy'],
        'Internal_MacroF1': m_bccc_A2['Attack_F1'],
        'CICIDS_ProtA_Acc': resA_A2['Accuracy'],
        'CICIDS_ProtA_Recall': resA_A2['Attack_Recall'],
        'CICIDS_ProtA_F1': resA_A2['Attack_F1'],
        'CICIDS_ProtB_Recall': resB_A2['Attack_Recall'],
        'CICIDS_ProtC_Recall': resC_A2['Attack_Recall'],
        'Description': 'Eliminates header byte artifacts and highly collinear volume metrics'
    })
    log(f"A2 CICIDS Prot A -> Recall: {resA_A2['Attack_Recall']:.4f}, F1: {resA_A2['Attack_F1']:.4f}")
    
    # -------------------------------------------------------------
    # A3: A2 + Generalization Preprocessing (Clipping + Log1p)
    # -------------------------------------------------------------
    log("\n--- Running Ablation A3: Generalization Preprocessing ---")
    prep = GeneralizationPreprocessor(clip_quantile=0.995).fit(X_train_20)
    X_train_prep = prep.transform(X_train_20)
    X_val_prep = prep.transform(X_val_20)
    X_test_prep = prep.transform(X_test_20)
    
    rf_A3 = RandomForestClassifier(n_estimators=100, max_depth=12, min_samples_leaf=10, class_weight='balanced', random_state=42, n_jobs=-1)
    rf_A3.fit(X_train_prep, y_train)
    p_bccc_A3 = rf_A3.predict(X_test_prep)
    m_bccc_A3 = compute_metrics(y_test, p_bccc_A3)
    
    resA_A3, resB_A3, resC_A3 = evaluate_cicids_streaming(rf_A3, extract_harmonized_features_cicids, preprocessor=prep, feature_subset=STABLE_FEATURES)
    ablation_results.append({
        'Ablation_ID': 'A3',
        'Configuration': 'A2 + Robust Preprocessing',
        'Features': 20,
        'Internal_Acc': m_bccc_A3['Accuracy'],
        'Internal_MacroF1': m_bccc_A3['Attack_F1'],
        'CICIDS_ProtA_Acc': resA_A3['Accuracy'],
        'CICIDS_ProtA_Recall': resA_A3['Attack_Recall'],
        'CICIDS_ProtA_F1': resA_A3['Attack_F1'],
        'CICIDS_ProtB_Recall': resB_A3['Attack_Recall'],
        'CICIDS_ProtC_Recall': resC_A3['Attack_Recall'],
        'Description': 'Source-fitted 99.5% percentile clipping + log1p transformation on rates'
    })
    log(f"A3 CICIDS Prot A -> Recall: {resA_A3['Attack_Recall']:.4f}, F1: {resA_A3['Attack_F1']:.4f}")
    
    # -------------------------------------------------------------
    # A4: Base Learners Comparison (RF, XGB, CAT)
    # -------------------------------------------------------------
    log("\n--- Running Ablation A4: Regularized Base Learners ---")
    log("Training XGBoost...")
    xgb_model = XGBClassifier(n_estimators=100, max_depth=6, learning_rate=0.1, reg_lambda=2.0, subsample=0.8, random_state=42, n_jobs=-1)
    xgb_model.fit(X_train_prep, y_train)
    
    log("Training CatBoost...")
    cat_model = CatBoostClassifier(iterations=100, depth=6, learning_rate=0.1, l2_leaf_reg=5.0, auto_class_weights='Balanced', random_state=42, verbose=0)
    cat_model.fit(X_train_prep, y_train)
    
    # -------------------------------------------------------------
    # A5: Improved Stacking Ensemble
    # -------------------------------------------------------------
    log("\n--- Running Ablation A5: Regularized Stacking Ensemble ---")
    estimators = [
        ('rf', rf_A3),
        ('xgb', xgb_model),
        ('cat', cat_model)
    ]
    stacking_A5 = StackingClassifier(
        estimators=estimators,
        final_estimator=LogisticRegression(C=0.1, max_iter=1000, random_state=42),
        cv=3,
        n_jobs=-1
    )
    stacking_A5.fit(X_train_prep, y_train)
    p_bccc_A5 = stacking_A5.predict(X_test_prep)
    m_bccc_A5 = compute_metrics(y_test, p_bccc_A5)
    
    resA_A5, resB_A5, resC_A5 = evaluate_cicids_streaming(stacking_A5, extract_harmonized_features_cicids, preprocessor=prep, feature_subset=STABLE_FEATURES)
    ablation_results.append({
        'Ablation_ID': 'A5',
        'Configuration': 'A4 + Regularized Stacking',
        'Features': 20,
        'Internal_Acc': m_bccc_A5['Accuracy'],
        'Internal_MacroF1': m_bccc_A5['Attack_F1'],
        'CICIDS_ProtA_Acc': resA_A5['Accuracy'],
        'CICIDS_ProtA_Recall': resA_A5['Attack_Recall'],
        'CICIDS_ProtA_F1': resA_A5['Attack_F1'],
        'CICIDS_ProtB_Recall': resB_A5['Attack_Recall'],
        'CICIDS_ProtC_Recall': resC_A5['Attack_Recall'],
        'Description': '3-fold cross-validated Stacking with L2-regularized meta-classifier'
    })
    log(f"A5 CICIDS Prot A -> Recall: {resA_A5['Attack_Recall']:.4f}, F1: {resA_A5['Attack_F1']:.4f}")
    
    # -------------------------------------------------------------
    # A6: Source-Side Domain Augmentation (Feature Jitter)
    # -------------------------------------------------------------
    log("\n--- Running Ablation A6: Source-Side Domain Augmentation ---")
    # Add 5% Gaussian jitter to volumetric rate and byte dimensions during training
    X_train_aug = X_train_prep.copy()
    noise_mask = np.random.normal(0, 0.05, size=X_train_aug.shape)
    X_train_aug = np.clip(X_train_aug * (1 + noise_mask), a_min=0, a_max=None)
    
    rf_A6 = RandomForestClassifier(n_estimators=100, max_depth=12, min_samples_leaf=10, class_weight='balanced', random_state=42, n_jobs=-1)
    rf_A6.fit(X_train_aug, y_train)
    p_bccc_A6 = rf_A6.predict(X_test_prep)
    m_bccc_A6 = compute_metrics(y_test, p_bccc_A6)
    
    resA_A6, resB_A6, resC_A6 = evaluate_cicids_streaming(rf_A6, extract_harmonized_features_cicids, preprocessor=prep, feature_subset=STABLE_FEATURES)
    ablation_results.append({
        'Ablation_ID': 'A6',
        'Configuration': 'A5 + Source Jitter Augmentation',
        'Features': 20,
        'Internal_Acc': m_bccc_A6['Accuracy'],
        'Internal_MacroF1': m_bccc_A6['Attack_F1'],
        'CICIDS_ProtA_Acc': resA_A6['Accuracy'],
        'CICIDS_ProtA_Recall': resA_A6['Attack_Recall'],
        'CICIDS_ProtA_F1': resA_A6['Attack_F1'],
        'CICIDS_ProtB_Recall': resB_A6['Attack_Recall'],
        'CICIDS_ProtC_Recall': resC_A6['Attack_Recall'],
        'Description': '5% feature jitter on training data to promote invariant decision boundaries'
    })
    log(f"A6 CICIDS Prot A -> Recall: {resA_A6['Attack_Recall']:.4f}, F1: {resA_A6['Attack_F1']:.4f}")
    
    # Save Ablation Table
    ablation_df = pd.DataFrame(ablation_results)
    ablation_path = os.path.join(METRICS_DIR, 'ablation_study_results.csv')
    ablation_df.to_csv(ablation_path, index=False)
    log(f"Ablation results saved to {ablation_path}.")
    
    # Save best model and preprocessor
    joblib.dump(stacking_A5, os.path.join(MODELS_DIR, 'improved_stacking_ensemble.pkl'))
    joblib.dump(prep, os.path.join(MODELS_DIR, 'generalization_preprocessor.pkl'))
    joblib.dump(STABLE_FEATURES, os.path.join(MODELS_DIR, 'stable_feature_names.pkl'))
    
    
    # =============================================================
    # 5. COMPREHENSIVE ROBUSTNESS TESTING (PHASE C)
    # =============================================================
    log("\n=============================================================")
    log("EXECUTING COMPREHENSIVE ROBUSTNESS EVALUATION (PHASE C)")
    log("=============================================================")
    
    best_model = stacking_A5
    clean_acc = m_bccc_A5['Accuracy']
    clean_rec = m_bccc_A5['Attack_Recall']
    clean_f1 = m_bccc_A5['Attack_F1']
    clean_bal_acc = m_bccc_A5['Balanced_Accuracy']
    
    # C1. Gaussian Feature Noise Grid
    noise_sigmas = [0.00, 0.01, 0.05, 0.10, 0.20, 0.50]
    robustness_records = []
    
    for sigma in noise_sigmas:
        trial_accs, trial_recs, trial_f1s = [], [], []
        for trial in range(3):
            np.random.seed(42 + trial * 100)
            if sigma == 0.0:
                X_perturbed = X_test_prep
            else:
                noise = np.random.normal(0, sigma, size=X_test_prep.shape)
                X_perturbed = np.clip(X_test_prep * (1 + noise), a_min=0, a_max=None)
            p_noisy = best_model.predict(X_perturbed)
            trial_accs.append(accuracy_score(y_test, p_noisy))
            trial_recs.append(recall_score(y_test, p_noisy, zero_division=0))
            trial_f1s.append(f1_score(y_test, p_noisy, zero_division=0))
            
        mean_acc = np.mean(trial_accs)
        mean_rec = np.mean(trial_recs)
        mean_f1 = np.mean(trial_f1s)
        
        abs_deg_acc = (clean_acc - mean_acc) * 100
        abs_deg_rec = (clean_rec - mean_rec) * 100
        rel_deg_f1 = ((clean_f1 - mean_f1) / clean_f1) * 100 if clean_f1 > 0 else 0
        
        robustness_records.append({
            'Noise_Sigma': sigma,
            'Accuracy': mean_acc,
            'Attack_Recall': mean_rec,
            'Attack_F1': mean_f1,
            'Abs_Degradation_Acc_pp': abs_deg_acc,
            'Abs_Degradation_Recall_pp': abs_deg_rec,
            'Rel_Degradation_F1_pct': rel_deg_f1,
            'Trials': 3
        })
        log(f"Noise Sigma {sigma:.2f} -> Acc: {mean_acc:.4f}, Recall: {mean_rec:.4f}, F1: {mean_f1:.4f}")
        
    rob_df = pd.DataFrame(robustness_records)
    rob_path = os.path.join(METRICS_DIR, 'improved_noise_robustness.csv')
    rob_df.to_csv(rob_path, index=False)
    
    # C2. Missing-Feature Robustness
    missing_rates = [0.01, 0.05, 0.10, 0.20, 0.30]
    missing_records = []
    # Median feature vector for imputation
    feature_medians = np.median(X_train_prep, axis=0)
    
    for rate in missing_rates:
        np.random.seed(42)
        mask = np.random.rand(*X_test_prep.shape) < rate
        X_missing = X_test_prep.copy()
        for j in range(X_missing.shape[1]):
            X_missing[mask[:, j], j] = feature_medians[j]
            
        p_miss = best_model.predict(X_missing)
        m_miss = compute_metrics(y_test, p_miss)
        missing_records.append({
            'Missing_Rate': rate,
            'Accuracy': m_miss['Accuracy'],
            'Attack_Recall': m_miss['Attack_Recall'],
            'Attack_F1': m_miss['Attack_F1'],
            'Balanced_Accuracy': m_miss['Balanced_Accuracy']
        })
        log(f"Missing Rate {rate*100:.0f}% -> Acc: {m_miss['Accuracy']:.4f}, F1: {m_miss['Attack_F1']:.4f}")
        
    miss_df = pd.DataFrame(missing_records)
    miss_path = os.path.join(METRICS_DIR, 'missing_feature_robustness.csv')
    miss_df.to_csv(miss_path, index=False)
    
    # C3. Seed Variation Stability
    seed_records = []
    for s in [42, 123, 2026]:
        rf_seed = RandomForestClassifier(n_estimators=100, max_depth=12, min_samples_leaf=10, class_weight='balanced', random_state=s, n_jobs=-1)
        rf_seed.fit(X_train_prep, y_train)
        p_s = rf_seed.predict(X_test_prep)
        m_s = compute_metrics(y_test, p_s)
        seed_records.append({
            'Seed': s,
            'Accuracy': m_s['Accuracy'],
            'Attack_Recall': m_s['Attack_Recall'],
            'Attack_F1': m_s['Attack_F1']
        })
    seed_df = pd.DataFrame(seed_records)
    seed_df.to_csv(os.path.join(METRICS_DIR, 'seed_stability.csv'), index=False)
    
    
    # =============================================================
    # 6. GENERATE VISUALIZATIONS (PHASE 11)
    # =============================================================
    log("\nGenerating publication figures...")
    
    # Figure 1: Ablation Cross-Dataset Recall Comparison
    plt.figure(figsize=(9, 5))
    bar_data = ablation_df[['Ablation_ID', 'CICIDS_ProtA_Recall', 'CICIDS_ProtB_Recall']].copy()
    bar_data['ProtA_Recall_%'] = bar_data['CICIDS_ProtA_Recall'] * 100
    bar_data['ProtB_Recall_%'] = bar_data['CICIDS_ProtB_Recall'] * 100
    
    x = np.arange(len(bar_data))
    width = 0.35
    plt.bar(x - width/2, bar_data['ProtA_Recall_%'], width, label='Protocol A (All Attacks)', color='#2b5c8f')
    plt.bar(x + width/2, bar_data['ProtB_Recall_%'], width, label='Protocol B (DDoS Only)', color='#d95f02')
    plt.xticks(x, bar_data['Ablation_ID'])
    plt.ylabel('Zero-Shot Attack Recall (%)')
    plt.xlabel('Ablation Stage')
    plt.title('Cross-Dataset Zero-Shot Attack Recall Across Ablation Stages')
    plt.legend()
    plt.grid(axis='y', linestyle='--', alpha=0.6)
    plt.tight_layout()
    plt.savefig(os.path.join(FIGURES_DIR, 'ablation_recall_comparison.png'), dpi=300)
    plt.close()
    
    # Figure 2: Noise Robustness Curve
    plt.figure(figsize=(7, 5))
    plt.plot(rob_df['Noise_Sigma'], rob_df['Accuracy'] * 100, marker='o', label='Accuracy (%)', color='#1f77b4', linewidth=2)
    plt.plot(rob_df['Noise_Sigma'], rob_df['Attack_Recall'] * 100, marker='s', label='Attack Recall (%)', color='#2ca02c', linewidth=2)
    plt.plot(rob_df['Noise_Sigma'], rob_df['Attack_F1'] * 100, marker='^', label='Attack F1 (%)', color='#d62728', linewidth=2)
    plt.xlabel('Gaussian Noise Severity (Sigma)')
    plt.ylabel('Metric Score (%)')
    plt.title('Robustness Degradation Under Gaussian Feature Noise')
    plt.legend()
    plt.grid(True, linestyle='--', alpha=0.6)
    plt.tight_layout()
    plt.savefig(os.path.join(FIGURES_DIR, 'improved_robustness_curve.png'), dpi=300)
    plt.close()
    
    # Figure 3: Missing Feature Robustness Curve
    plt.figure(figsize=(7, 5))
    plt.plot(miss_df['Missing_Rate'] * 100, miss_df['Accuracy'] * 100, marker='o', label='Accuracy (%)', color='#1f77b4', linewidth=2)
    plt.plot(miss_df['Missing_Rate'] * 100, miss_df['Attack_Recall'] * 100, marker='s', label='Attack Recall (%)', color='#2ca02c', linewidth=2)
    plt.plot(miss_df['Missing_Rate'] * 100, miss_df['Attack_F1'] * 100, marker='^', label='Attack F1 (%)', color='#d62728', linewidth=2)
    plt.xlabel('Feature Missingness Rate (%)')
    plt.ylabel('Metric Score (%)')
    plt.title('Model Resilience Under Missing Feature Imputation')
    plt.legend()
    plt.grid(True, linestyle='--', alpha=0.6)
    plt.tight_layout()
    plt.savefig(os.path.join(FIGURES_DIR, 'missing_feature_curve.png'), dpi=300)
    plt.close()
    
    log("Figures successfully generated.")
    log("MASTER EXPERIMENT SUITE COMPLETED SUCCESSFULLY.")

if __name__ == '__main__':
    run_suite()
