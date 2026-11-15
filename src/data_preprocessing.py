import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.compose import ColumnTransformer
import os

def check_temporal_leakage(df):
    if 'timestamp' in df.columns:
        print("\n--- Temporal Analysis ---")
        print(f"Min timestamp: {df['timestamp'].min()}")
        print(f"Max timestamp: {df['timestamp'].max()}")
        print(f"Unique timestamps: {df['timestamp'].nunique()}")
        # Just basic stats
    else:
        print("\n--- Temporal Analysis: 'timestamp' column not found ---")

def duplicate_analysis(df, remove_duplicates=False):
    print("\n--- Duplicate Analysis ---")
    exact_duplicates = df.duplicated().sum()
    print(f"Exact duplicate rows across all columns: {exact_duplicates}")
    
    # Feature rows only
    cols_to_exclude = ['label', 'activity']
    feature_cols = [c for c in df.columns if c not in cols_to_exclude]
    feature_duplicates = df.duplicated(subset=feature_cols).sum()
    print(f"Exact duplicate feature rows (ignoring label/activity): {feature_duplicates}")
    
    # Conflicting labels for same features
    # A group has conflicting labels if the number of unique labels > 1
    conflicting = 0
    if feature_duplicates > 0:
        dups_only = df[df.duplicated(subset=feature_cols, keep=False)]
        grouped = dups_only.groupby(feature_cols)['label'].nunique()
        conflicting = (grouped > 1).sum()
        
    print(f"Duplicate feature rows with conflicting labels: {conflicting}")
    print(f"Percentage of dataset represented by exact duplicates: {(exact_duplicates / len(df)) * 100:.2f}%")
    
    if remove_duplicates:
        print("Removing exact duplicates...")
        df = df.drop_duplicates()
        
    return df

def load_and_preprocess_data(file_path, sample_size=None, remove_duplicates=False, random_state=42):
    print(f"Loading dataset from {file_path}...")
    df = pd.read_csv(file_path, low_memory=False)
    
    # Remove repeated headers
    df = df[df['label'] != 'label'].copy()
    
    print(f"Original label distribution:\n{df['label'].value_counts()}")
    
    if sample_size and sample_size < len(df):
        print(f"Downsampling dataset to {sample_size} rows for faster processing...")
        df = df.sample(n=sample_size, random_state=random_state).copy()
        
    check_temporal_leakage(df)
    df = duplicate_analysis(df, remove_duplicates=remove_duplicates)
    
    # Drop irrelevant columns (Identifiers)
    cols_to_drop = ['flow_id', 'timestamp', 'src_ip', 'dst_ip', 'src_port', 'dst_port']
    cols_to_drop = [c for c in cols_to_drop if c in df.columns]
    
    # Separate targets and metadata
    y_label = df['label']
    activity = df['activity'] if 'activity' in df.columns else None
    
    X = df.drop(columns=['label'] + cols_to_drop)
    if 'activity' in X.columns:
        X = X.drop(columns=['activity'])
        
    # Clean up columns that should be numeric but contain text placeholders
    for col in ['delta_start', 'handshake_duration']:
        if col in X.columns:
            X[col] = pd.to_numeric(X[col].replace('not a complete handshake', np.nan), errors='coerce')
        
    # Encode labels
    le = LabelEncoder()
    y = le.fit_transform(y_label)
    print(f"Classes found: {le.classes_}")
    
    # 3-way split: Train=70%, Val=15%, Test=15%
    # First split: Train 70%, Temp 30%
    X_train, X_temp, y_train, y_temp, act_train, act_temp = train_test_split(
        X, y, activity, test_size=0.30, stratify=y, random_state=random_state
    )
    # Second split: Val 15%, Test 15% (i.e. half of Temp)
    X_val, X_test, y_val, y_test, act_val, act_test = train_test_split(
        X_temp, y_temp, act_temp, test_size=0.50, stratify=y_temp, random_state=random_state
    )
    
    print(f"Split sizes -> Train: {len(X_train)}, Val: {len(X_val)}, Test: {len(X_test)}")
    
    # Identify numerical and categorical columns safely
    explicit_cat_cols = ['protocol', 'handshake_state']
    cat_cols = [c for c in explicit_cat_cols if c in X_train.columns]
    num_cols = [c for c in X_train.columns if c not in cat_cols]
    
    # Force numeric conversion on num_cols (pandas might have loaded some as object due to garbage strings)
    print("Forcing numeric conversion on numerical columns...")
    for col in num_cols:
        X_train[col] = pd.to_numeric(X_train[col], errors='coerce').replace([np.inf, -np.inf], np.nan)
        X_val[col] = pd.to_numeric(X_val[col], errors='coerce').replace([np.inf, -np.inf], np.nan)
        X_test[col] = pd.to_numeric(X_test[col], errors='coerce').replace([np.inf, -np.inf], np.nan)
    
    # Build Preprocessing Pipeline
    # Numeric: impute missing with median. No scaler.
    num_pipeline = SimpleImputer(strategy='median')
    
    # Categorical: impute with most frequent, then one-hot encode
    # handle_unknown='ignore' prevents unseen categories from breaking transform
    cat_pipeline = ColumnTransformer(
        transformers=[
            ('imputer', SimpleImputer(strategy='most_frequent'), cat_cols)
        ], remainder='passthrough'
    )
    # We use a trick: impute first, then encode
    # A cleaner way using sklearn pipeline:
    from sklearn.pipeline import Pipeline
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
    
    print("Fitting preprocessor on Training set only...")
    X_train_processed = preprocessor.fit_transform(X_train)
    X_val_processed = preprocessor.transform(X_val)
    X_test_processed = preprocessor.transform(X_test)
    
    print(f"Processed feature shapes -> Train: {X_train_processed.shape}, Val: {X_val_processed.shape}, Test: {X_test_processed.shape}")
    
    # Extract numerical feature indices for robustness testing
    # The ColumnTransformer outputs num_cols first, then the OHE columns
    num_feature_indices = list(range(len(num_cols)))
    
    metadata = {
        'activity_train': act_train,
        'activity_val': act_val,
        'activity_test': act_test,
        'num_feature_indices': num_feature_indices,
        'feature_names': num_cols + list(preprocessor.named_transformers_['cat'].named_steps['ohe'].get_feature_names_out(cat_cols)) if cat_cols else num_cols
    }
    
    return X_train_processed, y_train, X_val_processed, y_val, X_test_processed, y_test, le, metadata
