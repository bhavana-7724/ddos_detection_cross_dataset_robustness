import os
import glob
import pandas as pd
import joblib

def audit_bccc():
    print("Auditing BCCC Pipeline...")
    splits = joblib.load('../../checkpoints/splits.pkl')
    X_train = splits[0]
    bccc_features = X_train.columns.tolist()
    
    with open('../../reports/cross_dataset/existing_pipeline_audit.md', 'w') as f:
        f.write("# Existing Pipeline Audit\n\n")
        f.write("## BCCC Features\n")
        f.write(f"Total Features: {len(bccc_features)}\n\n")
        for feature in bccc_features:
            f.write(f"- {feature}\n")
    
    return set(bccc_features)

def inspect_cicids():
    csv_files = glob.glob('../../data/cicids2017/MachineLearningCVE/*.csv')
    all_features = set()
    label_distribution = {}
    
    schema_records = []
    
    for file in csv_files:
        filename = os.path.basename(file)
        print(f"Inspecting {filename}...")
        df = pd.read_csv(file, skipinitialspace=True, nrows=500000) # limit to avoid OOM while just auditing schemas and labels
        df.columns = df.columns.str.strip()
        
        row_count = len(df)
        col_count = len(df.columns)
        
        # Typically the label column in CICIDS2017 is 'Label'
        label_col = 'Label' if 'Label' in df.columns else df.columns[-1]
        labels = df[label_col].value_counts().to_dict()
        
        for k, v in labels.items():
            label_distribution[k] = label_distribution.get(k, 0) + v
            
        all_features.update(df.columns.tolist())
        
        schema_records.append({
            'filename': filename,
            'row_count': row_count,
            'col_count': col_count,
            'columns': ", ".join(df.columns.tolist())
        })

    pd.DataFrame(schema_records).to_csv('../../reports/cross_dataset/cicids2017_schema.csv', index=False)
    
    pd.DataFrame(list(label_distribution.items()), columns=['Label', 'Count']).to_csv('../../reports/cross_dataset/cicids2017_label_distribution.csv', index=False)
    
    return all_features

if __name__ == "__main__":
    os.makedirs('../../reports/cross_dataset', exist_ok=True)
    bccc_features = audit_bccc()
    cicids_features = inspect_cicids()
    
    common = bccc_features.intersection(cicids_features)
    bccc_only = bccc_features - cicids_features
    cicids_only = cicids_features - bccc_features
    
    with open('../../reports/cross_dataset/feature_alignment.csv', 'w') as f:
        f.write("BCCC_Feature,CICIDS_Feature,Compatibility,Reason,Selected\n")
        # exact match
        for feat in sorted(common):
            if feat != 'Label':
                f.write(f"{feat},{feat},exact compatible,Same name and meaning,Yes\n")
        # bccc only
        for feat in sorted(bccc_only):
            f.write(f"{feat},,BCCC-only,Not in CICIDS2017,No\n")
        # cicids only
        for feat in sorted(cicids_only):
            f.write(f",{feat},CICIDS-only,Not in BCCC,No\n")
    print("Done")
