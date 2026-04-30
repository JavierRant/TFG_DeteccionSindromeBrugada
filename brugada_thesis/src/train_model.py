import pandas as pd
import numpy as np
import os
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
import joblib

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, 'data')
FEATURES_CSV = os.path.join(DATA_DIR, 'extracted_features.csv')
MODEL_PATH = os.path.join(BASE_DIR, 'brugada_model.joblib')

def train_brugada_model():
    FEATURES_BRUGADA = os.path.join(DATA_DIR, 'extracted_features.csv')
    FEATURES_MITDB = os.path.join(DATA_DIR, 'mitdb_features.csv')
    
    dfs = []
    if os.path.exists(FEATURES_BRUGADA):
        dfs.append(pd.read_csv(FEATURES_BRUGADA))
    if os.path.exists(FEATURES_MITDB):
        dfs.append(pd.read_csv(FEATURES_MITDB))
        
    if not dfs:
        print("No feature files found.")
        return

    # 1. Load and merge data
    df = pd.concat(dfs, ignore_index=True)
    
    # Drop rows with NaN if any
    df = df.dropna()
    
    # 2. Group labels: We treat 1 (Confirmed Brugada) and 2 (Other Brugada/Atypical) as Positive (1)
    # and 0 (Controls and MITDB normals) as Negative (0)
    df['target'] = df['label'].apply(lambda x: 1 if x in [1, 2] else 0)
    
    # 3. Features selection
    feature_cols = ['j_amp', 't_amp', 'r_amp', 'st_mid_amp', 'st_slope', 'qrs_duration', 't_polarity']
    X = df[feature_cols]
    y = df['target']
    
    print(f"Dataset Size: {len(df)} beats")
    print(f"Class Distribution:\n{y.value_counts()}")
    
    # 4. Balancing: The dataset is likely imbalanced (more controls)
    # Simple undersampling of the majority class for demonstration
    pos_indices = y[y == 1].index
    neg_indices = y[y == 0].index
    
    if len(neg_indices) > len(pos_indices):
        neg_indices_sampled = np.random.choice(neg_indices, size=len(pos_indices), replace=False)
        balanced_indices = np.concatenate([pos_indices, neg_indices_sampled])
        X = X.loc[balanced_indices]
        y = y.loc[balanced_indices]
        print(f"\nBalanced Dataset Size: {len(X)} beats")
        
    # 5. Split data
    # (Optional: split by patient_id instead of beat to avoid data leakage)
    # However, for a simple first pass, we split by beat:
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    
    # 6. Train Model
    print("\nTraining Random Forest Classifier...")
    model = RandomForestClassifier(n_estimators=100, random_state=42)
    model.fit(X_train, y_train)
    
    # 7. Evaluate
    y_pred = model.predict(X_test)
    
    print("\n--- Model Evaluation ---")
    print(f"Accuracy: {accuracy_score(y_test, y_pred):.4f}")
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred))
    
    cm = confusion_matrix(y_test, y_pred)
    print("\nConfusion Matrix:")
    print(cm)
    
    # 8. Feature Importance
    importances = pd.Series(model.feature_importances_, index=feature_cols).sort_values(ascending=False)
    print("\nFeature Importances:")
    print(importances)
    
    # 9. Save model
    joblib.dump(model, MODEL_PATH)
    print(f"\nModel saved to {MODEL_PATH}")

if __name__ == "__main__":
    train_brugada_model()
