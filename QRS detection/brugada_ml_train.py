import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score, roc_curve

def extract_features(X):
    """
    Extract morphological features from both V1 and V2 leads.
    X contains segments of length 100 (50 for V1, 50 for V2).
    """
    all_features = []
    for combined_segment in X:
        # Split into V1 and V2
        seg_v1 = combined_segment[:50]
        seg_v2 = combined_segment[50:]
        
        feat_row = []
        for segment in [seg_v1, seg_v2]:
            samples = np.arange(len(segment))
            # 1. Slope
            slope, _ = np.polyfit(samples, segment, 1)
            # 2. Max amp
            max_val = np.max(segment)
            # 3. J-point proxy
            j_point = segment[10] if len(segment) > 10 else segment[0]
            # 4. Diff J-Max
            diff_j = max_val - j_point
            
            feat_row.extend([slope, max_val, j_point, diff_j])
            
        all_features.append(feat_row)
        
    return np.array(all_features)

from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score, precision_recall_curve

def train_model():
    project_dir = os.path.dirname(os.path.abspath(__file__))
    X_path = os.path.join(project_dir, 'X_segments.npy')
    y_path = os.path.join(project_dir, 'y_labels.npy')
    
    if not os.path.exists(X_path) or not os.path.exists(y_path):
        print("Dataset files not found. Run brugada_ml_preproc.py first.")
        return

    X_raw = np.load(X_path)
    y = np.load(y_path)
    
    print(f"Loaded {len(y)} segments.")
    
    # Extract Features
    X = extract_features(X_raw)
    feature_names = [
        'V1_Slope', 'V1_Max_Amp', 'V1_J_Point', 'V1_Diff_J',
        'V2_Slope', 'V2_Max_Amp', 'V2_J_Point', 'V2_Diff_J'
    ]
    
    # Train/Test Split
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    
    # Model: Random Forest
    rf = RandomForestClassifier(n_estimators=100, class_weight='balanced', random_state=42)
    rf.fit(X_train, y_train)
    
    # Probabilities
    y_probs = rf.predict_proba(X_test)[:, 1]
    
    # --- Precision-Recall Curve ---
    precisions, recalls, thresholds = precision_recall_curve(y_test, y_probs)
    
    # Find threshold for Recall >= 0.80
    target_recall = 0.80
    idx = np.where(recalls >= target_recall)[0][-1]
    optimal_threshold = thresholds[idx] if idx < len(thresholds) else thresholds[-1]
    
    print(f"\n--- Multi-Lead (V1+V2) Sensitivity Optimization ---")
    print(f"Optimal Threshold for Recall >= {target_recall:.2f}: {optimal_threshold:.4f}")
    
    # New Predictions
    y_pred_new = (y_probs >= optimal_threshold).astype(int)
    
    print("\n--- Classification Report (V1+V2 Optimized) ---")
    print(classification_report(y_test, y_pred_new))
    
    cm = confusion_matrix(y_test, y_pred_new)
    tn, fp, fn, tp = cm.ravel()
    sensitivity = tp / (tp + fn)
    specificity = tn / (tn + fp)
    
    print(f"Sensitivity (Recall): {sensitivity:.4f}")
    print(f"Specificity: {specificity:.4f}")
    print(f"ROC-AUC: {roc_auc_score(y_test, y_probs):.4f}")
    
    # Feature Importance
    print("\nFeature Importances:")
    importances = rf.feature_importances_
    sorted_idx = np.argsort(importances)[::-1]
    for i in sorted_idx:
        print(f"'{feature_names[i]}': {importances[i]:.4f}")
        
    # Visualization
    plt.figure(figsize=(18, 6))
    
    # 1. Precision-Recall Curve
    plt.subplot(1, 3, 1)
    plt.plot(recalls, precisions, 'b-', label='P-R Curve')
    plt.axvline(x=sensitivity, color='r', linestyle='--', label=f'Chosen Point (Recall={sensitivity:.2f})')
    plt.xlabel('Recall')
    plt.ylabel('Precision')
    plt.title('Precision-Recall Curve (V1+V2)')
    plt.legend()
    plt.grid(True)
    
    # 2. V1 Comparison
    plt.subplot(1, 3, 2)
    idx_b = np.where(y == 1)[0][0]
    idx_n = np.where(y == 0)[0][0]
    plt.plot(X_raw[idx_b][:50], label='Brugada V1', color='red')
    plt.plot(X_raw[idx_n][:50], label='Normal V1', color='blue')
    plt.title("Lead V1 Comparison")
    plt.legend()
    plt.grid(True)

    # 3. V2 Comparison
    plt.subplot(1, 3, 3)
    plt.plot(X_raw[idx_b][50:], label='Brugada V2', color='darkred', linestyle='--')
    plt.plot(X_raw[idx_n][50:], label='Normal V2', color='darkblue', linestyle='--')
    plt.title("Lead V2 Comparison")
    plt.legend()
    plt.grid(True)
    
    plt.tight_layout()
    plot_path = os.path.join(project_dir, 'brugada_multilead_analysis.png')
    plt.savefig(plot_path)
    print(f"\nMulti-lead analysis plot saved to: {plot_path}")
    plt.show()

if __name__ == "__main__":
    train_model()
