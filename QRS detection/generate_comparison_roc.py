import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_curve, roc_auc_score

def extract_features_v1(X):
    all_features = []
    for combined_segment in X:
        seg_v1 = combined_segment[:50]
        samples = np.arange(len(seg_v1))
        slope, _ = np.polyfit(samples, seg_v1, 1)
        max_val = np.max(seg_v1)
        j_point = seg_v1[10] if len(seg_v1) > 10 else seg_v1[0]
        diff_j = max_val - j_point
        all_features.append([slope, max_val, j_point, diff_j])
    return np.array(all_features)

def extract_features_v1_v2(X):
    all_features = []
    for combined_segment in X:
        seg_v1 = combined_segment[:50]
        seg_v2 = combined_segment[50:]
        feat_row = []
        for segment in [seg_v1, seg_v2]:
            samples = np.arange(len(segment))
            slope, _ = np.polyfit(samples, segment, 1)
            max_val = np.max(segment)
            j_point = segment[10] if len(segment) > 10 else segment[0]
            diff_j = max_val - j_point
            feat_row.extend([slope, max_val, j_point, diff_j])
        all_features.append(feat_row)
    return np.array(all_features)

def main():
    project_dir = os.path.dirname(os.path.abspath(__file__))
    X_path = os.path.join(project_dir, 'X_segments.npy')
    groups_path = os.path.join(project_dir, 'y_groups.npy')
    meta_path = os.path.join(project_dir, 'metadata.csv')
    
    X_raw = np.load(X_path)
    groups = np.load(groups_path).astype(str)
    metadata = pd.read_csv(meta_path)
    
    brugada_map = metadata.set_index('patient_id')['brugada'].to_dict()
    brugada_map = {str(k): int(v > 0) for k, v in brugada_map.items()}
    y_binary = np.array([brugada_map.get(str(g), 0) for g in groups])
    
    # 1. V1 Model
    X_v1 = extract_features_v1(X_raw)
    X_train_v1, X_test_v1, y_train, y_test = train_test_split(
        X_v1, y_binary, test_size=0.2, random_state=42, stratify=y_binary
    )
    rf_v1 = RandomForestClassifier(n_estimators=100, class_weight='balanced', random_state=42)
    rf_v1.fit(X_train_v1, y_train)
    y_probs_v1 = rf_v1.predict_proba(X_test_v1)[:, 1]
    fpr_v1, tpr_v1, _ = roc_curve(y_test, y_probs_v1)
    auc_v1 = roc_auc_score(y_test, y_probs_v1)
    
    # 2. V1 + V2 Model
    X_v1_v2 = extract_features_v1_v2(X_raw)
    X_train_v1v2, X_test_v1v2, _, _ = train_test_split(
        X_v1_v2, y_binary, test_size=0.2, random_state=42, stratify=y_binary
    )
    rf_v1v2 = RandomForestClassifier(n_estimators=100, class_weight='balanced', random_state=42)
    rf_v1v2.fit(X_train_v1v2, y_train)
    y_probs_v1v2 = rf_v1v2.predict_proba(X_test_v1v2)[:, 1]
    fpr_v1v2, tpr_v1v2, _ = roc_curve(y_test, y_probs_v1v2)
    auc_v1v2 = roc_auc_score(y_test, y_probs_v1v2)
    
    plt.figure(figsize=(10, 8))
    plt.plot(fpr_v1, tpr_v1, color='blue', lw=2, label=f'Solo V1 (AUC = {auc_v1:.4f})')
    plt.plot(fpr_v1v2, tpr_v1v2, color='green', lw=2, label=f'Multi-Derivación V1+V2 (AUC = {auc_v1v2:.4f})')
    plt.plot([0, 1], [0, 1], color='gray', lw=1, linestyle='--')
    plt.xlabel('Tasa de Falsos Positivos (1 - Especificidad)')
    plt.ylabel('Sensibilidad (Recall)')
    plt.title('Comparativa de Curvas ROC: V1 vs V1+V2')
    plt.legend(loc='lower right')
    plt.grid(True, alpha=0.3)
    
    plot_path = os.path.join(project_dir, 'comparativa_roc_v1_v2.png')
    plt.savefig(plot_path, dpi=300)
    print(f"\nImagen comparativa ROC generada en: {plot_path}")

if __name__ == "__main__":
    main()
