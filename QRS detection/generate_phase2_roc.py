import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_curve, roc_auc_score, confusion_matrix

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
    
    X_v1 = extract_features_v1(X_raw)
    X_train, X_test, y_train, y_test = train_test_split(
        X_v1, y_binary, test_size=0.2, random_state=42, stratify=y_binary
    )
    
    rf = RandomForestClassifier(n_estimators=100, class_weight='balanced', random_state=42)
    rf.fit(X_train, y_train)
    y_probs = rf.predict_proba(X_test)[:, 1]
    
    fpr, tpr, thresholds = roc_curve(y_test, y_probs)
    auc = roc_auc_score(y_test, y_probs)
    
    # Metrics at default threshold 0.5
    y_pred_05 = (y_probs >= 0.5).astype(int)
    cm = confusion_matrix(y_test, y_pred_05)
    tn, fp, fn, tp = cm.ravel()
    rec_05 = tp / (tp + fn)
    spec_05 = tn / (tn + fp)
    
    # Find point on curve for 0.5
    idx_05 = np.abs(thresholds - 0.5).argmin()
    
    plt.figure(figsize=(8, 8))
    plt.plot(fpr, tpr, color='blue', lw=2, label=f'ROC Curve (AUC = {auc:.4f})')
    plt.scatter([fpr[idx_05]], [tpr[idx_05]], color='black', s=100, zorder=5, 
                label=f'Umbral 0.5\nRecall: {rec_05:.2%}\nSpec: {spec_05:.2%}')
    plt.plot([0, 1], [0, 1], color='gray', lw=1, linestyle='--')
    plt.xlabel('Tasa de Falsos Positivos (1 - Especificidad)')
    plt.ylabel('Sensibilidad (Recall)')
    plt.title('Fase 2: Curva ROC Inicial (Solo V1)')
    plt.legend(loc='lower right')
    plt.grid(True, alpha=0.3)
    
    plot_path = os.path.join(project_dir, 'fase_2_roc_curve.png')
    plt.savefig(plot_path, dpi=300)
    print(f"\nROC Fase 2 generada en: {plot_path}")
    print(f"AUC: {auc:.4f}")
    print(f"Recall @ 0.5: {rec_05:.4f}")
    print(f"Spec @ 0.5: {spec_05:.4f}")

if __name__ == "__main__":
    main()
