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
    
    # Create binary labels: 1 if brugada > 0, else 0
    # Create a mapping from patient_id to brugada diagnosis
    brugada_map = metadata.set_index('patient_id')['brugada'].to_dict()
    # Handle possible string matching issues
    brugada_map = {str(k): int(v > 0) for k, v in brugada_map.items()}
    y_binary = np.array([brugada_map.get(str(g), 0) for g in groups])
    
    # ---------------------------------------------------------
    # 1. Phase 2: V1 Only (No Optimization)
    # ---------------------------------------------------------
    X_v1 = extract_features_v1(X_raw)
    X_train_v1, X_test_v1, y_train, y_test = train_test_split(
        X_v1, y_binary, test_size=0.2, random_state=42, stratify=y_binary
    )
    
    rf_v1 = RandomForestClassifier(n_estimators=100, class_weight='balanced', random_state=42)
    rf_v1.fit(X_train_v1, y_train)
    y_probs_v1 = rf_v1.predict_proba(X_test_v1)[:, 1]
    
    fpr_v1, tpr_v1, thresholds_v1 = roc_curve(y_test, y_probs_v1)
    auc_v1 = roc_auc_score(y_test, y_probs_v1)
    
    # ---------------------------------------------------------
    # 2. Phase 3: V1 Only (Threshold Optimization)
    # ---------------------------------------------------------
    # Find the threshold closest to 0.12
    idx_opt = np.abs(thresholds_v1 - 0.12).argmin()
    fpr_opt = fpr_v1[idx_opt]
    tpr_opt = tpr_v1[idx_opt]
    
    # ---------------------------------------------------------
    # 3. Phase 4: V1 + V2
    # ---------------------------------------------------------
    X_v1_v2 = extract_features_v1_v2(X_raw)
    X_train_v1v2, X_test_v1v2, _, _ = train_test_split(
        X_v1_v2, y_binary, test_size=0.2, random_state=42, stratify=y_binary
    )
    
    rf_v1v2 = RandomForestClassifier(n_estimators=100, class_weight='balanced', random_state=42)
    rf_v1v2.fit(X_train_v1v2, y_train)
    y_probs_v1v2 = rf_v1v2.predict_proba(X_test_v1v2)[:, 1]
    
    fpr_v1v2, tpr_v1v2, thresholds_v1v2 = roc_curve(y_test, y_probs_v1v2)
    auc_v1v2 = roc_auc_score(y_test, y_probs_v1v2)
    
    # ---------------------------------------------------------
    # Plotting all three requested views
    # ---------------------------------------------------------
    plt.figure(figsize=(18, 6))
    
    # Plot 1: Phase 2 (V1 Base)
    plt.subplot(1, 3, 1)
    plt.plot(fpr_v1, tpr_v1, color='blue', lw=2, label=f'V1 ROC (AUC = {auc_v1:.4f})')
    plt.plot([0, 1], [0, 1], color='gray', lw=1, linestyle='--')
    plt.xlabel('Tasa de Falsos Positivos (FPR)')
    plt.ylabel('Sensibilidad / Recall (TPR)')
    plt.title('Fase 2: Curva ROC Inicial (Solo V1)')
    plt.legend(loc='lower right')
    plt.grid(True, alpha=0.3)
    
    # Plot 2: Phase 3 (V1 Optimized Threshold)
    plt.subplot(1, 3, 2)
    plt.plot(fpr_v1, tpr_v1, color='blue', lw=2, alpha=0.5, label=f'V1 ROC')
    plt.scatter([fpr_opt], [tpr_opt], color='red', s=100, zorder=5, label=f'Umbral 0.12\nRecall: {tpr_opt:.2%}')
    plt.plot([0, 1], [0, 1], color='gray', lw=1, linestyle='--')
    plt.xlabel('Tasa de Falsos Positivos (FPR)')
    plt.ylabel('Sensibilidad / Recall (TPR)')
    plt.title('Fase 3: Optimización de Sensibilidad (V1)')
    plt.legend(loc='lower right')
    plt.grid(True, alpha=0.3)
    
    # Plot 3: Phase 4 (V1 + V2)
    plt.subplot(1, 3, 3)
    plt.plot(fpr_v1v2, tpr_v1v2, color='green', lw=2, label=f'V1+V2 ROC (AUC = {auc_v1v2:.4f})')
    plt.plot([0, 1], [0, 1], color='gray', lw=1, linestyle='--')
    plt.xlabel('Tasa de Falsos Positivos (FPR)')
    plt.ylabel('Sensibilidad / Recall (TPR)')
    plt.title('Fase 4: Multi-Derivación (V1 + V2)')
    plt.legend(loc='lower right')
    plt.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plot_path = os.path.join(project_dir, 'fases_2_3_4_roc_curves.png')
    plt.savefig(plot_path, dpi=300)
    print(f"\nGráficos generados exitosamente en: {plot_path}")
    print(f"AUC Fase 2 (V1): {auc_v1:.4f}")
    print(f"AUC Fase 4 (V1+V2): {auc_v1v2:.4f}")
    plt.show()

if __name__ == "__main__":
    main()
