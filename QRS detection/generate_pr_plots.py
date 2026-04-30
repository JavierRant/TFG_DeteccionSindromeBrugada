import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import precision_recall_curve, average_precision_score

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
    
    # Baseline precision (ratio of positives)
    baseline = np.sum(y_binary) / len(y_binary)
    
    # ---------------------------------------------------------
    # 1. V1 Only
    # ---------------------------------------------------------
    X_v1 = extract_features_v1(X_raw)
    X_train_v1, X_test_v1, y_train, y_test = train_test_split(
        X_v1, y_binary, test_size=0.2, random_state=42, stratify=y_binary
    )
    
    rf_v1 = RandomForestClassifier(n_estimators=100, class_weight='balanced', random_state=42)
    rf_v1.fit(X_train_v1, y_train)
    y_probs_v1 = rf_v1.predict_proba(X_test_v1)[:, 1]
    
    p_v1, r_v1, thresholds_v1 = precision_recall_curve(y_test, y_probs_v1)
    ap_v1 = average_precision_score(y_test, y_probs_v1)
    
    # Point for Threshold 0.12
    # thresholds_v1 has length len(p_v1)-1
    idx_opt = np.abs(thresholds_v1 - 0.12).argmin()
    p_opt = p_v1[idx_opt]
    r_opt = r_v1[idx_opt]
    
    # ---------------------------------------------------------
    # 2. V1 + V2
    # ---------------------------------------------------------
    X_v1_v2 = extract_features_v1_v2(X_raw)
    X_train_v1v2, X_test_v1v2, _, _ = train_test_split(
        X_v1_v2, y_binary, test_size=0.2, random_state=42, stratify=y_binary
    )
    
    rf_v1v2 = RandomForestClassifier(n_estimators=100, class_weight='balanced', random_state=42)
    rf_v1v2.fit(X_train_v1v2, y_train)
    y_probs_v1v2 = rf_v1v2.predict_proba(X_test_v1v2)[:, 1]
    
    p_v1v2, r_v1v2, _ = precision_recall_curve(y_test, y_probs_v1v2)
    ap_v1v2 = average_precision_score(y_test, y_probs_v1v2)
    
    # ---------------------------------------------------------
    # Plotting
    # ---------------------------------------------------------
    plt.figure(figsize=(18, 6))
    
    # Plot 1: V1 Precision-Recall
    plt.subplot(1, 3, 1)
    plt.plot(r_v1, p_v1, color='blue', lw=2, label=f'V1 P-R (AP = {ap_v1:.4f})')
    plt.axhline(y=baseline, color='gray', lw=1, linestyle='--', label=f'Azar (Prec={baseline:.4f})')
    plt.xlabel('Recall (Sensibilidad)')
    plt.ylabel('Precision')
    plt.title('Curva Precision-Recall (Solo V1)')
    plt.legend(loc='upper right')
    plt.grid(True, alpha=0.3)
    
    # Plot 2: V1 Optimized Point
    plt.subplot(1, 3, 2)
    plt.plot(r_v1, p_v1, color='blue', lw=2, alpha=0.5, label='V1 P-R')
    plt.scatter([r_opt], [p_opt], color='red', s=100, zorder=5, label=f'Umbral 0.12\nRecall: {r_opt:.2%}\nPrec: {p_opt:.2%}')
    plt.axhline(y=baseline, color='gray', lw=1, linestyle='--')
    plt.xlabel('Recall (Sensibilidad)')
    plt.ylabel('Precision')
    plt.title('Punto de Operación Clínico (V1)')
    plt.legend(loc='upper right')
    plt.grid(True, alpha=0.3)
    
    # Plot 3: V1+V2 Precision-Recall
    plt.subplot(1, 3, 3)
    plt.plot(r_v1v2, p_v1v2, color='green', lw=2, label=f'V1+V2 P-R (AP = {ap_v1v2:.4f})')
    plt.axhline(y=baseline, color='gray', lw=1, linestyle='--', label='Azar')
    plt.xlabel('Recall (Sensibilidad)')
    plt.ylabel('Precision')
    plt.title('V1 + V2: Mejora en Desbalance de Clases')
    plt.legend(loc='upper right')
    plt.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plot_path = os.path.join(project_dir, 'fases_2_3_4_pr_curves.png')
    plt.savefig(plot_path, dpi=300)
    print(f"\nGráficos P-R generados exitosamente en: {plot_path}")
    print(f"AP Fase 2 (V1): {ap_v1:.4f}")
    print(f"AP Fase 4 (V1+V2): {ap_v1v2:.4f}")

if __name__ == "__main__":
    main()
