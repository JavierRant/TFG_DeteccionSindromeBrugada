import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import GroupShuffleSplit
from sklearn.ensemble import AdaBoostClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import classification_report, confusion_matrix, f1_score
from sklearn.utils import resample

# Set seeds for reproducibility
np.random.seed(42)

def train_adaboost_kfold():
    project_dir = os.path.dirname(os.path.abspath(__file__))
    class_names = ['Normal (N)', 'Abnormal (A)', 'Brugada (B)', 'Possible (P)']
    
    # Load data
    try:
        X = np.load(os.path.join(project_dir, 'X_segments.npy'))
        y = np.load(os.path.join(project_dir, 'y_labels.npy'))
        groups = np.load(os.path.join(project_dir, 'y_groups.npy'))
        print(f"Loaded {len(X)} segments from {len(np.unique(groups))} patients.")
    except Exception as e:
        print(f"Error loading data: {e}")
        return

    # 5-Fold Split
    gss = GroupShuffleSplit(n_splits=5, test_size=0.2, random_state=42)
    
    all_y_true = []
    all_y_pred = []
    fold_f1s = []

    print(f"\nStarting 5-Fold Cross-Validation for AdaBoost Ensemble...")
    
    for fold, (train_idx, test_idx) in enumerate(gss.split(X, y, groups)):
        print(f"\n--- Training Fold {fold+1}/5 ---", flush=True)
        X_train, X_test = X[train_idx], X[test_idx]
        y_train, y_test = y[train_idx], y[test_idx]
        
        # Upsampling inside Fold
        df_train = pd.DataFrame(X_train)
        df_train['target'] = y_train
        target_count = len(df_train[df_train.target == 0])
        balanced_dfs = [df_train[df_train.target == 0]]
        for i in [1, 2, 3]:
            df_minority = df_train[df_train.target == i]
            if len(df_minority) > 0:
                df_upsampled = resample(df_minority, replace=True, n_samples=target_count, random_state=42)
                balanced_dfs.append(df_upsampled)
        
        df_train_bal = pd.concat(balanced_dfs)
        X_train_bal = df_train_bal.drop('target', axis=1).values
        y_train_bal = df_train_bal.target.values
        
        # Model: AdaBoost with Decision Trees
        model = AdaBoostClassifier(
            estimator=DecisionTreeClassifier(max_depth=1),
            n_estimators=100,
            learning_rate=0.5,
            random_state=42
        )
        
        # Train
        model.fit(X_train_bal, y_train_bal)
        
        # Evaluation
        y_pred = model.predict(X_test)
        
        all_y_true.extend(y_test)
        all_y_pred.extend(y_pred)
        
        f1 = f1_score(y_test, y_pred, average='macro')
        fold_f1s.append(f1)
        print(f"Fold {fold+1} F1-Macro: {f1:.4f}", flush=True)

    # Aggregate Results
    print(f"\nAverage F1-Macro Across Folds: {np.mean(fold_f1s):.4f}", flush=True)
    print("\n--- Aggregate AdaBoost Classification Report ---")
    print(classification_report(all_y_true, all_y_pred, target_names=class_names))

    # Aggregate Confusion Matrix
    cm = confusion_matrix(all_y_true, all_y_pred)
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Purples', 
                xticklabels=class_names, yticklabels=class_names)
    plt.xlabel('Predicted')
    plt.ylabel('Actual')
    plt.title('Aggregate AdaBoost Confusion Matrix (5-Fold Cross-Validation)')
    
    plot_path = os.path.join(project_dir, 'brugada_adaboost_kfold_cm.png')
    plt.savefig(plot_path)
    print(f"\nAggregate matrix saved to: {plot_path}", flush=True)

if __name__ == "__main__":
    train_adaboost_kfold()
