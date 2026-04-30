import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import GroupKFold
from sklearn.utils import resample
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import AdaBoostClassifier, VotingClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import classification_report, confusion_matrix, f1_score

def train_ensemble_model():
    project_dir = os.path.dirname(os.path.abspath(__file__))
    
    # Load data
    try:
        X = np.load(os.path.join(project_dir, 'X_segments.npy'))
        y = np.load(os.path.join(project_dir, 'y_labels.npy'))
        groups = np.load(os.path.join(project_dir, 'y_groups.npy'))
        print(f"Loaded {len(X)} segments from {len(np.unique(groups))} patients.")
    except Exception as e:
        print(f"Error loading data: {e}")
        return

    # Cross-validation setup
    gkf = GroupKFold(n_splits=5)
    
    all_y_true = []
    all_y_pred = []
    fold_f1s = []

    print("\nStarting 5-Fold Group Cross-Validation (LR + AdaBoost Ensemble)...")
    
    for fold, (train_idx, test_idx) in enumerate(gkf.split(X, y, groups)):
        print(f"\n--- Fold {fold+1}/5 ---")
        
        X_train_fold, X_test_fold = X[train_idx], X[test_idx]
        y_train_fold, y_test_fold = y[train_idx], y[test_idx]
        
        # Upsampling on Training Fold
        df_train = pd.DataFrame(X_train_fold)
        df_train['target'] = y_train_fold
        
        df_majority = df_train[df_train.target == 0]
        target_count = len(df_majority)
        
        balanced_dfs = [df_majority]
        for i in [1, 2, 3]: # A, B, P
            df_minority = df_train[df_train.target == i]
            if len(df_minority) > 0:
                df_upsampled = resample(df_minority, replace=True, n_samples=target_count, random_state=42)
                balanced_dfs.append(df_upsampled)
        
        df_train_bal = pd.concat(balanced_dfs)
        X_train_bal = df_train_bal.drop('target', axis=1).values
        y_train_bal = df_train_bal.target.values
        
        # Model Definition: Voting Classifier (LR + AdaBoost)
        log_reg = LogisticRegression(solver='lbfgs', max_iter=2000, random_state=42)
        ada_boost = AdaBoostClassifier(
            estimator=DecisionTreeClassifier(max_depth=1), 
            n_estimators=50, 
            random_state=42
        )
        
        ensemble = VotingClassifier(
            estimators=[('lr', log_reg), ('ada', ada_boost)], 
            voting='soft'
        )
        
        # Pipeline: Scaling + Ensemble
        pipeline = Pipeline([
            ('scaler', StandardScaler()),
            ('ensemble', ensemble)
        ])
        
        # Train
        pipeline.fit(X_train_bal, y_train_bal)
        
        # Prediction
        y_pred_fold = pipeline.predict(X_test_fold)
        
        # Metrics
        f1 = f1_score(y_test_fold, y_pred_fold, average='macro')
        fold_f1s.append(f1)
        all_y_true.extend(y_test_fold)
        all_y_pred.extend(y_pred_fold)
        print(f"Fold {fold+1} F1-Macro: {f1:.4f}")

    print(f"\nAverage F1-Macro across folds: {np.mean(fold_f1s):.4f}")

    # Final Evaluation Report
    class_names = ['Normal (N)', 'Abnormal (A)', 'Brugada (B)', 'Possible (P)']
    print("\n--- Final Ensemble (LR+Ada) Aggregate Classification Report ---")
    print(classification_report(all_y_true, all_y_pred, target_names=class_names))

    # Confusion Matrix Plot
    cm = confusion_matrix(all_y_true, all_y_pred)
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Purples', 
                xticklabels=class_names, yticklabels=class_names)
    plt.xlabel('Predicted')
    plt.ylabel('Actual')
    plt.title('Final Ensemble (LR+Ada) Confusion Matrix\nAggregate Across Folds')
    
    plot_path = os.path.join(project_dir, 'brugada_ens_confusion_matrix.png')
    plt.savefig(plot_path)
    print(f"\nEnsemble confusion matrix saved to: {plot_path}")
    
    plt.show()

if __name__ == "__main__":
    train_ensemble_model()
