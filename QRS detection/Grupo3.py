import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import GroupShuffleSplit, GridSearchCV
from sklearn.svm import SVC
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
from sklearn.utils import resample
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline

def train_optimized_brugada_svm():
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

    # 1. Patient-Wise Split (GroupShuffleSplit)
    # This ensures that segments from the same patient aren't in both train/test
    gss = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
    train_idx, test_idx = next(gss.split(X, y, groups))
    
    X_train_raw, X_test_raw = X[train_idx], X[test_idx]
    y_train_raw, y_test = y[train_idx], y[test_idx]
    groups_train = groups[train_idx]
    
    print(f"Train set: {len(X_train_raw)} segments ({len(np.unique(groups_train))} patients)")
    print(f"Test set: {len(X_test_raw)} segments ({len(np.unique(groups[test_idx]))} patients)")

    # 2. Dataset Balancing (Upsampling on Train set ONLY)
    df_train = pd.DataFrame(X_train_raw)
    df_train['target'] = y_train_raw
    df_train['group'] = groups_train
    
    df_majority = df_train[df_train.target == 0]
    target_count = len(df_majority)
    
    balanced_dfs = [df_majority]
    for i in [1, 2, 3]: # A, B, P
        df_minority = df_train[df_train.target == i]
        if len(df_minority) > 0:
            df_upsampled = resample(df_minority, replace=True, n_samples=target_count, random_state=42)
            balanced_dfs.append(df_upsampled)
    
    df_train_balanced = pd.concat(balanced_dfs)
    X_train = df_train_balanced.drop(['target', 'group'], axis=1).values
    y_train = df_train_balanced.target.values
    
    print(f"\nTraining set balanced via upsampling to {target_count} samples per class.")

    # 3. Grid Search for best Kernel/Hyperparameters
    # We use a smaller parameter grid to keep execution time reasonable
    param_grid = [
        {'svm__kernel': ['linear'], 'svm__C': [0.1, 1, 10]},
        {'svm__kernel': ['rbf'], 'svm__C': [1, 10], 'svm__gamma': ['scale', 0.1, 0.01]},
        {'svm__kernel': ['poly'], 'svm__degree': [2, 3], 'svm__C': [1]}
    ]

    pipeline = Pipeline([
        ('scaler', StandardScaler()),
        ('svm', SVC(probability=True, random_state=42))
    ])

    print("\nStarting GridSearchCV (this might take a few minutes)...")
    # Using 3-fold cross-validation on the train set
    grid_search = GridSearchCV(pipeline, param_grid, cv=3, scoring='f1_macro', n_jobs=-1, verbose=1)
    grid_search.fit(X_train, y_train)

    print(f"\nBest Parameters: {grid_search.best_params_}")
    print(f"Best Cross-Validation Score (F1 Macro): {grid_search.best_score_:.4f}")

    # 4. Final Evaluation on UNSEEN Test Set
    best_model = grid_search.best_estimator_
    y_pred = best_model.predict(X_test_raw)
    
    print("\n--- Optimized SVM Classification Report (Test Set) ---")
    class_names = ['Normal (N)', 'Abnormal (A)', 'Brugada (B)', 'Possible (P)']
    print(classification_report(y_test, y_pred, target_names=class_names))
    print(f"Overall Accuracy: {accuracy_score(y_test, y_pred):.4f}")

    # 5. Visualization: Confusion Matrix
    cm = confusion_matrix(y_test, y_pred)
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Greens', 
                xticklabels=class_names, yticklabels=class_names)
    plt.xlabel('Predicted')
    plt.ylabel('Actual')
    plt.title(f'Optimized SVM Confusion Matrix\n(Best: {grid_search.best_params_["svm__kernel"]} kernel)')
    
    plot_path = os.path.join(project_dir, 'brugada_svm_optimized_cm.png')
    plt.savefig(plot_path)
    print(f"\nOptimized confusion matrix saved to: {plot_path}")
    
    # 6. Heatmap of Grid Search Results (Summary)
    results_df = pd.DataFrame(grid_search.cv_results_)
    # Filter only relevant columns for printing
    print("\nTop 5 GridSearch Result Combinations:")
    print(results_df[['params', 'mean_test_score', 'rank_test_score']].sort_values('rank_test_score').head(5))

    plt.show()

if __name__ == "__main__":
    train_optimized_brugada_svm()
