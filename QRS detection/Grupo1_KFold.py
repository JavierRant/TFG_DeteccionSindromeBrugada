import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import GroupShuffleSplit
from sklearn.utils import resample
from sklearn.metrics import classification_report, confusion_matrix, f1_score
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset

# Set seeds for reproducibility
torch.manual_seed(42)
np.random.seed(42)

class BrugadaCNN(nn.Module):
    def __init__(self, num_classes=4):
        super(BrugadaCNN, self).__init__()
        self.features = nn.Sequential(
            nn.Conv1d(2, 16, kernel_size=7, padding=3),
            nn.BatchNorm1d(16),
            nn.ReLU(),
            nn.MaxPool1d(2),
            nn.Conv1d(16, 32, kernel_size=7, padding=3),
            nn.BatchNorm1d(32),
            nn.ReLU(),
            nn.MaxPool1d(2),
            nn.Conv1d(32, 64, kernel_size=5, padding=2),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.MaxPool1d(2),
            nn.Conv1d(64, 128, kernel_size=5, padding=2),
            nn.BatchNorm1d(128),
            nn.ReLU(),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(0.5),
            nn.Linear(128 * 6, 128),
            nn.ReLU(),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, num_classes)
        )
    def forward(self, x):
        x = self.features(x)
        x = self.classifier(x)
        return x

def train_cnn_kfold():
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

    # Reshape for CNN
    X_reshaped = []
    for x in X:
        X_reshaped.append(np.vstack((x[:50], x[50:])))
    X_reshaped = np.array(X_reshaped, dtype=np.float32)

    # 5-Fold Split
    gss = GroupShuffleSplit(n_splits=5, test_size=0.2, random_state=42)
    
    all_y_true = []
    all_y_pred = []
    fold_f1s = []

    print(f"\nStarting 5-Fold Cross-Validation (Phase 17 Style)...")
    
    for fold, (train_idx, test_idx) in enumerate(gss.split(X_reshaped, y, groups)):
        print(f"\n--- Training Fold {fold+1}/5 ---")
        X_train, X_test = X_reshaped[train_idx], X_reshaped[test_idx]
        y_train, y_test = y[train_idx], y[test_idx]
        
        # Upsampling inside Fold
        df_train = pd.DataFrame({'idx': np.arange(len(X_train)), 'target': y_train})
        target_count = len(df_train[df_train.target == 0])
        balanced_indices = [df_train[df_train.target == 0].idx.values]
        for i in [1, 2, 3]:
            df_minority = df_train[df_train.target == i]
            if len(df_minority) > 0:
                df_upsampled = resample(df_minority, replace=True, n_samples=target_count, random_state=42)
                balanced_indices.append(df_upsampled.idx.values)
        
        train_indices_bal = np.concatenate(balanced_indices)
        X_train_bal = X_train[train_indices_bal]
        y_train_bal = y_train[train_indices_bal]
        
        # DataLoaders
        train_ds = TensorDataset(torch.from_numpy(X_train_bal), torch.from_numpy(y_train_bal).long())
        train_loader = DataLoader(train_ds, batch_size=32, shuffle=True)
        
        # Model
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model = BrugadaCNN(num_classes=4).to(device)
        criterion = nn.CrossEntropyLoss()
        optimizer = optim.Adam(model.parameters(), lr=0.001)
        
        # Training (Reduced epochs for faster K-Fold demonstration if needed, but 20 is a good middle ground)
        model.train()
        for epoch in range(20):
            for batch_X, batch_y in train_loader:
                batch_X, batch_y = batch_X.to(device), batch_y.to(device)
                optimizer.zero_grad()
                outputs = model(batch_X)
                loss = criterion(outputs, batch_y)
                loss.backward()
                optimizer.step()
        
        # Evaluation
        model.eval()
        with torch.no_grad():
            test_inputs = torch.from_numpy(X_test).to(device)
            test_outputs = model(test_inputs)
            y_pred = torch.argmax(test_outputs, dim=1).cpu().numpy()
        
        all_y_true.extend(y_test)
        all_y_pred.extend(y_pred)
        
        f1 = f1_score(y_test, y_pred, average='macro')
        fold_f1s.append(f1)
        print(f"Fold {fold+1} F1-Macro: {f1:.4f}")

    # Aggregate Results
    print(f"\nAverage F1-Macro Across Folds: {np.mean(fold_f1s):.4f}")
    print("\n--- Aggregate CNN Classification Report ---")
    print(classification_report(all_y_true, all_y_pred, target_names=class_names))

    # Aggregate Confusion Matrix
    cm = confusion_matrix(all_y_true, all_y_pred)
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Greens', 
                xticklabels=class_names, yticklabels=class_names)
    plt.xlabel('Predicted')
    plt.ylabel('Actual')
    plt.title('Aggregate CNN Confusion Matrix (5-Fold Cross-Validation)')
    
    plot_path = os.path.join(project_dir, 'brugada_cnn_kfold_cm.png')
    plt.savefig(plot_path)
    print(f"\nAggregate matrix saved to: {plot_path}", flush=True)

if __name__ == "__main__":
    train_cnn_kfold()
