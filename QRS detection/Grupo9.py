import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import GroupKFold
from sklearn.utils import resample
from sklearn.metrics import classification_report, confusion_matrix, f1_score
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset

# Set seeds for reproducibility
torch.manual_seed(42)
np.random.seed(42)

class BrugadaLSTM(nn.Module):
    def __init__(self, input_dim, hidden_dim1=32, hidden_dim2=16, num_classes=4):
        super(BrugadaLSTM, self).__init__()
        self.lstm1 = nn.LSTM(input_dim, hidden_dim1, batch_first=True)
        self.bn1 = nn.BatchNorm1d(hidden_dim1)
        self.dropout1 = nn.Dropout(0.2)
        
        self.lstm2 = nn.LSTM(hidden_dim1, hidden_dim2, batch_first=True)
        self.bn2 = nn.BatchNorm1d(hidden_dim2)
        self.dropout2 = nn.Dropout(0.2)
        
        self.fc1 = nn.Linear(hidden_dim2, 32)
        self.relu = nn.ReLU()
        self.fc2 = nn.Linear(32, num_classes)
        
    def forward(self, x):
        # LSTM 1
        out, _ = self.lstm1(x)
        # We need to take the last time step for BN if not returning sequences, 
        # but here we follow Kaggle: 2 layers. 
        # For simplicity in Torch: take output of last time step for layer 1 if layer 2 only takes that?
        # NO, typically LSTM stacks return sequences.
        # Let's return sequences from lstm1.
        
        out = self.dropout1(self.bn1(out.transpose(1, 2)).transpose(1, 2))
        
        # LSTM 2
        out, (hn, cn) = self.lstm2(out)
        # Take the hidden state of the last time step
        feat = hn[-1] 
        
        out = self.dropout2(self.bn2(feat))
        out = self.fc1(out)
        out = self.relu(out)
        out = self.fc2(out)
        return out

def train_lstm_pytorch():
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

    # Reshape for LSTM: (samples, 50, 2)
    X_reshaped = []
    for x in X:
        v1 = x[:50]
        v2 = x[50:]
        combined = np.column_stack((v1, v2)) # (50, 2)
        X_reshaped.append(combined)
    X_reshaped = np.array(X_reshaped, dtype=np.float32)
    
    # Cross-validation setup
    gkf = GroupKFold(n_splits=5)
    
    all_y_true = []
    all_y_pred = []
    fold_f1s = []

    print("\nStarting 5-Fold Group Cross-Validation (PyTorch)...")
    
    for fold, (train_idx, test_idx) in enumerate(gkf.split(X_reshaped, y, groups)):
        print(f"\n--- Fold {fold+1}/5 ---")
        
        X_train_fold, X_test_fold = X_reshaped[train_idx], X_reshaped[test_idx]
        y_train_fold, y_test_fold = y[train_idx], y[test_idx]
        
        # Upsampling
        df_train = pd.DataFrame({'idx': np.arange(len(X_train_fold)), 'target': y_train_fold})
        df_majority = df_train[df_train.target == 0]
        target_count = len(df_majority)
        
        balanced_indices = [df_majority.idx.values]
        for i in [1, 2, 3]:
            df_minority = df_train[df_train.target == i]
            if len(df_minority) > 0:
                df_upsampled = resample(df_minority, replace=True, n_samples=target_count, random_state=42)
                balanced_indices.append(df_upsampled.idx.values)
        
        train_indices_balanced = np.concatenate(balanced_indices)
        X_train_bal = X_train_fold[train_indices_balanced]
        y_train_bal = y_train_fold[train_indices_balanced]
        
        # DataLoader
        train_ds = TensorDataset(torch.from_numpy(X_train_bal), torch.from_numpy(y_train_bal).long())
        train_loader = DataLoader(train_ds, batch_size=32, shuffle=True)
        
        # Model, Loss, Optimizer
        model = BrugadaLSTM(input_dim=2)
        criterion = nn.CrossEntropyLoss()
        optimizer = optim.Adam(model.parameters(), lr=0.001)
        
        # Training loop
        model.train()
        for epoch in range(30):
            for batch_X, batch_y in train_loader:
                optimizer.zero_grad()
                outputs = model(batch_X)
                loss = criterion(outputs, batch_y)
                loss.backward()
                optimizer.step()
        
        # Evaluation
        model.eval()
        with torch.no_grad():
            test_outputs = model(torch.from_numpy(X_test_fold))
            y_pred_fold = torch.argmax(test_outputs, dim=1).numpy()
        
        f1 = f1_score(y_test_fold, y_pred_fold, average='macro')
        fold_f1s.append(f1)
        all_y_true.extend(y_test_fold)
        all_y_pred.extend(y_pred_fold)
        print(f"Fold {fold+1} F1-Macro: {f1:.4f}")

    print(f"\nAverage F1-Macro: {np.mean(fold_f1s):.4f}")

    # Report
    class_names = ['Normal (N)', 'Abnormal (A)', 'Brugada (B)', 'Possible (P)']
    print("\n--- LSTM Aggregate Classification Report (PyTorch) ---")
    print(classification_report(all_y_true, all_y_pred, target_names=class_names))

    # Plot Confusion Matrix
    cm = confusion_matrix(all_y_true, all_y_pred)
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Purples', 
                xticklabels=class_names, yticklabels=class_names)
    plt.xlabel('Predicted')
    plt.ylabel('Actual')
    plt.title('LSTM Confusion Matrix (PyTorch Aggregate)')
    
    plot_path = os.path.join(project_dir, 'brugada_lstm_confusion_matrix.png')
    plt.savefig(plot_path)
    print(f"\nConfusion matrix saved to: {plot_path}")
    plt.show()

if __name__ == "__main__":
    train_lstm_pytorch()
