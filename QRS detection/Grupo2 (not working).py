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

class AdvancedBrugadaCNN(nn.Module):
    def __init__(self, num_classes=4):
        super(AdvancedBrugadaCNN, self).__init__()
        # Input shape: (batch, 2, 50)
        
        self.features = nn.Sequential(
            # Layer 1: Wide Kernel 11
            nn.Conv1d(2, 16, kernel_size=11, padding=5),
            nn.BatchNorm1d(16),
            nn.ReLU(),
            nn.MaxPool1d(2, stride=2), # -> 25
            
            # Layer 2: Wide Kernel 13
            nn.Conv1d(16, 32, kernel_size=13, padding=6),
            nn.BatchNorm1d(32),
            nn.ReLU(),
            nn.MaxPool1d(2, stride=2), # -> 12
            
            # Layer 3: Wide Kernel 15
            nn.Conv1d(32, 64, kernel_size=15, padding=7),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.MaxPool1d(2, stride=2), # -> 6
            
            # Layer 4: Wide Kernel 17
            nn.Conv1d(64, 128, kernel_size=17, padding=8),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.MaxPool1d(2, stride=2), # -> 3
        )
        
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(0.5),
            nn.Linear(128 * 3, 100),
            nn.ReLU(),
            nn.Dropout(0.4),
            nn.Linear(100, 50),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(50, num_classes)
        )
        
    def forward(self, x):
        x = self.features(x)
        x = self.classifier(x)
        return x

def train_advanced_cnn():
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

    # Reshape for CNN: (samples, 2, 50)
    X_reshaped = []
    for x in X:
        v1 = x[:50]
        v2 = x[50:]
        combined = np.vstack((v1, v2)) # (2, 50)
        X_reshaped.append(combined)
    X_reshaped = np.array(X_reshaped, dtype=np.float32)
    
    print(f"Input shape for Advanced CNN: {X_reshaped.shape[1:]}")

    # Cross-validation setup
    gkf = GroupKFold(n_splits=5)
    
    all_y_true = []
    all_y_pred = []
    fold_f1s = []

    print("\nStarting 5-Fold Group Cross-Validation (Advanced CNN PyTorch)...")
    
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
        model = AdvancedBrugadaCNN(num_classes=4)
        criterion = nn.CrossEntropyLoss()
        optimizer = optim.Adam(model.parameters(), lr=0.0001) # Lower learning rate
        
        # Training loop
        model.train()
        for epoch in range(60): # More epochs with lower LR
            epoch_loss = 0
            for batch_X, batch_y in train_loader:
                optimizer.zero_grad()
                outputs = model(batch_X)
                loss = criterion(outputs, batch_y)
                loss.backward()
                optimizer.step()
                epoch_loss += loss.item()
            if (epoch + 1) % 10 == 0:
                print(f"Epoch [{epoch+1}/60], Loss: {epoch_loss/len(train_loader):.4f}")
        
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

    print(f"\nAverage F1-Macro across folds: {np.mean(fold_f1s):.4f}")

    # Final Evaluation Report
    class_names = ['Normal (N)', 'Abnormal (A)', 'Brugada (B)', 'Possible (P)']
    print("\n--- Final Advanced CNN Aggregate Classification Report (PyTorch) ---")
    print(classification_report(all_y_true, all_y_pred, target_names=class_names))

    # Confusion Matrix Plot
    cm = confusion_matrix(all_y_true, all_y_pred)
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=class_names, yticklabels=class_names)
    plt.xlabel('Predicted')
    plt.ylabel('Actual')
    plt.title('Final Advanced CNN Confusion Matrix (Wide-Kernel)')
    
    plot_path = os.path.join(project_dir, 'brugada_cnn_adv_confusion_matrix.png')
    plt.savefig(plot_path)
    print(f"\nAdvanced CNN confusion matrix saved to: {plot_path}")
    
    plt.show()

if __name__ == "__main__":
    train_advanced_cnn()
