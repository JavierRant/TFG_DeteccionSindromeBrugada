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
        # Input shape: (batch, 2, 50)
        
        self.features = nn.Sequential(
            # Layer 1
            nn.Conv1d(2, 16, kernel_size=7, padding=3),
            nn.BatchNorm1d(16),
            nn.ReLU(),
            nn.MaxPool1d(2), # -> 25
            
            # Layer 2
            nn.Conv1d(16, 32, kernel_size=7, padding=3),
            nn.BatchNorm1d(32),
            nn.ReLU(),
            nn.MaxPool1d(2), # -> 12
            
            # Layer 3
            nn.Conv1d(32, 64, kernel_size=5, padding=2),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.MaxPool1d(2), # -> 6
            
            # Layer 4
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

def train_cnn_pytorch():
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

    # Reshape for CNN: (samples, 2, 50)
    X_reshaped = []
    for x in X:
        v1 = x[:50]
        v2 = x[50:]
        combined = np.vstack((v1, v2)) # (2, 50)
        X_reshaped.append(combined)
    X_reshaped = np.array(X_reshaped, dtype=np.float32)
    
    print(f"Input shape for CNN: {X_reshaped.shape[1:]}")

    # 80/20 Split setup: 80% Train, 20% Test, stratified by Patient Group, 1 split
    gss = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
    
    print("\nStarting 80/20 Train/Test Split (Patient-Wise Separation)...")
    
    for train_idx, test_idx in gss.split(X_reshaped, y, groups):
        X_train_fold, X_test_fold = X_reshaped[train_idx], X_reshaped[test_idx]
        y_train_fold, y_test_fold = y[train_idx], y[test_idx]
        train_groups, test_groups = groups[train_idx], groups[test_idx]
        
        # VERIFICACIÓN: Pacientes únicos
        u_train = np.unique(train_groups)
        u_test = np.unique(test_groups)
        overlap = np.intersect1d(u_train, u_test)
        
        print(f"  - Entrenamiento: {len(X_train_fold)} latidos ({len(u_train)} pacientes)")
        print(f"  - Prueba (Test 20%): {len(X_test_fold)} latidos ({len(u_test)} pacientes)")
        print(f"  - Solapamiento de pacientes: {len(overlap)} (Debe ser 0)")
        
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
        
        # VERIFICACIÓN: Balance de clases
        print(f"  - Distribución original Train: {np.bincount(y_train_fold)}")
        print(f"  - Distribución balanceada Train (Upsampled): {np.bincount(y_train_bal)}")
        print(f"  - Distribución Test (Original Intacta): {np.bincount(y_test_fold)}")
        
        # DataLoader
        train_ds = TensorDataset(torch.from_numpy(X_train_bal), torch.from_numpy(y_train_bal).long())
        train_loader = DataLoader(train_ds, batch_size=32, shuffle=True)
        
        # Model, Loss, Optimizer
        model = BrugadaCNN(num_classes=4)
        criterion = nn.CrossEntropyLoss()
        optimizer = optim.Adam(model.parameters(), lr=0.001)
        
        # Training loop
        model.train()
        print("Entrenando...")
        for epoch in range(40):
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
        print(f"\nF1-Macro en el grupo de Test (20%): {f1:.4f}")

        # Final Evaluation Report
        print("\n--- CNN Classification Report (80/20 Test Set) ---")
        print(classification_report(y_test_fold, y_pred_fold, target_names=class_names))

        # Confusion Matrix Plot
        cm = confusion_matrix(y_test_fold, y_pred_fold)
        plt.figure(figsize=(10, 8))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                    xticklabels=class_names, yticklabels=class_names)
        plt.xlabel('Predicted')
        plt.ylabel('Actual')
        plt.title('CNN Confusion Matrix (Single 80/20 Test Set Split)')
        
        plot_path = os.path.join(project_dir, 'brugada_cnn_8020_confusion_matrix.png')
        plt.savefig(plot_path)
        print(f"\nCNN confusion matrix (80/20) saved to: {plot_path}")
        
if __name__ == "__main__":
    train_cnn_pytorch()
