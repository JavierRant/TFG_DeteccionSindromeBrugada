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
from torch.utils.data import DataLoader, Dataset

# Set seeds for reproducibility
torch.manual_seed(42)
np.random.seed(42)

# Custom Dataset for Online Augmentation
class ECGDataset(Dataset):
    def __init__(self, X, y, augment=False):
        self.X = torch.from_numpy(X).float()
        self.y = torch.from_numpy(y).long()
        self.augment = augment

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        x = self.X[idx]
        y = self.y[idx]

        if self.augment:
            # 1. Scaling (Ajuste de amplitud)
            factor = np.random.uniform(0.9, 1.1)
            x = x * factor

            # 2. Random Shifting (Desplazamiento temporal)
            shift = np.random.randint(-3, 4)
            x = torch.roll(x, shifts=shift, dims=1)

            # 3. Gaussian Noise (Pequeño ruido aleatorio)
            noise = torch.randn_like(x) * 0.005
            x = x + noise

        return x, y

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

def train_cnn_improved():
    project_dir = os.path.dirname(os.path.abspath(__file__))
    class_names = ['Normal (N)', 'Abnormal (A)', 'Brugada (B)', 'Possible (P)']
    
    # Load data
    X = np.load(os.path.join(project_dir, 'X_segments.npy'))
    y = np.load(os.path.join(project_dir, 'y_labels.npy'))
    groups = np.load(os.path.join(project_dir, 'y_groups.npy'))

    # Reshape (samples, 2, 50)
    X_3d = []
    for x in X:
        X_3d.append(np.vstack((x[:50], x[50:])))
    X_3d = np.array(X_3d, dtype=np.float32)

    # 1. 80/20 Split (Patient-Wise)
    gss = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
    
    print("\nStarting Improved Training (Augmentation + LR Scheduler)...")
    
    for train_idx, test_idx in gss.split(X_3d, y, groups):
        X_train_raw, X_test_raw = X_3d[train_idx], X_3d[test_idx]
        y_train_raw, y_test = y[train_idx], y[test_idx]
        
        # 2. Balanced Oversampling
        df_train = pd.DataFrame({'idx': np.arange(len(X_train_raw)), 'target': y_train_raw})
        target_count = len(df_train[df_train.target == 0])
        
        balanced_indices = [df_train[df_train.target == 0].idx.values]
        for i in [1, 2, 3]:
            df_minority = df_train[df_train.target == i]
            if len(df_minority) > 0:
                df_upsampled = resample(df_minority, replace=True, n_samples=target_count, random_state=42)
                balanced_indices.append(df_upsampled.idx.values)
        
        train_indices_bal = np.concatenate(balanced_indices)
        X_train_bal = X_train_raw[train_indices_bal]
        y_train_bal = y_train_raw[train_indices_bal]

        # 3. Datasets with online Augmentation for Train
        train_ds = ECGDataset(X_train_bal, y_train_bal, augment=True)
        test_ds = ECGDataset(X_test_raw, y_test, augment=False)
        
        train_loader = DataLoader(train_ds, batch_size=32, shuffle=True)
        test_loader = DataLoader(test_ds, batch_size=32, shuffle=False)
        
        # 4. Model, Optimizer, and Scheduler
        model = BrugadaCNN(num_classes=4)
        criterion = nn.CrossEntropyLoss()
        optimizer = optim.Adam(model.parameters(), lr=0.001)
        # Scheduler: reduce LR when loss plateaus
        scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, 'min', patience=5, factor=0.5)
        
        # 5. Training loop
        model.train()
        print("Entrenando con Aumentación de Datos...")
        for epoch in range(60): # More epochs to allow augmentation to help
            epoch_loss = 0
            for batch_X, batch_y in train_loader:
                optimizer.zero_grad()
                outputs = model(batch_X)
                loss = criterion(outputs, batch_y)
                loss.backward()
                optimizer.step()
                epoch_loss += loss.item()
            
            scheduler.step(epoch_loss)
            if epoch % 10 == 0:
                print(f"  Epoch {epoch} | Loss: {epoch_loss:.4f}")
        
        # 6. Evaluation
        model.eval()
        all_pred = []
        with torch.no_grad():
            for batch_X, _ in test_loader:
                outputs = model(batch_X)
                all_pred.extend(torch.argmax(outputs, dim=1).numpy())
        
        f1 = f1_score(y_test, all_pred, average='macro')
        print(f"\nFinal F1-Macro (Improved): {f1:.4f}")

        # Final Evaluation Report
        print("\n--- Improved CNN Classification Report (Augmentation) ---")
        print(classification_report(y_test, all_pred, target_names=class_names))

        # Confusion Matrix
        cm = confusion_matrix(y_test, all_pred)
        plt.figure(figsize=(10, 8))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Purples', 
                    xticklabels=class_names, yticklabels=class_names)
        plt.xlabel('Predicted')
        plt.ylabel('Actual')
        plt.title('Improved CNN Confusion Matrix (80/20 Mixed Set)')
        
        plot_path = os.path.join(project_dir, 'brugada_cnn_improved_confusion_matrix.png')
        plt.savefig(plot_path)
        print(f"\nMatrix saved to: {plot_path}")
        plt.show()

if __name__ == "__main__":
    train_cnn_improved()
