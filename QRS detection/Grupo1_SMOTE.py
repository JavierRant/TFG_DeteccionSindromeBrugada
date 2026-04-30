import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import GroupShuffleSplit
from imblearn.over_sampling import SMOTE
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
            nn.MaxPool1d(2), 
            
            # Layer 2
            nn.Conv1d(16, 32, kernel_size=7, padding=3),
            nn.BatchNorm1d(32),
            nn.ReLU(),
            nn.MaxPool1d(2),
            
            # Layer 3
            nn.Conv1d(32, 64, kernel_size=5, padding=2),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.MaxPool1d(2),
            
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

def train_cnn_smote():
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

    # 1. 80/20 Split (Patient-Wise)
    gss = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
    
    print("\nStarting 80/20 Split with SMOTE balancing...")
    
    for train_idx, test_idx in gss.split(X, y, groups):
        X_train_raw, X_test_raw = X[train_idx], X[test_idx]
        y_train, y_test = y[train_idx], y[test_idx]
        train_groups, test_groups = groups[train_idx], groups[test_idx]
        
        # VERIFICACIÓN: Pacientes únicos
        u_train = np.unique(train_groups)
        u_test = np.unique(test_groups)
        print(f"  - Entrenamiento: {len(X_train_raw)} latidos ({len(u_train)} pacientes)")
        print(f"  - Prueba (Test 20%): {len(X_test_raw)} latidos ({len(u_test)} pacientes)")
        print(f"  - Solapamiento de pacientes: {len(np.intersect1d(u_train, u_test))}")

        # 2. SMOTE Balancing (Requiere datos 2D)
        # X_train_raw ya tiene 100 features (50 de V1 + 50 de V2 concatenados)
        print(f"  - Distribución original Train: {np.bincount(y_train)}")
        
        smote = SMOTE(random_state=42)
        X_train_bal_2d, y_train_bal = smote.fit_resample(X_train_raw, y_train)
        
        print(f"  - Distribución tras SMOTE: {np.bincount(y_train_bal)}")

        # 3. Reshape para CNN: (samples, 2, 50)
        def reshape_for_cnn(data_2d):
            reshaped = []
            for row in data_2d:
                v1 = row[:50]
                v2 = row[50:]
                reshaped.append(np.vstack((v1, v2)))
            return np.array(reshaped, dtype=np.float32)

        X_train_bal_3d = reshape_for_cnn(X_train_bal_2d)
        X_test_3d = reshape_for_cnn(X_test_raw)

        # 4. DataLoader
        train_ds = TensorDataset(torch.from_numpy(X_train_bal_3d), torch.from_numpy(y_train_bal).long())
        train_loader = DataLoader(train_ds, batch_size=32, shuffle=True)
        
        # 5. Model, Loss, Optimizer
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model = BrugadaCNN(num_classes=4).to(device)
        criterion = nn.CrossEntropyLoss()
        optimizer = optim.Adam(model.parameters(), lr=0.001)
        
        # 6. Training loop
        model.train()
        print("Entrenando con SMOTE...")
        for epoch in range(40):
            for batch_X, batch_y in train_loader:
                batch_X, batch_y = batch_X.to(device), batch_y.to(device)
                optimizer.zero_grad()
                outputs = model(batch_X)
                loss = criterion(outputs, batch_y)
                loss.backward()
                optimizer.step()
        
        # 7. Evaluation
        model.eval()
        with torch.no_grad():
            X_test_torch = torch.from_numpy(X_test_3d).to(device)
            test_outputs = model(X_test_torch)
            y_pred = torch.argmax(test_outputs, dim=1).cpu().numpy()
        
        f1 = f1_score(y_test, y_pred, average='macro')
        print(f"\nF1-Macro en el grupo de Test (SMOTE): {f1:.4f}")

        # Final Evaluation Report
        print("\n--- CNN Classification Report (SMOTE Balancing) ---")
        print(classification_report(y_test, y_pred, target_names=class_names))

        # Confusion Matrix Plot
        cm = confusion_matrix(y_test, y_pred)
        plt.figure(figsize=(10, 8))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Greens', 
                    xticklabels=class_names, yticklabels=class_names)
        plt.xlabel('Predicted')
        plt.ylabel('Actual')
        plt.title('CNN Confusion Matrix (SMOTE Balancing - 80/20 Split)')
        
        plot_path = os.path.join(project_dir, 'brugada_cnn_smote_confusion_matrix.png')
        plt.savefig(plot_path)
        print(f"\nCNN confusion matrix (SMOTE) saved to: {plot_path}")
        
        plt.show()

if __name__ == "__main__":
    train_cnn_smote()
