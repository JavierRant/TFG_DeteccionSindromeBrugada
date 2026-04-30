import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from sklearn.model_selection import GroupKFold
from sklearn.utils import resample
from sklearn.metrics import classification_report, confusion_matrix, f1_score

# Deep 1D CNN Architecture (Adapted from Kaggle MIT-BIH CNN reference)
class MITBH_CNN(nn.Module):
    def __init__(self, num_classes=4):
        super(MITBH_CNN, self).__init__()
        # Block 1
        self.conv1 = nn.Conv1d(1, 64, kernel_size=6, padding=3)
        self.bn1 = nn.BatchNorm1d(64)
        self.pool1 = nn.MaxPool1d(kernel_size=3, stride=2, padding=1)
        
        # Block 2
        self.conv2 = nn.Conv1d(64, 128, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm1d(128)
        
        # Block 3
        self.conv3 = nn.Conv1d(128, 128, kernel_size=3, padding=1)
        self.bn3 = nn.BatchNorm1d(128)
        self.pool2 = nn.MaxPool1d(kernel_size=2, stride=2)
        
        # Block 4
        self.conv4 = nn.Conv1d(128, 256, kernel_size=3, padding=1)
        self.bn4 = nn.BatchNorm1d(256)
        
        # Block 5
        self.conv5 = nn.Conv1d(256, 256, kernel_size=3, padding=1)
        self.bn5 = nn.BatchNorm1d(256)
        self.pool3 = nn.MaxPool1d(kernel_size=2, stride=2, padding=1)
        
        # Calculate flatten size automatically
        self._to_linear = None
        self._get_conv_output((1, 100))  # Assuming 100 features segment
        
        # Classifier Head
        self.fc1 = nn.Linear(self._to_linear, 1024)
        self.dropout = nn.Dropout(0.3) # Adding dropout to prevent extreme overfitting in our smaller dataset
        self.fc2 = nn.Linear(1024, num_classes)
        
    def _get_conv_output(self, shape):
        batch_size = 1
        x = torch.zeros(batch_size, *shape)
        x = self.conv_features(x)
        self._to_linear = int(torch.prod(torch.tensor(x.size())))
        
    def conv_features(self, x):
        # Block 1
        x = F.elu(self.bn1(self.conv1(x)))
        x = self.pool1(x)
        
        # Block 2 & 3
        x = F.elu(self.bn2(self.conv2(x)))
        x = F.elu(self.bn3(self.conv3(x)))
        x = self.pool2(x)
        
        # Block 4 & 5
        x = F.elu(self.bn4(self.conv4(x)))
        x = F.elu(self.bn5(self.conv5(x)))
        x = self.pool3(x)
        return x

    def forward(self, x):
        x = self.conv_features(x)
        x = x.view(x.size(0), -1)
        x = F.elu(self.fc1(x))
        x = self.dropout(x)
        x = self.fc2(x)
        return x

def train_mitbh_cnn():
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
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    all_y_true = []
    all_y_pred = []
    fold_f1s = []

    print(f"Starting 5-Fold Group Cross-Validation (MIT-BIH CNN Adaptation) on {device}...")
    
    for fold, (train_idx, test_idx) in enumerate(gkf.split(X, y, groups)):
        print(f"\n--- Fold {fold+1}/5 ---")
        
        X_train_fold, X_test_fold = X[train_idx], X[test_idx]
        y_train_fold, y_test_fold = y[train_idx], y[test_idx]
        
        # Upsampling Training Fold to balance classes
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
        
        # Prepare Tensors
        X_train_ten = torch.tensor(X_train_bal, dtype=torch.float32).unsqueeze(1).to(device)
        y_train_ten = torch.tensor(y_train_bal, dtype=torch.long).to(device)
        X_test_ten = torch.tensor(X_test_fold, dtype=torch.float32).unsqueeze(1).to(device)
        
        dataset = TensorDataset(X_train_ten, y_train_ten)
        loader = DataLoader(dataset, batch_size=128, shuffle=True)
        
        model = MITBH_CNN(num_classes=4).to(device)
        criterion = nn.CrossEntropyLoss()
        # Using Adam optimizer with a slightly lower learning rate to prevent exploding gradients with deep ELU networks
        optimizer = optim.Adam(model.parameters(), lr=0.0005)
        
        # Train Loop (using early stopping heuristic or fixed 30 epochs)
        model.train()
        for epoch in range(30):
            for xb, yb in loader:
                optimizer.zero_grad()
                outputs = model(xb)
                loss = criterion(outputs, yb)
                loss.backward()
                optimizer.step()
        
        # Evaluation
        model.eval()
        with torch.no_grad():
            outputs = model(X_test_ten)
            _, predicted = torch.max(outputs, 1)
            y_pred_fold = predicted.cpu().numpy()
            
        # Metrics
        f1 = f1_score(y_test_fold, y_pred_fold, average='macro')
        fold_f1s.append(f1)
        all_y_true.extend(y_test_fold)
        all_y_pred.extend(y_pred_fold)
        print(f"Fold {fold+1} F1-Macro: {f1:.4f}")

    print(f"\nAverage F1-Macro across folds: {np.mean(fold_f1s):.4f}")

    # Final Evaluation Report
    class_names = ['Normal (N)', 'Abnormal (A)', 'Brugada (B)', 'Possible (P)']
    print("\n--- Final MIT-BIH Deep CNN Aggregate Classification Report ---")
    print(classification_report(all_y_true, all_y_pred, target_names=class_names))

    # Confusion Matrix Plot
    cm = confusion_matrix(all_y_true, all_y_pred)
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Oranges', 
                xticklabels=class_names, yticklabels=class_names)
    plt.xlabel('Predicted')
    plt.ylabel('Actual')
    plt.title('MIT-BIH Deep CNN Confusion Matrix\nAggregate Across Folds')
    
    plot_path = os.path.join(project_dir, 'brugada_mitbh_cnn_cm.png')
    plt.savefig(plot_path)
    print(f"\nDeep CNN confusion matrix saved to: {plot_path}")
    
    plt.show()

if __name__ == "__main__":
    train_mitbh_cnn()
