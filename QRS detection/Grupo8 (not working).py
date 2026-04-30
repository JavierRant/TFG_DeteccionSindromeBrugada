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
from scipy.stats import zscore
import pywt

# Wavelet Denoising (sym4) implementation from reference
def denoise(data):
    w = pywt.Wavelet('sym4')
    maxlev = pywt.dwt_max_level(len(data), w.dec_len)
    threshold = 0.04
    coeffs = pywt.wavedec(data, 'sym4', level=maxlev)
    for i in range(1, len(coeffs)):
        coeffs[i] = pywt.threshold(coeffs[i], threshold*max(coeffs[i]))
    datarec = pywt.waverec(coeffs, 'sym4')
    return datarec[:len(data)]

# Wide-Kernel 1D CNN Architecture (Adapted from Kaggle behl1anmol/mit-bih-arrhythmia-classification)
class MITBIH_Arrhythmia_CNN(nn.Module):
    def __init__(self, num_classes=4):
        super(MITBIH_Arrhythmia_CNN, self).__init__()
        
        # Block 1 (Filters 16, Kernel 13)
        self.conv1 = nn.Conv1d(1, 16, kernel_size=13, padding=6)
        self.pool1 = nn.MaxPool1d(kernel_size=3, stride=2, padding=1)
        
        # Block 2 (Filters 32, Kernel 15)
        self.conv2 = nn.Conv1d(16, 32, kernel_size=15, padding=7)
        self.pool2 = nn.MaxPool1d(kernel_size=3, stride=2, padding=1)
        
        # Block 3 (Filters 64, Kernel 17)
        self.conv3 = nn.Conv1d(32, 64, kernel_size=17, padding=8)
        self.pool3 = nn.MaxPool1d(kernel_size=3, stride=2, padding=1)
        
        # Block 4 (Filters 128, Kernel 19)
        self.conv4 = nn.Conv1d(64, 128, kernel_size=19, padding=9)
        self.pool4 = nn.MaxPool1d(kernel_size=3, stride=2, padding=1)
        
        self.dropout = nn.Dropout(0.5)
        
        # Calculate flatten size automatically
        self._to_linear = None
        self._get_conv_output((1, 100))  # Provided our segments are 100 features long
        
        # Fully Connected Layers (Dense 35 -> Softmax classes)
        self.fc1 = nn.Linear(self._to_linear, 35)
        self.fc2 = nn.Linear(35, num_classes)
        
    def _get_conv_output(self, shape):
        batch_size = 1
        x = torch.zeros(batch_size, *shape)
        x = self.conv_features(x)
        self._to_linear = int(torch.prod(torch.tensor(x.size())))
        
    def conv_features(self, x):
        x = self.pool1(F.relu(self.conv1(x)))
        x = self.pool2(F.relu(self.conv2(x)))
        x = self.pool3(F.relu(self.conv3(x)))
        x = self.pool4(F.relu(self.conv4(x)))
        return x

    def forward(self, x):
        x = self.conv_features(x)
        x = x.view(x.size(0), -1)
        x = self.dropout(x)
        x = F.relu(self.fc1(x))
        x = self.fc2(x)  # Raw logits output, CrossEntropyLoss expects this
        return x

def train_mitbih_arrhythmia_cnn():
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

    # Preprocessing Pipeline
    print("Applying Wavelet Denoising (sym4) and Z-score normalization...")
    X_processed = []
    for segment in X:
        denoised_segment = denoise(segment)
        # Z-Score scaling applied per segment instead of entire dataset, to deal with baseline wander per beat
        z_scored_segment = zscore(denoised_segment)
        # If zscore results in NaN (due to uniform signal), revert to denoised segment
        if np.isnan(z_scored_segment).any():
            X_processed.append(denoised_segment)
        else:
            X_processed.append(z_scored_segment)
            
    X_processed = np.array(X_processed)

    # Cross-validation setup
    gkf = GroupKFold(n_splits=5)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    all_y_true = []
    all_y_pred = []
    fold_f1s = []

    print(f"Starting 5-Fold Group Cross-Validation (MIT-BIH Arrhythmia CNN Adaptation) on {device}...")
    
    for fold, (train_idx, test_idx) in enumerate(gkf.split(X_processed, y, groups)):
        print(f"\n--- Fold {fold+1}/5 ---")
        
        X_train_fold, X_test_fold = X_processed[train_idx], X_processed[test_idx]
        y_train_fold, y_test_fold = y[train_idx], y[test_idx]
        
        # Upsampling Training Fold to balance classes heavily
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
        loader = DataLoader(dataset, batch_size=64, shuffle=True)
        
        model = MITBIH_Arrhythmia_CNN(num_classes=4).to(device)
        criterion = nn.CrossEntropyLoss()
        
        # Note: Added weight_decay=0.0001 (L2 Regularization equivalent to kernel_regularizer=l2(0.0001))
        optimizer = optim.Adam(model.parameters(), lr=0.001, weight_decay=0.0001)
        
        # Train Loop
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
    print("\n--- Final MIT-BIH Arrhythmia CNN Aggregate Classification Report ---")
    print(classification_report(all_y_true, all_y_pred, target_names=class_names))

    # Confusion Matrix Plot
    cm = confusion_matrix(all_y_true, all_y_pred)
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt='d', cmap='YlGnBu', 
                xticklabels=class_names, yticklabels=class_names)
    plt.xlabel('Predicted')
    plt.ylabel('Actual')
    plt.title('MIT-BIH Arrhythmia CNN Confusion Matrix\nAggregate Across Folds')
    
    plot_path = os.path.join(project_dir, 'brugada_mitbih_arrhythmia_cnn_cm.png')
    plt.savefig(plot_path)
    print(f"\nArrhythmia CNN confusion matrix saved to: {plot_path}")
    
    plt.show()

if __name__ == "__main__":
    train_mitbih_arrhythmia_cnn()
