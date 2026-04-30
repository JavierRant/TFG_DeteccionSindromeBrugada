import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import pywt
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from sklearn.model_selection import GroupKFold
from sklearn.utils import resample
from sklearn.metrics import classification_report, confusion_matrix, f1_score

# Denoising function using pywt (as per Kaggle reference)
def denoise(data):
    # Wavelet 'sym4' used in reference
    w = pywt.Wavelet('sym4')
    maxlev = pywt.dwt_max_level(len(data), w.dec_len)
    
    # Thresholding for denoising
    threshold = 0.04
    
    # Decompose signal
    coeffs = pywt.wavedec(data, 'sym4', level=maxlev)
    
    # Filter coefficients
    for i in range(1, len(coeffs)):
        coeffs[i] = pywt.threshold(coeffs[i], threshold*max(coeffs[i]))
        
    # Reconstruct signal
    datarec = pywt.waverec(coeffs, 'sym4')
    return datarec[:len(data)]

# Model Architecture (CNN with AvgPool1D as per reference logic)
class WaveletCNN(nn.Module):
    def __init__(self, num_classes=4):
        super(WaveletCNN, self).__init__()
        self.conv1 = nn.Conv1d(1, 32, kernel_size=5, padding=2)
        self.conv2 = nn.Conv1d(32, 64, kernel_size=5, padding=2)
        self.avgpool = nn.AvgPool1d(kernel_size=2)
        self.dropout = nn.Dropout(0.2)
        self.flatten = nn.Flatten()
        
        # input size 100 features -> after 2 avgpools (2x2) -> 100/4 = 25
        self.fc1 = nn.Linear(64 * 25, 128)
        self.fc2 = nn.Linear(128, num_classes)
        self.softmax = nn.Softmax(dim=1)

    def forward(self, x):
        x = torch.relu(self.conv1(x))
        x = self.avgpool(x)
        x = torch.relu(self.conv2(x))
        x = self.avgpool(x)
        x = self.dropout(x)
        x = self.flatten(x)
        x = torch.relu(self.fc1(x))
        x = self.fc2(x)
        return x

def train_wavelet_cnn():
    project_dir = os.path.dirname(os.path.abspath(__file__))
    
    # Load data
    try:
        X = np.load(os.path.join(project_dir, 'X_segments.npy'))
        y = np.load(os.path.join(project_dir, 'y_labels.npy'))
        groups = np.load(os.path.join(project_dir, 'y_groups.npy'))
        print(f"Loaded {len(X)} segments.")
    except Exception as e:
        print(f"Error loading data: {e}")
        return

    # Apply Denoising
    print("Applying Wavelet Denoising (sym4)...")
    X_denoised = np.array([denoise(segment) for segment in X])
    
    # Cross-validation setup
    gkf = GroupKFold(n_splits=5)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    all_y_true = []
    all_y_pred = []
    fold_f1s = []

    print(f"Starting 5-Fold Group Cross-Validation on {device}...")
    
    for fold, (train_idx, test_idx) in enumerate(gkf.split(X_denoised, y, groups)):
        print(f"\n--- Fold {fold+1}/5 ---")
        
        X_train_fold, X_test_fold = X_denoised[train_idx], X_denoised[test_idx]
        y_train_fold, y_test_fold = y[train_idx], y[test_idx]
        
        # Upsampling Training Fold
        df_train = pd.DataFrame(X_train_fold)
        df_train['target'] = y_train_fold
        df_majority = df_train[df_train.target == 0]
        target_count = len(df_majority)
        balanced_dfs = [df_majority]
        for i in [1, 2, 3]:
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
        
        model = WaveletCNN().to(device)
        criterion = nn.CrossEntropyLoss()
        optimizer = optim.Adam(model.parameters(), lr=0.001)
        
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
            
        f1 = f1_score(y_test_fold, y_pred_fold, average='macro')
        fold_f1s.append(f1)
        all_y_true.extend(y_test_fold)
        all_y_pred.extend(y_pred_fold)
        print(f"Fold {fold+1} F1-Macro: {f1:.4f}")

    print(f"\nAverage F1-Macro: {np.mean(fold_f1s):.4f}")

    # Final Report
    class_names = ['Normal (N)', 'Abnormal (A)', 'Brugada (B)', 'Possible (P)']
    print("\n--- Final Wavelet-CNN Aggregate Classification Report ---")
    print(classification_report(all_y_true, all_y_pred, target_names=class_names))

    # Confusion Matrix
    cm = confusion_matrix(all_y_true, all_y_pred)
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=class_names, yticklabels=class_names)
    plt.xlabel('Predicted')
    plt.ylabel('Actual')
    plt.title('Wavelet-CNN Confusion Matrix\nAggregate Across Folds')
    
    plot_path = os.path.join(project_dir, 'brugada_wavelet_cnn_cm.png')
    plt.savefig(plot_path)
    print(f"\nConfusion matrix saved to: {plot_path}")
    
    # Plot denoised sample comparison
    plt.figure(figsize=(12, 6))
    plt.plot(X[0], label='Original', alpha=0.5)
    plt.plot(X_denoised[0], label='Denoised (Wavelet sym4)', linewidth=2)
    plt.title('ECG Segment Wavelet Denoising Comparison')
    plt.legend()
    plt.grid(True)
    comp_path = os.path.join(project_dir, 'brugada_wavelet_comparison.png')
    plt.savefig(comp_path)
    print(f"Comparison plot saved to: {comp_path}")
    
    plt.show()

if __name__ == "__main__":
    train_wavelet_cnn()
