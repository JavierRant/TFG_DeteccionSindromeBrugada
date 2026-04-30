import os
import requests
import zipfile
from pathlib import Path
import numpy as np
import pandas as pd
import wfdb
from tqdm import tqdm
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score, accuracy_score, confusion_matrix
from sklearn.metrics import roc_curve

# --------------------------------------------------
# 1️⃣ Descargar dataset desde PhysioNet
# --------------------------------------------------

DATA_URL = "https://physionet.org/files/brugada-huca/1.0.0/files.zip"
DATA_DIR = Path("C:/Users/javie/OneDrive/Desktop/brugada-huca-12-lead-ecg-recordings-for-the-study-of-brugada-syndrome-1.0.0")

DATA_DIR.mkdir(exist_ok=True)

zip_path = DATA_DIR / "files.zip"

if not zip_path.exists():
    print("Descargando dataset...")
    r = requests.get(DATA_URL)
    with open(zip_path, "wb") as f:
        f.write(r.content)

    print("Descomprimiendo...")
    with zipfile.ZipFile(zip_path, 'r') as zip_ref:
        zip_ref.extractall(DATA_DIR)

print("Dataset listo.")

# --------------------------------------------------
# 2️⃣ Cargar metadata
# --------------------------------------------------

metadata_url = "https://physionet.org/files/brugada-huca/1.0.0/metadata.csv"
meta = pd.read_csv(metadata_url)

meta = meta[meta["basal_pattern"].isin([0,1])]
meta["patient_id"] = meta["patient_id"].astype(str)

print("Distribución clases:")
print(meta["basal_pattern"].value_counts())

# --------------------------------------------------
# 3️⃣ Función para cargar ECG
# --------------------------------------------------

def load_ecg(patient_id):
    record_path = DATA_DIR / "files" / patient_id / patient_id
    record = wfdb.rdrecord(str(record_path))
    signal = record.p_signal.astype(np.float32)
    
    # aseguramos 1200 muestras
    if signal.shape[0] > 1200:
        signal = signal[:1200]
    elif signal.shape[0] < 1200:
        pad = np.zeros((1200 - signal.shape[0], 12))
        signal = np.vstack([signal, pad])
        
    return signal.T  # (12,1200)

# --------------------------------------------------
# 4️⃣ Dataset PyTorch
# --------------------------------------------------

class ECGDataset(Dataset):
    def __init__(self, dataframe):
        self.df = dataframe.reset_index(drop=True)

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        x = load_ecg(row["patient_id"])
        y = torch.tensor(row["basal_pattern"], dtype=torch.float32)
        return torch.tensor(x), y
    
# --------------------------------------------------
# 5️⃣ Split
# --------------------------------------------------

train_df, test_df = train_test_split(
    meta, 
    test_size=0.2,
    stratify=meta['basal_pattern'],
    random_state=42
)

train_ds = ECGDataset(train_df)
test_ds = ECGDataset(test_df)

train_loader = DataLoader(train_ds, batch_size=32, shuffle=True)
test_loader = DataLoader(test_ds, batch_size=32)

# --------------------------------------------------
# 6️⃣ Modelo CNN 1D
# --------------------------------------------------

class CNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.model = nn.Sequential(
            nn.Conv1d(12, 32, 7, padding=3),
            nn.ReLU(),
            nn.MaxPool1d(2),
            nn.Conv1d(32, 64, 5, padding=2),
            nn.ReLU(),
            nn.MaxPool1d(2),
            nn.Conv1d(64, 128, 5, padding=2),
            nn.ReLU(),
            nn.AdaptiveAvgPool1d(1),
            nn.Flatten(),
            nn.Linear(128, 1)
        )

    def forward(self, x):
        return self.model(x).squeeze()

device = "cuda" if torch.cuda.is_available() else "cpu"
model = CNN().to(device)
optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
# Calcular pesos dinámicamente
neg = (train_df["basal_pattern"] == 0).sum()
pos = (train_df["basal_pattern"] == 1).sum()

pos_weight_value = neg / pos
print("pos_weight:", pos_weight_value)

pos_weight = torch.tensor([pos_weight_value]).to(device)

loss_fn = nn.BCEWithLogitsLoss(pos_weight=pos_weight)

# --------------------------------------------------
# 7️⃣ Entrenamiento
# --------------------------------------------------

EPOCHS = 20

for epoch in range(EPOCHS):
    model.train()
    total_loss = 0
    
    for x, y in train_loader:
        x, y = x.to(device), y.to(device)
        optimizer.zero_grad()
        logits = model(x)
        loss = loss_fn(logits, y)
        loss.backward()
        optimizer.step()
        total_loss += loss.item()
    
    print(f"Epoch {epoch+1}/{EPOCHS} - Loss: {total_loss/len(train_loader):.4f}")

# --------------------------------------------------
# 8️⃣ Evaluación
# --------------------------------------------------

model.eval()
all_probs = []
all_true = []

with torch.no_grad():
    for x, y in test_loader:
        x = x.to(device)
        logits = model(x)
        probs = torch.sigmoid(logits).cpu().numpy()
        all_probs.extend(probs)
        all_true.extend(y.numpy())

all_probs = np.array(all_probs)
all_true = np.array(all_true)

auc = roc_auc_score(all_true, all_probs)

# Buscar threshold con sensibilidad >= 0.85
fpr, tpr, thresholds = roc_curve(all_true, all_probs)

target_sens = 0.85
idx = np.where(tpr >= target_sens)[0]

if len(idx) > 0:
    best_threshold = thresholds[idx[0]]
else:
    best_threshold = 0.5

print("Threshold elegido:", best_threshold)

pred = (all_probs >= best_threshold).astype(int)

tn, fp, fn, tp = confusion_matrix(all_true, pred).ravel()

sens = tp/(tp+fn)
spec = tn/(tn+fp)
acc = accuracy_score(all_true, pred)

print("\nRESULTADOS AJUSTADOS:")
print("AUC:", auc)
print("Accuracy:", acc)
print("Sensibilidad:", sens)
print("Especificidad:", spec)