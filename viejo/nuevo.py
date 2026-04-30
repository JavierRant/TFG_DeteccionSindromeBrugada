import os
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.signal import butter, filtfilt, find_peaks
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix

# Beep (Windows). En Mac/Linux, podés comentar esto y usar print("\a")
try:
    import winsound
    def beep(freq=1500, dur_ms=250):
        winsound.Beep(freq, dur_ms)
except Exception:
    def beep(freq=1500, dur_ms=250):
        print("\a")  # terminal bell


# ============================================================
# 1) I/O: cargar ECG desde JSON/TXT con formato {"x":[...],"y":[...]}
# ============================================================
def load_ecg_json(path: str):
    with open(path, "r", encoding="utf-8") as f:
        d = json.load(f)
    x = np.asarray(d["x"], dtype=float)
    y = np.asarray(d["y"], dtype=float)
    return x, y


# ============================================================
# 2) Preprocesamiento: bandpass + baseline correction
# ============================================================
def butter_bandpass(low_hz, high_hz, fs, order=4):
    nyq = 0.5 * fs
    low = low_hz / nyq
    high = high_hz / nyq
    b, a = butter(order, [low, high], btype="band")
    return b, a

def preprocess_ecg(y, fs, low_hz=0.5, high_hz=40.0):
    # Bandpass típico ECG
    b, a = butter_bandpass(low_hz, high_hz, fs, order=4)
    y_f = filtfilt(b, a, y)

    # Baseline correction simple: remover media móvil larga (opcional)
    # Acá lo dejo leve: remover media global del tramo
    y_f = y_f - np.median(y_f)
    return y_f


# ============================================================
# 3) Detectar R-peaks (simple, robusto para arrancar)
# ============================================================
def detect_r_peaks(y, fs):
    # Señal para resaltar QRS: derivada + cuadrado + suavizado
    dy = np.diff(y, prepend=y[0])
    q = dy**2
    win = int(0.08 * fs)  # 80 ms
    if win < 3:
        win = 3
    kernel = np.ones(win) / win
    q_s = np.convolve(q, kernel, mode="same")

    # find_peaks: distancia mínima ~ 250 ms (FC hasta 240)
    min_dist = int(0.25 * fs)
    peaks, props = find_peaks(q_s, distance=min_dist, prominence=np.percentile(q_s, 90) * 0.2)

    # Ajuste fino: mover pico al máximo real en y (cerca del QRS)
    refined = []
    search = int(0.04 * fs)  # ±40ms
    for p in peaks:
        a = max(0, p - search)
        b = min(len(y), p + search + 1)
        refined.append(a + np.argmax(y[a:b]))
    refined = np.asarray(sorted(set(refined)), dtype=int)
    return refined


# ============================================================
# 4) Estimar QRS offset + J point (aprox)
# ============================================================
def estimate_qrs_onset_offset(y, r_idx, fs):
    # Método práctico: umbral sobre energía local alrededor del R
    # ventana alrededor del R
    left = int(0.12 * fs)   # 120ms antes
    right = int(0.18 * fs)  # 180ms después

    a = max(0, r_idx - left)
    b = min(len(y), r_idx + right)
    seg = y[a:b]
    if len(seg) < 10:
        return None, None

    # Energía local
    d = np.diff(seg, prepend=seg[0])
    energy = np.abs(d)
    thr = np.percentile(energy, 70)  # umbral

    # Onset: buscar hacia atrás desde el R hasta que baje energía
    r_local = r_idx - a
    onset = r_local
    for i in range(r_local, 0, -1):
        if energy[i] < thr:
            onset = i
            break

    # Offset: buscar hacia adelante desde R
    offset = r_local
    for i in range(r_local, len(seg)-1):
        if energy[i] < thr:
            offset = i
            break

    return a + onset, a + offset


# ============================================================
# 5) Features del ST post-QRS para ML (tipo 1)
# ============================================================
def extract_st_features(x, y, fs, r_peaks):
    """
    Devuelve features por latido. Para entrenamiento con una etiqueta por ECG:
    luego agregamos (mean/max) por ECG.
    """
    feats = []
    st_marks = []  # para visualizar (inicio/fin ST)
    n = len(y)

    for r in r_peaks:
        onset, offset = estimate_qrs_onset_offset(y, r, fs)
        if onset is None:
            continue

        j = offset  # J-point ~ fin QRS
        # baseline (PR): -200ms a -50ms respecto onset (aprox)
        pr_a = max(0, onset - int(0.20 * fs))
        pr_b = max(0, onset - int(0.05 * fs))
        if pr_b <= pr_a + 5:
            continue
        baseline = np.median(y[pr_a:pr_b])

        # Ventanas ST:
        # J+20ms, J+40ms, J+80ms
        j20 = j + int(0.02 * fs)
        j40 = j + int(0.04 * fs)
        j80 = j + int(0.08 * fs)
        st_end = j + int(0.12 * fs)  # 120ms

        if st_end >= n or j20 >= n or j80 >= n:
            continue

        a20 = y[j20] - baseline
        a40 = y[j40] - baseline
        a80 = y[j80] - baseline

        # pendiente ST (20->80ms)
        slope_20_80 = (a80 - a20) / (0.06)  # mV/s si x está en segundos; relativo si no

        # área ST (J->120ms)
        xs = x[j:st_end]
        ys = y[j:st_end] - baseline
        area = np.trapz(ys, xs)

        # "covedness" simple:
        # tipo 1: elevación inicial + caída hacia T (en V1/V2)
        # medimos si hay un máximo temprano y luego descenso
        early_end = j + int(0.06 * fs)
        late_end = j + int(0.12 * fs)
        early_max = np.max(y[j:early_end]) - baseline
        late_min = np.min(y[early_end:late_end]) - baseline
        coved_drop = early_max - late_min  # mayor => más "coved"

        # ratio: elevación vs caída
        ratio_drop = coved_drop / (abs(early_max) + 1e-6)

        feats.append([a20, a40, a80, slope_20_80, area, early_max, late_min, coved_drop, ratio_drop])
        st_marks.append((j, st_end))

    feats = np.asarray(feats, dtype=float)
    return feats, st_marks


def aggregate_ecg_features(feats):
    """
    Reduce features por latido a un vector por ECG.
    """
    if feats.size == 0:
        # vector de ceros si no detecta latidos
        return np.zeros(9 * 2, dtype=float)

    # agregaciones robustas: mean y max por feature
    mean_v = np.mean(feats, axis=0)
    max_v = np.max(feats, axis=0)
    return np.concatenate([mean_v, max_v], axis=0)


# ============================================================
# 6) Dataset: leer carpeta + labels.csv y entrenar
# ============================================================
def build_dataset(signals_dir, labels_csv, fs, ext=(".json", ".txt")):
    lab = pd.read_csv(labels_csv)
    # lab: file,label
    X = []
    y = []
    files_ok = []

    for _, row in lab.iterrows():
        fname = str(row["file"])
        label = int(row["label"])
        path = os.path.join(signals_dir, fname)

        if not os.path.exists(path):
            continue
        if not path.lower().endswith(ext):
            continue

        x_sig, y_sig = load_ecg_json(path)
        y_f = preprocess_ecg(y_sig, fs)
        r = detect_r_peaks(y_f, fs)
        feats, _ = extract_st_features(x_sig, y_f, fs, r)
        vec = aggregate_ecg_features(feats)

        X.append(vec)
        y.append(label)
        files_ok.append(fname)

    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=int)
    return X, y, files_ok


def train_model(X, y, random_state=42):
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, stratify=y, random_state=random_state)

    model = Pipeline([
        ("scaler", StandardScaler()),
        ("clf", RandomForestClassifier(
            n_estimators=400,
            max_depth=None,
            random_state=random_state,
            class_weight="balanced"
        ))
    ])

    model.fit(Xtr, ytr)
    pred = model.predict(Xte)

    print("=== Evaluación ===")
    print(confusion_matrix(yte, pred))
    print(classification_report(yte, pred, digits=3))
    return model


# ============================================================
# 7) Visualización + marcado rojo + beep
# ============================================================
def visualize_detection(ecg_path, model, fs, threshold=0.5, title=None):
    x, y = load_ecg_json(ecg_path)
    y_f = preprocess_ecg(y, fs)
    r = detect_r_peaks(y_f, fs)

    feats, st_marks = extract_st_features(x, y_f, fs, r)
    vec = aggregate_ecg_features(feats).reshape(1, -1)

    # prob de clase 1 si existe predict_proba
    if hasattr(model.named_steps["clf"], "predict_proba"):
        p = model.predict_proba(vec)[0, 1]
    else:
        p = float(model.predict(vec)[0])

    pred = int(p >= threshold)

    # Plot
    plt.figure(figsize=(14, 5))
    plt.plot(x, y_f, linewidth=1.0, label="ECG (filtrado)")
    plt.axhline(0, linewidth=0.8)

    # marcar R-peaks
    plt.scatter(x[r], y_f[r], s=25, label="R-peaks")

    # marcar segmentos ST si predice brugada
    if pred == 1 and len(st_marks) > 0:
        # estrategia: marcar los latidos con "mayor score" local
        # usamos un score simple basado en coved_drop + a40
        scores = []
        for k in range(len(feats)):
            a40 = feats[k, 1]
            coved_drop = feats[k, 7]
            scores.append(a40 + 0.5 * coved_drop)
        scores = np.asarray(scores)

        # tomar top-N latidos
        topN = min(5, len(scores))
        idxs = np.argsort(scores)[-topN:]

        for i in idxs:
            j, st_end = st_marks[i]
            xs = x[j:st_end]
            ys = y_f[j:st_end]
            plt.fill_between(xs, ys, 0, alpha=0.25)

        beep(1500, 400)

    ttl = title if title else os.path.basename(ecg_path)
    plt.title(f"{ttl} | P(Brugada Tipo 1)={p:.3f} | Pred={pred}")
    plt.legend()
    plt.tight_layout()
    plt.show()

    return pred, p


# ============================================================
# 8) MAIN (ejemplo de uso)
# ============================================================
if __name__ == "__main__":
    # ---- CONFIG ----
    # Tu frecuencia de muestreo (Fs) ES CRÍTICA. Cambiala por la real.
    FS = 500  # ejemplo típico. Si tu x está en segundos, se puede derivar de x también.

    # Carpeta con señales json/txt: cada archivo debe ser {"x":[...],"y":[...]}
    SIGNALS_DIR = "./signals"

    # labels.csv con columnas: file,label (label: 0/1)
    LABELS_CSV = "./labels.csv"

    # 1) Armar dataset
    X, y, files_ok = build_dataset(SIGNALS_DIR, LABELS_CSV, fs=FS)
    print(f"Dataset: {X.shape[0]} registros, {X.shape[1]} features")

    # 2) Entrenar
    model = train_model(X, y)

    # 3) Probar visualización con un ECG
    test_file = files_ok[0]
    visualize_detection(os.path.join(SIGNALS_DIR, test_file), model, fs=FS, threshold=0.5)
