import os
import matplotlib.pyplot as plt
import numpy as np
from src.processing import load_record, preprocess_ecg
from src.model import extract_ecg_features

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, 'data')

def visualize_r_peaks(record_id):
    record_path = os.path.join(DATA_DIR, 'brugada', 'files', record_id, record_id)
    
    print(f"Loading {record_path}...")
    signal, fs, lead_name = load_record(record_path)
    
    if signal is None:
        print("Could not load record.")
        return
        
    cleaned_signal = preprocess_ecg(signal, sampling_rate=fs)
    rpeaks, _ = extract_ecg_features(cleaned_signal, sampling_rate=fs)
    
    # Plotting first 5 seconds
    time_window = 5
    end_idx = time_window * fs
    
    t_seg = np.arange(end_idx) / fs
    c_seg = cleaned_signal[:end_idx]
    
    fig, ax = plt.subplots(figsize=(12, 4))
    ax.plot(t_seg, c_seg, color='black', alpha=0.8, label=f'ECG (Lead {lead_name})')
    
    # Filter R-peaks that fall within our 5-second window
    visible_rpeaks = [r for r in rpeaks if r < end_idx]
    
    # Plot the R peaks with obvious markers
    if visible_rpeaks:
        ax.plot(np.array(visible_rpeaks) / fs, cleaned_signal[visible_rpeaks], 'r^', markersize=12, label='Detected R-Peaks (Heartbeats)')
        
        # Add vertical dashed lines for each R-peak to highlight the beat segmentation
        for r in visible_rpeaks:
            ax.axvline(x=r/fs, color='red', linestyle='--', alpha=0.3)
            
    ax.set_title(f"Heartbeat Segmentation (R-Peaks) - Brugada Record {record_id}")
    ax.set_xlabel("Time (seconds)")
    ax.set_ylabel("Amplitude (mV)")
    ax.grid(True, linestyle='--', alpha=0.5)
    ax.legend()
    
    save_path = os.path.join(BASE_DIR, f"{record_id}_r_peaks.png")
    plt.tight_layout()
    fig.savefig(save_path, dpi=300)
    print(f"Saved plot to {save_path}")

if __name__ == "__main__":
    visualize_r_peaks("1147684")
