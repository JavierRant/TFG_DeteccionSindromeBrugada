import wfdb
import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import butter, lfilter, find_peaks
import os

def butter_bandpass(lowcut, highcut, fs, order=5):
    nyq = 0.5 * fs
    low = lowcut / nyq
    high = highcut / nyq
    b, a = butter(order, [low, high], btype='band')
    return b, a

def apply_bandpass(data, lowcut, highcut, fs, order=5):
    b, a = butter_bandpass(lowcut, highcut, fs, order=order)
    y = lfilter(b, a, data)
    return y

def preprocess_ecg(signal, fs):
    # 1. Bandpass filter (Pan-Tompkins usually uses 5-15 Hz)
    filtered_signal = apply_bandpass(signal, 0.5, 40, fs, order=4)
    
    # 2. Derivative (approximate)
    derivative_signal = np.diff(filtered_signal, prepend=filtered_signal[0])
    
    # 3. Squaring
    squared_signal = derivative_signal ** 2
    
    # 4. Moving Window Integration (typically ~150ms window)
    window_size = int(0.150 * fs)
    integrated_signal = np.convolve(squared_signal, np.ones(window_size) / window_size, mode='same')
    
    return filtered_signal, integrated_signal

import pandas as pd

def main():
    project_dir = os.path.dirname(os.path.abspath(__file__))
    
    # Create output directories
    results_dir = os.path.join(project_dir, 'resultados_latidos')
    plots_dir = os.path.join(project_dir, 'graficos')
    os.makedirs(results_dir, exist_ok=True)
    os.makedirs(plots_dir, exist_ok=True)
    
    print("Getting dictionary of records from PhysioNet...")
    try:
        record_list = wfdb.get_record_list('brugada-huca')
    except Exception as e:
        print(f"Failed to get record list: {e}")
        return
        
    print(f"Total records found: {len(record_list)}")
    lead_name = 'V1'
    
    for record_path in record_list:
        # Extract just the record number from something like 'files/188981/188981'
        record_number = record_path.split('/')[-1]
        
        print(f"\nProcessing Record {record_number}...")
        
        try:
            record = wfdb.rdrecord(record_number, pn_dir=f'brugada-huca/files/{record_number}')
        except Exception as e:
            print(f"Failed to read record {record_number}: {e}")
            continue
            
        try:
            lead_index = record.sig_name.index(lead_name)
        except ValueError:
            print(f"Lead {lead_name} not found for record {record_number}.")
            continue
            
        ecg_signal = record.p_signal[:, lead_index]
        ecg_signal = np.nan_to_num(ecg_signal)
        fs = record.fs
        
        # --- Pre-processing ---
        filtered_sig, integrated_sig = preprocess_ecg(ecg_signal, fs)
        
        # --- Peak Detection ---
        threshold = np.mean(integrated_sig) * 1.5 
        min_distance = int(0.200 * fs) 
        peaks, _ = find_peaks(integrated_sig, height=threshold, distance=min_distance)
        
        # --- Refine Peaks ---
        window_align = int(0.100 * fs) 
        aligned_peaks = []
        for p in peaks:
            start = max(0, p - window_align)
            end = min(len(ecg_signal), p + window_align)
            local_peak = start + np.argmax(np.abs(filtered_sig[start:end]))
            aligned_peaks.append(local_peak)
        
        aligned_peaks = np.array(aligned_peaks)
        detected_times = aligned_peaks / fs
        
        # --- Save CSV Results ---
        df = pd.DataFrame({
            'Sample Index': aligned_peaks
        })
        csv_path = os.path.join(results_dir, f'latidos_{record_number}.csv')
        df.to_csv(csv_path, index=False)
        
        # --- Generate Plot ---
        num_samples_to_plot = len(ecg_signal)
        time_axis = np.arange(num_samples_to_plot) / fs
        
        plt.figure(figsize=(15, 8))
        plt.subplot(2, 1, 1)
        plt.plot(time_axis, ecg_signal, label=f'Raw ECG - Lead {lead_name}')
        plt.title(f'Raw ECG Signal - Record {record_number}')
        plt.ylabel('Amplitude')
        plt.legend()
        plt.grid(True)
        
        plt.subplot(2, 1, 2)
        plt.plot(time_axis, filtered_sig, label='Filtered ECG (0.5-40 Hz)')
        plt.scatter(aligned_peaks / fs, filtered_sig[aligned_peaks], color='red', marker='o', s=50, label='Detected QRS', zorder=5)
        plt.title(f'Filtered ECG with QRS Detection - Record {record_number}')
        plt.xlabel('Time (Seconds)')
        plt.ylabel('Amplitude')
        plt.legend()
        plt.grid(True)
        
        plt.tight_layout()
        plot_path = os.path.join(plots_dir, f'qrs_detection_{record_number}_v1.png')
        plt.savefig(plot_path, dpi=300)
        plt.close()

if __name__ == "__main__":
    main()
if __name__ == "__main__":
    main()
