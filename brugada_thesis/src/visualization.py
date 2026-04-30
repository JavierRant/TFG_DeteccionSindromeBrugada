import matplotlib.pyplot as plt
import numpy as np
import neurokit2 as nk

def plot_ecg_comparison(raw_signal, cleaned_signal, sampling_rate=250, title="ECG Signal Comparison", time_window=(0, 5)):
    """
    Plots a segment of the raw ECG and its cleaned version for visual inspection.
    """
    time = np.arange(len(raw_signal)) / sampling_rate
    
    # Calculate indices for the time window
    start_idx = int(time_window[0] * sampling_rate)
    end_idx = int(time_window[1] * sampling_rate)
    
    if end_idx > len(raw_signal):
        end_idx = len(raw_signal)
        
    t_seg = time[start_idx:end_idx]
    r_seg = raw_signal[start_idx:end_idx]
    c_seg = cleaned_signal[start_idx:end_idx]
    
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 6), sharex=True)
    
    ax1.plot(t_seg, r_seg, color='gray', alpha=0.7)
    ax1.set_title(f"Raw ECG - {title}")
    ax1.set_ylabel("Amplitude")
    ax1.grid(True, linestyle='--', alpha=0.5)
    
    ax2.plot(t_seg, c_seg, color='darkblue', alpha=0.9)
    ax2.set_title(f"Cleaned ECG (Baseline and Noise Filtered) - {title}")
    ax2.set_xlabel("Time (seconds)")
    ax2.set_ylabel("Amplitude")
    ax2.grid(True, linestyle='--', alpha=0.5)
    
    plt.tight_layout()
    return fig

def plot_brugada_detections(cleaned_signal, sampling_rate, rpeaks, is_brugada_list, title="Brugada Detections", time_window=(0, 4)):
    """
    Plots the cleaned ECG signal and highlights the beats classified as Brugada.
    """
    time = np.arange(len(cleaned_signal)) / sampling_rate
    
    start_idx = int(time_window[0] * sampling_rate)
    end_idx = int(time_window[1] * sampling_rate)
    if end_idx > len(cleaned_signal):
        end_idx = len(cleaned_signal)
        
    t_seg = time[start_idx:end_idx]
    c_seg = cleaned_signal[start_idx:end_idx]
    
    fig, ax = plt.subplots(figsize=(12, 4))
    ax.plot(t_seg, c_seg, color='darkblue', alpha=0.9, label='ECG Signal')
    
    # Highlight Brugada beats
    brugada_detected = False
    for i, r_idx in enumerate(rpeaks):
        if is_brugada_list[i] and start_idx <= r_idx <= end_idx:
            # Mark the R-peak
            ax.plot(time[r_idx], cleaned_signal[r_idx], 'ro', markersize=8, label='Brugada Beat' if not brugada_detected else "")
            
            # Highlight the segment (roughly QRS to T wave ending)
            window_start = max(start_idx, r_idx - int(0.1 * sampling_rate)) # 100ms before R
            window_end = min(end_idx, r_idx + int(0.4 * sampling_rate))   # 400ms after R
            
            ax.axvspan(time[window_start], time[window_end], color='red', alpha=0.2)
            brugada_detected = True
            
    ax.set_title(title)
    ax.set_xlabel("Time (seconds)")
    ax.set_ylabel("Amplitude")
    ax.grid(True, linestyle='--', alpha=0.5)
    
    # Only show legend if there's at least one label
    handles, labels = ax.get_legend_handles_labels()
    if labels:
        ax.legend()
        
    plt.tight_layout()
    return fig

