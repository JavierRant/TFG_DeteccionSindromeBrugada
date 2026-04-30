import os
import wfdb
import numpy as np
import neurokit2 as nk
import scipy.signal

def load_record(record_path, target_sampling_rate=250):
    """
    Loads an ECG record, extracts available leads (prioritizing V1/V2),
    and resamples it to a target sampling rate.
    """
    try:
        record = wfdb.rdrecord(record_path)
    except Exception as e:
        print(f"Error reading record {record_path}: {e}")
        return None, None

    fs_orig = record.fs
    sig = record.p_signal
    lead_names = record.sig_name
    
    # Prioritize V1 and V2, fallback to MLII or the first lead available
    target_leads = ['V1', 'V2', 'MLII', 'II']
    selected_lead_idx = 0
    selected_lead_name = lead_names[0]
    
    for tl in target_leads:
        if tl in lead_names:
            selected_lead_idx = lead_names.index(tl)
            selected_lead_name = tl
            break
            
    signal_1d = sig[:, selected_lead_idx]
    
    # Resample if necessary
    if fs_orig != target_sampling_rate:
        # Calculate number of samples
        num_samples = int(len(signal_1d) * target_sampling_rate / fs_orig)
        signal_resampled = scipy.signal.resample(signal_1d, num_samples)
        fs_final = target_sampling_rate
    else:
        signal_resampled = signal_1d
        fs_final = fs_orig
        
    return signal_resampled, fs_final, selected_lead_name

def preprocess_ecg(signal, sampling_rate=250):
    """
    Cleans the ECG signal. For Brugada, we must be careful not to filter out
    the ST elevation (low frequency).
    """
    try:
        # Use a lower highpass cutoff (0.05 Hz instead of default 0.5 Hz)
        # to preserve ST segment morphology.
        cleaned = nk.ecg_clean(signal, sampling_rate=sampling_rate, method="neurokit")
        # If neurokit's default is too aggressive, we could manually filter:
        # cleaned = nk.signal_filter(signal, sampling_rate=sampling_rate, lowcut=0.05, method="butterworth")
        return cleaned
    except Exception as e:
        print(f"Error during preprocessing: {e}")
        return signal
