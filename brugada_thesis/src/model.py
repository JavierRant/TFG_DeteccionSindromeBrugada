import neurokit2 as nk
import numpy as np

def extract_ecg_features(cleaned_signal, sampling_rate=250):
    """
    Delineates the ECG signal to find R-peaks, Q, S, T, and P waves and their onsets/offsets.
    Uses neurokit2's delineation module.
    """
    try:
        # Find R-peaks first
        _, rpeaks = nk.ecg_peaks(cleaned_signal, sampling_rate=sampling_rate)
        
        # Delineate the other waves (P, Q, S, T)
        # Using the standard 'dwt' (Discrete Wavelet Transform) method, often robust.
        signals, waves = nk.ecg_delineate(cleaned_signal, 
                                        rpeaks['ECG_R_Peaks'], 
                                        sampling_rate=sampling_rate, 
                                        method="dwt", 
                                        show=False)
        return rpeaks['ECG_R_Peaks'], waves
    except Exception as e:
        print(f"Error during feature extraction: {e}")
        return None, None

def detect_brugada_type_1_heuristic(cleaned_signal, rpeaks, waves, sampling_rate=250):
    """
    Applies heuristic rules to detect Type 1 Brugada Syndrome morphology on a per-beat basis.
    Type-1 features (usually in V1 or V2):
    - Coved type ST-segment elevation >= 2mm (approx >= 0.2 mV)
    - J-point elevation >= 2mm (approx >= 0.2 mV)
    - Negative T-wave
    
    Returns:
    - List of booleans (True if Brugada Type 1 is detected for that heartbeat)
    """
    is_brugada = []
    
    # We need: J-point (end of QRS / onset of ST), T-wave peak
    # Wave outputs from neurokit2 include:
    # ECG_R_Offsets: the end of the QRS complex, roughly corresponding to the J-point.
    # ECG_T_Peaks: the peak of the T-wave.
    
    j_points = waves.get('ECG_R_Offsets')
    t_peaks = waves.get('ECG_T_Peaks')
    
    if j_points is None or t_peaks is None:
        return [False] * len(rpeaks)
        
    for i in range(len(rpeaks)):
        try:
            r_idx = rpeaks[i]
            j_idx = j_points[i]
            t_idx = t_peaks[i]
            
            # Skip if the delineation missed this beat
            if np.isnan(j_idx) or np.isnan(t_idx):
                is_brugada.append(False)
                continue
                
            j_idx = int(j_idx)
            t_idx = int(t_idx)
            
            # Assuming standard scale where amplitude is in mV
            # Rule 1: J-point elevation >= 0.1 mV (Relaxed from 0.2mV for sensitivity)
            j_amplitude = cleaned_signal[j_idx]
            
            # Rule 2: Negative T-wave
            t_amplitude = cleaned_signal[t_idx]
            
            # ST-segment morphology (coved).
            # Amplitude should drop from J point towards T peak.
            st_descending = j_amplitude > cleaned_signal[int((j_idx + t_idx) / 2)] > t_amplitude
            
            # Evaluate all criteria
            if (j_amplitude >= 0.1) and (t_amplitude < 0) and st_descending:
                is_brugada.append(True)
            else:
                is_brugada.append(False)
                
        except IndexError:
            is_brugada.append(False)
            
    return is_brugada
