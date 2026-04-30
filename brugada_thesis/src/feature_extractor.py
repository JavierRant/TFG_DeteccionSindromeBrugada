import os
import pandas as pd
import numpy as np
import neurokit2 as nk
from processing import load_record, preprocess_ecg
from model import extract_ecg_features

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, 'data')
OUTPUT_CSV = os.path.join(DATA_DIR, 'extracted_features.csv')

def extract_beat_features(cleaned_signal, rpeaks, waves, sampling_rate, patient_id, label):
    """
    Extracts numerical features for each detected heartbeat.
    """
    features_list = []
    
    j_points = waves.get('ECG_R_Offsets')
    t_peaks = waves.get('ECG_T_Peaks')
    p_peaks = waves.get('ECG_P_Peaks')
    q_peaks = waves.get('ECG_Q_Peaks')
    s_peaks = waves.get('ECG_S_Offsets') # Using offsets as proxy for S-point if needed
    
    if j_points is None or t_peaks is None:
        return []

    for i in range(len(rpeaks)):
        try:
            # Indices
            r_idx = rpeaks[i]
            j_idx = j_points[i]
            t_idx = t_peaks[i]
            
            if np.isnan(j_idx) or np.isnan(t_idx):
                continue
                
            j_idx, t_idx = int(j_idx), int(t_idx)
            
            # Amplitudes
            j_amp = cleaned_signal[j_idx]
            t_amp = cleaned_signal[t_idx]
            r_amp = cleaned_signal[int(r_idx)]
            
            # ST Segment Midpoint
            mid_idx = int((j_idx + t_idx) / 2)
            mid_amp = cleaned_signal[mid_idx]
            
            # Intervals (in sampling points, convert to ms later if needed)
            qrs_duration = j_idx - (q_peaks[i] if q_peaks is not None and not np.isnan(q_peaks[i]) else r_idx - 10)
            
            # Morphology
            st_slope = (t_amp - j_amp) / (t_idx - j_idx) if t_idx != j_idx else 0
            
            feat = {
                'patient_id': patient_id,
                'label': label,
                'beat_index': i,
                'j_amp': j_amp,
                't_amp': t_amp,
                'r_amp': r_amp,
                'st_mid_amp': mid_amp,
                'st_slope': st_slope,
                'qrs_duration': qrs_duration,
                't_polarity': 1 if t_amp > 0 else -1
            }
            features_list.append(feat)
            
        except Exception:
            continue
            
    return features_list

def main():
    metadata_path = os.path.join(DATA_DIR, 'brugada', 'metadata.csv')
    if not os.path.exists(metadata_path):
        print("Metadata not found. Please download it first.")
        return
        
    df_meta = pd.read_csv(metadata_path)
    # Map patient_id to label
    diagnosis_map = dict(zip(df_meta['patient_id'].astype(str), df_meta['brugada']))
    
    brugada_files_dir = os.path.join(DATA_DIR, 'brugada', 'files')
    all_features = []
    
    processed_count = 0
    records_found = []
    
    for root, dirs, files in os.walk(brugada_files_dir):
        for file in files:
            if file.endswith('.dat'):
                records_found.append(os.path.join(root, file[:-4]))

    print(f"Found {len(records_found)} records to process.")
    
    for record_path in records_found:
        pid = os.path.basename(record_path)
        label = diagnosis_map.get(pid, -1)
        
        if label == -1:
            continue
            
        signal, fs, lead_name = load_record(record_path)
        if signal is None:
            continue
            
        cleaned = preprocess_ecg(signal, sampling_rate=fs)
        rpeaks, waves = extract_ecg_features(cleaned, sampling_rate=fs)
        
        if rpeaks is not None and waves is not None:
            beats = extract_beat_features(cleaned, rpeaks, waves, fs, pid, label)
            all_features.extend(beats)
            
        processed_count += 1
        if processed_count % 20 == 0:
            print(f"Processed {processed_count}/{len(records_found)} records...")

    # Save to CSV
    df_features = pd.DataFrame(all_features)
    df_features.to_csv(OUTPUT_CSV, index=False)
    print(f"\nFeature extraction complete! Saved {len(all_features)} heartbeats to {OUTPUT_CSV}")

if __name__ == "__main__":
    main()
