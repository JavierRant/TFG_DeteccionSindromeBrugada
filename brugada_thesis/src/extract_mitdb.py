import os
import wfdb
import pandas as pd
import numpy as np
import neurokit2 as nk
import scipy.signal
from processing import load_record, preprocess_ecg
from feature_extractor import extract_beat_features

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, 'data')
OUTPUT_CSV = os.path.join(DATA_DIR, 'mitdb_features.csv')

def process_mitdb():
    mitdb_dir = os.path.join(DATA_DIR, 'mitdb')
    if not os.path.exists(mitdb_dir):
        print("MITDB directory not found.")
        return

    # Find all record IDs
    records = set()
    for f in os.listdir(mitdb_dir):
        if f.endswith('.dat'):
            records.add(f[:-4])
            
    records = sorted(list(records))
    print(f"Found {len(records)} records in MIT-BIH Arrhythmia database.")
    
    all_features = []
    processed_count = 0
    
    # We want to limit the number of normal beats extracted to not overwhelmingly 
    # drown out the Brugada positive class, or we can extract all and downsample later.
    # We will extract a maximum of 50 normal beats per patient to ensure diversity.
    MAX_BEATS_PER_PATIENT = 50
    TARGET_FS = 250 # Must match Brugada extraction

    for rec_id in records:
        record_path = os.path.join(mitdb_dir, rec_id)
        
        # 1. Load signal
        try:
            signal, fs, lead_name = load_record(record_path, target_sampling_rate=TARGET_FS)
            if signal is None:
                continue
                
            # Read annotations (original sampling rate)
            annotation = wfdb.rdann(record_path, 'atr')
        except Exception as e:
            print(f"Error loading {rec_id}: {e}")
            continue

        # 2. Preprocess
        cleaned = preprocess_ecg(signal, sampling_rate=TARGET_FS)
        
        # 3. Find precise R-peaks for 'N' (Normal) beats
        # Note: MITDB is sampled at 360Hz. Since we resampled the signal to 250Hz,
        # we must linearly scale the annotation indices.
        scale_factor = TARGET_FS / annotation.fs
        
        normal_rpeaks = []
        for symbol, sample in zip(annotation.symbol, annotation.sample):
            if symbol == 'N': # Normal beat
                resampled_idx = int(sample * scale_factor)
                # Ensure the index is within bounds
                if 100 < resampled_idx < len(cleaned) - 100:
                    normal_rpeaks.append(resampled_idx)
                    
        if not normal_rpeaks:
            continue
            
        # Ensure we don't extract too many from a single patient (for class balance)
        if len(normal_rpeaks) > MAX_BEATS_PER_PATIENT:
            # Select evenly spaced beats
            indices = np.linspace(0, len(normal_rpeaks)-1, MAX_BEATS_PER_PATIENT, dtype=int)
            normal_rpeaks = [int(normal_rpeaks[i]) for i in indices]
            
        # 4. Delineate just these Normal R-peaks
        # 4. Extract features directly from robust window segments around each R-peak
        try:
            all_beats_features = []
            
            for r_peak in normal_rpeaks:
                # Isolate a 600ms window (0.2s before R, 0.4s after R)
                pre_r = int(TARGET_FS * 0.2)
                post_r = int(TARGET_FS * 0.4)
                
                start_idx = r_peak - pre_r
                end_idx = r_peak + post_r
                
                if start_idx < 0 or end_idx > len(cleaned):
                    continue
                    
                segment = cleaned[start_idx:end_idx]
                r_rel = pre_r # R-peak index relative to the segment
                
                # Basic robust feature estimation on the segment
                # T-wave: max or min in the window [R+0.1s : R+0.35s]
                t_window_start = r_rel + int(TARGET_FS * 0.1)
                t_window_end = r_rel + int(TARGET_FS * 0.35)
                
                if t_window_end > len(segment):
                    continue
                    
                t_segment = segment[t_window_start:t_window_end]
                t_peak_rel = t_window_start + np.argmax(np.abs(t_segment))
                
                # J-point: approximate as 60ms after R-peak
                j_idx_rel = r_rel + int(TARGET_FS * 0.06)
                
                # Q-point: approximate as 30ms before R-peak
                q_idx_rel = r_rel - int(TARGET_FS * 0.03)
                
                # Map back to global signal indices
                global_j = start_idx + j_idx_rel
                global_t = start_idx + t_peak_rel
                global_q = start_idx + q_idx_rel
                
                # Manually structure the waves dict as expected by extract_beat_features
                waves = {
                    'ECG_R_Offsets': [global_j],
                    'ECG_T_Peaks': [global_t],
                    'ECG_Q_Peaks': [global_q]
                }
                
                feat = extract_beat_features(cleaned, [r_peak], waves, TARGET_FS, f"mitdb_{rec_id}", 0)
                if feat:
                    all_beats_features.extend(feat)
                    
            if not all_beats_features:
                print(f"Patient {rec_id} yielded 0 features.")
            all_features.extend(all_beats_features)
            
        except Exception as e:
            print(f"Error delineating {rec_id}: {e}")
            
        processed_count += 1
        if processed_count % 10 == 0:
            print(f"Processed {processed_count}/{len(records)} MITDB records...")

    # Save to CSV
    df = pd.DataFrame(all_features)
    df.to_csv(OUTPUT_CSV, index=False)
    print(f"\nMITDB feature extraction complete! Saved {len(all_features)} heartbeats to {OUTPUT_CSV}")

if __name__ == "__main__":
    process_mitdb()
