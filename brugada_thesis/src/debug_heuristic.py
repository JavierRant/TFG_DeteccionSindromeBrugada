import os
import numpy as np
import neurokit2 as nk
from processing import load_record, preprocess_ecg
from model import extract_ecg_features

def debug_record(record_id):
    BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    DATA_DIR = os.path.join(BASE_DIR, 'data')
    brugada_files_dir = os.path.join(DATA_DIR, 'brugada', 'files')
    
    record_path = None
    for root, dirs, files in os.walk(brugada_files_dir):
        if record_id + ".dat" in files:
            record_path = os.path.join(root, record_id)
            break
            
    if not record_path:
        print(f"Record {record_id} not found.")
        return

    signal, fs, lead_name = load_record(record_path)
    print(f"Signal Max: {np.max(signal):.4f}, Min: {np.min(signal):.4f}, Range: {np.max(signal)-np.min(signal):.4f}")
    
    cleaned = preprocess_ecg(signal, sampling_rate=fs)
    
    methods = ["dwt", "cwt", "peaks"]
    for m in methods:
        print(f"\n--- Trying method: {m} ---")
        try:
            rpeaks, waves = nk.ecg_delineate(cleaned, nk.ecg_peaks(cleaned, sampling_rate=fs)[1]['ECG_R_Peaks'], 
                                            sampling_rate=fs, method=m)
            j_points = waves.get('ECG_R_Offsets')
            t_peaks = waves.get('ECG_T_Peaks')
            
            non_nan = np.sum(~np.isnan(j_points)) if j_points is not None else 0
            print(f"Successfully delineated J-points for {non_nan} beats.")
            
            if non_nan > 0:
                t_peaks = waves.get('ECG_T_Peaks')
                for idx in np.where(~np.isnan(j_points))[0][:3]:
                    j_idx = int(j_points[idx])
                    t_idx = int(t_peaks[idx]) if not np.isnan(t_peaks[idx]) else None
                    if t_idx:
                        j_amp = cleaned[j_idx]
                        t_amp = cleaned[t_idx]
                        mid_idx = int((j_idx + t_idx) / 2)
                        mid_amp = cleaned[mid_idx]
                        print(f"Beat {idx}: J={j_amp:.3f}, Mid={mid_amp:.3f}, T={t_amp:.3f}")
                        print(f"  J>=0.1: {j_amp>=0.1}, T<0: {t_amp<0}, J>Mid>T: {j_amp>mid_amp>t_amp}")
        except Exception as e:
            print(f"Method {m} failed: {e}")

if __name__ == "__main__":
    debug_record("1147684")
