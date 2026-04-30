import os
import matplotlib.pyplot as plt
from processing import load_record, preprocess_ecg
from visualization import plot_ecg_comparison
from model import extract_ecg_features, detect_brugada_type_1_heuristic

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, 'data')

import joblib
import pandas as pd

MODEL_PATH = os.path.join(BASE_DIR, 'brugada_model.joblib')

def analyze_record(record_path):
    print(f"Analyzing {record_path}...")
    # 1. Load and resample
    signal, fs, lead_name = load_record(record_path)
    if signal is None:
        return
        
    print(f"Loaded lead {lead_name} at {fs} Hz.")
    
    # 2. Preprocess
    cleaned_signal = preprocess_ecg(signal, sampling_rate=fs)
    
    # 3. Visualize a segment
    fig_comparison = plot_ecg_comparison(signal, cleaned_signal, sampling_rate=fs, 
                                         title=f"Record {os.path.basename(record_path)}",
                                         time_window=(0, 4))
    save_path = os.path.join(BASE_DIR, f"{os.path.basename(record_path)}_comparison.png")
    fig_comparison.savefig(save_path)
    plt.close(fig_comparison)
    
    # 4. Feature Extraction & Prediction
    rpeaks, waves = extract_ecg_features(cleaned_signal, sampling_rate=fs)
    if rpeaks is None or waves is None:
        print("Could not delineate heartbeats.")
        return
        
    # ML Prediction
    if os.path.exists(MODEL_PATH):
        print("Loading Machine Learning model...")
        model = joblib.load(MODEL_PATH)
        
        # Import feature extraction logic (simplified version for prediction)
        from feature_extractor import extract_beat_features
        # We use dummy patient_id and label for extraction
        beats = extract_beat_features(cleaned_signal, rpeaks, waves, fs, "current", 0)
        
        if beats:
            df_beats = pd.DataFrame(beats)
            feature_cols = ['j_amp', 't_amp', 'r_amp', 'st_mid_amp', 'st_slope', 'qrs_duration', 't_polarity']
            X = df_beats[feature_cols]
            
            predictions = model.predict(X)
            probabilities = model.predict_proba(X)[:, 1]
            
            num_brugada = sum(predictions)
            avg_prob = sum(probabilities) / len(probabilities)
            
            print(f"\n--- Machine Learning Results ---")
            print(f"Total Beats: {len(rpeaks)}")
            print(f"Probability of Brugada: {avg_prob:.2%}")
            print(f"Beats classified as Brugada: {num_brugada}")
            
            if num_brugada > 0:
                print(">>> WARNING: Patient shows significant Brugada morphology.")
                print("Generating Brugada detection plot...")
                from visualization import plot_brugada_detections
                
                # Convert predictions to boolean list
                is_brugada_list = [True if p == 1 else False for p in predictions]
                
                fig_detected = plot_brugada_detections(cleaned_signal, fs, rpeaks, is_brugada_list, 
                                                       title=f"Brugada Detections - Record {os.path.basename(record_path)}",
                                                       time_window=(0, 4))
                
                save_detected_path = os.path.join(BASE_DIR, f"{os.path.basename(record_path)}_detections.png")
                fig_detected.savefig(save_detected_path)
                plt.close(fig_detected)
                print(f"Saved detection plot to {save_detected_path}")
                
            print(f"--------------------------------\n")
        else:
            print("No features extracted from beats.")
    else:
        # Fallback to heuristic if model not found
        is_brugada = detect_brugada_type_1_heuristic(cleaned_signal, rpeaks, waves, sampling_rate=fs)
        print(f"Heuristic results: {sum(is_brugada)} beats detected.")

if __name__ == "__main__":
    import sys
    
    # The Brugada-HUCA dataset has a nested structure: data/brugada/files/ID/ID.dat
    brugada_files_dir = os.path.join(DATA_DIR, 'brugada', 'files')
    
    target_record_id = sys.argv[1] if len(sys.argv) > 1 else None
    
    if os.path.exists(brugada_files_dir):
        # Recursively find all .dat files
        all_records = []
        for root, dirs, files in os.walk(brugada_files_dir):
            for file in files:
                if file.endswith('.dat'):
                    # Remove extension
                    rec_name = file[:-4]
                    rec_full_path = os.path.join(root, rec_name)
                    
                    if target_record_id:
                        if rec_name == target_record_id:
                            analyze_record(rec_full_path)
                            sys.exit(0)
                    else:
                        all_records.append(rec_full_path)
        
        if not target_record_id and all_records:
            # Analyze the first record found by default
            analyze_record(all_records[0])
        elif target_record_id:
            print(f"Record {target_record_id} not found in {brugada_files_dir}.")
        else:
            print(f"No records found in {brugada_files_dir}.")
    else:
        print(f"Directory {brugada_files_dir} not found. Please run data_loader.py first.")
