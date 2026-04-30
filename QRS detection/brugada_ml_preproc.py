import os
import numpy as np
import pandas as pd
import wfdb

def preprocess_ml_data():
    project_dir = os.path.dirname(os.path.abspath(__file__))
    results_dir = os.path.join(project_dir, 'resultados_latidos')
    metadata_path = os.path.join(project_dir, 'metadata.csv')
    
    if not os.path.exists(metadata_path):
        print("metadata.csv not found! Please download it first.")
        return

    # Load labels
    metadata = pd.read_csv(metadata_path)
    # Load labels and define the 4 groups
    metadata = pd.read_csv(metadata_path)
    
    # N:0, A:1, B:2, P:3
    labels_dict = {}
    for _, row in metadata.iterrows():
        pid = str(row['patient_id'])
        b = row['brugada']
        p = row['basal_pattern']
        
        if b == 0 and p == 0:
            labels_dict[pid] = 0 # N
        elif b == 1 and p == 1:
            labels_dict[pid] = 1 # A
        elif b == 1 and p == 0:
            labels_dict[pid] = 2 # B
        elif b == 0 and p == 1:
            labels_dict[pid] = 3 # P

    all_segments = []
    all_labels = []
    all_groups = []
    
    # Analyze records with results
    result_files = [f for f in os.listdir(results_dir) if f.endswith('.csv')]
    
    segment_len = 50  # 500ms @ 100Hz
    leads = ['V1', 'V2']
    
    print(f"Starting multi-lead 4-class extraction for {len(result_files)} patients...")
    
    for file in result_files:
        record_id = file.replace('latidos_', '').replace('.csv', '')
        
        if record_id not in labels_dict:
            continue
            
        label = labels_dict[record_id]
        
        # Load beats
        beats_df = pd.read_csv(os.path.join(results_dir, file))
        sample_indices = beats_df['Sample Index'].values
        
        # Load ECG for both leads
        try:
            record = wfdb.rdrecord(record_id, pn_dir=f'brugada-huca/files/{record_id}')
            
            # Extract both V1 and V2
            lead_signals = {}
            for target_lead in leads:
                if target_lead in record.sig_name:
                    idx = record.sig_name.index(target_lead)
                    sig = record.p_signal[:, idx]
                    lead_signals[target_lead] = np.nan_to_num(sig)
                else:
                    break
            
            if len(lead_signals) < 2:
                continue

        except Exception:
            continue
            
        # Extract segments
        for peak in sample_indices:
            start = int(peak)
            end = start + segment_len
            
            if end <= len(lead_signals['V1']):
                seg_v1 = lead_signals['V1'][start:end]
                seg_v2 = lead_signals['V2'][start:end]
                
                if np.std(seg_v1) > 0 and np.std(seg_v2) > 0:
                    seg_v1 = (seg_v1 - np.mean(seg_v1)) / np.std(seg_v1)
                    seg_v2 = (seg_v2 - np.mean(seg_v2)) / np.std(seg_v2)
                    
                    combined_segment = np.concatenate([seg_v1, seg_v2])
                    all_segments.append(combined_segment)
                    all_labels.append(label)
                    all_groups.append(record_id)
                    
    X = np.array(all_segments)
    y = np.array(all_labels)
    groups = np.array(all_groups)
    
    np.save(os.path.join(project_dir, 'X_segments.npy'), X)
    np.save(os.path.join(project_dir, 'y_labels.npy'), y)
    np.save(os.path.join(project_dir, 'y_groups.npy'), groups)
    
    print(f"\nExtraction complete!")
    print(f"Total segments: {len(all_labels)}")
    for i, name in enumerate(['N', 'A', 'B', 'P']):
        count = sum(y == i)
        print(f"Class {name} ({i}): {count}")
    print(f"Total Unique Patients: {len(np.unique(groups))}")
    print(f"Saved to X_segments.npy, y_labels.npy, and y_groups.npy")

if __name__ == "__main__":
    preprocess_ml_data()
