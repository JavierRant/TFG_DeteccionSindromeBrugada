import os
import pandas as pd

def classify_heartbeats():
    project_dir = os.path.dirname(os.path.abspath(__file__))
    results_dir = os.path.join(project_dir, 'resultados_latidos')
    metadata_path = os.path.join(project_dir, 'metadata.csv')
    
    if not os.path.exists(metadata_path):
        print("metadata.csv not found!")
        return

    # Load metadata
    metadata = pd.read_csv(metadata_path)
    
    # Define mapping rules
    # N (Normal): No pattern (0) AND No Brugada (0)
    # A (Abnormal): Pattern (1) AND Brugada (1)
    # B (Brugada): No pattern (0) AND Brugada (1)
    
    classification_map = {}
    stats = {'N': 0, 'A': 0, 'B': 0, 'P': 0, 'Skipped': 0}
    
    for _, row in metadata.iterrows():
        pid = str(row['patient_id'])
        brugada = row['brugada']
        pattern = row['basal_pattern']
        
        label = None
        if brugada == 0 and pattern == 0:
            label = 'N'
        elif brugada == 1 and pattern == 1:
            label = 'A'
        elif brugada == 1 and pattern == 0:
            label = 'B'
        elif brugada == 0 and pattern == 1:
            label = 'P'
        
        if label:
            classification_map[pid] = label
            stats[label] += 1
        else:
            stats['Skipped'] += 1

    print(f"Classification Plan:")
    print(f" - Normal (N): {stats['N']} patients")
    print(f" - Abnormal (A): {stats['A']} patients")
    print(f" - Brugada (B): {stats['B']} patients")
    print(f" - Possible (P): {stats['P']} patients")
    print(f" - Skipped (Other combinations): {stats['Skipped']} patients")

    # Update CSV files
    count_updated = 0
    for pid, label in classification_map.items():
        csv_file = os.path.join(results_dir, f'latidos_{pid}.csv')
        if os.path.exists(csv_file):
            try:
                # Read existing CSV (should only have 'Sample Index')
                df = pd.read_csv(csv_file)
                # Add label column
                df['Label'] = label
                # Save back (overwrite)
                df.to_csv(csv_file, index=False)
                count_updated += 1
            except Exception as e:
                print(f"Error updating {csv_file}: {e}")
        else:
            # Maybe the file exists with a different extension or name? No, we used latidos_<id>.csv
            pass

    print(f"\nSuccessfully updated {count_updated} CSV files with labels.")

if __name__ == "__main__":
    classify_heartbeats()
