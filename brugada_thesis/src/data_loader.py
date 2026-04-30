import os
import wfdb

# Get the path to the data directory (brugada_thesis/data)
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, 'data')

def download_datasets():
    # 1. Brugada-HUCA database
    brugada_dir = os.path.join(DATA_DIR, 'brugada')
    os.makedirs(brugada_dir, exist_ok=True)
    print(f"Downloading Brugada-HUCA database into {brugada_dir}...")
    try:
        wfdb.dl_database('brugada-huca', dl_dir=brugada_dir)
        print("Brugada-HUCA download complete.")
    except Exception as e:
        print(f"Error downloading Brugada-HUCA: {e}")

    # 2. MIT-BIH Arrhythmia database
    mitdb_dir = os.path.join(DATA_DIR, 'mitdb')
    os.makedirs(mitdb_dir, exist_ok=True)
    print(f"\nDownloading MIT-BIH Arrhythmia database into {mitdb_dir}...")
    try:
        wfdb.dl_database('mitdb', dl_dir=mitdb_dir)
        print("MIT-BIH Arrhythmia download complete.")
    except Exception as e:
        print(f"Error downloading MIT-BIH Arrhythmia: {e}")

if __name__ == '__main__':
    download_datasets()
