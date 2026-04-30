import os
import wfdb
from wfdb import processing
import numpy as np
import matplotlib.pyplot as plt

def diagnosticar_deteccion(record_id):
    BASE_DIR = os.path.dirname(os.path.abspath(__file__))
    record_path = os.path.join(BASE_DIR, 'data', 'brugada', 'files', record_id, record_id)
    
    record = wfdb.rdrecord(record_path)
    idx_v1 = record.sig_name.index('V1')
    senal = record.p_signal[:, idx_v1]
    fs = record.fs
    
    xqrs = processing.XQRS(sig=senal, fs=fs)
    xqrs.detect()
    picos_r = xqrs.qrs_inds
    
    # Zoom en los latidos 3 al 6 (segundos 2 a 6 aprox)
    t = np.arange(len(senal)) / fs
    mask = (t >= 1.5) & (t <= 6.5)
    
    plt.figure(figsize=(15, 6))
    plt.plot(t[mask], senal[mask], color='black', label='Señal V1 (100Hz)')
    
    picos_en_zoom = picos_r[(picos_r >= 1.5*fs) & (picos_r <= 6.5*fs)]
    
    for i, p in enumerate(picos_en_zoom):
        # Latidos 4, 6, 8 en la lista original (aquí ajustamos el índice visual)
        # El 4to latido original está en t=3.2s
        plt.plot(t[p], senal[p], 'ro', markersize=10)
        plt.text(t[p], senal[p] + 0.1, f"Muestra {p}\n({senal[p]:.3f}mV)", 
                 ha='center', color='red', fontweight='bold')

    plt.title(f"Detalle de Detección XQRS - Registro {record_id} (V1)")
    plt.xlabel("Tiempo (s)")
    plt.ylabel("Amplitud (mV)")
    plt.axhline(0, color='gray', linestyle='--', alpha=0.5)
    plt.grid(True, alpha=0.2)
    
    save_path = os.path.join(BASE_DIR, "diagnostico_deteccion.png")
    plt.tight_layout()
    plt.savefig(save_path, dpi=200)
    print(f"Gráfico guardado en {save_path}")

if __name__ == "__main__":
    diagnosticar_deteccion("1147684")
