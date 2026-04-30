import os
import sys

# Asegurar que Python pueda importar desde el subdirectorio local
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from obtencion_de_latidos.extraer_latidos_wfdb import extraer_latidos, graficar_resultados

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

def procesar_paciente(record_id):
    ruta_registro = os.path.join(BASE_DIR, 'data', 'brugada', 'files', record_id, record_id)
    
    if os.path.exists(ruta_registro + '.dat'):
        print(f"\n--- Procesando Paciente {record_id} (Derivación V2) ---")
        latidos, picos, freq, senal, estados = extraer_latidos(ruta_registro, derivacion='V2')
        graficar_resultados(senal, picos, freq, estados, f"{record_id}_V2", derivacion='V2')
    else:
        print(f"No se encontró el archivo de datos en: {ruta_registro}")

if __name__ == "__main__":
    # Mix of Brugada (1) and Control (0) patients from metadata
    # Brugada: 188981, 267630, 319150
    # Control: 251972, 265715
    pacientes = ["188981", "267630", "319150", "251972", "265715"]
    
    for paciente in pacientes:
        try:
            procesar_paciente(paciente)
        except Exception as e:
            print(f"Error procesando el paciente {paciente}: {e}")

