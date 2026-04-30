import os
import wfdb
from wfdb import processing
import numpy as np
import matplotlib.pyplot as plt

def graficar_resultados(senal, picos_r, fs, estados, record_id, derivacion='V1'):
    """Genera un gráfico de la señal con los picos R alineados y marcados por estado."""
    plt.figure(figsize=(15, 6))
    
    # Eje de tiempo
    t = np.arange(len(senal)) / fs
    
    # Mostrar los primeros 10 segundos
    limite_samples = int(10 * fs)
    t_plot = t[:limite_samples]
    senal_plot = senal[:limite_samples]
    
    plt.plot(t_plot, senal_plot, color='#2c3e50', linewidth=1, alpha=0.8, label=f'ECG ({derivacion})')
    
    # Separar picos por estado para graficar en colores distintos
    picos_exactos = [p for i, p in enumerate(picos_r) if p < limite_samples and estados[i] == 'Exacto']
    picos_dudosos = [p for i, p in enumerate(picos_r) if p < limite_samples and estados[i] == 'Dudoso']
    
    if picos_exactos:
        plt.plot(t[picos_exactos], senal[picos_exactos], 'go', markersize=8, label='QRS Alineado (Exacto)')
    if picos_dudosos:
        plt.plot(t[picos_dudosos], senal[picos_dudosos], 'yo', markersize=10, markeredgecolor='orange', label='QRS Dudoso (Revisar)')
        
    # Añadir líneas guía
    for p in picos_exactos + picos_dudosos:
        plt.axvline(x=t[p], color='gray', linestyle='--', alpha=0.2)

    plt.title(f"Detección de QRS Alineada (Snapping) - Registro {record_id}")
    plt.xlabel("Tiempo (s)")
    plt.ylabel("Amplitud (mV)")
    plt.grid(True, alpha=0.2)
    plt.legend(loc='upper right')
    
    save_path = f"qrs_alineados_{record_id}.png"
    plt.tight_layout()
    plt.savefig(save_path, dpi=200)
    print(f"Gráfico guardado como: {save_path}")

def extraer_latidos(record_path, derivacion='V1', ventana_ms=(-200, 400)):
    """
    Lee un registro de WFDB, aplica un detector QRS estandarizado (XQRS) 
    a la derivación indicada y separa los latidos individuales.
    
    Args:
        record_path (str): Ruta al archivo del registro (sin extensión).
        derivacion (str): Nombre de la derivación a analizar (ej. 'V1').
        ventana_ms (tuple): Ventana de tiempo en milisegundos alrededor del pico R 
                            para extraer el latido (inicio, fin).
                            
    Returns:
        lista_latidos (list of ndarray): Lista con las señales de cada latido recortado.
        picos_r (ndarray): Índices de los picos R detectados.
        fs (int): Frecuencia de muestreo.
        senal_completa (ndarray): La señal de la derivación elegida.
    """
    print(f"Leyendo registro: {record_path}")
    try:
        record = wfdb.rdrecord(record_path)
    except Exception as e:
        print(f"Error al leer el archivo: {e}")
        return [], [], 0, []

    # Buscar el índice de la derivación solicitada
    if derivacion not in record.sig_name:
        print(f"La derivación {derivacion} no se encuentra en este registro.")
        return [], [], 0, []
        
    idx_der = record.sig_name.index(derivacion)
    senal = record.p_signal[:, idx_der]
    fs = record.fs

    print(f"Derivación '{derivacion}' extraída. Frecuencia de muestreo: {fs} Hz.")

    # Usar el detector QRS estándar de WFDB (XQRS)
    # XQRS es muy similar a los algoritmos clínicos clásicos usados para anotar MIT-BIH
    print("Ejecutando detector XQRS de WFDB...")
    xqrs = processing.XQRS(sig=senal, fs=fs)
    xqrs.detect()
    picos_r = xqrs.qrs_inds

    print(f"Se detectaron {len(picos_r)} latidos iniciales (picos R).")

    # [MEJORA] Alinear detecciones a la onda S profunda (mínimo local) para corregir el Jitter de Brugada
    print("Alineando detecciones a la onda profunda de Brugada para corregir el Jitter...")
    ventana_busqueda = int(0.08 * fs) # buscar en +/- 80 ms alrededor de la detección original
    
    picos_corregidos = []
    estados_deteccion = [] # 'Exacto' o 'Dudoso'
    
    for pico in picos_r:
        inicio_busqueda = max(0, pico - ventana_busqueda)
        fin_busqueda = min(len(senal), pico + ventana_busqueda)
        segmento = senal[inicio_busqueda:fin_busqueda]
        
        if len(segmento) > 0:
            # En Brugada V1, la onda S es fuertemente negativa. Alineamos a ese mínimo.
            idx_min_local = np.argmin(segmento)
            pico_nuevo = inicio_busqueda + idx_min_local
            
            # Evaluación: si el mínimo local sigue cerca de 0 (ej. mayor a -0.5 mV),
            # significa que no hay una onda S clara típica. Lo marcamos como "Dudoso".
            if senal[pico_nuevo] > -0.5:
                estados_deteccion.append('Dudoso')
            else:
                estados_deteccion.append('Exacto')
                
            picos_corregidos.append(pico_nuevo)
        else:
            picos_corregidos.append(pico)
            estados_deteccion.append('Dudoso')
            
    picos_r = np.array(picos_corregidos)

    # Separar los latidos usando la ventana proporcionada
    margen_izq = int((abs(ventana_ms[0]) / 1000.0) * fs)
    margen_der = int((ventana_ms[1] / 1000.0) * fs)
    
    lista_latidos = []
    picos_validos = []
    estados_validos = []
    
    for i, pico in enumerate(picos_r):
        inicio = pico - margen_izq
        fin = pico + margen_der
        
        # Verificar que la ventana no se salga de los límites de la señal
        if inicio >= 0 and fin < len(senal):
            latido = senal[inicio:fin]
            lista_latidos.append(latido)
            picos_validos.append(pico)
            estados_validos.append(estados_deteccion[i])
            
    print(f"Se extrajeron {len(lista_latidos)} latidos completos exitosamente.")
    
    return lista_latidos, np.array(picos_validos), fs, senal, estados_validos

def mostrar_resultados(senal, picos_r, lista_latidos, fs, estados):
    """Muestra en consola la información de los latidos extraídos y los valores de los picos R."""
    print("\n--- RESUMEN DE LATIDOS EXTRAÍDOS ---")
    print(f"Total de latidos separados en la lista: {len(lista_latidos)}")
    
    if lista_latidos:
        # Cada latido es un array de numpy
        shape_latido = lista_latidos[0].shape
        print(f"Formato de cada latido (array): {shape_latido} muestras")
        duracion_ms = (shape_latido[0] / fs) * 1000
        print(f"Duración total de cada latido: {duracion_ms:.1f} ms")
        
    print("\n--- VALORES DE LOS PICOS R ALINEADOS ---")
    print(f"{'Latido #':<10} | {'Índice (Muestra)':<18} | {'Tiempo (s)':<12} | {'Amplitud (mV)':<15} | {'Estado':<10}")
    print("-" * 80)
    
    for i, pico_idx in enumerate(picos_r):
        tiempo_s = pico_idx / fs
        amplitud_mv = senal[pico_idx]
        estado = estados[i]
        
        # Si es dudoso, añadimos una marca visual en consola
        marca = "   <-- Revisar" if estado == 'Dudoso' else ""
        print(f"{i+1:<10} | {pico_idx:<18} | {tiempo_s:<12.3f} | {amplitud_mv:<15.3f} | {estado:<10}{marca}")
        
    print("-" * 80)


if __name__ == "__main__":
    # Ruta de ejemplo a un registro de Brugada-HUCA
    BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    # Usamos el registro 1147684 como prueba
    paciente_id = "1147684"
    ruta_registro = os.path.join(BASE_DIR, 'data', 'brugada', 'files', paciente_id, paciente_id)
    
    if os.path.exists(ruta_registro + '.dat'):
        latidos, picos, freq, senal, estados = extraer_latidos(ruta_registro, derivacion='V1')
        mostrar_resultados(senal, picos, latidos, freq, estados)
        graficar_resultados(senal, picos, freq, estados, paciente_id)
    else:
        print(f"No se encontró el archivo de datos en: {ruta_registro}")
