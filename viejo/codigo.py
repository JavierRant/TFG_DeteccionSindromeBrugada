#=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=
# Paquetes importados 
import os
import numpy as np
import json
import matplotlib.pyplot as plt
import tkinter as tk
from tkinter import filedialog
import time
import winsound
#=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=

# (1) Cargar archivo JSON
root = tk.Tk()
root.withdraw()

archivo_origen = filedialog.askopenfilename(
    title="Selecciona un archivo JSON",
    filetypes=[("Archivos JSON", "*.json")]
)

if not archivo_origen:
    raise Exception("No se seleccionó ningún archivo")

with open(archivo_origen, 'r') as f:
    datos = json.load(f)

x = np.array(datos["data"][0]["x"])
y = np.array(datos["data"][0]["y"])

# (2) Encontrar donde cruza el eje y=0
zero_abscisa = np.where(np.diff(np.sign(y)) != 0)[0]

x_interp = []
y_interp = []

for idx in zero_abscisa:
    x0, x1 = x[idx], x[idx+1]
    y0, y1 = y[idx], y[idx+1]
    xz = x0 - y0 * (x1 - x0) / (y1 - y0)
    x_interp.append(xz)
    y_interp.append(0.0)

# (3) Preparar gráfico
plt.ion()
fig, ax = plt.subplots(figsize=(10, 5))
line, = ax.plot([], [], 'o-', label="Curva original")
ax.axhline(0, color='black', linewidth=0.8)
ax.set_title("Área bajo la curva (progresivo)")
ax.set_xlabel("x")
ax.set_ylabel("y")
ax.grid(True)
plt.legend()
plt.tight_layout()

# (4) Recorrer segmentos
last = 0
areas = []
x_new = []
y_new = []

for i, idx in enumerate(zero_abscisa):
    print(f"\nSegmento {i+1}:")

    x_seg = list(x[last:idx+1])
    y_seg = list(y[last:idx+1])
    x_seg.append(x_interp[i])
    y_seg.append(0.0)

    if i > 0:
        x_seg = [x_interp[i-1]] + x_seg
        y_seg = [0.0] + y_seg

    area_tmp = []
    choque = False
    x_tmp = []
    y_tmp = []

    for j in range(len(x_seg)):
        x_tmp.append(x_seg[j])
        y_tmp.append(y_seg[j])
        area = np.trapezoid(y_tmp, x_tmp)
        area_tmp.append(area)
        print(f"Punto {j+1}: Área actual = {area:.5f}")
        
        # Verificar condiciones
        if area < -0.06 and (x_tmp[-1] - x_tmp[0]) > 0.1:
            if not choque:
                print("⚠️  ¡BIP!")
                choque = True
                winsound.Beep(1500, 1000)

        # Graficar progresivamente
        line.set_data(x_new + x_tmp, y_new + y_tmp)
        ax.relim()
        ax.autoscale_view()
        plt.pause(0.2)

    # Finalizar segmento
    area_final = np.trapezoid(y_seg, x_seg)
    areas.append(area_final)

    # Si hubo choque, pintar TODO el segmento
    if choque:
        ax.fill_between(x_seg, y_seg, 0, color='red', alpha=0.3)

    # Guardar los puntos para el trazado completo
    x_new += x_seg + [np.nan]
    y_new += y_seg + [np.nan]
    last = idx + 1

# Último segmento (si no termina justo en cruce)
if last < len(x) - 1:
    i += 1
    print(f"\nSegmento {i+1}:")
    x_seg = [x_interp[-1]] + list(x[last:])
    y_seg = [0.0] + list(y[last:])

    x_tmp = []
    y_tmp = []
    choque = False

    for j in range(len(x_seg)):
        x_tmp.append(x_seg[j])
        y_tmp.append(y_seg[j])
        area = np.trapezoid(y_tmp, x_tmp)
        print(f"Punto {j+1}: Área actual = {area:.5f}")

        if area < -0.06 and (x_tmp[-1] - x_tmp[0]) > 0.1:
            if not choque:
                print("⚠️  ¡BIP!")
                choque = True
                winsound.Beep(1500, 1000)

        line.set_data(x_new + x_tmp, y_new + y_tmp)
        ax.relim()
        ax.autoscale_view()
        plt.pause(0.2)

    area_final = np.trapezoid(y_seg, x_seg)
    areas.append(area_final)

    if choque:
        ax.fill_between(x_seg, y_seg, 0, color='red', alpha=0.3)

    x_new += x_seg + [np.nan]
    y_new += y_seg + [np.nan]

# Mostrar resultado final
plt.ioff()
plt.show()

# Mostrar resumen
print("\nÁreas por segmento (pueden ser negativas):")
for i, a in enumerate(areas):
    print(f"Segmento {i+1}: área = {a:.4f}")

print(f"Área total (absoluta): {sum(abs(a) for a in areas):.4f}")

'''
# (5) Seleccionar área de interés
print("")
seg_intracav = int(input("Selecionar el numero del segmento de Intracavitario: "))
nombre_base = os.path.splitext(os.path.basename(archivo_origen))[0]

with open("Datos.txt", 'a') as fichero:
    fichero.write(f"\n\nNombre de Archivo JSON: '{nombre_base}'")
    fichero.write(f"\n - Valor área Intracavitario: {areas[seg_intracav-1]}")

'''