import csv
import json

archivo_csv = "datos.csv"
archivo_json = "datos.json"

puntos = []

with open(archivo_csv, newline="", encoding="utf-8") as f:
    reader = csv.DictReader(f)
    for fila in reader:
        puntos.append({
            "x": float(fila["x"]),
            "y": float(fila["y"])
        })

with open(archivo_json, "w", encoding="utf-8") as f:
    json.dump(puntos, f, indent=4)