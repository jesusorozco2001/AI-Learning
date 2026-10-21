import csv

with open("consumos.csv", "r", encoding="utf-8") as archivo:
    lector = csv.DictReader(archivo)

    for fila in lector:
        print(f"{fila['instalacion']}: {fila['consumo_kwh']} kWh")