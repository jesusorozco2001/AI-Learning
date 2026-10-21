import csv
from funciones import calcular_coste
from pathlib import Path

CARPETA = Path(__file__).resolve().parent

ruta_entrada = CARPETA / "consumos.csv"
ruta_salida = CARPETA / "informe.csv"

with open(ruta_entrada, "r", encoding="utf-8") as archivo:
    lector = csv.DictReader(archivo)

    with open(ruta_salida, "w", encoding="utf-8", newline="") as informe:
        campos = ["instalacion", "consumo_kwh", "coste_eur"]
        escritor = csv.DictWriter(informe, fieldnames=campos)

        escritor.writeheader()

        for fila in lector:
            consumo = float(fila["consumo_kwh"])
            coste = calcular_coste(consumo, 0.16)

            escritor.writerow({
                "instalacion": fila["instalacion"],
                "consumo_kwh": fila["consumo_kwh"],
                "coste_eur": f"{coste:.2f}"
            })

