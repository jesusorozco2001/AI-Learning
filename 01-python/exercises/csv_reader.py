import csv

def analizar_consumos(ruta_archivo):
    total = 0
    cantidad = 0
    maximo = None
    minimo = None

    with open(ruta_archivo, "r", encoding="utf-8", newline="") as archivo:
        lector = csv.DictReader(archivo)

        for fila in lector:
            consumo = int(fila["consumo_kwh"])
            total += consumo
            cantidad += 1

            if maximo is None or consumo > maximo:
                maximo = consumo

            if minimo is None or consumo < minimo:
                minimo = consumo

    if cantidad == 0:
        return None

    media = total / cantidad

    return {
        "total": total,
        "media": media,
        "maximo": maximo,
        "minimo": minimo,
        "cantidad": cantidad
    }


resultados = analizar_consumos("consumos.csv")

if resultados is not None:
    print("Total:", resultados["total"], "kWh")
    print("Media:", resultados["media"], "kWh")
    print("Máximo:", resultados["maximo"], "kWh")
    print("Mínimo:", resultados["minimo"], "kWh")
    print("Instalaciones:", resultados["cantidad"])
else:
    print("No hay datos que analizar.")