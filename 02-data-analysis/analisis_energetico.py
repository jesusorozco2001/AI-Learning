import pandas as pd
import numpy as np

datos = pd.read_csv("consumos.csv")

datos["consumo_kwh"] = pd.to_numeric(
    datos["consumo_kwh"],
    errors="coerce"
)

datos["valido"] = (
    datos["consumo_kwh"].notna()
    & (datos["consumo_kwh"] >= 0)
)

datos["motivo_error"] = np.select(
    [
        datos["consumo_kwh"].isna(),
        datos["consumo_kwh"] < 0
    ],
    [
        "Consumo ausente o no numérico",
        "Consumo negativo"
    ],
    default="Correcto"
)


datos_validos = datos[datos["valido"]].copy()
datos_invalidos = datos[~datos["valido"]].copy()


consumos = datos_validos["consumo_kwh"]

consumo_total = np.sum(consumos)
consumo_medio = np.mean(consumos)
consumo_maximo = np.max(consumos)
consumo_minimo = np.min(consumos)

precio_kwh = 0.16

datos_validos["consumo_mwh"] = (
    datos_validos["consumo_kwh"] / 1000
)

datos_validos["coste_eur"] = (
    datos_validos["consumo_kwh"] * precio_kwh
)

resumen_zonas = datos_validos.groupby("zona").agg(
    consumo_total_kwh=("consumo_kwh", "sum"),
    consumo_medio_kwh=("consumo_kwh", "mean"),
    coste_total_eur=("coste_eur", "sum"),
    numero_edificios=("edificio", "count")
)

# Exportar el análisis por edificio
datos_validos.to_csv(
    "informe_edificios.csv",
    index=False,
    encoding="utf-8"
)

# Exportar los registros que necesitan revisión
datos_invalidos.to_csv(
    "datos_invalidos.csv",
    index=False,
    encoding="utf-8"
)

# Exportar el resumen por zona
resumen_zonas.to_csv(
    "resumen_zonas.csv",
    encoding="utf-8"
)


print("\nInformes exportados correctamente.")
print(datos_invalidos[
    ["edificio", "consumo_kwh", "motivo_error"]
])

consumo_total = datos_validos["consumo_kwh"].sum()
consumo_medio = datos_validos["consumo_kwh"].mean()
coste_total = datos_validos["coste_eur"].sum()

numero_validos = len(datos_validos)
numero_invalidos = len(datos_invalidos)

zona_mayor_consumo = resumen_zonas["consumo_total_kwh"].idxmax()
consumo_mayor_zona = resumen_zonas.loc[
    zona_mayor_consumo, "consumo_total_kwh"
]

with open("resumen_ejecutivo.txt", "w", encoding="utf-8") as archivo:
    archivo.write("RESUMEN EJECUTIVO ENERGÉTICO\n")
    archivo.write("============================\n")
    archivo.write(f"Edificios válidos: {numero_validos}\n")
    archivo.write(f"Edificios con errores: {numero_invalidos}\n")
    archivo.write(f"Consumo total: {consumo_total:.2f} kWh\n")
    archivo.write(f"Consumo medio: {consumo_medio:.2f} kWh\n")
    archivo.write(f"Coste energético total: {coste_total:.2f} €\n")
    archivo.write(
        f"Zona con mayor consumo: {zona_mayor_consumo} "
        f"({consumo_mayor_zona:.2f} kWh)\n"
    )

print("Resumen ejecutivo generado.")