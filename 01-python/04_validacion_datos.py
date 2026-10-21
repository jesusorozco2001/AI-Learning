import pandas as pd

datos = pd.read_csv("consumos.csv")

# Simulamos dos errores
datos.loc[0, "consumo_kwh"] = -100
datos.loc[1, "consumo_kwh"] = "error"

datos["consumo_kwh"] = pd.to_numeric(
    datos["consumo_kwh"], errors="coerce"
)

# Mostrar consumos negativos
print("Consumos negativos:")
print(datos[datos["consumo_kwh"] < 0])

# Mostrar valores ausentes o no numéricos
print("Valores ausentes o no numéricos:")
print(datos[datos["consumo_kwh"].isna()])

# Contar valores ausentes
print("Cantidad de valores ausentes:", datos["consumo_kwh"].isna().sum())