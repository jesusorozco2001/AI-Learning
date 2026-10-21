import pandas as pd

datos = pd.read_csv("consumos.csv")

datos["estado"]= "Normal"
datos.loc[datos["consumo_kwh"] > 700, "estado"] = "Elevado"


datos.to_csv("consumos_clasificados.csv", index=False)

print(datos.shape)
print(datos.info())
print(datos.describe())
print(datos.isna().sum())